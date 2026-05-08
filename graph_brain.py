"""LangGraph brain — state + nodes + graph builder.

Uses an **OpenAI-compatible** HTTP LLM (``ChatOpenAI``). LLM settings come from
``.env.local`` / ``model_config.yaml`` via ``bootstrap_runtime_env``.

v4 changes:
  - Scenario classification is LLM-only (v4 YAMLs have no keywords)
  - No closing_questions_node — ending questions handled by WrapUpAgent
  - ENDING_QUESTIONS sentinel → wrap_up directly
  - resolve_next_question is async — supports LLM fallback for free-text branching
  - Handles 55 scenarios: linear, yes_no, branching (with regex + fuzzy + LLM)
"""

from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from model_config import bootstrap_runtime_env

bootstrap_runtime_env(Path(__file__).resolve().parent)

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from scenario_engine import ENDING_QUESTIONS_SENTINEL, ScenarioEngine
from scenario_classifier import ScenarioClassifier
from model_plugins import make_langchain_llm, make_langchain_llm_thinking

logger = logging.getLogger(__name__)


def _get_llm():
    return make_langchain_llm()


def _get_reasoning_llm():
    return make_langchain_llm_thinking()


# ── Scenario engine ──
SCENARIO_DIR = os.getenv(
    "SCENARIO_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "all_55_scenarios_v4"),
)
engine = ScenarioEngine.load_all(SCENARIO_DIR)

# ── Embedding classifier ──
EMBEDDINGS_DIR = os.path.join(os.path.dirname(__file__), "embeddings")
try:
    classifier = ScenarioClassifier.load(EMBEDDINGS_DIR)
except Exception as e:
    logger.warning("Could not load embedding classifier: %s (LLM-only fallback)", e)
    classifier = None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# State
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class CallState(TypedDict):
    patient_info: dict
    claim_info: dict
    provider_info: dict
    messages: Annotated[list, add_messages]
    call_phase: Literal[
        "greeting",
        "auth",
        "classifying",
        "questioning",
        "wrap_up",
        "ended",
    ]
    scenario_id: str | None
    current_question_id: str | None
    collected_answers: dict
    questions_asked: list[str]
    pending_response: str
    transcript: list[dict]
    summary: dict | None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Nodes
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

async def greeting_node(state: CallState) -> dict[str, Any]:
    claim = state["claim_info"]
    greeting = (
        f"Hello, this is Sarah calling from Annexmed billing department. "
        f"I'm calling to follow up on claim number {claim.get('claim_number', 'unknown')}, "
        f"date of service {claim.get('date_of_service', 'unknown')}. "
        f"Could you please provide the current status of this claim?"
    )
    return {
        "pending_response": greeting,
        "call_phase": "auth",
        "transcript": [{"role": "agent", "text": greeting}],
    }


async def auth_handler_node(state: CallState) -> dict[str, Any]:
    last_msg = state["messages"][-1].content if state["messages"] else ""

    prompt = f"""You are helping with an insurance claim follow-up call.
The insurance representative just said: "{last_msg}"

Available patient details: {state['patient_info']}
Available claim details: {state['claim_info']}

If they are asking for VERIFICATION details, respond with ONLY the requested info.
If they gave a CLAIM STATUS (denied, approved, pending, etc.), respond: STATUS: <status>
If they ask to hold, say: "Sure, I'll hold."
Only provide what is asked. Be precise with numbers and dates."""

    result = await _get_llm().ainvoke([HumanMessage(content=prompt)])
    response = result.content.strip()

    if response.upper().startswith("STATUS:"):
        status = response.split(":", 1)[1].strip()
        logger.info(f"Status detected: {status}")
        return {
            "pending_response": "Thank you for that information.",
            "call_phase": "classifying",
            "transcript": [
                {"role": "payer", "text": last_msg},
                {"role": "agent", "text": "Thank you."},
                {"role": "system", "text": f"Status: {status}"},
            ],
        }

    return {
        "pending_response": response,
        "call_phase": "auth",
        "transcript": [
            {"role": "payer", "text": last_msg},
            {"role": "agent", "text": response},
        ],
    }


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks from LLM output."""
    import re
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def _fuzzy_name_to_id(scenario_name: str, name_to_id: dict[str, str]) -> str | None:
    """Match embedding scenario name → YAML scenario ID.

    Handles the 18/55 cases where embedding names are shorter than YAML names.
    E.g. embedding: "Claim paid directly to provider under Capitation contract"
         YAML:      "Claim paid directly to provider under Capitation contract/Claim denied as..."
    """
    # Exact match
    if scenario_name in name_to_id:
        return name_to_id[scenario_name]

    # Case-insensitive exact
    name_lower = scenario_name.lower()
    for s_name, s_id in name_to_id.items():
        if s_name.lower() == name_lower:
            return s_id

    # Contains match (embedding name is substring of YAML name, or vice versa)
    for s_name, s_id in name_to_id.items():
        if name_lower in s_name.lower() or s_name.lower() in name_lower:
            return s_id

    return None


async def classify_scenario_node(state: CallState) -> dict[str, Any]:
    """Two-step scenario classification: embedding first → LLM fallback.

    Step 1: Embedding cosine similarity (all-MiniLM-L6-v2, <10ms)
            If score >= threshold → use match directly (NO LLM needed)
    Step 2: LLM fallback with Top-K candidates (only if score < threshold)
            Reduces 55 → K candidates for LLM to pick from

    Falls back to pure LLM classification if embedding classifier is unavailable.
    """
    recent = " ".join(m.content for m in state["messages"][-5:] if hasattr(m, "content"))
    name_to_id = engine.get_name_to_id_map()

    sid = None
    scenario = None

    # ── Method 1: Embedding first (fast, no LLM) ──
    if classifier is not None:
        # Step 1a: Try embedding-only (< 10ms if model is loaded)
        emb_result = classifier.classify_embedding_only(recent)

        if emb_result["above_threshold"]:
            # Embedding score is high enough — use directly, skip LLM entirely
            scenario_name = emb_result["scenario_name"]
            sid = _fuzzy_name_to_id(scenario_name, name_to_id)
            scenario = engine.get_scenario(sid) if sid else None

            if scenario:
                logger.info(
                    "Classification [embedding]: %s (score=%.4f) → %s",
                    scenario_name, emb_result["score"], sid,
                )

        if scenario is None and not emb_result["above_threshold"]:
            # Step 1b: Embedding score below threshold — use LLM fallback
            logger.info(
                "Embedding score %.4f < threshold %.2f. LLM fallback with top-%d candidates.",
                emb_result["score"], classifier.threshold, len(emb_result["top_k"]),
            )
            llm = _get_reasoning_llm()
            result = await classifier.classify(recent, llm=llm, name_to_id=name_to_id)

            sid = result.get("scenario_id")
            if not sid:
                # classifier.classify may also have name mismatch — try fuzzy
                sid = _fuzzy_name_to_id(result.get("scenario_name", ""), name_to_id)
            scenario = engine.get_scenario(sid) if sid else None

            if scenario:
                logger.info(
                    "Classification [%s]: %s (score=%.4f) → %s",
                    result["method"], result["scenario_name"], result["score"], sid,
                )
        elif scenario is None:
            # Embedding above threshold but name→ID mapping failed
            logger.warning(
                "Embedding matched '%s' (score=%.4f) but name→ID mapping failed. Trying LLM fallback.",
                emb_result["scenario_name"], emb_result["score"],
            )
            llm = _get_reasoning_llm()
            result = await classifier.classify(recent, llm=llm, name_to_id=name_to_id)
            sid = result.get("scenario_id")
            if not sid:
                sid = _fuzzy_name_to_id(result.get("scenario_name", ""), name_to_id)
            scenario = engine.get_scenario(sid) if sid else None

    # ── Method 2: Pure LLM fallback (if no classifier or match failed) ──
    if scenario is None:
        logger.info("Falling back to pure LLM classification")
        summaries = engine.get_scenario_summaries()
        llm_result = await _get_reasoning_llm().ainvoke([HumanMessage(
            content=(
                f'Classify this insurance claim status into one scenario.\n'
                f'The representative said: "{recent}"\n\n'
                f'Available scenarios:\n{summaries}\n\n'
                f'Return ONLY the scenario ID (e.g. "claim_paid" or "claim_denied_as_duplicate"). '
                f'Nothing else.'
            )
        )])
        # Strip <think>...</think> blocks from Qwen3 responses
        raw = _strip_think(llm_result.content)
        sid = raw.strip().strip("'\"").strip()
        scenario = engine.get_scenario(sid)

        if not scenario:
            sid_lower = sid.lower().replace(" ", "_").replace("-", "_")
            for s_id in engine.scenarios:
                if s_id.lower() == sid_lower:
                    scenario = engine.scenarios[s_id]
                    sid = s_id
                    break

    if not scenario:
        logger.warning("Classification failed for: %s", sid)
        return {
            "pending_response": "I'm unable to identify the scenario. Let me wrap up.",
            "call_phase": "wrap_up",
            "scenario_id": "unknown",
        }

    first_q = scenario.questions.get(scenario.first_question)
    if not first_q:
        logger.error("First question %s not found in scenario %s", scenario.first_question, sid)
        return {
            "pending_response": "Let me ask some follow-up questions.",
            "call_phase": "wrap_up",
            "scenario_id": sid,
        }

    logger.info(f"Scenario: {scenario.id} ({scenario.name}) -> first Q: {first_q.id}")

    return {
        "scenario_id": scenario.id,
        "current_question_id": first_q.id,
        "call_phase": "questioning",
        "pending_response": first_q.text,
        "transcript": [
            {"role": "system", "text": f"Scenario: {scenario.name}"},
            {"role": "agent", "text": first_q.text},
        ],
    }


async def question_flow_node(state: CallState) -> dict[str, Any]:
    """Process payer's answer and determine the next question.

    Uses scenario_engine.resolve_next_question which handles:
      - linear flow → next question
      - yes_no flow → regex → branch
      - branching flow → exact/fuzzy match → LLM fallback → branch
      - ENDING_QUESTIONS → wrap_up
    """
    scenario_id = state["scenario_id"]
    current_q_id = state["current_question_id"]
    payer_response = state["messages"][-1].content if state["messages"] else ""

    updated_answers = {**state["collected_answers"], current_q_id: payer_response}
    updated_asked = state["questions_asked"] + [current_q_id]

    # ── Resolve next question (async — supports LLM fallback for branching) ──
    llm = _get_reasoning_llm()
    next_q_id = await engine.resolve_next_question(
        scenario_id, current_q_id, payer_response, llm=llm,
    )

    scenario = engine.get_scenario(scenario_id)

    # ENDING_QUESTIONS or no next question → wrap_up
    if (
        next_q_id == ENDING_QUESTIONS_SENTINEL
        or next_q_id is None
        or (scenario and next_q_id not in scenario.questions)
    ):
        logger.info("Scenario %s complete at %s -> %s", scenario_id, current_q_id, next_q_id)
        return {
            "collected_answers": updated_answers,
            "questions_asked": updated_asked,
            "call_phase": "wrap_up",
            "current_question_id": None,
            "pending_response": "Thank you for all that information.",
            "transcript": [{"role": "payer", "text": payer_response}],
        }

    next_q = scenario.questions[next_q_id]
    logger.info(f"Q: {current_q_id} -> {next_q_id} ({next_q.flow})")

    return {
        "current_question_id": next_q_id,
        "collected_answers": updated_answers,
        "questions_asked": updated_asked,
        "call_phase": "questioning",
        "pending_response": next_q.text,
        "transcript": [
            {"role": "payer", "text": payer_response},
            {"role": "agent", "text": next_q.text},
        ],
    }


async def wrap_up_node(state: CallState) -> dict[str, Any]:
    scenario = engine.get_scenario(state.get("scenario_id", ""))
    summary = {
        "claim_number": state["claim_info"].get("claim_number"),
        "scenario": scenario.name if scenario else "Unknown",
        "scenario_id": state.get("scenario_id", "unknown"),
        "answers": state["collected_answers"],
        "questions_count": len(state["questions_asked"]),
    }

    # Include ending questions info in summary
    ending_qs = engine.get_ending_questions_list()
    if ending_qs:
        summary["ending_questions"] = [q.text for q in ending_qs]

    closing = "I've noted everything down. Thank you for your time. Goodbye."
    return {
        "summary": summary,
        "call_phase": "ended",
        "pending_response": closing,
        "transcript": [{"role": "agent", "text": closing}],
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Graph builder
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def build_claim_graph():
    wf = StateGraph(CallState)
    wf.add_node("greeting", greeting_node)
    wf.add_node("auth_handler", auth_handler_node)
    wf.add_node("classify_scenario", classify_scenario_node)
    wf.add_node("question_flow", question_flow_node)
    wf.add_node("wrap_up", wrap_up_node)

    def route_from_start(state: CallState) -> str:
        phase = state.get("call_phase", "classifying")
        return {
            "greeting": "greeting",
            "auth": "auth_handler",
            "classifying": "classify_scenario",
            "questioning": "question_flow",
            "wrap_up": "wrap_up",
            "ended": "wrap_up",
        }.get(phase, "classify_scenario")

    wf.add_conditional_edges(START, route_from_start, {
        "greeting": "greeting",
        "auth_handler": "auth_handler",
        "classify_scenario": "classify_scenario",
        "question_flow": "question_flow",
        "wrap_up": "wrap_up",
    })
    wf.add_edge("greeting", "auth_handler")
    wf.add_conditional_edges("auth_handler", lambda s: s.get("call_phase", "auth"), {
        "auth": "auth_handler",
        "classifying": "classify_scenario",
        "wrap_up": "wrap_up",
    })
    wf.add_edge("classify_scenario", END)
    wf.add_edge("question_flow", END)
    wf.add_edge("wrap_up", END)

    return wf.compile()
