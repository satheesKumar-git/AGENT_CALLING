"""Terminal chat mode — uses the EXACT same agents & tools from agent_local.py.

Instead of LiveKit STT/TTS, this simulates the AgentSession:
  - STT  → replaced by terminal input()
  - TTS  → replaced by print()
  - AgentSession.update_agent → simulated by following tool return values

All agent classes, @function_tool methods, and handoff logic are identical
to production. Zero code changes to agents.

Usage:
  python test_chat.py
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from model_config import bootstrap_runtime_env

_ROOT = Path(__file__).resolve().parent
bootstrap_runtime_env(_ROOT)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s | %(name)-25s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
for _noisy in ("httpx", "httpcore", "openai"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logger = logging.getLogger("test_chat")

# Import the EXACT same agents and session data from agent_local
from agent_local import (
    AuthAgent,
    CorrectionAgent,
    GreetingAgent,
    PostCallAgent,
    ScenarioAgent,
    SessionData,
    UnexpectedAgent,
    WrapUpAgent,
    _ENDING_QS,
)
from graph_brain import build_claim_graph
from test_data import TEST_CLAIM, TEST_PATIENT, TEST_PROVIDER

# ── Preload embedding model so first classification is fast ──
from scenario_classifier import _get_sentence_model
_get_sentence_model(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
logger.info("Embedding model preloaded")

# ── Preload LangChain LLMs (imports langchain + numexpr, 5-10s) ──
from model_plugins import make_langchain_llm, make_langchain_llm_thinking
make_langchain_llm()
make_langchain_llm_thinking()
logger.info("LangChain LLMs preloaded")

# ── Colors ──
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[91m"
RESET = "\033[0m"


def print_agent(label: str, text: str) -> None:
    color = MAGENTA if "Side" in label or "Unexpected" in label else CYAN
    print(f"\n{color}{BOLD}{label}:{RESET} {color}{text}{RESET}")


def print_system(text: str) -> None:
    print(f"{DIM}[{text}]{RESET}")


def get_user_input() -> str | None:
    try:
        text = input(f"\n{GREEN}{BOLD}YOU (Insurance Rep):{RESET} ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if text.lower() in ("quit", "exit", "q"):
        return None
    return text


# ---------------------------------------------------------------------------
# Fake RunContext — mimics ctx so @function_tool methods work as-is
# ---------------------------------------------------------------------------

class FakeSession:
    def __init__(self, userdata: SessionData):
        self.userdata = userdata


class FakeRunContext:
    def __init__(self, session: FakeSession):
        self.session = session


# ---------------------------------------------------------------------------
# LLM response helper — maintains conversation history across ALL agents
# ---------------------------------------------------------------------------

# Global conversation history — persists across agent handoffs
_conversation_history: list = []


async def get_agent_response(llm, agent, user_text: str, *, add_to_history: bool = True) -> str:
    """Send agent instructions + conversation history + current message to LLM.

    Args:
        add_to_history: If False, the prompt/response won't be stored in
            conversation history.  Use this for internal trigger prompts
            like "Ask your current question now." that aren't real user input.
    """
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    instructions = getattr(agent, 'instructions', '') or getattr(agent, '_instructions', '')

    messages = [SystemMessage(content=instructions)]
    messages.extend(_conversation_history)
    messages.append(HumanMessage(content=user_text))

    resp = await llm.ainvoke(messages)
    response_text = resp.content.strip()

    if add_to_history:
        _conversation_history.append(HumanMessage(content=user_text))
        _conversation_history.append(AIMessage(content=response_text))

    return response_text


# ---------------------------------------------------------------------------
# Main chat loop
# ---------------------------------------------------------------------------

async def run_chat():
    print(f"\n{YELLOW}{'═' * 60}")
    print(f"  ANNEXMED VOICE AGENT — CHAT MODE (V2)")
    print(f"  Uses exact agents & tools from agent_local.py")
    print(f"  You are the insurance representative.")
    print(f"  Type 'quit' to exit.")
    print(f"{'═' * 60}{RESET}")

    # ── Check LLM ──
    print_system("Checking LLM connection...")
    try:
        from model_plugins import make_langchain_llm
        llm = make_langchain_llm()
        from langchain_core.messages import HumanMessage
        resp = await llm.ainvoke([HumanMessage(content="Say OK")])
        print_system(f"LLM connected: {resp.content.strip()[:50]}")
    except Exception as e:
        print(f"\n{BOLD}{RED}ERROR: Cannot reach LLM{RESET}")
        print(f"  {e}")
        return

    # ── Build session data (same as agent_local.py entrypoint) ──
    _conversation_history.clear()  # Reset history for new session
    graph = build_claim_graph()
    state = {
        "patient_info": TEST_PATIENT,
        "claim_info": TEST_CLAIM,
        "provider_info": TEST_PROVIDER,
        "messages": [],
        "call_phase": "greeting",
        "scenario_id": None,
        "current_question_id": None,
        "closing_question_index": None,
        "collected_answers": {},
        "questions_asked": [],
        "pending_response": "",
        "transcript": [],
        "summary": None,
    }

    sd = SessionData(
        graph=graph,
        graph_state=state,
        claim_info=TEST_CLAIM,
        patient_info=TEST_PATIENT,
        conversation_summary="",
        held_answer_part="",
    )
    fake_ctx = FakeRunContext(FakeSession(sd))

    # ──────────────────────────────────────────────────────────
    # Start: GreetingAgent ACTIVATED
    # ──────────────────────────────────────────────────────────
    current_agent = GreetingAgent(TEST_CLAIM, TEST_PATIENT, TEST_PROVIDER)
    print_system("GreetingAgent ACTIVATED")

    greeting = await get_agent_response(llm, current_agent, "Say your greeting script exactly as written in your instructions.", add_to_history=False)
    print_agent("SARAH (Greeting)", greeting)

    # ──────────────────────────────────────────────────────────
    # Main loop — mirrors AgentSession lifecycle
    # ──────────────────────────────────────────────────────────
    while True:
        user_input = get_user_input()
        if user_input is None:
            print_system("Call ended by user")
            break
        if not user_input:
            continue

        # ── GreetingAgent: always hand_to_auth after first response ──
        if isinstance(current_agent, GreetingAgent):
            print_system("hand_to_auth called (mandatory)")
            current_agent = await current_agent.hand_to_auth(fake_ctx)
            print_system("Handoff: GreetingAgent -> AuthAgent")
            print_system("AuthAgent ACTIVATED")

            response = await get_agent_response(llm, current_agent, user_input)
            print_agent("SARAH (Auth)", response)

        # ── AuthAgent: handle auth Qs, detect claim status ──
        elif isinstance(current_agent, AuthAgent):
            status_keywords = [
                "denied", "approved", "pending", "under review",
                "partial", "processed", "rejected", "paid",
                "in process", "on hold",
            ]
            has_status = any(kw in user_input.lower() for kw in status_keywords)

            if has_status:
                print_system(f"claim_status_received called")
                result = await current_agent.claim_status_received(
                    fake_ctx, status=user_input, details="",
                )
                current_agent, msg = result
                print_system(f"Handoff: AuthAgent -> ScenarioAgent ({msg})")
                print_system("ScenarioAgent ACTIVATED")

                response = await get_agent_response(llm, current_agent, "Ask your current question now.", add_to_history=False)
                print_agent("SARAH (Scenario)", response)
            else:
                response = await get_agent_response(llm, current_agent, user_input)
                print_agent("SARAH (Auth)", response)

        # ── ScenarioAgent: every response → answer_received GATE ──
        elif isinstance(current_agent, ScenarioAgent):
            print_system("answer_received called (GATE)")
            result = await current_agent.answer_received(fake_ctx, payer_response=user_input)

            # Unpack result
            if isinstance(result, tuple):
                new_agent, msg = result
            else:
                new_agent, msg = result, ""

            # → UnexpectedAgent (side question)
            if isinstance(new_agent, UnexpectedAgent):
                current_agent = new_agent
                print_system(f"Handoff: ScenarioAgent -> UnexpectedAgent ({msg})")
                print_system("UnexpectedAgent ACTIVATED")

                response = await get_agent_response(llm, current_agent, user_input)
                print_agent("SARAH (Side Answer)", response)

                # payer_satisfied → back to ScenarioAgent BUT DON'T re-ask
                # Wait for payer's next response — answer_received will decide
                print_system("payer_satisfied called")
                result2 = await current_agent.payer_satisfied(fake_ctx)
                current_agent, msg2 = result2
                print_system(f"Handoff: UnexpectedAgent -> ScenarioAgent ({msg2})")
                print_system("ScenarioAgent ACTIVATED (resumed — waiting for payer)")
                # DO NOT re-ask. Go back to top of loop, wait for input.
                continue

            # → CorrectionAgent (payer correcting a previous answer)
            elif isinstance(new_agent, CorrectionAgent):
                current_agent = new_agent
                print_system(f"Handoff: ScenarioAgent -> CorrectionAgent ({msg})")
                print_system("CorrectionAgent ACTIVATED")

                # CorrectionAgent asks for confirmation
                response = await get_agent_response(llm, current_agent, user_input)
                print_agent("SARAH (Correction)", response)
                # Wait for payer to confirm or deny
                continue

            # → WrapUpAgent (scenario complete)
            elif isinstance(new_agent, WrapUpAgent):
                current_agent = new_agent
                print_system(f"Handoff: ScenarioAgent -> WrapUpAgent ({msg})")
                print_system("WrapUpAgent ACTIVATED")

                # Ask ending questions from YAML one by one (programmatic)
                from langchain_core.messages import AIMessage as AI, HumanMessage as HM
                ending_answers = {}
                for eq in _ENDING_QS:
                    print_agent("SARAH (WrapUp)", eq.text)
                    ans = get_user_input()
                    if ans is None:
                        break
                    ending_answers[eq.id] = ans
                    _conversation_history.append(AI(content=eq.text))
                    _conversation_history.append(HM(content=ans))

                # Store ending answers alongside scenario answers
                collected = sd.graph_state.get("collected_answers", {})
                collected.update(ending_answers)
                sd.graph_state["collected_answers"] = collected

                # LLM generates summary + goodbye
                answers_recap = "\n".join(f"  {k}: {v}" for k, v in ending_answers.items())
                response = await get_agent_response(
                    llm, current_agent,
                    f"Ending questions answered:\n{answers_recap}\n\nBriefly summarize 2-3 key points from the call, thank them, and say goodbye.",
                    add_to_history=False,
                )
                print_agent("SARAH (WrapUp)", response)

                # call_complete → PostCallAgent
                print_system("call_complete called")
                result3 = await current_agent.call_complete(fake_ctx)
                current_agent, msg3 = result3
                print_system(f"Handoff: WrapUpAgent -> PostCallAgent ({msg3})")
                print_system("PostCallAgent ACTIVATED (silent)")
                break

            # → ScenarioAgent (next question)
            elif isinstance(new_agent, ScenarioAgent):
                current_agent = new_agent
                print_system(f"process_answer → next question ({msg})")

                response = await get_agent_response(llm, current_agent, "Ask your current question now.", add_to_history=False)
                print_agent("SARAH (Scenario)", response)

            else:
                print_system(f"Unknown agent: {type(new_agent).__name__}")
                break

        # ── CorrectionAgent: waiting for payer confirmation ──
        elif isinstance(current_agent, CorrectionAgent):
            # Check if payer confirmed (yes) or denied (no)
            confirm_words = ["yes", "yeah", "yep", "correct", "sure", "right", "confirm"]
            deny_words = ["no", "nope", "nah", "cancel", "never mind", "forget"]

            is_confirm = any(w in user_input.lower() for w in confirm_words)
            is_deny = any(w in user_input.lower() for w in deny_words)

            if is_confirm and not is_deny:
                print_system("apply_correction called")
                result = await current_agent.apply_correction(fake_ctx)
                if isinstance(result, tuple):
                    new_agent, msg = result
                else:
                    new_agent, msg = result, ""

                current_agent = new_agent
                agent_name = type(current_agent).__name__
                print_system(f"Handoff: CorrectionAgent -> {agent_name} ({msg})")

                if isinstance(current_agent, ScenarioAgent):
                    response = await get_agent_response(llm, current_agent, "Ask your current question now.", add_to_history=False)
                    print_agent("SARAH (Scenario)", response)
            elif is_deny:
                print_system("cancel_correction called")
                result = await current_agent.cancel_correction(fake_ctx)
                current_agent, msg = result
                print_system(f"Handoff: CorrectionAgent -> ScenarioAgent ({msg})")

                response = await get_agent_response(llm, current_agent, "Ask your current question now.", add_to_history=False)
                print_agent("SARAH (Scenario)", response)
            else:
                # Ambiguous — ask again
                response = await get_agent_response(llm, current_agent, user_input)
                print_agent("SARAH (Correction)", response)

        # ── PostCallAgent ──
        elif isinstance(current_agent, PostCallAgent):
            print_system("PostCallAgent is silent. Session ending.")
            break

        else:
            print_system(f"Unknown agent type: {type(current_agent).__name__}")
            break

    # ── Call Summary ──
    print(f"\n{YELLOW}{'═' * 60}")
    print(f"  CALL SUMMARY")
    print(f"{'═' * 60}{RESET}")
    collected = sd.graph_state.get("collected_answers", {})
    print(f"  Scenario:  {sd.graph_state.get('scenario_id', 'N/A')}")
    print(f"  Phase:     {sd.graph_state.get('call_phase', 'N/A')}")
    if collected:
        print(f"\n  {BOLD}Collected answers:{RESET}")
        for k, v in collected.items():
            print(f"    {k}: {str(v)[:80]}")
    print(f"{YELLOW}{'═' * 60}{RESET}")
    print_system("Session ended")


if __name__ == "__main__":
    try:
        asyncio.run(run_chat())
    except KeyboardInterrupt:
        print(f"\n{DIM}Interrupted.{RESET}")
