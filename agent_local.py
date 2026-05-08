"""Annexmed Voice Agent — LiveKit (console, self-hosted server, or cloud)

Typical production layout (audio on RunPod)
  Laptop (mic + browser UI) → WebRTC → **Self-hosted LiveKit server**
  → **Agent worker (RunPod)** → STT + LLM + TTS (all reachable from the worker)

The worker pulls **user audio** from the LiveKit room, runs **STT → agent → TTS**, and publishes **agent audio** back on a track — same as LiveKit Cloud, but ``LIVEKIT_URL`` points at **your** server (``wss://livekit.example.com``).

Commands
  python agent_local.py console   # local dev: mic/speakers, in-process stack
  python agent_local.py dev       # worker → your LiveKit project (dev)
  python agent_local.py start     # worker (Docker / RunPod)

RunPod audio (STT on the pod)
  Set ``LOCAL_STT_URL=http://127.0.0.1:18001/v1`` and run Whisper on the same pod
  (see ``run_runpod.sh``), or point ``LOCAL_STT_URL`` at any HTTP STT
  URL the pod can reach.

Browser client + tokens (laptop)
  uvicorn livekit_client.serve:app --port 3000
  Open http://127.0.0.1:3000/?room=claim-demo — use **wss** + **HTTPS** for real
  deployments so the browser can access the microphone.

Env: ``.env.local`` and ``model_config.yaml`` (loaded by ``model_config.bootstrap_runtime_env``).
All model IDs and in-repo LLM paths are defined there; this file only uses ``model_plugins``.

**Where inference runs**
  - **LLM** — OpenAI-compatible HTTP (e.g. vLLM) at ``OPENAI_BASE_URL``.
  - **STT** — compatible server at ``LOCAL_STT_URL`` (weights/cache managed by that server).
  - **TTS** — local or API per ``TTS_BACKEND`` and related env vars from config.

**Agent Flow (V2)**
  GreetingAgent → (hand_to_auth, ALWAYS) → AuthAgent
  → (claim_status_received) → ScenarioAgent
  ScenarioAgent asks question → payer responds → answer_received (GATE)
    If A     → process_answer → next question / WrapUpAgent
    If A+Q/Q → UnexpectedAgent → (payer_satisfied) → ScenarioAgent
  WrapUpAgent → (call_complete) → PostCallAgent → session ends
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from model_config import bootstrap_runtime_env

_ROOT = Path(__file__).resolve().parent
bootstrap_runtime_env(_ROOT)

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s | %(name)-25s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("annexmed")

from livekit import agents
from livekit.agents import Agent, AgentSession, RunContext, function_tool

from graph_brain import build_claim_graph, engine
from model_plugins import make_llm, make_stt, make_tts, make_vad
from test_data import TEST_CLAIM, TEST_PATIENT, TEST_PROVIDER

# ── Load common & ending question texts from YAML ──
_COMMON_Q1 = engine.get_common_question("Q1") or "May I have your name, please?"
_COMMON_Q2 = engine.get_common_question("Q2") or "Can I know the status of the claim?"
_ENDING_QS = engine.get_ending_questions_list()

# ── Qwen3 thinking suppression for voice mode ──
# Qwen3 generates <think>...</think> blocks by default which:
#   1. Add 5-30s latency per response
#   2. Get spoken aloud by TTS ("okay let me figure out...")
#   3. Cause question repeating
# Prepending /no_think to system prompts disables this.
_NO_THINK = "/no_think\n"


# ---------------------------------------------------------------------------
# Session Data — shared across all agents via ctx.session.userdata
# ---------------------------------------------------------------------------

@dataclass
class SessionData:
    graph: object
    graph_state: dict
    claim_info: dict = field(default_factory=dict)
    patient_info: dict = field(default_factory=dict)
    conversation_summary: str = ""
    held_answer_part: str = ""


# ---------------------------------------------------------------------------
# 1. Greeting Agent
#    - Greets the payer
#    - ALWAYS hands off to AuthAgent after greeting (mandatory)
# ---------------------------------------------------------------------------

class GreetingAgent(Agent):
    def __init__(self, claim_info: dict, patient_info: dict, provider_info: dict):
        patient_name = patient_info['name']
        dos = claim_info['date_of_service']
        super().__init__(
            instructions=_NO_THINK + (
                f"You are Sarah, a billing representative from Annexmed Medical Center.\n"
                f"You are calling an insurance company to follow up on a claim.\n\n"
                f"SAY EXACTLY THIS (do not add or change anything):\n"
                f"\"Hi, this is Sarah calling from Annexmed Medical Center. "
                f"I'm following up on a claim for patient {patient_name}, "
                f"date of service {dos}. {_COMMON_Q1}\"\n\n"
                f"STRICT RULES:\n"
                f"- Say ONLY the script above, word for word\n"
                f"- Do NOT mention claim number, billed amount, payer name, or any other details\n"
                f"- Do NOT ask about claim status — that is the next agent's job\n"
                f"- After the rep responds with ANYTHING, IMMEDIATELY call 'hand_to_auth'"
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )
        self._claim_info = claim_info
        self._patient_info = patient_info
        self._provider_info = provider_info

    @function_tool()
    async def hand_to_auth(self, ctx: RunContext[SessionData]) -> Agent:
        """ALWAYS called after greeting. Hands off to AuthAgent."""
        logger.info(">>> Handoff: Greeting -> Auth (mandatory)")
        return AuthAgent(self._claim_info, self._patient_info, self._provider_info)


# ---------------------------------------------------------------------------
# 2. Auth Agent
#    - WAITS — does NOT volunteer any data
#    - Answers auth/verification questions from inventory (0 or more)
#    - When payer says OK/verified/go ahead → asks common Q2
#    - When payer provides status → claim_status_received → ScenarioAgent
# ---------------------------------------------------------------------------

class AuthAgent(Agent):
    def __init__(self, claim_info: dict, patient_info: dict, provider_info: dict):
        super().__init__(
            instructions=_NO_THINK + (
                f"You are Sarah from Annexmed billing.\n"
                f"The call introduction is already done. You are now handling verification.\n\n"
                f"PROVIDER AUTH DETAILS (provide ONLY when the rep specifically asks):\n"
                f"  Facility Name: {provider_info.get('facility_name', provider_info.get('name', 'N/A'))}\n"
                f"  NPI: {provider_info.get('npi', provider_info.get('provider_npi', 'N/A'))}\n"
                f"  Tax ID: {provider_info.get('tax_id', 'N/A')}\n"
                f"  P10 Number: {provider_info.get('p10_number', 'N/A')}\n\n"
                f"PATIENT DETAILS (provide ONLY when the rep specifically asks):\n"
                f"  Name: {patient_info['name']}\n"
                f"  DOB: {patient_info['dob']}\n"
                f"  SSN: {patient_info.get('ssn', 'N/A')}\n"
                f"  Member ID: {patient_info['member_id']}\n"
                f"  Group: {patient_info.get('group_number', 'N/A')}\n"
                f"  Address: {patient_info.get('address', 'N/A')}\n"
                f"  Phone: {patient_info.get('phone', 'N/A')}\n"
                f"  Date of Service: {claim_info['date_of_service']}\n"
                f"  Billed Amount: {claim_info.get('billed_amount', 'N/A')}\n\n"
                f"HOW TO RESPOND — check these in order, stop at the FIRST match:\n\n"
                f"1. CLAIM STATUS given (denied, approved, pending, in process, paid, "
                f"under review, partial payment, etc.)\n"
                f"   → IMMEDIATELY call 'claim_status_received'\n\n"
                f"2. Rep asks for a SPECIFIC field (e.g. 'what is the DOB?', 'NPI number?')\n"
                f"   → Answer ONLY that one field, then WAIT. Never give multiple fields.\n\n"
                f"3. Rep asks VAGUELY for verification (e.g. 'verify provider info', "
                f"'I need to verify some information')\n"
                f"   → Ask: 'Sure, which specific detail do you need?'\n\n"
                f"4. Rep asks you to hold\n"
                f"   → Say 'Sure, I will hold'\n\n"
                f"5. ANYTHING ELSE — this is the default. If the rep's message does NOT "
                f"match rules 1-4 above, it means they are done verifying.\n"
                f"   → Ask: \"{_COMMON_Q2}\"\n"
                f"   Examples: 'OK', 'thanks', 'go ahead', 'how can I help you', "
                f"'what do you need', or any acknowledgment / non-verification message.\n\n"
                f"IMPORTANT: Do NOT volunteer any information. Be precise with numbers and dates."
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )
        self._claim_info = claim_info
        self._patient_info = patient_info
        self._provider_info = provider_info

    @function_tool()
    async def claim_status_received(
        self,
        ctx: RunContext[SessionData],
        status: str,
        details: str = "",
    ) -> tuple[Agent, str]:
        """Called when payer provides the claim status. Identifies scenario and hands to ScenarioAgent."""
        logger.info(">>> Status: %s | %s", status, details)
        sd = ctx.session.userdata

        full = f"{status}. {details}".strip()
        sd.graph_state["messages"] = [{"role": "user", "content": full}]
        sd.graph_state["call_phase"] = "classifying"

        result = await sd.graph.ainvoke(sd.graph_state)
        sd.graph_state = result

        sid = result.get("scenario_id", "unknown")
        current_question = result.get("pending_response", "")
        logger.info(">>> Handoff: Auth -> Scenario (%s)", sid)

        return (
            ScenarioAgent(
                scenario_id=sid,
                current_question=current_question,
                claim_info=self._claim_info,
                patient_info=self._patient_info,
            ),
            f"Classified: {sid}",
        )


# ---------------------------------------------------------------------------
# 3. Scenario Agent (Question Flow Engine)
#    - Asks questions from scenario.yaml
#    - Contains 2 tools: answer_received (gate), process_answer
#    - answer_received classifies every payer response (A / A+Q / Q)
#      If A     → calls process_answer
#      If A+Q/Q → hands off to UnexpectedAgent
# ---------------------------------------------------------------------------

class ScenarioAgent(Agent):
    def __init__(self, scenario_id: str, current_question: str,
                 claim_info: dict, patient_info: dict,
                 clarification_given: bool = False):
        super().__init__(
            instructions=_NO_THINK + (
                f"You are Sarah from Annexmed billing, asking follow-up questions.\n"
                f"Scenario: {scenario_id}\n\n"
                f"YOUR CURRENT QUESTION:\n"
                f'"{current_question}"\n\n'
                f"RULES:\n"
                f"- Say ONLY the question above, phrased naturally — nothing else\n"
                f"- Do NOT answer the question yourself or guess the answer\n"
                f"- Do NOT make up your own questions\n"
                f"- Do NOT output function names, tool calls, or JSON in your response\n"
                f"- Wait for the rep to respond before doing anything else\n"
                f"- If the rep's previous answer was unclear, ask for clarification once"
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )
        self._sid = scenario_id
        self._current_question = current_question
        self._claim = claim_info
        self._patient = patient_info
        self._clarification_given = clarification_given

    @function_tool()
    async def answer_received(
        self,
        ctx: RunContext[SessionData],
        payer_response: str,
    ) -> Agent | tuple[Agent, str]:
        """GATE TOOL — classifies every payer response before routing.
        Replaces the old Extract Agent. Runs 3 jobs:
          1. Classify: A (answer only) / A+Q (answer + question) / Q (question only)
          2. Split: answer_part / question_part
          3. Route: process_answer or UnexpectedAgent
        """
        sd = ctx.session.userdata
        logger.info(">>> answer_received: %s...", payer_response[:80])

        # --- Job 1 & 2: Classify and Split via LLM ---
        # Uses LLM to accurately classify — handles yes/no, short options (Check, EFT),
        # multi-sentence responses, and mixed answer+question responses.
        from model_plugins import make_langchain_llm
        from langchain_core.messages import HumanMessage, SystemMessage

        classify_llm = make_langchain_llm()
        classification_prompt = (
            f"You are classifying an insurance representative's response.\n\n"
            f"The agent asked: \"{self._current_question}\"\n"
            f"The rep responded: \"{payer_response}\"\n\n"
            f"Classify the response as EXACTLY one of these:\n"
            f"  A   = The response contains ONLY an answer to the question asked.\n"
            f"        Examples: 'yes', 'no', 'denied', '$500', 'Check', 'January 5th',\n"
            f"        'The claim was processed last week', 'EFT', 'Single', 'Bulk'\n"
            f"  A+Q = The response contains an answer AND ALSO asks a separate question.\n"
            f"        Example: 'It was denied. By the way, can you confirm the member ID?'\n"
            f"  Q   = The response contains ONLY a question/request with NO answer.\n"
            f"        Example: 'Before I answer that, can you verify the date of service?'\n"
            f"  C   = The response is CORRECTING a previous answer or changing the claim status.\n"
            f"        Look for words like: sorry, wrong, mistake, correction, actually, not X it's Y,\n"
            f"        that was incorrect, I meant, let me correct, change that to, my bad.\n"
            f"        Examples:\n"
            f"        'Sorry, the deductible I said was wrong, it is actually $500'\n"
            f"        'Actually the claim is in process, not paid'\n"
            f"        'Sorry this is not pending review, its in process'\n"
            f"        'I made a mistake on the check number, it should be 999'\n"
            f"        'That was wrong, the correct amount is $300'\n"
            f"        'Sorry the claim status is actually approved to pay'\n\n"
            f"IMPORTANT RULES:\n"
            f"- Short answers like 'yes', 'no', single words, or numbers are A, not Q\n"
            f"- If the rep says 'sorry' + corrects something from a PREVIOUS question → C\n"
            f"- If the rep says 'sorry' but is answering the CURRENT question → A\n"
            f"- If the rep mentions a previous claim status was wrong and gives a new one → C\n\n"
            f"Reply with ONLY one of: A, A+Q, Q, C"
        )

        try:
            cls_resp = await classify_llm.ainvoke([
                SystemMessage(content="You are a response classifier. Reply with exactly one of: A, A+Q, Q, C. Nothing else."),
                HumanMessage(content=classification_prompt),
            ])
            raw_full = cls_resp.content.strip()
            raw = re.sub(r"<think>.*?</think>", "", raw_full, flags=re.DOTALL).strip()
            logger.info(">>> Classifier raw token (after stripping <think>): %r", raw)
            raw = raw.upper().replace(" ", "")
            if "A+Q" in raw:
                classification = "A+Q"
            elif raw.startswith("C") and "A" not in raw and "Q" not in raw:
                classification = "C"
            elif raw.startswith("Q") and "A" not in raw:
                classification = "Q"
            else:
                classification = "A"
        except Exception as e:
            logger.warning(">>> Classification LLM failed, defaulting to A: %s", e)
            classification = "A"

        logger.info(">>> Classification: %s", classification)

        # --- Job 3: Route ---
        if classification == "A":
            # Check if we have a held answer from a previous A+Q
            # If so, process the held answer first (it was the real answer to the question)
            if sd.held_answer_part:
                held = sd.held_answer_part
                sd.held_answer_part = ""
                logger.info(">>> Processing held_answer_part: %s", held[:50])
                return await self.process_answer(ctx, answer=held)

            # --- Answer validation: check if answer type matches question type ---
            # Skip validation if we already asked for clarification once (max 1 retry)
            if self._clarification_given:
                logger.info(">>> Clarification already given once — accepting answer as-is")
                return await self.process_answer(ctx, answer=payer_response)

            # Use reasoning LLM (thinking ON) for validation — needs step-by-step reasoning
            from model_plugins import make_langchain_llm_thinking
            reasoning_llm = make_langchain_llm_thinking()

            validation_prompt = (
                f"Question asked: \"{self._current_question}\"\n"
                f"Answer given: \"{payer_response}\"\n\n"
                f"Does the ANSWER TYPE match what the QUESTION is asking for?\n\n"
                f"RULES — DEFAULT TO VALID. Only mark INVALID for clear type mismatches:\n"
                f"  INVALID: Question asks for a dollar amount → answer is a date (e.g. '29 march 2026')\n"
                f"  INVALID: Question asks for a date → answer is a dollar amount (e.g. '$500')\n"
                f"  INVALID: Question asks for yes/no → answer is completely unrelated topic\n\n"
                f"  VALID: Any amount format ('600', '600 $', '$600', '600 dollers', '100') → all valid amounts\n"
                f"  VALID: Any date format ('29 03 2026', 'march 29', '3/29/26') → all valid dates\n"
                f"  VALID: Misspellings ('dollers', 'chek', 'procssed') → still valid\n"
                f"  VALID: Short answers ('yes', 'no', 'sure', 'none') → valid for yes/no questions\n"
                f"  VALID: Descriptive answers ('its a copay', 'full payment', 'pending review') → valid\n"
                f"  VALID: If you're unsure → mark VALID\n\n"
                f"Reply ONLY: VALID or INVALID"
            )
            try:
                val_resp = await reasoning_llm.ainvoke([
                    SystemMessage(content="You validate answer types. Default to VALID. Only reject clear type mismatches. Reply with ONLY: VALID or INVALID"),
                    HumanMessage(content=validation_prompt),
                ])
                val_raw = re.sub(r"<think>.*?</think>", "", val_resp.content, flags=re.DOTALL).strip().upper()
                is_valid = "INVALID" not in val_raw
                logger.info(">>> Answer validation: %s", "VALID" if is_valid else "INVALID")
            except Exception as e:
                logger.warning(">>> Validation LLM failed, defaulting to VALID: %s", e)
                is_valid = True

            if not is_valid:
                logger.info(">>> Answer validation: INVALID — asking clarification (1 of 1)")
                # Return ScenarioAgent with clarification_given=True so next attempt skips validation
                return (
                    ScenarioAgent(
                        self._sid,
                        f"I think there might be a mismatch. {self._current_question}",
                        self._claim,
                        self._patient,
                        clarification_given=True,
                    ),
                    "Answer seems invalid. Asking for clarification.",
                )

            # Valid answer — route to process_answer
            return await self.process_answer(ctx, answer=payer_response)

        elif classification == "C":
            # Correction — route to CorrectionAgent for confirmation
            logger.info(">>> Handoff: Scenario -> CorrectionAgent")
            return (
                CorrectionAgent(
                    correction_text=payer_response,
                    scenario_id=self._sid,
                    current_question=self._current_question,
                    claim_info=self._claim,
                    patient_info=self._patient,
                    collected_answers=dict(sd.graph_state.get("collected_answers", {})),
                    questions_asked=list(sd.graph_state.get("questions_asked", [])),
                ),
                f"Rep wants to correct a previous answer.",
            )

        else:
            # A+Q or Q — handle side question
            question_part = payer_response
            if classification == "A+Q":
                # Split the response into answer_part and question_part via LLM
                try:
                    split_resp = await classify_llm.ainvoke([
                        SystemMessage(content="You split responses into answer and question parts. Reply with ONLY JSON."),
                        HumanMessage(content=(
                            f"The agent asked: \"{self._current_question}\"\n"
                            f"The rep responded: \"{payer_response}\"\n\n"
                            f"This response contains both an answer and a question.\n"
                            f"Split it into two parts.\n\n"
                            f"Reply with ONLY this JSON:\n"
                            f"{{\"answer_part\": \"<the answer to the agent's question>\", "
                            f"\"question_part\": \"<the side question the rep asked>\"}}"
                        )),
                    ])
                    import json
                    split_raw = re.sub(r"<think>.*?</think>", "", split_resp.content, flags=re.DOTALL).strip()
                    split_raw = split_raw.strip("`").strip()
                    if split_raw.startswith("json"):
                        split_raw = split_raw[4:].strip()
                    split_data = json.loads(split_raw)
                    sd.held_answer_part = split_data.get("answer_part", payer_response)
                    question_part = split_data.get("question_part", payer_response)
                    logger.info(">>> A+Q split: answer='%s' question='%s'", sd.held_answer_part[:40], question_part[:40])
                except Exception as e:
                    logger.warning(">>> A+Q split failed, using full response: %s", e)
                    sd.held_answer_part = payer_response
                    question_part = payer_response
            else:
                sd.held_answer_part = ""

            sd.conversation_summary += f"\nQ asked by rep: {question_part}"

            logger.info(">>> Handoff: Scenario -> UnexpectedAgent (classification=%s)", classification)
            return (
                UnexpectedAgent(
                    question_part=question_part,
                    scenario_id=self._sid,
                    current_question=self._current_question,
                    claim_info=self._claim,
                    patient_info=self._patient,
                    conversation_summary=sd.conversation_summary,
                ),
                f"Rep asked a side question (classification={classification}).",
            )

    @function_tool()
    async def process_answer(
        self,
        ctx: RunContext[SessionData],
        answer: str,
    ) -> Agent | tuple[Agent, str]:
        """Processes the answer against scenario.yaml. Determines next question or wrap-up.
        Called by answer_received when classification = A. UNTOUCHED from original logic."""
        sd = ctx.session.userdata
        sd.graph_state["messages"].append({"role": "user", "content": answer})
        sd.graph_state["call_phase"] = "questioning"

        result = await sd.graph.ainvoke(sd.graph_state)
        sd.graph_state = result

        if result.get("call_phase") in ("wrap_up", "ended"):
            logger.info(">>> Handoff: Scenario -> WrapUp")
            return (
                WrapUpAgent(result.get("summary", {}), result.get("collected_answers", {})),
                "All questions done.",
            )

        next_q = result.get("pending_response", "")
        logger.info(">>> Next Q: %s...", next_q[:60])

        return (
            ScenarioAgent(self._sid, next_q, self._claim, self._patient),
            "Moving to next question.",
        )


# ---------------------------------------------------------------------------
# 4. Unexpected Answer Agent (Side Query Handler)
#    - Handles payer's side questions that interrupt the scenario flow
#    - Uses inventory data + conversation summary to answer
#    - NEVER classifies — only answers and hands back to ScenarioAgent
#    - payer_satisfied tool returns control to ScenarioAgent
# ---------------------------------------------------------------------------

class UnexpectedAgent(Agent):
    def __init__(self, question_part: str, scenario_id: str,
                 current_question: str, claim_info: dict, patient_info: dict,
                 conversation_summary: str = ""):
        claim_lines = "\n".join(
            f"  {k}: {v}" for k, v in claim_info.items()
        ) or "  (no claim data yet)"
        patient_lines = "\n".join(
            f"  {k}: {v}" for k, v in patient_info.items()
        ) or "  (no patient data yet)"
        summary_block = (
            f"\nINFO COLLECTED SO FAR:\n{conversation_summary}\n"
            if conversation_summary else ""
        )
        super().__init__(
            instructions=_NO_THINK + (
                f"You are Sarah from Annexmed billing.\n"
                f"The insurance rep asked a side question during the scenario flow.\n\n"
                f"THEIR QUESTION: \"{question_part}\"\n\n"
                f"CLAIM INFO:\n{claim_lines}\n\n"
                f"PATIENT:\n{patient_lines}\n"
                f"{summary_block}\n"
                f"RULES:\n"
                f"- Answer their question using the info above\n"
                f"- Be concise and accurate\n"
                f"- After answering, IMMEDIATELY call 'payer_satisfied' to return to the scenario\n"
                f"- Do NOT ask new scenario questions — that is ScenarioAgent's job"
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )
        self._sid = scenario_id
        self._current_question = current_question
        self._claim = claim_info
        self._patient = patient_info

    @function_tool()
    async def payer_satisfied(
        self,
        ctx: RunContext[SessionData],
    ) -> tuple[Agent, str]:
        """Called after side question is answered. Returns to ScenarioAgent.
        ScenarioAgent resumes and waits for next payer response → answer_received gate."""
        sd = ctx.session.userdata
        logger.info(">>> Handoff: UnexpectedAgent -> Scenario (resume)")

        return (
            ScenarioAgent(
                scenario_id=self._sid,
                current_question=self._current_question,
                claim_info=self._claim,
                patient_info=self._patient,
            ),
            "Side question resolved. Resuming scenario.",
        )


# ---------------------------------------------------------------------------
# 4b. Correction Agent
#     - Activated when payer corrects a previous answer or claim status
#     - Asks for confirmation before applying
#     - apply_correction: Linear → update answer, Branching → clear + re-branch,
#       Status → full scenario reset
#     - cancel_correction: payer changed mind → resume as-is
# ---------------------------------------------------------------------------

class CorrectionAgent(Agent):
    def __init__(self, correction_text: str, scenario_id: str,
                 current_question: str, claim_info: dict, patient_info: dict,
                 collected_answers: dict, questions_asked: list):
        # Build a summary of collected answers for context
        answers_txt = "\n".join(
            f"  {k}: {v}" for k, v in collected_answers.items()
        ) if collected_answers else "  (none yet)"

        super().__init__(
            instructions=_NO_THINK + (
                f"You are Sarah from Annexmed billing.\n"
                f"The insurance rep wants to correct a previous answer.\n\n"
                f"WHAT THEY SAID: \"{correction_text}\"\n\n"
                f"CURRENT SCENARIO: {scenario_id}\n"
                f"ANSWERS COLLECTED SO FAR:\n{answers_txt}\n\n"
                f"YOUR TASK:\n"
                f"1. Identify WHAT they want to correct (which question or claim status)\n"
                f"2. Ask for confirmation: 'Just to confirm, you want to change [X] from [old] to [new]?'\n"
                f"3. If they say YES → call 'apply_correction'\n"
                f"4. If they say NO → call 'cancel_correction'\n\n"
                f"RULES:\n"
                f"- Be concise and professional\n"
                f"- Only ask the confirmation question, nothing else\n"
                f"- Do NOT proceed without confirmation"
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )
        self._correction_text = correction_text
        self._sid = scenario_id
        self._current_question = current_question
        self._claim = claim_info
        self._patient = patient_info
        self._collected_answers = collected_answers
        self._questions_asked = questions_asked

    @function_tool()
    async def apply_correction(
        self,
        ctx: RunContext[SessionData],
    ) -> Agent | tuple[Agent, str]:
        """Payer confirmed the correction. Analyze and apply it.

        Three cases:
          1. LINEAR question correction → update answer, resume current question
          2. BRANCHING question correction → clear downstream, re-branch
          3. SCENARIO correction (claim status changed) → full reset
        """
        sd = ctx.session.userdata
        correction = self._correction_text

        # Use reasoning LLM (thinking ON) — correction needs step-by-step analysis
        from model_plugins import make_langchain_llm_thinking
        from langchain_core.messages import HumanMessage, SystemMessage

        reasoning_llm = make_langchain_llm_thinking()

        # --- Step 1: LLM identifies what is being corrected ---
        # Include question TEXT alongside Q_ID so LLM can match correctly
        answers_lines = []
        for k, v in self._collected_answers.items():
            q_obj = engine.get_question(self._sid, k)
            q_text = q_obj.text if q_obj else "unknown"
            answers_lines.append(f"  {k} ({q_text}): {v}")
        answers_txt = "\n".join(answers_lines) if answers_lines else "  (none yet)"

        analysis_prompt = (
            f"The insurance rep wants to correct something they said earlier.\n"
            f"They said: \"{correction}\"\n\n"
            f"Current scenario ID: {self._sid}\n"
            f"Answers collected so far (format: Q_ID (question text): answer):\n{answers_txt}\n\n"
            f"YOUR TASK: Figure out what the rep wants to CHANGE TO (the NEW value).\n\n"
            f"RULES:\n"
            f"- Match the rep's words to the correct question. For example:\n"
            f"  'the paid amount was wrong' → find the Q_ID whose text mentions 'paid amount'\n"
            f"  'the allowed amount should be 200' → find the Q_ID whose text mentions 'allowed amount'\n"
            f"- Extract the NEW correct value they want, NOT the old wrong value.\n"
            f"- If they are changing the overall claim status:\n"
            f"  Extract the NEW status from their EXACT WORDS.\n"
            f"  DO NOT use the current scenario ID '{self._sid}' as the new status.\n"
            f"  For example: 'sorry the claim is actually approved to pay' → new_status = 'claim is approved to pay'\n\n"
            f"Reply with EXACTLY one JSON object:\n"
            f"For a question answer correction: {{\"type\": \"answer\", \"question_id\": \"<Q_ID>\", \"new_value\": \"<NEW_VALUE>\"}}\n"
            f"For a claim status change: {{\"type\": \"status\", \"new_status\": \"<EXACT_NEW_STATUS_FROM_PAYER_WORDS>\"}}\n\n"
            f"Reply with ONLY the JSON, nothing else."
        )

        try:
            resp = await reasoning_llm.ainvoke([
                SystemMessage(content="You analyze correction requests. Reply with ONLY JSON. Extract the NEW value from payer's exact words."),
                HumanMessage(content=analysis_prompt),
            ])
            import json
            raw = re.sub(r"<think>.*?</think>", "", resp.content, flags=re.DOTALL).strip()
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()
            analysis = json.loads(raw)
        except Exception as e:
            logger.warning(">>> Correction analysis failed: %s. Resuming as-is.", e)
            return (
                ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
                "Correction analysis failed. Resuming.",
            )

        correction_type = analysis.get("type", "")
        logger.info(">>> Correction type: %s | %s", correction_type, analysis)

        # --- Case 1: Answer correction ---
        if correction_type == "answer":
            q_id = analysis.get("question_id", "")
            new_value = analysis.get("new_value", "")

            if q_id not in self._collected_answers:
                logger.warning(">>> Q %s not in collected answers. Resuming.", q_id)
                return (
                    ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
                    f"Question {q_id} not found in answers. Resuming.",
                )

            question = engine.get_question(self._sid, q_id)
            if not question:
                logger.warning(">>> Q %s not found in scenario. Resuming.", q_id)
                return (
                    ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
                    f"Question {q_id} not in scenario. Resuming.",
                )

            old_value = self._collected_answers[q_id]
            sd.graph_state["collected_answers"][q_id] = new_value
            logger.info(">>> Corrected %s: '%s' → '%s'", q_id, old_value, new_value)

            # Check if this is a branching/yes_no question
            if question.flow in ("branching", "yes_no") and question.branches:
                # Clear all answers downstream of this branch
                descendants = engine.get_branch_descendants(self._sid, q_id)
                questions_after = engine.get_questions_after(
                    self._sid, q_id, self._questions_asked
                )
                to_clear = set(descendants) & set(questions_after)

                for qid_to_clear in to_clear:
                    sd.graph_state["collected_answers"].pop(qid_to_clear, None)
                sd.graph_state["questions_asked"] = [
                    q for q in sd.graph_state["questions_asked"] if q not in to_clear
                ]
                logger.info(">>> Cleared %d downstream answers: %s", len(to_clear), to_clear)

                # Re-resolve the branch with new answer
                next_q_id = await engine.resolve_next_question(
                    self._sid, q_id, new_value, llm=reasoning_llm
                )
                if next_q_id and next_q_id != "ENDING_QUESTIONS":
                    next_q = engine.get_question(self._sid, next_q_id)
                    if next_q:
                        sd.graph_state["current_question_id"] = next_q_id
                        sd.graph_state["pending_response"] = next_q.text
                        logger.info(">>> Re-branched: %s → %s", q_id, next_q_id)
                        return (
                            ScenarioAgent(self._sid, next_q.text, self._claim, self._patient),
                            f"Corrected {q_id}, re-branched to {next_q_id}.",
                        )

                # Fallback: resume current question
                return (
                    ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
                    f"Corrected {q_id} (branching). Resuming.",
                )
            else:
                # Linear — just update, resume current question
                return (
                    ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
                    f"Corrected {q_id}: '{old_value}' → '{new_value}'. Resuming.",
                )

        # --- Case 2: Scenario (claim status) correction ---
        elif correction_type == "status":
            new_status = analysis.get("new_status", "")
            logger.info(">>> SCENARIO CORRECTION: new status = '%s'", new_status)

            # Full reset — clear all scenario data, keep auth context
            sd.graph_state["collected_answers"] = {}
            sd.graph_state["questions_asked"] = []
            sd.graph_state["current_question_id"] = None
            sd.graph_state["scenario_id"] = None
            sd.graph_state["pending_response"] = ""
            sd.graph_state["summary"] = None

            # Re-classify with new status
            sd.graph_state["messages"] = [{"role": "user", "content": new_status}]
            sd.graph_state["call_phase"] = "classifying"

            result = await sd.graph.ainvoke(sd.graph_state)
            sd.graph_state = result

            new_sid = result.get("scenario_id", "unknown")
            first_q = result.get("pending_response", "")
            logger.info(">>> Re-classified: %s → first Q: %s", new_sid, first_q[:50])

            return (
                ScenarioAgent(new_sid, first_q, self._claim, self._patient),
                f"Scenario corrected: {self._sid} → {new_sid}.",
            )

        # --- Unknown correction type ---
        logger.warning(">>> Unknown correction type: %s", correction_type)
        return (
            ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
            "Could not determine correction. Resuming.",
        )

    @function_tool()
    async def cancel_correction(
        self,
        ctx: RunContext[SessionData],
    ) -> tuple[Agent, str]:
        """Payer changed mind — no correction needed. Resume scenario."""
        logger.info(">>> Correction cancelled. Resuming scenario.")
        return (
            ScenarioAgent(self._sid, self._current_question, self._claim, self._patient),
            "Correction cancelled. Resuming scenario.",
        )


# ---------------------------------------------------------------------------
# 5. Wrap-Up Agent
#    - Asks ending questions (E1, E2, E3) from ending_questions.yaml
#    - Then summarizes, thanks, and says goodbye
#    - call_complete tool hands to PostCallAgent
# ---------------------------------------------------------------------------

class WrapUpAgent(Agent):
    def __init__(self, summary: dict, answers: dict):
        answers_txt = "\n".join(f"  {k}: {v}" for k, v in list(answers.items())[:8])
        self._summary = summary
        self._answers = answers

        # Build ending questions text from YAML
        ending_txt = ""
        if _ENDING_QS:
            ending_lines = [f"  {i+1}. \"{q.text}\"" for i, q in enumerate(_ENDING_QS)]
            ending_txt = (
                f"BEFORE saying goodbye, you MUST ask these ending questions one by one:\n"
                + "\n".join(ending_lines)
                + "\n\nWait for the rep to answer each question before asking the next.\n\n"
            )

        super().__init__(
            instructions=_NO_THINK + (
                f"You are Sarah from Annexmed billing, wrapping up.\n\n"
                f"Info collected:\n{answers_txt}\n\n"
                f"{ending_txt}"
                f"After all ending questions are answered, briefly summarize 2-3 key points, "
                f"thank them, and say goodbye.\n"
                f"After saying goodbye, IMMEDIATELY call 'call_complete'."
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )

    @function_tool()
    async def call_complete(
        self,
        ctx: RunContext[SessionData],
    ) -> tuple[Agent, str]:
        """Called after closing message. Hands to PostCallAgent for silent logging."""
        logger.info(">>> Handoff: WrapUp -> PostCall")
        sd = ctx.session.userdata
        return (
            PostCallAgent(
                summary=self._summary,
                answers=self._answers,
                graph_state=sd.graph_state,
            ),
            "Call complete. Starting post-call processing.",
        )


# ---------------------------------------------------------------------------
# 6. PostCall Agent (Silent)
#    - Runs after the call ends
#    - Logs call data, stores analytics
#    - No TTS output — silent agent
# ---------------------------------------------------------------------------

class PostCallAgent(Agent):
    def __init__(self, summary: dict, answers: dict, graph_state: dict):
        super().__init__(
            instructions=_NO_THINK + (
                "You are a silent post-call processing agent.\n"
                "Do NOT speak or generate any voice output.\n"
                "Your job is to log the call data."
            ),
            stt=make_stt(),
            llm=make_llm(),
            tts=make_tts(),
        )
        self._summary = summary
        self._answers = answers
        self._graph_state = graph_state

        logger.info(">>> PostCall: Logging call data")
        logger.info(">>> Summary: %s", summary)
        logger.info(">>> Answers: %s", answers)
        logger.info(">>> Scenario: %s", graph_state.get("scenario_id", "unknown"))
        logger.info(">>> PostCall: Done. Session can end.")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()
    logger.info("Room: %s", ctx.room.name)

    claim = TEST_CLAIM
    patient = TEST_PATIENT

    graph = build_claim_graph()
    state = {
        "patient_info": patient,
        "claim_info": claim,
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

    session = AgentSession[SessionData](
        vad=make_vad(),
        userdata=SessionData(
            graph=graph,
            graph_state=state,
            claim_info=claim,
            patient_info=patient,
            conversation_summary="",
            held_answer_part="",
        ),
    )

    @session.on("agent_speech_committed")
    def on_agent(ev):
        logger.info("AGENT: %s", getattr(ev, "text", "")[:100])

    @session.on("user_speech_committed")
    def on_user(ev):
        logger.info("USER:  %s", getattr(ev, "text", "")[:100])

    await session.start(room=ctx.room, agent=GreetingAgent(claim, patient, TEST_PROVIDER))

    logger.info("=== Session started — generating greeting ===")
    await session.generate_reply(
        instructions="Say your greeting script exactly as written in your instructions. Do not add anything extra."
    )


def _prewarm(proc: agents.JobProcess):
    """Called ONCE per worker process BEFORE accepting jobs.

    Preloads ALL heavy models so the first call has zero loading latency.
    This runs in sync context — blocking is fine here.

    Models loaded:
      - Kokoro TTS pipeline (~80MB → GPU, 60-90s first download)
      - Silero VAD (~2MB → CPU, 1s)
      - Embedding model (all-MiniLM-L6-v2, ~80MB → GPU, 3-5s)
      - NeMo Parakeet STT (2.5GB → GPU, 10-30s) — if backend=nemo
      - LangChain LLMs (imports langchain + numexpr, 5-10s)
      - LiveKit STT/LLM/TTS singletons (wrapper objects, instant)
    """
    import time
    t0 = time.monotonic()
    logger.info("Prewarm: loading ALL models...")

    # 1. Kokoro TTS (~60-90s first time, instant after) + phrase cache warmup
    if os.getenv("TTS_BACKEND", "kokoro").strip().lower() == "kokoro":
        try:
            from tts_kokoro import _get_pipeline, warmup as tts_warmup
            _get_pipeline()
            logger.info("Prewarm: [1/6] Kokoro TTS loaded (%.1fs)", time.monotonic() - t0)
            # Pre-generate common phrases for instant playback
            tts_warmup(
                voice=os.getenv("KOKORO_VOICE", "af_heart"),
                speed=float(os.getenv("KOKORO_SPEED", "1.0")),
            )
            logger.info("Prewarm: [1/6] + phrase cache warmed (%.1fs)", time.monotonic() - t0)
        except Exception as e:
            logger.warning("Prewarm: Kokoro failed (will retry on first use): %s", e)

    # 2. Silero VAD
    try:
        make_vad()
        logger.info("Prewarm: [2/6] Silero VAD loaded (%.1fs)", time.monotonic() - t0)
    except Exception as e:
        logger.warning("Prewarm: VAD failed: %s", e)

    # 3. Embedding model (SentenceTransformer all-MiniLM-L6-v2)
    try:
        from scenario_classifier import _get_sentence_model
        _model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        _get_sentence_model(_model_name)
        logger.info("Prewarm: [3/6] Embedding model loaded (%.1fs)", time.monotonic() - t0)
    except Exception as e:
        logger.warning("Prewarm: Embedding failed (will retry on first use): %s", e)

    # 4. NeMo Parakeet STT — actual GPU model, not just wrapper
    #    make_stt() only creates the NemoSTT wrapper; the 2.5GB model
    #    loads lazily in _get_nemo_model(). Preload it here.
    if os.getenv("STT_BACKEND", "whisper").strip().lower() == "nemo":
        try:
            from stt_nemo import preload_nemo_model
            _stt_model = os.getenv("STT_MODEL_ID", "nvidia/parakeet-tdt-0.6b-v2")
            preload_nemo_model(_stt_model)
            logger.info("Prewarm: [4/6] NeMo STT loaded (%.1fs)", time.monotonic() - t0)
        except Exception as e:
            logger.warning("Prewarm: NeMo STT failed (will retry on first use): %s", e)
    else:
        logger.info("Prewarm: [4/6] STT=whisper (server-based, no GPU preload needed)")

    # 5. LangChain LLMs — first call imports langchain + numexpr (5-10s)
    #    Pre-import here so classify_scenario_node doesn't pay that cost.
    try:
        from model_plugins import make_langchain_llm, make_langchain_llm_thinking
        make_langchain_llm()
        make_langchain_llm_thinking()
        logger.info("Prewarm: [5/6] LangChain LLMs initialized (%.1fs)", time.monotonic() - t0)
    except Exception as e:
        logger.warning("Prewarm: LangChain LLMs failed: %s", e)

    # 6. LiveKit STT/LLM/TTS singletons (wrapper objects)
    try:
        make_stt()
        make_llm()
        make_tts()
        logger.info("Prewarm: [6/6] LiveKit singletons cached (%.1fs)", time.monotonic() - t0)
    except Exception as e:
        logger.warning("Prewarm: singleton cache failed: %s", e)

    logger.info("Prewarm: ALL DONE in %.1fs — ready for calls", time.monotonic() - t0)


def _worker_options() -> agents.WorkerOptions:
    """LiveKit worker binds a small HTTP server for health checks (default prod port 8081).

    IMPORTANT: initialize_timeout must be long enough for prewarm to load
    ALL models (~120-190s first time). Default is 10s which kills prewarm
    before it finishes.

    JobExecutorType.THREAD: Jobs run as threads in the already-warm process.
    This means prewarm runs ONCE at startup, not per-job. Without this,
    every new call spawns a subprocess that re-runs prewarm (~190s delay).
    """
    common_kwargs = dict(
        entrypoint_fnc=entrypoint,
        prewarm_fnc=_prewarm,
        initialize_process_timeout=300.0,  # 5 min for prewarm (model loading)
        num_idle_processes=1,              # Only 1 idle worker (saves memory)
        job_executor_type=agents.JobExecutorType.THREAD,  # Jobs as threads, not subprocesses
    )

    raw = os.getenv("LIVEKIT_WORKER_HTTP_PORT", "").strip()
    if raw.isdigit():
        return agents.WorkerOptions(port=int(raw), **common_kwargs)
    return agents.WorkerOptions(**common_kwargs)


if __name__ == "__main__":
    agents.cli.run_app(_worker_options())