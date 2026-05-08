"""Scenario Engine — loads v4 YAML scenarios, resolves question flow.

Handles three flow types:
  - linear   → return ``next`` field directly
  - yes_no   → regex match yes/no variants → follow branch
  - branching → exact match → fuzzy match → LLM fallback → follow branch

Usage:
  engine = ScenarioEngine.load_all("all_55_scenarios_v4/")
  scenario = engine.get_scenario("claim_paid")
  next_q = await engine.resolve_next_question("claim_paid", "Q11", "Check")
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Sentinel value — when a question's ``next`` or branch target is this,
# the scenario's main questions are done → transition to ending questions / wrap-up.
ENDING_QUESTIONS_SENTINEL = "ENDING_QUESTIONS"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Data classes
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class Question:
    id: str
    text: str
    flow: str                              # "linear" | "yes_no" | "branching"
    next: str | None = None                # for linear flow
    options: list[str] | None = None       # available choices
    branches: dict[str, str] | None = None # option → next question id
    condition: str | None = None           # human-readable condition (metadata)
    note: str | None = None                # extra notes


@dataclass
class EndingQuestions:
    questions: dict[str, Question] = field(default_factory=dict)


@dataclass
class Scenario:
    id: str
    scenario_number: int
    name: str
    category: str
    first_question: str
    questions: dict[str, Question]
    common_ref: str | None = None
    ending_ref: str | None = None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Yes/No regex patterns
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_YES_PATTERN = re.compile(
    r"\b(yes|yeah|yep|yup|sure|correct|right|affirmative|absolutely|of\s*course|indeed|y)\b",
    re.IGNORECASE,
)
_NO_PATTERN = re.compile(
    r"\b(no|nope|nah|negative|not\s+really|none|n)\b",
    re.IGNORECASE,
)


def _classify_yes_no(text: str) -> str | None:
    """Return 'yes', 'no', or None if unclear."""
    text_lower = text.strip().lower()
    has_yes = bool(_YES_PATTERN.search(text_lower))
    has_no = bool(_NO_PATTERN.search(text_lower))
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    # Ambiguous — let caller decide (LLM fallback)
    return None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fuzzy option matching
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _fuzzy_match_option(answer: str, options: list[str]) -> str | None:
    """Try to match payer's answer to one of the predefined options.

    Matching hierarchy:
      1. Exact match (case-insensitive)
      2. Answer contains option text
      3. Option text contains answer
      4. None → needs LLM
    """
    norm_answer = _normalize(answer)

    # 1. Exact match
    for opt in options:
        if _normalize(opt) == norm_answer:
            return opt

    # 2. Answer contains option
    for opt in options:
        if _normalize(opt) in norm_answer:
            return opt

    # 3. Option contains answer (for short answers like "Check", "EFT")
    for opt in options:
        if norm_answer in _normalize(opt):
            return opt

    return None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Scenario Engine
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ScenarioEngine:
    """Loads all scenario YAMLs and resolves question flow at runtime."""

    def __init__(self):
        self.scenarios: dict[str, Scenario] = {}
        self.ending_questions: EndingQuestions | None = None
        self.common_questions: dict[str, Question] = {}

    # ── Loading ──

    @classmethod
    def load_all(cls, directory: str) -> "ScenarioEngine":
        """Load all scenario YAML files from a directory."""
        eng = cls()
        dirpath = Path(directory)

        if not dirpath.exists():
            logger.error("Scenario directory not found: %s", directory)
            return eng

        # Load common questions
        common_path = dirpath / "common_questions.yaml"
        if common_path.exists():
            eng._load_common(common_path)

        # Load ending questions
        ending_path = dirpath / "ending_questions.yaml"
        if ending_path.exists():
            eng._load_ending(ending_path)

        # Load all scenario files
        loaded = 0
        for fpath in sorted(dirpath.glob("scenario_*.yaml")):
            try:
                eng._load_scenario(fpath)
                loaded += 1
            except Exception as e:
                logger.error("Failed to load %s: %s", fpath.name, e)

        logger.info("Loaded %d scenarios from %s", loaded, directory)
        return eng

    def _load_common(self, path: Path) -> None:
        with open(path) as f:
            data = yaml.safe_load(f)
        for qid, qdata in data.get("questions", {}).items():
            self.common_questions[qid] = Question(
                id=qid,
                text=qdata.get("text", ""),
                flow=qdata.get("flow", "linear"),
                next=qdata.get("next"),
                options=qdata.get("options"),
                note=qdata.get("note"),
            )

    def _load_ending(self, path: Path) -> None:
        with open(path) as f:
            data = yaml.safe_load(f)
        questions = {}
        q_ids = sorted(data.get("questions", {}).keys())
        for i, qid in enumerate(q_ids):
            qdata = data["questions"][qid]
            next_q = q_ids[i + 1] if i + 1 < len(q_ids) else None
            questions[qid] = Question(
                id=qid,
                text=qdata.get("text", ""),
                flow="linear",
                next=next_q,
            )
        self.ending_questions = EndingQuestions(questions=questions)

    def _load_scenario(self, path: Path) -> None:
        with open(path) as f:
            data = yaml.safe_load(f)

        questions = {}
        for qid, qdata in data.get("questions", {}).items():
            # Normalize options
            options = qdata.get("options")
            if isinstance(options, str):
                options = [o.strip() for o in options.split(",")]
            elif isinstance(options, list):
                options = [str(o) for o in options]

            # Normalize branches (ensure keys are strings)
            branches = qdata.get("branches")
            if branches:
                branches = {str(k).lower() if qdata.get("flow") == "yes_no" else str(k): str(v)
                            for k, v in branches.items()}

            questions[qid] = Question(
                id=qid,
                text=qdata.get("text", ""),
                flow=qdata.get("flow", "linear"),
                next=qdata.get("next"),
                options=options,
                branches=branches,
                condition=qdata.get("condition"),
                note=qdata.get("note"),
            )

        scenario = Scenario(
            id=data["id"],
            scenario_number=data.get("scenario_number", 0),
            name=data.get("name", data["id"]),
            category=data.get("category", ""),
            first_question=data.get("first_question", "Q1"),
            questions=questions,
            common_ref=data.get("common"),
            ending_ref=data.get("ending"),
        )
        self.scenarios[scenario.id] = scenario

    # ── Accessors ──

    def get_scenario(self, scenario_id: str) -> Scenario | None:
        return self.scenarios.get(scenario_id)

    def get_scenario_summaries(self) -> str:
        """Return a formatted string of all scenario IDs and names for LLM classification."""
        lines = []
        for sid, s in sorted(self.scenarios.items(), key=lambda x: x[1].scenario_number):
            lines.append(f"  {s.scenario_number}. {sid} — {s.name} (category: {s.category})")
        return "\n".join(lines)

    def get_ending_questions_list(self) -> list[Question]:
        """Return ordered list of ending questions."""
        if not self.ending_questions:
            return []
        return list(self.ending_questions.questions.values())

    def get_common_question(self, qid: str) -> str:
        """Return the text of a common question by ID (e.g. 'Q1', 'Q2')."""
        q = self.common_questions.get(qid)
        if q:
            return q.text
        return ""

    def get_name_to_id_map(self) -> dict[str, str]:
        """Return mapping from scenario display name → scenario ID.

        Example: "Claim Paid" → "claim_paid"
        Used by scenario_classifier to map embedding labels to YAML IDs.
        """
        return {s.name: s.id for s in self.scenarios.values()}

    def get_question(self, scenario_id: str, q_id: str) -> Question | None:
        """Return a Question object by scenario ID and question ID."""
        scenario = self.get_scenario(scenario_id)
        if not scenario:
            return None
        return scenario.questions.get(q_id)

    def get_branch_descendants(self, scenario_id: str, q_id: str) -> list[str]:
        """Return all question IDs downstream of a branching question.

        Walks ALL branches from q_id and collects every reachable Q ID.
        Used by CorrectionAgent to know which answers to clear when a
        branching question's answer is corrected.

        Example: Q15 branches to Q16 or Q26.
          Q16 → Q17 → ... → Q28
          Q26 → Q27 → Q28 → Q29
        get_branch_descendants("claim_paid", "Q15") returns
          [Q16, Q17, ..., Q26, Q27, Q28, Q29, ...]
        """
        scenario = self.get_scenario(scenario_id)
        if not scenario:
            return []

        question = scenario.questions.get(q_id)
        if not question:
            return []

        descendants = set()
        to_visit = []

        # Collect starting points from all branches
        if question.branches:
            for target in question.branches.values():
                if target and target != ENDING_QUESTIONS_SENTINEL:
                    to_visit.append(target)
        elif question.next and question.next != ENDING_QUESTIONS_SENTINEL:
            to_visit.append(question.next)

        # BFS walk
        while to_visit:
            current = to_visit.pop(0)
            if current in descendants or current == ENDING_QUESTIONS_SENTINEL:
                continue
            if current not in scenario.questions:
                continue
            descendants.add(current)
            q = scenario.questions[current]
            if q.branches:
                for target in q.branches.values():
                    if target and target not in descendants:
                        to_visit.append(target)
            elif q.next:
                to_visit.append(q.next)

        return sorted(descendants, key=lambda x: (len(x), x))

    def get_questions_after(self, scenario_id: str, q_id: str, questions_asked: list[str]) -> list[str]:
        """Return question IDs from questions_asked that were asked AFTER q_id."""
        if q_id not in questions_asked:
            return []
        idx = questions_asked.index(q_id)
        return questions_asked[idx + 1:]

    # ── Question flow resolution ──

    async def resolve_next_question(
        self,
        scenario_id: str,
        current_q_id: str,
        payer_response: str,
        llm=None,
    ) -> str | None:
        """Determine the next question ID given the current question and payer's answer.

        Resolution order:
          1. Linear flow → return ``next`` directly
          2. Yes/No flow → regex match → follow branch
          3. Branching flow → exact/fuzzy match → LLM fallback → follow branch
          4. If nothing matches → return None (caller should handle)

        Args:
            scenario_id: The active scenario ID
            current_q_id: Current question being answered
            payer_response: The payer's raw response text
            llm: Optional async LLM for free-text branching fallback

        Returns:
            Next question ID, ENDING_QUESTIONS_SENTINEL, or None
        """
        scenario = self.get_scenario(scenario_id)
        if not scenario:
            logger.warning("Scenario not found: %s", scenario_id)
            return None

        question = scenario.questions.get(current_q_id)
        if not question:
            logger.warning("Question %s not found in %s", current_q_id, scenario_id)
            return None

        # ── LINEAR ──
        if question.flow == "linear":
            logger.info("Linear: %s -> %s", current_q_id, question.next)
            return question.next

        # ── YES/NO ──
        if question.flow == "yes_no":
            if not question.branches:
                logger.warning("yes_no question %s has no branches", current_q_id)
                return question.next

            yn = _classify_yes_no(payer_response)

            if yn is None and llm:
                # Ambiguous — ask LLM
                yn = await self._llm_yes_no(payer_response, question, llm)

            if yn is None:
                # Still unclear — default to "no" branch
                logger.warning("Could not classify yes/no for %s, defaulting to 'no'", current_q_id)
                yn = "no"

            next_q = question.branches.get(yn)
            logger.info("Yes/No: %s (%s) -> %s", current_q_id, yn, next_q)
            return next_q

        # ── BRANCHING (multi-option) ──
        if question.flow == "branching":
            if not question.branches:
                logger.warning("Branching question %s has no branches", current_q_id)
                return question.next

            options = list(question.branches.keys())

            # Step 1: Exact / fuzzy match
            matched = _fuzzy_match_option(payer_response, options)

            # Step 2: LLM fallback
            if matched is None and llm:
                matched = await self._llm_branch_match(payer_response, question, llm)

            # Step 3: Still no match — pick first branch as fallback
            if matched is None:
                logger.warning("No branch match for %s, using first option", current_q_id)
                matched = options[0]

            next_q = question.branches.get(matched)
            logger.info("Branching: %s (%s) -> %s", current_q_id, matched, next_q)
            return next_q

        # Unknown flow type
        logger.warning("Unknown flow type '%s' for %s", question.flow, current_q_id)
        return question.next

    # ── LLM helpers ──

    async def _llm_yes_no(self, payer_response: str, question: Question, llm) -> str | None:
        """Use LLM to determine yes/no when regex is ambiguous."""
        from langchain_core.messages import HumanMessage, SystemMessage

        try:
            result = await llm.ainvoke([
                SystemMessage(content="You classify responses as 'yes' or 'no'. Reply with ONLY 'yes' or 'no'."),
                HumanMessage(content=(
                    f'The question was: "{question.text}"\n'
                    f'The response was: "{payer_response}"\n\n'
                    f'Is this a yes or no? Reply with ONLY "yes" or "no".'
                )),
            ])
            raw = result.content.strip().lower()
            if "yes" in raw:
                return "yes"
            if "no" in raw:
                return "no"
        except Exception as e:
            logger.warning("LLM yes/no classification failed: %s", e)
        return None

    async def _llm_branch_match(self, payer_response: str, question: Question, llm) -> str | None:
        """Use LLM to match free-text answer to one of the branching options."""
        from langchain_core.messages import HumanMessage, SystemMessage

        options = list(question.branches.keys())
        options_text = "\n".join(f"  {i + 1}. {opt}" for i, opt in enumerate(options))

        try:
            result = await llm.ainvoke([
                SystemMessage(content=(
                    "You match a response to the best matching option. "
                    "Reply with ONLY the exact option text, nothing else."
                )),
                HumanMessage(content=(
                    f'Question: "{question.text}"\n'
                    f'Response: "{payer_response}"\n\n'
                    f'Which option best matches?\n{options_text}\n\n'
                    f'Reply with the EXACT option text from the list above.'
                )),
            ])
            raw = result.content.strip().strip("'\"").strip()

            # Try exact match first
            for opt in options:
                if _normalize(raw) == _normalize(opt):
                    return opt

            # Try fuzzy match on LLM output
            matched = _fuzzy_match_option(raw, options)
            if matched:
                return matched

            logger.warning("LLM returned unrecognized option: %s", raw)
        except Exception as e:
            logger.warning("LLM branch classification failed: %s", e)
        return None
