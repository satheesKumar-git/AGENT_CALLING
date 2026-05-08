"""Scenario classifier — embedding similarity + LLM fallback.

Two-step classification:
  1. Embedding cosine similarity (all-MiniLM-L6-v2, <10ms)
     → If score >= threshold AND gap >= gap_threshold → use match directly
  2. LLM fallback with Top-K candidates (only if embedding not confident)
     → Reduces 55 → K candidates for LLM to pick from

Usage:
  classifier = ScenarioClassifier.load("embeddings/")
  result = await classifier.classify("claim was denied as duplicate", llm=llm)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_sentence_model = None


def _get_sentence_model(model_name: str = "all-MiniLM-L6-v2"):
    """Lazy-load SentenceTransformer model."""
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: %s", model_name)
        _sentence_model = SentenceTransformer(model_name)
        logger.info("Embedding model loaded")
    return _sentence_model


class ScenarioClassifier:
    """Embedding-based scenario classifier with LLM fallback."""

    def __init__(
        self,
        embeddings: np.ndarray,
        scenarios: list[str],
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.75,
        gap_threshold: float = 0.03,  # new_change: added gap_threshold parameter
        top_k: int = 5,
    ):
        self.embeddings = embeddings
        self.scenarios = scenarios
        self.model_name = model_name
        self.threshold = threshold
        self.gap_threshold = gap_threshold  # new_change: store gap threshold
        self.top_k = top_k

        if len(scenarios) != len(embeddings):
            raise ValueError(
                f"scenarios ({len(scenarios)}) must match embeddings rows ({len(embeddings)})"
            )

    @classmethod
    def load(
        cls,
        embeddings_dir: str | Path,
        model_name: str | None = None,
        threshold: float | None = None,
        gap_threshold: float | None = None,  # new_change: added gap_threshold to load()
        top_k: int | None = None,
    ) -> "ScenarioClassifier":
        """Load pre-computed embeddings and scenario labels."""
        dirpath = Path(embeddings_dir)

        emb_path = dirpath / "scenario_embeddings.npy"
        labels_path = dirpath / "scenarios.json"

        if not emb_path.exists():
            raise FileNotFoundError(f"Embeddings not found: {emb_path}")
        if not labels_path.exists():
            raise FileNotFoundError(f"Scenario labels not found: {labels_path}")

        embeddings = np.load(emb_path)
        with open(labels_path, encoding="utf-8") as f:
            scenarios = json.load(f)

        _model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        _threshold = threshold if threshold is not None else float(os.getenv("EMBEDDING_THRESHOLD", "0.75"))
        # new_change: load gap threshold from env or default
        _gap_threshold = gap_threshold if gap_threshold is not None else float(os.getenv("EMBEDDING_GAP_THRESHOLD", "0.03"))
        _top_k = top_k if top_k is not None else int(os.getenv("EMBEDDING_TOP_K", "5"))

        logger.info(
            "Loaded %d scenario embeddings (threshold=%.2f, gap=%.2f, top_k=%d, model=%s)",
            len(scenarios), _threshold, _gap_threshold, _top_k, _model_name,
        )
        return cls(embeddings, scenarios, _model_name, _threshold, _gap_threshold, _top_k)

    def _embed_query(self, text: str) -> np.ndarray:
        """Encode query text into embedding vector."""
        model = _get_sentence_model(self.model_name)
        return model.encode(text, normalize_embeddings=True)

    def _cosine_scores(self, query_vec: np.ndarray) -> np.ndarray:
        """Compute cosine similarity against all stored embeddings."""
        return np.dot(self.embeddings, query_vec)

    def _get_top_k(self, scores: np.ndarray, k: int | None = None) -> list[tuple[str, float]]:
        """Return top-k (scenario_name, score) pairs sorted by score descending."""
        k = k or self.top_k
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self.scenarios[i], float(scores[i])) for i in top_indices]

    def classify_embedding_only(self, query: str) -> dict:
        """Step 1: Embedding-only classification.

        Returns:
            {
                "scenario_name": str,
                "score": float,
                "gap": float,              # new_change: gap between top-1 and top-2
                "runner_up": str,           # new_change: second-best scenario name
                "runner_up_score": float,   # new_change: second-best score
                "is_confident": bool,       # new_change: replaces above_threshold
                "top_k": [(name, score)],
                "all_scores": np.ndarray,
            }
        """
        query_vec = self._embed_query(query)
        scores = self._cosine_scores(query_vec)

        # new_change: get top-2 indices for gap calculation
        top_indices = np.argsort(scores)[::-1]
        best_idx = top_indices[0]
        runner_up_idx = top_indices[1]

        best_score = float(scores[best_idx])
        best_name = self.scenarios[best_idx]
        runner_up_score = float(scores[runner_up_idx])
        runner_up_name = self.scenarios[runner_up_idx]
        gap = best_score - runner_up_score

        # new_change: confidence requires BOTH score threshold AND gap threshold
        is_confident = best_score >= self.threshold and gap >= self.gap_threshold

        return {
            "scenario_name": best_name,
            "score": best_score,
            "gap": gap,                       # new_change
            "runner_up": runner_up_name,       # new_change
            "runner_up_score": runner_up_score, # new_change
            "is_confident": is_confident,      # new_change: replaces above_threshold
            "above_threshold": is_confident,   # kept for backward compatibility
            "top_k": self._get_top_k(scores),
            "all_scores": scores,
        }

    async def classify(
        self,
        query: str,
        llm=None,
        name_to_id: dict[str, str] | None = None,
    ) -> dict:
        """Full classification: embedding first → LLM fallback if needed.

        Args:
            query: Payer's claim status text
            llm: Async LangChain LLM for fallback (optional)
            name_to_id: Mapping from scenario name → scenario ID

        Returns:
            {
                "scenario_name": str,
                "scenario_id": str | None,
                "score": float,
                "gap": float,               # new_change
                "method": "embedding" | "llm_fallback" | "embedding_forced",
            }
        """
        result = self.classify_embedding_only(query)

        # new_change: use is_confident (score + gap) instead of just above_threshold
        if result["is_confident"]:
            scenario_name = result["scenario_name"]
            scenario_id = (name_to_id or {}).get(scenario_name)
            # new_change: log includes gap info
            logger.info(
                "Embedding match: %s (score=%.4f, gap=%.4f, threshold=%.2f/%.2f)",
                scenario_name, result["score"], result["gap"],
                self.threshold, self.gap_threshold,
            )
            return {
                "scenario_name": scenario_name,
                "scenario_id": scenario_id,
                "score": result["score"],
                "gap": result["gap"],           # new_change
                "method": "embedding",
            }

        # Step 2: LLM fallback with Top-K
        if llm is None:
            scenario_name = result["scenario_name"]
            scenario_id = (name_to_id or {}).get(scenario_name)
            # new_change: log includes gap info for debugging
            logger.warning(
                "Embedding not confident (score=%.4f, gap=%.4f) but no LLM. "
                "Best: %s, runner-up: %s. Using best match.",
                result["score"], result["gap"],
                scenario_name, result["runner_up"],
            )
            return {
                "scenario_name": scenario_name,
                "scenario_id": scenario_id,
                "score": result["score"],
                "gap": result["gap"],           # new_change
                "method": "embedding_forced",
            }

        top_k = result["top_k"]
        # new_change: log includes gap and runner-up for debugging why fallback was triggered
        logger.info(
            "Embedding not confident (score=%.4f, gap=%.4f, need score>=%.2f AND gap>=%.2f). "
            "Best=%s, runner_up=%s. LLM fallback with Top-%d.",
            result["score"], result["gap"],
            self.threshold, self.gap_threshold,
            result["scenario_name"], result["runner_up"],
            len(top_k),
        )

        llm_result = await self._llm_classify(query, top_k, llm)
        scenario_name = llm_result or result["scenario_name"]
        scenario_id = (name_to_id or {}).get(scenario_name)

        return {
            "scenario_name": scenario_name,
            "scenario_id": scenario_id,
            "score": result["score"],
            "gap": result["gap"],               # new_change
            "method": "llm_fallback",
        }

    async def _llm_classify(
        self, query: str, top_k: list[tuple[str, float]], llm
    ) -> str | None:
        """Ask LLM to pick the best scenario from top-k candidates."""
        from langchain_core.messages import HumanMessage, SystemMessage

        options_text = "\n".join(f"  {i+1}. {name}" for i, (name, _) in enumerate(top_k))
        candidate_names = [name for name, _ in top_k]

        try:
            resp = await llm.ainvoke([
                SystemMessage(content=(
                    "You classify insurance claim statuses into exactly one scenario. "
                    "Reply with ONLY the exact scenario name from the list, nothing else."
                )),
                HumanMessage(content=(
                    f'The insurance representative said: "{query}"\n\n'
                    f"Which scenario best matches? Pick exactly one:\n{options_text}\n\n"
                    f"Reply with the EXACT scenario name from the list above."
                )),
            ])
            raw = resp.content.strip().strip("'\"").strip()

            # Exact match
            for name in candidate_names:
                if name.lower() == raw.lower():
                    logger.info("LLM fallback matched: %s", name)
                    return name

            # Fuzzy match
            raw_lower = raw.lower()
            for name in candidate_names:
                if name.lower() in raw_lower or raw_lower in name.lower():
                    logger.info("LLM fallback fuzzy matched: %s", name)
                    return name

            # new_change: numbered pick fallback (LLM sometimes returns "1" or "3" instead of name)
            if raw.isdigit():
                idx = int(raw) - 1
                if 0 <= idx < len(candidate_names):
                    logger.info("LLM fallback picked by number: %s", candidate_names[idx])
                    return candidate_names[idx]

            logger.warning("LLM returned unrecognized: %s", raw)
            return None

        except Exception as e:
            logger.warning("LLM fallback failed: %s", e)
            return None