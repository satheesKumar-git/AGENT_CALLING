#!/usr/bin/env python3
"""Robust model downloader for LLM, STT, TTS (and any HuggingFace model).

All models are stored permanently under ``<PROJECT_ROOT>/models/<category>/``.
If a model is already present, the download is skipped automatically.

To switch to a different model, change the ``repo_id`` in MODEL_REGISTRY below
and re-run.  That's it.

Usage
-----
    python model_downloader.py                       # download all registered models
    python model_downloader.py --only llm            # download only LLM
    python model_downloader.py --only stt tts        # download STT and TTS
    python model_downloader.py --force                # re-download even if present
    python model_downloader.py --list                 # show registered models & status
    python model_downloader.py --add custom my/model  # one-off download without editing the file

Environment
-----------
    HF_TOKEN  — set this if any model requires authentication (gated models).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ─── project paths ───────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
LOCK_DIR = MODELS_DIR / ".locks"

# ─── logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("model_downloader")

# ─── marker files used to detect an already-downloaded model ─────────────────
# If ANY of these exist in the local directory, the model is considered present.
MARKER_FILES = (
    # Standard HuggingFace model files
    "config.json",
    "model.bin",
    "pytorch_model.bin",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "vocab.json",
    # NVIDIA NeMo models (.nemo is a single archive)
    "*.nemo",
    # Kokoro TTS
    "kokoro-v1_0.pth",
    # Sentence-Transformers / Embedding
    "modules.json",
    # ONNX models
    "model.onnx",
    # Chatterbox TTS
    "ve_ckpt.pt",
    "s2a_ckpt.pt",
    "t3_cfg.yaml",
    # Generic safetensors (multi-file models)
    "model-00001-of-*.safetensors",
)


def _check_marker_files(local_dir: Path) -> bool:
    """Check if any marker file exists, supporting glob patterns."""
    if not local_dir.is_dir():
        return False
    for pattern in MARKER_FILES:
        if "*" in pattern:
            # Glob pattern — check if any file matches
            if list(local_dir.glob(pattern)):
                return True
        else:
            if (local_dir / pattern).exists():
                return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL REGISTRY  —  edit this to add / swap / remove models
# ═══════════════════════════════════════════════════════════════════════════════
#
#  Each entry needs:
#     category  — subfolder under models/ (e.g. "llm", "stt", "tts", "embedding")
#     repo_id   — HuggingFace repo  (e.g. "Qwen/Qwen3-8B")
#     desc      — human-readable description (shown in --list)
#     size_hint — approximate download size (shown in --list)
#     revision  — (optional) specific branch / tag / commit
#     allow_patterns — (optional) list of glob patterns to download only certain files
#     ignore_patterns — (optional) list of glob patterns to skip files
#
#  To change a model: just swap the repo_id and re-run the script.
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModelEntry:
    category: str
    repo_id: str
    desc: str = ""
    size_hint: str = ""
    revision: Optional[str] = None
    allow_patterns: Optional[list[str]] = None
    ignore_patterns: Optional[list[str]] = None
    extra: dict = field(default_factory=dict)


MODEL_REGISTRY: list[ModelEntry] = [
    # ── LLM ──────────────────────────────────────────────────────────────
    ModelEntry(
        category="llm",
        repo_id="Qwen/Qwen3-8B",
        desc="Main LLM for agent conversation & tool calling",
        size_hint="~16 GB",
    ),

    # ── STT (Speech-to-Text) ─────────────────────────────────────────────
    # CURRENT — Whisper small.en (fast, lower accuracy)
    # ModelEntry(
    #     category="stt",
    #     repo_id="Systran/faster-whisper-small.en",
    #     desc="[OLD] Whisper small.en — 12% WER, fast",
    #     size_hint="~244 MB",
    # ),

    # NEW — NVIDIA Parakeet TDT 0.6B v2 (#1 on HF ASR leaderboard)
    ModelEntry(
        category="stt",
        repo_id="nvidia/parakeet-tdt-0.6b-v2",
        desc="NVIDIA Parakeet TDT 0.6B v2 — 6.05% WER, RTFx 3380, #1 ASR",
        size_hint="~2.5 GB",
    ),

    # ── TTS (Text-to-Speech) ─────────────────────────────────────────────
    #CURRENT — Kokoro 82M (lightweight, fast)
    ModelEntry(
         category="tts",
         repo_id="hexgrad/Kokoro-82M",
         desc="[OLD] Kokoro 82M — lightweight, ~100ms latency",
         size_hint="~80 MB",
    ),

    # NEW — Chatterbox Turbo by Resemble AI (production-grade, voice cloning)
    #ModelEntry(
        #category="tts",
        #repo_id="ResembleAI/chatterbox",
        #desc="Chatterbox by Resemble AI — beats ElevenLabs, voice cloning, MIT",
       # size_hint="~2 GB",
    #),

    # ── Embedding ────────────────────────────────────────────────────────
    ModelEntry(
        category="embedding",
        repo_id="sentence-transformers/all-MiniLM-L6-v2",
        desc="Scenario classification embeddings (443 questions)",
        size_hint="~80 MB",
        extra={"local_name": "all-MiniLM-L6-v2"},
    ),

    # ── VAD (Voice Activity Detection) ───────────────────────────────────
    # Silero VAD is auto-downloaded by livekit-plugins-silero at runtime
    # (~2 MB, cached in ~/.cache/torch/hub/). No manual download needed.

    # ── STT FALLBACK (keep Whisper as backup) ────────────────────────────
    #ModelEntry(
      #  category="stt-fallback",
      #  repo_id="Systran/faster-whisper-small.en",
      #  desc="Whisper small.en fallback — 12% WER, very fast",
      #  size_hint="~244 MB",
    #),
]


# ═══════════════════════════════════════════════════════════════════════════════
#  Core helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _local_dir_for(entry: ModelEntry) -> Path:
    """``models/<category>/<org>/<model>`` (or ``models/<category>/<model>`` if no org).

    If ``entry.extra["local_name"]`` is set, use that as the folder name instead.
    """
    override = entry.extra.get("local_name")
    if override:
        return MODELS_DIR / entry.category / override
    parts = entry.repo_id.strip("/").split("/")
    return MODELS_DIR / entry.category / Path(*parts)


def _is_downloaded(local_dir: Path) -> bool:
    """True when the directory exists and contains at least one known marker file."""
    return _check_marker_files(local_dir)


def _lock_path(entry: ModelEntry) -> Path:
    tag = hashlib.md5(f"{entry.category}/{entry.repo_id}".encode()).hexdigest()[:12]
    return LOCK_DIR / f"{tag}.lock"


def _acquire_lock(entry: ModelEntry) -> Path:
    """Prevent concurrent downloads of the same model (simple file-lock)."""
    lp = _lock_path(entry)
    lp.parent.mkdir(parents=True, exist_ok=True)
    if lp.exists():
        try:
            info = json.loads(lp.read_text())
            pid = info.get("pid")
            if pid and _pid_alive(pid):
                log.warning(
                    "Another process (pid %s) may be downloading %s — waiting is safest. "
                    "Delete %s to force.",
                    pid, entry.repo_id, lp,
                )
        except Exception:
            pass
    lp.write_text(json.dumps({"pid": os.getpid(), "repo": entry.repo_id, "ts": time.time()}))
    return lp


def _release_lock(lp: Path) -> None:
    try:
        lp.unlink(missing_ok=True)
    except OSError:
        pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _get_dir_size(path: Path) -> str:
    """Get human-readable size of a directory."""
    if not path.exists():
        return "0 B"
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if total < 1024:
            return f"{total:.1f} {unit}"
        total /= 1024
    return f"{total:.1f} PB"


# ═══════════════════════════════════════════════════════════════════════════════
#  Download logic
# ═══════════════════════════════════════════════════════════════════════════════

def download_model(entry: ModelEntry, *, force: bool = False) -> bool:
    """Download a single model. Returns True on success or skip, False on failure."""
    local_dir = _local_dir_for(entry)

    if not force and _is_downloaded(local_dir):
        size = _get_dir_size(local_dir)
        log.info(
            "SKIP  %-45s → %s  (%s, already present)",
            entry.repo_id, local_dir.relative_to(PROJECT_ROOT), size,
        )
        return True

    lock = _acquire_lock(entry)
    try:
        return _do_download(entry, local_dir, force=force)
    finally:
        _release_lock(lock)


def _do_download(entry: ModelEntry, local_dir: Path, *, force: bool) -> bool:
    if local_dir.is_symlink():
        local_dir.unlink()
    local_dir.mkdir(parents=True, exist_ok=True)

    desc = f" ({entry.desc})" if entry.desc else ""
    log.info("DOWNLOADING  %-45s%s", entry.repo_id, desc)
    log.info("  → %s  (expected %s)", local_dir.relative_to(PROJECT_ROOT), entry.size_hint or "unknown size")

    try:
        from huggingface_hub import snapshot_download

        kwargs: dict = dict(
            repo_id=entry.repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        if entry.revision:
            kwargs["revision"] = entry.revision
        if entry.allow_patterns:
            kwargs["allow_patterns"] = entry.allow_patterns
        if entry.ignore_patterns:
            kwargs["ignore_patterns"] = entry.ignore_patterns

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or None
        if token:
            kwargs["token"] = token

        snapshot_download(**kwargs)

        # Verify download completed
        if _is_downloaded(local_dir):
            size = _get_dir_size(local_dir)
            log.info("OK    %-45s ✓  (%s)", entry.repo_id, size)
            return True
        else:
            log.warning(
                "WARN  %-45s — downloaded but no marker files found. "
                "Model may use non-standard layout. Check manually: %s",
                entry.repo_id, local_dir,
            )
            # Still return True — the download itself succeeded
            return True

    except ImportError:
        log.error("huggingface_hub is not installed.  Run:  pip install huggingface-hub")
        return False
    except Exception as exc:
        log.error("FAIL  %-45s — %s", entry.repo_id, exc)
        return False


# ═══════════════════════════════════════════════════════════════════════════════
#  Bulk operations
# ═══════════════════════════════════════════════════════════════════════════════

def download_all(
    *,
    only: list[str] | None = None,
    force: bool = False,
    registry: list[ModelEntry] | None = None,
) -> dict[str, bool]:
    """Download every model in the registry (or a filtered subset).

    Returns ``{repo_id: success_bool}``.
    """
    entries = registry or MODEL_REGISTRY
    if only:
        allowed = {c.lower() for c in only}
        entries = [e for e in entries if e.category.lower() in allowed]

    if not entries:
        log.warning("Nothing to download (check --only filter or MODEL_REGISTRY).")
        return {}

    results: dict[str, bool] = {}
    for entry in entries:
        results[entry.repo_id] = download_model(entry, force=force)

    return results


def list_models(registry: list[ModelEntry] | None = None) -> None:
    """Print all registered models with their download status."""
    entries = registry or MODEL_REGISTRY
    print()
    print(f"{'Category':<14} {'Repo ID':<48} {'Status':<10} {'Size':<12} {'Description'}")
    print("─" * 140)
    for entry in entries:
        local = _local_dir_for(entry)
        present = _is_downloaded(local)
        status = "✓ READY" if present else "✗ MISSING"
        size = _get_dir_size(local) if present else entry.size_hint or "?"
        desc = entry.desc or ""
        print(f"{entry.category:<14} {entry.repo_id:<48} {status:<10} {size:<12} {desc}")
    print()

    # Print total disk usage
    if MODELS_DIR.exists():
        total = _get_dir_size(MODELS_DIR)
        print(f"  Total models/ size: {total}")
        print(f"  Location: {MODELS_DIR}")
    print()


def cleanup_model(category: str, repo_id: str) -> bool:
    """Remove a downloaded model from disk."""
    parts = repo_id.strip("/").split("/")
    local_dir = MODELS_DIR / category / Path(*parts)
    if not local_dir.exists():
        log.info("Nothing to clean: %s", local_dir)
        return True
    size = _get_dir_size(local_dir)
    log.info("Removing %s (%s)", local_dir.relative_to(PROJECT_ROOT), size)
    shutil.rmtree(local_dir)
    return True


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download HuggingFace models into the project's models/ folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--only", nargs="+", metavar="CATEGORY",
        help="Download only these categories (e.g. llm stt tts embedding).",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-download even if the model already exists locally.",
    )
    p.add_argument(
        "--list", action="store_true", dest="list_models",
        help="Show all registered models and their download status, then exit.",
    )
    p.add_argument(
        "--add", nargs=2, metavar=("CATEGORY", "REPO_ID"),
        help="Download a single model on-the-fly without editing the registry "
             "(e.g. --add llm mistralai/Mistral-7B-v0.1).",
    )
    p.add_argument(
        "--clean", nargs=2, metavar=("CATEGORY", "REPO_ID"),
        help="Remove a downloaded model (e.g. --clean llm Qwen/Qwen3-8B).",
    )
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # ── list ──
    if args.list_models:
        list_models()
        return

    # ── clean ──
    if args.clean:
        cleanup_model(args.clean[0], args.clean[1])
        return

    # ── ad-hoc single download ──
    if args.add:
        entry = ModelEntry(category=args.add[0], repo_id=args.add[1])
        ok = download_model(entry, force=args.force)
        sys.exit(0 if ok else 1)

    # ── bulk download ──
    log.info("=" * 65)
    log.info("  ANNEXMED MODEL DOWNLOADER")
    log.info("  Destination : %s/", MODELS_DIR.relative_to(PROJECT_ROOT))
    categories = sorted({e.category for e in MODEL_REGISTRY})
    if args.only:
        categories = [c for c in categories if c in args.only]
    log.info("  Categories  : %s", ", ".join(categories))
    log.info("  Force       : %s", args.force)
    log.info("  Models      : %s", len(MODEL_REGISTRY))
    log.info("=" * 65)

    results = download_all(only=args.only, force=args.force)

    # ── summary ──
    log.info("")
    log.info("=" * 65)
    log.info("  DOWNLOAD SUMMARY")
    log.info("─" * 65)
    for repo_id, ok in results.items():
        icon = "✓ OK    " if ok else "✗ FAILED"
        log.info("  %s  %s", icon, repo_id)
    log.info("=" * 65)

    if not all(results.values()):
        failed = [r for r, ok in results.items() if not ok]
        log.error("Failed downloads: %s", ", ".join(failed))
        sys.exit(1)
    else:
        log.info("  All models ready!")


if __name__ == "__main__":
    main()
