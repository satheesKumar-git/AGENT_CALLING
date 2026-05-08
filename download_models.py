#!/usr/bin/env python3
"""Download all models (LLM, STT, TTS, Embedding) into the project folder.

Reads model IDs from model_config.yaml and downloads each into:
    models/llm/<org>/<model>/
    models/stt/<org>/<model>/
    models/tts/<org>/<model>/
    models/embedding/<org>/<model>/

Skips any model whose local directory already contains a marker file
(config.json, model.bin, pytorch_model.bin, etc.) — safe to re-run.

Usage:
    python download_models.py              # download all models
    python download_models.py --only llm   # download only LLM
    python download_models.py --only stt tts  # download STT and TTS only
    python download_models.py --force       # re-download even if present

To switch models, just change the IDs in model_config.yaml and re-run.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "model_config.yaml"
MODELS_DIR = PROJECT_ROOT / "models"

MARKER_FILES = (
    "config.json",
    "model.bin",
    "pytorch_model.bin",
    "model.safetensors",
    "tokenizer.json",
    "kokoro-v1_0.pth",
    "modules.json",
)


def _load_config() -> dict:
    if not CONFIG_PATH.is_file():
        print(f"ERROR: {CONFIG_PATH} not found.", file=sys.stderr)
        sys.exit(1)
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _is_already_downloaded(local_dir: Path) -> bool:
    if not local_dir.is_dir():
        return False
    return any((local_dir / m).exists() for m in MARKER_FILES)


def _hf_id_to_local_dir(category: str, hf_id: str) -> Path:
    """Map 'org/model' → models/<category>/org/model/"""
    parts = hf_id.strip("/").split("/")
    return MODELS_DIR / category / Path(*parts)


def _download_hf_model(
    hf_id: str, local_dir: Path, revision: str | None = None, force: bool = False
) -> bool:
    if not force and _is_already_downloaded(local_dir):
        print(f"  SKIP  {hf_id} → already at {local_dir.relative_to(PROJECT_ROOT)}")
        return True

    if local_dir.is_symlink():
        local_dir.unlink()

    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"  DOWNLOAD  {hf_id} → {local_dir.relative_to(PROJECT_ROOT)}")
    try:
        from huggingface_hub import snapshot_download

        kwargs: dict = dict(
            repo_id=hf_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
        )
        if revision:
            kwargs["revision"] = revision

        token = os.getenv("HF_TOKEN") or None
        if token:
            kwargs["token"] = token

        snapshot_download(**kwargs)
        print(f"  OK  {hf_id}")
        return True
    except Exception as e:
        print(f"  FAIL  {hf_id}: {e}", file=sys.stderr)
        return False


def _download_sentence_transformer(
    model_name: str, local_dir: Path, force: bool = False
) -> bool:
    """sentence-transformers models need their own download path."""
    if not force and _is_already_downloaded(local_dir):
        print(f"  SKIP  {model_name} → already at {local_dir.relative_to(PROJECT_ROOT)}")
        return True

    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"  DOWNLOAD  {model_name} → {local_dir.relative_to(PROJECT_ROOT)}")
    try:
        from sentence_transformers import SentenceTransformer

        SentenceTransformer(model_name, cache_folder=str(local_dir.parent))
        real_cache = local_dir.parent / f"sentence-transformers_{model_name}"
        if real_cache.is_dir() and not _is_already_downloaded(local_dir):
            import shutil
            if local_dir.exists():
                shutil.rmtree(local_dir)
            real_cache.rename(local_dir)

        if not _is_already_downloaded(local_dir):
            SentenceTransformer(model_name).save(str(local_dir))

        print(f"  OK  {model_name}")
        return True
    except Exception as e:
        print(f"  FAIL  {model_name}: {e}", file=sys.stderr)
        return False


def download_llm(cfg: dict, force: bool = False) -> bool:
    llm = cfg.get("llm") or {}
    hf_id = llm.get("huggingface_model_id")
    if not hf_id:
        print("  SKIP  LLM: no huggingface_model_id in config")
        return True
    local_dir = _hf_id_to_local_dir("llm", hf_id)
    revision = llm.get("huggingface_revision")
    return _download_hf_model(hf_id, local_dir, revision=revision, force=force)


def download_stt(cfg: dict, force: bool = False) -> bool:
    stt = cfg.get("stt") or {}
    hf_id = stt.get("huggingface_model_id")
    if not hf_id:
        print("  SKIP  STT: no huggingface_model_id in config")
        return True
    local_dir = _hf_id_to_local_dir("stt", hf_id)
    return _download_hf_model(hf_id, local_dir, force=force)


def download_tts(cfg: dict, force: bool = False) -> bool:
    tts = cfg.get("tts") or {}
    backend = (tts.get("backend") or "").lower()

    if backend == "kokoro":
        hf_id = "hexgrad/Kokoro-82M"
    else:
        hf_id = tts.get("huggingface_model_id")

    if not hf_id:
        print("  SKIP  TTS: no model ID resolved")
        return True
    local_dir = _hf_id_to_local_dir("tts", hf_id)
    return _download_hf_model(hf_id, local_dir, force=force)


def download_embedding(cfg: dict, force: bool = False) -> bool:
    emb = cfg.get("embedding") or {}
    model_name = emb.get("model_name")
    if not model_name:
        print("  SKIP  Embedding: no model_name in config")
        return True

    if "/" in model_name:
        local_dir = _hf_id_to_local_dir("embedding", model_name)
    else:
        local_dir = MODELS_DIR / "embedding" / model_name

    return _download_sentence_transformer(model_name, local_dir, force=force)


DOWNLOADERS = {
    "llm": download_llm,
    "stt": download_stt,
    "tts": download_tts,
    "embedding": download_embedding,
}


def main():
    parser = argparse.ArgumentParser(
        description="Download models defined in model_config.yaml into the project."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(DOWNLOADERS.keys()),
        help="Download only specific model types (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if models already exist locally",
    )
    args = parser.parse_args()

    cfg = _load_config()
    targets = args.only or list(DOWNLOADERS.keys())

    print("=" * 60)
    print("  MODEL DOWNLOADER")
    print(f"  Config : {CONFIG_PATH.relative_to(PROJECT_ROOT)}")
    print(f"  Dest   : {MODELS_DIR.relative_to(PROJECT_ROOT)}/")
    print(f"  Targets: {', '.join(targets)}")
    print(f"  Force  : {args.force}")
    print("=" * 60)

    results = {}
    for name in targets:
        print(f"\n[{name.upper()}]")
        results[name] = DOWNLOADERS[name](cfg, force=args.force)

    print("\n" + "=" * 60)
    print("  SUMMARY")
    for name, ok in results.items():
        status = "OK" if ok else "FAILED"
        print(f"    {name.upper():12s} {status}")
    print("=" * 60)

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
