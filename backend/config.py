"""App configuration, persisted to data/settings.json.

Two tiers:
  - USER_KEYS  : simple, friendly settings shown in the UI.
  - Everything else in DEFAULTS is PIPELINE config, managed here (not exposed),
    so a non-technical user never has to think about chunk sizes, top-k, the
    embedding model, or the system prompt.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = DATA_DIR / "settings.json"

_lock = threading.Lock()

DEFAULTS = {
    # ---- Friendly, user-facing ----
    "llm_provider": "openrouter",          # "openrouter" or "ollama"
    "openrouter_api_key": "",              # free key, for chat only
    "openrouter_model": "openrouter/free", # chat model
    "ollama_endpoint": "http://localhost:11434",
    "ollama_model": "llama3.2",
    "chat_context": True,                  # remember earlier messages in a chat

    # Embeddings always run locally via Model2Vec (see backend/embeddings.py) —
    # no server, no API key, no provider choice. Fixed by design: it's the only
    # embedding approach fast enough on CPU for large document sets.

    # ---- Pipeline config (hidden from UI, tuned to sensible defaults) ----
    # Curated free chat models shown in the Chat dropdown. Provider is derived
    # from the slug prefix (nvidia / google / openai / poolside). Edit freely.
    "chat_models": [
        {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "name": "Nemotron 3 Ultra 550B A55B"},
        {"id": "nvidia/nemotron-3-super-120b-a12b:free", "name": "Nemotron 3 Super 120B A12B"},
        {"id": "nvidia/nemotron-3-nano-30b-a3b:free", "name": "Nemotron 3 Nano 30B A3B"},
        {"id": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "name": "Nemotron 3 Nano Omni 30B · Reasoning"},
        {"id": "nvidia/nemotron-nano-12b-v2-vl:free", "name": "Nemotron Nano 12B v2 VL"},
        {"id": "poolside/laguna-xs-2.1:free", "name": "Laguna XS 2.1"},
        {"id": "openai/gpt-oss-20b:free", "name": "GPT-OSS 20B"},
        {"id": "google/gemma-4-31b-it:free", "name": "Gemma 4 31B IT"},
        {"id": "google/gemma-4-26b-a4b-it:free", "name": "Gemma 4 26B A4B IT"},
    ],
    "chunk_size": 1200,
    "chunk_overlap": 200,
    "top_k": 8,
    "system_prompt": (
        "You are a helpful assistant that answers using the provided context "
        "from the user's documents. Prefer the context; if the answer isn't "
        "there, say so plainly. Cite the source filenames you used."
    ),
}

# Keys the settings API is allowed to read/write (the friendly subset).
USER_KEYS = {
    "llm_provider",
    "openrouter_api_key",
    "openrouter_model",
    "ollama_endpoint",
    "ollama_model",
    "chat_context",
}


def load_settings() -> dict:
    with _lock:
        data = {}
        if SETTINGS_PATH.exists():
            try:
                data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        return {**DEFAULTS, **data}


def save_settings(updates: dict) -> dict:
    with _lock:
        current = {}
        if SETTINGS_PATH.exists():
            try:
                current = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            except Exception:
                current = {}
        for key, value in updates.items():
            if key in USER_KEYS:
                current[key] = value
        SETTINGS_PATH.write_text(
            json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {**DEFAULTS, **current}