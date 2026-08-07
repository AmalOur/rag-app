"""Persistent multi-conversation chat history (data/conversations.json)."""
from __future__ import annotations

import json
import threading
import time
import uuid

from . import config

PATH = config.DATA_DIR / "conversations.json"
_lock = threading.Lock()


def _load() -> dict:
    if PATH.exists():
        try:
            return json.loads(PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save(data: dict) -> None:
    PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _title_from(text: str) -> str:
    t = " ".join(text.strip().split())
    return (t[:46] + "…") if len(t) > 46 else (t or "New chat")


def list_conversations() -> list[dict]:
    data = _load()
    items = [
        {
            "id": c["id"],
            "title": c["title"],
            "updated_at": c["updated_at"],
            "message_count": len(c["messages"]),
        }
        for c in data.values()
    ]
    items.sort(key=lambda c: c["updated_at"], reverse=True)
    return items


def get(conv_id: str) -> dict | None:
    return _load().get(conv_id)


def create(first_message: str | None = None) -> dict:
    with _lock:
        data = _load()
        conv = {
            "id": uuid.uuid4().hex,
            "title": _title_from(first_message) if first_message else "New chat",
            "created_at": time.time(),
            "updated_at": time.time(),
            "messages": [],
        }
        data[conv["id"]] = conv
        _save(data)
        return conv


def append(conv_id: str, role: str, content: str, sources: list | None = None) -> None:
    with _lock:
        data = _load()
        conv = data.get(conv_id)
        if not conv:
            return
        msg = {"role": role, "content": content, "ts": time.time()}
        if sources is not None:
            msg["sources"] = sources
        conv["messages"].append(msg)
        conv["updated_at"] = time.time()
        # Set a real title from the first user message.
        if role == "user" and conv["title"] == "New chat":
            conv["title"] = _title_from(content)
        _save(data)


def rename(conv_id: str, title: str) -> None:
    with _lock:
        data = _load()
        if conv_id in data:
            data[conv_id]["title"] = title.strip()[:80] or "New chat"
            _save(data)


def delete(conv_id: str) -> None:
    with _lock:
        data = _load()
        data.pop(conv_id, None)
        _save(data)


def clear_all() -> None:
    with _lock:
        _save({})


def count() -> int:
    return len(_load())
