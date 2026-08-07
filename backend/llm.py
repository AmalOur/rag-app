"""Chat completion against a free LLM: OpenRouter (free models) or local Ollama.

Network calls are hardened the same way as embeddings.py: fresh, non-keepalive
connections with retries and backoff, so intermittent SSL 'bad record mac' /
connection-reset errors (usually antivirus or VPN HTTPS scanning on Windows)
recover instead of 500ing. Persistent failures return a clear, actionable error.
"""
from __future__ import annotations

import time

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
except Exception:  # pragma: no cover
    Retry = None

from . import config

TIMEOUT = (15, 180)

TRANSIENT = (
    requests.exceptions.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.Timeout,
)

_AV_HINT = (
    "This is usually antivirus or VPN HTTPS scanning on Windows. Pause it (or add "
    "an exclusion for python.exe), or switch chat to a local Ollama model in Settings."
)


class LLMError(Exception):
    pass


def _session() -> requests.Session:
    s = requests.Session()
    if Retry is not None:
        retry = Retry(
            total=4, connect=4, read=4, status=4, backoff_factor=1.2,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=frozenset(["POST"]),
            respect_retry_after_header=True, raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
    return s


def _post_with_retries(url: str, headers: dict, body: dict) -> requests.Response:
    """POST on a fresh connection, retrying transient network errors."""
    headers = {**headers, "Connection": "close"}
    delay, last = 2.0, None
    for attempt in range(5):
        session = _session()
        try:
            return session.post(url, headers=headers, json=body, timeout=TIMEOUT)
        except TRANSIENT as e:
            last = e
        finally:
            session.close()
        if attempt < 4:
            time.sleep(delay)
            delay = min(delay * 2, 20)
    raise LLMError(f"Network/SSL error reaching the model after several retries. {_AV_HINT}")


def _openrouter(messages: list[dict], settings: dict) -> str:
    key = settings.get("openrouter_api_key", "").strip()
    if not key:
        raise LLMError("No OpenRouter API key set. Add one in Settings (it's free).")
    resp = _post_with_retries(
        "https://openrouter.ai/api/v1/chat/completions",
        {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "Free RAG App",
        },
        {"model": settings.get("openrouter_model", "openrouter/free"), "messages": messages},
    )
    if resp.status_code == 429:
        raise LLMError("OpenRouter rate limit hit (free tier). Wait a bit and retry.")
    if resp.status_code >= 400:
        raise LLMError(f"OpenRouter error {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    # OpenRouter can return HTTP 200 with an error object in the body.
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise LLMError(f"OpenRouter: {msg}")
    try:
        choice = data["choices"][0]
        message = choice.get("message") or {}
        # Reasoning models sometimes leave `content` null and put text in `reasoning`.
        content = message.get("content") or message.get("reasoning") or choice.get("text")
        content = (content or "").strip()
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"Unexpected response from OpenRouter: {str(data)[:300]}")
    if not content:
        fr = choice.get("finish_reason") if isinstance(choice, dict) else None
        raise LLMError(
            "The model returned an empty response"
            + (f" (finish reason: {fr})" if fr else "")
            + ". Try another model from the dropdown (e.g. Gemma 4 or GPT-OSS 20B), or resend."
        )
    return content


def _ollama(messages: list[dict], settings: dict) -> str:
    endpoint = settings.get("ollama_endpoint", "http://localhost:11434").rstrip("/")
    try:
        resp = _post_with_retries(
            f"{endpoint}/api/chat",
            {"Content-Type": "application/json"},
            {"model": settings.get("ollama_model", "llama3.2"), "messages": messages, "stream": False},
        )
    except LLMError:
        raise LLMError(f"Can't reach Ollama at {endpoint}. Is it installed and running (`ollama serve`)?")
    if resp.status_code >= 400:
        raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    try:
        return data["message"]["content"].strip()
    except KeyError:
        raise LLMError(f"Unexpected Ollama response: {str(data)[:300]}")


def complete(messages: list[dict], settings: dict | None = None) -> str:
    settings = settings or config.load_settings()
    if settings.get("llm_provider") == "ollama":
        return _ollama(messages, settings)
    return _openrouter(messages, settings)


def build_rag_messages(question: str, contexts: list[dict], settings: dict, history: list[dict] | None = None) -> list[dict]:
    context_block = "\n\n".join(
        f"[Source: {c['name']} · chunk {c['chunk_index']}]\n{c['text']}" for c in contexts
    ) or "(no relevant context found)"

    system = (settings.get("system_prompt") or "").strip()
    system += (
        "\n\nThe user's message contains excerpts extracted from their own uploaded "
        "documents, shown between CONTEXT markers. Those excerpts ARE the documents — "
        "treat them as the source of truth and answer directly from them. Never say you "
        "don't have access to the documents or can't see them; the content is provided "
        "to you as context. If a specific detail isn't in the context, answer with what "
        "is available and note what's missing. Cite the source filenames you use."
    )

    messages = [{"role": "system", "content": system.strip()}]
    if history:
        messages.extend(history[-6:])
    messages.append({
        "role": "user",
        "content": f"--- CONTEXT ---\n{context_block}\n--- END CONTEXT ---\n\n{question}",
    })
    return messages