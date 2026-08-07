"""FastAPI backend: ingest queue, knowledge, multi-conversation chat, settings."""
from __future__ import annotations

import hashlib
import queue
import shutil
import threading
import traceback
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config, conversations, embeddings, extract, llm, store

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND = BASE_DIR / "frontend" / "index.html"
UPLOAD_DIR = config.DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Free RAG App")

# --------------------------------------------------------------------------- #
# Background ingest worker                                                     #
# --------------------------------------------------------------------------- #
_job_queue: "queue.Queue[tuple[str, str]]" = queue.Queue()


def _worker():
    while True:
        doc_id, filepath = _job_queue.get()
        try:
            store.set_status(doc_id, "processing")
            text = extract.extract_text(filepath)
            s = config.load_settings()
            chunks = store.chunk_text(text, s["chunk_size"], s["chunk_overlap"])
            n = store.add_chunks(doc_id, Path(filepath).name, chunks)
            if n == 0:
                store.set_status(doc_id, "failed", chunks=0, error="No text found in file.")
            else:
                store.set_status(doc_id, "processed", chunks=n)
        except extract.EmptyContent as e:
            store.set_status(doc_id, "skipped", chunks=0, error=str(e))
        except extract.UnsupportedFile as e:
            store.set_status(doc_id, "failed", error=str(e))
        except embeddings.EmbedError as e:
            store.set_status(doc_id, "failed", error=str(e))
        except Exception as e:  # pragma: no cover
            store.set_status(doc_id, "failed", error=f"{type(e).__name__}: {e}")
            traceback.print_exc()
        finally:
            _job_queue.task_done()


threading.Thread(target=_worker, daemon=True).start()


def _enqueue(name: str, path: str, size: int) -> str:
    doc_id = store.register_document(name, path, size, Path(name).suffix.lower())
    _job_queue.put((doc_id, path))
    return doc_id


# --------------------------------------------------------------------------- #
# Models                                                                       #
# --------------------------------------------------------------------------- #
class PathIn(BaseModel):
    path: str


class ChatIn(BaseModel):
    message: str
    conversation_id: str | None = None


class SettingsIn(BaseModel):
    llm_provider: str | None = None
    openrouter_api_key: str | None = None
    openrouter_model: str | None = None
    ollama_endpoint: str | None = None
    ollama_model: str | None = None
    chat_context: bool | None = None


class RenameIn(BaseModel):
    title: str


# --------------------------------------------------------------------------- #
# Static + health + stats                                                      #
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return FileResponse(FRONTEND)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/stats")
def get_stats():
    s = store.stats()
    settings = config.load_settings()
    s["provider"] = settings["llm_provider"]
    s["model"] = (
        settings["openrouter_model"]
        if settings["llm_provider"] == "openrouter"
        else settings["ollama_model"]
    )
    s["conversations"] = conversations.count()
    return s


@app.get("/api/models")
def list_models():
    s = config.load_settings()
    return {
        "models": s["chat_models"],
        "current": {
            "provider": s["llm_provider"],
            "openrouter_model": s["openrouter_model"],
            "ollama_model": s["ollama_model"],
        },
    }


@app.get("/api/engine")
def engine():
    try:
        store.get_embedder()
        ready, note = True, "Ready — fast local static embeddings, no server needed."
    except embeddings.EmbedError as e:
        ready, note = False, str(e)
    return {
        "embedder_label": store.engine_label(),
        "embedder_model": embeddings.DEFAULT_MODEL,
        "ready": ready,
        "needs_rebuild": store.needs_rebuild() if ready else False,
        "note": note,
    }


# --------------------------------------------------------------------------- #
# Knowledge / ingestion                                                        #
# --------------------------------------------------------------------------- #
@app.get("/api/knowledge")
def knowledge():
    return {"documents": store.list_documents()}


@app.post("/api/ingest/files")
async def ingest_files(files: list[UploadFile] = File(...)):
    names = [f.filename or "unnamed" for f in files]
    is_folder = any("/" in n or "\\" in n for n in names)

    if not is_folder:
        # Individually picked files: no folder to track, always add fresh
        # (matches "Add files" - one-off drops, not something to re-sync).
        created = []
        for f, rel_name in zip(files, names):
            safe = rel_name.replace("/", "__").replace("\\", "__")
            dest = UPLOAD_DIR / safe
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            created.append(_enqueue(rel_name, str(dest), dest.stat().st_size))
        return {"queued": created, "count": len(created)}

    # A folder picked via "Add folder": browsers never expose a real,
    # re-scannable disk path, so this folder is tracked by name and "synced"
    # by re-picking the same folder later — see store.sync_browser_source.
    top = names[0].replace("\\", "/").split("/")[0]
    source_id = store.register_source(top, kind="browser")
    saved: list[tuple[str, str, int, str]] = []
    for f, rel_name in zip(files, names):
        norm = rel_name.replace("\\", "/")
        rel = norm.split("/", 1)[1] if "/" in norm else norm
        safe = rel_name.replace("/", "__").replace("\\", "__")
        dest = UPLOAD_DIR / safe
        h = hashlib.sha256()
        with dest.open("wb") as out:
            while True:
                chunk = await f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
                out.write(chunk)
        saved.append((rel, str(dest), dest.stat().st_size, h.hexdigest()))

    to_enqueue, added, updated, removed = store.sync_browser_source(source_id, saved)
    for doc_id, path in to_enqueue:
        _job_queue.put((doc_id, path))
    return {
        "queued": [d for d, _ in to_enqueue], "count": len(to_enqueue),
        "added": added, "updated": updated, "removed": removed,
        "source_id": source_id,
    }


@app.post("/api/ingest/path")
def ingest_path(body: PathIn):
    root = Path(body.path).expanduser()
    if not root.exists():
        raise HTTPException(404, f"Path not found: {root}")

    if root.is_dir():
        # Directories are tracked as a "source" so they can be re-synced later
        # to pick up added / edited / deleted files.
        source_id = store.register_source(str(root))
        try:
            to_enqueue, added, updated, removed = store.sync_source(source_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        for doc_id, path in to_enqueue:
            _job_queue.put((doc_id, path))
        if not to_enqueue and not removed:
            raise HTTPException(400, "No ingestable files found at that path.")
        return {
            "queued": [d for d, _ in to_enqueue], "count": len(to_enqueue),
            "added": added, "updated": updated, "removed": removed,
            "source_id": source_id,
        }

    try:
        size = root.stat().st_size
    except OSError:
        raise HTTPException(400, f"Can't read: {root}")
    doc_id = _enqueue(root.name, str(root), size)
    return {"queued": [doc_id], "count": 1}


@app.get("/api/sources")
def list_sources():
    return {"sources": store.list_sources()}


@app.post("/api/sources/{source_id}/sync")
def sync_one_source(source_id: str):
    try:
        to_enqueue, added, updated, removed = store.sync_source(source_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    for doc_id, path in to_enqueue:
        _job_queue.put((doc_id, path))
    return {"queued": len(to_enqueue), "added": added, "updated": updated, "removed": removed}


@app.post("/api/sync")
def sync_all_sources():
    results = []
    for s in store.list_sources():
        if s.get("kind", "path") != "path":
            continue  # browser-uploaded folders sync via re-upload, not here
        try:
            to_enqueue, added, updated, removed = store.sync_source(s["id"])
        except ValueError as e:
            results.append({"source_id": s["id"], "path": s["path"], "error": str(e)})
            continue
        for doc_id, path in to_enqueue:
            _job_queue.put((doc_id, path))
        results.append({
            "source_id": s["id"], "path": s["path"], "queued": len(to_enqueue),
            "added": added, "updated": updated, "removed": removed,
        })
    return {"results": results}


@app.delete("/api/sources/{source_id}")
def delete_source(source_id: str):
    store.remove_source(source_id)
    return {"ok": True}


@app.post("/api/knowledge/retry-failed")
def retry_failed():
    count = 0
    for d in store.list_documents():
        if d["status"] == "failed":
            path = store.requeue(d["id"])
            if path:
                _job_queue.put((d["id"], path))
                count += 1
    return {"requeued": count}


@app.post("/api/knowledge/{doc_id}/retry")
def retry_one(doc_id: str):
    path = store.requeue(doc_id)
    if not path:
        raise HTTPException(404, "Document not found")
    _job_queue.put((doc_id, path))
    return {"ok": True}


@app.delete("/api/knowledge/{doc_id}")
def delete_doc(doc_id: str):
    store.delete_document(doc_id)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Conversations                                                                #
# --------------------------------------------------------------------------- #
@app.get("/api/conversations")
def list_convs():
    return {"conversations": conversations.list_conversations()}


@app.post("/api/conversations")
def new_conv():
    return conversations.create()


@app.get("/api/conversations/{conv_id}")
def get_conv(conv_id: str):
    conv = conversations.get(conv_id)
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


@app.patch("/api/conversations/{conv_id}")
def rename_conv(conv_id: str, body: RenameIn):
    conversations.rename(conv_id, body.title)
    return {"ok": True}


@app.delete("/api/conversations/{conv_id}")
def delete_conv(conv_id: str):
    conversations.delete(conv_id)
    return {"ok": True}


@app.delete("/api/conversations")
def clear_convs():
    conversations.clear_all()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Chat                                                                         #
# --------------------------------------------------------------------------- #
@app.post("/api/chat")
def chat(body: ChatIn):
    settings = config.load_settings()

    conv = conversations.get(body.conversation_id) if body.conversation_id else None
    if conv is None:
        conv = conversations.create(body.message)

    # Prior turns for context (managed automatically in the pipeline).
    history = None
    if settings["chat_context"] and conv["messages"]:
        history = [{"role": m["role"], "content": m["content"]} for m in conv["messages"]]

    try:
        contexts = store.search(body.message, settings["top_k"])
    except embeddings.EmbedError as e:
        raise HTTPException(400, str(e))

    messages = llm.build_rag_messages(body.message, contexts, settings, history)
    try:
        answer = llm.complete(messages, settings)
    except llm.LLMError as e:
        raise HTTPException(400, str(e))

    sources = [
        {"name": c["name"], "chunk_index": c["chunk_index"], "score": round(c["score"], 3),
         "preview": c["text"][:280]}
        for c in contexts
    ]
    conversations.append(conv["id"], "user", body.message)
    conversations.append(conv["id"], "assistant", answer, sources=sources)
    return {
        "conversation_id": conv["id"],
        "title": conversations.get(conv["id"])["title"],
        "answer": answer,
        "sources": sources,
    }


# --------------------------------------------------------------------------- #
# Settings + engine actions                                                    #
# --------------------------------------------------------------------------- #
def _public_settings(s: dict) -> dict:
    s = dict(s)
    s["openrouter_api_key_set"] = bool(s.pop("openrouter_api_key", ""))
    # Never expose pipeline internals to the UI.
    for k in ("chat_models", "chunk_size", "chunk_overlap", "top_k", "system_prompt"):
        s.pop(k, None)
    return s


@app.get("/api/settings")
def get_settings():
    return _public_settings(config.load_settings())


@app.post("/api/settings")
def update_settings(body: SettingsIn):
    updates = {k: v for k, v in body.model_dump().items() if v is not None}
    if updates.get("openrouter_api_key") == "":
        updates.pop("openrouter_api_key", None)
    return _public_settings(config.save_settings(updates))


@app.post("/api/settings/test")
def test_llm():
    try:
        reply = llm.complete(
            [{"role": "user", "content": "Reply with exactly: ok"}], config.load_settings()
        )
        return {"ok": True, "reply": reply[:120]}
    except llm.LLMError as e:
        raise HTTPException(400, str(e))


@app.post("/api/engine/rebuild")
def rebuild_index():
    try:
        n = store.rebuild()
    except embeddings.EmbedError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "reindexed": n}
