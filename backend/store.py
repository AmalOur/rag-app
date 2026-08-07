"""Chunking, the embedding engine (Model2Vec, local and fixed), a local numpy
vector store, the document registry, and folder change-detection (sync_source).
The index is bound to one embedding space; if the engine changes, rebuild()
re-embeds every stored chunk so queries stay consistent.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import config, embeddings

DATA_DIR = config.DATA_DIR
VEC_PATH = DATA_DIR / "index_vectors.npy"
META_PATH = DATA_DIR / "index_meta.json"
INFO_PATH = DATA_DIR / "index_info.json"
REG_PATH = DATA_DIR / "registry.json"
SRC_PATH = DATA_DIR / "sources.json"

_lock = threading.Lock()
_embedder_cache: dict[tuple, object] = {}


# --------------------------------------------------------------------------- #
# Embedding engine                                                            #
# --------------------------------------------------------------------------- #
def get_embedder():
    if "model2vec" not in _embedder_cache:
        _embedder_cache["model2vec"] = embeddings.Model2VecEmbedder()
    return _embedder_cache["model2vec"]


def engine_label() -> str:
    return embeddings.label_for(embeddings.DEFAULT_MODEL)


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype("float32")


def _embed(texts: list[str]) -> np.ndarray:
    vecs = np.array(get_embedder().embed(texts), dtype="float32")
    return _normalize(vecs)


# --------------------------------------------------------------------------- #
# Chunking                                                                     #
# --------------------------------------------------------------------------- #
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paras:
        if len(buf) + len(para) + 2 <= size:
            buf = f"{buf}\n\n{para}" if buf else para
        else:
            if buf:
                chunks.append(buf)
            if len(para) <= size:
                buf = para
            else:
                for i in range(0, len(para), size - overlap):
                    piece = para[i : i + size].strip()
                    if piece:
                        chunks.append(piece)
                buf = ""
    if buf:
        chunks.append(buf)
    if overlap > 0 and len(chunks) > 1:
        out = [chunks[0]]
        for i in range(1, len(chunks)):
            out.append(f"{chunks[i-1][-overlap:]}\n{chunks[i]}")
        chunks = out
    return chunks


# --------------------------------------------------------------------------- #
# Persistence                                                                  #
# --------------------------------------------------------------------------- #
def _load_index() -> tuple[np.ndarray, list[dict]]:
    if VEC_PATH.exists() and META_PATH.exists():
        vecs = np.load(VEC_PATH)
        metas = json.loads(META_PATH.read_text(encoding="utf-8"))
        if len(metas) == len(vecs):
            return vecs, metas
    return np.zeros((0, 0), dtype="float32"), []


def _save_index(vecs: np.ndarray, metas: list[dict]) -> None:
    np.save(VEC_PATH, vecs)
    META_PATH.write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")


def _load_info() -> dict:
    if INFO_PATH.exists():
        try:
            return json.loads(INFO_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_info(info: dict) -> None:
    INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")


def _load_registry() -> dict:
    if REG_PATH.exists():
        try:
            return json.loads(REG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_registry(reg: dict) -> None:
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_sources() -> dict:
    if SRC_PATH.exists():
        try:
            return json.loads(SRC_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_sources(src: dict) -> None:
    SRC_PATH.write_text(json.dumps(src, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Registry (document lifecycle)                                                #
# --------------------------------------------------------------------------- #
def register_document(
    name: str, path: str, size: int, ext: str,
    source_id: str | None = None, rel_path: str | None = None,
    mtime: float | None = None, file_hash: str | None = None,
) -> str:
    with _lock:
        reg = _load_registry()
        doc_id = uuid.uuid4().hex
        reg[doc_id] = {
            "id": doc_id, "name": name, "path": path, "ext": ext, "size": size,
            "status": "queued", "chunks": 0, "error": None,
            "added_at": time.time(), "updated_at": time.time(),
            "source_id": source_id, "rel_path": rel_path,
            "mtime": mtime, "hash": file_hash,
        }
        _save_registry(reg)
        return doc_id


def set_status(doc_id: str, status: str, chunks: int | None = None, error: str | None = None):
    with _lock:
        reg = _load_registry()
        if doc_id in reg:
            reg[doc_id].update(status=status, updated_at=time.time(), error=error)
            if chunks is not None:
                reg[doc_id]["chunks"] = chunks
            _save_registry(reg)


def requeue(doc_id: str) -> str | None:
    """Reset a document to 'queued' and return its path for reprocessing."""
    with _lock:
        reg = _load_registry()
        d = reg.get(doc_id)
        if not d:
            return None
        d.update(status="queued", error=None, chunks=0, updated_at=time.time())
        _save_registry(reg)
        return d["path"]


def list_documents() -> list[dict]:
    docs = list(_load_registry().values())
    docs.sort(key=lambda d: d["added_at"], reverse=True)
    return docs


def stats() -> dict:
    reg = _load_registry()
    by_status: dict[str, int] = {}
    for d in reg.values():
        by_status[d["status"]] = by_status.get(d["status"], 0) + 1
    return {
        "documents": len(reg),
        "chunks": sum(d.get("chunks", 0) for d in reg.values()),
        "by_status": by_status,
    }


# --------------------------------------------------------------------------- #
# Vector store                                                                 #
# --------------------------------------------------------------------------- #
def add_chunks(doc_id: str, name: str, chunks: list[str]) -> int:
    if not chunks:
        return 0
    new_vecs = _embed(chunks)  # may raise embeddings.EmbedError
    with _lock:
        vecs, metas = _load_index()
        if vecs.shape[0] > 0 and vecs.shape[1] != new_vecs.shape[1]:
            raise embeddings.EmbedError(
                "The embedding model changed since this index was built "
                f"(existing vectors are {vecs.shape[1]}-dim, the current model "
                f"produces {new_vecs.shape[1]}-dim). Click “Rebuild index” "
                "in Settings before adding more documents."
            )
        vecs = new_vecs if vecs.shape[0] == 0 else np.vstack([vecs, new_vecs])
        for i, ch in enumerate(chunks):
            metas.append({"doc_id": doc_id, "name": name, "chunk_index": i, "text": ch})
        _save_index(vecs, metas)
        _save_info({"embedder_id": get_embedder().id, "dim": int(new_vecs.shape[1])})
    return len(chunks)


def delete_document(doc_id: str) -> None:
    with _lock:
        if VEC_PATH.exists() and META_PATH.exists():
            vecs = np.load(VEC_PATH)
            metas = json.loads(META_PATH.read_text(encoding="utf-8"))
            keep = [i for i, m in enumerate(metas) if m["doc_id"] != doc_id]
            vecs = vecs[keep] if keep else np.zeros((0, vecs.shape[1] if vecs.ndim == 2 else 0), dtype="float32")
            _save_index(vecs, [metas[i] for i in keep])
        reg = _load_registry()
        reg.pop(doc_id, None)
        _save_registry(reg)



# --------------------------------------------------------------------------- #
# Sources (tracked folders) + change detection                                #
# --------------------------------------------------------------------------- #
def register_source(path: str, kind: str = "path") -> str:
    """Track a folder so it can be re-synced later.

    kind="path": a real filesystem path the server can re-walk directly
      (dedupes by resolved absolute path).
    kind="browser": a folder picked via the browser's folder input, which
      only ever hands over a name + file bytes, never a live disk path
      (dedupes by that folder name). It's "synced" by re-picking the same
      folder in Add folder — see sync_browser_source.
    """
    resolved = str(Path(path).expanduser().resolve()) if kind == "path" else path
    with _lock:
        src = _load_sources()
        for sid, s in src.items():
            if s["path"] == resolved and s.get("kind", "path") == kind:
                return sid
        sid = uuid.uuid4().hex
        src[sid] = {
            "id": sid, "path": resolved, "kind": kind,
            "added_at": time.time(), "last_synced": None,
        }
        _save_sources(src)
        return sid


def list_sources() -> list[dict]:
    reg = _load_registry()
    counts: dict[str, int] = {}
    for d in reg.values():
        if d.get("source_id"):
            counts[d["source_id"]] = counts.get(d["source_id"], 0) + 1
    out = []
    for s in _load_sources().values():
        s = dict(s)
        s.setdefault("kind", "path")
        s["doc_count"] = counts.get(s["id"], 0)
        out.append(s)
    out.sort(key=lambda s: s["added_at"], reverse=True)
    return out


def remove_source(source_id: str) -> None:
    """Stop tracking a folder. Already-indexed documents are left as-is."""
    with _lock:
        src = _load_sources()
        src.pop(source_id, None)
        _save_sources(src)
        reg = _load_registry()
        changed = False
        for d in reg.values():
            if d.get("source_id") == source_id:
                d["source_id"] = None
                changed = True
        if changed:
            _save_registry(reg)


def _hash_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_source(source_id: str) -> tuple[list[tuple[str, str]], int, int, int]:
    """Diff a tracked folder against the index.

    New files are registered, changed files (by content hash) are re-registered
    and their old chunks dropped, and files no longer on disk are removed from
    the index entirely. Unchanged files are skipped via a cheap size+mtime
    check before falling back to hashing.

    Returns (to_enqueue, added, updated, removed); to_enqueue is a list of
    (doc_id, path) ready to hand to the ingest worker.
    """
    with _lock:
        s = _load_sources().get(source_id)
    if not s:
        raise ValueError("Unknown source")
    if s.get("kind", "path") != "path":
        raise ValueError(
            "This folder was added by upload, not by path, so it can't be "
            "re-scanned from the server. Click “Add folder” and pick the "
            "same folder again to sync it."
        )
    root = Path(s["path"])
    if not root.exists():
        raise ValueError(f"Folder no longer exists: {root}")

    from . import extract

    on_disk: dict[str, tuple[Path, int, float]] = {}
    for fp in extract.iter_files(root):
        try:
            st = fp.stat()
        except OSError:
            continue
        rel = str(fp.relative_to(root))
        on_disk[rel] = (fp, st.st_size, st.st_mtime)

    with _lock:
        reg = _load_registry()
    existing = {
        d["rel_path"]: d for d in reg.values()
        if d.get("source_id") == source_id and d.get("rel_path")
    }

    to_enqueue: list[tuple[str, str]] = []
    added = updated = removed = 0

    for rel, (fp, size, mtime) in on_disk.items():
        prev = existing.get(rel)
        if prev is not None and prev.get("mtime") == mtime and prev.get("size") == size:
            continue  # cheap check: unchanged
        try:
            file_hash = _hash_file(fp)
        except OSError:
            continue
        if prev is None:
            doc_id = register_document(
                rel, str(fp), size, fp.suffix.lower(),
                source_id=source_id, rel_path=rel, mtime=mtime, file_hash=file_hash,
            )
            to_enqueue.append((doc_id, str(fp)))
            added += 1
        elif file_hash == prev.get("hash"):
            # touched (mtime/size drifted) but content is identical
            with _lock:
                reg = _load_registry()
                if prev["id"] in reg:
                    reg[prev["id"]].update(mtime=mtime, size=size)
                    _save_registry(reg)
        else:
            delete_document(prev["id"])
            doc_id = register_document(
                rel, str(fp), size, fp.suffix.lower(),
                source_id=source_id, rel_path=rel, mtime=mtime, file_hash=file_hash,
            )
            to_enqueue.append((doc_id, str(fp)))
            updated += 1

    for rel, prev in existing.items():
        if rel not in on_disk:
            delete_document(prev["id"])
            removed += 1

    with _lock:
        src = _load_sources()
        if source_id in src:
            src[source_id]["last_synced"] = time.time()
            _save_sources(src)

    return to_enqueue, added, updated, removed


def sync_browser_source(
    source_id: str, uploaded: list[tuple[str, str, int, str]]
) -> tuple[list[tuple[str, str]], int, int, int]:
    """Diff a browser-uploaded folder batch against the index.

    Browsers never expose a real, re-scannable folder path, so this is driven
    by whatever was just uploaded rather than a filesystem walk: every file in
    `uploaded` (rel_path, saved_path, size, content_hash) is compared by
    content hash against what's already indexed for this source, and any
    previously-indexed file absent from this batch is treated as deleted.
    Re-uploading the same folder (Add folder -> pick it again) is how you
    "sync" a browser-added folder.
    """
    with _lock:
        reg = _load_registry()
    existing = {
        d["rel_path"]: d for d in reg.values()
        if d.get("source_id") == source_id and d.get("rel_path")
    }

    seen: set[str] = set()
    to_enqueue: list[tuple[str, str]] = []
    added = updated = removed = 0

    for rel, dest, size, file_hash in uploaded:
        seen.add(rel)
        prev = existing.get(rel)
        if prev is None:
            doc_id = register_document(
                rel, dest, size, Path(rel).suffix.lower(),
                source_id=source_id, rel_path=rel, file_hash=file_hash,
            )
            to_enqueue.append((doc_id, dest))
            added += 1
        elif file_hash != prev.get("hash"):
            delete_document(prev["id"])
            doc_id = register_document(
                rel, dest, size, Path(rel).suffix.lower(),
                source_id=source_id, rel_path=rel, file_hash=file_hash,
            )
            to_enqueue.append((doc_id, dest))
            updated += 1
        # else: identical content already indexed, nothing to do.

    for rel, prev in existing.items():
        if rel not in seen:
            delete_document(prev["id"])
            removed += 1

    with _lock:
        src = _load_sources()
        if source_id in src:
            src[source_id]["last_synced"] = time.time()
            _save_sources(src)

    return to_enqueue, added, updated, removed


def needs_rebuild() -> bool:
    info = _load_info()
    if not info:
        return False
    try:
        return info.get("embedder_id") != get_embedder().id
    except embeddings.EmbedError:
        return False


def rebuild() -> int:
    """Re-embed every stored chunk with the current engine (from saved text)."""
    with _lock:
        if not META_PATH.exists():
            return 0
        metas = json.loads(META_PATH.read_text(encoding="utf-8"))
    if not metas:
        return 0
    texts = [m["text"] for m in metas]
    new_vecs = _embed(texts)
    with _lock:
        _save_index(new_vecs, metas)
        _save_info({"embedder_id": get_embedder().id, "dim": int(new_vecs.shape[1])})
    return len(metas)


def search(query: str, top_k: int) -> list[dict]:
    with _lock:
        if not VEC_PATH.exists() or not META_PATH.exists():
            return []
        vecs = np.load(VEC_PATH)
        metas = json.loads(META_PATH.read_text(encoding="utf-8"))
    if vecs.shape[0] == 0:
        return []
    if needs_rebuild():
        raise embeddings.EmbedError(
            "The embedding engine changed. Rebuild the index in Settings to search again."
        )
    q = _embed([query])[0]
    sims = vecs @ q
    k = min(top_k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [
        {
            "name": metas[int(i)]["name"],
            "doc_id": metas[int(i)]["doc_id"],
            "chunk_index": metas[int(i)]["chunk_index"],
            "text": metas[int(i)]["text"],
            "score": float(sims[int(i)]),
        }
        for i in idx
    ]
