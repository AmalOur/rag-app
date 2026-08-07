# Vault — a local, free RAG app

Run it on your own machine. Point it at files or whole folders, it indexes them,
and you chat with your knowledge base across saved conversations. It stays free:

- **Embeddings** run fully locally via a static [Model2Vec](https://github.com/MinishLab/model2vec)
  model (`minishlab/potion-multilingual-128M`) — no server, no API key, no
  upload, and roughly 1000x faster on CPU than a transformer model, which is
  what makes indexing very large document sets practical.
- **Vector store** is a lightweight local numpy index — no database to set up.
- **Chat model** is an OpenRouter free model *or* a local Ollama model — your choice.
- **Folders you index are tracked**, so you can re-sync later and pick up
  added, edited, and deleted files without re-adding everything by hand.

## Three sections

- **Knowledge** — add files or a folder; watch each document move through
  `queued → processing → processed / failed`. Any file type is handled.
  Documents from a folder are grouped under that folder's name with a
  breadcrumb, rather than one flat list of full paths. Tracked folders get a
  **Sync** button (and a **Sync all**) to re-scan for changes.
- **Chat** — saved conversations in a side rail; each keeps its own context.
  A model dropdown (top of the chat) lets you switch between free models,
  grouped by provider. Answers are rendered as formatted Markdown (tables,
  code blocks, lists, quotes, links) and cite the sources they used.
- **Settings** — pick your free chat model, manage chat memory, and see the
  knowledge engine status.

## Any file type

PDF, DOCX, PPTX, XLSX, TXT/MD, HTML, CSV/JSON/XML, images (OCR), audio
(transcription), EPUB, ZIP, source code, and legacy `.doc/.ppt/.xls` plus
OpenDocument (via LibreOffice). Unknown extensions fall back to text decoding,
so nothing hard-fails an ingest run.

## Quick start

**Requirements:** Python 3.10+. A free OpenRouter key only if you want chat
(indexing needs no key at all — embeddings are fully local).

```bash       
run.bat         # Windows
```

Open **http://localhost:8000** and start adding knowledge right away — no key
needed for indexing. For chat, go to **Settings**, paste your free key from
<https://openrouter.ai/keys>, and click **Test connection** (or switch chat to
a local Ollama model instead).

First run installs `model2vec` from `requirements.txt` and, the first time you
index anything, downloads the embedding model itself (~250MB, cached locally
afterward). The only optional heavy step is LibreOffice, needed only for
legacy `.doc/.ppt/.xls` and OpenDocument files.

## Chat model options (Settings)

- **OpenRouter (default):** free key, model `openrouter/free` (auto-picks a
  working free model). Free tier is rate-limited (~20 req/min, modest daily cap).
- **Ollama (fully local):** install from <https://ollama.com>, `ollama pull llama3.2`,
  set provider to Ollama. This is only for chat — indexing never needs Ollama
  or a key of any kind.

## Chat model picker

The Chat tab has a dropdown of free models, grouped by provider (NVIDIA, Google
Gemma, OpenAI, Poolside) with a colored provider mark next to each. Picking one
sets it as your chat model; there's also an **Auto — free pick** option
(`openrouter/free`) and your local **Ollama** model. The list lives in
`backend/config.py` under `chat_models` — add or remove slugs there.

> These model slugs are new; if one returns an error, confirm it's still listed
> (and free) on openrouter.ai/models and update `chat_models`. The provider
> marks are simple original icons, not official brand logos.

## About the embedding engine (and why it's fixed to one model)

Every document is embedded with **[Model2Vec](https://github.com/MinishLab/model2vec)'s
`minishlab/potion-multilingual-128M`**, a *static* embedding model: there are no
attention layers, so embedding a chunk is a token-table lookup + pooling rather
than a transformer forward pass. Measured on this project: ~2,300 chunks/sec
on CPU, versus ~2/sec for a local transformer model (Ollama's `nomic-embed-text`)
— about 1000x faster, at some cost in retrieval quality versus a full
transformer. That trade is deliberate: it's what makes indexing tens or
hundreds of GB of documents on a laptop actually finish in a reasonable time.

This isn't user-configurable — there's exactly one embedding model, on purpose,
so the index is never accidentally left half-built with two incompatible
vector spaces mixed together. It needs no API key and no server; the model
downloads once (~250MB) on first use and is cached locally after that.

If you ever change `DEFAULT_MODEL` in `backend/embeddings.py`, click
**Rebuild index** in Settings afterwards to re-embed existing documents
consistently.

## Folder sync (change detection)

Any folder you add is remembered as a **tracked folder**, shown in Knowledge
under **Tracked folders**, so later edits — added, changed, or deleted files —
get picked up instead of silently drifting from what's actually on disk.
Detection is always by content hash, not just the modified-time, so touching
a file without changing it is a no-op.

Two ways to add a folder, two ways to sync it:

- **"…or paste a folder path"** (a real path on this machine): the server can
  re-scan it directly. Click **Sync** on that folder's row (or **Sync all**)
  any time after editing files in it.
- **"Add folder"** (the browser folder picker): browsers never hand over a
  real, re-scannable disk path — only a folder name and the file bytes. This
  folder is "synced" by picking **Add folder** again and re-selecting the same
  folder; the app diffs the new upload against what it already indexed for
  that folder (by content hash) and adds/updates/removes accordingly. Its row
  under Tracked folders is marked *(uploaded folder)* and shows "re-add folder
  to sync" instead of a Sync button, since there's nothing to re-scan
  server-side.

Individually added files (via "Add files", or drag-and-drop of loose files)
aren't tracked — each add is always a fresh document, since there's no folder
to diff against.

## Pipeline defaults (managed for you, not in the UI)

Chunk size 1200 / overlap 200 / top-K 5, and a grounded system prompt. Change
them in `backend/config.py` if you want; they're deliberately kept out of the UI.

## Project layout

```
backend/
  main.py           FastAPI: ingest queue, knowledge, sources/sync, chat, conversations, settings
  extract.py        file → text router (all formats)
  store.py          chunking, embedding engine, numpy vector store, rebuild, folder sync
  embeddings.py     Model2Vec embedding engine (fixed, local, no server/key)
  conversations.py  saved chat history
  llm.py            OpenRouter / Ollama chat
  config.py         friendly settings + hidden pipeline config
frontend/index.html dark-theme UI (Knowledge / Chat / Settings)
data/               created at runtime: index, settings, conversations, uploads, tracked sources
```

Delete `data/` to reset everything.
