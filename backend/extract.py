"""Turn (almost) any file into plain text.

Strategy, in order of preference:
  1. Obvious text/code files  -> read directly (fast, no deps).
  2. markitdown               -> PDF, DOCX, PPTX, XLSX, HTML, EPUB, images (OCR),
                                 audio (transcription), CSV/JSON/XML, ZIP, and more.
  3. LibreOffice (if present) -> legacy binaries (.doc, .ppt, .xls) and ODF, by
                                 converting to a modern format first.
  4. Targeted fallbacks       -> .rtf via striprtf.
  5. Last resort              -> decode as text; if it looks binary, mark unsupported.

Nothing hard-crashes: unknown types degrade to a clear "unsupported" error that
the UI surfaces as a failed document, rather than taking down an ingest run.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

# ---- Optional dependencies (import lazily / guarded) ----
try:
    from markitdown import MarkItDown
    _MD = MarkItDown()
except Exception:  # pragma: no cover - markitdown optional at import time
    _MD = None


class UnsupportedFile(Exception):
    pass


class EmptyContent(Exception):
    """Extraction ran but produced no usable text (e.g. an image with no text)."""
    pass


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp"}


# Extensions we can read as plain text directly.
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".text", ".tex",
    ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".conf", ".env", ".properties",
    ".xml", ".html", ".htm", ".xhtml", ".svg",
    ".py", ".pyw", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".java", ".kt", ".kts", ".c", ".h", ".cpp", ".cc", ".hpp", ".cxx",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".m", ".mm",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd",
    ".sql", ".r", ".jl", ".lua", ".pl", ".pm", ".scala", ".clj",
    ".vue", ".svelte", ".astro", ".css", ".scss", ".sass", ".less",
    ".graphql", ".gql", ".proto", ".dockerfile", ".makefile", ".gradle",
    ".srt", ".vtt", ".ics", ".diff", ".patch",
}

# Handled well by markitdown.
MARKITDOWN_EXTS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".epub", ".zip",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp",
    ".mp3", ".wav", ".m4a", ".flac", ".ogg",
    ".msg",
}

# Legacy / ODF formats -> convert with LibreOffice first.
LIBREOFFICE_EXTS = {
    ".doc", ".ppt", ".xls", ".rtf",
    ".odt", ".odp", ".ods", ".odg", ".fodt", ".fodp", ".fods",
    ".pages", ".key", ".numbers", ".wpd", ".pub",
}


def _read_text_file(path: Path) -> str:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return path.read_text(encoding=enc, errors="strict")
        except (UnicodeError, UnicodeDecodeError):
            continue
    # Never fully fail on text: replace undecodable bytes.
    return path.read_text(encoding="utf-8", errors="replace")


def _via_markitdown(path: Path) -> str:
    if _MD is None:
        raise UnsupportedFile("markitdown is not installed")
    result = _MD.convert(str(path))
    text = (result.text_content or "").strip()
    if not text:
        raise EmptyContent("no text extracted")
    return text


def _libreoffice_bin() -> str | None:
    for name in ("libreoffice", "soffice"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _via_libreoffice(path: Path) -> str:
    binary = _libreoffice_bin()
    if not binary:
        raise UnsupportedFile(
            "LibreOffice not found (needed for legacy .doc/.ppt/.xls/ODF). "
            "Install it, or convert the file to a modern format."
        )
    ext = path.suffix.lower()
    # Pick a modern target markitdown can read.
    if ext in {".ppt", ".odp", ".key", ".fodp"}:
        target = "pptx"
    elif ext in {".xls", ".ods", ".numbers", ".fods"}:
        target = "xlsx"
    else:
        target = "docx"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [binary, "--headless", "--convert-to", target, "--outdir", tmp, str(path)],
            check=True,
            timeout=300,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        out = next(Path(tmp).glob(f"*.{target}"), None)
        if out is None:
            raise UnsupportedFile("LibreOffice conversion produced no output")
        return _via_markitdown(out)


def _via_striprtf(path: Path) -> str:
    from striprtf.striprtf import rtf_to_text  # type: ignore

    return rtf_to_text(_read_text_file(path)).strip()


def _looks_like_text(path: Path, sample: int = 4096) -> bool:
    try:
        raw = path.read_bytes()[:sample]
    except Exception:
        return False
    if not raw:
        return False
    if b"\x00" in raw:
        return False
    # Heuristic: mostly printable / whitespace bytes.
    printable = sum(1 for b in raw if 9 <= b <= 13 or 32 <= b <= 126 or b >= 128)
    return printable / len(raw) > 0.85


def extract_text(path: str | Path) -> str:
    """Extract text from a single file, trying every reasonable strategy."""
    path = Path(path)
    if not path.is_file():
        raise UnsupportedFile(f"not a file: {path}")
    ext = path.suffix.lower()

    # 1. Plain text / code.
    if ext in TEXT_EXTS:
        return _read_text_file(path)

    # 2. markitdown-native formats.
    if ext in MARKITDOWN_EXTS:
        try:
            return _via_markitdown(path)
        except EmptyContent:
            if ext in IMAGE_EXTS:
                raise EmptyContent(
                    "No readable text found in this image (OCR may be unavailable)."
                )
            raise EmptyContent("No readable text found in this file.")

    # 3. Legacy office / ODF via LibreOffice.
    if ext in LIBREOFFICE_EXTS:
        if ext == ".rtf":
            try:
                return _via_striprtf(path)
            except Exception:
                pass
        return _via_libreoffice(path)

    # 4. Unknown extension: let markitdown try, then a text-decode fallback.
    if _MD is not None:
        try:
            return _via_markitdown(path)
        except Exception:
            pass
    if _looks_like_text(path):
        return _read_text_file(path)

    raise UnsupportedFile(f"unsupported file type: {ext or '(no extension)'}")


# Files we never want to ingest when walking a folder.
SKIP_NAMES = {".DS_Store", "Thumbs.db", ".gitignore", ".gitkeep"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".idea", ".vscode"}


def iter_files(root: str | Path):
    """Yield every ingestable file under a folder, skipping junk and vcs dirs."""
    root = Path(root)
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name in SKIP_NAMES:
            continue
        yield p
