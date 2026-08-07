"""Embedding engine: a local, static Model2Vec model.

The app embeds with exactly one model — minishlab/potion-multilingual-128M —
and no other choice is exposed. Static models have no attention layers, so
embedding a chunk is a token-table lookup + pooling, not a transformer forward
pass: several orders of magnitude faster than a transformer encoder on CPU
(measured ~1000x vs. a local Ollama model), at some cost in retrieval quality.
That trade is the right one for corpus-scale ingestion, which is what this app
is tuned for. No server, no API key, no network egress beyond the one-time
model download (cached locally by huggingface_hub after that).
"""
from __future__ import annotations

DEFAULT_MODEL = "minishlab/potion-multilingual-128M"


class EmbedError(Exception):
    pass


def label_for(model: str) -> str:
    return f"{model} (local, static — fast)"


_model2vec_cache: dict[str, object] = {}


class Model2VecEmbedder:
    """Fully local, offline, no-server-required embeddings via Model2Vec."""

    def __init__(self, model_name: str = DEFAULT_MODEL, batch: int = 1024):
        try:
            from model2vec import StaticModel
        except ImportError:
            raise EmbedError(
                "The model2vec package isn't installed. Run: pip install model2vec"
            )
        self.model_name = (model_name or DEFAULT_MODEL).strip()
        self.id = f"model2vec:{self.model_name}"
        self.dim: int | None = None
        self.batch = batch
        if self.model_name not in _model2vec_cache:
            try:
                _model2vec_cache[self.model_name] = StaticModel.from_pretrained(self.model_name)
            except Exception as e:
                raise EmbedError(f"Couldn't load Model2Vec model '{self.model_name}': {e}")
        self._model = _model2vec_cache[self.model_name]

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, batch_size=self.batch)
        out = vecs.tolist()
        if out and self.dim is None:
            self.dim = len(out[0])
        return out
