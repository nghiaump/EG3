"""Bi-encoder wrapper used by every benchmark.

* Queries are prefixed with the model's retrieval instruction; documents are encoded without one.
* A document longer than 1,500 characters is split into consecutive parts (never truncated); the part vectors are summed and
  L2-normalized. Each part, and each query, is limited to 512 tokens at evaluation.
* Embeddings are L2-normalized, so the dot product is the cosine similarity.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np

PART_CHARS = 1500
MAX_TOKENS = 512

#: query instructions by model family (documents are always bare)
INSTRUCTIONS = {
    # Qwen3-Embedding, as in its sentence-transformers configuration (no space after "Query:")
    "qwen": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
    "e5": "Instruct: Given a question, retrieve passages that answer the question\nQuery: ",
    "none": "",
}


def _family(model: str) -> str:
    meta = Path(model) / "meta.json"
    if meta.exists():
        fam = json.loads(meta.read_text()).get("fam")
        if fam in INSTRUCTIONS:
            return fam
    return "qwen" if "qwen3-embedding" in model.lower() else "none"


class Encoder:
    """``model`` is a Hugging Face id or a local sentence-transformers directory (for example a model trained with ``eg3.train``)."""

    def __init__(self, model: str, device: str = "cuda:0", instruction: str | None = None, max_tokens: int = MAX_TOKENS):
        import torch
        from sentence_transformers import SentenceTransformer
        self.torch = torch
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.st = SentenceTransformer(model, device=device, model_kwargs={"dtype": dtype})
        self.st.max_seq_length = max_tokens
        fam = instruction if instruction is not None else _family(model)
        self.prefix = INSTRUCTIONS.get(fam, fam)

    def _raw(self, texts: list[str], bs: int) -> np.ndarray:
        while True:
            try:
                v = self.st.encode(texts, batch_size=bs, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
                return v.float().cpu().numpy()
            except self.torch.OutOfMemoryError:
                if bs <= 1:
                    raise
            gc.collect()
            self.torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            print(f"out of GPU memory: batch size lowered to {bs}", file=sys.stderr, flush=True)

    def queries(self, texts: list[str], bs: int = 64) -> np.ndarray:
        return self._raw([self.prefix + t for t in texts], bs)

    def passages(self, texts: list[str], bs: int = 32) -> np.ndarray:
        """Encode texts as documents without splitting (callers guarantee ≤ ``PART_CHARS`` characters)."""
        order = np.argsort([len(t) for t in texts])
        out = None
        for j in range(0, len(texts), bs * 32):
            ix = order[j:j + bs * 32]
            v = self._raw([texts[k] for k in ix], bs)
            if out is None:
                out = np.zeros((len(texts), v.shape[1]), dtype=np.float32)
            out[ix] = v
        return out

    def documents(self, texts: list[str], bs: int = 32) -> tuple[np.ndarray, int]:
        """Encode documents, splitting each into ``PART_CHARS`` parts; returns (vectors, number of documents split)."""
        parts, owner, n_split = [], [], 0
        for i, t in enumerate(texts):
            t = t or ""
            chunks = [t[j:j + PART_CHARS] for j in range(0, max(1, len(t)), PART_CHARS)]
            n_split += len(chunks) > 1
            parts += chunks
            owner += [i] * len(chunks)
        V = self.passages(parts, bs)
        D = np.zeros((len(texts), V.shape[1]), dtype=np.float32)
        np.add.at(D, np.asarray(owner), V)
        D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
        return D, n_split
