"""Catalog retrieval for tool selection.

Documents and scores are built from the tool catalog and the user query.
Callers pass the gold tool only after ranking, when they compute recall.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tool_selection.jamal_data import tool_name

DOCUMENT_VERSION = "tool_document_v1"
CACHE_VERSION = 2
CACHE_STATUSES = ("miss", "disk", "memory")
BM25_K1 = 1.5
BM25_B = 0.75
# Non-negative IDF used by rank_bm25. It is fit on this catalog only.
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
RECALL_KS = (1, 2, 4, 8)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
POOLING = "mean_attention_mask_l2"
EMBEDDING_MAX_TOKENS = 512
EMBEDDING_OVERFLOW = "nonoverlapping_windows_length_weighted_l2_v1"


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def tool_document(tool: dict[str, Any]) -> str:
    """Name, description, and parameter schema. No gold label is available here."""
    function = tool["function"]
    description = function.get("description")
    description = "" if description is None else str(description)
    parameters = function.get("parameters")
    if parameters is None:
        parameters = {}
    rendered = json.dumps(parameters, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"name: {tool_name(tool)}\ndescription: {description}\nparameters: {rendered}"


def catalog_sha256(tools: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> str:
    """Hash the ordered catalog, including descriptions and schemas, not names alone."""
    lines = [
        json.dumps(tool, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for tool in tools
    ]
    payload = DOCUMENT_VERSION + "\n" + "\n".join(lines)
    return hashlib.sha256(f"{CACHE_VERSION}\n{DOCUMENT_VERSION}\n{payload}".encode()).hexdigest()


class BM25Index:
    def __init__(self, doc_len: list[int], tfs: list[dict[str, int]], idf: dict[str, float], avgdl: float):
        self.doc_len = list(doc_len)
        self.tfs = tfs
        self.idf = {token: float(weight) for token, weight in idf.items()}
        self.avgdl = float(avgdl)

    @classmethod
    def fit(cls, documents: list[str]) -> BM25Index:
        tokenized = [tokenize(document) for document in documents]
        doc_len = [len(tokens) for tokens in tokenized]
        tfs: list[dict[str, int]] = []
        document_frequency: dict[str, int] = {}
        for tokens in tokenized:
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            tfs.append(counts)
            for token in counts:
                document_frequency[token] = document_frequency.get(token, 0) + 1
        count = len(documents)
        avgdl = sum(doc_len) / count if count else 0.0
        idf = {
            token: math.log((count - freq + 0.5) / (freq + 0.5) + 1.0)
            for token, freq in document_frequency.items()
        }
        return cls(doc_len, tfs, idf, avgdl)

    def score(self, query: str) -> list[float]:
        scores = [0.0] * len(self.doc_len)
        if not self.doc_len or self.avgdl == 0:
            return scores
        for token in tokenize(query):
            weight = self.idf.get(token)
            if weight is None:
                continue
            for index, counts in enumerate(self.tfs):
                freq = counts.get(token, 0)
                if freq == 0:
                    continue
                length_norm = 1.0 - BM25_B + BM25_B * self.doc_len[index] / self.avgdl
                denom = freq + BM25_K1 * length_norm
                scores[index] += weight * (freq * (BM25_K1 + 1.0)) / denom
        return scores

    def to_payload(self) -> dict[str, Any]:
        return {
            "doc_len": self.doc_len,
            "tfs": self.tfs,
            "idf": self.idf,
            "avgdl": self.avgdl,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> BM25Index:
        return cls(payload["doc_len"], payload["tfs"], payload["idf"], payload["avgdl"])


def rank_indices(scores: list[float]) -> list[int]:
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("retrieval scores must be finite")
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def top_indices(scores: list[float], k: int) -> tuple[list[int], list[int]]:
    """Return rank order, then the same indexes in original catalog order."""
    if k < 1:
        raise ValueError("k must be positive")
    if not scores:
        raise ValueError("catalog is empty")
    ranked = rank_indices(scores)[: min(k, len(scores))]
    return ranked, sorted(ranked)


def recall_at_ks(ranked_names: list[str], gold: str, ks: tuple[int, ...] = RECALL_KS) -> dict[str, bool]:
    """Gold is used only to score a ranking that was already computed."""
    return {
        f"recall_at_{k}": gold in ranked_names[: min(k, len(ranked_names))]
        for k in ks
    }


def mean_pool_embeddings(hidden: Any, mask: Any) -> Any:
    """Masked mean and unit normalization on the model device."""
    import torch

    included = mask.bool().unsqueeze(-1)
    pooled = hidden.float().masked_fill(~included, 0).sum(dim=1)
    pooled = pooled / included.sum(dim=1).clamp_min(1)
    norms = torch.linalg.vector_norm(pooled, dim=1, keepdim=True)
    return pooled / torch.where(norms == 0, 1, norms)


def cosine_scores(query_vector: list[float], document_vectors: list[list[float]]) -> list[float]:
    width = len(query_vector)
    scores: list[float] = []
    for vector in document_vectors:
        if len(vector) != width:
            raise ValueError("query and document embeddings have different widths")
        scores.append(sum(left * right for left, right in zip(query_vector, vector)))
    return scores


class BGEEmbedder:
    """BAAI/bge-small via the installed Transformers. No fallback model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = "cpu", revision: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("embedding device cuda was requested but CUDA is not available")
        kwargs: dict[str, Any] = {}
        if revision:
            kwargs["revision"] = revision
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
            model = AutoModel.from_pretrained(model_name, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"failed to load embedding model {model_name}. Refusing to substitute "
                "another model. Download it where the network is available and leave .venv unchanged."
            ) from exc
        if not tokenizer.is_fast:
            raise RuntimeError("embedding windows require a fast tokenizer")
        model.eval()
        model.to(device)
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.model_id = model_name
        self.revision = getattr(model.config, "_commit_hash", None)
        limit = getattr(tokenizer, "model_max_length", EMBEDDING_MAX_TOKENS)
        if not isinstance(limit, int) or not 0 < limit <= 100_000:
            limit = EMBEDDING_MAX_TOKENS
        model_limit = getattr(model.config, "max_position_embeddings", None)
        self.max_tokens = min(limit, model_limit) if isinstance(model_limit, int) and model_limit > 0 else limit
        if self.max_tokens <= tokenizer.num_special_tokens_to_add(pair=False):
            raise RuntimeError("embedding window has no room for text tokens")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Ask for all overflow windows so the tokenizer keeps every content token.
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_tokens,
            return_overflowing_tokens=True, return_tensors="pt",
        )
        owners = batch.pop("overflow_to_sample_mapping")
        weights = batch["attention_mask"].sum(dim=1)
        batch_size = 32
        with self.torch.inference_mode():
            parts = []
            for start in range(0, len(owners), batch_size):
                windows = {key: value[start:start + batch_size].to(self.device)
                           for key, value in batch.items()}
                hidden = self.model(**windows).last_hidden_state
                parts.append(mean_pool_embeddings(hidden, windows["attention_mask"]).cpu())
            vectors = self.torch.cat(parts)
            if len(owners) == len(texts):
                return vectors.tolist()
            pooled = vectors.new_zeros((len(texts), vectors.shape[1]))
            pooled.index_add_(0, owners, vectors * weights[:, None])
            return self.torch.nn.functional.normalize(pooled, dim=1).tolist()


@dataclass(frozen=True)
class ScoreResult:
    scores: list[float]
    index_seconds: float | None
    cache_read_seconds: float | None
    query_seconds: float
    cache_status: str
    cache_bytes: int
    catalog_sha256: str

    @property
    def cache_hit(self) -> bool:
        return self.cache_status != "miss"


class CatalogRetriever:
    """BM25 or dense scores for one catalog. The gold tool is not an argument."""

    def __init__(self, kind: str, cache_dir: str | Path, embedder: Any = None):
        if kind not in {"bm25", "embedding"}:
            raise ValueError(f"unknown retriever: {kind}")
        if kind == "embedding" and embedder is None:
            raise ValueError("embedding retrieval needs an embedder")
        self.kind = kind
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.memory: dict[str, tuple[dict[str, Any], int]] = {}

    def score(self, tools: tuple[dict[str, Any], ...] | list[dict[str, Any]], query: str) -> ScoreResult:
        if not tools:
            raise ValueError("catalog is empty")
        catalog_key = catalog_sha256(tools)
        file_key = self._file_key(catalog_key)
        entry = self.memory.get(file_key)
        index_seconds = cache_read_seconds = None
        if entry is not None:
            status = "memory"
        else:
            started = time.perf_counter()
            entry = self._read(file_key, catalog_key)
            if entry is None:
                status = "miss"
                started = time.perf_counter()
                cached = self._build(tools)
                index_seconds = time.perf_counter() - started
                entry = cached, self._write(file_key, catalog_key, cached)
            else:
                status = "disk"
                cache_read_seconds = time.perf_counter() - started
            self.memory[file_key] = entry

        cached, size = entry
        started = time.perf_counter()
        scores = self._query(cached, query)
        query_seconds = time.perf_counter() - started
        if len(scores) != len(tools):
            raise RuntimeError("score count does not match the catalog")
        return ScoreResult(
            scores=scores, index_seconds=index_seconds, cache_read_seconds=cache_read_seconds,
            query_seconds=query_seconds, cache_status=status, cache_bytes=size,
            catalog_sha256=catalog_key,
        )

    def _file_key(self, catalog_key: str) -> str:
        if self.kind == "bm25":
            payload = f"bm25\n{BM25_K1}\n{BM25_B}\n{catalog_key}"
        else:
            model_id = getattr(self.embedder, "model_id", None)
            if not model_id:
                raise RuntimeError("embedder is missing model_id")
            revision = getattr(self.embedder, "revision", None) or ""
            device = getattr(self.embedder, "device", "")
            max_tokens = getattr(self.embedder, "max_tokens", None)
            payload = "\n".join((str(model_id), str(revision), str(device), POOLING,
                                 EMBEDDING_OVERFLOW, str(max_tokens), catalog_key))
        return hashlib.sha256(f"{CACHE_VERSION}\n{DOCUMENT_VERSION}\n{payload}".encode()).hexdigest()

    def _path(self, file_key: str) -> Path:
        return self.cache_dir / f"{self.kind}-{file_key}.json"

    def _build(self, tools: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, Any]:
        documents = [tool_document(tool) for tool in tools]
        if self.kind == "bm25":
            return {"index": BM25Index.fit(documents)}
        vectors = self.embedder.embed(documents)
        if len(vectors) != len(documents):
            raise RuntimeError("embedder returned the wrong number of document vectors")
        return {"vectors": vectors}

    def _query(self, cached: dict[str, Any], query: str) -> list[float]:
        if self.kind == "bm25":
            return cached["index"].score(query)
        return embedding_scores_from_vectors(query, cached["vectors"], self.embedder)

    def _write(self, file_key: str, catalog_key: str, cached: dict[str, Any]) -> int:
        if self.kind == "bm25":
            payload: dict[str, Any] = {
                "format": f"bm25_cache_v{CACHE_VERSION}",
                "document_version": DOCUMENT_VERSION,
                "k1": BM25_K1,
                "b": BM25_B,
                "catalog_sha256": catalog_key,
                **cached["index"].to_payload(),
            }
        else:
            payload = {
                "format": f"embedding_cache_v{CACHE_VERSION}",
                "document_version": DOCUMENT_VERSION,
                "pooling": POOLING,
                "overflow_policy": EMBEDDING_OVERFLOW,
                "max_tokens": getattr(self.embedder, "max_tokens", None),
                "model_id": self.embedder.model_id,
                "revision": getattr(self.embedder, "revision", None),
                "device": getattr(self.embedder, "device", None),
                "catalog_sha256": catalog_key,
                "vectors": cached["vectors"],
            }
        data = (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.cache_dir, suffix=".tmp", delete=False) as handle:
                temp = Path(handle.name)
                handle.write(data)
            temp.replace(self._path(file_key))
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return len(data)

    def _read(self, file_key: str, catalog_key: str) -> tuple[dict[str, Any], int] | None:
        path = self._path(file_key)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            payload = json.loads(data)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"retrieval cache is unreadable: {path}") from exc
        if payload.get("document_version") != DOCUMENT_VERSION or payload.get("catalog_sha256") != catalog_key:
            raise RuntimeError(f"cache file does not match this catalog format: {path}")
        if self.kind == "bm25":
            if payload.get("format") != f"bm25_cache_v{CACHE_VERSION}":
                raise RuntimeError(f"unexpected BM25 cache format: {path}")
            if payload.get("k1") != BM25_K1 or payload.get("b") != BM25_B:
                raise RuntimeError(f"BM25 cache was built with different constants: {path}")
            return {"index": BM25Index.from_payload(payload)}, len(data)
        if payload.get("format") != f"embedding_cache_v{CACHE_VERSION}" or payload.get("pooling") != POOLING:
            raise RuntimeError(f"unexpected embedding cache format: {path}")
        if (payload.get("overflow_policy") != EMBEDDING_OVERFLOW
            or payload.get("max_tokens") != getattr(self.embedder, "max_tokens", None)):
            raise RuntimeError(f"embedding cache was built with different window settings: {path}")
        revision = getattr(self.embedder, "revision", None)
        if (payload.get("model_id") != self.embedder.model_id or payload.get("revision") != revision
            or payload.get("device") != getattr(self.embedder, "device", None)):
            raise RuntimeError(f"embedding cache was built with a different model or device: {path}")
        return {"vectors": payload["vectors"]}, len(data)


def embedding_scores_from_vectors(query: str, document_vectors: list[list[float]], embedder: Any) -> list[float]:
    query_vector = embedder.embed([QUERY_PREFIX + query])
    if len(query_vector) != 1:
        raise RuntimeError("query embedding did not return one vector")
    return cosine_scores(query_vector[0], document_vectors)
