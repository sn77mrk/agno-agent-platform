"""Knowledge base on Qdrant: dense + sparse named vectors, role-based payload filter, RRF fusion, light reranker."""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models as qm

from .data import Doc
from .text import HashingEmbedder, overlap, sparse_vector, tokens

ROLE_LEVELS: dict[str, list[str]] = {
    "customer": ["public"],
    "employee": ["public", "internal"],
    "analyst": ["public", "internal", "confidential"],
}
Mode = Literal["dense", "sparse", "hybrid"]


@dataclass
class Hit:
    doc_id: str
    title: str
    text: str
    level: str
    score: float
    coverage: float = 0.0


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Greedy sentence packing. Short documents stay one chunk."""
    parts = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    out: list[str] = []
    cur = ""
    for s in parts:
        s = s if s.endswith(".") else s + "."
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out or [text]


class KnowledgeBase:
    def __init__(self, client: QdrantClient | None = None, collection: str = "kb", dim: int = 384) -> None:
        self.client = client or QdrantClient(":memory:")
        self.collection = collection
        self.emb = HashingEmbedder(dim)
        self.dim = dim

    # -- setup -----------------------------------------------------------------
    def ensure(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            vc = info.config.params.vectors
            size = vc["dense"].size if isinstance(vc, dict) else None
            if size != self.dim:
                raise ValueError(f"collection {self.collection!r} has dense size {size}, expected {self.dim}")
            return
        self.client.create_collection(
            self.collection,
            vectors_config={"dense": qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"sparse": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        with warnings.catch_warnings():  # the local (embedded) mode ignores payload indexes; a server uses them
            warnings.simplefilter("ignore")
            self.client.create_payload_index(self.collection, "level", qm.PayloadSchemaType.KEYWORD)

    def ingest(self, docs: list[Doc]) -> int:
        """Idempotent: point ids are derived from (doc id, chunk no), so re-ingesting overwrites."""
        self.ensure()
        pts: list[qm.PointStruct] = []
        for d in docs:
            for n, ch in enumerate(chunk_text(d.text)):
                body = f"{d.title}. {ch}"
                si, sv = sparse_vector(body)
                pid = int.from_bytes(hashlib.blake2b(f"{d.id}:{n}".encode(), digest_size=7).digest(), "big")
                pts.append(qm.PointStruct(
                    id=pid,
                    vector={"dense": self.emb.embed(body), "sparse": qm.SparseVector(indices=si, values=sv)},
                    payload={"doc_id": d.id, "title": d.title, "text": ch, "level": d.level, "topic": d.topic, "chunk": n},
                ))
        for i in range(0, len(pts), 128):
            self.client.upsert(self.collection, pts[i : i + 128])
        return len(pts)

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    # -- search ----------------------------------------------------------------
    def search(self, query: str, role: str = "customer", k: int = 5, mode: Mode = "hybrid", rerank: bool = True,
               min_coverage: float = 0.0) -> list[Hit]:
        levels = ROLE_LEVELS.get(role)
        if levels is None:
            raise ValueError(f"unknown role {role!r}")  # fail closed: unknown role gets nothing
        flt = qm.Filter(must=[qm.FieldCondition(key="level", match=qm.MatchAny(any=levels))])
        pool = max(k * 4, 20) if rerank else k
        dq = self.emb.embed(query)
        si, sv = sparse_vector(query)
        if mode == "dense":
            res = self.client.query_points(self.collection, query=dq, using="dense", query_filter=flt, limit=pool, with_payload=True)
        elif mode == "sparse":
            res = self.client.query_points(self.collection, query=qm.SparseVector(indices=si, values=sv), using="sparse",
                                           query_filter=flt, limit=pool, with_payload=True)
        else:
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    qm.Prefetch(query=dq, using="dense", filter=flt, limit=pool),
                    qm.Prefetch(query=qm.SparseVector(indices=si, values=sv), using="sparse", filter=flt, limit=pool),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF), limit=pool, with_payload=True,
            )
        hits = [Hit(p.payload["doc_id"], p.payload["title"], p.payload["text"], p.payload["level"], float(p.score))
                for p in res.points if p.payload]
        if rerank:
            hits = coverage_rerank(query, hits)
        q = set(tokens(query))
        for h in hits:
            h.coverage = overlap(q, set(tokens(h.title + " " + h.text)))
        hits = [h for h in hits if h.coverage >= min_coverage]  # "nothing relevant" must be possible
        # one hit per document (best chunk)
        seen: set[str] = set()
        out: list[Hit] = []
        for h in hits:
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                out.append(h)
        return out[:k]


def coverage_rerank(query: str, hits: list[Hit]) -> list[Hit]:
    """Re-score the candidate pool by how much of the query's content (words and number-like tokens) a chunk covers.

    Cheap, deterministic stand-in for a cross-encoder. It breaks ties between near-identical template documents
    (same fact, different product name) that fusion alone cannot separate.
    """
    q = set(tokens(query))
    if not q:
        return hits
    rank_bonus = {id(h): 1.0 / (60 + i) for i, h in enumerate(hits)}
    scored = []
    for h in hits:
        cov = overlap(q, set(tokens(h.title + " " + h.text)))
        scored.append((cov + 5 * rank_bonus[id(h)], h))
    scored.sort(key=lambda x: -x[0])
    return [h for _, h in scored]
