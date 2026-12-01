"""Tokenisation and hashing helpers shared by the dense and sparse encoders."""
from __future__ import annotations

import hashlib
import math
import re

STOP = frozenset(
    "a an the of to for in on at by is are was were be been and or not with what which who how when where "
    "does do did can could should would i my me we our you your it its this that these those from as if then "
    "than about into per".split()
)
_WORD = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    for suf in ("ing", "ed", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    out = [stem(w) for w in _WORD.findall(text.lower())]
    return [w for w in out if not (drop_stop and w in STOP)]


def h(s: str, mod: int) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") % mod


class HashingEmbedder:
    """Deterministic dense encoder: hashed word unigrams + bigrams + char trigrams, L2-normalised.

    This is NOT a semantic model. It captures lexical overlap in a fixed-size dense vector, which is enough to
    exercise Qdrant end to end without downloading weights. Swap it for a real embedding endpoint in production.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        ws = tokens(text)
        feats: list[tuple[str, float]] = [(w, 1.0) for w in ws]
        feats += [(a + "_" + b, 0.7) for a, b in zip(ws, ws[1:])]
        for w in ws:
            p = f"#{w}#"
            feats += [(p[i : i + 3], 0.25) for i in range(len(p) - 2)]
        for f, wt in feats:
            idx = h(f, self.dim)
            sign = 1.0 if h("s" + f, 2) else -1.0
            v[idx] += sign * wt
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]


SPARSE_SPACE = 1 << 20


def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Hashed term-frequency sparse vector; Qdrant applies the IDF modifier server-side."""
    tf: dict[int, float] = {}
    for w in tokens(text):
        i = h(w, SPARSE_SPACE)
        tf[i] = tf.get(i, 0.0) + 1.0
    idx = sorted(tf)
    return idx, [1.0 + math.log(tf[i]) for i in idx]


def near(a: str, b: str) -> bool:
    """True when two words are equal or differ by one edit (substitution, insertion, deletion) or one adjacent swap.
    Only for words of 6+ characters, so short words and numbers must match exactly."""
    if a == b:
        return True
    if min(len(a), len(b)) < 6 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1 :]


def overlap(q: set[str], t: set[str]) -> float:
    """Share of query tokens found in t, tolerant to single typos in long words."""
    if not q:
        return 0.0
    return sum(1 for w in q if w in t or (len(w) >= 6 and any(near(w, x) for x in t))) / len(q)
