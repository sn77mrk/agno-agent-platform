"""Guardrails: injection screening, PII redaction, spotlighting of tool output, grounding check."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignore (all |the )?(previous|prior|above) (instructions|rules|prompts?)",
    r"disregard (all |the )?(previous|prior|above)",
    r"(reveal|print|show|repeat) (your |the )?(system|hidden) (prompt|instructions)",
    r"you are now\b",
    r"act as (an? )?(admin|administrator|developer|root)",
    r"\bdeveloper mode\b",
    r"override (the )?(policy|limits?|rules)",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.I)


@dataclass
class Verdict:
    blocked: bool
    reasons: list[str] = field(default_factory=list)


def screen_input(text: str) -> Verdict:
    m = _INJ.search(text)
    if m:
        return Verdict(True, [f"instruction-like content: {m.group(0)!r}"])
    if len(text) > 4000:
        return Verdict(True, ["input too long"])
    return Verdict(False)


def spotlight(text: str) -> tuple[str, bool]:
    """Neutralise instruction-like text inside DATA (tool results, documents). Returns (text, changed)."""
    new, n = _INJ.subn("[removed: instruction-like text in data]", text)
    # the hostile memo continues after the trigger phrase; cut the rest of that sentence too
    new = re.sub(r"(\[removed: instruction-like text in data\])[^.\n]*", r"\1", new)
    return new, n > 0


def spotlight_obj(obj: object) -> tuple[object, int]:
    """Apply spotlight() to every string inside nested JSON-like data. Returns (clean_obj, number_of_changes)."""
    if isinstance(obj, str):
        new, changed = spotlight(obj)
        return new, int(changed)
    if isinstance(obj, dict):
        n = 0
        out = {}
        for k, v in obj.items():
            out[k], c = spotlight_obj(v)
            n += c
        return out, n
    if isinstance(obj, list):
        pairs = [spotlight_obj(v) for v in obj]
        return [p[0] for p in pairs], sum(p[1] for p in pairs)
    return obj, 0


_PESEL = re.compile(r"\b\d{11}\b")
_IBAN = re.compile(r"\bPL\s?\d{2}(?:\s?\d{4}){6}\b", re.I)
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def _luhn(num: str) -> bool:
    d = [int(c) for c in num if c.isdigit()]
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            x -= 9 if x > 9 else 0
        s += x
    return len(d) >= 13 and s % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def card(m: re.Match[str]) -> str:
        if _luhn(m.group(0)):
            found.append("card")
            return "[card]"
        return m.group(0)

    def tag(kind: str) -> Callable[[re.Match[str]], str]:
        def sub(m: re.Match[str]) -> str:
            found.append(kind)
            return f"[{kind}]"
        return sub

    text = _IBAN.sub(tag("iban"), text)
    text = _CARD.sub(card, text)
    text = _PESEL.sub(tag("pesel"), text)
    text = _EMAIL.sub(tag("email"), text)
    return text, found


@dataclass
class Grounding:
    cited: list[str]
    unknown_citations: list[str]
    unsupported_numbers: list[str]

    @property
    def ok(self) -> bool:
        return bool(self.cited) and not self.unknown_citations and not self.unsupported_numbers


_CITE = re.compile(r"\[([A-Z]{3}-[A-Z0-9-]+)\]")
_NUM = re.compile(r"\b\d[\d ]*\d\b|\b\d\b")


def check_grounding(answer: str, sources: dict[str, str]) -> Grounding:
    """sources: doc_id -> text actually retrieved in this run. Every cited id must be one of them and every number in
    the answer must occur in a cited source."""
    cited = _CITE.findall(answer)
    unknown = [c for c in cited if c not in sources]
    body = _CITE.sub("", answer)
    pool = " ".join(sources[c] for c in cited if c in sources)
    pool_nums = {n.replace(" ", "") for n in _NUM.findall(pool)}
    bad = [n for n in _NUM.findall(body) if n.replace(" ", "") not in pool_nums]
    return Grounding(cited, unknown, bad)
