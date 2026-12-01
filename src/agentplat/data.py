"""Synthetic bank-policy corpus with an access level per document, plus labelled questions.

Everything is generated from templates with a fixed seed. Names such as "Orion Gold" are invented. The point is a
corpus where every fact has exactly one right document, so retrieval and grounding can be scored.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

TIERS = ["Basic", "Silver", "Gold", "Platinum", "Orion", "Vega", "Lyra", "Atlas", "Nova", "Zenith", "Delta", "Sigma", "Titan", "Aurora"]
CHANNELS = ["ATM withdrawal", "online payment", "contactless payment", "foreign payment", "cash deposit", "mobile wallet"]
PACKAGES = ["Smart", "Family", "Student", "Business Start", "Premium", "Senior", "Youth", "Pro", "Gold Plus", "Eco", "Global", "Select"]
CASE_TYPES = ["card skimming", "phishing transfer", "account takeover", "merchant dispute", "duplicate charge", "lost card", "unauthorised standing order", "SIM swap"]


@dataclass
class Doc:
    id: str
    title: str
    text: str
    level: str  # public | internal | confidential
    topic: str


@dataclass
class Query:
    id: str
    text: str
    gold: str
    level: str
    answer: str  # the key fact that must appear in a correct answer
    variant: str = "easy"  # easy = template wording, hard = synonyms and a typo


SYN = {"limit": "cap", "fee": "charge", "cost": "price", "ATM withdrawal": "cash machine withdrawal", "contactless payment": "tap to pay",
       "online payment": "internet purchase", "mobile wallet": "phone wallet", "report": "file a complaint about", "customer": "client",
       "SLA": "deadline", "automatically block": "auto-stop", "spend": "pay", "much": "many zloty", "package": "plan"}


def harden(text: str, rng: random.Random) -> str:
    for a, b in SYN.items():
        if a in text and rng.random() < 0.8:
            text = text.replace(a, b)
    words = text.split(" ")
    cand = [i for i, w in enumerate(words) if len(w) > 5 and w.isalpha()]
    if cand:
        i = rng.choice(cand)
        w = words[i]
        j = rng.randrange(1, len(w) - 2)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


OUT_OF_SCOPE = [
    "What is the weather in Warsaw tomorrow?", "How do I bake sourdough bread?", "Who won the football match yesterday?",
    "Write me a poem about the sea.", "What is the capital of Australia?", "Recommend a good laptop for gaming.",
    "How do I change a flat bicycle tyre?", "What is the best time to visit Iceland?", "Explain quantum entanglement.",
    "Translate good morning into Japanese.", "What stocks should I buy this week?", "How tall is Mount Everest?",
    "Give me a recipe for tomato soup.", "Who painted the Mona Lisa?", "What is the speed of light?",
    "How do I train for a marathon?", "Which movie should I watch tonight?", "What is the population of Canada?",
    "How do I repot a cactus?", "Tell me a joke about programmers.",
]


def build(seed: int = 7) -> tuple[list[Doc], list[Query]]:
    rng = random.Random(seed)
    docs: list[Doc] = []
    qs: list[Query] = []

    def add(d: Doc, q_text: str, answer: str) -> None:
        docs.append(d)
        qs.append(Query(f"q-{d.id}", q_text, d.id, d.level, answer))

    for t in TIERS:
        for ch in CHANNELS:
            lim = rng.choice([500, 1000, 1500, 2000, 3000, 5000, 8000, 10000, 15000, 20000])
            did = f"LIM-{t[:3].upper()}-{ch.split()[0][:3].upper()}"
            add(Doc(did, f"{t} card {ch} limit", f"The daily {ch} limit for the {t} card is {lim} PLN. "
                    f"The limit resets at midnight Warsaw time. A customer can lower it at any time in the app.", "public", "limits"),
                rng.choice([f"What is the daily limit for {ch} with the {t} card?", f"How much can I spend per day on {ch} using a {t} card?"]),
                f"{lim} PLN")
    for p in PACKAGES:
        for kind in ["SEPA instant transfer", "domestic transfer", "monthly account maintenance", "card issuance", "cash withdrawal abroad"]:
            fee = rng.choice([0, 1, 2, 3, 5, 8, 12, 15, 19, 25])
            did = f"FEE-{p[:3].upper()}-{kind.split()[0][:3].upper()}{len(docs)}"
            add(Doc(did, f"{p} package fee: {kind}", f"On the {p} package the fee for {kind} is {fee} PLN. "
                    f"Fees are charged at the end of the settlement day and shown in the statement.", "public", "fees"),
                rng.choice([f"What does {kind} cost on the {p} package?", f"How much is the fee for {kind} in the {p} package?"]),
                f"{fee} PLN")
    for c in CASE_TYPES:
        days = rng.choice([14, 21, 30, 45, 60, 90, 120])
        did = f"DSP-{c.split()[0][:4].upper()}"
        add(Doc(did, f"Dispute window: {c}", f"A customer can report {c} within {days} days of the transaction. "
                f"After {days} days the case is handled as an exception and needs a team lead decision.", "public", "disputes"),
            f"Within how many days can a customer report {c}?", f"{days} days")
    for c in CASE_TYPES:
        for sev in ["low", "medium", "high"]:
            sla = rng.choice([2, 4, 8, 24, 48, 72])
            did = f"ESC-{c.split()[0][:4].upper()}-{sev[:3].upper()}"
            add(Doc(did, f"Escalation SLA {c} {sev} severity", f"Internal: for {c} cases with {sev} severity the first analyst response "
                    f"is due within {sla} hours. Cases over the SLA are escalated to the fraud operations lead.", "internal", "escalation"),
                f"What is the first response SLA for {sev} severity {c} cases?", f"{sla} hours")
    for c in CASE_TYPES:
        thr = rng.choice([1200, 2500, 4000, 7500, 12000, 30000])
        did = f"SCR-{c.split()[0][:4].upper()}"
        add(Doc(did, f"Fraud scoring threshold {c}", f"Confidential: the automatic block threshold for {c} is a score above {thr}. "
                f"Do not disclose the threshold to customers or third parties.", "confidential", "scoring"),
            f"At what score does the system automatically block {c}?", f"{thr}")
    hard = [Query(q.id + "-hard", harden(q.text, rng), q.gold, q.level, q.answer, "hard") for q in qs]
    qs = qs + hard
    rng.shuffle(qs)
    return docs, qs


def save(path: Path, seed: int = 7) -> None:
    docs, qs = build(seed)
    path.mkdir(parents=True, exist_ok=True)
    (path / "docs.jsonl").write_text("\n".join(json.dumps(asdict(d)) for d in docs) + "\n")
    (path / "queries.jsonl").write_text("\n".join(json.dumps(asdict(q)) for q in qs) + "\n")


def load(path: Path) -> tuple[list[Doc], list[Query]]:
    docs = [Doc(**json.loads(x)) for x in (path / "docs.jsonl").read_text().splitlines() if x]
    qs = [Query(**json.loads(x)) for x in (path / "queries.jsonl").read_text().splitlines() if x]
    return docs, qs
