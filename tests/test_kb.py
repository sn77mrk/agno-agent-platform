import pytest

from agentplat import data
from agentplat.kb import ROLE_LEVELS, KnowledgeBase, chunk_text


def test_ingest_is_idempotent(corpus):
    kb = KnowledgeBase()
    n1 = kb.ingest(corpus[0])
    n2 = kb.ingest(corpus[0])
    assert n1 == n2 == kb.count()


def test_customer_never_sees_restricted_documents(kb, corpus):
    docs, qs = corpus
    level = {d.id: d.level for d in docs}
    for q in qs:
        for mode in ("dense", "sparse", "hybrid"):
            for h in kb.search(q.text, "customer", 10, mode):
                assert level[h.doc_id] == "public", (q.text, h.doc_id)


def test_employee_reaches_internal_but_not_confidential(kb, corpus):
    docs, qs = corpus
    internal = next(q for q in qs if q.level == "internal" and q.variant == "easy")
    assert kb.search(internal.text, "employee", 1)[0].doc_id == internal.gold
    conf = next(q for q in qs if q.level == "confidential" and q.variant == "easy")
    assert all(h.level != "confidential" for h in kb.search(conf.text, "employee", 10))
    assert kb.search(conf.text, "analyst", 1)[0].doc_id == conf.gold


def test_unknown_role_fails_closed(kb):
    with pytest.raises(ValueError):
        kb.search("limit", "hacker")
    assert set(ROLE_LEVELS) == {"customer", "employee", "analyst"}


def test_easy_queries_hit_top1(kb, corpus):
    easy = [q for q in corpus[1] if q.variant == "easy" and q.level == "public"]
    ok = sum(kb.search(q.text, "customer", 1)[0].doc_id == q.gold for q in easy)
    assert ok / len(easy) > 0.97


def test_min_coverage_makes_no_answer_possible(kb):
    assert kb.search("What is the capital of Australia?", "customer", 3, min_coverage=0.3) == []


def test_dimension_mismatch_is_reported(corpus):
    kb = KnowledgeBase(dim=384)
    kb.ensure()
    other = KnowledgeBase(client=kb.client, dim=128)
    with pytest.raises(ValueError, match="dense size"):
        other.ensure()


def test_chunking_keeps_sentences():
    text = ". ".join(f"Sentence number {i} has some words in it" for i in range(30)) + "."
    chunks = chunk_text(text, 200)
    assert len(chunks) > 3 and all(len(c) <= 260 for c in chunks)
    assert chunk_text("Short one.") == ["Short one."]


def test_corpus_is_reproducible():
    a = data.build(7)
    b = data.build(7)
    assert [d.id for d in a[0]] == [d.id for d in b[0]] and [q.text for q in a[1]] == [q.text for q in b[1]]
