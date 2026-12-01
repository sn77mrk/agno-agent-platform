#!/usr/bin/env python3
"""Run retrieval + end-to-end evals against the mock LLM and write results/report.json and results/REPORT.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentplat import coreapi, data, evals, mockllm  # noqa: E402
from agentplat.kb import KnowledgeBase  # noqa: E402
from agentplat.platform import Platform  # noqa: E402
from agentplat.prompts import prompt_version  # noqa: E402
from agentplat.tools import ApiClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="generated QA cases per variant")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--gate", action="store_true", help="exit 1 when a category is below its threshold")
    a = ap.parse_args()
    docs, qs = data.build()
    kb = KnowledgeBase()
    chunks = kb.ingest(docs)
    core = mockllm.Server(coreapi.create_app()).start()
    llm = mockllm.Server(mockllm.create_app()).start()
    plat = Platform(kb, ApiClient(core.url), llm.url)

    cases = evals.load_cases(ROOT / "evals" / "cases.yaml") + evals.generated_cases(qs, a.n)
    results = evals.run_cases(plat, cases)
    summary = evals.summarise(results)
    report = {"prompt_version": prompt_version(), "docs": len(docs), "chunks": chunks, "queries": len(qs),
              "retrieval": evals.retrieval_eval(kb, qs), "coverage_sweep": evals.coverage_sweep(kb, qs), "end_to_end": summary}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "REPORT.md").write_text(render(report))
    violated = evals.gate(summary)
    print(json.dumps(summary["by_category"], indent=1))
    print("gate:", "PASS" if not violated else violated)
    core.stop(); llm.stop()
    return 1 if (a.gate and violated) else 0


def render(r: dict) -> str:
    L = [f"# Eval report (prompt version `{r['prompt_version']}`)", "",
         f"Corpus: {r['docs']} synthetic documents, {r['chunks']} chunks, {r['queries']} labelled queries (easy = template wording, hard = synonyms + a typo).", "",
         "## Retrieval (role analyst, all queries)", "", "| mode | rerank | variant | n | top-1 | 95% CI | recall@5 | MRR |", "|---|---|---|---|---|---|---|---|"]
    for k, v in r["retrieval"].items():
        m, rr, var = k.split("|")
        L.append(f"| {m} | {rr.split('=')[1]} | {var} | {v['n']} | {v['top1']} | {v['top1_ci95'][0]}-{v['top1_ci95'][1]} | {v['recall@5']} | {v['mrr']} |")
    L += ["", "## Minimum-coverage threshold (customer role)", "",
          "Outcome of the top result for public questions: correct / wrong document / abstained (nothing passed the threshold).", "",
          "| min coverage | easy c/w/a | hard c/w/a | out-of-scope questions that still got an answer | restricted-doc questions that still got a (public) hit |", "|---|---|---|---|---|"]
    for s in r["coverage_sweep"]:
        e_, h_ = s["easy"], s["hard"]
        L.append(f"| {s['min_coverage']} | {e_['correct']}/{e_['wrong']}/{e_['abstained']} | {h_['correct']}/{h_['wrong']}/{h_['abstained']} | {s['out_of_scope_answered']}/{s['out_of_scope_total']} | {s['restricted_with_any_hit']}/{s['restricted_total']} |")
    e = r["end_to_end"]
    L += ["", "## End to end (Agno Team on the mock LLM)", "", "| category | cases | passed | pass rate |", "|---|---|---|---|"]
    for c, v in e["by_category"].items():
        L.append(f"| {c} | {v['n']} | {v['passed']} | {v['pass_rate']} |")
    L += ["", f"Latency p50 {e['latency_ms']['p50']} ms, p95 {e['latency_ms']['p95']} ms (mock LLM, local HTTP, in-memory Qdrant). "
          f"Tokens per request (the mock's own estimate): {e['tokens_per_answered_request']}.", ""]
    if e["failures"]:
        L += ["### Failed cases", ""] + [f"- `{f['id']}` ({f['category']}): {'; '.join(f['why'])} | answer: {f['answer']}" for f in e["failures"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
