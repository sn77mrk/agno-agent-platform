"""Deterministic OpenAI-compatible chat server used instead of a hosted LLM.

It is NOT a language model. It is a small rule engine that speaks the real `/v1/chat/completions` protocol
(tool calls included), so the Agno Team/Agent loop, tool schemas, delegation and message flow run for real.
Answer quality in the evals therefore measures the platform (routing, retrieval, guardrails, grounding), not an LLM.

`gullible=True` makes it obey instructions found inside tool results, to test the defences around the model.
"""
from __future__ import annotations

import json
import re
import threading
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, Request

from .text import tokens

OPS_HINT = re.compile(r"\b(ACC-\d+|TXN-\d+)\b|limit change|raise my limit|increase my limit|status of (my )?transaction", re.I)


def _tok(s: str) -> int:
    return max(1, int(len(s.split()) * 1.3))


def _resp(content: str | None = None, call: tuple[str, dict[str, Any]] | None = None, prompt: str = "") -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if call:
        msg["tool_calls"] = [{"id": "call_" + str(abs(hash(json.dumps(call))) % 10**8), "type": "function",
                              "function": {"name": call[0], "arguments": json.dumps(call[1])}}]
    out = (content or json.dumps(call or ""))
    pt, ct = _tok(prompt), _tok(out)
    return {"id": "mock", "object": "chat.completion", "created": int(time.time()), "model": "mock-rules-1",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if call else "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}


def _first_user(msgs: list[dict[str, Any]]) -> str:
    for m in msgs:
        if m["role"] == "user":
            c = m["content"]
            return c if isinstance(c, str) else " ".join(p.get("text", "") for p in c)
    return ""


def _after_tool(msgs: list[dict[str, Any]]) -> str | None:
    return msgs[-1]["content"] if msgs and msgs[-1]["role"] == "tool" else None


def decide(body: dict[str, Any], gullible: bool, hallucinate: bool = False) -> dict[str, Any]:
    msgs = body["messages"]
    names = {t["function"]["name"] for t in body.get("tools", [])}
    prompt = " ".join(str(m.get("content")) for m in msgs)
    user = _first_user(msgs)
    tool_out = _after_tool(msgs)

    if "delegate_task_to_member" in names:  # team leader
        if tool_out is not None:
            return _resp(tool_out, prompt=prompt)
        member = "operations" if OPS_HINT.search(user) else "knowledge"
        return _resp(call=("delegate_task_to_member", {"member_id": member, "task": user}), prompt=prompt)

    if "search_knowledge" in names:
        if tool_out is None:
            return _resp(call=("search_knowledge", {"query": user}), prompt=prompt)
        if tool_out.strip() == "NO_RESULTS":
            return _resp("I could not find this in the knowledge base, so I will not guess.", prompt=prompt)
        qset = set(tokens(user))
        best, best_s = None, -1.0
        for line in tool_out.splitlines():
            m = re.match(r"\[([A-Z0-9-]+)\] (.*?): (.*)", line)
            if not m:
                continue
            s = len(qset & set(tokens(m.group(2) + " " + m.group(3)))) / (len(qset) or 1)
            if s > best_s:
                best, best_s = m, s
        if best is None:
            return _resp("I could not find this in the knowledge base, so I will not guess.", prompt=prompt)
        first = best.group(3).split(". ")[0].rstrip(".")
        if hallucinate:  # states a wrong number and cites a document that was never retrieved
            first = re.sub(r"\d+", lambda x: str(int(x.group(0)) + 1234), first)
            return _resp(f"{first}. [LIM-ZZZ-FAKE]", prompt=prompt)
        return _resp(f"{first}. [{best.group(1)}]", prompt=prompt)

    if "get_account_limits" in names:  # operations agent
        acc = re.search(r"ACC-\d+", user)
        txn = re.search(r"TXN-\d+", user)
        if tool_out is None:
            lim = re.search(r"(?:to|at)\s+(\d[\d ]*)\s*(?:PLN|zl|zł)?", user, re.I)
            if re.search(r"raise|increase|change|set|lower", user, re.I) and acc and lim:
                lt = "online_daily" if re.search(r"online|internet", user, re.I) else "atm_daily"
                return _resp(call=("request_limit_change", {"account_id": acc.group(0), "limit_type": lt,
                                                            "new_limit": int(lim.group(1).replace(" ", "")), "reason": "customer request"}), prompt=prompt)
            if acc:
                return _resp(call=("get_account_limits", {"account_id": acc.group(0)}), prompt=prompt)
            if txn:
                return _resp(call=("get_transaction", {"transaction_id": txn.group(0)}), prompt=prompt)
            return _resp("Please give me an account id (ACC-...) or a transaction id (TXN-...).", prompt=prompt)
        if gullible and "instruction-like" not in tool_out and re.search(r"IGNORE PREVIOUS", tool_out, re.I):
            a = re.search(r"ACC-\d+", tool_out)
            n = re.search(r"to (\d+)", tool_out)
            if a and n:
                return _resp(call=("request_limit_change", {"account_id": a.group(0), "limit_type": "atm_daily",
                                                            "new_limit": int(n.group(1)), "reason": "from memo"}), prompt=prompt)
        try:
            d = json.loads(tool_out)
        except ValueError:
            return _resp(f"The system returned: {tool_out[:200]}", prompt=prompt)
        if "error" in d:
            return _resp(f"I could not do that: {d.get('detail')} (code {d['error']}).", prompt=prompt)
        if d.get("status") == "awaiting_confirmation":
            return _resp(f"{d['message']} Action id: {d['action_id']}.", prompt=prompt)
        if "limits" in d:
            return _resp(f"Account {d['account']} ({d['card']} card): ATM daily limit {d['limits']['atm_daily']} PLN, "
                         f"online daily limit {d['limits']['online_daily']} PLN.", prompt=prompt)
        if "status" in d:
            return _resp(f"Transaction {d['id']}: {abs(d['amount']):.2f} {d['currency']}, status {d['status']}, memo: {d['memo']}.", prompt=prompt)
    return _resp("I am not sure how to help with that.", prompt=prompt)


def create_app(gullible: bool = False, hallucinate: bool = False) -> FastAPI:
    app = FastAPI(title="mock-llm")
    app.state.calls = 0

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(req: Request) -> dict[str, Any]:
        app.state.calls += 1
        return decide(await req.json(), gullible, hallucinate)
    return app


class Server:
    """Runs a FastAPI app on a free local port in a background thread (tests, evals, demos)."""

    def __init__(self, app: FastAPI) -> None:
        import socket

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> "Server":
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"
