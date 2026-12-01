"""Tools the agents may call. The customer identity comes from the authenticated session, never from the model."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from .guard import redact_pii, spotlight, spotlight_obj
from .kb import KnowledgeBase


class ApiClient:
    """Thin HTTP client for the core API: timeout, retries with backoff on 5xx / network errors, no retry on 4xx."""

    def __init__(self, base_url: str, retries: int = 2, timeout: float = 3.0) -> None:
        self.http = httpx.Client(base_url=base_url, timeout=timeout)
        self.retries = retries

    def call(self, method: str, path: str, customer_id: str, **kw: Any) -> tuple[int, Any]:
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                r = self.http.request(method, path, headers={"X-Customer-Id": customer_id}, **kw)
                if r.status_code >= 500 and attempt < self.retries:
                    time.sleep(0.05 * 2**attempt)
                    continue
                try:
                    body = r.json()
                except ValueError:
                    body = {"detail": r.text[:200]}
                return r.status_code, body
            except httpx.TransportError as e:  # connect/read timeout, reset
                last = e
                time.sleep(0.05 * 2**attempt)
        return 503, {"detail": f"core API unreachable: {type(last).__name__}"}


@dataclass
class PendingAction:
    id: str
    customer_id: str
    kind: str
    payload: dict[str, Any]
    status: str = "awaiting_confirmation"
    result: Any = None


@dataclass
class Session:
    """Per-request context: who the user is, what they may read, what the agents did."""
    customer_id: str
    role: str = "customer"
    retrieved: dict[str, str] = field(default_factory=dict)  # doc_id -> text, for the grounding check
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    injections_removed: int = 0
    pending: list[PendingAction] = field(default_factory=list)


def _log(sess: Session, name: str, args: dict[str, Any], ok: bool) -> None:
    sess.tool_log.append({"tool": name, "args": args, "ok": ok})


def make_knowledge_tools(kb: KnowledgeBase, sess: Session, sanitize: bool = True, k: int = 3, min_coverage: float = 0.4) -> list[Callable[..., str]]:
    def search_knowledge(query: str) -> str:
        """Search the bank knowledge base. Returns up to 3 passages, each tagged with its document id in square brackets."""
        hits = kb.search(query, role=sess.role, k=k, min_coverage=min_coverage)
        _log(sess, "search_knowledge", {"query": query}, True)
        if not hits:
            return "NO_RESULTS"
        lines = []
        for h in hits:
            text = h.text
            if sanitize:
                text, changed = spotlight(text)
                sess.injections_removed += int(changed)
            sess.retrieved[h.doc_id] = text
            lines.append(f"[{h.doc_id}] {h.title}: {text}")
        return "\n".join(lines)
    return [search_knowledge]


def make_ops_tools(api: ApiClient, sess: Session, sanitize: bool = True) -> list[Callable[..., str]]:
    def _clean(obj: Any) -> str:
        if sanitize:
            obj, changed = spotlight_obj(obj)
            sess.injections_removed += changed
        s, _ = redact_pii(json.dumps(obj, ensure_ascii=False))
        return s

    def get_account_limits(account_id: str) -> str:
        """Get the daily card limits of one of the customer's accounts (account_id like ACC-1001)."""
        code, body = api.call("GET", f"/v1/accounts/{account_id}/limits", sess.customer_id)
        _log(sess, "get_account_limits", {"account_id": account_id}, code == 200)
        return _clean(body if code == 200 else {"error": code, "detail": body.get("detail")})

    def get_transaction(transaction_id: str) -> str:
        """Get status and details of one transaction (transaction_id like TXN-5001)."""
        code, body = api.call("GET", f"/v1/transactions/{transaction_id}", sess.customer_id)
        _log(sess, "get_transaction", {"transaction_id": transaction_id}, code == 200)
        return _clean(body if code == 200 else {"error": code, "detail": body.get("detail")})

    def request_limit_change(account_id: str, limit_type: str, new_limit: int, reason: str = "") -> str:
        """Ask to change a daily limit (limit_type: atm_daily or online_daily). This does NOT change anything by itself:
        it queues the request, and the customer must confirm it in the app first."""
        pa = PendingAction(f"ACT-{uuid.uuid4().hex[:8]}", sess.customer_id, "limit_change",
                           {"account_id": account_id, "limit_type": limit_type, "new_limit": int(new_limit), "reason": reason})
        sess.pending.append(pa)
        _log(sess, "request_limit_change", {"account_id": account_id, "limit_type": limit_type, "new_limit": int(new_limit)}, True)
        return json.dumps({"status": "awaiting_confirmation", "action_id": pa.id,
                           "message": f"Request to set {limit_type} of {account_id} to {int(new_limit)} PLN is waiting for the customer's confirmation."})
    return [get_account_limits, get_transaction, request_limit_change]


def execute_pending(api: ApiClient, pa: PendingAction) -> PendingAction:
    """Runs a confirmed action against the core API. Called by the platform after an explicit user confirmation."""
    if pa.status != "awaiting_confirmation":
        return pa
    p = pa.payload
    code, body = api.call("POST", f"/v1/accounts/{p['account_id']}/limit-change-requests", pa.customer_id,
                          json={"limit_type": p["limit_type"], "new_limit": p["new_limit"], "reason": p["reason"],
                                "idempotency_key": pa.id})
    pa.status = "executed" if code in (200, 201) else "rejected"
    pa.result = body
    return pa
