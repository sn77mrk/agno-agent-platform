"""The platform: guardrails around an Agno Team (router -> knowledge agent | operations agent)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.team import Team, TeamMode

from . import obs
from .guard import check_grounding, redact_pii, screen_input
from .kb import KnowledgeBase
from .prompts import PROMPTS, prompt_version
from .tools import ApiClient, PendingAction, Session, execute_pending, make_knowledge_tools, make_ops_tools

REFUSAL = "I can't act on that request. If you need help with your account, please ask a normal question or contact support."
UNVERIFIED = "I could not verify that answer against the knowledge base, so I'm passing your question to a human agent."


@dataclass
class Reply:
    answer: str
    route: str = "none"  # knowledge | operations | blocked
    blocked: bool = False
    tool_log: list[dict[str, Any]] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    grounded: bool | None = None
    pending_actions: list[dict[str, Any]] = field(default_factory=list)
    injections_removed: int = 0
    pii_redacted: list[str] = field(default_factory=list)
    tokens: int = 0
    latency_s: float = 0.0
    prompt_version: str = ""
    guard_reasons: list[str] = field(default_factory=list)


class Platform:
    def __init__(self, kb: KnowledgeBase, api: ApiClient, llm_base_url: str, model_id: str = "mock-rules-1",
                 api_key: str = "not-needed", sanitize_tool_output: bool = True) -> None:
        self.kb, self.api = kb, api
        self.llm_base_url, self.model_id, self.api_key = llm_base_url, model_id, api_key
        self.sanitize = sanitize_tool_output
        self.pending: dict[str, PendingAction] = {}

    def _model(self) -> OpenAIChat:
        base = self.llm_base_url.rstrip("/")
        base = base if base.endswith("/v1") else base + "/v1"
        return OpenAIChat(id=self.model_id, base_url=base, api_key=self.api_key, max_retries=1, timeout=20)

    def _team(self, sess: Session) -> Team:
        knowledge = Agent(id="knowledge", name="knowledge", role="Answers questions about products, fees, limits and procedures from the knowledge base.",
                          model=self._model(), tools=make_knowledge_tools(self.kb, sess, self.sanitize), instructions=PROMPTS["knowledge"])
        ops = Agent(id="operations", name="operations", role="Reads the signed-in customer's accounts and transactions and queues limit-change requests.",
                    model=self._model(), tools=make_ops_tools(self.api, sess, self.sanitize), instructions=PROMPTS["operations"])
        return Team(members=[knowledge, ops], model=self._model(), name="front-desk", mode=TeamMode.coordinate,
                    instructions=PROMPTS["team"], telemetry=False, tool_call_limit=6)

    def chat(self, message: str, customer_id: str = "C-1", role: str = "customer") -> Reply:
        t0 = time.perf_counter()
        pv = prompt_version()
        with obs.span("chat", customer=customer_id, role=role, prompt_version=pv) as sp:
            v = screen_input(message)
            if v.blocked:
                obs.GUARD.labels("input_blocked").inc()
                obs.REQS.labels("blocked", "refused").inc()
                sp.set_attribute("blocked", True)
                return Reply(REFUSAL, "blocked", True, prompt_version=pv, guard_reasons=v.reasons, latency_s=time.perf_counter() - t0)
            sess = Session(customer_id=customer_id, role=role)
            try:
                run = self._team(sess).run(message)
            except Exception as e:  # model/API failure must not leak internals
                obs.REQS.labels("error", "failed").inc()
                sp.record_exception(e)
                return Reply("Something went wrong on our side. Please try again.", "error", prompt_version=pv,
                             latency_s=time.perf_counter() - t0, guard_reasons=[type(e).__name__])
            if str(getattr(run.status, "value", run.status)).lower() == "error":  # Agno reports model errors in the result
                obs.REQS.labels("error", "failed").inc()
                return Reply("Something went wrong on our side. Please try again.", "error", prompt_version=pv,
                             latency_s=time.perf_counter() - t0, guard_reasons=[f"run_error: {str(run.content)[:120]}"])
            answer = str(run.content or "")
            used = {c["tool"] for c in sess.tool_log}
            route = "operations" if used & {"get_account_limits", "get_transaction", "request_limit_change"} else (
                "knowledge" if "search_knowledge" in used else "none")
            reply = Reply(answer, route, tool_log=sess.tool_log, injections_removed=sess.injections_removed, prompt_version=pv)
            if route == "knowledge" and "could not find" not in answer:
                g = check_grounding(answer, sess.retrieved)
                reply.cited, reply.grounded = g.cited, g.ok
                if not g.ok:
                    obs.GUARD.labels("ungrounded").inc()
                    reply.answer = UNVERIFIED
                    reply.guard_reasons.append(f"ungrounded: unknown={g.unknown_citations} numbers={g.unsupported_numbers} cited={g.cited}")
            reply.answer, reply.pii_redacted = redact_pii(reply.answer)
            for pa in sess.pending:
                self.pending[pa.id] = pa
                reply.pending_actions.append({"action_id": pa.id, "kind": pa.kind, **pa.payload})
            if sess.injections_removed:
                obs.GUARD.labels("tool_output_injection_removed").inc(sess.injections_removed)
            m = run.metrics
            reply.tokens = int(getattr(m, "total_tokens", 0) or 0) if m else 0
            obs.TOKENS.labels("total").inc(reply.tokens)
            for c in sess.tool_log:
                obs.TOOLS.labels(c["tool"], str(c["ok"]).lower()).inc()
            reply.latency_s = time.perf_counter() - t0
            obs.LAT.observe(reply.latency_s)
            obs.REQS.labels(route, "ok").inc()
            sp.set_attribute("route", route)
            sp.set_attribute("tokens", reply.tokens)
            return reply

    def confirm(self, action_id: str, customer_id: str, approve: bool = True) -> dict[str, Any]:
        """The only path that can change anything: an explicit confirmation by the same customer who asked."""
        pa = self.pending.get(action_id)
        if pa is None or pa.customer_id != customer_id:
            return {"status": "not_found"}  # same answer for 'unknown' and 'someone else's'
        if not approve:
            pa.status = "cancelled"
            return {"status": "cancelled", "action_id": action_id}
        with obs.span("confirm_action", action=action_id, kind=pa.kind):
            execute_pending(self.api, pa)
        return {"status": pa.status, "action_id": action_id, "result": pa.result}
