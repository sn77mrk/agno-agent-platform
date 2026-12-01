"""HTTP service: /chat, /actions/{id}/confirm, health probes and Prometheus metrics."""
from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from . import data, obs
from .config import Settings
from .kb import KnowledgeBase
from .platform import Platform
from .tools import ApiClient


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ConfirmIn(BaseModel):
    approve: bool = True


def build_platform(s: Settings) -> Platform:
    client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(":memory:")
    kb = KnowledgeBase(client, s.qdrant_collection)
    kb.ensure()
    if s.bootstrap_corpus and kb.count() == 0:
        kb.ingest(data.build()[0])
    return Platform(kb, ApiClient(s.core_api_url), s.llm_base_url, s.llm_model, s.llm_api_key)


def current_user(request: Request, authorization: Annotated[str | None, Header()] = None) -> dict[str, str]:
    tok = (authorization or "").removeprefix("Bearer ").strip()
    u = request.app.state.settings.api_tokens.get(tok)
    if not tok or u is None:
        raise HTTPException(401, "invalid or missing bearer token")
    return u  # type: ignore[no-any-return]


User = Annotated[dict[str, str], Depends(current_user)]


def create_app(settings: Settings | None = None, platform: Platform | None = None) -> FastAPI:
    s = settings or Settings()
    app = FastAPI(title="agentplat", version="0.1.0")
    app.state.platform = platform
    app.state.settings = s

    def plat() -> Platform:
        if app.state.platform is None:
            app.state.platform = build_platform(s)
        return app.state.platform  # type: ignore[no-any-return]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:  # liveness: the process is up
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:  # readiness: the knowledge base is reachable and filled
        try:
            n = plat().kb.count()
        except Exception as e:
            raise HTTPException(503, f"not ready: {type(e).__name__}") from e
        if n == 0:
            raise HTTPException(503, "knowledge base is empty")
        return {"status": "ready", "chunks": n}

    @app.post("/chat")
    def chat(body: ChatIn, u: User) -> dict[str, Any]:
        r = plat().chat(body.message, u["customer_id"], u.get("role", "customer"))
        return {"answer": r.answer, "route": r.route, "blocked": r.blocked, "citations": r.cited,
                "pending_actions": r.pending_actions, "prompt_version": r.prompt_version}

    @app.post("/actions/{action_id}/confirm")
    def confirm(action_id: str, body: ConfirmIn, u: User) -> dict[str, Any]:
        out = plat().confirm(action_id, u["customer_id"], body.approve)
        if out["status"] == "not_found":
            raise HTTPException(404, "action not found")
        return out

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(obs.metrics_text(), media_type="text/plain; version=0.0.4")
    return app


app = create_app() if __name__ != "__main__" else None  # `uvicorn agentplat.api:app`
