"""FastAPI web server and dark-mode Multi-Agent Debate Arena UI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from agent_debate import __version__
from agent_debate.config import AppConfig, load_config
from agent_debate.db import Database
from agent_debate.models import DebateRole
from agent_debate.services.agents import LLMBackend
from agent_debate.services.orchestrator import DebateOrchestrator, export_debate_markdown

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "arena.html"


class CreateDebateRequest(BaseModel):
    """Request payload for creating and executing a new debate."""

    topic: str = Field(..., min_length=3, max_length=500)
    rounds: int = Field(default=3, ge=1, le=10)
    proponent_provider: str | None = None
    proponent_model: str | None = None
    opponent_provider: str | None = None
    opponent_model: str | None = None
    judge_provider: str | None = None
    judge_model: str | None = None


def create_app(
    *,
    config: AppConfig | None = None,
    backend: LLMBackend | None = None,
) -> FastAPI:
    """Create and configure the FastAPI Multi-Agent Debate Arena application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        resolved_cfg = config or load_config()
        db = Database(resolved_cfg.db_path)
        await db.initialize()
        fastapi_app.state.config = resolved_cfg
        fastapi_app.state.db = db
        fastapi_app.state.backend = backend
        try:
            yield
        finally:
            await db.close()

    fastapi_app = FastAPI(
        title="Multi-Agent Debate Arena",
        version=__version__,
        description="Structured multi-round AI debate orchestrator with rubric judge & SQLite.",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        cfg: AppConfig = request.app.state.config
        return {
            "status": "ok",
            "version": __version__,
            "db_path": str(cfg.db_path),
            "providers": {
                "proponent": cfg.resolve_agent(DebateRole.PROPONENT).provider,
                "opponent": cfg.resolve_agent(DebateRole.OPPONENT).provider,
                "judge": cfg.resolve_agent(DebateRole.JUDGE).provider,
            },
        }

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=TEMPLATE_PATH.read_text(encoding="utf-8"))

    @fastapi_app.post("/api/debates", status_code=status.HTTP_201_CREATED)
    async def create_debate(payload: CreateDebateRequest, request: Request) -> dict[str, Any]:
        base_cfg: AppConfig = request.app.state.config
        db: Database = request.app.state.db
        custom_backend: LLMBackend | None = request.app.state.backend

        try:
            effective_cfg = base_cfg.with_role_overrides(
                proponent_provider=payload.proponent_provider,
                proponent_model=payload.proponent_model,
                opponent_provider=payload.opponent_provider,
                opponent_model=payload.opponent_model,
                judge_provider=payload.judge_provider,
                judge_model=payload.judge_model,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        active_backend = custom_backend or LLMBackend(effective_cfg)
        orchestrator = DebateOrchestrator(effective_cfg, db, backend=active_backend)
        try:
            bundle = await orchestrator.run_debate(payload.topic, rounds=payload.rounds)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return bundle.to_dict()

    @fastapi_app.get("/api/debates")
    async def list_debates(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        db: Database = request.app.state.db
        bundles = await db.list_debates(limit=limit, offset=offset)
        return {"debates": [bundle.to_dict() for bundle in bundles]}

    @fastapi_app.get("/api/debates/{debate_id}")
    async def get_debate(debate_id: str, request: Request) -> dict[str, Any]:
        db: Database = request.app.state.db
        bundle = await db.get_debate(debate_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail=f"Debate '{debate_id}' not found.")
        return bundle.to_dict()

    @fastapi_app.get("/api/debates/{debate_id}/export.md")
    async def export_debate_md(debate_id: str, request: Request) -> PlainTextResponse:
        db: Database = request.app.state.db
        bundle = await db.get_debate(debate_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail=f"Debate '{debate_id}' not found.")
        markdown_text = export_debate_markdown(bundle)
        headers = {
            "Content-Disposition": f'attachment; filename="debate-{bundle.debate.id}.md"',
        }
        return PlainTextResponse(
            content=markdown_text,
            media_type="text/markdown; charset=utf-8",
            headers=headers,
        )

    return fastapi_app


app = create_app()
