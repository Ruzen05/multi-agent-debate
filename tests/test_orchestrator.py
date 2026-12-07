"""Tests for DebateOrchestrator sequencing, rebuttal context passing, SQLite, and Markdown."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_debate.config import AgentLLMConfig, AppConfig
from agent_debate.db import Database
from agent_debate.models import DebateRole, DebateStatus, TurnPhase, Winner
from agent_debate.services.agents import AgentResponse, LLMBackend
from agent_debate.services.orchestrator import DebateOrchestrator, export_debate_markdown


class RecordingBackend(LLMBackend):
    """Test double that records prompt messages passed to each turn."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self.calls: list[dict[str, object]] = []

    async def generate(
        self,
        role: DebateRole,
        messages: list[dict[str, str]],
        *,
        topic: str = "",
        phase: TurnPhase | None = None,
        round_number: int = 1,
        opponent_last_claim: str = "",
        transcript_turns=None,
        json_mode: bool = False,
    ) -> AgentResponse:
        self.calls.append(
            {
                "role": role,
                "phase": phase,
                "round_number": round_number,
                "opponent_last_claim": opponent_last_claim,
                "messages": messages,
                "json_mode": json_mode,
            }
        )
        if role == DebateRole.JUDGE:
            payload = {
                "winner": "proponent",
                "proponent_scores": {
                    "logic": 9,
                    "evidence": 8,
                    "rebuttal_strength": 9,
                    "clarity": 9,
                },
                "opponent_scores": {
                    "logic": 8,
                    "evidence": 7,
                    "rebuttal_strength": 8,
                    "clarity": 8,
                },
                "summary": "Proponent answered every rebuttal directly.",
                "reasoning": "Consistent causal framing across all rounds.",
                "key_turning_points": ["Opening criterion", "Round 2 rebuttal clash"],
            }
            return AgentResponse(
                content=json.dumps(payload),
                provider="simulator",
                model="test-judge",
                latency_ms=5,
            )

        assert phase is not None
        content = (
            f"[{role.value}:{phase.value}:r{round_number}] "
            f"Claim on '{topic}' addressing ({len(opponent_last_claim)} chars)."
        )
        return AgentResponse(
            content=content,
            provider="simulator",
            model=f"test-{role.value}",
            latency_ms=3,
        )


@pytest.mark.parametrize("rounds", [1, 2, 3])
async def test_orchestrator_turn_sequencing_and_rebuttal_context(
    tmp_path: Path,
    rounds: int,
) -> None:
    db_file = tmp_path / f"debate_{rounds}.db"
    cfg = AppConfig(
        db_path=db_file,
        proponent=AgentLLMConfig(role=DebateRole.PROPONENT, provider="simulator"),
        opponent=AgentLLMConfig(role=DebateRole.OPPONENT, provider="simulator"),
        judge=AgentLLMConfig(role=DebateRole.JUDGE, provider="simulator"),
    )
    backend = RecordingBackend(cfg)

    async with Database(db_file) as db:
        orchestrator = DebateOrchestrator(cfg, db, backend=backend)
        bundle = await orchestrator.run_debate(
            "Cities should replace minimum parking mandates with transit-oriented zoning",
            rounds=rounds,
        )

        # 2 opening + 2*rounds rebuttals + 2 closing
        expected_turns = 2 + 2 * rounds + 2
        assert len(bundle.turns) == expected_turns
        assert bundle.debate.status == DebateStatus.COMPLETED
        assert bundle.verdict is not None
        assert bundle.verdict.winner == Winner.PROPONENT

        # Verify phase & speaker ordering
        assert bundle.turns[0].phase == TurnPhase.OPENING
        assert bundle.turns[0].speaker == DebateRole.PROPONENT
        assert bundle.turns[1].phase == TurnPhase.OPENING
        assert bundle.turns[1].speaker == DebateRole.OPPONENT

        for r in range(1, rounds + 1):
            pro_idx = 2 + (r - 1) * 2
            opp_idx = pro_idx + 1
            assert bundle.turns[pro_idx].phase == TurnPhase.REBUTTAL
            assert bundle.turns[pro_idx].round_number == r
            assert bundle.turns[pro_idx].speaker == DebateRole.PROPONENT
            assert bundle.turns[opp_idx].phase == TurnPhase.REBUTTAL
            assert bundle.turns[opp_idx].round_number == r
            assert bundle.turns[opp_idx].speaker == DebateRole.OPPONENT

            # Verify Opponent's rebuttal receives Proponent's latest claim in prompt
            opp_call = backend.calls[opp_idx]
            assert opp_call["opponent_last_claim"] == bundle.turns[pro_idx].content
            user_prompt = opp_call["messages"][1]["content"]  # type: ignore[index]
            assert bundle.turns[pro_idx].content in user_prompt

        assert bundle.turns[-2].phase == TurnPhase.CLOSING
        assert bundle.turns[-2].speaker == DebateRole.PROPONENT
        assert bundle.turns[-1].phase == TurnPhase.CLOSING
        assert bundle.turns[-1].speaker == DebateRole.OPPONENT

        # Verify SQLite persistence and prefix resolution
        loaded = await db.get_debate(bundle.debate.id[:6])
        assert loaded is not None
        assert loaded.debate.id == bundle.debate.id
        assert len(loaded.turns) == expected_turns
        assert loaded.verdict is not None
        assert loaded.verdict.proponent_total == 35
        assert loaded.verdict.opponent_total == 31


async def test_sqlite_pragmas_migrations_and_markdown_export(tmp_path: Path) -> None:
    db_file = tmp_path / "arena.db"
    cfg = AppConfig(db_path=db_file)

    async with Database(db_file) as db:
        fk_row = await (await db.connection.execute("PRAGMA foreign_keys;")).fetchone()
        wal_row = await (await db.connection.execute("PRAGMA journal_mode;")).fetchone()
        mig_rows = await (
            await db.connection.execute("SELECT name FROM schema_migrations")
        ).fetchall()

        assert fk_row is not None and int(fk_row[0]) == 1
        assert wal_row is not None and str(wal_row[0]).lower() == "wal"
        assert [str(r["name"]) for r in mig_rows] == ["001_initial.sql"]

        orchestrator = DebateOrchestrator(cfg, db)
        bundle = await orchestrator.run_debate(
            "Open-weight AI models should undergo standardized red-teaming",
            rounds=2,
        )

        markdown = export_debate_markdown(bundle)
        assert (
            "# Debate Transcript: Open-weight AI models should undergo standardized red-teaming"
            in markdown
        )
        assert "## Judge Rubric Verdict" in markdown
        assert "| Logic |" in markdown
        assert "### Turn 1: Opening — Proponent" in markdown
        assert "### Turn 3: Rebuttal Round 1 — Proponent" in markdown
        assert "### Turn 8: Closing — Opponent" in markdown

        listed = await db.list_debates()
        assert len(listed) == 1
        assert await db.delete_debate(bundle.debate.id) is True
        assert await db.get_debate(bundle.debate.id) is None
