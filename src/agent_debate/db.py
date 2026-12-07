"""Async SQLite persistence layer with WAL, foreign keys, migrations, and write lock."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import TracebackType

import aiosqlite

from agent_debate.models import (
    DebateBundle,
    DebateRecord,
    DebateRole,
    DebateStatus,
    DebateTurn,
    JudgeVerdict,
    RubricScores,
    TurnPhase,
    Winner,
    utc_now_iso,
)

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class Database:
    """Async SQLite repository managing debates, turns, and judge verdicts."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path) if str(db_path) != ":memory:" else db_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    @property
    def connection(self) -> aiosqlite.Connection:
        """Return the active SQLite connection or raise if uninitialized."""
        if self._conn is None:
            raise RuntimeError("Database is not initialized. Call `await db.initialize()` first.")
        return self._conn

    async def __aenter__(self) -> Database:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Open connection, enable WAL & foreign keys, and apply SQL migrations."""
        if self._conn is not None:
            return

        target = str(self.db_path)
        if target != ":memory:":
            Path(target).parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(target)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute("PRAGMA busy_timeout = 5000;")
        self._conn = conn
        await self._apply_migrations()

    async def close(self) -> None:
        """Close the active SQLite connection cleanly."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def _apply_migrations(self) -> None:
        """Apply unapplied `.sql` migrations inside `schema_migrations`."""
        async with self._write_lock:
            conn = self.connection
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                """
            )
            await conn.commit()

            cursor = await conn.execute("SELECT version FROM schema_migrations")
            applied_rows = await cursor.fetchall()
            applied_versions = {int(row["version"]) for row in applied_rows}

            migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
            for sql_file in migration_files:
                version = int(sql_file.stem.split("_", 1)[0])
                if version in applied_versions:
                    continue
                sql_script = sql_file.read_text(encoding="utf-8")
                await conn.executescript(sql_script)
                await conn.execute(
                    """
                    INSERT INTO schema_migrations (version, name, applied_at)
                    VALUES (?, ?, ?)
                    """,
                    (version, sql_file.name, utc_now_iso()),
                )
                await conn.commit()

    async def create_debate(self, debate: DebateRecord) -> DebateRecord:
        """Insert a new debate record."""
        async with self._write_lock:
            await self.connection.execute(
                """
                INSERT INTO debates (
                    id, topic, rounds, status,
                    proponent_provider, proponent_model,
                    opponent_provider, opponent_model,
                    judge_provider, judge_model,
                    created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    debate.id,
                    debate.topic,
                    debate.rounds,
                    str(debate.status),
                    debate.proponent_provider,
                    debate.proponent_model,
                    debate.opponent_provider,
                    debate.opponent_model,
                    debate.judge_provider,
                    debate.judge_model,
                    debate.created_at,
                    debate.completed_at,
                ),
            )
            await self.connection.commit()
        return debate

    async def update_debate_status(
        self,
        debate_id: str,
        status: DebateStatus,
        completed_at: str | None = None,
    ) -> None:
        """Update lifecycle status and optional completion timestamp for a debate."""
        async with self._write_lock:
            await self.connection.execute(
                """
                UPDATE debates
                SET status = ?, completed_at = COALESCE(?, completed_at)
                WHERE id = ?
                """,
                (str(status), completed_at, debate_id),
            )
            await self.connection.commit()

    async def add_turn(self, turn: DebateTurn) -> DebateTurn:
        """Persist a debate turn and assign its autoincrement primary key."""
        async with self._write_lock:
            cursor = await self.connection.execute(
                """
                INSERT INTO debate_turns (
                    debate_id, turn_index, round_number, phase, speaker,
                    content, provider, model, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.debate_id,
                    turn.turn_index,
                    turn.round_number,
                    str(turn.phase),
                    str(turn.speaker),
                    turn.content,
                    turn.provider,
                    turn.model,
                    turn.latency_ms,
                    turn.created_at,
                ),
            )
            await self.connection.commit()
            turn.id = cursor.lastrowid
        return turn

    async def save_verdict(self, verdict: JudgeVerdict) -> JudgeVerdict:
        """Persist or replace the judge rubric verdict for a debate."""
        async with self._write_lock:
            await self.connection.execute(
                """
                INSERT OR REPLACE INTO judge_verdicts (
                    debate_id, winner,
                    proponent_logic, proponent_evidence,
                    proponent_rebuttal_strength, proponent_clarity, proponent_total,
                    opponent_logic, opponent_evidence,
                    opponent_rebuttal_strength, opponent_clarity, opponent_total,
                    summary, reasoning, key_turning_points_json,
                    provider, model, raw_response, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    verdict.debate_id,
                    str(verdict.winner),
                    verdict.proponent_scores.logic,
                    verdict.proponent_scores.evidence,
                    verdict.proponent_scores.rebuttal_strength,
                    verdict.proponent_scores.clarity,
                    verdict.proponent_total,
                    verdict.opponent_scores.logic,
                    verdict.opponent_scores.evidence,
                    verdict.opponent_scores.rebuttal_strength,
                    verdict.opponent_scores.clarity,
                    verdict.opponent_total,
                    verdict.summary,
                    verdict.reasoning,
                    json.dumps(verdict.key_turning_points),
                    verdict.provider,
                    verdict.model,
                    verdict.raw_response,
                    verdict.created_at,
                ),
            )
            await self.connection.commit()
        return verdict

    async def resolve_debate_id(self, id_or_prefix: str) -> str | None:
        """Resolve an exact debate ID or a unique ID prefix."""
        candidate = id_or_prefix.strip()
        if not candidate:
            return None

        cursor = await self.connection.execute(
            "SELECT id FROM debates WHERE id = ?",
            (candidate,),
        )
        exact = await cursor.fetchone()
        if exact is not None:
            return str(exact["id"])

        cursor = await self.connection.execute(
            "SELECT id FROM debates WHERE id LIKE ? ORDER BY created_at DESC LIMIT 2",
            (f"{candidate}%",),
        )
        matches = await cursor.fetchall()
        if len(matches) == 1:
            return str(matches[0]["id"])
        return None

    async def get_debate(self, id_or_prefix: str) -> DebateBundle | None:
        """Fetch a complete debate bundle (metadata, turns, verdict) by ID or unique prefix."""
        resolved_id = await self.resolve_debate_id(id_or_prefix)
        if resolved_id is None:
            return None

        cursor = await self.connection.execute(
            "SELECT * FROM debates WHERE id = ?",
            (resolved_id,),
        )
        debate_row = await cursor.fetchone()
        if debate_row is None:
            return None

        turns_cursor = await self.connection.execute(
            "SELECT * FROM debate_turns WHERE debate_id = ? ORDER BY turn_index ASC",
            (resolved_id,),
        )
        turn_rows = await turns_cursor.fetchall()

        verdict_cursor = await self.connection.execute(
            "SELECT * FROM judge_verdicts WHERE debate_id = ?",
            (resolved_id,),
        )
        verdict_row = await verdict_cursor.fetchone()

        return DebateBundle(
            debate=_row_to_debate(debate_row),
            turns=[_row_to_turn(row) for row in turn_rows],
            verdict=_row_to_verdict(verdict_row) if verdict_row else None,
        )

    async def list_debates(self, limit: int = 50, offset: int = 0) -> list[DebateBundle]:
        """List debates ordered newest first, including judge verdicts and turns."""
        cursor = await self.connection.execute(
            """
            SELECT * FROM debates
            ORDER BY created_at DESC, rowid DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        debate_rows = await cursor.fetchall()
        bundles: list[DebateBundle] = []
        for row in debate_rows:
            debate = _row_to_debate(row)
            verdict_cursor = await self.connection.execute(
                "SELECT * FROM judge_verdicts WHERE debate_id = ?",
                (debate.id,),
            )
            verdict_row = await verdict_cursor.fetchone()
            turns_cursor = await self.connection.execute(
                "SELECT * FROM debate_turns WHERE debate_id = ? ORDER BY turn_index ASC",
                (debate.id,),
            )
            turn_rows = await turns_cursor.fetchall()
            bundles.append(
                DebateBundle(
                    debate=debate,
                    turns=[_row_to_turn(t) for t in turn_rows],
                    verdict=_row_to_verdict(verdict_row) if verdict_row else None,
                )
            )
        return bundles

    async def delete_debate(self, debate_id: str) -> bool:
        """Delete a debate and cascade-remove its turns and verdict."""
        async with self._write_lock:
            cursor = await self.connection.execute(
                "DELETE FROM debates WHERE id = ?",
                (debate_id,),
            )
            await self.connection.commit()
            return cursor.rowcount > 0


def _row_to_debate(row: aiosqlite.Row) -> DebateRecord:
    return DebateRecord(
        id=str(row["id"]),
        topic=str(row["topic"]),
        rounds=int(row["rounds"]),
        status=DebateStatus(str(row["status"])),
        proponent_provider=str(row["proponent_provider"]),
        proponent_model=str(row["proponent_model"]),
        opponent_provider=str(row["opponent_provider"]),
        opponent_model=str(row["opponent_model"]),
        judge_provider=str(row["judge_provider"]),
        judge_model=str(row["judge_model"]),
        created_at=str(row["created_at"]),
        completed_at=str(row["completed_at"]) if row["completed_at"] else None,
    )


def _row_to_turn(row: aiosqlite.Row) -> DebateTurn:
    return DebateTurn(
        id=int(row["id"]),
        debate_id=str(row["debate_id"]),
        turn_index=int(row["turn_index"]),
        round_number=int(row["round_number"]),
        phase=TurnPhase(str(row["phase"])),
        speaker=DebateRole(str(row["speaker"])),
        content=str(row["content"]),
        provider=str(row["provider"]),
        model=str(row["model"]),
        latency_ms=int(row["latency_ms"]),
        created_at=str(row["created_at"]),
    )


def _row_to_verdict(row: aiosqlite.Row) -> JudgeVerdict:
    turning_points_raw = row["key_turning_points_json"]
    try:
        turning_points = list(json.loads(turning_points_raw))
    except (TypeError, ValueError):
        turning_points = []

    return JudgeVerdict(
        debate_id=str(row["debate_id"]),
        winner=Winner(str(row["winner"])),
        proponent_scores=RubricScores(
            logic=int(row["proponent_logic"]),
            evidence=int(row["proponent_evidence"]),
            rebuttal_strength=int(row["proponent_rebuttal_strength"]),
            clarity=int(row["proponent_clarity"]),
        ),
        opponent_scores=RubricScores(
            logic=int(row["opponent_logic"]),
            evidence=int(row["opponent_evidence"]),
            rebuttal_strength=int(row["opponent_rebuttal_strength"]),
            clarity=int(row["opponent_clarity"]),
        ),
        summary=str(row["summary"]),
        reasoning=str(row["reasoning"]),
        key_turning_points=[str(item) for item in turning_points],
        provider=str(row["provider"]),
        model=str(row["model"]),
        raw_response=str(row["raw_response"]) if row["raw_response"] else None,
        created_at=str(row["created_at"]),
    )
