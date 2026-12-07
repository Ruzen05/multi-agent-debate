"""Domain models and enumerations for Multi-Agent Debate Arena."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


class DebateRole(StrEnum):
    """Participant roles in a debate."""

    PROPONENT = "proponent"
    OPPONENT = "opponent"
    JUDGE = "judge"


class TurnPhase(StrEnum):
    """Phases within a structured debate."""

    OPENING = "opening"
    REBUTTAL = "rebuttal"
    CLOSING = "closing"


class DebateStatus(StrEnum):
    """Lifecycle states of a debate session."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Winner(StrEnum):
    """Possible outcomes adjudicated by the judge."""

    PROPONENT = "proponent"
    OPPONENT = "opponent"
    DRAW = "draw"


@dataclass(slots=True)
class RubricScores:
    """Four-dimension debate rubric scored out of 10 per criterion."""

    logic: int
    evidence: int
    rebuttal_strength: int
    clarity: int

    def __post_init__(self) -> None:
        self.logic = _clamp_score(self.logic)
        self.evidence = _clamp_score(self.evidence)
        self.rebuttal_strength = _clamp_score(self.rebuttal_strength)
        self.clarity = _clamp_score(self.clarity)

    @property
    def total(self) -> int:
        """Return total rubric score out of 40."""
        return self.logic + self.evidence + self.rebuttal_strength + self.clarity

    def to_dict(self) -> dict[str, int]:
        """Serialize rubric scores including computed total."""
        data = asdict(self)
        data["total"] = self.total
        return data


def _clamp_score(value: Any) -> int:
    """Coerce a rubric value into an integer in [0, 10]."""
    try:
        numeric = int(round(float(value)))
    except (TypeError, ValueError):
        return 5
    return max(0, min(10, numeric))


@dataclass(slots=True)
class DebateTurn:
    """A single recorded turn spoken by Proponent or Opponent."""

    debate_id: str
    turn_index: int
    round_number: int
    phase: TurnPhase
    speaker: DebateRole
    content: str
    provider: str
    model: str
    latency_ms: int = 0
    created_at: str = field(default_factory=utc_now_iso)
    id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize turn to a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "debate_id": self.debate_id,
            "turn_index": self.turn_index,
            "round_number": self.round_number,
            "phase": str(self.phase),
            "speaker": str(self.speaker),
            "content": self.content,
            "provider": self.provider,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class JudgeVerdict:
    """Structured rubric adjudication returned by the judge agent."""

    debate_id: str
    winner: Winner
    proponent_scores: RubricScores
    opponent_scores: RubricScores
    summary: str
    reasoning: str
    key_turning_points: list[str]
    provider: str
    model: str
    raw_response: str | None = None
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def proponent_total(self) -> int:
        """Return Proponent's total rubric score out of 40."""
        return self.proponent_scores.total

    @property
    def opponent_total(self) -> int:
        """Return Opponent's total rubric score out of 40."""
        return self.opponent_scores.total

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict to a JSON-friendly dictionary."""
        return {
            "debate_id": self.debate_id,
            "winner": str(self.winner),
            "proponent_scores": self.proponent_scores.to_dict(),
            "opponent_scores": self.opponent_scores.to_dict(),
            "proponent_total": self.proponent_total,
            "opponent_total": self.opponent_total,
            "summary": self.summary,
            "reasoning": self.reasoning,
            "key_turning_points": list(self.key_turning_points),
            "provider": self.provider,
            "model": self.model,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class DebateRecord:
    """Top-level metadata for a persisted debate session."""

    id: str
    topic: str
    rounds: int
    status: DebateStatus
    proponent_provider: str
    proponent_model: str
    opponent_provider: str
    opponent_model: str
    judge_provider: str
    judge_model: str
    created_at: str = field(default_factory=utc_now_iso)
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize debate metadata to a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "topic": self.topic,
            "rounds": self.rounds,
            "status": str(self.status),
            "proponent_provider": self.proponent_provider,
            "proponent_model": self.proponent_model,
            "opponent_provider": self.opponent_provider,
            "opponent_model": self.opponent_model,
            "judge_provider": self.judge_provider,
            "judge_model": self.judge_model,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


@dataclass(slots=True)
class DebateBundle:
    """Complete debate payload combining metadata, turns, and optional verdict."""

    debate: DebateRecord
    turns: list[DebateTurn] = field(default_factory=list)
    verdict: JudgeVerdict | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete debate bundle for API responses."""
        return {
            "debate": self.debate.to_dict(),
            "turns": [turn.to_dict() for turn in self.turns],
            "verdict": self.verdict.to_dict() if self.verdict else None,
        }
