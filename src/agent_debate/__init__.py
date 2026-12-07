"""Multi-Agent Debate Arena package."""

from agent_debate.config import AppConfig, load_config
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
)

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "DebateBundle",
    "DebateRecord",
    "DebateRole",
    "DebateStatus",
    "DebateTurn",
    "JudgeVerdict",
    "RubricScores",
    "TurnPhase",
    "Winner",
    "__version__",
    "load_config",
]
