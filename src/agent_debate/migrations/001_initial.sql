-- Initial database schema for Multi-Agent Debate Arena

CREATE TABLE IF NOT EXISTS debates (
    id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    rounds INTEGER NOT NULL CHECK (rounds >= 1),
    status TEXT NOT NULL,
    proponent_provider TEXT NOT NULL,
    proponent_model TEXT NOT NULL,
    opponent_provider TEXT NOT NULL,
    opponent_model TEXT NOT NULL,
    judge_provider TEXT NOT NULL,
    judge_model TEXT NOT NULL,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS debate_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    debate_id TEXT NOT NULL REFERENCES debates(id) ON DELETE CASCADE,
    turn_index INTEGER NOT NULL,
    round_number INTEGER NOT NULL,
    phase TEXT NOT NULL,
    speaker TEXT NOT NULL,
    content TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (debate_id, turn_index)
);

CREATE TABLE IF NOT EXISTS judge_verdicts (
    debate_id TEXT PRIMARY KEY REFERENCES debates(id) ON DELETE CASCADE,
    winner TEXT NOT NULL,
    proponent_logic INTEGER NOT NULL,
    proponent_evidence INTEGER NOT NULL,
    proponent_rebuttal_strength INTEGER NOT NULL,
    proponent_clarity INTEGER NOT NULL,
    proponent_total INTEGER NOT NULL,
    opponent_logic INTEGER NOT NULL,
    opponent_evidence INTEGER NOT NULL,
    opponent_rebuttal_strength INTEGER NOT NULL,
    opponent_clarity INTEGER NOT NULL,
    opponent_total INTEGER NOT NULL,
    summary TEXT NOT NULL,
    reasoning TEXT NOT NULL,
    key_turning_points_json TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    raw_response TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_debates_created_at
    ON debates (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_debate_turns_debate_order
    ON debate_turns (debate_id, turn_index ASC);
