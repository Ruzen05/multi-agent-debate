# Multi-Agent Debate Arena

[![CI](https://img.shields.io/github/actions/workflow/status/Ruzen05/multi-agent-debate/ci.yml?branch=main&label=CI)](https://github.com/Ruzen05/multi-agent-debate/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-grade multi-agent debate orchestrator where **Proponent**, **Opponent**, and **Judge** LLM agents conduct structured multi-round debates (`Opening -> N Rebuttals -> Closing -> Judge Rubric Verdict`), persist every turn and scorecard to async **SQLite** (WAL + migrations + serialized write lock), and expose both a rich **Typer CLI** and a dark-mode **FastAPI Arena Web UI**.

Works **out of the box with zero API keys** via the deterministic **Offline Debate Simulator**, or mixes heterogeneous models across **Ollama**, **Google Gemini**, and **OpenAI-compatible** endpoints per agent role.

## Architecture

```mermaid
flowchart LR
    Topic["Debate Motion & Config"] --> Orch["DebateOrchestrator"]
    Orch --> Open["Opening Phase (Proponent & Opponent)"]
    Open --> Reb["N Rebuttal Rounds (Context + Last Claim)"]
    Reb --> Close["Closing Arguments"]
    Close --> Judge["Judge Agent (4-Criterion Rubric JSON)"]

    subgraph Backends["Unified Async LLMBackend"]
        Ollama["Ollama /api/chat"]
        Gemini["Gemini generateContent"]
        OpenAI["OpenAI /chat/completions"]
        Sim["Offline Debate Simulator"]
    end

    Open <--> Backends
    Reb <--> Backends
    Close <--> Backends
    Judge <--> Backends

    Orch --> DB["Async SQLite (WAL + FK + Migrations)"]
    DB --> CLI["Typer + Rich CLI & Markdown Export"]
    DB --> UI["FastAPI Dark-Mode Arena UI & REST API"]
```

## Key Features

- **Independent Multi-Model Routing:** Configure distinct providers and models for `PROPONENT`, `OPPONENT`, and `JUDGE` (e.g., Ollama `llama3.2` vs. OpenAI `gpt-4o-mini` adjudicated by Gemini `gemini-2.5-flash`), or default cleanly via `LLM_PROVIDER=auto`.
- **Context-Aware Rebuttal Pipeline:** Every rebuttal turn passes the ordered debate transcript plus the opponent's latest claim so arguments engage directly rather than talking past each other.
- **Structured 40-Point Rubric Adjudication:** The Judge scores **Logic**, **Evidence**, **Rebuttal Strength**, and **Clarity** (`0–10` each) for both sides, declares `proponent` / `opponent` / `draw`, and safely falls back to a heuristic rubric if an upstream model emits malformed JSON.
- **Durable Async SQLite Persistence:** Enables `WAL` journal mode, `foreign_keys = ON`, SQL schema migrations in `schema_migrations`, and an `asyncio.Lock` write guard.
- **Typer + Rich CLI & Markdown Export:** Color-coded panels, rubric scorecards, `history`, `show`, `export`, and `serve` commands.
- **Dark-Mode FastAPI Arena UI:** Launch debates, pick per-role providers, inspect scored transcripts, browse history, and download `.md` reports.

## Quickstart

### 1. Install with `uv`

```bash
uv sync --python 3.12
```

### 2. Run Your First Debate (Zero API Keys Required)

```bash
uv run debate run "Open-weight frontier AI models improve ecosystem security" --rounds 3 --out-md transcript.md
```

Or run via Python module entrypoint:

```bash
uv run python -m agent_debate run "Cities should eliminate minimum parking mandates" --rounds 2
```

### 3. Launch the Dark-Mode Web UI

```bash
uv run debate serve --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Multi-Model Configuration Guide

Copy `.env.example` to `.env` and customize per-role or global settings:

```env
# Global default: auto | ollama | gemini | openai | simulator
LLM_PROVIDER=auto
LLM_AUTO_FALLBACK=true
DEBATE_DB_PATH=data/debates.db
DEBATE_DEFAULT_ROUNDS=3

# Mix providers across roles independently
PROPONENT_PROVIDER=ollama
PROPONENT_MODEL=llama3.2

OPPONENT_PROVIDER=openai
OPPONENT_MODEL=gpt-4o-mini

JUDGE_PROVIDER=gemini
JUDGE_MODEL=gemini-2.5-flash
```

When `LLM_PROVIDER=auto`:
1. Uses **Gemini** if `GEMINI_API_KEY` is set.
2. Otherwise uses **OpenAI** if `OPENAI_API_KEY` is set.
3. Otherwise uses **Ollama** if `OLLAMA_BASE_URL` or `OLLAMA_MODEL` is explicitly configured.
4. Otherwise runs the **Offline Debate Simulator** (and automatically falls back to it if an `auto` upstream call fails when `LLM_AUTO_FALLBACK=true`).

## CLI Reference

| Command | Description |
|---|---|
| `debate run "<topic>" [--rounds 3] [--out-md file.md]` | Execute a full debate with live Rich turn panels and rubric scorecard. |
| `debate history [--limit 20]` | Show recorded debates with winner and total scores from SQLite. |
| `debate show <debate_id>` | Render full transcript and judge verdict (supports unique ID prefixes). |
| `debate export <debate_id> --out report.md` | Export a saved debate to formatted Markdown. |
| `debate serve [--host 127.0.0.1] [--port 8000]` | Start the FastAPI Arena Web UI & JSON API server. |

## Web UI & REST API

- `GET /` — Dark-mode Multi-Agent Debate Arena UI
- `GET /health` — Health check & active per-role provider resolution
- `POST /api/debates` — Run and persist a new debate (`topic`, `rounds`, optional per-role overrides)
- `GET /api/debates` — List recorded debates newest first
- `GET /api/debates/{id}` — Fetch full debate bundle (`debate`, `turns`, `verdict`)
- `GET /api/debates/{id}/export.md` — Download formatted Markdown transcript

## Docker

```bash
docker build -t multi-agent-debate .
docker run --rm -p 8000:8000 -v debate_data:/app/data multi-agent-debate
```

## Development & CI

```bash
uv run ruff format .
uv run ruff check .
uv run pytest -v
```

Continuous integration runs via [`.github/workflows/ci.yml`](.github/workflows/ci.yml) on Python 3.11 and 3.12 (`ruff check`, `ruff format --check`, and `pytest`).

## License

MIT License — see [LICENSE](LICENSE).
