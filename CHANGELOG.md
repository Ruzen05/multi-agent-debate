# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-07

### Added
- Typed `AppConfig` with independent per-agent provider/model overrides (`PROPONENT_*`, `OPPONENT_*`, `JUDGE_*`) and `LLM_PROVIDER=auto|ollama|gemini|openai|simulator`.
- Async SQLite repository (`Database`) with `WAL` mode, `foreign_keys=ON`, serialized write lock, and SQL migrations (`001_initial.sql`).
- Unified async `LLMBackend` supporting Ollama (`/api/chat`), Gemini (`generateContent`), OpenAI-compatible (`/chat/completions`), and a structured Offline Debate Simulator with malformed judge JSON fallback.
- Multi-round `DebateOrchestrator` (`Opening -> N Rebuttals -> Closing -> Judge Rubric Verdict`) and formatted Markdown transcript exporter.
- Typer + Rich CLI (`debate run`, `history`, `show`, `export`, `serve`) and `python -m agent_debate` entrypoint.
- FastAPI dark-mode Multi-Agent Debate Arena Web UI and REST API (`/`, `/health`, `/api/debates`, `/api/debates/{id}`, `/api/debates/{id}/export.md`).
- Comprehensive test suite (`test_agents.py`, `test_orchestrator.py`, `test_web_and_cli.py`), Dockerfile, and GitHub Actions CI workflow.
