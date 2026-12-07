# Contributing to Multi-Agent Debate Arena

Thank you for your interest in contributing!

## Development Setup

1. Ensure `uv` is installed (`https://docs.astral.sh/uv/`).
2. Sync dependencies with Python 3.11 or 3.12:
   ```bash
   uv sync --python 3.12
   ```
3. Run code formatting, linting, and tests before submitting a pull request:
   ```bash
   uv run ruff format .
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest -v
   ```

## Guidelines

- Keep functions focused, typed, and well-documented.
- Add unit or integration tests in `tests/` for every new feature or bug fix.
- Never hardcode secrets or API keys; mock external HTTP calls using `httpx.MockTransport`.
- Update `README.md` and `CHANGELOG.md` when introducing user-facing changes.
