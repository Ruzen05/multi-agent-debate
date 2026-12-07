"""Integration tests for FastAPI web UI/endpoints and Typer CLI commands."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from agent_debate.cli import app as cli_app
from agent_debate.config import AppConfig
from agent_debate.web import create_app


def test_fastapi_web_arena_end_to_end(tmp_path: Path) -> None:
    db_file = tmp_path / "web_arena.db"
    cfg = AppConfig(db_path=db_file, llm_provider="simulator")
    web_app = create_app(config=cfg)

    with TestClient(web_app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["providers"]["proponent"] == "simulator"

        home = client.get("/")
        assert home.status_code == 200
        assert "Multi-Agent Debate Arena" in home.text

        bad_req = client.post("/api/debates", json={"topic": "x", "rounds": 15})
        assert bad_req.status_code == 422

        created = client.post(
            "/api/debates",
            json={
                "topic": "Nuclear baseload power is essential for grid decarbonization",
                "rounds": 2,
                "proponent_provider": "simulator",
                "opponent_provider": "simulator",
                "judge_provider": "simulator",
            },
        )
        assert created.status_code == 201
        bundle = created.json()
        debate_id = bundle["debate"]["id"]
        assert len(bundle["turns"]) == 8
        assert bundle["verdict"]["winner"] in {"proponent", "opponent", "draw"}

        listed = client.get("/api/debates")
        assert listed.status_code == 200
        assert len(listed.json()["debates"]) == 1

        fetched = client.get(f"/api/debates/{debate_id}")
        assert fetched.status_code == 200
        assert fetched.json()["debate"]["id"] == debate_id

        exported = client.get(f"/api/debates/{debate_id}/export.md")
        assert exported.status_code == 200
        assert "text/markdown" in exported.headers["content-type"]
        assert f"debate-{debate_id}.md" in exported.headers["content-disposition"]
        assert "## Judge Rubric Verdict" in exported.text

        missing = client.get("/api/debates/nonexistent-id")
        assert missing.status_code == 404
        missing_md = client.get("/api/debates/nonexistent-id/export.md")
        assert missing_md.status_code == 404


def test_typer_cli_run_history_show_export(tmp_path: Path) -> None:
    runner = CliRunner()
    db_file = tmp_path / "cli_arena.db"
    run_md = tmp_path / "run_transcript.md"
    export_md = tmp_path / "exported.md"

    help_result = runner.invoke(cli_app, ["--help"])
    assert help_result.exit_code == 0
    assert "run" in help_result.output
    assert "history" in help_result.output
    assert "serve" in help_result.output

    run_result = runner.invoke(
        cli_app,
        [
            "run",
            "Remote-first engineering teams outperform hybrid offices",
            "--rounds",
            "2",
            "--out-md",
            str(run_md),
            "--db-path",
            str(db_file),
            "--proponent-provider",
            "simulator",
            "--opponent-provider",
            "simulator",
            "--judge-provider",
            "simulator",
        ],
    )
    assert run_result.exit_code == 0, run_result.output
    assert "Judge Rubric Scorecard" in run_result.output
    assert run_md.exists()
    md_content = run_md.read_text(encoding="utf-8")
    assert "Remote-first engineering teams outperform hybrid offices" in md_content

    history_result = runner.invoke(
        cli_app,
        ["history", "--db-path", str(db_file)],
    )
    assert history_result.exit_code == 0
    assert "Debate History" in history_result.output

    # Extract Debate ID from the generated markdown metadata
    id_line = [line for line in md_content.splitlines() if "**Debate ID:**" in line][0]
    debate_id = id_line.split("`")[1]

    show_result = runner.invoke(
        cli_app,
        ["show", debate_id[:6], "--db-path", str(db_file)],
    )
    assert show_result.exit_code == 0
    assert "Judge Verdict" in show_result.output

    export_result = runner.invoke(
        cli_app,
        ["export", debate_id, "--out", str(export_md), "--db-path", str(db_file)],
    )
    assert export_result.exit_code == 0
    assert export_md.exists()
    assert "## Debate Transcript" in export_md.read_text(encoding="utf-8")

    missing_show = runner.invoke(
        cli_app,
        ["show", "does-not-exist", "--db-path", str(db_file)],
    )
    assert missing_show.exit_code == 1


def test_python_module_entrypoint_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "agent_debate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Multi-Agent Debate Arena" in proc.stdout
