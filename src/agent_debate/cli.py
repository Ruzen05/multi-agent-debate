"""Typer + Rich command-line interface for Multi-Agent Debate Arena."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import typer
import uvicorn
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from agent_debate.config import load_config
from agent_debate.db import Database
from agent_debate.models import DebateBundle, DebateRole, DebateTurn, TurnPhase
from agent_debate.services.orchestrator import DebateOrchestrator, export_debate_markdown

app = typer.Typer(
    name="debate",
    help="Multi-Agent Debate Arena: Proponent vs. Opponent with Rubric Judge & SQLite history.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


def _render_turn(turn: DebateTurn) -> None:
    """Print a single debate turn in a color-coded Rich panel."""
    if turn.speaker == DebateRole.PROPONENT:
        border_style = "cyan"
        speaker_title = "PROPONENT"
    else:
        border_style = "magenta"
        speaker_title = "OPPONENT"

    phase_name = (
        f"REBUTTAL ROUND {turn.round_number}"
        if turn.phase == TurnPhase.REBUTTAL
        else turn.phase.value.upper()
    )
    title = f"[bold]{speaker_title}[/bold] · {phase_name} (Turn {turn.turn_index})"
    subtitle = f"{turn.provider}/{turn.model} · {turn.latency_ms} ms"

    console.print(
        Panel(
            Markdown(turn.content),
            title=title,
            subtitle=subtitle,
            border_style=border_style,
            padding=(1, 2),
        )
    )


def _render_bundle(bundle: DebateBundle, *, include_turns: bool = True) -> None:
    """Render debate metadata, transcript turns, and Judge Rubric Verdict."""
    debate = bundle.debate
    console.print(
        Panel(
            f"[bold white]{debate.topic}[/bold white]\n"
            f"[dim]ID:[/dim] {debate.id}  |  "
            f"[dim]Rounds:[/dim] {debate.rounds}  |  "
            f"[dim]Status:[/dim] {debate.status.value}\n"
            f"[dim]Proponent:[/dim] {debate.proponent_provider}/{debate.proponent_model}  |  "
            f"[dim]Opponent:[/dim] {debate.opponent_provider}/{debate.opponent_model}  |  "
            f"[dim]Judge:[/dim] {debate.judge_provider}/{debate.judge_model}",
            title="[bold blue]Multi-Agent Debate Session[/bold blue]",
            border_style="blue",
        )
    )

    if include_turns:
        for turn in bundle.turns:
            _render_turn(turn)

    if bundle.verdict is None:
        console.print("[yellow]No judge verdict recorded for this debate.[/yellow]")
        return

    verdict = bundle.verdict
    table = Table(
        title="Judge Rubric Scorecard",
        box=box.ROUNDED,
        border_style="yellow",
        show_header=True,
        header_style="bold yellow",
    )
    table.add_column("Criterion", style="bold")
    table.add_column("Proponent", justify="right", style="cyan")
    table.add_column("Opponent", justify="right", style="magenta")

    table.add_row(
        "Logic",
        f"{verdict.proponent_scores.logic}/10",
        f"{verdict.opponent_scores.logic}/10",
    )
    table.add_row(
        "Evidence",
        f"{verdict.proponent_scores.evidence}/10",
        f"{verdict.opponent_scores.evidence}/10",
    )
    table.add_row(
        "Rebuttal Strength",
        f"{verdict.proponent_scores.rebuttal_strength}/10",
        f"{verdict.opponent_scores.rebuttal_strength}/10",
    )
    table.add_row(
        "Clarity",
        f"{verdict.proponent_scores.clarity}/10",
        f"{verdict.opponent_scores.clarity}/10",
    )
    table.add_row(
        "[bold]Total[/bold]",
        f"[bold]{verdict.proponent_total}/40[/bold]",
        f"[bold]{verdict.opponent_total}/40[/bold]",
    )

    console.print(table)
    turning_points = "\n".join(f"• {pt}" for pt in verdict.key_turning_points)
    console.print(
        Panel(
            f"[bold green]Winner: {verdict.winner.value.upper()}[/bold green]\n\n"
            f"[bold]Summary:[/bold] {verdict.summary}\n\n"
            f"[bold]Reasoning:[/bold] {verdict.reasoning}\n\n"
            f"[bold]Key Turning Points:[/bold]\n{turning_points}",
            title=f"[bold yellow]Judge Verdict ({verdict.provider}/{verdict.model})[/bold yellow]",
            border_style="yellow",
            padding=(1, 2),
        )
    )


@app.command("run")
def run_command(
    topic: str = typer.Argument(..., help="Debate motion or proposition to argue."),
    rounds: int = typer.Option(
        3, "--rounds", "-r", min=1, max=10, help="Number of rebuttal rounds."
    ),
    out_md: Path | None = typer.Option(
        None, "--out-md", "-o", help="Optional path to save formatted Markdown transcript."
    ),
    proponent_provider: str | None = typer.Option(
        None, "--proponent-provider", help="Override Proponent provider."
    ),
    proponent_model: str | None = typer.Option(
        None, "--proponent-model", help="Override Proponent model."
    ),
    opponent_provider: str | None = typer.Option(
        None, "--opponent-provider", help="Override Opponent provider."
    ),
    opponent_model: str | None = typer.Option(
        None, "--opponent-model", help="Override Opponent model."
    ),
    judge_provider: str | None = typer.Option(
        None, "--judge-provider", help="Override Judge provider."
    ),
    judge_model: str | None = typer.Option(None, "--judge-model", help="Override Judge model."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database file."),
) -> None:
    """Run a multi-round debate between Proponent and Opponent with Judge rubric scoring."""
    cfg = load_config(db_path=db_path).with_role_overrides(
        proponent_provider=proponent_provider,
        proponent_model=proponent_model,
        opponent_provider=opponent_provider,
        opponent_model=opponent_model,
        judge_provider=judge_provider,
        judge_model=judge_model,
    )

    async def _execute() -> DebateBundle:
        async with Database(cfg.db_path) as db:
            orchestrator = DebateOrchestrator(cfg, db)
            return await orchestrator.run_debate(
                topic,
                rounds=rounds,
                on_turn=_render_turn,
            )

    console.print(f"\n[bold blue]Starting Debate:[/bold blue] {topic} ({rounds} rebuttal rounds)\n")
    bundle = asyncio.run(_execute())
    _render_bundle(bundle, include_turns=False)

    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(export_debate_markdown(bundle), encoding="utf-8")
        console.print(f"[green]Markdown transcript written to:[/green] {out_md}")


@app.command("history")
def history_command(
    limit: int = typer.Option(20, "--limit", "-n", min=1, max=200, help="Max debates to display."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database file."),
) -> None:
    """List past debates stored in SQLite."""
    cfg = load_config(db_path=db_path)

    async def _load() -> list[DebateBundle]:
        async with Database(cfg.db_path) as db:
            return await db.list_debates(limit=limit)

    bundles = asyncio.run(_load())
    if not bundles:
        console.print('[yellow]No debates recorded yet. Run `debate run "<topic>"` first.[/yellow]')
        return

    table = Table(
        title="Debate History",
        box=box.ROUNDED,
        border_style="blue",
        header_style="bold cyan",
    )
    table.add_column("ID", style="bold")
    table.add_column("Topic", overflow="fold")
    table.add_column("Rounds", justify="right")
    table.add_column("Status")
    table.add_column("Winner")
    table.add_column("Score (Pro vs Opp)", justify="right")
    table.add_column("Created At")

    for bundle in bundles:
        d = bundle.debate
        v = bundle.verdict
        winner_str = v.winner.value.upper() if v else "-"
        score_str = f"{v.proponent_total} - {v.opponent_total}" if v else "-"
        table.add_row(
            d.id,
            d.topic,
            str(d.rounds),
            d.status.value,
            winner_str,
            score_str,
            d.created_at,
        )

    console.print(table)


@app.command("show")
def show_command(
    debate_id: str = typer.Argument(..., help="Full debate ID or unique prefix."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database file."),
) -> None:
    """Display the full transcript and judge verdict for a saved debate."""
    cfg = load_config(db_path=db_path)

    async def _load() -> DebateBundle | None:
        async with Database(cfg.db_path) as db:
            return await db.get_debate(debate_id)

    bundle = asyncio.run(_load())
    if bundle is None:
        console.print(f"[red]Debate not found:[/red] {debate_id}")
        raise typer.Exit(code=1)

    _render_bundle(bundle, include_turns=True)


@app.command("export")
def export_command(
    debate_id: str = typer.Argument(..., help="Full debate ID or unique prefix."),
    out: Path = typer.Option(..., "--out", "-o", help="Output Markdown file path."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database file."),
) -> None:
    """Export a saved debate as a formatted Markdown transcript."""
    cfg = load_config(db_path=db_path)

    async def _load() -> DebateBundle | None:
        async with Database(cfg.db_path) as db:
            return await db.get_debate(debate_id)

    bundle = asyncio.run(_load())
    if bundle is None:
        console.print(f"[red]Debate not found:[/red] {debate_id}")
        raise typer.Exit(code=1)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(export_debate_markdown(bundle), encoding="utf-8")
    console.print(f"[green]Exported debate {bundle.debate.id} to:[/green] {out}")


@app.command("serve")
def serve_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host address."),
    port: int = typer.Option(8000, "--port", "-p", min=1, max=65535, help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable Uvicorn auto-reload."),
    db_path: Path | None = typer.Option(None, "--db-path", help="Path to SQLite database file."),
) -> None:
    """Start the FastAPI Multi-Agent Debate Arena Web UI and API server."""
    if db_path is not None:
        os.environ["DEBATE_DB_PATH"] = str(db_path)
    console.print(f"[bold green]Launching Debate Arena UI[/bold green] at http://{host}:{port}")
    uvicorn.run(
        "agent_debate.web:app",
        host=host,
        port=port,
        reload=reload,
    )
