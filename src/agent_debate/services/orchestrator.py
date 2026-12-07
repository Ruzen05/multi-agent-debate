"""Multi-round debate orchestrator and Markdown transcript exporter."""

from __future__ import annotations

import inspect
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from agent_debate.config import AppConfig
from agent_debate.db import Database
from agent_debate.models import (
    DebateBundle,
    DebateRecord,
    DebateRole,
    DebateStatus,
    DebateTurn,
    JudgeVerdict,
    TurnPhase,
    utc_now_iso,
)
from agent_debate.services.agents import LLMBackend, parse_judge_verdict

TurnCallback = Callable[[DebateTurn], Awaitable[None] | None]


def _build_debater_messages(
    *,
    role: DebateRole,
    topic: str,
    phase: TurnPhase,
    round_number: int,
    total_rounds: int,
    transcript: list[DebateTurn],
    opponent_last_claim: str,
) -> list[dict[str, str]]:
    """Build structured system + user prompts giving full transcript & rebuttal focus."""
    stance = "IN FAVOR OF (affirming)" if role == DebateRole.PROPONENT else "AGAINST (negating)"
    system_prompt = (
        f"You are the {role.value.upper()} in a formal, rigorous policy and technical debate. "
        f"You are arguing {stance} the motion: '{topic}'. "
        "Be analytical, concise (150-240 words), structured, and grounded in concrete "
        "mechanisms, evidence, and explicit comparison of trade-offs."
    )

    transcript_lines = []
    for turn in transcript:
        label = f"[{turn.phase.value.upper()} R{turn.round_number} | {turn.speaker.value.upper()}]"
        transcript_lines.append(f"{label}\n{turn.content}")
    transcript_block = "\n\n".join(transcript_lines) if transcript_lines else "No prior turns yet."

    if phase == TurnPhase.OPENING:
        task_instruction = (
            "Deliver your OPENING STATEMENT. Establish a clear thesis, 3 distinct pillars of "
            "argument, and the decision criterion the judge should apply."
        )
        if opponent_last_claim:
            task_instruction += (
                "\n\nYour opponent already opened with:\n"
                f"{opponent_last_claim}\n"
                "Frame your opening contrast while establishing your constructive case."
            )
    elif phase == TurnPhase.REBUTTAL:
        task_instruction = (
            f"Deliver REBUTTAL ROUND {round_number} of {total_rounds}. "
            "Directly quote or reference the opponent's most recent claim below, expose flaws "
            "in their logic or evidence, defend your own thesis, and weigh comparative impacts.\n\n"
            f"Opponent's latest claim to rebut:\n{opponent_last_claim}"
        )
    else:
        task_instruction = (
            "Deliver your CLOSING ARGUMENT. Synthesize the major clash points across all rounds, "
            "explain why your side wins on the key voting issues, and leave the judge with a "
            "crisp final comparison."
        )

    user_prompt = (
        f"Debate Motion: {topic}\n\n"
        f"Transcript So Far:\n{transcript_block}\n\n"
        f"Task:\n{task_instruction}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_judge_messages(topic: str, transcript: list[DebateTurn]) -> list[dict[str, str]]:
    """Build strict JSON rubric prompt for the impartial judge agent."""
    system_prompt = (
        "You are an impartial, expert debate adjudicator. Evaluate the debate strictly on "
        "argument quality, not personal opinion. Return ONLY valid JSON matching the requested "
        "schema, scoring both Proponent and Opponent from 0 to 10 on: "
        "`logic`, `evidence`, `rebuttal_strength`, and `clarity`."
    )

    formatted_turns = []
    for turn in transcript:
        header = (
            f"Turn {turn.turn_index} | {turn.phase.value.upper()} (Round {turn.round_number}) "
            f"| {turn.speaker.value.upper()}"
        )
        formatted_turns.append(f"### {header}\n{turn.content}")

    schema_hint = """{
  "winner": "proponent" | "opponent" | "draw",
  "proponent_scores": {
    "logic": 0-10,
    "evidence": 0-10,
    "rebuttal_strength": 0-10,
    "clarity": 0-10
  },
  "opponent_scores": {
    "logic": 0-10,
    "evidence": 0-10,
    "rebuttal_strength": 0-10,
    "clarity": 0-10
  },
  "summary": "2-3 sentence executive summary of the verdict",
  "reasoning": "Detailed comparative explanation referencing specific rounds",
  "key_turning_points": ["point 1", "point 2", "point 3"]
}"""

    user_prompt = (
        f"Motion: {topic}\n\n"
        f"Full Debate Transcript:\n\n{chr(10).join(formatted_turns)}\n\n"
        f"Respond ONLY with valid JSON conforming to:\n{schema_hint}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class DebateOrchestrator:
    """Coordinates multi-round debates, judge adjudication, and SQLite persistence."""

    def __init__(
        self,
        config: AppConfig,
        db: Database,
        backend: LLMBackend | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.backend = backend or LLMBackend(config)

    async def run_debate(
        self,
        topic: str,
        *,
        rounds: int | None = None,
        on_turn: TurnCallback | None = None,
    ) -> DebateBundle:
        """Execute Opening -> N Rebuttals -> Closing -> Judge Verdict and persist everything."""
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            raise ValueError("Debate topic must not be empty.")

        total_rounds = rounds if rounds is not None else self.config.default_rounds
        if total_rounds < 1 or total_rounds > 10:
            raise ValueError("Rounds must be between 1 and 10.")

        pro_cfg = self.config.resolve_agent(DebateRole.PROPONENT)
        opp_cfg = self.config.resolve_agent(DebateRole.OPPONENT)
        judge_cfg = self.config.resolve_agent(DebateRole.JUDGE)

        debate_id = uuid.uuid4().hex[:12]
        record = DebateRecord(
            id=debate_id,
            topic=cleaned_topic,
            rounds=total_rounds,
            status=DebateStatus.RUNNING,
            proponent_provider=pro_cfg.provider,
            proponent_model=pro_cfg.model,
            opponent_provider=opp_cfg.provider,
            opponent_model=opp_cfg.model,
            judge_provider=judge_cfg.provider,
            judge_model=judge_cfg.model,
        )
        await self.db.create_debate(record)

        turns: list[DebateTurn] = []
        turn_schedule: list[tuple[TurnPhase, int, DebateRole]] = [
            (TurnPhase.OPENING, 1, DebateRole.PROPONENT),
            (TurnPhase.OPENING, 1, DebateRole.OPPONENT),
        ]
        for round_idx in range(1, total_rounds + 1):
            turn_schedule.append((TurnPhase.REBUTTAL, round_idx, DebateRole.PROPONENT))
            turn_schedule.append((TurnPhase.REBUTTAL, round_idx, DebateRole.OPPONENT))
        turn_schedule.append((TurnPhase.CLOSING, total_rounds, DebateRole.PROPONENT))
        turn_schedule.append((TurnPhase.CLOSING, total_rounds, DebateRole.OPPONENT))

        try:
            for turn_index, (phase, round_number, speaker) in enumerate(turn_schedule, start=1):
                opponent_role = (
                    DebateRole.OPPONENT if speaker == DebateRole.PROPONENT else DebateRole.PROPONENT
                )
                opponent_turns = [t for t in turns if t.speaker == opponent_role]
                opponent_last_claim = opponent_turns[-1].content if opponent_turns else ""

                messages = _build_debater_messages(
                    role=speaker,
                    topic=cleaned_topic,
                    phase=phase,
                    round_number=round_number,
                    total_rounds=total_rounds,
                    transcript=turns,
                    opponent_last_claim=opponent_last_claim,
                )
                resp = await self.backend.generate(
                    speaker,
                    messages,
                    topic=cleaned_topic,
                    phase=phase,
                    round_number=round_number,
                    opponent_last_claim=opponent_last_claim,
                )
                turn = DebateTurn(
                    debate_id=debate_id,
                    turn_index=turn_index,
                    round_number=round_number,
                    phase=phase,
                    speaker=speaker,
                    content=resp.content,
                    provider=resp.provider,
                    model=resp.model,
                    latency_ms=resp.latency_ms,
                )
                await self.db.add_turn(turn)
                turns.append(turn)

                if on_turn is not None:
                    callback_result: Any = on_turn(turn)
                    if inspect.isawaitable(callback_result):
                        await callback_result

            judge_messages = _build_judge_messages(cleaned_topic, turns)
            judge_resp = await self.backend.generate(
                DebateRole.JUDGE,
                judge_messages,
                topic=cleaned_topic,
                transcript_turns=turns,
                json_mode=True,
            )
            verdict: JudgeVerdict = parse_judge_verdict(
                judge_resp.content,
                debate_id=debate_id,
                topic=cleaned_topic,
                provider=judge_resp.provider,
                model=judge_resp.model,
                turns=turns,
            )
            await self.db.save_verdict(verdict)

            completed_at = utc_now_iso()
            await self.db.update_debate_status(
                debate_id,
                DebateStatus.COMPLETED,
                completed_at=completed_at,
            )
            record.status = DebateStatus.COMPLETED
            record.completed_at = completed_at

            return DebateBundle(debate=record, turns=turns, verdict=verdict)
        except Exception:
            await self.db.update_debate_status(debate_id, DebateStatus.FAILED)
            raise


def export_debate_markdown(bundle: DebateBundle) -> str:
    """Format a complete debate bundle into a clean Markdown transcript and scorecard."""
    debate = bundle.debate
    verdict = bundle.verdict

    lines: list[str] = [
        f"# Debate Transcript: {debate.topic}",
        "",
        "## Session Metadata",
        "",
        f"- **Debate ID:** `{debate.id}`",
        f"- **Status:** `{debate.status.value}`",
        f"- **Rebuttal Rounds:** {debate.rounds}",
        f"- **Created At:** {debate.created_at}",
        f"- **Completed At:** {debate.completed_at or 'N/A'}",
        f"- **Proponent:** `{debate.proponent_provider}/{debate.proponent_model}`",
        f"- **Opponent:** `{debate.opponent_provider}/{debate.opponent_model}`",
        f"- **Judge:** `{debate.judge_provider}/{debate.judge_model}`",
        "",
    ]

    if verdict is not None:
        lines.extend(
            [
                "## Judge Rubric Verdict",
                "",
                f"- **Winner:** **{verdict.winner.value.upper()}**",
                f"- **Total Score:** Proponent **{verdict.proponent_total}/40** vs. "
                f"Opponent **{verdict.opponent_total}/40**",
                f"- **Adjudicated By:** `{verdict.provider}/{verdict.model}`",
                "",
                "| Criterion | Proponent | Opponent |",
                "|---|---:|---:|",
                f"| Logic | {verdict.proponent_scores.logic}/10 | "
                f"{verdict.opponent_scores.logic}/10 |",
                f"| Evidence | {verdict.proponent_scores.evidence}/10 | "
                f"{verdict.opponent_scores.evidence}/10 |",
                f"| Rebuttal Strength | {verdict.proponent_scores.rebuttal_strength}/10 | "
                f"{verdict.opponent_scores.rebuttal_strength}/10 |",
                f"| Clarity | {verdict.proponent_scores.clarity}/10 | "
                f"{verdict.opponent_scores.clarity}/10 |",
                f"| **Total** | **{verdict.proponent_total}/40** | "
                f"**{verdict.opponent_total}/40** |",
                "",
                f"**Summary:** {verdict.summary}",
                "",
                f"**Reasoning:** {verdict.reasoning}",
                "",
            ]
        )
        if verdict.key_turning_points:
            lines.append("### Key Turning Points")
            lines.append("")
            for point in verdict.key_turning_points:
                lines.append(f"- {point}")
            lines.append("")

    lines.extend(["## Debate Transcript", ""])
    for turn in bundle.turns:
        phase_label = turn.phase.value.title()
        speaker_label = turn.speaker.value.title()
        if turn.phase == TurnPhase.REBUTTAL:
            heading = (
                f"### Turn {turn.turn_index}: {phase_label} "
                f"Round {turn.round_number} — {speaker_label}"
            )
        else:
            heading = f"### Turn {turn.turn_index}: {phase_label} — {speaker_label}"
        lines.extend(
            [
                heading,
                "",
                f"*Model: `{turn.provider}/{turn.model}` · Latency: {turn.latency_ms} ms*",
                "",
                turn.content.strip(),
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"
