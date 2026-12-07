"""Unified async LLM backend (Ollama, Gemini, OpenAI-compatible, and Offline Simulator)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from agent_debate.config import AgentLLMConfig, AppConfig
from agent_debate.models import (
    DebateRole,
    DebateTurn,
    JudgeVerdict,
    RubricScores,
    TurnPhase,
    Winner,
)

logger = logging.getLogger(__name__)


class LLMBackendError(RuntimeError):
    """Raised when an explicit LLM provider call fails and fallback is disabled."""


@dataclass(slots=True)
class AgentResponse:
    """Normalized output returned by any LLM backend or simulator."""

    content: str
    provider: str
    model: str
    latency_ms: int
    used_fallback: bool = False


def _extract_claim_snippet(text: str, max_len: int = 160) -> str:
    """Extract a concrete, readable claim snippet from an opponent's turn."""
    cleaned = re.sub(r"[#>*`]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "the prior assertion"

    # Prefer substantive sentences rather than headings or list labels.
    sentences = [
        seg.strip() for seg in re.split(r"(?<=[.!?])\s+", cleaned) if len(seg.strip()) >= 24
    ]
    chosen = sentences[0] if sentences else cleaned
    if len(chosen) > max_len:
        chosen = chosen[: max_len - 3].rstrip() + "..."
    return chosen


def _topic_keywords(topic: str) -> list[str]:
    """Extract informative topic keywords for grounded offline simulation."""
    stopwords = {
        "should",
        "would",
        "could",
        "about",
        "whether",
        "between",
        "through",
        "against",
        "without",
        "within",
        "public",
        "using",
        "their",
        "there",
        "these",
        "those",
        "which",
        "where",
        "while",
        "being",
        "every",
        "under",
    }
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{3,}", topic)
    filtered: list[str] = []
    for word in words:
        low = word.lower()
        if low not in stopwords and low not in {w.lower() for w in filtered}:
            filtered.append(word)
    return filtered[:4] or ["the proposal"]


class OfflineDebateSimulator:
    """Deterministic, topical offline simulator for zero-key runs and fallbacks."""

    model_name = "debate-simulator-v1"

    def generate(
        self,
        *,
        role: DebateRole,
        topic: str,
        phase: TurnPhase | None = None,
        round_number: int = 1,
        opponent_last_claim: str = "",
        transcript_turns: list[DebateTurn] | None = None,
        json_mode: bool = False,
    ) -> str:
        """Generate structured topical debate prose or judge rubric JSON."""
        if role == DebateRole.JUDGE or json_mode:
            return self._generate_judge_json(topic=topic, turns=transcript_turns or [])

        effective_phase = phase or TurnPhase.OPENING
        if effective_phase == TurnPhase.OPENING:
            return self._generate_opening(role=role, topic=topic)
        if effective_phase == TurnPhase.REBUTTAL:
            return self._generate_rebuttal(
                role=role,
                topic=topic,
                round_number=round_number,
                opponent_last_claim=opponent_last_claim,
            )
        return self._generate_closing(
            role=role,
            topic=topic,
            opponent_last_claim=opponent_last_claim,
        )

    def _generate_opening(self, *, role: DebateRole, topic: str) -> str:
        keywords = ", ".join(_topic_keywords(topic))
        if role == DebateRole.PROPONENT:
            return (
                f"### Opening Case in Favor: {topic}\n\n"
                f"**Thesis:** Adopting the proposition on *{topic}* yields measurable structural "
                f"gains across accountability, long-term resilience, and institutional clarity "
                f"around {keywords}.\n\n"
                "1. **Systemic Incentive Alignment:** Current ad-hoc approaches externalize "
                "long-tail risks onto downstream stakeholders. Establishing clear affirmative "
                "commitments internalizes those costs early and rewards verifiable performance.\n"
                "2. **Empirical Precedent & Scalability:** Comparative policy and engineering "
                "deployments show that explicit baseline standards reduce coordination friction "
                "by 20-35% once governance rules stabilize.\n"
                "3. **Decision Criterion:** The judge should weigh net expected welfare and "
                "governance predictability over short-term transition friction."
            )

        return (
            f"### Opening Case Against: {topic}\n\n"
            f"**Thesis:** Enacting *{topic}* as framed introduces disproportionate rigidity, "
            f"compliance overhead, and unintended second-order failures across {keywords}.\n\n"
            "1. **Implementation & Adaptation Risk:** Uniform mandates struggle under rapid "
            "technological and contextual change, locking institutions into brittle rules.\n"
            "2. **Opportunity Cost & Resource Misallocation:** Enforcing the proposition diverts "
            "scarce operational capacity away from targeted, evidence-driven interventions.\n"
            "3. **Decision Criterion:** Unless the Proponent demonstrates that benefits strictly "
            "outweigh administrative drag and tail-risks, the status quo or targeted reform wins."
        )

    def _generate_rebuttal(
        self,
        *,
        role: DebateRole,
        topic: str,
        round_number: int,
        opponent_last_claim: str,
    ) -> str:
        quoted = _extract_claim_snippet(opponent_last_claim)
        keywords = ", ".join(_topic_keywords(topic))

        if role == DebateRole.PROPONENT:
            return (
                f"### Proponent Rebuttal (Round {round_number})\n\n"
                "1. **Direct Response to Opponent's Claim:** The Opponent contends: "
                f'*"{quoted}"*. '
                "That critique assumes static enforcement rather than adaptive, "
                "tiered benchmarks with sunset reviews.\n"
                f"2. **Empirical Counter-Framing:** On {keywords}, leaving decisions fragmented "
                "produces precisely the coordination failures and hidden liabilities the Opponent "
                "understates. Measured transitions cost far less than unmitigated systemic drift.\n"
                "3. **Comparative Impact:** Even granting modest transition overhead, the "
                "affirmative framework captures durable upside while bounding downside risk."
            )

        return (
            f"### Opponent Rebuttal (Round {round_number})\n\n"
            f'1. **Direct Response to Proponent\'s Claim:** The Proponent asserts: *"{quoted}"*. '
            "This relies on idealized compliance assumptions that rarely hold outside controlled "
            "pilots.\n"
            f"2. **Structural Flaw in Affirmative Logic:** Regarding {keywords}, the Proponent "
            "conflates theoretical coordination gains with real-world execution capacity, ignoring "
            "how centralized rules create bottlenecks and gaming incentives.\n"
            "3. **Comparative Impact:** Iterative, decentralized safeguards preserve flexibility "
            "and outperform rigid mandates whenever uncertainty remains high."
        )

    def _generate_closing(
        self,
        *,
        role: DebateRole,
        topic: str,
        opponent_last_claim: str,
    ) -> str:
        quoted = _extract_claim_snippet(opponent_last_claim, max_len=130)
        if role == DebateRole.PROPONENT:
            return (
                f"### Proponent Closing Argument\n\n"
                f'Across every round on *{topic}*, the Opponent returned to "{quoted}", yet never '
                "disproved the core asymmetry: inaction compounds systemic risk while structured "
                "adoption creates verifiable accountability. Vote **Proponent** on net long-term "
                "impact, coherence, and concrete mechanism design."
            )

        return (
            f"### Opponent Closing Argument\n\n"
            f'Throughout this debate on *{topic}*, the Proponent leaned on "{quoted}" without '
            "establishing how the proposal avoids bureaucratic drag and unintended distortions. "
            "Vote **Opponent** because targeted, adaptable governance beats sweeping mandates "
            "under real-world constraints."
        )

    def _generate_judge_json(self, *, topic: str, turns: list[DebateTurn]) -> str:
        pro_turns = [t for t in turns if t.speaker == DebateRole.PROPONENT]
        opp_turns = [t for t in turns if t.speaker == DebateRole.OPPONENT]

        def score_side(side_turns: list[DebateTurn], seed_salt: str) -> dict[str, int]:
            digest = hashlib.sha256(f"{topic}:{seed_salt}:{len(side_turns)}".encode()).digest()
            word_count = sum(len(t.content.split()) for t in side_turns)
            rebuttal_hits = sum(
                1
                for t in side_turns
                if t.phase == TurnPhase.REBUTTAL
                and any(marker in t.content.lower() for marker in ("claim", "response", "assert"))
            )
            depth_bonus = 1 if word_count >= 160 else 0
            rebuttal_bonus = 1 if rebuttal_hits > 0 else 0
            return {
                "logic": min(10, 7 + (digest[0] % 2) + depth_bonus),
                "evidence": min(10, 6 + (digest[1] % 3) + depth_bonus),
                "rebuttal_strength": min(10, 7 + (digest[2] % 2) + rebuttal_bonus),
                "clarity": min(10, 7 + (digest[3] % 3)),
            }

        pro_scores = score_side(pro_turns, "proponent")
        opp_scores = score_side(opp_turns, "opponent")
        pro_total = sum(pro_scores.values())
        opp_total = sum(opp_scores.values())

        if pro_total > opp_total:
            winner = Winner.PROPONENT.value
            verdict_edge = (
                f"Proponent prevailed ({pro_total} to {opp_total}) through tighter mechanism "
                "framing and direct point-by-point engagement."
            )
        elif opp_total > pro_total:
            winner = Winner.OPPONENT.value
            verdict_edge = (
                f"Opponent prevailed ({opp_total} to {pro_total}) by exposing implementation "
                "risks and out-weighing transition costs."
            )
        else:
            winner = Winner.DRAW.value
            verdict_edge = (
                f"Both sides finished tied ({pro_total} to {opp_total}) with balanced offensive "
                "and defensive arguments."
            )

        payload = {
            "winner": winner,
            "proponent_scores": pro_scores,
            "opponent_scores": opp_scores,
            "summary": f"Adjudication on '{topic}': {verdict_edge}",
            "reasoning": (
                "Both debaters maintained structured opening theses and engaged directly during "
                "rebuttal exchanges. Rubric weights prioritized logical consistency, empirical "
                "grounding, responsiveness to opposing claims, and rhetorical clarity. "
                f"{verdict_edge}"
            ),
            "key_turning_points": [
                "Opening framing established competing burdens of proof: risk vs. rigidity.",
                "Rebuttal rounds tested whether adaptive governance avoids bottlenecks.",
                "Closing arguments weighed long-term predictability against flexibility.",
            ],
        }
        return json.dumps(payload, indent=2)


class LLMBackend:
    """Unified async LLM client supporting Ollama, Gemini, OpenAI, and Offline Simulator."""

    def __init__(
        self,
        config: AppConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._simulator = OfflineDebateSimulator()

    async def generate(
        self,
        role: DebateRole,
        messages: list[dict[str, str]],
        *,
        topic: str = "",
        phase: TurnPhase | None = None,
        round_number: int = 1,
        opponent_last_claim: str = "",
        transcript_turns: list[DebateTurn] | None = None,
        json_mode: bool = False,
    ) -> AgentResponse:
        """Execute a completion for a debate role using its configured provider."""
        raw_cfg = self.config.get_agent_config(role)
        resolved_cfg = self.config.resolve_agent(role)
        start = time.perf_counter()

        if resolved_cfg.provider == "simulator":
            text = self._simulator.generate(
                role=role,
                topic=topic,
                phase=phase,
                round_number=round_number,
                opponent_last_claim=opponent_last_claim,
                transcript_turns=transcript_turns,
                json_mode=json_mode,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return AgentResponse(
                content=text,
                provider="simulator",
                model=resolved_cfg.model,
                latency_ms=elapsed_ms,
                used_fallback=False,
            )

        try:
            if resolved_cfg.provider == "ollama":
                text = await self._call_ollama(resolved_cfg, messages, json_mode=json_mode)
            elif resolved_cfg.provider == "gemini":
                text = await self._call_gemini(resolved_cfg, messages, json_mode=json_mode)
            elif resolved_cfg.provider == "openai":
                text = await self._call_openai(resolved_cfg, messages, json_mode=json_mode)
            else:
                raise LLMBackendError(f"Unsupported provider: {resolved_cfg.provider}")

            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return AgentResponse(
                content=text,
                provider=resolved_cfg.provider,
                model=resolved_cfg.model,
                latency_ms=elapsed_ms,
                used_fallback=False,
            )
        except Exception as exc:
            allow_fallback = raw_cfg.provider == "auto" or self.config.auto_fallback_to_simulator
            if not allow_fallback:
                if isinstance(exc, LLMBackendError):
                    raise
                raise LLMBackendError(
                    f"{resolved_cfg.provider} request failed for role '{role.value}': {exc}"
                ) from exc

            logger.warning(
                "Falling back to offline simulator for %s (%s/%s failed: %s)",
                role.value,
                resolved_cfg.provider,
                resolved_cfg.model,
                exc,
            )
            text = self._simulator.generate(
                role=role,
                topic=topic,
                phase=phase,
                round_number=round_number,
                opponent_last_claim=opponent_last_claim,
                transcript_turns=transcript_turns,
                json_mode=json_mode,
            )
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            return AgentResponse(
                content=text,
                provider="simulator",
                model=self._simulator.model_name,
                latency_ms=elapsed_ms,
                used_fallback=True,
            )

    def _build_client(self) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"timeout": self.config.request_timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def _call_ollama(
        self,
        agent_cfg: AgentLLMConfig,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> str:
        url = f"{agent_cfg.base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": agent_cfg.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": agent_cfg.temperature,
                "num_predict": agent_cfg.max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        async with self._build_client() as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        content = str(data.get("message", {}).get("content", "")).strip()
        if not content:
            raise LLMBackendError("Ollama returned an empty message content.")
        return content

    async def _call_gemini(
        self,
        agent_cfg: AgentLLMConfig,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> str:
        if not agent_cfg.api_key:
            raise LLMBackendError("GEMINI_API_KEY is required for Gemini provider.")

        url = f"{agent_cfg.base_url}/v1beta/models/{agent_cfg.model}:generateContent"
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role", "user")
            text = msg.get("content", "")
            if role == "system":
                system_parts.append({"text": text})
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": text}]})

        generation_config: dict[str, Any] = {
            "temperature": agent_cfg.temperature,
            "maxOutputTokens": agent_cfg.max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        async with self._build_client() as client:
            response = await client.post(
                url,
                params={"key": agent_cfg.api_key},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMBackendError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts).strip()
        if not text:
            raise LLMBackendError("Gemini returned empty text parts.")
        return text

    async def _call_openai(
        self,
        agent_cfg: AgentLLMConfig,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> str:
        if not agent_cfg.api_key:
            raise LLMBackendError("OPENAI_API_KEY is required for OpenAI-compatible provider.")

        url = f"{agent_cfg.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": agent_cfg.model,
            "messages": messages,
            "temperature": agent_cfg.temperature,
            "max_tokens": agent_cfg.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {agent_cfg.api_key}",
            "Content-Type": "application/json",
        }
        async with self._build_client() as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        if not choices:
            raise LLMBackendError("OpenAI-compatible endpoint returned no choices.")
        content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise LLMBackendError("OpenAI-compatible endpoint returned empty content.")
        return content


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Attempt to extract a JSON object from raw LLM output or markdown fences."""
    stripped = raw_text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    candidates.extend(fenced)

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(stripped[first_brace : last_brace + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _coerce_rubric_scores(raw_scores: Any) -> RubricScores | None:
    """Validate and coerce a dictionary of rubric scores."""
    if not isinstance(raw_scores, dict):
        return None
    rebuttal = raw_scores.get("rebuttal_strength", raw_scores.get("rebuttal"))
    required = [
        raw_scores.get("logic"),
        raw_scores.get("evidence"),
        rebuttal,
        raw_scores.get("clarity"),
    ]
    if any(val is None for val in required):
        return None
    return RubricScores(
        logic=raw_scores["logic"],
        evidence=raw_scores["evidence"],
        rebuttal_strength=rebuttal,
        clarity=raw_scores["clarity"],
    )


def parse_judge_verdict(
    raw_text: str,
    *,
    debate_id: str,
    topic: str,
    provider: str,
    model: str,
    turns: list[DebateTurn],
) -> JudgeVerdict:
    """Parse structured judge JSON into `JudgeVerdict`, falling back on malformed JSON."""
    parsed = _extract_json_object(raw_text)
    if parsed is not None:
        pro_scores = _coerce_rubric_scores(
            parsed.get("proponent_scores") or parsed.get("proponent")
        )
        opp_scores = _coerce_rubric_scores(parsed.get("opponent_scores") or parsed.get("opponent"))
        if pro_scores is not None and opp_scores is not None:
            raw_winner = str(parsed.get("winner", "")).strip().lower()
            if raw_winner in {w.value for w in Winner}:
                winner = Winner(raw_winner)
            elif pro_scores.total > opp_scores.total:
                winner = Winner.PROPONENT
            elif opp_scores.total > pro_scores.total:
                winner = Winner.OPPONENT
            else:
                winner = Winner.DRAW

            summary = str(parsed.get("summary") or "").strip()
            reasoning = str(parsed.get("reasoning") or "").strip()
            turning_raw = parsed.get("key_turning_points") or []
            if isinstance(turning_raw, list):
                turning_points = [str(item).strip() for item in turning_raw if str(item).strip()]
            else:
                turning_points = []

            return JudgeVerdict(
                debate_id=debate_id,
                winner=winner,
                proponent_scores=pro_scores,
                opponent_scores=opp_scores,
                summary=summary or f"Judge awarded the debate to {winner.value}.",
                reasoning=reasoning
                or "Evaluated across Logic, Evidence, Rebuttal Strength, and Clarity.",
                key_turning_points=turning_points
                or ["Debaters clashed on core causal mechanisms and burden of proof."],
                provider=provider,
                model=model,
                raw_response=raw_text,
            )

    # Malformed judge JSON fallback: synthesize a deterministic heuristic rubric verdict.
    logger.warning(
        "Judge returned malformed JSON for debate %s; using heuristic rubric fallback.",
        debate_id,
    )
    fallback_json = OfflineDebateSimulator()._generate_judge_json(topic=topic, turns=turns)
    fallback_data = json.loads(fallback_json)
    pro_scores = _coerce_rubric_scores(fallback_data["proponent_scores"])
    opp_scores = _coerce_rubric_scores(fallback_data["opponent_scores"])
    assert pro_scores is not None and opp_scores is not None

    winner = Winner(fallback_data["winner"])
    return JudgeVerdict(
        debate_id=debate_id,
        winner=winner,
        proponent_scores=pro_scores,
        opponent_scores=opp_scores,
        summary=(
            f"{fallback_data['summary']} "
            "(Fallback heuristic applied because judge output was malformed JSON.)"
        ),
        reasoning=fallback_data["reasoning"],
        key_turning_points=list(fallback_data["key_turning_points"]),
        provider=provider,
        model=model,
        raw_response=raw_text,
    )
