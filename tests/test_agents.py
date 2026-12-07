"""Tests for unified LLMBackend (Ollama, Gemini, OpenAI, Simulator) and judge parsing."""

from __future__ import annotations

import json

import httpx
import pytest

from agent_debate.config import AgentLLMConfig, AppConfig
from agent_debate.models import DebateRole, DebateTurn, TurnPhase, Winner
from agent_debate.services.agents import (
    LLMBackend,
    LLMBackendError,
    OfflineDebateSimulator,
    parse_judge_verdict,
)


def _sample_turns(debate_id: str = "deb-test") -> list[DebateTurn]:
    return [
        DebateTurn(
            debate_id=debate_id,
            turn_index=1,
            round_number=1,
            phase=TurnPhase.OPENING,
            speaker=DebateRole.PROPONENT,
            content="Automated audits improve reliability and establish clear accountability.",
            provider="simulator",
            model="debate-simulator-v1",
        ),
        DebateTurn(
            debate_id=debate_id,
            turn_index=2,
            round_number=1,
            phase=TurnPhase.OPENING,
            speaker=DebateRole.OPPONENT,
            content="Mandatory audits slow release cycles and burden small teams.",
            provider="simulator",
            model="debate-simulator-v1",
        ),
    ]


async def test_ollama_backend_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "Ollama argument text."}},
        )

    cfg = AppConfig(
        proponent=AgentLLMConfig(role=DebateRole.PROPONENT, provider="ollama", model="qwen2.5:7b"),
        ollama_base_url="http://mock-ollama:11434",
        auto_fallback_to_simulator=False,
    )
    backend = LLMBackend(cfg, transport=httpx.MockTransport(handler))
    resp = await backend.generate(
        DebateRole.PROPONENT,
        [
            {"role": "system", "content": "You are proponent."},
            {"role": "user", "content": "Argue the topic."},
        ],
        json_mode=True,
    )

    assert resp.content == "Ollama argument text."
    assert resp.provider == "ollama"
    assert resp.model == "qwen2.5:7b"
    assert resp.used_fallback is False
    assert captured["url"] == "http://mock-ollama:11434/api/chat"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen2.5:7b"
    assert body["stream"] is False
    assert body["format"] == "json"


async def test_gemini_backend_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Gemini structured rebuttal."}],
                        }
                    }
                ]
            },
        )

    cfg = AppConfig(
        gemini_api_key="test-gem-key",
        gemini_base_url="https://mock-gemini.local",
        opponent=AgentLLMConfig(
            role=DebateRole.OPPONENT,
            provider="gemini",
            model="gemini-2.5-flash",
        ),
        auto_fallback_to_simulator=False,
    )
    backend = LLMBackend(cfg, transport=httpx.MockTransport(handler))
    resp = await backend.generate(
        DebateRole.OPPONENT,
        [
            {"role": "system", "content": "System instructions"},
            {"role": "user", "content": "Rebut proponent"},
        ],
        json_mode=True,
    )

    assert resp.content == "Gemini structured rebuttal."
    assert resp.provider == "gemini"
    assert resp.model == "gemini-2.5-flash"
    assert (
        captured["url"]
        == "https://mock-gemini.local/v1beta/models/gemini-2.5-flash:generateContent?key=test-gem-key"
    )
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["systemInstruction"] == {"parts": [{"text": "System instructions"}]}
    assert body["generationConfig"]["responseMimeType"] == "application/json"


async def test_openai_backend_mock_transport() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "OpenAI closing statement.",
                        }
                    }
                ]
            },
        )

    cfg = AppConfig(
        openai_api_key="sk-mock-123",
        openai_base_url="https://mock-openai.local/v1",
        judge=AgentLLMConfig(role=DebateRole.JUDGE, provider="openai", model="gpt-4o-mini"),
        auto_fallback_to_simulator=False,
    )
    backend = LLMBackend(cfg, transport=httpx.MockTransport(handler))
    resp = await backend.generate(
        DebateRole.JUDGE,
        [{"role": "user", "content": "Judge this debate."}],
        json_mode=True,
    )

    assert resp.content == "OpenAI closing statement."
    assert resp.provider == "openai"
    assert captured["url"] == "https://mock-openai.local/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-mock-123"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {"type": "json_object"}


async def test_simulator_fallback_on_http_failure() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream unavailable"})

    cfg = AppConfig(
        openai_api_key="sk-mock-123",
        proponent=AgentLLMConfig(role=DebateRole.PROPONENT, provider="auto"),
        auto_fallback_to_simulator=True,
    )
    backend = LLMBackend(cfg, transport=httpx.MockTransport(failing_handler))
    resp = await backend.generate(
        DebateRole.PROPONENT,
        [{"role": "user", "content": "Open on open-source AI"}],
        topic="Open-source AI improves safety",
        phase=TurnPhase.OPENING,
    )

    assert resp.provider == "simulator"
    assert resp.used_fallback is True
    assert "Open-source AI improves safety" in resp.content


async def test_explicit_provider_raises_when_fallback_disabled() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server error")

    cfg = AppConfig(
        ollama_base_url="http://mock-ollama:11434",
        proponent=AgentLLMConfig(role=DebateRole.PROPONENT, provider="ollama", model="llama3.2"),
        auto_fallback_to_simulator=False,
    )
    backend = LLMBackend(cfg, transport=httpx.MockTransport(failing_handler))

    with pytest.raises(LLMBackendError, match="ollama request failed"):
        await backend.generate(
            DebateRole.PROPONENT,
            [{"role": "user", "content": "Open"}],
        )


def test_offline_simulator_rebuttal_references_opponent_claim() -> None:
    sim = OfflineDebateSimulator()
    opponent_claim = "Centralized licensing slows down independent safety researchers."
    rebuttal = sim.generate(
        role=DebateRole.PROPONENT,
        topic="Compute thresholds for frontier AI audits",
        phase=TurnPhase.REBUTTAL,
        round_number=2,
        opponent_last_claim=opponent_claim,
    )

    assert "Round 2" in rebuttal
    assert "Centralized licensing slows down independent safety researchers." in rebuttal


def test_parse_judge_verdict_fenced_and_clamped() -> None:
    raw = """Here is the adjudication:
```json
{
  "winner": "proponent",
  "proponent_scores": {"logic": 14, "evidence": 8, "rebuttal_strength": 9, "clarity": 8},
  "opponent_scores": {"logic": 7, "evidence": -2, "rebuttal_strength": 7, "clarity": 7},
  "summary": "Proponent offered stronger mechanisms.",
  "reasoning": "Rebuttal round 2 resolved the core trade-off.",
  "key_turning_points": ["Mechanism comparison", "Risk internalization"]
}
```"""
    verdict = parse_judge_verdict(
        raw,
        debate_id="deb-1",
        topic="Sample motion",
        provider="gemini",
        model="gemini-2.5-flash",
        turns=_sample_turns("deb-1"),
    )

    assert verdict.winner == Winner.PROPONENT
    assert verdict.proponent_scores.logic == 10
    assert verdict.opponent_scores.evidence == 0
    assert verdict.proponent_total == 35
    assert verdict.opponent_total == 21
    assert verdict.key_turning_points == ["Mechanism comparison", "Risk internalization"]


def test_parse_judge_verdict_malformed_json_fallback() -> None:
    malformed = "I think proponent won, logic 9/10, {not valid json at all!!!"
    turns = _sample_turns("deb-bad-json")
    verdict = parse_judge_verdict(
        malformed,
        debate_id="deb-bad-json",
        topic="Carbon border adjustments",
        provider="openai",
        model="gpt-4o-mini",
        turns=turns,
    )

    assert verdict.debate_id == "deb-bad-json"
    assert verdict.winner in {Winner.PROPONENT, Winner.OPPONENT, Winner.DRAW}
    assert 0 <= verdict.proponent_total <= 40
    assert 0 <= verdict.opponent_total <= 40
    assert verdict.raw_response == malformed
    assert "malformed JSON" in verdict.summary
