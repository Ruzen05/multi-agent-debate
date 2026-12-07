"""Typed application configuration and multi-model provider resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from agent_debate.models import DebateRole

ProviderName = Literal["auto", "ollama", "gemini", "openai", "simulator"]
VALID_PROVIDERS: frozenset[str] = frozenset({"auto", "ollama", "gemini", "openai", "simulator"})

DEFAULT_MODELS: dict[str, str] = {
    "ollama": "llama3.2",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "simulator": "debate-simulator-v1",
}

DEFAULT_BASE_URLS: dict[str, str] = {
    "ollama": "http://localhost:11434",
    "gemini": "https://generativelanguage.googleapis.com",
    "openai": "https://api.openai.com/v1",
    "simulator": "local://simulator",
}


def _normalize_provider(raw: str | None, fallback: str = "auto") -> ProviderName:
    value = (raw or fallback).strip().lower()
    if value not in VALID_PROVIDERS:
        valid_list = ", ".join(sorted(VALID_PROVIDERS))
        raise ValueError(f"Unsupported LLM provider '{value}'. Expected one of: {valid_list}")
    return value  # type: ignore[return-value]


@dataclass(slots=True)
class AgentLLMConfig:
    """Provider and model configuration for a single debate agent role."""

    role: DebateRole
    provider: ProviderName = "auto"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    temperature: float = 0.7
    max_tokens: int = 900

    def with_overrides(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> AgentLLMConfig:
        """Return a copy of this config with optional provider/model overrides."""
        next_provider = _normalize_provider(provider, self.provider) if provider else self.provider
        next_model = model.strip() if model and model.strip() else self.model
        if provider and next_provider != self.provider and not (model and model.strip()):
            next_model = ""
        return AgentLLMConfig(
            role=self.role,
            provider=next_provider,
            model=next_model,
            base_url=self.base_url,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )


@dataclass(slots=True)
class AppConfig:
    """Central typed configuration for Multi-Agent Debate Arena."""

    db_path: Path = field(default_factory=lambda: Path("data/debates.db"))
    llm_provider: ProviderName = "auto"
    default_rounds: int = 3
    request_timeout: float = 60.0
    auto_fallback_to_simulator: bool = True

    ollama_base_url: str = DEFAULT_BASE_URLS["ollama"]
    ollama_model: str = DEFAULT_MODELS["ollama"]

    gemini_api_key: str = ""
    gemini_base_url: str = DEFAULT_BASE_URLS["gemini"]
    gemini_model: str = DEFAULT_MODELS["gemini"]

    openai_api_key: str = ""
    openai_base_url: str = DEFAULT_BASE_URLS["openai"]
    openai_model: str = DEFAULT_MODELS["openai"]

    proponent: AgentLLMConfig = field(
        default_factory=lambda: AgentLLMConfig(role=DebateRole.PROPONENT, temperature=0.7)
    )
    opponent: AgentLLMConfig = field(
        default_factory=lambda: AgentLLMConfig(role=DebateRole.OPPONENT, temperature=0.7)
    )
    judge: AgentLLMConfig = field(
        default_factory=lambda: AgentLLMConfig(role=DebateRole.JUDGE, temperature=0.2)
    )

    def get_agent_config(self, role: DebateRole) -> AgentLLMConfig:
        """Return the raw per-role configuration."""
        if role == DebateRole.PROPONENT:
            return self.proponent
        if role == DebateRole.OPPONENT:
            return self.opponent
        return self.judge

    def resolve_provider(self, agent_cfg: AgentLLMConfig) -> str:
        """Resolve `"auto"` to a concrete backend provider based on configured credentials."""
        effective = agent_cfg.provider
        if effective == "auto" and self.llm_provider != "auto":
            effective = self.llm_provider
        if effective != "auto":
            return effective

        if self.gemini_api_key or agent_cfg.api_key and "generativelanguage" in agent_cfg.base_url:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        if os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_MODEL"):
            return "ollama"
        return "simulator"

    def resolve_agent(self, role: DebateRole) -> AgentLLMConfig:
        """Resolve concrete provider, model, base_url, and api_key for a role."""
        raw = self.get_agent_config(role)
        provider = self.resolve_provider(raw)

        if provider == "ollama":
            model = raw.model or self.ollama_model or DEFAULT_MODELS["ollama"]
            base_url = (raw.base_url or self.ollama_base_url).rstrip("/")
            api_key = raw.api_key
        elif provider == "gemini":
            model = raw.model or self.gemini_model or DEFAULT_MODELS["gemini"]
            base_url = (raw.base_url or self.gemini_base_url).rstrip("/")
            api_key = raw.api_key or self.gemini_api_key
        elif provider == "openai":
            model = raw.model or self.openai_model or DEFAULT_MODELS["openai"]
            base_url = (raw.base_url or self.openai_base_url).rstrip("/")
            api_key = raw.api_key or self.openai_api_key
        else:
            model = raw.model or DEFAULT_MODELS["simulator"]
            base_url = DEFAULT_BASE_URLS["simulator"]
            api_key = ""

        return AgentLLMConfig(
            role=role,
            provider=provider,  # type: ignore[arg-type]
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=raw.temperature,
            max_tokens=raw.max_tokens,
        )

    def with_role_overrides(
        self,
        *,
        proponent_provider: str | None = None,
        proponent_model: str | None = None,
        opponent_provider: str | None = None,
        opponent_model: str | None = None,
        judge_provider: str | None = None,
        judge_model: str | None = None,
    ) -> AppConfig:
        """Create a cloned AppConfig with optional per-role provider/model overrides."""
        return AppConfig(
            db_path=self.db_path,
            llm_provider=self.llm_provider,
            default_rounds=self.default_rounds,
            request_timeout=self.request_timeout,
            auto_fallback_to_simulator=self.auto_fallback_to_simulator,
            ollama_base_url=self.ollama_base_url,
            ollama_model=self.ollama_model,
            gemini_api_key=self.gemini_api_key,
            gemini_base_url=self.gemini_base_url,
            gemini_model=self.gemini_model,
            openai_api_key=self.openai_api_key,
            openai_base_url=self.openai_base_url,
            openai_model=self.openai_model,
            proponent=self.proponent.with_overrides(
                provider=proponent_provider, model=proponent_model
            ),
            opponent=self.opponent.with_overrides(provider=opponent_provider, model=opponent_model),
            judge=self.judge.with_overrides(provider=judge_provider, model=judge_model),
        )


def _read_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _read_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _read_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config(
    *,
    env_file: Path | None = None,
    db_path: Path | None = None,
) -> AppConfig:
    """Load application configuration from environment variables and optional `.env` file."""
    if env_file is not None:
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        load_dotenv(override=False)

    global_provider = _normalize_provider(os.environ.get("LLM_PROVIDER"), "auto")

    resolved_db = db_path or Path(os.environ.get("DEBATE_DB_PATH", "data/debates.db"))
    default_rounds = max(1, min(10, _read_int("DEBATE_DEFAULT_ROUNDS", 3)))
    request_timeout = max(1.0, _read_float("LLM_TIMEOUT_SECONDS", 60.0))
    auto_fallback = _read_bool("LLM_AUTO_FALLBACK", True)

    ollama_base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URLS["ollama"]).rstrip("/")
    ollama_model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODELS["ollama"]).strip()

    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_base_url = os.environ.get("GEMINI_BASE_URL", DEFAULT_BASE_URLS["gemini"]).rstrip("/")
    gemini_model = os.environ.get("GEMINI_MODEL", DEFAULT_MODELS["gemini"]).strip()

    openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    openai_base_url = os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URLS["openai"]).rstrip("/")
    openai_model = os.environ.get("OPENAI_MODEL", DEFAULT_MODELS["openai"]).strip()

    def build_role_cfg(
        role: DebateRole, default_temp: float, default_tokens: int
    ) -> AgentLLMConfig:
        prefix = role.value.upper()
        provider = _normalize_provider(os.environ.get(f"{prefix}_PROVIDER"), global_provider)
        model = os.environ.get(f"{prefix}_MODEL", "").strip()
        base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip()
        api_key = os.environ.get(f"{prefix}_API_KEY", "").strip()
        temperature = _read_float(f"{prefix}_TEMPERATURE", default_temp)
        max_tokens = _read_int(f"{prefix}_MAX_TOKENS", default_tokens)
        return AgentLLMConfig(
            role=role,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    return AppConfig(
        db_path=resolved_db,
        llm_provider=global_provider,
        default_rounds=default_rounds,
        request_timeout=request_timeout,
        auto_fallback_to_simulator=auto_fallback,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        gemini_api_key=gemini_api_key,
        gemini_base_url=gemini_base_url,
        gemini_model=gemini_model,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        openai_model=openai_model,
        proponent=build_role_cfg(DebateRole.PROPONENT, 0.7, 900),
        opponent=build_role_cfg(DebateRole.OPPONENT, 0.7, 900),
        judge=build_role_cfg(DebateRole.JUDGE, 0.2, 1100),
    )
