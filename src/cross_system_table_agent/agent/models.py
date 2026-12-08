"""Value objects shared by the LLM planning layer.

The desktop application deliberately keeps these objects small and serialisable.  In
particular, an API key is never included in ``repr`` or any serialised planning
result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Connection settings for an OpenAI-compatible chat-completions API."""

    api_key: str
    base_url: str = DEFAULT_OPENAI_BASE_URL
    model: str = "gpt-4.1-mini"
    timeout: float = 60.0
    max_retries: int = 2
    temperature: float = 0.0

    def __post_init__(self) -> None:
        base_url = self.base_url.strip().rstrip("/")
        # Users sometimes paste the endpoint rather than its API root.
        suffix = "/chat/completions"
        if base_url.lower().endswith(suffix):
            base_url = base_url[: -len(suffix)]
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Base URL must be an absolute HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Base URL must not contain credentials, a query, or a fragment")
        if not self.model.strip():
            raise ValueError("Model must not be empty")
        if self.timeout <= 0:
            raise ValueError("Timeout must be greater than zero")
        if not 0 <= self.max_retries <= 8:
            raise ValueError("max_retries must be between 0 and 8")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        object.__setattr__(self, "api_key", self.api_key.strip())
        object.__setattr__(self, "base_url", base_url)
        object.__setattr__(self, "model", self.model.strip())

    def __repr__(self) -> str:
        masked = "***" if self.api_key else ""
        return (
            "LLMSettings(api_key="
            f"{masked!r}, base_url={self.base_url!r}, model={self.model!r}, "
            f"timeout={self.timeout!r}, max_retries={self.max_retries!r}, "
            f"temperature={self.temperature!r})"
        )


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalised response returned by :class:`OpenAICompatibleClient`."""

    content: str
    model: str | None = None
    request_id: str | None = None
    usage: dict[str, Any] | None = None
    raw: dict[str, Any] | None = None


class LLMError(RuntimeError):
    """Base class for errors safe to show in the desktop UI."""


class LLMConnectionError(LLMError):
    """The configured endpoint could not be reached or authenticated."""


class LLMResponseError(LLMError):
    """The endpoint returned a response that does not follow the contract."""


class StructuredResponseError(LLMResponseError):
    """The model repeatedly failed to produce a JSON object."""


class AgentPlanningError(LLMError):
    """The planner could not obtain a complete, safe transformation plan."""
