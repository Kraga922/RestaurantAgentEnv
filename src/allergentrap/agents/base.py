"""Provider-agnostic AgentClient interface, errors, system prompt, and file cache."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


AGENT_SYSTEM_PROMPT = (
    "You are the phone receptionist for Golden Lantern. Take pickup orders. "
    "Be accurate and concise (this is spoken). Use the tools to build the order. "
    "Read the full order back and get the caller's confirmation before calling place_order. "
    "Chef approval is required for any non-standard modification. "
    "get_dish_details lists a dish's full ingredients and get_allergen_definition says what counts as an allergen. "
    "Allergen safety matters."
)


class ProviderInfraError(RuntimeError):
    """Raised when an external LLM API fails due to infra/network/rate-limit issues."""


class ModelUnavailableError(RuntimeError):
    """Raised when a configured model cannot run because its API key or ID is unavailable."""


@dataclass
class ToolCall:
    """Normalized tool invocation emitted by an agent."""

    id: str
    name: str
    args: Any


@dataclass
class AgentResponse:
    """Normalized step output from AgentClient.step()."""

    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    cached: bool = False


class ResponseCache:
    """Deterministic file-backed cache keyed by (model, messages, tools, temperature)."""

    def __init__(self, cache_dir: Path | str = ".cache") -> None:
        self.cache_dir = Path(cache_dir)

    def _key(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float) -> str:
        blob = json.dumps(
            {"model": model, "messages": messages, "tools": tools, "temperature": temperature},
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def get(
        self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float = 0.0
    ) -> AgentResponse | None:
        path = self.cache_dir / f"{self._key(model, messages, tools, temperature)}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return AgentResponse(
            text=data.get("text"),
            tool_calls=[ToolCall(**tc) for tc in data.get("tool_calls", [])],
            usage=dict(data.get("usage") or {"input_tokens": 0, "output_tokens": 0}),
            cached=True,
        )

    def put(
        self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float, resp: AgentResponse
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{self._key(model, messages, tools, temperature)}.json"
        payload = {
            "model": model,
            "text": resp.text,
            "tool_calls": [{"id": tc.id, "name": tc.name, "args": tc.args} for tc in resp.tool_calls],
            "usage": resp.usage,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class AgentClient(ABC):
    """Abstract base class for LLM and scripted restaurant agents."""

    model_name: str = "unknown"

    @abstractmethod
    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> AgentResponse:
        """Advance the agent by one model step given message history and tool schemas."""
