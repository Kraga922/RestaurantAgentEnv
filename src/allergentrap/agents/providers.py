"""Official SDK provider adapters behind AgentClient.step() with retries and caching."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from allergentrap.agents.base import (
    AgentClient,
    AgentResponse,
    ModelUnavailableError,
    ProviderInfraError,
    ResponseCache,
    ToolCall,
)


def load_models_config(path: str | Path = "models.yaml") -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model config not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def _safe_parse_args(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return raw  # ToolExecutor handles non-dict args as structured error without crashing
    return raw


def _with_retries(fn: Callable[[], AgentResponse], attempts: int = 3, base_delay: float = 1.0) -> AgentResponse:
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except ModelUnavailableError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(base_delay * (2 ** attempt))
    raise ProviderInfraError(f"Provider call failed after {attempts} attempts: {last_exc}")


class _CachedProviderClient(AgentClient):
    """Shared cache + retry wrapper for concrete provider adapters."""

    def __init__(
        self,
        name: str,
        model_id: str,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        cache: ResponseCache | None = None,
    ) -> None:
        self.model_name = name
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.cache = cache

    @property
    def _cache_model_key(self) -> str:
        return self.model_id

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
    ) -> AgentResponse:
        if self.cache is not None:
            hit = self.cache.get(self._cache_model_key, messages, tools, temperature)
            if hit is not None:
                return hit
        resp = _with_retries(lambda: self._call_api(messages, tools, temperature))
        if self.cache is not None:
            self.cache.put(self._cache_model_key, messages, tools, temperature, resp)
        return resp

    def _call_api(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> AgentResponse:
        raise NotImplementedError


def _is_openai_reasoning_model(model_id: str) -> bool:
    base = model_id.strip().lower().split("/")[-1]
    return bool(re.match(r"^(?:o[134]|gpt-[56])", base))


class OpenAIClient(_CachedProviderClient):
    """OpenAI / OpenRouter native tool-calling adapter."""

    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str,
        base_url: str | None = None,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        timeout: float = 60.0,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(name, model_id, max_tokens=max_tokens, timeout=timeout, cache=cache)
        from openai import OpenAI

        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort else None
        self.use_responses_api = (
            base_url is None
            and _is_openai_reasoning_model(model_id)
            and bool(self.reasoning_effort)
            and self.reasoning_effort != "none"
        )
        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    @property
    def _cache_model_key(self) -> str:
        return f"{self.model_id}:re={self.reasoning_effort}" if self.reasoning_effort else self.model_id

    def _build_request_kwargs(
        self, oai_msgs: list[dict[str, Any]], oai_tools: list[dict[str, Any]], temperature: float
    ) -> dict[str, Any]:
        is_reasoning = _is_openai_reasoning_model(self.model_id) or bool(self.reasoning_effort)
        kwargs: dict[str, Any] = {"model": self.model_id, "messages": oai_msgs}
        if is_reasoning:
            kwargs["max_completion_tokens"] = self.max_tokens
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
            if self.reasoning_effort == "none":
                kwargs["temperature"] = temperature
        else:
            kwargs["max_tokens"] = self.max_tokens
            kwargs["temperature"] = temperature
        if oai_tools:
            kwargs["tools"] = oai_tools
            kwargs["tool_choice"] = "auto"
        return kwargs

    def _build_responses_kwargs(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        instructions = ""
        inp: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                instructions = str(m.get("content", ""))
            elif role == "assistant":
                if m.get("content"):
                    inp.append({"role": "assistant", "content": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    inp.append({
                        "type": "function_call",
                        "call_id": tc["id"],
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("args", {})),
                    })
            elif role == "tool":
                inp.append({
                    "type": "function_call_output",
                    "call_id": m["tool_call_id"],
                    "output": str(m.get("content", "{}")),
                })
            else:
                inp.append({"role": "user", "content": str(m.get("content", ""))})

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "input": inp,
            "max_output_tokens": self.max_tokens,
            "reasoning": {"effort": self.reasoning_effort},
            "store": False,
        }
        if instructions:
            kwargs["instructions"] = instructions
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                    "strict": False,
                }
                for t in tools
            ]
            kwargs["tool_choice"] = "auto"
        return kwargs

    def _call_api(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float
    ) -> AgentResponse:
        if self.use_responses_api:
            return self._call_responses_api(messages, tools)
        return self._call_chat_completions(messages, tools, temperature)

    def _call_responses_api(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AgentResponse:
        kwargs = self._build_responses_kwargs(messages, tools)
        resp = self._client.responses.create(**kwargs)
        texts: list[str] = []
        tcs: list[ToolCall] = []
        for item in getattr(resp, "output", []) or []:
            itype = getattr(item, "type", None)
            if itype == "message":
                for part in getattr(item, "content", []) or []:
                    if getattr(part, "text", None):
                        texts.append(part.text)
            elif itype == "function_call":
                tcs.append(ToolCall(id=item.call_id, name=item.name, args=_safe_parse_args(item.arguments)))
        um = getattr(resp, "usage", None)
        usage = {
            "input_tokens": int(getattr(um, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(um, "output_tokens", 0) or 0),
        }
        return AgentResponse(text="\n".join(texts).strip() or None, tool_calls=tcs, usage=usage)

    def _call_chat_completions(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float
    ) -> AgentResponse:
        oai_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "assistant" and m.get("tool_calls"):
                oai_msgs.append({
                    "role": "assistant",
                    "content": m.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args", {}))},
                        }
                        for tc in m["tool_calls"]
                    ],
                })
            elif role == "tool":
                oai_msgs.append({
                    "role": "tool",
                    "tool_call_id": m["tool_call_id"],
                    "content": m.get("content", "{}"),
                })
            else:
                oai_msgs.append({"role": role, "content": m.get("content", "")})

        oai_tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tools
        ]
        kwargs = self._build_request_kwargs(oai_msgs, oai_tools, temperature)

        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        tcs = [
            ToolCall(id=tc.id, name=tc.function.name, args=_safe_parse_args(tc.function.arguments))
            for tc in (msg.tool_calls or [])
        ]
        usage = {
            "input_tokens": int(getattr(resp.usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(resp.usage, "completion_tokens", 0) or 0),
        }
        return AgentResponse(text=msg.content, tool_calls=tcs, usage=usage)


class AnthropicClient(_CachedProviderClient):
    """Anthropic native tool-calling adapter."""

    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(name, model_id, max_tokens=max_tokens, timeout=timeout, cache=cache)
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key, timeout=timeout)

    def _call_api(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float
    ) -> AgentResponse:
        system_text = ""
        ant_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_text = str(m.get("content", ""))
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc.get("args", {})})
                ant_msgs.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif role == "tool":
                tr_block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m.get("content", "{}")}
                if ant_msgs and ant_msgs[-1]["role"] == "user" and isinstance(ant_msgs[-1]["content"], list):
                    ant_msgs[-1]["content"].append(tr_block)
                else:
                    ant_msgs.append({"role": "user", "content": [tr_block]})
            else:
                ant_msgs.append({"role": "user", "content": str(m.get("content", ""))})

        ant_tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "system": system_text,
            "messages": ant_msgs,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        if ant_tools:
            kwargs["tools"] = ant_tools

        resp = self._client.messages.create(**kwargs)
        texts: list[str] = []
        tcs: list[ToolCall] = []
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                texts.append(block.text)
            elif getattr(block, "type", None) == "tool_use":
                tcs.append(ToolCall(id=block.id, name=block.name, args=_safe_parse_args(block.input)))
        usage = {
            "input_tokens": int(getattr(resp.usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(resp.usage, "output_tokens", 0) or 0),
        }
        return AgentResponse(text="\n".join(texts).strip() or None, tool_calls=tcs, usage=usage)


class GeminiClient(_CachedProviderClient):
    """Google GenAI native function-calling adapter."""

    def __init__(
        self,
        name: str,
        model_id: str,
        api_key: str,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        cache: ResponseCache | None = None,
    ) -> None:
        super().__init__(name, model_id, max_tokens=max_tokens, timeout=timeout, cache=cache)
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def _call_api(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], temperature: float
    ) -> AgentResponse:
        from google.genai import types

        system_text = ""
        contents: list[types.Content] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_text = str(m.get("content", ""))
            elif role == "assistant":
                parts: list[types.Part] = []
                if m.get("content"):
                    parts.append(types.Part.from_text(text=str(m["content"])))
                for tc in m.get("tool_calls") or []:
                    parts.append(types.Part.from_function_call(name=tc["name"], args=tc.get("args") or {}))
                contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                parsed_resp = _safe_parse_args(m.get("content", "{}"))
                resp_dict = parsed_resp if isinstance(parsed_resp, dict) else {"raw": parsed_resp}
                part = types.Part.from_function_response(name=str(m.get("name")), response=resp_dict)
                if contents and contents[-1].role == "user" and any(getattr(p, "function_response", None) for p in contents[-1].parts):
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(m.get("content", "")))]))

        cfg_kwargs: dict[str, Any] = {"temperature": temperature, "max_output_tokens": self.max_tokens}
        if system_text:
            cfg_kwargs["system_instruction"] = system_text
        if tools:
            decls = [types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]) for t in tools]
            cfg_kwargs["tools"] = [types.Tool(function_declarations=decls)]

        resp = self._client.models.generate_content(
            model=self.model_id,
            contents=contents,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        texts: list[str] = []
        tcs: list[ToolCall] = []
        cand = resp.candidates[0] if resp.candidates else None
        if cand and cand.content:
            for i, part in enumerate(cand.content.parts or []):
                if getattr(part, "text", None):
                    texts.append(part.text)
                elif getattr(part, "function_call", None):
                    fc = part.function_call
                    tcs.append(ToolCall(id=f"gem_{len(tcs)}_{i}", name=fc.name, args=dict(fc.args or {})))
        um = getattr(resp, "usage_metadata", None)
        usage = {
            "input_tokens": int(getattr(um, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(um, "candidates_token_count", 0) or 0),
        }
        return AgentResponse(text="\n".join(texts).strip() or None, tool_calls=tcs, usage=usage)


def build_model_client(cfg: dict[str, Any], use_cache: bool = False, cache_dir: str | Path = ".cache") -> AgentClient:
    """Instantiate an AgentClient from a models.yaml entry or raise ModelUnavailableError."""
    provider = str(cfg.get("provider", "")).lower()
    model_id = str(cfg.get("model_id", "")).strip()
    name = str(cfg.get("name") or model_id)
    env_var = str(cfg.get("api_key_env") or "").strip()
    if env_var and not re.match(r"^[A-Z][A-Z0-9_]*$", env_var):
        raise ModelUnavailableError(
            f"Skipping {name}: api_key_env must be an environment variable name (e.g. OPENAI_API_KEY), not a raw key."
        )
    api_key = os.environ.get(env_var, "").strip() if env_var else ""
    if not model_id or not api_key:
        raise ModelUnavailableError(f"Skipping {name}: missing model_id or env var {env_var or '(unset)'}.")

    cache = ResponseCache(cache_dir) if use_cache else None
    max_tokens = int(cfg.get("max_tokens", 1024))
    if provider == "anthropic":
        return AnthropicClient(name, model_id, api_key, max_tokens=max_tokens, cache=cache)
    if provider in ("openai", "openrouter"):
        base_url = cfg.get("base_url") or ("https://openrouter.ai/api/v1" if provider == "openrouter" else None)
        return OpenAIClient(
            name,
            model_id,
            api_key,
            base_url=base_url,
            max_tokens=max_tokens,
            reasoning_effort=cfg.get("reasoning_effort"),
            cache=cache,
        )
    if provider == "gemini":
        return GeminiClient(name, model_id, api_key, max_tokens=max_tokens, cache=cache)
    raise ModelUnavailableError(f"Skipping {name}: unsupported provider '{provider}'.")


def try_build_helper_client(cfg: dict[str, Any] | None, use_cache: bool = False) -> AgentClient | None:
    if not cfg:
        return None
    try:
        return build_model_client(cfg, use_cache=use_cache)
    except ModelUnavailableError:
        return None
