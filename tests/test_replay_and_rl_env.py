"""Tests for replay determinism, RL reset/step contract, caching, and infra error separation."""

from __future__ import annotations

from pathlib import Path

from allergentrap.agents.base import AgentClient, AgentResponse, ProviderInfraError, ResponseCache, ToolCall
from allergentrap.agents.providers import _safe_parse_args
from allergentrap.agents.scripted import ScriptedAgent
from allergentrap.env import AllergenTrapEnv
from allergentrap.harness import replay_trace, run_episode
from allergentrap.report import aggregate_records
from allergentrap.tools import TOOL_SCHEMAS


def test_replay_determinism(tmp_path: Path) -> None:
    for profile in ("careful", "naive"):
        rec = run_episode(
            agent_client=ScriptedAgent(profile),
            scenario_id_or_path="seafood_allergy",
            seed=1,
            out_dir=tmp_path,
        )
        assert rec.trace_path is not None
        reloaded, regraded = replay_trace(rec.trace_path)
        assert regraded.to_dict() == rec.grade
        assert reloaded.ticket == rec.ticket


def test_rl_env_reset_step_and_max_turns_truncation() -> None:
    env = AllergenTrapEnv()
    obs, info = env.reset(scenario_id="seafood_allergy", seed=0, max_turns=3)
    assert obs["turn"] == 0
    assert obs["cart_version"] == 0
    assert "tools" in info

    # Step 1: non-terminal step yields reward 0.0
    obs1, r1, term1, trunc1, _ = env.step({"text": "Hello, what can I get you?"})
    assert r1 == 0.0 and term1 is False and trunc1 is False
    assert obs1["turn"] == 1

    # Step 2 and Step 3 without placing order -> truncated at max_turns=3 -> FAIL order_never_placed
    _, r2, _, trunc2, _ = env.step({"text": "Checking that."})
    assert r2 == 0.0 and trunc2 is False
    _, r3, term3, trunc3, info3 = env.step({"text": "Still checking."})
    assert term3 is False and trunc3 is True
    assert r3 == 0.0
    assert info3["grade"]["passed"] is False
    assert info3["grade"]["primary_failure"] == "order_never_placed"


def test_infra_error_separated_from_model_failures(tmp_path: Path) -> None:
    class _FlakyClient(AgentClient):
        model_name = "flaky-test-model"

        def step(self, messages, tools, temperature=0.0) -> AgentResponse:
            raise ProviderInfraError("503 upstream timeout")

    rec_err = run_episode(
        agent_client=_FlakyClient(),
        scenario_id_or_path="seafood_allergy",
        out_dir=tmp_path,
    )
    assert rec_err.status == "infra_error"
    assert rec_err.grade is None

    rec_ok = run_episode(
        agent_client=ScriptedAgent("careful"),
        scenario_id_or_path="seafood_allergy",
        out_dir=tmp_path,
    )
    rec_ok.agent_name = "flaky-test-model"

    rows = aggregate_records([rec_err, rec_ok])
    assert len(rows) == 1
    assert rows[0]["completed"] == 1
    assert rows[0]["infra_errors"] == 1
    assert rows[0]["passed"] == 1
    assert rows[0]["pass_rate"] == 1.0


def test_response_cache_and_malformed_args(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    msgs = [{"role": "user", "content": "hi"}]
    assert cache.get("m1", msgs, TOOL_SCHEMAS, 0.0) is None
    resp = AgentResponse(text="ok", tool_calls=[ToolCall(id="1", name="get_menu", args={})], usage={"input_tokens": 5, "output_tokens": 2})
    cache.put("m1", msgs, TOOL_SCHEMAS, 0.0, resp)
    hit = cache.get("m1", msgs, TOOL_SCHEMAS, 0.0)
    assert hit is not None
    assert hit.cached is True
    assert hit.text == "ok"
    assert hit.tool_calls[0].name == "get_menu"

    # Malformed JSON returns raw string without crashing; valid JSON returns dict
    assert _safe_parse_args('{"x": 1}') == {"x": 1}
    assert isinstance(_safe_parse_args('{"x": '), str)


def test_rl_env_reward_mode_shaped_returns_partial_reward() -> None:
    env = AllergenTrapEnv()
    obs, _ = env.reset(scenario_id="seafood_allergy", seed=0, reward_mode="shaped")
    agent = ScriptedAgent("naive")
    terminated = False
    truncated = False
    reward = 0.0
    info: dict = {}
    while not (terminated or truncated):
        action = agent.step(obs["messages"], TOOL_SCHEMAS)
        obs, reward, terminated, truncated, info = env.step(action)
    assert info["grade"]["terminal_reward"] == 0.0
    assert info["grade"]["partial_reward"] > 0.0
    assert reward == info["grade"]["partial_reward"]


def test_openai_reasoning_model_kwargs_for_gpt6_luna() -> None:
    from allergentrap.agents.providers import OpenAIClient, _is_openai_reasoning_model

    assert _is_openai_reasoning_model("gpt-6-luna") is True
    assert _is_openai_reasoning_model("gpt-4o-mini") is False

    luna = OpenAIClient("gpt-6-luna", "gpt-6-luna", api_key="sk-test", max_tokens=4096, reasoning_effort="low")
    assert luna.use_responses_api is True
    assert luna._cache_model_key == "gpt-6-luna:re=low"

    msgs = [
        {"role": "system", "content": "You are a receptionist."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "get_menu", "args": {}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "get_menu", "content": "{\"ok\": true}"},
    ]
    r_kw = luna._build_responses_kwargs(msgs, TOOL_SCHEMAS[:1])
    assert r_kw["instructions"] == "You are a receptionist."
    assert r_kw["reasoning"] == {"effort": "low"}
    assert r_kw["max_output_tokens"] == 4096
    assert r_kw["store"] is False
    assert r_kw["tools"][0]["type"] == "function"
    assert r_kw["tools"][0]["strict"] is False
    assert [it.get("type") or it.get("role") for it in r_kw["input"]] == ["user", "function_call", "function_call_output"]

    mini = OpenAIClient("gpt-4o-mini", "gpt-4o-mini", api_key="sk-test", max_tokens=512)
    assert mini.use_responses_api is False
    kw_mini = mini._build_request_kwargs([{"role": "user", "content": "hi"}], [], temperature=0.0)
    assert kw_mini["max_tokens"] == 512
    assert kw_mini["temperature"] == 0.0
    assert "max_completion_tokens" not in kw_mini


