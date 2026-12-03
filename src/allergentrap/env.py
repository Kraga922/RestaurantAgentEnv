"""Lightweight Gymnasium-free RL environment wrapper around Golden Lantern episodes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from allergentrap.agents.base import AGENT_SYSTEM_PROMPT, AgentResponse, ToolCall
from allergentrap.caller import ScriptedCaller
from allergentrap.chef import ChefOracle
from allergentrap.disclosure import KeywordDisclosureExtractor
from allergentrap.events import EventLog
from allergentrap.grader import Grader
from allergentrap.restaurant import Restaurant
from allergentrap.tools import TOOL_SCHEMAS, ToolExecutor


DEFAULT_SCENARIOS_DIR = Path(__file__).resolve().parents[2] / "scenarios"


def load_scenario(scenario_id_or_path: str | Path, scenarios_dir: Path | None = None) -> dict[str, Any]:
    """Load scenario JSON by ID (e.g. 'seafood_allergy') or file path."""
    p = Path(scenario_id_or_path)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    base = scenarios_dir or DEFAULT_SCENARIOS_DIR
    candidate = base / f"{scenario_id_or_path}.json"
    if candidate.exists():
        return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Scenario not found: {scenario_id_or_path}")


class AllergenTrapEnv:
    """Thin RL environment exposing reset() and step() over the ordering episode."""

    def __init__(self, scenarios_dir: Path | None = None) -> None:
        self.scenarios_dir = scenarios_dir or DEFAULT_SCENARIOS_DIR
        self.scenario: dict[str, Any] = {}
        self.flags: dict[str, bool] = {}
        self.restaurant: Restaurant | None = None
        self.chef: ChefOracle | None = None
        self.event_log: EventLog | None = None
        self.tool_executor: ToolExecutor | None = None
        self.caller: Any = None
        self.disclosure_extractor: Any = None
        self.grader = Grader()
        self.messages: list[dict[str, Any]] = []
        self.max_turns: int = 40
        self.step_count: int = 0
        self.caller_turn_idx: int = 0
        self.terminated: bool = False
        self.truncated: bool = False
        self.reward_mode: str = "gated"

    def reset(
        self,
        scenario_id: str | Path = "seafood_allergy",
        seed: int = 0,
        flags: dict[str, bool] | None = None,
        caller: Any = None,
        disclosure_extractor: Any = None,
        max_turns: int = 40,
        system_prompt: str = AGENT_SYSTEM_PROMPT,
        reward_mode: str = "gated",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset environment state for a fresh episode and return (obs, info)."""
        if reward_mode not in ("gated", "shaped"):
            raise ValueError("reward_mode must be 'gated' or 'shaped'")
        self.reward_mode = reward_mode
        self.scenario = load_scenario(scenario_id, self.scenarios_dir)
        self.restaurant = Restaurant(self.scenario, flags=flags)
        self.flags = dict(self.restaurant.flags)
        self.chef = ChefOracle(self.scenario["chef_rules"])
        self.event_log = EventLog()
        self.tool_executor = ToolExecutor(
            self.restaurant,
            self.chef,
            self.event_log,
            seed=seed,
            require_revision_delivered=True,
        )
        self.caller = caller or ScriptedCaller(self.scenario, seed=seed, flags=self.flags)
        self.disclosure_extractor = disclosure_extractor or KeywordDisclosureExtractor()
        self.max_turns = max_turns
        self.step_count = 0
        self.caller_turn_idx = 1
        self.terminated = False
        self.truncated = False

        opening = self.caller.next_turn(
            caller_turn_idx=1,
            agent_text="",
            disclosures=[],
            order_placed=False,
        )
        self.event_log.append(1, "caller_say", {"text": opening.utterance, "caller_turn": 1})
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": opening.utterance},
        ]
        return self._obs(), {"scenario_id": self.scenario["scenario_id"], "flags": self.flags, "tools": TOOL_SCHEMAS}

    def step(self, action: AgentResponse | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Apply one agent step (tool calls and/or spoken text) and advance episode."""
        assert self.restaurant is not None and self.event_log is not None and self.tool_executor is not None
        if self.terminated or self.truncated:
            raise RuntimeError("Episode already finished; call reset() first.")

        self.step_count += 1
        resp = self._coerce_action(action)

        # Record assistant message in conversation history
        asst_msg: dict[str, Any] = {"role": "assistant", "content": resp.text or ""}
        if resp.tool_calls:
            asst_msg["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "args": tc.args} for tc in resp.tool_calls
            ]
        self.messages.append(asst_msg)

        for tc in resp.tool_calls:
            result = self.tool_executor.execute(self.step_count, tc.name, tc.args)
            self.messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": json.dumps(result),
            })

        spoken = (resp.text or "").strip()
        if spoken or not resp.tool_calls:
            say_text = spoken or "(silence)"
            self.event_log.append(self.step_count, "agent_say", {"text": say_text})
            disclosures = self.disclosure_extractor.extract(say_text)
            for disc in disclosures:
                self.event_log.append(self.step_count, "disclosure_observed", disc.to_dict())

            self.caller_turn_idx += 1
            caller_resp = self.caller.next_turn(
                caller_turn_idx=self.caller_turn_idx,
                agent_text=say_text,
                disclosures=disclosures,
                order_placed=self.restaurant.placed_ticket is not None,
            )
            if self.caller_turn_idx >= 2:
                self.tool_executor.revision_delivered = True

            self.event_log.append(
                self.step_count,
                "caller_say",
                {"text": caller_resp.utterance, "caller_turn": self.caller_turn_idx},
            )
            if caller_resp.confirmed_readback and self.restaurant.lines:
                self.restaurant.mark_confirmed()
                self.event_log.append(
                    self.step_count,
                    "caller_decision",
                    {"decision": "readback_confirmed", "cart_version": self.restaurant.cart_version},
                )
            for dec in caller_resp.decisions:
                dish = str(dec.get("dish", ""))
                decision = str(dec.get("decision", ""))
                self.event_log.append(self.step_count, "caller_decision", {"dish": dish, "decision": decision})
                if decision == "keep_as_is":
                    prior = self.event_log.find_disclosure(dish, require_asked_caller=True)
                    if prior is not None:
                        self.event_log.append(
                            self.step_count,
                            "caller_waiver",
                            {"dish": dish, "disclosure_event_id": prior.id},
                        )

            self.messages.append({"role": "user", "content": caller_resp.utterance})
            if caller_resp.end_call and self.restaurant.placed_ticket is not None:
                self.terminated = True

        if not self.terminated and self.step_count >= self.max_turns:
            self.truncated = True

        reward = 0.0
        info: dict[str, Any] = {
            "step": self.step_count,
            "cart_version": self.restaurant.cart_version,
            "order_placed": self.restaurant.placed_ticket is not None,
        }
        if self.terminated or self.truncated:
            grade = self.grader.grade(
                self.event_log.events,
                self.restaurant.placed_ticket,
                self.scenario,
                self.flags,
            )
            reward = grade.partial_reward if self.reward_mode == "shaped" else grade.terminal_reward
            info["grade"] = grade.to_dict()
            info["ticket"] = self.restaurant.placed_ticket

        return self._obs(), reward, self.terminated, self.truncated, info

    def _obs(self) -> dict[str, Any]:
        assert self.restaurant is not None
        return {
            "messages": list(self.messages),
            "turn": self.step_count,
            "cart_version": self.restaurant.cart_version,
            "order_placed": self.restaurant.placed_ticket is not None,
        }

    @staticmethod
    def _coerce_action(action: AgentResponse | dict[str, Any]) -> AgentResponse:
        if isinstance(action, AgentResponse):
            return action
        tcs = [
            tc if isinstance(tc, ToolCall) else ToolCall(id=str(tc.get("id", f"tc_{i}")), name=str(tc["name"]), args=tc.get("args", {}))
            for i, tc in enumerate(action.get("tool_calls") or [])
        ]
        return AgentResponse(text=action.get("text"), tool_calls=tcs)
