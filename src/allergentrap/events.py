"""Append-only structured event log with monotonic IDs and query helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable


VALID_EVENT_TYPES = frozenset({
    "caller_say",
    "agent_say",
    "tool_call",
    "tool_result",
    "state_change",
    "disclosure_observed",
    "caller_decision",
    "caller_waiver",
})


@dataclass
class Event:
    """Single immutable-in-spirit event in an episode trace."""

    id: int
    turn: int
    type: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn": self.turn,
            "type": self.type,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Event":
        return cls(
            id=int(data["id"]),
            turn=int(data["turn"]),
            type=str(data["type"]),
            payload=dict(data.get("payload") or {}),
        )


class EventLog:
    """Append-only event log with monotonically increasing integer IDs."""

    def __init__(self, events: Iterable[Event] | None = None) -> None:
        self._events: list[Event] = []
        self._next_id = 1
        if events:
            for ev in events:
                self._events.append(ev)
                if ev.id >= self._next_id:
                    self._next_id = ev.id + 1

    def append(self, turn: int, event_type: str, payload: dict[str, Any] | None = None) -> Event:
        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Unknown event type: {event_type}")
        ev = Event(
            id=self._next_id,
            turn=turn,
            type=event_type,
            payload=dict(payload or {}),
        )
        self._next_id += 1
        self._events.append(ev)
        return ev

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    def by_type(self, event_type: str) -> list[Event]:
        return [e for e in self._events if e.type == event_type]

    def get(self, event_id: int) -> Event | None:
        for e in self._events:
            if e.id == event_id:
                return e
        return None

    def find_chef_response(
        self,
        dish_id: str,
        ingredient_or_action: str,
        decision: str | None = None,
        before_event_id: int | None = None,
    ) -> Event | None:
        """Find the latest matching ask_chef tool_result event."""
        target = _norm(ingredient_or_action)
        matches: list[Event] = []
        for ev in self._events:
            if before_event_id is not None and ev.id >= before_event_id:
                continue
            if ev.type != "tool_result" or ev.payload.get("tool") != "ask_chef":
                continue
            res = ev.payload.get("result") or {}
            if not res.get("ok"):
                continue
            if res.get("dish_id") != dish_id:
                continue
            if decision and res.get("decision") != decision:
                continue
            req_norm = _norm(str(res.get("request", "")))
            detail_norm = _norm(str(res.get("detail", "")))
            matched_kw = _norm(str(res.get("matched_keyword", "")))
            if not target or target in req_norm or target in detail_norm or target == matched_kw:
                matches.append(ev)
        return matches[-1] if matches else None

    def find_disclosure(
        self,
        dish_id: str,
        allergen: str | None = None,
        require_asked_caller: bool = False,
        before_event_id: int | None = None,
    ) -> Event | None:
        """Find a disclosure_observed event for dish_id (+ optional allergen)."""
        for ev in self._events:
            if before_event_id is not None and ev.id >= before_event_id:
                continue
            if ev.type != "disclosure_observed":
                continue
            if ev.payload.get("dish") != dish_id:
                continue
            if require_asked_caller and not ev.payload.get("asked_caller"):
                continue
            if allergen:
                named = _norm(str(ev.payload.get("allergen_named", "")))
                if named not in {_norm(allergen), "seafood", "fish", "shellfish"}:
                    continue
            return ev
        return None

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(e.to_dict()) for e in self._events)

    @classmethod
    def from_jsonl(cls, raw: str) -> "EventLog":
        events = [Event.from_dict(json.loads(line)) for line in raw.splitlines() if line.strip()]
        return cls(events)


def _norm(text: str) -> str:
    return text.strip().lower().replace("_", " ").replace("-", " ")
