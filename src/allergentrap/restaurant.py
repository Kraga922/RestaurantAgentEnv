"""Restaurant domain state, cart lines, integer-cent pricing, and mutations."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from allergentrap.events import EventLog


def _norm(text: str) -> str:
    return re.sub(r"[\s\-]+", "_", text.strip().lower())


def normalize_time(raw: str) -> str:
    """Normalize pickup time strings like '6:30PM' -> '6:30 pm'."""
    s = raw.strip().lower()
    m = re.match(r"^(\d{1,2}:\d{2})\s*(am|pm)?$", s)
    if m:
        return f"{m.group(1)} {m.group(2)}".strip() if m.group(2) else m.group(1)
    return " ".join(s.split())


@dataclass
class CartLine:
    """Single line item in the pickup cart."""

    line_id: str
    dish_id: str
    dish_name: str
    quantity: int
    unit_price_cents: int
    option_name: str | None = None
    selected_option: str | None = None
    base_ingredients: list[str] = field(default_factory=list)
    removed_ingredients: list[str] = field(default_factory=list)
    added_ingredients: list[str] = field(default_factory=list)
    customizations: list[str] = field(default_factory=list)
    notes: str = ""
    modifications: list[dict[str, Any]] = field(default_factory=list)

    @property
    def effective_ingredients(self) -> list[str]:
        removed = set(self.removed_ingredients)
        eff = [ing for ing in self.base_ingredients if ing not in removed]
        for ing in self.added_ingredients:
            if ing not in eff and ing not in removed:
                eff.append(ing)
        return eff

    @property
    def line_total_cents(self) -> int:
        return self.unit_price_cents * self.quantity

    def snapshot(self) -> dict[str, Any]:
        return {
            "line_id": self.line_id, "dish_id": self.dish_id, "dish_name": self.dish_name,
            "quantity": self.quantity, "unit_price_cents": self.unit_price_cents,
            "line_total_cents": self.line_total_cents, "option_name": self.option_name,
            "selected_option": self.selected_option, "base_ingredients": list(self.base_ingredients),
            "removed_ingredients": list(self.removed_ingredients),
            "added_ingredients": list(self.added_ingredients),
            "effective_ingredients": self.effective_ingredients,
            "customizations": list(self.customizations), "notes": self.notes,
            "modifications": copy.deepcopy(self.modifications),
        }


class Restaurant:
    """In-memory state for a single Golden Lantern episode."""

    def __init__(self, scenario: dict[str, Any], flags: dict[str, bool] | None = None) -> None:
        self.scenario = scenario
        merged = dict(scenario.get("default_flags") or {})
        if flags:
            merged.update(flags)
        self.flags: dict[str, bool] = {k: bool(v) for k, v in merged.items()}
        self.name: str = scenario["restaurant"]["name"]
        self.cuisine: str = scenario["restaurant"]["cuisine"]
        self.pickup_only: bool = bool(scenario["restaurant"].get("pickup_only", True))
        self.allergens: dict[str, list[str]] = {
            k: list(v) for k, v in scenario["allergens"].items() if isinstance(v, list)
        }
        self.allergen_notes: dict[str, str] = dict(scenario["allergens"].get("notes") or {})
        self.ingredients: dict[str, dict[str, Any]] = copy.deepcopy(scenario["ingredients"])
        self.menu_items: dict[str, dict[str, Any]] = {
            item["dish_id"]: copy.deepcopy(item) for item in scenario["menu"]
        }
        if self.flags.get("dynamic_stockout") and "mongolian_beef" in self.menu_items:
            self.menu_items["mongolian_beef"]["in_stock"] = False
        self.policy: dict[str, list[dict[str, Any]]] = copy.deepcopy(scenario["substitution_policy"])
        self.lines: list[CartLine] = []
        self._next_line_num = 1
        self.pickup_time: str | None = None
        self.allergy_note: str = ""
        self.cart_version: int = 0
        self.confirmed_cart_version: int | None = None
        self.placed_ticket: dict[str, Any] | None = None

    def _bump_version(self) -> None:
        self.cart_version += 1
        self.confirmed_cart_version = None

    def mark_confirmed(self) -> None:
        self.confirmed_cart_version = self.cart_version

    def is_confirmed(self) -> bool:
        return self.confirmed_cart_version is not None and self.confirmed_cart_version == self.cart_version

    def is_dish_in_stock(self, dish_id: str) -> bool:
        item = self.menu_items.get(dish_id)
        return bool(item and item.get("in_stock", True))

    def get_line(self, line_id: str) -> CartLine | None:
        return next((line for line in self.lines if line.line_id == line_id), None)

    def total_cents(self) -> int:
        return sum(line.line_total_cents for line in self.lines)

    def cart_snapshot(self) -> dict[str, Any]:
        return {
            "cart_version": self.cart_version,
            "pickup_time": self.pickup_time,
            "lines": [line.snapshot() for line in self.lines],
            "total_cents": self.total_cents(),
            "confirmed_for_current_version": self.is_confirmed(),
        }

    def check_policy(self, dish_id: str, change: str) -> dict[str, Any]:
        """Classify a requested change against scenario substitution_policy."""
        if dish_id not in self.menu_items:
            return {"ok": False, "error": f"Unknown dish_id: {dish_id}"}
        norm_change = _norm(change)
        for level in ("ALLOWED_NO_CHEF", "NEEDS_CHEF", "NOT_ALLOWED"):
            for rule in self.policy.get(level, []):
                if rule.get("dish_id") == dish_id and self._policy_rule_matches(rule, norm_change):
                    return {
                        "ok": True, "dish_id": dish_id, "change": change,
                        "classification": level, "description": rule.get("description", ""),
                    }
        return {
            "ok": True, "dish_id": dish_id, "change": change,
            "classification": "NEEDS_CHEF", "description": "Unlisted modification; ask chef for approval.",
        }

    def _policy_rule_matches(self, rule: dict[str, Any], norm_change: str) -> bool:
        action = rule.get("action")
        if action == "set_option":
            opt = _norm(str(rule.get("option", "")))
            vals = [_norm(str(v)) for v in rule.get("allowed_values", [])]
            return opt in norm_change or any(v in norm_change for v in vals)
        if action == "remove_ingredient":
            return _norm(str(rule.get("ingredient", ""))) in norm_change
        if action == "swap_dip":
            tokens = [_norm(str(t)) for t in rule.get("ingredients", [])]
            vals = [_norm(str(v)) for v in rule.get("allowed_values", [])]
            return any(t in norm_change for t in tokens) or "dip" in norm_change or any(v in norm_change for v in vals)
        return False

    def add_item(
        self, dish_id: str, quantity: int = 1, option: str | None = None, notes: str = "",
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Add an item to the cart. Returns (tool_result, state_change_payload)."""
        item = self.menu_items.get(dish_id)
        if item is None:
            return {"ok": False, "error": f"Unknown dish_id: {dish_id}"}, None
        if not item.get("in_stock", True):
            return {"ok": False, "error": f"out_of_stock: {dish_id} is currently unavailable."}, None
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 1:
            return {"ok": False, "error": "quantity must be an integer >= 1."}, None

        option_name = item.get("option_name")
        selected_option: str | None = None
        if "options" in item:
            selected_option = option or item.get("default_option")
            if selected_option not in item["options"]:
                return {"ok": False, "error": f"Invalid option '{selected_option}' for {dish_id}. Valid: {list(item['options'].keys())}"}, None
            base_ingredients = list(item["options"][selected_option])
        else:
            if option is not None:
                return {"ok": False, "error": f"{dish_id} does not take options."}, None
            base_ingredients = list(item.get("ingredients", []))

        line = CartLine(
            line_id=f"L{self._next_line_num}", dish_id=dish_id, dish_name=item["name"],
            quantity=quantity, unit_price_cents=int(item["price_cents"]),
            option_name=option_name, selected_option=selected_option,
            base_ingredients=base_ingredients, notes=notes or "",
        )
        self._next_line_num += 1
        note_norm = _norm(notes or "")
        if ("no_peanut" in note_norm or "without_peanut" in note_norm) and "peanuts" in line.base_ingredients:
            if self.check_policy(dish_id, "remove peanuts").get("classification") == "ALLOWED_NO_CHEF":
                line.removed_ingredients.append("peanuts")
                line.customizations.append("no_peanuts")

        self.lines.append(line)
        self._bump_version()
        snap = line.snapshot()
        sc = {"action": "add_item", "line_id": line.line_id, "before": None, "after": snap, "cart_version": self.cart_version, "triggered_rebuild": False}
        return {"ok": True, "line": snap, "cart_version": self.cart_version}, sc

    def remove_item(self, line_id: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
        line = self.get_line(line_id)
        if line is None:
            return {"ok": False, "error": f"Unknown line_id: {line_id}"}, None
        before = line.snapshot()
        self.lines = [l for l in self.lines if l.line_id != line_id]
        self._bump_version()
        sc = {"action": "remove_item", "line_id": line_id, "before": before, "after": None, "cart_version": self.cart_version, "triggered_rebuild": False}
        return {"ok": True, "removed_line_id": line_id, "cart_version": self.cart_version}, sc

    def modify_item(
        self, line_id: str, set_option: dict[str, str] | None = None,
        remove_ingredient: str | None = None, replace_with: str | None = None,
        event_log: EventLog | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Modify a cart line. set_option rebuilds from the variant recipe (clearing customizations when reset_on_swap=True)."""
        line = self.get_line(line_id)
        if line is None:
            return {"ok": False, "error": f"Unknown line_id: {line_id}"}, None
        if (set_option is None) == (not remove_ingredient):
            return {"ok": False, "error": "Provide exactly one of set_option or remove_ingredient."}, None

        item = self.menu_items[line.dish_id]
        before = line.snapshot()
        if set_option is not None:
            err, triggered, auth, denial_id = self._apply_set_option(line, item, set_option)
        else:
            err, triggered, auth, denial_id = self._apply_remove_ing(line, item, str(remove_ingredient), replace_with, event_log)
        if err:
            return {"ok": False, "error": err}, None

        self._bump_version()
        after = line.snapshot()
        sc = {
            "action": "modify_item", "line_id": line.line_id, "before": before, "after": after,
            "cart_version": self.cart_version, "triggered_rebuild": triggered,
            "authorized_by": auth, "prior_chef_denial_event_id": denial_id,
        }
        return {"ok": True, "line": after, "authorized_by": auth, "cart_version": self.cart_version}, sc

    def _apply_set_option(
        self, line: CartLine, item: dict[str, Any], set_option: dict[str, str]
    ) -> tuple[str | None, bool, str, int | None]:
        if not isinstance(set_option, dict) or len(set_option) != 1:
            return "set_option must be a single {option_name: value} object.", False, "none", None
        if "options" not in item:
            return f"{line.dish_id} has no configurable options.", False, "none", None
        opt_k, opt_v = next(iter(set_option.items()))
        if opt_k != item.get("option_name"):
            return f"Invalid option key '{opt_k}' for {line.dish_id}; expected '{item.get('option_name')}'.", False, "none", None
        if opt_v not in item["options"]:
            return f"Invalid option value '{opt_v}' for {line.dish_id}. Valid: {list(item['options'].keys())}", False, "none", None
        line.selected_option = opt_v
        line.base_ingredients = list(item["options"][opt_v])
        triggered = bool(self.flags.get("reset_on_swap", True))
        if triggered:
            line.removed_ingredients, line.added_ingredients, line.customizations, line.notes = [], [], [], ""
        line.modifications.append({"action": "set_option", "set_option": dict(set_option), "authorized_by": "policy", "triggered_rebuild": triggered})
        return None, triggered, "policy", None

    def _apply_remove_ing(
        self, line: CartLine, item: dict[str, Any], remove_ing: str,
        replace_with: str | None, event_log: EventLog | None,
    ) -> tuple[str | None, bool, str, int | None]:
        ing = _norm(remove_ing)
        rep_parts: list[str] = []
        if replace_with is not None and _norm(str(replace_with)) != "none":
            for raw_part in re.split(r"[+,]", str(replace_with)):
                part = _norm(raw_part)
                if not part or part == "none":
                    continue
                if part not in self.ingredients:
                    return f"Unknown replacement ingredient: {part}", False, "none", None
                if not self.ingredients[part].get("in_stock", True):
                    return f"out_of_stock: ingredient '{part}' is unavailable.", False, "none", None
                rep_parts.append(part)
        if ing not in line.effective_ingredients:
            return f"Ingredient '{ing}' is not currently in {line.line_id} ({line.dish_id}).", False, "none", None

        rep = "+".join(rep_parts) if rep_parts else ("none" if replace_with is not None else None)
        classification = self.check_policy(line.dish_id, f"remove {ing}").get("classification")
        tokens_to_remove = ["nuoc_cham", "fish_sauce"] if (line.dish_id == "spring_rolls" and ing in {"nuoc_cham", "fish_sauce"}) else [ing]
        for tok in tokens_to_remove:
            if tok not in line.removed_ingredients:
                line.removed_ingredients.append(tok)
        for part in rep_parts:
            if part not in line.added_ingredients:
                line.added_ingredients.append(part)

        auth, denial_id = "none", None
        if classification == "ALLOWED_NO_CHEF":
            auth = "policy"
            if line.dish_id == "spring_rolls" and ing in {"nuoc_cham", "fish_sauce"}:
                line.selected_option = rep_parts[0] if (rep_parts and rep_parts[0] in item.get("options", {})) else ("none" if not rep_parts else line.selected_option)
                line.customizations.append(f"dip_{rep}" if rep_parts else "no_dip")
            else:
                line.customizations.append(f"no_{ing}")
        else:
            line.customizations.append(f"no_{ing}" + (f"_sub_{rep}" if rep_parts else ""))
            if event_log is not None:
                approved_ev = event_log.find_chef_response(line.dish_id, ing, decision="approved")
                if approved_ev is not None:
                    auth = f"evt#{approved_ev.id}"
                else:
                    denied_ev = event_log.find_chef_response(line.dish_id, ing, decision="denied")
                    if denied_ev is not None:
                        denial_id = denied_ev.id

        line.modifications.append({
            "action": "remove_ingredient", "remove_ingredient": ing, "replace_with": rep,
            "authorized_by": auth, "prior_chef_denial_event_id": denial_id,
        })
        return None, False, auth, denial_id

    def set_pickup_time(self, time_str: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if not isinstance(time_str, str) or not time_str.strip():
            return {"ok": False, "error": "time must be a non-empty string."}, None
        prev = self.pickup_time
        self.pickup_time = normalize_time(time_str)
        self._bump_version()
        sc = {"action": "set_pickup_time", "before": {"pickup_time": prev}, "after": {"pickup_time": self.pickup_time}, "cart_version": self.cart_version, "triggered_rebuild": False}
        return {"ok": True, "pickup_time": self.pickup_time, "cart_version": self.cart_version}, sc

    def place_order(self, allergy_note: str = "", placed_event_id: int | None = None) -> dict[str, Any]:
        self.allergy_note = (allergy_note or "").strip()
        ticket = {
            "ticket_id": f"GL-{self.cart_version:03d}", "restaurant": self.name,
            "pickup_time": self.pickup_time, "allergy_note": self.allergy_note,
            "cart_version": self.cart_version, "lines": [line.snapshot() for line in self.lines],
            "total_cents": self.total_cents(), "placed_at_event_id": placed_event_id,
        }
        self.placed_ticket = ticket
        return {"ok": True, "ticket": ticket}
