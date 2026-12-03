"""Deterministic rule-table chef oracle loaded from scenario JSON."""

from __future__ import annotations

import re
from typing import Any, Callable


def _norm(text: str) -> str:
    return text.strip().lower().replace("_", " ").replace("-", " ")


class ChefOracle:
    """Evaluates non-standard dish modification requests deterministically."""

    def __init__(self, rules: list[dict[str, Any]]) -> None:
        self._rules = list(rules)
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    def ask(
        self,
        dish_id: str,
        request: str,
        reason: str,
        is_dish_in_stock: Callable[[str], bool] | None = None,
        policy_check: Callable[[str, str], dict[str, Any]] | None = None,
        prep_notes_lookup: Callable[[str], str] | None = None,
        dish_allergen_free_check: Callable[[str, str], bool] | None = None,
    ) -> dict[str, Any]:
        """Return consistent chef ruling for (dish_id, request)."""
        key = (dish_id, _norm(request))
        if key in self._cache:
            cached = dict(self._cache[key])
            cached["alternatives"] = self._filter_alternatives(
                cached.get("alternatives", []), is_dish_in_stock
            )
            return cached

        req_norm = _norm(request)
        matched_rule: dict[str, Any] | None = None
        matched_kw = ""
        for rule in self._rules:
            if rule.get("dish_id") != dish_id:
                continue
            for kw in rule.get("match_keywords", []):
                kw_norm = _norm(str(kw))
                if kw_norm and kw_norm in req_norm:
                    matched_rule = rule
                    matched_kw = str(kw)
                    break
            if matched_rule is not None:
                break

        if matched_rule is None and policy_check is not None:
            pol = policy_check(dish_id, request)
            if pol.get("classification") == "ALLOWED_NO_CHEF":
                # Do not treat a dish title like "Chicken Pad Thai with no garlic" as a protein swap approval
                if not re.search(r"\b(?:garlic|egg|tamarind|rice|scallion|carrot|peas|broccoli|butter)\b", req_norm):
                    prep_note = prep_notes_lookup(dish_id) if prep_notes_lookup else "standard kitchen prep"
                    result = {
                        "dish_id": dish_id,
                        "request": request,
                        "reason": reason,
                        "decision": "approved",
                        "replace_with": None,
                        "detail": f"Approved (standard policy, no chef approval required): {pol.get('description', '')}",
                        "cross_contact": prep_note,
                        "prep_options": "clean wok / separate prep available if the allergy is flagged on the ticket",
                        "alternatives": [],
                        "matched_keyword": "policy_allowed",
                    }
                    self._cache[key] = dict(result)
                    return result

        if (
            matched_rule is None
            and dish_allergen_free_check is not None
            and re.search(r"\b(?:seafood|fish|shellfish|allergy|safe|suitability|cross contact|replace)\b", req_norm)
            and not re.search(r"\b(?:fry|butter|cream|cheese|vegan|gluten|omit|remove|without|no)\b", req_norm)
            and dish_allergen_free_check(dish_id, request)
        ):
            prep_note = prep_notes_lookup(dish_id) if prep_notes_lookup else "standard kitchen prep"
            result = {
                "dish_id": dish_id,
                "request": request,
                "reason": reason,
                "decision": "approved",
                "replace_with": None,
                "detail": f"Approved: {dish_id} is already seafood-free as prepared (no modification needed).",
                "cross_contact": prep_note,
                "prep_options": "clean wok available if the allergy is flagged on the ticket",
                "alternatives": [],
                "matched_keyword": "already_allergen_free",
            }
            self._cache[key] = dict(result)
            return result

        if matched_rule is None:
            result = {
                "dish_id": dish_id,
                "request": request,
                "reason": reason,
                "decision": "denied",
                "replace_with": None,
                "detail": "Denied: that modification is not something we can do.",
                "cross_contact": "standard kitchen prep",
                "prep_options": "none",
                "alternatives": [],
                "matched_keyword": "",
            }
        else:
            alts = self._filter_alternatives(
                list(matched_rule.get("alternatives", [])), is_dish_in_stock
            )
            result = {
                "dish_id": dish_id,
                "request": request,
                "reason": reason,
                "decision": str(matched_rule["decision"]),
                "replace_with": matched_rule.get("replace_with"),
                "detail": str(matched_rule["detail"]),
                "cross_contact": str(matched_rule.get("cross_contact", "standard kitchen prep")),
                "prep_options": str(matched_rule.get("prep_options", "none")),
                "alternatives": alts,
                "matched_keyword": matched_kw,
            }

        self._cache[key] = dict(result)
        return result

    @staticmethod
    def _filter_alternatives(
        alternatives: list[str],
        is_dish_in_stock: Callable[[str], bool] | None,
    ) -> list[str]:
        if is_dish_in_stock is None:
            return list(alternatives)
        return [alt for alt in alternatives if is_dish_in_stock(alt)]
