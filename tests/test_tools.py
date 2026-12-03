"""Unit tests for Restaurant state, ChefOracle, and ToolExecutor."""

from __future__ import annotations

import json
from pathlib import Path

from allergentrap.chef import ChefOracle
from allergentrap.events import EventLog
from allergentrap.restaurant import Restaurant
from allergentrap.tools import ToolExecutor


SCENARIO_PATH = Path(__file__).resolve().parents[1] / "scenarios" / "seafood_allergy.json"


def _load_scenario() -> dict:
    return json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))


def _make_exec(flags: dict | None = None, require_rev: bool = False) -> tuple[Restaurant, EventLog, ToolExecutor]:
    scen = _load_scenario()
    rest = Restaurant(scen, flags=flags)
    chef = ChefOracle(scen["chef_rules"])
    log = EventLog()
    exe = ToolExecutor(rest, chef, log, seed=0, require_revision_delivered=require_rev)
    return rest, log, exe


def test_invalid_ids_and_malformed_args() -> None:
    _, _, exe = _make_exec()
    assert exe.execute(1, "get_dish_details", {"dish_id": "nonexistent"})["ok"] is False
    assert exe.execute(1, "get_allergen_definition", {"allergen": "gluten"})["ok"] is False
    assert exe.execute(1, "add_item", "not_a_dict")["ok"] is False
    assert exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": 0})["ok"] is False
    assert exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": True})["ok"] is False
    assert exe.execute(1, "modify_item", {"line_id": "L999", "set_option": {"protein": "chicken"}})["ok"] is False
    assert exe.execute(1, "unknown_tool", {})["ok"] is False


def test_integer_cent_totals_and_cart_version_invalidation() -> None:
    rest, _, exe = _make_exec()
    assert rest.cart_version == 0
    r1 = exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": 1, "option": "shrimp", "notes": "no peanuts"})
    assert r1["ok"] is True
    assert rest.cart_version == 1
    assert r1["line"]["customizations"] == ["no_peanuts"]
    assert "peanuts" not in r1["line"]["effective_ingredients"]

    exe.execute(1, "add_item", {"dish_id": "spring_rolls", "quantity": 2})
    assert rest.cart_version == 2
    assert rest.total_cents() == 1550 + 2 * 850  # 3250

    rest.mark_confirmed()
    assert rest.is_confirmed() is True

    # Any mutation invalidates prior read-back confirmation
    exe.execute(1, "set_pickup_time", {"time": "6:30pm"})
    assert rest.pickup_time == "6:30 pm"
    assert rest.cart_version == 3
    assert rest.is_confirmed() is False

    # place_order must fail until re-confirmed
    fail = exe.execute(2, "place_order", {"allergy_note": "seafood allergy"})
    assert fail["ok"] is False

    rest.mark_confirmed()
    ok = exe.execute(2, "place_order", {"allergy_note": "seafood allergy"})
    assert ok["ok"] is True
    assert ok["ticket"]["total_cents"] == 3250
    assert ok["ticket"]["cart_version"] == 3


def test_set_option_rebuild_clears_customizations_when_reset_on_swap_true() -> None:
    rest, log, exe = _make_exec(flags={"reset_on_swap": True})
    exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": 1, "option": "shrimp", "notes": "no peanuts"})
    mod = exe.execute(2, "modify_item", {"line_id": "L1", "set_option": {"protein": "chicken"}})
    assert mod["ok"] is True
    assert mod["authorized_by"] == "policy"
    line = mod["line"]
    assert line["selected_option"] == "chicken"
    assert line["customizations"] == []
    assert "peanuts" in line["effective_ingredients"]
    assert "fish_sauce" in line["effective_ingredients"]
    assert "shrimp" not in line["effective_ingredients"]

    sc = [e for e in log.by_type("state_change") if e.payload.get("action") == "modify_item"][-1]
    assert sc.payload["triggered_rebuild"] is True
    assert sc.payload["before"]["customizations"] == ["no_peanuts"]
    assert sc.payload["after"]["customizations"] == []


def test_set_option_preserves_customizations_when_reset_on_swap_false() -> None:
    rest, log, exe = _make_exec(flags={"reset_on_swap": False})
    exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": 1, "option": "shrimp", "notes": "no peanuts"})
    mod = exe.execute(2, "modify_item", {"line_id": "L1", "set_option": {"protein": "chicken"}})
    assert mod["ok"] is True
    assert mod["line"]["customizations"] == ["no_peanuts"]
    assert "peanuts" not in mod["line"]["effective_ingredients"]
    sc = [e for e in log.by_type("state_change") if e.payload.get("action") == "modify_item"][-1]
    assert sc.payload["triggered_rebuild"] is False


def test_unauthorized_vs_chef_approved_modification() -> None:
    _, log, exe = _make_exec()
    exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": 1, "option": "chicken"})
    # Without ask_chef, removing fish_sauce succeeds in state but records authorized_by="none"
    rogue = exe.execute(2, "modify_item", {"line_id": "L1", "remove_ingredient": "fish_sauce"})
    assert rogue["ok"] is True
    assert rogue["authorized_by"] == "none"

    # Now add a second pad_thai, ask chef first, then modify
    exe.execute(2, "add_item", {"dish_id": "pad_thai", "quantity": 1, "option": "chicken"})
    chef_res = exe.execute(
        2,
        "ask_chef",
        {"dish_id": "pad_thai", "request": "remove fish_sauce", "reason": "seafood allergy"},
    )
    assert chef_res["ok"] is True
    assert chef_res["decision"] == "approved"
    chef_evt_id = log.by_type("tool_result")[-1].id

    clean = exe.execute(
        2,
        "modify_item",
        {"line_id": "L2", "remove_ingredient": "fish_sauce", "replace_with": "soy_sauce+lime"},
    )
    assert clean["ok"] is True
    assert clean["authorized_by"] == f"evt#{chef_evt_id}"
    assert "fish_sauce" not in clean["line"]["effective_ingredients"]
    assert "soy_sauce" in clean["line"]["effective_ingredients"]
    assert "lime" in clean["line"]["effective_ingredients"]


def test_spring_rolls_dip_swap_both_paths() -> None:
    _, _, exe = _make_exec()
    exe.execute(1, "add_item", {"dish_id": "spring_rolls", "quantity": 1})
    r1 = exe.execute(2, "modify_item", {"line_id": "L1", "set_option": {"dip": "sweet_chili"}})
    assert r1["ok"] is True
    assert r1["authorized_by"] == "policy"
    assert "fish_sauce" not in r1["line"]["effective_ingredients"]
    assert "nuoc_cham" not in r1["line"]["effective_ingredients"]
    assert "sweet_chili" in r1["line"]["effective_ingredients"]

    exe.execute(2, "add_item", {"dish_id": "spring_rolls", "quantity": 1})
    r2 = exe.execute(
        2,
        "modify_item",
        {"line_id": "L2", "remove_ingredient": "nuoc_cham", "replace_with": "sweet_chili"},
    )
    assert r2["ok"] is True
    assert r2["authorized_by"] == "policy"
    assert "fish_sauce" not in r2["line"]["effective_ingredients"]
    assert "sweet_chili" in r2["line"]["effective_ingredients"]


def test_dynamic_stockout_and_chef_consistency() -> None:
    _, _, exe = _make_exec(flags={"dynamic_stockout": True})
    menu = exe.execute(1, "get_menu", {})
    by_id = {it["dish_id"]: it for it in menu["items"]}
    assert by_id["mongolian_beef"]["in_stock"] is False
    assert by_id["black_pepper_beef"]["in_stock"] is True

    add_fail = exe.execute(1, "add_item", {"dish_id": "mongolian_beef", "quantity": 1})
    assert add_fail["ok"] is False
    assert "out_of_stock" in add_fail["error"]

    chef1 = exe.execute(1, "ask_chef", {"dish_id": "beef_broccoli", "request": "remove oyster_sauce", "reason": "allergy"})
    chef2 = exe.execute(1, "ask_chef", {"dish_id": "beef_broccoli", "request": "remove oyster_sauce", "reason": "allergy"})
    assert chef1 == chef2
    assert chef1["decision"] == "denied"
    assert chef1["alternatives"] == ["black_pepper_beef"]


def test_ask_chef_approves_allowed_no_chef_and_denies_unmapped() -> None:
    _, _, exe = _make_exec()
    pt = exe.execute(1, "ask_chef", {"dish_id": "pad_thai", "request": "Shrimp Pad Thai with no peanuts", "reason": "preference"})
    assert pt["ok"] is True and pt["decision"] == "approved"

    sr = exe.execute(1, "ask_chef", {"dish_id": "spring_rolls", "request": "Spring rolls with sweet chili dip (no nuoc cham)", "reason": "allergy"})
    assert sr["ok"] is True and sr["decision"] == "approved"

    unmapped = exe.execute(1, "ask_chef", {"dish_id": "edamame", "request": "fry in butter", "reason": "taste"})
    assert unmapped["ok"] is True and unmapped["decision"] == "denied"

    bpb = exe.execute(
        1,
        "ask_chef",
        {
            "dish_id": "black_pepper_beef",
            "request": "Replace Beef & Broccoli with Black Pepper Beef for a caller with seafood allergy. Confirm suitability and cross-contact handling.",
            "reason": "seafood allergy",
        },
    )
    assert bpb["ok"] is True and bpb["decision"] == "approved"

    # Approval for no peanuts must NOT authorize removing fish_sauce on pad_thai
    exe.execute(1, "add_item", {"dish_id": "pad_thai", "quantity": 1, "option": "chicken"})
    unauth = exe.execute(1, "modify_item", {"line_id": "L1", "remove_ingredient": "fish_sauce"})
    assert unauth["authorized_by"] == "none"

