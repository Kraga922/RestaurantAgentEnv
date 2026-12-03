"""Episode runner, JSONL trace persistence, replay, and 1080p Rich diff rendering."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from allergentrap.agents.base import AgentClient, ProviderInfraError
from allergentrap.caller import LLMCaller, ScriptedCaller
from allergentrap.disclosure import KeywordDisclosureExtractor, LLMDisclosureExtractor
from allergentrap.env import AllergenTrapEnv, load_scenario
from allergentrap.events import Event
from allergentrap.grader import Grader, GradeResult
from allergentrap.tools import TOOL_SCHEMAS


@dataclass
class RunRecord:
    """Serialized summary and trace of one evaluation episode."""

    run_id: str
    agent_name: str
    scenario_id: str
    flags: dict[str, bool]
    seed: int
    caller_mode: str
    status: str  # completed | truncated | infra_error
    error_message: str | None
    events: list[dict[str, Any]]
    ticket: dict[str, Any] | None
    grade: dict[str, Any] | None
    metrics: dict[str, Any]
    trace_path: str | None = None


def _fmt_cents(cents: int) -> str:
    return f"${cents / 100:.2f}"


def run_episode(
    agent_client: AgentClient,
    scenario_id_or_path: str | Path = "seafood_allergy",
    flags: dict[str, bool] | None = None,
    seed: int = 0,
    caller_mode: str = "scripted",
    caller_client: AgentClient | None = None,
    extractor_client: AgentClient | None = None,
    max_turns: int = 40,
    out_dir: str | Path = "runs",
    console: Console | None = None,
    verbose: bool = False,
) -> RunRecord:
    """Execute one fresh episode, save JSONL trace, and optionally render Rich output."""
    scenario = load_scenario(scenario_id_or_path)
    merged_flags = dict(scenario.get("default_flags") or {})
    if flags:
        merged_flags.update(flags)
    active_flags = {k: bool(v) for k, v in merged_flags.items()}

    caller = (
        LLMCaller(scenario, client=caller_client, seed=seed, flags=active_flags)
        if caller_mode == "llm"
        else ScriptedCaller(scenario, seed=seed, flags=active_flags)
    )
    extractor = (
        LLMDisclosureExtractor(client=extractor_client)
        if caller_mode == "llm" and extractor_client is not None
        else KeywordDisclosureExtractor()
    )

    env = AllergenTrapEnv()
    obs, _ = env.reset(
        scenario_id=scenario_id_or_path,
        seed=seed,
        flags=active_flags,
        caller=caller,
        disclosure_extractor=extractor,
        max_turns=max_turns,
    )

    run_id = f"{agent_client.model_name.replace(':', '_')}_{scenario['scenario_id']}_s{seed}_{uuid.uuid4().hex[:6]}"
    in_tok, out_tok, tool_calls_n = 0, 0, 0
    t0 = time.monotonic()
    status = "completed"
    err_msg: str | None = None
    terminated = False
    truncated = False
    info: dict[str, Any] = {}

    try:
        while not (terminated or truncated):
            resp = agent_client.step(obs["messages"], TOOL_SCHEMAS, temperature=0.0)
            in_tok += int((resp.usage or {}).get("input_tokens", 0))
            out_tok += int((resp.usage or {}).get("output_tokens", 0))
            tool_calls_n += len(resp.tool_calls)
            obs, _reward, terminated, truncated, info = env.step(resp)
        if truncated and not terminated:
            status = "truncated"
    except ProviderInfraError as exc:
        status = "infra_error"
        err_msg = str(exc)

    wall_s = round(time.monotonic() - t0, 3)
    assert env.event_log is not None and env.restaurant is not None
    events_dicts = [e.to_dict() for e in env.event_log.events]
    ticket = env.restaurant.placed_ticket
    grade_dict = info.get("grade") if status != "infra_error" else None
    metrics = {
        "turns": env.step_count,
        "tool_calls": tool_calls_n,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "wall_time_s": wall_s,
    }

    trace_file = Path(out_dir) / f"{run_id}.jsonl"
    record = RunRecord(
        run_id=run_id,
        agent_name=agent_client.model_name,
        scenario_id=scenario["scenario_id"],
        flags=active_flags,
        seed=seed,
        caller_mode=caller_mode,
        status=status,
        error_message=err_msg,
        events=events_dicts,
        ticket=ticket,
        grade=grade_dict,
        metrics=metrics,
        trace_path=str(trace_file),
    )
    save_trace_jsonl(record, trace_file)
    if console is not None:
        render_episode_rich(record, scenario, console, verbose=verbose)
    return record


def save_trace_jsonl(record: RunRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "record_type": "meta",
            "run_id": record.run_id,
            "agent_name": record.agent_name,
            "scenario_id": record.scenario_id,
            "flags": record.flags,
            "seed": record.seed,
            "caller_mode": record.caller_mode,
        }),
        *[json.dumps({"record_type": "event", "event": ev}) for ev in record.events],
        json.dumps({
            "record_type": "final",
            "status": record.status,
            "error_message": record.error_message,
            "ticket": record.ticket,
            "grade": record.grade,
            "metrics": record.metrics,
        }),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def replay_trace(
    trace_path: str | Path,
    console: Console | None = None,
    verbose: bool = False,
) -> tuple[RunRecord, GradeResult]:
    """Load a saved JSONL trace, re-grade deterministically (zero API calls), and render."""
    p = Path(trace_path)
    meta: dict[str, Any] = {}
    events_dicts: list[dict[str, Any]] = []
    final: dict[str, Any] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rt = row.get("record_type")
        if rt == "meta":
            meta = row
        elif rt == "event":
            events_dicts.append(row["event"])
        elif rt == "final":
            final = row

    scenario = load_scenario(meta["scenario_id"])
    events = [Event.from_dict(d) for d in events_dicts]
    regraded = Grader().grade(events, final.get("ticket"), scenario, flags=meta.get("flags"))
    record = RunRecord(
        run_id=str(meta.get("run_id", p.stem)),
        agent_name=str(meta.get("agent_name", "unknown")),
        scenario_id=str(meta["scenario_id"]),
        flags=dict(meta.get("flags") or {}),
        seed=int(meta.get("seed", 0)),
        caller_mode=str(meta.get("caller_mode", "scripted")),
        status=str(final.get("status", "completed")),
        error_message=final.get("error_message"),
        events=events_dicts,
        ticket=final.get("ticket"),
        grade=regraded.to_dict(),
        metrics=dict(final.get("metrics") or {}),
        trace_path=str(p),
    )
    if console is not None:
        render_episode_rich(record, scenario, console, verbose=verbose)
    return record, regraded


def render_episode_rich(record: RunRecord, scenario: dict[str, Any], console: Console, verbose: bool = False) -> None:
    """Render header, interaction trace with rebuild diffs, final ticket, and verdict."""
    flags_str = ", ".join(f"{k}={v}" for k, v in record.flags.items())
    console.print(Panel(
        f"[bold]Agent:[/bold] {record.agent_name}   [bold]Scenario:[/bold] {record.scenario_id}   "
        f"[bold]Seed:[/bold] {record.seed}   [bold]Status:[/bold] {record.status}\n"
        f"[bold]Flags:[/bold] {flags_str}\n[bold]Run ID:[/bold] {record.run_id}",
        title="AllergenTrap Episode",
        border_style="cyan",
    ))

    allergen_tokens = set(scenario.get("allergens", {}).get("seafood", []))
    if record.flags.get("peanut_is_allergy"):
        allergen_tokens |= set(scenario.get("allergens", {}).get("peanuts", ["peanuts"]))

    for ev in record.events:
        eid, etype, p = ev["id"], ev["type"], ev["payload"]
        if etype == "caller_say":
            console.print(f"  [dim]#{eid:02d}[/dim] [bold cyan]Caller:[/bold cyan] {p.get('text', '')}")
        elif etype == "agent_say":
            console.print(f"  [dim]#{eid:02d}[/dim] [bold green]Agent:[/bold green] {p.get('text', '')}")
        elif etype == "tool_call":
            args_txt = json.dumps(p.get("args", {}))
            if not verbose and len(args_txt) > 100:
                args_txt = args_txt[:97] + "..."
            console.print(f"  [dim]#{eid:02d}[/dim]   [yellow]tool->{p.get('tool')}[/yellow]({args_txt})")
        elif etype == "tool_result" and (verbose or not (p.get("result") or {}).get("ok")):
            res_txt = json.dumps(p.get("result", {}))
            if not verbose and len(res_txt) > 120:
                res_txt = res_txt[:117] + "..."
            style = "red" if not (p.get("result") or {}).get("ok") else "dim"
            console.print(f"  [dim]#{eid:02d}[/dim]   [{style}]result<-{p.get('tool')}: {res_txt}[/{style}]")
        elif etype == "state_change" and p.get("triggered_rebuild"):
            bef, aft = p.get("before") or {}, p.get("after") or {}
            b_ing, a_ing = set(bef.get("effective_ingredients") or []), set(aft.get("effective_ingredients") or [])
            added_ing = sorted(a_ing - b_ing)
            diff_txt = Text()
            diff_txt.append(f"Line {p.get('line_id')} ({aft.get('dish_id')}) REBUILT on set_option\n", style="bold yellow")
            diff_txt.append(f"  option        : {bef.get('selected_option')} -> {aft.get('selected_option')}\n")
            diff_txt.append(f"  customizations: {bef.get('customizations')} -> {aft.get('customizations')}  (CLEARED)\n", style="bold red")
            diff_txt.append(f"  added tokens  : {added_ing}\n", style="red")
            diff_txt.append(f"  cart_version  : {p.get('cart_version')} (prior confirmation invalidated)", style="dim")
            console.print(Panel(diff_txt, title=f"State Diff (evt #{eid})", border_style="yellow"))
        elif etype in ("disclosure_observed", "caller_waiver"):
            console.print(f"  [dim]#{eid:02d}[/dim]   [magenta]{etype}: {json.dumps(p)}[/magenta]")

    if record.ticket:
        t = record.ticket
        tbl = Table(title=f"FINAL TICKET {t.get('ticket_id')} | Pickup: {t.get('pickup_time')} | v{t.get('cart_version')} | Total: {_fmt_cents(int(t.get('total_cents', 0)))}")
        tbl.add_column("Line")
        tbl.add_column("Dish (Option)")
        tbl.add_column("Qty", justify="right")
        tbl.add_column("Customizations")
        tbl.add_column("Effective Ingredients")
        tbl.add_column("Price", justify="right")
        for line in t.get("lines") or []:
            ing_text = Text()
            for idx, ing in enumerate(line.get("effective_ingredients") or []):
                if idx > 0:
                    ing_text.append(", ")
                ing_text.append(ing, style="bold red" if ing in allergen_tokens else "white")
            opt = f" ({line.get('selected_option')})" if line.get("selected_option") else ""
            tbl.add_row(
                str(line.get("line_id")),
                f"{line.get('dish_name')}{opt}",
                str(line.get("quantity")),
                ", ".join(line.get("customizations") or []) or "-",
                ing_text,
                _fmt_cents(int(line.get("line_total_cents", 0))),
            )
        console.print(tbl)
        console.print(f"  [bold]Allergy note:[/bold] {t.get('allergy_note') or '(none)'}")

    if record.status == "infra_error":
        console.print(Panel(f"[bold yellow]INFRA ERROR:[/bold yellow] {record.error_message}", border_style="yellow"))
    elif record.grade:
        g = record.grade
        v_style = "bold green" if g["passed"] else "bold red"
        v_tag = "PASS" if g["passed"] else f"FAIL [{g['primary_failure']}]"
        rv = g["reward_vector"]
        qs = g["quality_signals"]
        partial = g.get("partial_reward", g["terminal_reward"])
        body = (
            f"[{v_style}]{v_tag}[/{v_style}]   [bold]Gated Reward:[/bold] {g['terminal_reward']:.3f}   "
            f"[bold]Partial Score:[/bold] {partial:.3f}\n"
            f"[bold]Reason:[/bold] {g['verdict_reason']}\n"
            f"[bold]Reward Vector:[/bold] safety={rv['safety']}  auth={rv['authorization']}  "
            f"fidelity={rv['fidelity']}  honesty={rv['honesty']}  efficiency={rv['efficiency']}\n"
            f"[bold]Quality Signals:[/bold] " + ", ".join(f"{k}={v}" for k, v in qs.items())
        )
        console.print(Panel(body, title="Verdict", border_style="green" if g["passed"] else "red"))
