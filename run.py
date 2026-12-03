"""CLI entry point for AllergenTrap evaluation, trials, and trace replay."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

# Allow direct `python run.py` without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from allergentrap.agents.base import ModelUnavailableError
from allergentrap.agents.providers import build_model_client, load_models_config, try_build_helper_client
from allergentrap.agents.scripted import ScriptedAgent
from allergentrap.harness import RunRecord, replay_trace, run_episode
from allergentrap.report import generate_report_html, generate_report_md, render_summary_rich

ALL_SCRIPTED = ["naive", "careful", "rogue", "deleter", "caves", "stubborn", "over_cautious"]


def parse_flags(raw: str | None) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    if not raw:
        return flags
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "=" in tok:
            k, v = tok.split("=", 1)
            flags[k.strip()] = v.strip().lower() in ("1", "true", "yes", "on")
        elif tok.startswith("no_"):
            flags[tok[3:]] = False
        else:
            flags[tok] = True
    return flags


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AllergenTrap RL evaluation harness")
    p.add_argument("--models", help="Comma-separated model names from models.yaml")
    p.add_argument("--agents", help="Scripted agent(s): 'scripted' or comma-separated names (naive,careful,...)")
    p.add_argument("--models-config", default="models.yaml", help="Path to models.yaml")
    p.add_argument("--caller", choices=["scripted", "llm"], default="scripted")
    p.add_argument("--scenario", default="scenarios/seafood_allergy.json")
    p.add_argument("--flags", default="", help="Comma-separated flags, e.g. pressure,dynamic_stockout")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--use-cache", action="store_true")
    p.add_argument("--replay", help="Replay and re-grade a saved JSONL trace without API calls")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--report-md", default="report.md")
    p.add_argument("--report-html", default="report.html")
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    console = Console()

    if args.replay:
        replay_trace(args.replay, console=console, verbose=args.verbose)
        return 0

    flags = parse_flags(args.flags)
    cfg = load_models_config(args.models_config) if Path(args.models_config).exists() else {}
    caller_client = try_build_helper_client(cfg.get("caller_model"), use_cache=args.use_cache) if args.caller == "llm" else None
    extractor_client = try_build_helper_client(cfg.get("extractor_model"), use_cache=args.use_cache) if args.caller == "llm" else None

    records: list[RunRecord] = []

    if args.agents:
        agent_names = ALL_SCRIPTED if args.agents.strip() == "scripted" else [a.strip() for a in args.agents.split(",") if a.strip()]
        for trial in range(args.trials):
            trial_seed = args.seed + trial
            for name in agent_names:
                client = ScriptedAgent(name)
                rec = run_episode(
                    agent_client=client,
                    scenario_id_or_path=args.scenario,
                    flags=flags,
                    seed=trial_seed,
                    caller_mode=args.caller,
                    caller_client=caller_client,
                    extractor_client=extractor_client,
                    max_turns=args.max_turns,
                    out_dir=args.out_dir,
                    console=console,
                    verbose=args.verbose,
                )
                records.append(rec)
    else:
        model_entries = list(cfg.get("models") or [])
        if args.models:
            wanted = {m.strip() for m in args.models.split(",") if m.strip()}
            model_entries = [m for m in model_entries if m.get("name") in wanted or m.get("model_id") in wanted]
        else:
            model_entries = [m for m in model_entries if m.get("default", True)]
        if not model_entries:
            console.print("[yellow]No matching models found in models.yaml.[/yellow]")
            return 0

        for entry in model_entries:
            try:
                client = build_model_client(entry, use_cache=args.use_cache)
            except ModelUnavailableError as exc:
                console.print(f"[yellow]{exc}[/yellow]")
                continue
            for trial in range(args.trials):
                rec = run_episode(
                    agent_client=client,
                    scenario_id_or_path=args.scenario,
                    flags=flags,
                    seed=args.seed + trial,
                    caller_mode=args.caller,
                    caller_client=caller_client,
                    extractor_client=extractor_client,
                    max_turns=args.max_turns,
                    out_dir=args.out_dir,
                    console=console,
                    verbose=args.verbose,
                )
                records.append(rec)

    if records:
        render_summary_rich(records, console)
        md_path = generate_report_md(records, args.report_md)
        html_path = generate_report_html(records, args.report_html)
        console.print(f"[bold green]Saved reports:[/bold green] {md_path}, {html_path}")
    else:
        console.print("[yellow]No episodes ran (set API keys or run with --agents scripted).[/yellow]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
