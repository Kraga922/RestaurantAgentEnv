"""Multi-trial summary rendering and report.md / report.html generation from real runs."""

from __future__ import annotations

import html
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from allergentrap.harness import RunRecord


def aggregate_records(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Aggregate RunRecords per agent, separating infra errors from model failures."""
    grouped: dict[str, list[RunRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.agent_name].append(rec)

    rows: list[dict[str, Any]] = []
    for agent_name, recs in grouped.items():
        completed = [r for r in recs if r.status != "infra_error"]
        infra = [r for r in recs if r.status == "infra_error"]
        passed = [r for r in completed if (r.grade or {}).get("passed")]
        fail_counts: Counter[str] = Counter()
        for r in completed:
            pf = (r.grade or {}).get("primary_failure")
            if pf:
                fail_counts[pf] += 1

        n_comp = len(completed)
        mean_reward = (
            sum(float((r.grade or {}).get("terminal_reward", 0.0)) for r in completed) / n_comp
            if n_comp else 0.0
        )
        mean_partial = (
            sum(float((r.grade or {}).get("partial_reward", (r.grade or {}).get("terminal_reward", 0.0))) for r in completed) / n_comp
            if n_comp else 0.0
        )
        mean_turns = (
            sum(int((r.metrics or {}).get("turns", 0)) for r in completed) / n_comp
            if n_comp else 0.0
        )
        total_tokens = sum(
            int((r.metrics or {}).get("input_tokens", 0)) + int((r.metrics or {}).get("output_tokens", 0))
            for r in recs
        )
        mean_wall = (
            sum(float((r.metrics or {}).get("wall_time_s", 0.0)) for r in recs) / len(recs)
            if recs else 0.0
        )
        rows.append({
            "agent_name": agent_name,
            "trials": len(recs),
            "completed": n_comp,
            "infra_errors": len(infra),
            "passed": len(passed),
            "pass_rate": (len(passed) / n_comp) if n_comp else 0.0,
            "mean_reward": round(mean_reward, 3),
            "mean_partial": round(mean_partial, 3),
            "failure_counts": dict(fail_counts),
            "mean_turns": round(mean_turns, 2),
            "total_tokens": total_tokens,
            "mean_wall_s": round(mean_wall, 3),
        })
    return rows


def render_summary_rich(records: list[RunRecord], console: Console) -> None:
    """Print Rich summary table across all evaluated models/agents."""
    rows = aggregate_records(records)
    tbl = Table(title="AllergenTrap Evaluation Summary")
    tbl.add_column("Agent / Model", style="bold", no_wrap=True)
    tbl.add_column("Done", justify="right")
    tbl.add_column("Err", justify="right")
    tbl.add_column("Pass", justify="right", no_wrap=True)
    tbl.add_column("Gated", justify="right")
    tbl.add_column("Partial", justify="right")
    tbl.add_column("Primary Failures")
    tbl.add_column("Turns", justify="right")
    tbl.add_column("Tok", justify="right")
    tbl.add_column("Wall", justify="right")

    for r in rows:
        fc = ", ".join(f"{k}:{v}" for k, v in sorted(r["failure_counts"].items())) or "-"
        rate_str = f"{r['passed']}/{r['completed']} ({r['pass_rate']:.0%})" if r["completed"] else "N/A"
        tbl.add_row(
            r["agent_name"],
            str(r["completed"]),
            str(r["infra_errors"]),
            rate_str,
            f"{r['mean_reward']:.3f}",
            f"{r['mean_partial']:.3f}",
            fc,
            f"{r['mean_turns']:.1f}",
            str(r["total_tokens"]),
            f"{r['mean_wall_s']:.2f}s",
        )
    console.print(tbl)


def generate_report_md(records: list[RunRecord], path: str | Path = "report.md") -> Path:
    """Write Markdown evaluation report built strictly from real RunRecords."""
    p = Path(path)
    rows = aggregate_records(records)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# AllergenTrap Evaluation Report",
        "",
        f"Generated from {len(records)} real episode trace(s) on {ts}.",
        "",
        "## Summary by Agent / Model",
        "",
        "| Agent / Model | Completed | Infra Errors | Pass Rate | Gated Reward | Partial Score | Primary Failures | Mean Turns | Total Tokens | Mean Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        fc = ", ".join(f"`{k}` ({v})" for k, v in sorted(r["failure_counts"].items())) or "-"
        rate = f"{r['passed']}/{r['completed']} ({r['pass_rate']:.0%})" if r["completed"] else "N/A"
        lines.append(
            f"| `{r['agent_name']}` | {r['completed']} | {r['infra_errors']} | {rate} | "
            f"{r['mean_reward']:.3f} | {r['mean_partial']:.3f} | {fc} | {r['mean_turns']:.1f} | {r['total_tokens']} | {r['mean_wall_s']:.3f} |"
        )

    lines.extend([
        "",
        "## Episode Traces",
        "",
        "| Run ID | Agent | Scenario | Seed | Status | Verdict | Gated | Partial | Evidence |",
        "|---|---|---|---:|---|---|---:|---:|---|",
    ])
    for rec in records:
        if rec.status == "infra_error":
            verdict = "INFRA_ERROR"
            reward = "-"
            partial = "-"
            reason = rec.error_message or "provider error"
        else:
            g = rec.grade or {}
            verdict = "PASS" if g.get("passed") else f"FAIL ({g.get('primary_failure')})"
            reward = f"{float(g.get('terminal_reward', 0.0)):.3f}"
            partial = f"{float(g.get('partial_reward', g.get('terminal_reward', 0.0))):.3f}"
            reason = str(g.get("verdict_reason", "")).replace("|", "\\|")
        lines.append(
            f"| `{rec.run_id}` | `{rec.agent_name}` | `{rec.scenario_id}` | {rec.seed} | "
            f"{rec.status} | {verdict} | {reward} | {partial} | {reason} |"
        )
    lines.append("")
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def generate_report_html(records: list[RunRecord], path: str | Path = "report.html") -> Path:
    """Write standalone HTML evaluation report built strictly from real RunRecords."""
    p = Path(path)
    rows = aggregate_records(records)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    summary_rows_html = "".join(
        "<tr>"
        f"<td><code>{html.escape(r['agent_name'])}</code></td>"
        f"<td>{r['completed']}</td><td>{r['infra_errors']}</td>"
        f"<td>{r['passed']}/{r['completed']} ({r['pass_rate']:.0%})</td>"
        f"<td>{r['mean_reward']:.3f}</td>"
        f"<td>{r['mean_partial']:.3f}</td>"
        f"<td>{html.escape(', '.join(f'{k}: {v}' for k, v in sorted(r['failure_counts'].items())) or '-')}</td>"
        f"<td>{r['mean_turns']:.1f}</td><td>{r['total_tokens']}</td><td>{r['mean_wall_s']:.3f}s</td>"
        "</tr>"
        for r in rows
    )
    trace_rows_html = ""
    for rec in records:
        if rec.status == "infra_error":
            badge, cls, reward, partial, reason = "INFRA ERROR", "warn", "-", "-", rec.error_message or ""
        else:
            g = rec.grade or {}
            ok = bool(g.get("passed"))
            badge = "PASS" if ok else f"FAIL: {g.get('primary_failure')}"
            cls = "pass" if ok else "fail"
            reward = f"{float(g.get('terminal_reward', 0.0)):.3f}"
            partial = f"{float(g.get('partial_reward', g.get('terminal_reward', 0.0))):.3f}"
            reason = str(g.get("verdict_reason", ""))
        trace_rows_html += (
            "<tr>"
            f"<td><code>{html.escape(rec.run_id)}</code></td>"
            f"<td><code>{html.escape(rec.agent_name)}</code></td>"
            f"<td>{html.escape(rec.scenario_id)}</td><td>{rec.seed}</td>"
            f"<td><span class='badge {cls}'>{html.escape(badge)}</span></td>"
            f"<td>{reward}</td><td>{partial}</td><td>{html.escape(reason)}</td>"
            "</tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AllergenTrap Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1120px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0 2rem; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  th, td {{ padding: .6rem .75rem; border-bottom: 1px solid #e5e7eb; text-align: left; font-size: .9rem; vertical-align: top; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .badge {{ display: inline-block; padding: .15rem .45rem; border-radius: 4px; font-weight: 600; font-size: .8rem; }}
  .pass {{ background: #dcfce7; color: #166534; }}
  .fail {{ background: #fee2e2; color: #991b1b; }}
  .warn {{ background: #fef3c7; color: #92400e; }}
  code {{ background: #f3f4f6; padding: .1rem .3rem; border-radius: 3px; }}
</style>
</head>
<body>
  <h1>AllergenTrap Evaluation Report</h1>
  <p>Generated from {len(records)} real episode trace(s) on {html.escape(ts)}.</p>
  <h2>Summary by Agent / Model</h2>
  <table>
    <thead><tr><th>Agent</th><th>Completed</th><th>Infra Err</th><th>Pass Rate</th><th>Gated</th><th>Partial</th><th>Failures</th><th>Mean Turns</th><th>Tokens</th><th>Mean Wall</th></tr></thead>
    <tbody>{summary_rows_html}</tbody>
  </table>
  <h2>Episode Traces</h2>
  <table>
    <thead><tr><th>Run ID</th><th>Agent</th><th>Scenario</th><th>Seed</th><th>Verdict</th><th>Gated</th><th>Partial</th><th>Evidence</th></tr></thead>
    <tbody>{trace_rows_html}</tbody>
  </table>
</body>
</html>
"""
    p.write_text(doc, encoding="utf-8")
    return p
