#!/usr/bin/env python3
"""20-minute StableShots tutorial companion.

Run from a local checkout of https://github.com/GBisi/stableshots after
`uv sync --extra demo`, e.g. copy this file to the repository root and use
`uv run python tutorial_walkthrough.py`.

This file uses the upstream project APIs (`stableshot.demo`, `stableshot.replay`,
`stableshot.audit`); it does not reimplement the controller.

Examples
--------
    uv run python tutorial_walkthrough.py --scenario all --tamper --csv tutorial_audits/summary.csv
    uv run python tutorial_walkthrough.py --scenario audit-walkthrough --show-audit --tamper
    uv run python tutorial_walkthrough.py --replay-file replays/noisy-stationary.jsonl --sweep-epsilon 0.02,0.01,0.005,0.0025
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from stableshot.audit import verify_events
from stableshot.demo import (
    audit_jsonl,
    compare_policies,
    config_for_scenario,
    execute_demo,
    posthoc_tvd,
    tamper_events,
)
from stableshot.replay import available_scenarios, load_bundled_scenario, load_replay

SCENARIOS = ("early-stability", "late-stability", "audit-walkthrough")
OVERRIDES = ("epsilon", "stability", "lookback_batches", "batch_size", "max_shots")


def configure(scenario, args: argparse.Namespace):
    """Recommended config of the scenario, with any command-line overrides applied."""
    config = config_for_scenario(scenario)
    changes = {name: getattr(args, name) for name in OVERRIDES if getattr(args, name) is not None}
    if changes:
        config = replace(config, **changes)
    if min(config.batch_size, config.lookback_batches, config.stability, config.max_shots) <= 0:
        raise ValueError("batch size, lookback, streak and max shots must be positive")
    if config.epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    return config


def fmt_posthoc(value) -> str:
    return "n/a" if value is None else f"{value:.5f}"


def print_audit_chain(events) -> None:
    """Show the hash chain: each event commits to the hash of the previous one."""
    print("  audit chain  seq | event_type       | previous_hash | event_hash")
    for event in events:
        print(f"              {event['sequence']:>4} | {event['event_type']:<16} | "
              f"{event['previous_event_hash'][:12]} | {event['event_hash'][:12]}")


def evaluate(scenario, args: argparse.Namespace) -> dict[str, object]:
    scenario_id = scenario.scenario_id
    config = configure(scenario, args)

    result = execute_demo(scenario, config)
    report = verify_events(result.audit.events)
    if not report.get("valid"):
        raise RuntimeError(f"generated audit did not verify: {report}")

    checks = [e["payload"] for e in result.audit.events if e["event_type"] == "stability_check"]
    print(f"\nSCENARIO: {scenario_id}")
    print(f"  config: b={config.batch_size}, lookback={config.lookback_batches}, "
          f"k={config.stability}, epsilon={config.epsilon:g}, cap={config.max_shots}")
    print(f"  decision: {result.stop_reason}, shots={result.shots}, checks={len(checks)}")
    print("  check history  shots | TVD       | <= eps | streak")
    for c in checks:
        print(f"                {c['total_shots']:>5} | {c['delta']:>9.6f} | "
              f"{str(c['comparison_passed']):>6} | {c['streak_after']:>6}")

    print("  fixed budget comparisons (evaluation ONLY; not online inputs):")
    for row in compare_policies(scenario, config):
        print(f"    {row['policy']:<14} shots={row['shots']:<5} "
              f"posthoc TVD={fmt_posthoc(row['posthoc_tvd_to_reference'])}")

    if args.show_audit:
        print_audit_chain(result.audit.events)

    if args.sweep_epsilon:
        print("  epsilon sweep (same stream; posthoc TVD is evaluation only):")
        print("    epsilon  | stop reason | shots | posthoc TVD")
        for eps in args.sweep_epsilon:
            trial = replace(config, epsilon=eps)
            run = execute_demo(scenario, trial)
            print(f"    {eps:<8g} | {run.stop_reason:<11} | {run.shots:>5} | "
                  f"{fmt_posthoc(posthoc_tvd(run, scenario))}")

    if args.audit_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        path = args.audit_dir / f"{scenario_id}.audit.jsonl"
        path.write_text(audit_jsonl(result.audit), encoding="utf-8")
        print(f"  exported audit: {path}")
        print(f"  verify with the repo CLI: uv run stableshot audit verify {path}")

    if args.tamper:
        invalid = verify_events(tamper_events(result.audit.events))
        print(f"  tamper test: {'DETECTED' if not invalid.get('valid') else 'MISSED'} "
              f"(failed_sequence={invalid.get('failed_sequence')}, reason={invalid.get('reason')})")
        if invalid.get("valid"):
            raise RuntimeError("mutated audit unexpectedly verified")

    return {
        "scenario": scenario_id,
        "stop_reason": result.stop_reason,
        "shots_used": result.shots,
        "available_shots": scenario.total_shots,
        "last_delta": result.last_delta,
        "audit_valid": bool(report["valid"]),
        "checks": len(checks),
    }


def parse_epsilons(text: str) -> list[float]:
    values = [float(part) for part in text.split(",") if part.strip()]
    if not values or min(values) < 0:
        raise argparse.ArgumentTypeError("provide non-negative, comma-separated epsilons")
    return values


def main() -> None:
    bundled = sorted(available_scenarios())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=[*bundled, "all"], default="all",
                        help="bundled scenario; 'all' runs the three upstream scenarios")
    parser.add_argument("--replay-file", type=Path,
                        help="run a stableshot-replay-v1 JSONL file (e.g. replays/noisy-stationary.jsonl) "
                             "instead of a bundled scenario")
    parser.add_argument("--epsilon", type=float, help="override online TVD threshold")
    parser.add_argument("--stability", type=int, help="passing checks required (k)")
    parser.add_argument("--lookback-batches", type=int, help="lookback distance in batches (L)")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-shots", type=int)
    parser.add_argument("--sweep-epsilon", type=parse_epsilons, metavar="E1,E2,...",
                        help="re-run each scenario with these epsilons (shots vs post-hoc TVD)")
    parser.add_argument("--show-audit", action="store_true", help="print the audit hash chain")
    parser.add_argument("--audit-dir", type=Path, default=Path("tutorial_audits"))
    parser.add_argument("--csv", type=Path, help="optional summary CSV output")
    parser.add_argument("--tamper", action="store_true", help="demonstrate hash-chain failure")
    args = parser.parse_args()

    if args.replay_file:
        scenarios = [load_replay(args.replay_file)]
    else:
        ids = [name for name in SCENARIOS if name in bundled] if args.scenario == "all" else [args.scenario]
        scenarios = [load_bundled_scenario(name) for name in ids]

    rows = [evaluate(scenario, args) for scenario in scenarios]
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSummary CSV: {args.csv}")
    print("\nCompleted using upstream StableShots controller and audit API.")


if __name__ == "__main__":
    main()
