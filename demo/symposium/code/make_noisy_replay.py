#!/usr/bin/env python3
"""Generate the synthetic ``noisy-stationary`` replay (stdlib only, fully seeded).

A stationary two-outcome stream (p(00) = 0.6) in which every 50-shot batch is a
binomial draw, so the marginal TVD decays like real sampling noise instead of
being exactly zero. The seed is chosen so that the recommended configuration
(b=50, L=3, k=5, epsilon=0.005, cap=3000) stops early, while a looser epsilon
stops sooner and a stricter one reaches the cap -- see ``--search``.

The ``reference_counts`` field comes from an independent 20,000-shot draw with
the same seed family, mimicking the "large empirical reference" used upstream.
It is a post-hoc evaluation target only and never enters the controller.

Usage (from the ``code`` directory)::

    python make_noisy_replay.py            # (re)writes replays/noisy-stationary.jsonl
    python make_noisy_replay.py --search   # show candidate seeds and their behaviour
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

P00 = 0.6
BATCH = 50
N_BATCHES = 60          # 3000 shots
CAP = 3000
LOOKBACK, STABILITY, EPSILON = 3, 5, 0.005
FIXED_BUDGETS = [500, 1000, 2000]
OUT = Path(__file__).with_name("replays") / "noisy-stationary.jsonl"


def draw_batches(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [sum(rng.random() < P00 for _ in range(BATCH)) for _ in range(N_BATCHES)]


def tvd2(a00: int, na: int, b00: int, nb: int) -> float:
    return abs(a00 / na - b00 / nb)  # two outcomes: TVD = |p_a(00) - p_b(00)|


def stop_point(k00: list[int], epsilon: float, stability: int = STABILITY,
               lookback: int = LOOKBACK) -> tuple[int, str, float]:
    """Return (shots, reason, smallest |delta - epsilon| over all checks)."""
    cum, streak, margin = [], 0, 1.0
    total = 0
    for idx, k in enumerate(k00, start=1):
        total += k
        cum.append(total)
        if idx > lookback:
            delta = tvd2(cum[-1], idx * BATCH, cum[-1 - lookback], (idx - lookback) * BATCH)
            margin = min(margin, abs(delta - epsilon))
            streak = streak + 1 if delta <= epsilon else 0
            if streak >= stability:
                return idx * BATCH, "stable", margin
    return len(k00) * BATCH, "max_budget", margin


def pick_seed() -> int:
    for seed in range(1000):
        k00 = draw_batches(seed)
        s_rec, r_rec, m_rec = stop_point(k00, 0.005)
        s_loose, r_loose, m_loose = stop_point(k00, 0.02)
        s_mid, r_mid, m_mid = stop_point(k00, 0.01)
        _, r_tight, m_tight = stop_point(k00, 0.0025)
        ok = (r_rec == "stable" and 1200 <= s_rec <= 1600
              and r_loose == "stable" and s_loose <= 700
              and r_mid == "stable" and s_loose < s_mid < s_rec
              and r_tight == "max_budget"
              and min(m_rec, m_loose, m_mid, m_tight) > 1e-6)   # no knife-edge float ties
        if ok:
            return seed
    raise RuntimeError("no suitable seed found")


def write(seed: int) -> None:
    k00 = draw_batches(seed)
    ref_rng = random.Random(10_000 + seed)
    ref00 = sum(ref_rng.random() < P00 for _ in range(20_000))
    shots, reason, _ = stop_point(k00, EPSILON)
    meta = {
        "type": "metadata",
        "schema_version": "stableshot-replay-v1",
        "scenario_id": "noisy-stationary",
        "title": "Noisy stationary (tutorial extra)",
        "description": ("Synthetic stationary 60/40 stream with binomial sampling noise per "
                        "50-shot batch. Added by the tutorial kit; NOT part of the upstream repository."),
        "source": f"tutorial-kit synthetic replay (random.Random seed {seed})",
        "reference_counts": {"00": ref00, "11": 20_000 - ref00},
        "recommended_config": {"batch_size": BATCH, "lookback_batches": LOOKBACK,
                               "stability": STABILITY, "epsilon": EPSILON, "max_shots": CAP},
        "fixed_budgets": FIXED_BUDGETS,
        "expected_stop_reason": reason,
        "expected_shots": shots,
    }
    lines = [json.dumps(meta, separators=(",", ":"))]
    for k in k00:
        counts = {"00": k, "11": BATCH - k}
        lines.append(json.dumps({"type": "batch", "shots": BATCH, "counts": counts},
                                separators=(",", ":")))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} (seed {seed}): recommended config -> {reason} at {shots} shots")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", action="store_true", help="print behaviour of the chosen seed")
    parser.add_argument("--seed", type=int, help="force a seed instead of searching")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else pick_seed()
    if args.search:
        k00 = draw_batches(seed)
        for eps in (0.02, 0.01, 0.005, 0.0025):
            shots, reason, margin = stop_point(k00, eps)
            print(f"seed {seed} eps={eps:<7} -> {reason:<10} {shots:>5} shots (min |delta-eps| = {margin:.2e})")
    write(seed)


if __name__ == "__main__":
    main()
