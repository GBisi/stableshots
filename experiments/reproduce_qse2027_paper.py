#!/usr/bin/env python3
"""Reproduce current Q-SE 2027 StableSwap tables and figures from raw CSVs.

This is a *reanalysis* of recorded QSimBench data, not a new QPU experiment.
The discontinued offline 20k-shot destination-profile diagnostic is excluded.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES = {
    "stableshots_keep": "StableSwap",
    "stableshots_discard": "StableShots+Restart",
    "fixed_20k_keep": "Fixed20k+Keep",
    "fixed_20k_discard": "Fixed20k+Restart",
}
EXPECTED_GAPS = [0.10260620869033048, 0.08834850180778975,
                 0.06172590163934429, 0.03878000000000001,
                 0.019332611832611826]


def assert_true(value, message):
    if not bool(value):
        raise AssertionError(message)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    root = args.repo.resolve()
    raw = root / "results/qpu_handoff_policy_matrix/raw"
    out = (args.out or root / "results/qpu_handoff_policy_matrix/paper_qse2027").resolve()
    out.mkdir(parents=True, exist_ok=True)

    h = pd.read_csv(raw / "handoff_policy_runs.csv")
    nf = pd.read_csv(raw / "no_failure_policy_runs.csv")
    assert_true(len(h) == 21600 and len(nf) == 540, "Incorrect number of raw rows")
    keys = ["circuit_key", "source_backend", "target_backend", "failure_fraction", "policy_id"]
    assert_true(not h.duplicated(keys).any(), "Duplicate handoff rows")
    assert_true((h.total_physical_shots == h.failure_shots + h.post_failure_shots).all(),
                "Incorrect physical-shot accounting")
    assert_true((h.estimator_shots == h.total_physical_shots -
                 h.discarded_pre_failure_shots).all(), "Incorrect estimator-shot accounting")

    keep = h.loc[h.policy_id == "stableshots_keep"].copy()
    ss = nf.loc[nf.stopping_rule == "stableshots"].copy()
    fixed = nf.loc[nf.stopping_rule == "fixed_20k"].copy()
    assert_true(len(keep) == 3600 and len(ss) == 180 and len(fixed) == 180,
                "Wrong paper subsets")
    assert_true(int(keep.stop_reason.eq("stable").sum()) == 2610, "Unexpected stable handoffs")
    assert_true(int(ss.stop_reason.eq("stable").sum()) == 130, "Unexpected no-failure stops")

    # Table II: standalone no-failure backend medians.
    table2 = []
    for backend, g in ss.groupby("backend", sort=True):
        f = fixed.loc[fixed.backend == backend]
        assert_true(len(g) == len(f) == 36, "Wrong backend group")
        table2.append({
            "backend": backend.removeprefix("fake_"), "n": 36,
            "stableshots_shots_median": g.total_physical_shots.median(),
            "stableshots_tvd_median": g.final_tvd_to_aer.median(),
            "fixed20k_shots_median": f.total_physical_shots.median(),
            "fixed20k_tvd_median": f.final_tvd_to_aer.median()
        })
    pd.DataFrame(table2).to_csv(out / "no_failure_medians.csv", index=False)

    # Table III: cap reached, the inverse of the stable-stop column.
    table3 = (keep.assign(cap_reached=keep.stop_reason.eq("max_budget"))
              .groupby("algorithm", as_index=False)
              .agg(handoffs=("policy_id", "size"), cap_fraction=("cap_reached", "mean")))
    table3["cap_reached_pct"] = table3.cap_fraction * 100.0
    assert_true(table3.handoffs.eq(600).all(), "Wrong circuit-family sizes")
    assert_true(dict(zip(table3.algorithm, table3.cap_reached_pct)) ==
                {"dj": 0.0, "qaoa": 15.0, "qft": 50.0,
                 "qnn": 50.0, "random": 50.0, "vqe": 0.0}, "Table III mismatch")
    table3.to_csv(out / "table3_cap_reached.csv", index=False)

    # RQ1: matched means same circuit and eventual destination, but
    # destination-only no-failure execution versus a source-to-destination handoff.
    destination = ss[["circuit_key", "backend", "total_physical_shots",
                      "final_tvd_to_aer"]].rename(columns={
        "backend": "target_backend", "total_physical_shots": "destination_shots",
        "final_tvd_to_aer": "destination_tvd"})
    paired = keep.merge(destination, on=["circuit_key", "target_backend"],
                        validate="many_to_one")
    assert_true(len(paired) == 3600, "Missing destination-only baseline")
    paired["delta_shots"] = paired.total_physical_shots - paired.destination_shots
    paired["delta_tvd"] = paired.final_tvd_to_aer - paired.destination_tvd
    rq1_data = []
    for stage, g in paired.groupby("failure_fraction", sort=True):
        row = {"failure_fraction": stage, "handoffs": len(g),
               "stable_stop_pct": 100 * g.stop_reason.eq("stable").mean()}
        for key in ["delta_shots", "delta_tvd"]:
            v = g[key]
            for name, number in [("min", v.min()), ("q25", v.quantile(.25)),
                                 ("median", v.median()), ("q75", v.quantile(.75)),
                                 ("max", v.max())]:
                row[f"{key}_{name}"] = number
        rq1_data.append(row)
    rq1 = pd.DataFrame(rq1_data)
    assert_true(rq1.handoffs.eq(720).all(), "Wrong RQ1 count")
    assert_true(list(rq1.delta_shots_median) == [0, 0, 0, 50, 150],
                "Wrong RQ1 median shot differences")
    assert_true(np.allclose(rq1.delta_tvd_median,
                [-0.0018074126754431263, -0.003139945533769041,
                 -0.0053113947990543475, -0.004466044763250654,
                 -0.002501989795918369], rtol=1e-9, atol=1e-11),
                "Wrong RQ1 median TVD differences")
    rq1.to_csv(out / "rq1_summary.csv", index=False)

    # Four recovery-policy comparators: per-event mean over four destinations,
    # then median over the 180 circuit/source events at each failure stage.
    sub = h.loc[h.policy_id.isin(POLICIES)]
    means = (sub.groupby(["policy_id", "circuit_key", "source_backend",
                           "failure_fraction"], as_index=False)
             .agg(destinations=("target_backend", "size"),
                  total_shots=("total_physical_shots", "mean"),
                  tvd=("final_tvd_to_aer", "mean")))
    assert_true(means.destinations.eq(4).all(), "Event missing replacements")
    pol = (means.groupby(["policy_id", "failure_fraction"], as_index=False)
           .agg(events=("destinations", "size"),
                median_total_shots=("total_shots", "median"),
                median_tvd=("tvd", "median")))
    assert_true(pol.events.eq(180).all(), "Wrong comparator event count")
    pol["policy"] = pol.policy_id.map(POLICIES)
    pol.to_csv(out / "policy_summary.csv", index=False)

    # RQ2: extrema among four measured replacement outcomes for the same
    # circuit, failed source and interruption point, followed by a median.
    events = (keep.groupby(["circuit_key", "source_backend", "failure_fraction"],
                           as_index=False)
              .agg(candidates=("target_backend", "size"),
                   best_tvd=("final_tvd_to_aer", "min"),
                   worst_tvd=("final_tvd_to_aer", "max")))
    assert_true(len(events) == 900 and events.candidates.eq(4).all(),
                "Expected exactly four replacements in 900 RQ2 events")
    events["best_to_worst_tvd_gap"] = events.worst_tvd - events.best_tvd
    rq2 = (events.groupby("failure_fraction", as_index=False)
           .agg(events=("candidates", "size"),
                median_paired_tvd_gap=("best_to_worst_tvd_gap", "median"),
                mean_paired_tvd_gap=("best_to_worst_tvd_gap", "mean"),
                median_best_tvd=("best_tvd", "median"),
                median_worst_tvd=("worst_tvd", "median")))
    assert_true(rq2.events.eq(180).all(), "Wrong RQ2 count")
    assert_true(np.allclose(rq2.median_paired_tvd_gap, EXPECTED_GAPS,
                            rtol=1e-9, atol=1e-11), "Wrong RQ2 outcome spread")
    rq2.to_csv(out / "rq2_replacement_spread.csv", index=False)

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.45))
    for a, key, label in [
        (ax[0], "delta_shots", "Physical-shot difference"),
        (ax[1], "delta_tvd", "Final TVD difference")]:
        boxes = [dict(whislo=row[f"{key}_min"], q1=row[f"{key}_q25"],
                      med=row[f"{key}_median"], q3=row[f"{key}_q75"],
                      whishi=row[f"{key}_max"], fliers=[])
                 for row in rq1.to_dict("records")]
        a.bxp(boxes, positions=range(1, 6), showfliers=False)
        a.axhline(0, linestyle="--", linewidth=.7)
        a.set_xticks(range(1, 6), ["10", "25", "50", "75", "90"])
        a.set_xlabel("Failure stage (%)"); a.set_ylabel(label)
    fig.tight_layout(pad=.6)
    fig.savefig(out / "rq1_matched_delta.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.45))
    for policy, g in pol.groupby("policy"):
        g = g.sort_values("failure_fraction")
        ax[0].plot(g.failure_fraction * 100, g.median_total_shots,
                   marker="o", label=policy)
        ax[1].plot(g.failure_fraction * 100, g.median_tvd,
                   marker="o", label=policy)
    ax[0].set_ylabel("Median physical shots")
    ax[1].set_ylabel("Median TVD to Aer")
    for a in ax:
        a.set_xticks([10, 25, 50, 75, 90])
        a.set_xlabel("Failure stage (%)")
        a.grid(axis="y", linewidth=.3)
    ax[0].legend(fontsize=6)
    fig.tight_layout(pad=.6)
    fig.savefig(out / "policy_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 2.55))
    ax.plot(rq2.failure_fraction * 100, rq2.median_paired_tvd_gap, marker="o")
    ax.set_xticks([10, 25, 50, 75, 90])
    ax.set_xlabel("Failure stage (%)")
    ax.set_ylabel("Median best-to-worst TVD difference")
    ax.grid(axis="y", linewidth=.3)
    fig.tight_layout(pad=.6)
    fig.savefig(out / "rq2_replacement_spread.pdf", bbox_inches="tight")
    plt.close(fig)

    print("Verified 21,600 policy runs, 3,600 StableSwap handoffs and 900 RQ2 events")
    print("RQ1 median shot differences:", list(rq1.delta_shots_median))
    print("RQ2 median best-to-worst TVD differences:",
          [round(v, 4) for v in rq2.median_paired_tvd_gap])
    print("Wrote five CSV tables and three PDFs to", out)


if __name__ == "__main__":
    main()
