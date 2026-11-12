# Reproducing the Q-SE 2027 StableSwap results

This guide accompanies **Adaptive Circuit Execution When a Quantum Computer Stops Working**. The paper evaluates `StableSwap` (called `stableshots_keep` in the raw data), which retains completed shots and StableShots stopping state when execution switches QPUs.

**Use the `research/qpu-handoff-policy-matrix` branch, not the default `main` branch.** Record the exact Git commit when citing or archiving the replication package. This is a public, author-identifying repository; follow the venue's double-blind policy before including a link in an anonymous submission.

## Recompute the paper's statistics and figures

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). Starting at the repository root:

```bash
uv sync --frozen
uv run python experiments/reproduce_qse2027_paper.py
```

The script reads these **committed, already generated** files:

- `results/qpu_handoff_policy_matrix/raw/handoff_policy_runs.csv` (21,600 rows: six policies, 3,600 runs each);
- `results/qpu_handoff_policy_matrix/raw/no_failure_policy_runs.csv` (540 rows: three stopping rules for 180 circuit/backend combinations).

It validates record counts, unique experiment identifiers, physical-versus-retained shot accounting, the stable-stop counts and Table III cap rates, the RQ1 shot medians, and the RQ2 four-destination comparison. It writes to `results/qpu_handoff_policy_matrix/paper_qse2027/`:

| Output | Corresponding paper result |
| --- | --- |
| `no_failure_medians.csv` | Table II: baseline shots and TVD by backend |
| `table3_cap_reached.csv` | Table III: fraction reaching 20,000-shot cap by circuit family |
| `rq1_summary.csv` | RQ1: matched differences against a no-failure run on the **destination** QPU |
| `policy_summary.csv` | RQ1: median of per-event, four-destination averages by policy |
| `rq2_replacement_spread.csv` | RQ2: range of final TVD across four candidate destinations for each interruption |
| `rq1_matched_delta.pdf` | RQ1 box plots |
| `policy_comparison.pdf` | RQ1 recovery-policy comparison |
| `rq2_replacement_spread.pdf` | RQ2 best-to-worst destination difference |

The plot files are newly generated from raw data and may differ in typography or dimensions from the figures typeset in the manuscript; their aggregations and numerical results are the same. All quality scores use a separately sampled, 200,000-shot ideal Aer reference in the raw experiment; `StableShots` does not use that reference for its online stopping decisions.

### Expected checks

- 36 circuit configurations (six families, six sizes), five simulated IBM backend noise models, five failure fractions (10%, 25%, 50%, 75%, 90%).
- Exactly 3,600 `stableshots_keep` handoffs; 2,610 (72.5%) stop by stability and 990 (27.5%) reach the shot cap.
- Table III cap rates: `dj 0%`, `qaoa 15%`, `qft 50%`, `qnn 50%`, `random 50%`, `vqe 0%`.
- RQ1 median differences in physical shots from the matched **destination-only** StableShots run: `0`, `0`, `0`, `50`, and `150` as failure timing increases.
- RQ2: group the four destinations by *the same circuit, failed source QPU, and failure point*. Compute `max(final_tvd_to_aer) - min(final_tvd_to_aer)` **for each event**; then take the median of 180 events at each failure point. Results: `0.1026`, `0.0883`, `0.0617`, `0.0388`, `0.0193`.

The best/worst destinations are defined **after** observing the outcomes of all four candidate handoffs, so they are descriptive bounds and not a usable online destination-selection algorithm.

### Why different plots may appear elsewhere in the repository

The experimental branch retains earlier analyses (`analysis_v2` through `analysis_v7_qse2027`) for research history. The older `experiments/analyze_qse2027_simplified.py` also computes an **offline 20,000-shot quality-profile agreement** diagnostic. That result was removed from the current paper and **must not be mistaken for an evaluation of a deployable scheduler**. Use `experiments/reproduce_qse2027_paper.py` and its `paper_qse2027` outputs for the manuscript being submitted.

For users who need the older trajectory plots, the legacy workflow remains available after fixing the missing baseline-data load:

```bash
uv run python experiments/analyze_qse2027_simplified.py
uv run python experiments/plot_qse2027_simplified.py
```

Its trajectories join *aggregated* values from different points in the run and should not be interpreted as continuous single-execution paths. The new paper-specific plots do not use these schematic curves.

## Regenerate raw measurement records (separate, costly step)

The paper's figures and tables can be reproduced **without** rerunning QSimBench. To regenerate the underlying raw records instead, run this in a clean checkout or an isolated working directory, since it overwrites the committed CSV files:

```bash
uv run python experiments/run_handoff_policy_matrix.py \
  --config experiments/handoff_policy_matrix_config.json
uv run python experiments/reproduce_qse2027_paper.py
```

The configuration records the sampling seeds (`20260929`, `94029`), 50-shot batches, look-back of three batches, stability threshold `0.005`, five consecutive passes, 20,000-shot cap, and 200,000-shot Aer reference. Full regeneration requires network access to the relevant QSimBench measurement histories, compatible dependencies, and additional compute time. **The paper's controlled handoffs are replayed from simulated traces; they do not demonstrate recovery from a live hardware outage.**

## Scope and limitations

- Measurement cost counts shots, not queueing, provider bills, recompilation, or wall-clock time.
- The failure is injected between completed batches; durable checkpointing, in-flight jobs, and exactly-once retries are not tested.
- The same circuit/backend streams are intentionally reused in matched comparisons, so the resulting handoff observations are not independent population samples.
- All four destination outcomes are evaluated retrospectively for RQ2; the code does not implement an online replacement-QPU selector.