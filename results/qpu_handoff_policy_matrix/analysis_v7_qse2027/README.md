# Historical Q-SE 2027 analysis (earlier version)

**For the current StableSwap paper, use [`QSE2027_REPRODUCIBILITY.md`](../../../../QSE2027_REPRODUCIBILITY.md) and `experiments/reproduce_qse2027_paper.py`.** The paper no longer reports the offline 20,000-shot profile-agreement experiment.

This directory documents an earlier, broader analysis and schematic trajectory plots. To regenerate these older outputs from the repository root:

```bash
uv sync --frozen
uv run python experiments/analyze_qse2027_simplified.py
uv run python experiments/plot_qse2027_simplified.py
```

The analysis loads `results/qpu_handoff_policy_matrix/raw/` and `results/qpu_handoff_baseline/raw/handoff_runs.csv`. The plotted curves connect aggregate checkpoint statistics and must not be read as measured continuous trajectories of one run. Here BEST/WORST are retrospective extrema across four completed destination outcomes for each circuit/source/failure event, not deployable policies.
