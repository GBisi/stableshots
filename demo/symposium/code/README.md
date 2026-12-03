# StableShots: 20-minute tutorial kit

**Audience:** Service-Oriented Computing researchers, after a short quantum-computing introduction. The slides are in English; speaker notes and the talk track are in Italian.

**Source:** https://github.com/GBisi/stableshots (default branch `main`; HEAD `b2b0d23`, 14 Oct 2026, checked again on 24 Nov 2026). The repository has a Streamlit demo, three deterministic offline replays, tests, a CLI and an auditable controller. The upstream repository was **not** modified.

## Files in this folder

| File | Purpose |
|---|---|
| `tutorial_walkthrough.py` | Companion script using the **upstream** API (controller, audit, replay loader). |
| `offline_rehearsal.py` | Standard-library-only fallback of the stopping **rule** (not the upstream controller). |
| `make_noisy_replay.py` | Seeded generator of the extra `noisy-stationary` replay. |
| `replays/*.jsonl` | The 3 upstream replays (byte-identical copies) + `noisy-stationary.jsonl` (kit extra). |
| `SCALLETTA_RELATORE_IT.md` | Minute-by-minute talk track (Italian), click path, backups. |

## 1. Setup: preferred path (local Python)

Requirements: Python >= 3.12 and uv. Internet is needed for the first dependency installation (and for QSimBench).

```sh
git clone https://github.com/GBisi/stableshots.git
cd stableshots
uv sync --extra demo
uv run stableshot self-check      # expect 3 PASS
uv run stableshot demo            # http://localhost:8501
```

Alternative (UI only, no companion script): `docker compose up --build`, then http://localhost:8501.

## 2. Optional extra scenario: `noisy-stationary`

The upstream scenarios are idealized (identical batches give TVD = 0). To show realistic sampling noise, copy the extra replay into the clone:

```sh
cp <kit>/code/replays/noisy-stationary.jsonl src/stableshot/demo_data/
uv run stableshot self-check      # now 4 scenarios; this one must also PASS
```

Restart the demo; the scenario appears in **Replay scenario**. It is an untracked file in the clone (remove it afterwards with `rm`). Its expected stop (`stable`, 1200 shots) was computed with `offline_rehearsal.py`; verify it with the self-check above before relying on it. If it does not show up, use the script: `--replay-file`.

## 3. Companion script (upstream API)

Copy `tutorial_walkthrough.py` to the clone root:

```sh
uv run python tutorial_walkthrough.py --scenario all --tamper --csv tutorial_audits/summary.csv
uv run python tutorial_walkthrough.py --scenario audit-walkthrough --show-audit --tamper
uv run python tutorial_walkthrough.py --replay-file <kit>/code/replays/noisy-stationary.jsonl \
    --sweep-epsilon 0.02,0.01,0.005,0.0025
uv run stableshot audit verify tutorial_audits/audit-walkthrough.audit.jsonl
```

Options: `--epsilon --stability --lookback-batches --batch-size --max-shots` override the recommended configuration; `--show-audit` prints the hash chain; `--sweep-epsilon` re-runs the same stream with several thresholds (shots vs post-hoc TVD); `--tamper` mutates a copy and shows verification failing; `--replay-file` runs any `stableshot-replay-v1` JSONL.

## 4. Network-free emergency fallback

```sh
python offline_rehearsal.py --self-test            # 4/4 PASS expected
python offline_rehearsal.py --scenario all
python offline_rehearsal.py --scenario noisy-stationary --sweep-epsilon 0.02,0.01,0.005,0.0025
python offline_rehearsal.py --scenario audit-walkthrough --epsilon 0.005
```

It re-implements only the published rule, does **not** create or verify the upstream audit format, and accepts `--batch-size` / `--max-shots` only as multiples of the raw batch size (50).

## 5. Live walk-through

See `SCALLETTA_RELATORE_IT.md` for the full timeline (12 slides, 18 minutes plus ~2 minutes of buffer). Click path in the UI (checked in `webapp.py`):

1. Sidebar: **Trace source = Bundled replay**, pick **Replay scenario**, press **Run execution**. Pressing it again is required after every scenario change.
2. Tabs: **Execute** (TVD history, red dashed STOP line), **Explain**, **Compare** (a table: fixed budgets vs StableShots, post-hoc TVD), **Audit** (download JSONL, **Create tampered copy**).
3. Reference counts are an offline evaluation target, never an online input.

## 6. Rehearsal checklist

- Run `uv sync --extra demo` and `uv run stableshot self-check` on the presenting machine.
- Open three browser tabs on `localhost:8501`, one scenario each, zoom 125%.
- Keep a terminal ready with `tutorial_walkthrough.py` and `offline_rehearsal.py`.
- Do **not** use QSimBench unless network and cache were verified in advance.
- Download upstream `demo/StableShots-ICSOC2026.mp4` beforehand as a last-resort backup (playback not verified here).
- Fill in the placeholders on slides 1 and 12.

## 7. What was verified and what was not

**Verified (24 Nov 2026):**
- Upstream source read at HEAD `b2b0d23`: rule in `run_stable_shots`, audit event fields, replay loader, UI labels and tabs, CLI sub-commands. The 3 kit replays are byte-identical to upstream's.
- `offline_rehearsal.py --self-test` passes 4/4 (400 / 1200 / 1000 / 250 shots), matching the expected values stored in the replay metadata.
- `tutorial_walkthrough.py`: API names, payload fields and signatures checked against upstream source; control flow smoke-tested against a stub of the same interfaces.
- Slides: built, rendered (LibreOffice), body text >= 12 pt, 12 slides with Italian notes.

**Not executed:** the upstream package itself (Streamlit UI, upstream tests, `self-check`, Docker build, QSimBench) and `tutorial_walkthrough.py` against the real upstream code: dependency installation was not permitted in the authoring environment. Run the self-check and the script on your machine first.

**Simulation caveat:** the epsilon sweep on slide 7 comes from 500 binomial streams with a known p (`source/make_assets.py`); it illustrates the trade-off, it is not a result on real backends.

## Rebuilding the slides

```sh
python3 source/make_assets.py          # charts + assets/replay_results.json (needs matplotlib)
python3 source/make_qr.py              # QR codes (pip install qrcode pillow)
NODE_PATH=<dir with pptxgenjs> node source/build_deck.js
```

## References

- Repository: https://github.com/GBisi/stableshots
- Bisicchia et al., *StableShots: Adaptive Shot Control for Quantum Circuits*, IEEE QCE 2026 (repository citation; in press).
- Bisicchia et al., *How Many Shots Are Enough for a Quantum Circuit?*, ACM TQC 2026, https://doi.org/10.1145/3841468
