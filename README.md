# T20 — Rule Competition, Ambiguity, and Local Uncertainty

Final project for Data Stream Mining (NOVA IMS), group **T20**.
Members: Jingyu Huang · Lara Monteiro · Vitor Fu · Wael Farhat.

We study the **UnimNeuron** evolving neuro-fuzzy classifier on data streams. When an
observation arrives, several fuzzy rules fire at once. We measure the **activation gap**
between the two strongest rules and ask what it reveals about ambiguous regions,
prediction errors, rule creation and merging, and drift.

> **Research question.** What can the gap between the strongest and second-strongest rule
> activation tell us about ambiguous regions, errors, or future structural changes?

This is an **interpretability study**: we instrument and analyse the existing model, we do
not modify it to chase predictive performance. Hyperparameters, prediction and update
procedures, class encoding, preprocessing, stream order and the prequential
test-then-train protocol are held fixed.

**Hypotheses.**
- **H1** — small gap, high competition, *same* predicted class: does the model merge the
  overlapping rules?
- **H2** — small gap, high competition, *different* predicted classes: does the model abstain?

---

## Gap definitions

For an observation, let `a1 ≥ a2` be the two largest rule activations and `S` the sum of all
activations (see `src/G20_gap_analysis.py`):

| Gap | Formula | Meaning |
| --- | --- | --- |
| `raw`  | `a1 − a2`     | absolute competition between the top two rules |
| `norm` | `(a1 − a2)/S` | gap of the sum-normalised activations the models actually use (`p1 − p2`) |
| `rel`  | `(a1 − a2)/a1`| gap relative to the strongest activation |

A small gap means two rules compete and neither dominates; a large gap means one rule is
clearly in charge.

---

## Repository layout

```
.
├── src/                       # Models + the T20 gap engine
│   ├── ENF_UnimNeuron_Safe.py # Unchanged SAFE baseline (pinned, verified at runtime)
│   ├── ENF_UnimNeuron_PA.py   # Unchanged PA baseline
│   ├── wael_merge_ENF_UnimNeuron_Safe.py  # SAFE variant with a working merge operator
│   ├── G20_gap_analysis.py    # Per-sample gap features, O(1) GapMonitor, prequential run/summary/plots
│   ├── G20_run.py             # Main CLI: gap vs error and gap vs rule creation across all datasets
│   ├── models.py, operators.py, evolving_nf_advanced.py
├── experiments/               # Reproduction + rule-competition pipelines
│   ├── run_t20_phases.py      # T20 phases 1 & 2 reproduction (module entry point)
│   ├── t20_config.py          # Datasets, lengths, seed 42, stream construction
│   ├── t20_collection.py, t20_execution.py, t20_metrics.py, t20_scenarios.py
│   ├── t20_revised*.py        # Revised analysis, six scenarios, plots, linked report
│   ├── exp_rule_competition.py    # Logs pre-update rule competition (Bananas by default)
│   ├── analyze_rule_competition.py# Analyses the logged predictions, no model fitting
│   ├── analyze_class_balance.py   # Class distributions per dataset/stream
│   ├── baseline_summary.py        # Equal-dataset-weight summary of the no-warm-up baselines
│   ├── exp_sota_comparison.py, exp_ablation.py  # Upstream UnimNeuron benchmarks
├── scripts/                   # Merge / local-uncertainty sweep
│   ├── launch_merge_sweep.sh  # One detached process per arm
│   ├── run_merge_uncertainty.py   # Single (arm, stream, rep) shard
│   ├── merge_uncertainty_lib.py   # Harness, arms, pinned-baseline verification
│   ├── merge_threshold_uncapped.py, merge_uncertainty_analysis.py
├── notebooks/                 # Drift_Analysis.ipynb, Merge_Uncertainty_Analysis.ipynb,
│                              # t20_rule_competition.ipynb, figures/
├── results/                   # Committed outputs (see below)
├── tests/                     # test_t20_phases.py, test_t20_revised.py
├── requirements.txt
└── README.md
```

---

## Environment

`requirements.txt` recommends **Python 3.11 or 3.12**. Core experiments need
`numpy`, `river`, `scipy`, `pandas`, `matplotlib`. `evolvingfuzzysystems` is only required
by the upstream `exp_sota_comparison.py`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

> **On this machine** only Python 3.14 is installed. The shared venv at
> `/Users/macbookpro/NovaWorkspace/DataStreamMining/DSM-A1/.venv` (Python 3.14) already has
> `river 0.26.1`, `numpy`, `scipy`, `pandas`, `matplotlib` and `ipykernel`, and runs
> `G20_run.py` and the T20 pipelines. It does **not** have `evolvingfuzzysystems`, so the
> upstream SOTA benchmark is the only thing that needs an extra install. To reuse it, set
> `PY=/Users/macbookpro/NovaWorkspace/DataStreamMining/DSM-A1/.venv/bin/python`.

River ships Bananas and ImageSegments and generates the two synthetic streams locally, so all
four datasets are available with no separate download.

---

## How to run the experiments

All commands are run **from the repository root**.

### 1. Main gap study — `src/G20_run.py`

The primary T20 experiment: gap vs prediction error and gap vs rule creation across the four
datasets. Key flags: `--group {stable,drift,all}`, `--max_rules {5,none}`, `--tau_merge`,
`--min_support_for_merge`, `--scenario`, `--n_max`, `--agrawal_drift_function`, `--rbf_speed`,
`--models {PA,Safe}`, `--outdir`.

```bash
# REGULAR analysis (max_rules = 5, the paper setting)
python src/G20_run.py --group stable --outdir results/regular_stable
python src/G20_run.py --group drift  --agrawal_drift_function 2 --rbf_speed 0.0002 \
                      --outdir results/regular_drift_real

# NO RULE CAP (gap vs rule creation; adds the creation analysis)
python src/G20_run.py --group stable --max_rules none --no_check --outdir results/nocap_stable
python src/G20_run.py --group drift  --agrawal_drift_function 2 --max_rules none \
                      --n_max 5000 --no_check --outdir results/nocap_drift_real

# NO CAP + Safe merging switched on
python src/G20_run.py --group stable --max_rules none --tau_merge 0.9 \
                      --min_support_for_merge 1 --no_check --outdir results/nocap_merge_stable
python src/G20_run.py --group drift  --agrawal_drift_function 2 --max_rules none \
                      --tau_merge 0.9 --min_support_for_merge 1 --n_max 5000 --no_check \
                      --outdir results/nocap_merge_drift_real

# FULL SCENARIO (cap 5 vs no cap, merge-threshold sweep; figure + table per dataset)
python src/G20_run.py --group stable --scenario --outdir results/scenario_stable
python src/G20_run.py --group drift  --agrawal_drift_function 2 --scenario \
                      --outdir results/scenario_drift_real
```

Each run writes per-dataset `gap_trace_{PA,Safe}.csv`, `creation_{PA,Safe}.csv`,
`periods_{PA,Safe}.csv`, `gap_{PA,Safe}.png` and a `gap_summary.csv`; scenario runs add
`scenario_summary.csv` and `scenarios.png`.

### 2. T20 phases reproduction — `experiments/run_t20_phases.py`

Run as a module from the root (it imports the baselines as `src.ENF_UnimNeuron_*`). Seed is
fixed at 42.

```bash
# tests first
python -m unittest discover -s tests -p 'test_t20*.py'

# full reproduction (pick an unused output dir)
python -m experiments.run_t20_phases --output-dir results/reproduction

# or re-derive tables/figures/report from existing baseline observations
python -m experiments.run_t20_phases --source-dir results/t20_no_warmup \
                                     --output-dir results/reanalysis
```

Flags: `--collect-only` / `--analyze-only` (same output dir) to split stages, `--datasets`
to select streams, `--limit` for a short smoke test. The committed analysis lives in
`results/t20_no_warmup/` (baseline traces, `analysis/tables/`, `analysis/figures/`, and the
linked `analysis/report.md`).

### 3. Rule-competition logging — `experiments/exp_rule_competition.py`

Logs pre-update competition (top-two activations, gap, preferred classes, agreement, error,
rule count) and exports the analysis. Defaults to `Bananas_real`, 5000 observations. The
script needs `src/` on the path to import the baseline model.

```bash
PYTHONPATH=src python experiments/exp_rule_competition.py --list-datasets
PYTHONPATH=src python experiments/exp_rule_competition.py            # default dataset
PYTHONPATH=src python experiments/exp_rule_competition.py --dataset ImageSegments_real \
                                                          --output-dir experiments/results_rule_competition
# re-run the analysis over an existing log (no model fitting)
python experiments/analyze_rule_competition.py --output-dir experiments/results_rule_competition
```

Outputs: `gap_error_summary.csv`, `rule_agreement_summary.csv`, `gap_by_a1_summary.csv`,
`rule_count_summary.csv`, and figures `gap_vs_error.png`, `gap_distribution.png`,
`rule_agreement_error.png`, `gap_vs_a1.png`, `gap_vs_n_rules.png`.

### 4. Supporting analyses

```bash
# class distributions for full datasets and synthetic streams
PYTHONPATH=src python experiments/analyze_class_balance.py

# equal-dataset-weight summary of the no-warm-up baselines (reads results/t20_no_warmup)
python experiments/baseline_summary.py
```

### 5. Merge / local-uncertainty sweep — `scripts/`

One detached process per **arm**, each covering all `(stream, rep)` shards and writing its own
directory under `notebooks/results_merge/`. Streams: `Agrawal_stationary`,
`AgrawalDrift_gradual`, `AgrawalDrift_abrupt`; reps `0–4`; default length `N=12000`. The
harness is loaded from `notebooks/Drift_Analysis.ipynb`, and the baseline in `src/` is
verified against a pinned SHA-256 before running.

```bash
# launch every arm in parallel (override the interpreter with PY=..., length with N=...)
PY=/Users/macbookpro/NovaWorkspace/DataStreamMining/DSM-A1/.venv/bin/python \
  bash scripts/launch_merge_sweep.sh

# or run a single shard manually
python scripts/run_merge_uncertainty.py ARM STREAM REP OUTDIR [N]
# e.g. python scripts/run_merge_uncertainty.py scan_tau62_ms1 AgrawalDrift_gradual 0 \
#        notebooks/results_merge/scan_tau62_ms1 12000
```

Arms: `baseline_dead`, `scan_tau90`, `scan_tau62_ms10`, `scan_tau62_ms1`, `scan_tau40_ms1`,
`scan_tau62_ms1_veto`, `cap5_evict`. Each shard appends one row to `<outdir>/summary.csv`
(flushed per shard, so partial results are readable mid-sweep) plus per-sample, merge and pop
logs and merge geometry. Per-arm logs go to `notebooks/results_merge/logs/`.

### 6. Upstream UnimNeuron benchmarks (need `evolvingfuzzysystems`)

```bash
python experiments/exp_sota_comparison.py   # accuracy, rule growth, drift markers, stat tests
python experiments/exp_ablation.py          # FULL / FIXED_AND / FIXED_OR / FIXED_COMP / NO_W
```

### 7. Notebooks

Run with the `dsm-venv` Jupyter kernel (or any kernel that has the deps above):

```bash
jupyter lab notebooks/Drift_Analysis.ipynb
jupyter lab notebooks/Merge_Uncertainty_Analysis.ipynb
jupyter lab notebooks/t20_rule_competition.ipynb
```

| Notebook | Focus |
| --- | --- |
| `Drift_Analysis.ipynb` | Does the baseline track drift, and what does the activation gap mean? Frozen config, model formula-by-formula, drift-stream generation and audit, instrumented prequential loop, drift detection, before-vs-after central drift, recovery, ranked findings, and rule competition / absolute activation / local uncertainty. |
| `Merge_Uncertainty_Analysis.ipynb` | Why the shipped merge never fires, the added merge operator, local uncertainty, the three situations, arms and protocol, per-situation and merged results, improvement, ranked findings. |
| `t20_rule_competition.ipynb` | Executable walkthrough of the phases reproduction with tables, figures and interpretations. |

---

## Datasets and protocol

| Stream | Use | Length | Source |
| --- | --- | ---: | --- |
| `ConceptDrift_Agrawal` | drift | 20,000 | River Agrawal, gradual transition (function 0 → 2) |
| `RandomRBFDrift_synth` | drift | 20,000 | River RandomRBFDrift, moving centroids |
| `ImageSegments_real` | stable | 2,310 | River ImageSegments, original order |
| `Bananas_real` | stable | 5,000 | River Bananas, original order |

Evaluation is **prequential** (predict, then update). The phases reproduction uses a warm-up
that freezes Min–Max scaling and fits the initial model, then calibrates activation/gap
thresholds on the first chronological 20% of scored observations; the `t20_no_warmup` results
are the no-warm-up baselines. Activation and gap cut-offs use the 25th/75th percentiles of
calibration pairs (sensitivity repeats at 20/80 and 30/70). Six scenarios (A–F) cross
Strong/Weak/Mixed competition with Same/Different top-two class preference and Small/Medium/Large
raw gap. The merge sweep additionally generates `Agrawal_stationary`, `AgrawalDrift_gradual`
and `AgrawalDrift_abrupt` from the drift-notebook harness. Full protocol details are in
`results/t20_no_warmup/analysis/report.md`.

**Metrics.** Primary: prediction error rate. Secondary: accuracy, macro-F1, MSE, confusion
matrix, ROC-AUC, and the continuous raw gap–error AUC. Structural/resource: number of rules
before each prediction, rule-creation counts, and average prediction/update times.

---

## Committed results

| Directory | Contents |
| --- | --- |
| `results/regular_stable`, `regular_drift_real` | Cap-5 (paper setting) gap traces and summaries |
| `results/nocap_stable`, `nocap_drift_real` | No rule cap: gap vs rule creation |
| `results/nocap_merge_stable`, `nocap_merge_drift_real` | No cap with Safe merging on (`tau_merge=0.9`) |
| `results/scenario_stable`, `scenario_drift_real` | Cap-5 vs no-cap, merge-threshold sweep, per dataset |
| `results/t20_no_warmup/` | Phases reproduction: baseline traces, `analysis/tables/`, `analysis/figures/`, `analysis/report.md`, `manifest.json`, `final_metrics.csv` |

---

## Reproducibility notes

- The SAFE baseline (`src/ENF_UnimNeuron_Safe.py`) is pinned by SHA-256 (`6fefb596…`) and
  verified at runtime by the merge sweep; do not edit it. The upstream commit-object check
  runs only when the checkout carries it.
- The phases reproduction uses **seed 42** exclusively and records stream hashes and model
  settings in `manifest.json`.
- Synthetic streams are single realizations; timing metrics vary by run and machine.
- Regenerated PDFs may carry a different timestamp even when the rendered content is identical.

## References

- P. V. de Campos Souza, "UnimNeuron: Automatic connective selection for interpretable
  neuro-fuzzy rules," *IEEE FUZZ-IEEE*, 2026.
- E. Lughofer and M. Pratama, "Evolving multi-user fuzzy classifier system with advanced
  explainability and interpretability aspects," *Information Fusion*, vol. 91, pp. 458–476, 2023.
