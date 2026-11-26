"""
run_gap.py  --  the only script you need. Put it in src/ next to gap_analysis.py and the two models.

  python src/run_gap.py Bananas_real                    # paper setting (max_rules=5), PA and Safe
  python src/run_gap.py                                 # all of the professor's datasets
  python src/run_gap.py Elec2_real --models PA
  python src/run_gap.py Bananas_real --scenario         # professor's scenario: no cap + merge thresholds
  python src/run_gap.py ConceptDrift_Agrawal --scenario --n_max 5000 --taus 0.62 0.9 0.99

Datasets, seeds, drift settings, lengths, label encoding and GLOBAL min-max scaling replicate
exp_sota_comparison.py (EXPERIMENT_MODE = "complete"). Output goes to results_gap/<dataset>/.
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from river import datasets
from river.datasets import synth

from G20_gap_analysis import compute_gaps, plot_gaps, summarize_gaps

# ---------------------------------------------------------------------------
# The professor's streams (copied from exp_sota_comparison.py)
# ---------------------------------------------------------------------------
STREAMS = {   # factories, so every run starts from a fresh stream
    "Elec2_real": lambda: datasets.Elec2(),             # river downloads Elec2 / CreditCard once
    "CreditCard_real": lambda: datasets.CreditCard(),
    "Phishing_real": lambda: datasets.Phishing(),
    "Bananas_real": lambda: datasets.Bananas(),
    "ConceptDrift_Agrawal": lambda: synth.ConceptDriftStream(
        stream=synth.Agrawal(seed=1), drift_stream=synth.Agrawal(seed=2),
        seed=42, position=2500, width=1000),
    "Agrawal_synth": lambda: synth.Agrawal(seed=42),
    "RandomRBFDrift_synth": lambda: synth.RandomRBFDrift(),
    "Sine_synth": lambda: synth.Sine(seed=42),
}
N_MAX = {"Elec2_real": 10000, "CreditCard_real": 5000, "Phishing_real": 5000, "Bananas_real": 5000,
         "ConceptDrift_Agrawal": 20000, "Agrawal_synth": 20000, "RandomRBFDrift_synth": 20000,
         "Sine_synth": 40000}
DRIFT = {"ConceptDrift_Agrawal": [2500]}
MODEL_KW = {   # only max_rules, C and tau_merge are read by the model files; the rest is swallowed by **kwargs
    "Safe": dict(safe_threshold=0.07, min_firing_for_update=0.05, tau_merge=0.62, drift_sensitivity=0.35),
    "PA": dict(C=0.25, use_PA_I=True, margin_threshold=0.8, decay_rate=1e-2, tau_merge=0.68),
}


def load(name, n_max=None):
    """(X scaled to [0,1] with GLOBAL min/max, y as ints in order of first appearance)."""
    n_max = n_max or N_MAX[name]
    xs, ys, names = [], [], None
    for i, (x, y) in enumerate(STREAMS[name]()):
        if i >= n_max:
            break
        names = names or list(x.keys())
        xs.append([x[f] for f in names]); ys.append(y)
    X = np.asarray(xs, float)
    lab = {l: k for k, l in enumerate(dict.fromkeys(ys))}
    den = X.max(0) - X.min(0); den[den == 0] = 1.0
    return (X - X.min(0)) / den, np.array([lab[l] for l in ys])


# ---------------------------------------------------------------------------
# Mode 1: paper setting
# ---------------------------------------------------------------------------
def paper_run(name, models, n_max, out):
    X, y = load(name, n_max)
    folder = out / name; folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in models:
        df = compute_gaps((X, y), model=kind, max_rules=5, model_kwargs=MODEL_KW[kind],
                          normalize=False, check_passive=True)
        s = summarize_gaps(df); s.update(dataset=name, model=kind); rows.append(s)
        print(f"  {kind}: acc={s['accuracy']}  raw median={s['raw_median']}  a1 mean={s['a1_mean']}  "
              f"gap<1e-3: {s['raw_frac_below_1e-3']}")
        plot_gaps(df, title=f"{name} / {kind}", drift_at=DRIFT.get(name), path=folder / f"gap_{kind}.png")
        df.to_csv(folder / f"gap_trace_{kind}.csv", index=False)
    return rows


# ---------------------------------------------------------------------------
# Mode 2: professor's scenario (max_rules=None, higher merge threshold)
#   * PA never reads tau_merge (no merging code) -> only the cap can be varied.
#   * Safe merges only if min_support_for_merge <= 1: with its default (10) merging is unreachable,
#     because a new rule has support 1 when the merge test runs. The merge scenarios set it to 1.
# ---------------------------------------------------------------------------
BUCKETS = [(2, 5), (6, 10), (11, 20), (21, 40), (41, 10**9)]


def scenario_run(name, taus, n_max, out):
    X, y = load(name, n_max)
    folder = out / name; folder.mkdir(parents=True, exist_ok=True)
    cfgs = [("Safe", "cap5 (paper)", 5, {}), ("Safe", "no cap, merge unreachable (default)", None, {})]
    cfgs += [("Safe", f"no cap, merge on, tau={t}", None, {"tau_merge": t, "min_support_for_merge": 1}) for t in taus]
    cfgs += [("PA", "cap5 (paper)", 5, {}), ("PA", "no cap", None, {})]
    runs, rows = [], []
    for kind, label, cap, extra in cfgs:
        kw = dict(MODEL_KW[kind]); kw.update(extra)
        t0 = time.time()
        df = compute_gaps((X, y), model=kind, max_rules=cap, model_kwargs=kw, normalize=False)
        s = summarize_gaps(df)
        rows.append(dict(model=kind, config=label, accuracy=s["accuracy"], creation_attempts=s["rules_created"],
                         survived_creations=int(df.created.sum()), merges=s["merges"], final_rules=s["final_rules"],
                         max_rules_seen=s["max_rules_seen"], raw_median=s["raw_median"], norm_median=s["norm_median"],
                         a1_mean=s["a1_mean"], frac_gap_below_1e3=s["raw_frac_below_1e-3"],
                         seconds=round(time.time() - t0)))
        print(" ", rows[-1], flush=True)
        runs.append((kind, label, df))
    pd.DataFrame(rows).to_csv(folder / "scenario_summary.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2)); cmap = plt.get_cmap("tab10")
    for i, (kind, label, df) in enumerate(runs):
        ls = "-" if kind == "Safe" else "--"
        ax[0].plot(df.t, df.n_rules_after, ls=ls, color=cmap(i), label=f"{kind}: {label}")
        ax[1].plot(df.t, df.norm.rolling(300, min_periods=60).mean(), ls=ls, color=cmap(i))
        v = df[df.valid]
        pts = [(b, v[(v.n_rules >= lo) & (v.n_rules <= hi)].norm.median())
               for b, (lo, hi) in enumerate(BUCKETS) if ((v.n_rules >= lo) & (v.n_rules <= hi)).sum() >= 30]
        if pts:
            ax[2].plot(*zip(*pts), "o" + ls, color=cmap(i))
    for d in DRIFT.get(name, []):
        ax[0].axvline(d, color="r", ls=":", lw=1); ax[1].axvline(d, color="r", ls=":", lw=1)
    ax[0].set_title("number of rules over time"); ax[0].set_xlabel("time step"); ax[0].legend(fontsize=7)
    ax[1].set_title("rolling mean normalised gap (window 300)"); ax[1].set_xlabel("time step"); ax[1].set_yscale("log")
    ax[2].set_xticks(range(len(BUCKETS)))
    ax[2].set_xticklabels([f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}" for lo, hi in BUCKETS])
    ax[2].set_title("median normalised gap by number of rules"); ax[2].set_yscale("log")
    ax[2].set_xlabel("rules at prediction time (buckets with >= 30 samples)")
    fig.suptitle(f"{name}: no rule cap and merge threshold scenarios (n={len(X)})")
    fig.tight_layout(); fig.savefig(folder / "scenarios.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(STREAMS), help=f"any of: {', '.join(STREAMS)}")
    ap.add_argument("--models", nargs="+", default=["PA", "Safe"], choices=["PA", "Safe"])
    ap.add_argument("--scenario", action="store_true", help="no cap + merge-threshold sweep (Safe and PA)")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.62, 0.8, 0.9, 0.95])
    ap.add_argument("--n_max", type=int, default=None, help="default: his lengths (scenario mode: 5000)")
    ap.add_argument("--outdir", default="results_gap")
    a = ap.parse_args()
    out, summary = pathlib.Path(a.outdir), []
    for name in a.datasets:
        print(f"\n=== {name} ===")
        if a.scenario:
            scenario_run(name, a.taus, a.n_max or 5000, out)
        else:
            summary += paper_run(name, a.models, a.n_max, out)
    if summary:
        pd.DataFrame(summary).to_csv(out / "G20_gap_summary.csv", index=False)
    print(f"\nSaved to {out.resolve()}")
