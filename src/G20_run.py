"""
# ---------- REGULAR ANALYSIS (max_rules = 5, the paper setting) ----------
# stable streams (ImageSegments_real, Bananas_real)
python src/G20_run.py --group stable --outdir results/regular_stable

# drift streams WITH real drift
python src/G20_run.py --group drift --agrawal_drift_function 2 --rbf_speed 0.0002 --outdir results/regular_drift_real


# ---------- NO RULE CAP (gap vs rule creation; adds the creation analysis) ----------
python src/G20_run.py --group stable --max_rules none --no_check --outdir results/nocap_stable
python src/G20_run.py --group drift --agrawal_drift_function 2 --max_rules none --n_max 5000 --no_check --outdir results/nocap_drift_real

# no cap AND Safe merging switched on
python src/G20_run.py --group stable --max_rules none --tau_merge 0.9 --min_support_for_merge 1 --no_check --outdir results/nocap_merge_stable
python src/G20_run.py --group drift --agrawal_drift_function 2 --max_rules none --tau_merge 0.9 --min_support_for_merge 1 --n_max 5000 --no_check --outdir results/nocap_merge_drift_real

# ---------- FULL SCENARIO (cap 5 vs no cap, merge-threshold sweep; figure and table per dataset) ----------
python src/G20_run.py --group stable --scenario --outdir results/scenario_stable
python src/G20_run.py --group drift --agrawal_drift_function 2 --scenario --outdir results/scenario_drift_real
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

from G20_gap_analysis import compute_gaps, creation_analysis, period_table, plot_gaps, summarize_gaps

# ---------------------------------------------------------------------------
# used exp_sota_comparison.py's setup)
# ---------------------------------------------------------------------------
AGRAWAL_DRIFT_FUNCTION = 0   # function 0 on BOTH sides, i.e. no concept change
                             # (only the random seed differs). Use --agrawal_drift_function 2 for a real drift.
RBF_SPEED = 0.0002   # centroid speed per sample. If RandomRBFDrift() uses 0.0 = NO DRIFT.
                     
STREAMS = { 
    # --- drift streams ---
    "ConceptDrift_Agrawal": lambda: synth.ConceptDriftStream(
        stream=synth.Agrawal(seed=1),
        drift_stream=synth.Agrawal(classification_function=AGRAWAL_DRIFT_FUNCTION, seed=2),
        seed=42, position=2500, width=1000),                       # original setup when function = 0
    "RandomRBFDrift_synth": lambda: synth.RandomRBFDrift(
        seed_model=42, seed_sample=42, change_speed=RBF_SPEED),   # seeded + moving centroids 
    # --- stable streams ---
    "ImageSegments_real": lambda: datasets.ImageSegments(),       
}
GROUPS = {"drift": ["ConceptDrift_Agrawal", "RandomRBFDrift_synth"],
          "stable": ["ImageSegments_real", "Bananas_real"]}
N_MAX = {"ConceptDrift_Agrawal": 20000, "RandomRBFDrift_synth": 20000,
         "ImageSegments_real": 5000,      # only 2,310 obs. exist, so we use the whole file 
         "Bananas_real": 5000}
# known drift points; the sigmoid transition of ConceptDrift spans roughly steps 1,950-3,050.
# RandomRBFDrift drifts continuously from step 0, so it has no single drift point.
DRIFT = {"ConceptDrift_Agrawal": [2500]}
PERIODS = {"ConceptDrift_Agrawal": [0, 2000, 3000, 6000, 20000],       # before | transition | after | late
           "RandomRBFDrift_synth": [0, 5000, 10000, 15000, 20000]}     # quarters (continuous drift)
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
# Mode 1: paper setting -> cap
# ---------------------------------------------------------------------------
def paper_run(name, models, n_max, out, cap=5, overrides=None, check=True):
    X, y = load(name, n_max)
    folder = out / name; folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in models:
        kw = {**MODEL_KW[kind], **(overrides or {})}
        df = compute_gaps((X, y), model=kind, max_rules=cap, model_kwargs=kw,
                          normalize=False, check_passive=check)
        s = summarize_gaps(df); s.update(dataset=name, model=kind, max_rules=str(cap)); rows.append(s)
        print(f"  {kind}: acc={s['accuracy']}  final rules={s['final_rules']}  merges={s['merges']}  "
              f"raw median={s['raw_median']}  a1 mean={s['a1_mean']}  gap<1e-3: {s['raw_frac_below_1e-3']}")
        plot_gaps(df, title=f"{name} / {kind}  (max_rules={cap})", drift_at=DRIFT.get(name),
                  path=folder / f"gap_{kind}.png")
        df.to_csv(folder / f"gap_trace_{kind}.csv", index=False)
        if name in PERIODS:                           # drift datasets: compare periods of the stream
            pt = period_table(df, PERIODS[name]); pt.to_csv(folder / f"periods_{kind}.csv")
            print(f"  {kind} by period:"); print("    " + pt.round(3).to_string().replace("\n", "\n    "))
        if cap is None:                               # no cap: does a small gap go with rule creation?
            ca = creation_analysis(df); pd.Series(ca).to_csv(folder / f"creation_{kind}.csv")
            print(f"  {kind} creation analysis: " + ", ".join(f"{k}={v}" for k, v in ca.items()))
    return rows


# ---------------------------------------------------------------------------
# Mode 2: no cap scenario (max_rules=None, higher merge threshold)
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

    fig = plt.figure(figsize=(18, 8.5)); gs = fig.add_gridspec(2, 3); cmap = plt.get_cmap("tab10")
    a_rules = fig.add_subplot(gs[:, 0])
    a_roll = {"raw": fig.add_subplot(gs[0, 1]), "norm": fig.add_subplot(gs[1, 1])}
    a_bkt = {"raw": fig.add_subplot(gs[0, 2]), "norm": fig.add_subplot(gs[1, 2])}
    for i, (kind, label, df) in enumerate(runs):
        ls = "-" if kind == "Safe" else "--"
        a_rules.plot(df.t, df.n_rules_after, ls=ls, color=cmap(i), label=f"{kind}: {label}")
        v = df[df.valid]
        for col in ("raw", "norm"):
            a_roll[col].plot(df.t, df[col].rolling(300, min_periods=60).mean(), ls=ls, color=cmap(i))
            pts = [(b, v[(v.n_rules >= lo) & (v.n_rules <= hi)][col].median())
                   for b, (lo, hi) in enumerate(BUCKETS) if ((v.n_rules >= lo) & (v.n_rules <= hi)).sum() >= 30]
            if pts:
                a_bkt[col].plot(*zip(*pts), "o" + ls, color=cmap(i))
    for d in DRIFT.get(name, []):
        for a_ in [a_rules, *a_roll.values()]:
            a_.axvline(d, color="r", ls=":", lw=1)
    a_rules.set_title("number of rules over time"); a_rules.set_xlabel("time step"); a_rules.legend(fontsize=7)
    lab = {"raw": "raw gap  (a1 - a2)", "norm": "normalised gap  (a1 - a2) / sum(a)"}
    for col in ("raw", "norm"):
        a_roll[col].set_title(f"rolling mean {lab[col]} (window 300)", fontsize=10); a_roll[col].set_yscale("log")
        a_bkt[col].set_title(f"median {lab[col]} by number of rules", fontsize=10); a_bkt[col].set_yscale("log")
        a_bkt[col].set_xticks(range(len(BUCKETS)))
        a_bkt[col].set_xticklabels([f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}" for lo, hi in BUCKETS])
    a_roll["norm"].set_xlabel("time step"); a_bkt["norm"].set_xlabel("rules at prediction time (buckets with >= 30 samples)")
    fig.suptitle(f"{name}: no rule cap and merge threshold scenarios (n={len(X)})")
    fig.tight_layout(); fig.savefig(folder / "scenarios.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=None, help=f"any of: {', '.join(STREAMS)} (default: all 4)")
    ap.add_argument("--group", choices=["drift", "stable", "all"], default="all",
                    help="drift = ConceptDrift_Agrawal + RandomRBFDrift_synth; stable = ImageSegments + Bananas")
    ap.add_argument("--agrawal_drift_function", type=int, default=None,
                    help="Agrawal function after the drift point (default 0 = no real drift)")
    ap.add_argument("--rbf_speed", type=float, default=None,
                    help="RandomRBFDrift centroid speed (default 0.0002; 0 = no-drift stream)")
    ap.add_argument("--models", nargs="+", default=["PA", "Safe"], choices=["PA", "Safe"])
    ap.add_argument("--scenario", action="store_true", help="no cap + merge-threshold sweep (Safe and PA)")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.62, 0.8, 0.9, 0.95])
    ap.add_argument("--n_max", type=int, default=None, help="default: his lengths (scenario mode: 5000)")
    ap.add_argument("--max_rules", default="5", help="integer cap (paper: 5) or 'none' for no cap")
    ap.add_argument("--tau_merge", type=float, default=None, help="override the merge threshold")
    ap.add_argument("--min_support_for_merge", type=int, default=None,
                    help="Safe only; set to 1 so that merging can actually happen")
    ap.add_argument("--no_check", action="store_true", help="skip the (2x slower) passivity check")
    ap.add_argument("--outdir", default=None, help="default: results_gap, or results_gap_cap_<cap> for other caps")
    a = ap.parse_args()
    if a.agrawal_drift_function is not None:
        AGRAWAL_DRIFT_FUNCTION = a.agrawal_drift_function
    if a.rbf_speed is not None:
        RBF_SPEED = a.rbf_speed
    if not a.datasets:
        a.datasets = list(STREAMS) if a.group == "all" else GROUPS[a.group]
    cap = None if a.max_rules.lower() == "none" else int(a.max_rules)
    overrides = {k: v for k, v in (("tau_merge", a.tau_merge),
                                   ("min_support_for_merge", a.min_support_for_merge)) if v is not None}
    default_dir = "results_gap" if (cap == 5 and not overrides) else \
        f"results_gap_cap_{'none' if cap is None else cap}" + ("_merge" if overrides else "")
    out, summary = pathlib.Path(a.outdir or default_dir), []
    for name in a.datasets:
        print(f"\n=== {name} ===")
        if a.scenario:
            scenario_run(name, a.taus, a.n_max or 5000, out)
        else:
            summary += paper_run(name, a.models, a.n_max, out, cap, overrides, check=not a.no_check)
    if summary:
        pd.DataFrame(summary).to_csv(out / "gap_summary.csv", index=False)
    print(f"\nSaved to {out.resolve()}")