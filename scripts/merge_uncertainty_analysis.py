"""Aggregation and scenario classification for the merge / local-uncertainty sweep.

Reads the shards written by run_merge_uncertainty.py. All cut-points used here
are fixed before the classification is applied, and are computed from the
reference arm only, so arms are compared on one uncertainty scale.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import merge_uncertainty_lib as L

RESULTS = L.ROOT / "notebooks" / "results_merge"

# Scenario cut-points. STALE_LAG is tied to the scan period because a rule can
# only go unmerged for as long as the scan interval lets it.
STALE_LAG = L.SCAN_EVERY // 2
DOM_RATIO = L.DOM_RATIO
WEAK_Q = L.WEAK_SUPPORT_Q

S1 = "S1_both_weak_drift"
S2 = "S2_dominant_absorbs_stale"
S3 = "S3_other_conflict"
SCENARIO_ORDER = [S1, S2, S3]


def _read_nonempty(path):
    """Shards with no events are written as empty files; skip them."""
    if path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    return df if len(df) else None


def load_summaries(root=RESULTS):
    files = sorted(Path(root).glob("*/summary.csv"))
    if not files:
        raise FileNotFoundError(
            f"no sweep output under {root}; run scripts/launch_merge_sweep.sh first")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_merges(root=RESULTS):
    frames = [df for df in (_read_nonempty(f) for f in sorted(Path(root).glob("*/merges_*.csv")))
              if df is not None]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_pops(root=RESULTS):
    frames = [df for df in (_read_nonempty(f) for f in sorted(Path(root).glob("*/pops_*.csv")))
              if df is not None]
    if not frames:
        return pd.DataFrame(columns=["t", "arm", "stream", "rep", "support", "sigma"])
    return pd.concat(frames, ignore_index=True)


def load_logs(root=RESULTS, arms=None, streams=None):
    frames = []
    for f in sorted(Path(root).glob("*/log_*.csv.gz")):
        parts = f.name[len("log_"):-len(".csv.gz")].split("__")
        arm, stream = parts[0], parts[1]
        if arms and arm not in arms:
            continue
        if streams and stream not in streams:
            continue
        frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def center_cols(df):
    return sorted([c for c in df.columns if c.startswith("c") and c[1:].isdigit()],
                  key=lambda c: int(c[1:]))


def classify_conflicts(merges):
    """Label every conflict merge with exactly one scenario, S1 before S2 before S3."""
    if merges.empty:
        return merges.assign(scenario=[], s1=False, s2=False)
    m = merges.copy()
    conflict = m.conflict.astype(bool) & ~m.vetoed.astype(bool)
    both_weak = m.weak_surv.astype(bool) & m.weak_abs.astype(bool)
    dominant = m.sup_ratio >= DOM_RATIO
    idle = m.stale_abs.fillna(0) >= STALE_LAG
    absorbed_weak = m.weak_abs.astype(bool)
    # S1: the two rules are both weak and the stream is inside the drift band.
    s1 = conflict & both_weak & m.in_band.astype(bool)
    # S2: one rule has overtaken the cloud and the other is idle or very weak.
    s2 = conflict & ~s1 & dominant & (idle | absorbed_weak)
    m["s1"], m["s2"] = s1, s2
    m["dominant"], m["idle"], m["both_weak"] = dominant, idle, both_weak
    m["scenario"] = np.where(~conflict, "",
                             np.where(s1, S1, np.where(s2, S2, S3)))
    m["is_conflict"] = conflict
    return m


def replacement_lag(created, center, sigma, t_pop, horizon=None):
    """Samples until a newly created rule reappears within one sigma of a popped center.

    Returns np.inf when the region is never recreated inside the run.
    """
    ct, cc = created["t"], created["center"]
    later = ct > t_pop
    if not later.any():
        return np.inf
    idx = np.flatnonzero(later)
    d = np.linalg.norm(cc[idx] - center, axis=1)
    hit = idx[d <= max(sigma, 1e-9)]
    if hit.size == 0:
        return np.inf
    return int(ct[hit[0]] - t_pop)


def pooled_cut_points(logs, ref_arm="baseline_dead", burn_in=L.BURN_IN):
    """STRONG / WEAK_MAX activation cut-points from the reference arm alone."""
    ref = logs[(logs.arm == ref_arm) & (logs.t >= burn_in)]
    if ref.empty:
        raise ValueError(f"no reference-arm rows for {ref_arm}")
    return dict(
        STRONG=float(ref.top2.quantile(L.STRONG_TOP2_Q)),
        WEAK_MAX=float(ref.top1.quantile(L.WEAK_TOP1_Q)),
        ref_arm=ref_arm, n_ref=len(ref),
    )


def assign_regimes(logs, cuts, burn_in=L.BURN_IN):
    """Apply one fixed set of cut-points to every arm."""
    df = logs.copy()
    strong, weak = cuts["STRONG"], cuts["WEAK_MAX"]
    one_rule = df.n_rules < 2
    weak_cov = df.top1 < weak
    same = (df.top2 >= strong) & (df.class1 == df.class2)
    cross = (df.top2 >= strong) & (df.class1 != df.class2)
    df["situation"] = np.select(
        [one_rule, weak_cov, same, cross],
        ["ONE_RULE", "WEAK_COVERAGE", "SAME_STRONG", "CROSS_STRONG"],
        default="MIXED_MODERATE")
    df.loc[df.t < burn_in, "situation"] = "BURN_IN"
    return df


def arm_table(summaries, by=("arm",)):
    """Mean over runs plus the replicate spread, so no single run carries a claim."""
    g = summaries.groupby(list(by))
    out = pd.DataFrame({
        "runs": g.rep.count(),
        "acc": g.accuracy.mean(),
        "acc_lo": g.accuracy.min(),
        "acc_hi": g.accuracy.max(),
        "acc_post": g.acc_post.mean(),
        "rules": g.final_rules.mean(),
        "peak": g.peak_rules.mean(),
        "created": g.created.mean(),
        "evict": g.cap_evictions.mean(),
        "merges": g.merges.mean(),
        "conflict": g.conflict_merges.mean(),
        "vetoed": g.vetoed.mean(),
        "sup_mean": g.sup_mean.mean(),
        "secs": g.seconds.mean(),
    })
    return out.round(4)


def paired_delta(summaries, arm_a, arm_b, field="accuracy", by=("stream", "rep")):
    """Per-run difference between two arms on matched (stream, rep) shards, in pp."""
    a = summaries[summaries.arm == arm_a].set_index(list(by))[field]
    b = summaries[summaries.arm == arm_b].set_index(list(by))[field]
    common = a.index.intersection(b.index)
    d = (b.loc[common] - a.loc[common]) * (100.0 if field.startswith("acc") else 1.0)
    return d
