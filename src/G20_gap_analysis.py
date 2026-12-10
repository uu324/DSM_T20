"""
  1. gap_features / probe / class_agreement   per-sample gap, read-only (never edits a model)
  2. Welford / GapMonitor                     O(1)-memory running statistics (streaming requirement)
  3. compute_gaps / summarize_gaps / plot_gaps  prequential run + summary + figure, any dataset

Gap definitions (a1 >= a2 are the two largest rule activations, S = sum of all):
    raw  = a1 - a2
    norm = (a1 - a2) / S   = p1 - p2, the gap of the sum-normalised activations the models use
    rel  = (a1 - a2) / a1  #achei suficiente analizar apenas um tipo de normalização
"""
from __future__ import annotations

import itertools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

EPS = 1e-12

# ----------------------------------------------------------------------
# 1) calculate gap for each sample
# ----------------------------------------------------------------------
def gap_features(acts) -> dict:
    """Gap features for ONE sample. O(R log R), R <= 5-6 rules."""
    a = np.asarray(acts, dtype=float).ravel()
    n = int(a.size)
    nan = float("nan")
    if n == 0:
        return dict(n_rules=0, a1=nan, a2=nan, raw=nan, norm=nan, rel=nan,
                    valid=False, winner=-1, runner=-1)
    order = np.argsort(-a, kind="stable")
    w = int(order[0])
    a1 = float(a[w])
    if n == 1:                       # gap undefined with a single rule
        return dict(n_rules=1, a1=a1, a2=nan, raw=nan, norm=nan, rel=nan,
                    valid=False, winner=w, runner=-1)
    r = int(order[1])
    a2 = float(a[r])
    raw = a1 - a2
    return dict(n_rules=n, a1=a1, a2=a2, raw=raw,
                norm=raw / (float(a.sum()) + EPS),
                rel=raw / (a1 + EPS),
                valid=True, winner=w, runner=r)


def probe(model, x):
    """
    Read-only probe.
    Returns (gap_features dict, activations array).
    """
    acts, _ = model._compute_rule_activations_and_dists(np.asarray(x, float).ravel())
    return gap_features(acts), acts


# ----------------------------------------------------------------------
# 2) do the two competing rules vote for the same class? -> K
# ----------------------------------------------------------------------
def dominant_classes(model) -> np.ndarray:
    """Dominant class of each rule. PA: argmax of W rows; Safe: argmax of class_probs."""
    if getattr(model, "W", None) is not None:               # PA model
        return np.argmax(model.W[1:1 + model.n_rules_], axis=1)
    return np.array([int(np.argmax(r.class_probs())) for r in model.rules])


def class_agreement(model, winner: int, runner: int) -> float:
    """1.0 if top-2 rules share their dominant class, 0.0 if not, NaN if undefined."""
    if winner < 0 or runner < 0:
        return float("nan")
    dc = dominant_classes(model)
    if winner >= dc.size or runner >= dc.size:
        return float("nan")
    return float(dc[winner] == dc[runner])


# ----------------------------------------------------------------------
# 3) memory running statistics 
# ----------------------------------------------------------------------
class Welford:
    """Streaming mean / variance."""
    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, v: float):
        self.n += 1
        d = v - self.mean
        self.mean += d / self.n
        self.m2 += d * (v - self.mean)

    @property
    def var(self):
        return self.m2 / (self.n - 1) if self.n > 1 else float("nan")


class GapMonitor:
    """
    Running summaries of one gap variant:
      - Welford mean/var (all samples, correct only, wrong only)
      - EMA of the gap (fast drift tracking)
      - fixed-bin histogram with per-bin error counters
    """
    def __init__(self, n_bins: int = 20, hi: float = 1.0, ema_alpha: float = 0.01):
        self.n_bins, self.hi, self.alpha = n_bins, hi, ema_alpha
        self.all, self.ok, self.bad = Welford(), Welford(), Welford()
        self.ema = float("nan")
        self.count = np.zeros(n_bins, dtype=np.int64)
        self.errors = np.zeros(n_bins, dtype=np.int64)

    def update(self, gap: float, correct: bool):
        if not np.isfinite(gap):
            return
        self.all.update(gap)
        (self.ok if correct else self.bad).update(gap)
        self.ema = gap if not np.isfinite(self.ema) else (1 - self.alpha) * self.ema + self.alpha * gap
        b = min(int(gap / self.hi * self.n_bins), self.n_bins - 1)
        self.count[b] += 1
        self.errors[b] += int(not correct)

    def error_by_bin(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.errors / self.count


# ======================================================================
# 3) prequential run, summary, plots
# ======================================================================

class _OnlineMinMax:
    """Leak-free min-max scaling to [0,1]: uses only samples seen so far."""
    def __init__(self):
        self.lo = self.hi = None

    def __call__(self, x):
        if self.lo is None:
            self.lo, self.hi = x.copy(), x.copy()
        else:
            self.lo, self.hi = np.minimum(self.lo, x), np.maximum(self.hi, x)
        span = np.where(self.hi - self.lo > 1e-12, self.hi - self.lo, 1.0)
        return (x - self.lo) / span


def _iter_samples(data, target):
    """Yield (x as 1-D float array, raw label) from DataFrame, (X, y) arrays or a stream."""
    if isinstance(data, pd.DataFrame):
        if target is None:
            raise ValueError("DataFrame input needs target='column_name'")
        y = data[target].to_numpy()
        X = data.drop(columns=[target]).to_numpy(dtype=float)
        for xi, yi in zip(X, y):
            yield xi, yi
    elif isinstance(data, tuple) and len(data) == 2 and hasattr(data[0], "shape"):
        X, y = np.asarray(data[0], dtype=float), np.asarray(data[1])
        for xi, yi in zip(X, y):
            yield xi, yi
    else:                                         # stream of (x, y)
        for x, y in data:
            if isinstance(x, dict):
                x = [x[k] for k in sorted(x)]
            yield np.asarray(x, dtype=float).ravel(), y


def _infer_n_classes(data, target):
    if isinstance(data, pd.DataFrame):
        return int(data[target].nunique())
    if isinstance(data, tuple) and len(data) == 2 and hasattr(data[1], "shape"):
        return int(len(np.unique(data[1])))
    return None


def _build_model(model, d, n_classes, max_rules, model_kwargs):
    if not isinstance(model, str):
        return model(d, n_classes) if callable(model) and isinstance(model, type) else model
    from ENF_UnimNeuron_PA import EvolvingNeuroFuzzyUnimPA
    from ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
    kw = dict(max_rules=max_rules, random_state=0)
    kw.update(model_kwargs or {})
    if model.upper() == "PA":
        return EvolvingNeuroFuzzyUnimPA(d, n_classes, **kw)
    if model.upper() == "SAFE":
        return EvolvingNeuroFuzzyUnimSafe(d, n_classes, **kw)
    raise ValueError("model must be 'PA', 'Safe', or a model class/instance")


def _track_events(mdl):
    """Passive call-through wrappers that count rule creations and merges."""
    ev = {"create": 0, "merge": 0}
    if hasattr(mdl, "_create_rule"):
        orig_c = mdl._create_rule
        def _c(*a, **k):
            ev["create"] += 1
            return orig_c(*a, **k)
        mdl._create_rule = _c
    if hasattr(mdl, "_maybe_merge_last_rule"):
        orig_m = mdl._maybe_merge_last_rule
        def _m(*a, **k):
            n0 = len(mdl.rules)
            out = orig_m(*a, **k)
            ev["merge"] += int(len(mdl.rules) < n0)
            return out
        mdl._maybe_merge_last_rule = _m
    return ev


# ----------------------------------------------------------------------
# 1) COMPUTE
# ----------------------------------------------------------------------
def compute_gaps(data, model="PA", target=None, n_classes=None, n_max=None,
                 max_rules=5, normalize=True, model_kwargs=None,
                  check_passive=False) -> pd.DataFrame:
    """
    Run a prequential pass and return one row per sample.

    Parameters
    ----------
    data       DataFrame (+ target=), (X, y) arrays, or an iterable of (x, y).
    model      "PA", "Safe", or a model class (called as cls(n_features, n_classes)).
    n_classes  number of classes; inferred for DataFrame / arrays, REQUIRED for streams.
    n_max      use only the first n_max samples.
    max_rules  rule cap passed to the built-in models (paper: 5).
    normalize  online min-max to [0,1] (set False if your data is already scaled).
    check_passive  also run without the probe and assert predictions are identical.
    """
    if n_classes is None:
        n_classes = _infer_n_classes(data, target)
    if n_classes is None:
        raise ValueError("n_classes is required for streams")

    def one_pass(with_probe):
        label_map, scaler, mdl, rows = {}, _OnlineMinMax(), None, []
        samples = _iter_samples(data, target)
        if n_max:
            samples = itertools.islice(samples, int(n_max))
        for t, (x, y_raw) in enumerate(samples):
            if y_raw not in label_map:
                if len(label_map) >= n_classes:
                    raise ValueError(f"more than n_classes={n_classes} distinct labels")
                label_map[y_raw] = len(label_map)
            y = label_map[y_raw]
            if normalize:
                x = scaler(x)
            if mdl is None:
                mdl = _build_model(model, x.size, n_classes, max_rules, model_kwargs)
                ev = _track_events(mdl)
            c0, m0 = ev["create"], ev["merge"]
            ids_before = {id(r) for r in mdl.rules}

            rec = {}
            if with_probe:                                   # 1) read-only probe
                g, _ = probe(mdl, x)
                rec = dict(g)
                rec["kappa"] = class_agreement(mdl, g["winner"], g["runner"])
            y_hat = int(mdl.predict(x[None, :])[0])           # 2) predict
            mdl.partial_fit(x[None, :], np.array([y]))        # 3) learn

            ids_after = {id(r) for r in mdl.rules}
            rec.update(t=t, y=y, y_hat=y_hat, correct=int(y_hat == y),
                       created=int(bool(ids_after - ids_before)),
                       removed=int(bool(ids_before - ids_after)),
                       create_calls=ev["create"] - c0, merges=ev["merge"] - m0,
                       n_rules_after=len(mdl.rules))
            rows.append(rec)
        return pd.DataFrame(rows)

    df = one_pass(True)
    if check_passive:
        base = one_pass(False)
        assert (df.y_hat.values == base.y_hat.values).all(), \
            "probe changed predictions: the module is NOT passive"
    return df


# ----------------------------------------------------------------------
# 2) SUMMARISE
# ----------------------------------------------------------------------
def auroc(err, score) -> float:
    """P(a random wrong prediction has a higher score than a random correct one). 0.5 = chance.
    Use score = -gap: then a high value means 'small gap goes with error'."""
    from scipy.stats import rankdata
    err = np.asarray(err, bool); score = np.asarray(score, float)
    n1, n0 = int(err.sum()), int((~err).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[err].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarize_gaps(df: pd.DataFrame) -> dict:
    v = df[df.valid]
    out = dict(n=len(df), valid_frac=round(df.valid.mean(), 4),
               accuracy=round(df.correct.mean(), 4),
               rules_created=int(df.create_calls.sum()), rules_removed=int(df.removed.sum()),
               merges=int(df.merges.sum()), final_rules=int(df.n_rules_after.iloc[-1]),
               max_rules_seen=int(df.n_rules_after.max()),
               a1_mean=round(v.a1.mean(), 4))
    out["auroc_raw"] = round(auroc(v.correct == 0, -v.raw), 4)     
    out["auroc_norm"] = round(auroc(v.correct == 0, -v.norm), 4)
    for col in ("raw", "norm"):
        out[f"{col}_mean"] = round(v[col].mean(), 5)
        out[f"{col}_median"] = round(v[col].median(), 5)
        out[f"{col}_mean_correct"] = round(v[v.correct == 1][col].mean(), 5)
        out[f"{col}_mean_wrong"] = round(v[v.correct == 0][col].mean(), 5)
        out[f"{col}_frac_below_1e-3"] = round((v[col] < 1e-3).mean(), 4)
    return out


# ----------------------------------------------------------------------
# 3) PLOT
# ----------------------------------------------------------------------
def plot_gaps(df: pd.DataFrame, title: str = "", drift_at=None, window: int = 500,
              n_deciles: int = 10, path=None, show_creations: bool = True):

    import matplotlib
    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = df[df.valid]
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 8))

    for a, col, lab in ((ax[0, 0], "raw", "raw gap  a1 - a2"),
                        (ax[0, 1], "norm", "normalised gap  (a1 - a2) / sum(a)")):
        hi = max(float(v[col].quantile(0.995)), 1e-9)
        bins = np.linspace(0, hi, 40)
        a.hist(v[v.correct == 1][col], bins=bins, alpha=.55, density=True, label="correct")
        a.hist(v[v.correct == 0][col], bins=bins, alpha=.55, density=True, label="wrong")
        a.set_xlabel(lab); a.set_ylabel("density"); a.legend()
        a.set_title(f"{col} gap by outcome")

    a = ax[1, 0]
    mp = max(window // 5, 1)
    l1, = a.plot(df.t, df.raw.rolling(window, min_periods=mp).mean(), color="C0", label="raw")
    a.set_ylabel("raw gap", color="C0")
    a2 = a.twinx()
    l2, = a2.plot(df.t, df.norm.rolling(window, min_periods=mp).mean(), color="C1", label="normalised")
    a2.set_ylabel("normalised gap", color="C1")
    if drift_at is not None:
        for d in np.atleast_1d(drift_at):
            a.axvline(d, color="r", ls="--", lw=1)
    if show_creations:
        ev = df[df.created == 1].t
        a.plot(ev, np.full(len(ev), a.get_ylim()[0]), "|", color="k", alpha=.3, ms=8)
    a.set_xlabel("time step"); a.set_title(f"rolling mean (window {window}); ticks = rule created")
    a.legend(handles=[l1, l2], fontsize=8, loc="upper right")

    a = ax[1, 1]
    for col, lab in (("raw", "raw"), ("norm", "normalised")):
        q = pd.qcut(v[col].rank(method="first"), n_deciles, labels=False)
        er = (1 - v.correct).groupby(q).mean()
        a.plot(er.index + 1, er.values, "o-", label=lab)
    a.axhline(1 - v.correct.mean(), color="gray", ls=":", label="overall error")
    a.set_xlabel(f"gap bin (1 = smallest gap, {n_deciles} bins)"); a.set_ylabel("error rate")
    a.set_title("error rate by gap bin"); a.legend(fontsize=8)

    fig.suptitle(title or "Top-1/top-2 rule-activation gap")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig


# ======================================================================
# 4) drift periods and rule creation
# ======================================================================
def period_table(df: pd.DataFrame, edges) -> pd.DataFrame:
    """Error, gaps, a1, rules and gap-as-error-detector AUROC inside consecutive step ranges."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        w = df[(df.t >= lo) & (df.t < hi)]
        v = w[w.valid]
        if len(w) == 0:
            continue
        rows.append({"steps": f"{lo}-{hi}", "n": len(w), "error": 1 - w.correct.mean(),
                     "raw_gap": v.raw.mean(), "norm_gap": v.norm.mean(), "a1": v.a1.mean(),
                     "rules": w.n_rules_after.mean(), "creations": int(w.create_calls.sum()),
                     "auroc_gap": auroc(v.correct == 0, -v.norm) if len(v) > 50 else float("nan")})
    return pd.DataFrame(rows).set_index("steps")


def creation_analysis(df: pd.DataFrame, event_col: str = "created", prev_window: int = 20,
                      radius: int = 200) -> dict:
    """
      d_gap  = gap at the creation step minus the median gap of its controls   (same step: gap BEFORE the update)
      d_prev = mean gap of the prev_window steps before it minus the same for its controls
      d_a1   = a1 at the creation step minus the median a1 of its controls
    """
    from scipy.stats import binomtest
    d = df.copy()
    d["prev_gap"] = d.norm.shift(1).rolling(prev_window, min_periods=prev_window).mean()
    ev = d[(d[event_col] == 1) & d.valid & d.prev_gap.notna()]
    pool = d[(d[event_col] == 0) & d.valid & d.prev_gap.notna()]
    rec = []
    for _, e in ev.iterrows():
        c = pool[(abs(pool.t - e.t) <= radius) & (pool.n_rules == e.n_rules)]
        if len(c) >= 5:
            rec.append(dict(t=e.t, d_gap=e.norm - c.norm.median(), d_prev=e.prev_gap - c.prev_gap.median(),
                            d_a1=e.a1 - c.a1.median()))
    out = {"events": int(d[event_col].sum()), "events_used": len(rec),
           "median_event_step": float(ev.t.median()) if len(ev) else float("nan")}
    if len(rec) >= 8:
        r = pd.DataFrame(rec)
        for k in ("d_gap", "d_prev", "d_a1"):
            nz = r[k].abs() > 1e-12                      # exact ties carry no information: drop them
            below = int((r[k][nz] < 0).sum())
            out[f"{k}_median"] = float(f"{float(r[k].median()):.3g}")
            out[f"{k}_n_untied"] = int(nz.sum())
            if nz.sum() >= 8:
                out[f"{k}_share_below_controls"] = round(below / int(nz.sum()), 3)
                out[f"{k}_sign_test_p"] = round(float(binomtest(below, int(nz.sum()), 0.5).pvalue), 4)
    return out