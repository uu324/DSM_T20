"""Merge / local-uncertainty engine for the UnimNeuron Safe baseline.

Subclasses EvolvingNeuroFuzzyUnimSafe. The baseline's own merge path is left
intact but neutralised, and replaced by a periodic all-pairs similarity scan,
so merging has exactly one owner and every merge can be attributed. Nothing
here edits the baseline files; the pinned commit and source hash are asserted
before any run.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# The group repository keeps the untouched baseline under src/ instead of in a
# clone of the upstream repository.
BASELINE_DIR = next((c for c in (ROOT / "UnimNeuron-EvolvingNF", ROOT / "src")
                     if (c / "ENF_UnimNeuron_Safe.py").exists()), ROOT / "UnimNeuron-EvolvingNF")
NOTEBOOK = ROOT / "notebooks" / "Drift_Analysis.ipynb"
BASELINE_COMMIT_VERIFIED = False

EXPECTED_BASELINE_COMMIT = "46332f735edb0c327c000b9f531baef623a52271"
EXPECTED_SOURCE_SHA256 = "6fefb59646d5c1da1811ce630cfb5feb777d26727b92926f2ecb48361e68284e"

# Code cells of Drift_Analysis.ipynb defining the frozen configuration, the
# stream generators and the instrumented model. Same indices the existing
# scripts use, so streams and scaling are identical to the drift notebook.
HARNESS_CELLS = [0, 1, 9, 13]


def verify_baseline():
    """Fail loudly unless the baseline file is the pinned, unmodified source.

    The SHA-256 of the working file is always checked. Where the checkout also
    carries the upstream commit object, the file is compared against it too;
    BASELINE_COMMIT_VERIFIED records which of the two checks could run.
    """
    global BASELINE_COMMIT_VERIFIED
    src = (BASELINE_DIR / "ENF_UnimNeuron_Safe.py").read_bytes()
    digest = hashlib.sha256(src).hexdigest()
    if digest != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"baseline SHA-256 {digest} != pinned {EXPECTED_SOURCE_SHA256}")
    try:
        committed = subprocess.check_output(
            ["git", "-C", str(BASELINE_DIR), "show",
             f"{EXPECTED_BASELINE_COMMIT}:ENF_UnimNeuron_Safe.py"],
            stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        committed = None
    if committed is not None and src != committed:
        raise RuntimeError("working baseline differs from the pinned committed file")
    BASELINE_COMMIT_VERIFIED = committed is not None
    return EXPECTED_BASELINE_COMMIT, digest


def load_harness():
    """Exec the drift notebook's harness cells and return their namespace."""
    cells = [c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    ns = {}
    for idx in HARNESS_CELLS:
        src = "".join(cells[idx]["source"]).replace("%matplotlib inline", "")
        exec(compile(src, f"Drift_Analysis.ipynb#code{idx}", "exec"), ns)
    return ns


if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

from ENF_UnimNeuron_Safe import (  # noqa: E402
    EvolvingNeuroFuzzyUnimSafe,
    gaussian_membership,
    rule_similarity,
    unim_aggregate,
)

# ---------------------------------------------------------------------
# Cut-points, fixed before any run
# ---------------------------------------------------------------------
UNCERTAINTY_LENGTH = 12_000
UNCERTAINTY_REPS = 5
BURN_IN = 250
UNCERTAINTY_STREAMS = ["Agrawal_stationary", "AgrawalDrift_gradual", "AgrawalDrift_abrupt"]

SCAN_EVERY = 100          # samples between all-pairs merge scans
MIN_SUPPORT_SCAN = 10     # both rules must have aged this much to be mergeable
STALE_LAG = 500           # samples since a rule last absorbed a sample, before it counts as stale
DOM_RATIO = 10.0          # support ratio at which one rule counts as dominating the other
WEAK_SUPPORT_Q = 0.25     # support quantile below which a rule counts as weak
STRONG_TOP2_Q = 0.75      # pooled top2 quantile defining "strongly activated"
WEAK_TOP1_Q = 0.10        # pooled top1 quantile defining weak coverage


# ---------------------------------------------------------------------
# Vectorised reads of baseline internals
# ---------------------------------------------------------------------
def stack_rules(rules):
    return (np.stack([r.center for r in rules]),
            np.array([float(r.sigma) for r in rules]),
            np.stack([r.w for r in rules]),
            np.array([int(r.support) for r in rules]),
            np.stack([r.class_counts for r in rules]))


def activations(model, x, packed=None):
    """Vectorised form of _compute_rule_activations_and_dists for one sample."""
    if model.n_rules_ == 0:
        return np.zeros(0), np.zeros(0)
    if packed is None:
        C, s, W, _, _ = stack_rules(model.rules)
    else:
        C, s, W, _, _ = packed
    s_eff = np.maximum(s, 1e-6)[:, None]
    a = np.exp(-((x - C) ** 2) / (2.0 * s_eff ** 2))
    H = W * a + (1.0 - W) * model.e
    all_le = np.all(H <= model.e, axis=1)
    all_ge = np.all(H >= model.e, axis=1)
    acts = np.where(all_le & ~all_ge, H.min(axis=1),
                    np.where(all_ge & ~all_le, H.max(axis=1), H.mean(axis=1)))
    dists = np.max(np.abs(x - C), axis=1)
    return acts, dists


def similarity_matrix(model, packed=None):
    """Vectorised form of the baseline's scalar rule_similarity, all pairs."""
    if packed is None:
        C, s, _, _, _ = stack_rules(model.rules)
    else:
        C, s, _, _, _ = packed
    d2 = ((C[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    denom = s[:, None] ** 2 + s[None, :] ** 2 + 1e-6
    return np.exp(-d2 / denom)


def class_probs_all(CC):
    tot = CC.sum(axis=1, keepdims=True)
    return np.where(tot > 0, CC / np.maximum(tot, 1e-12), 1.0 / CC.shape[1])


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
class PeriodicMergeENF(EvolvingNeuroFuzzyUnimSafe):
    """Safe baseline with the dead merge path replaced by a periodic all-pairs scan.

    Prediction, activation, rule creation, adaptation and consequent updates are
    inherited unchanged. Two methods are overridden: _maybe_merge_last_rule is
    reduced to a counter so merging has one owner, and _create_rule records what
    the cap popped so replacement can be measured.
    """

    def __init__(self, *args, scan_every=SCAN_EVERY, min_support_scan=MIN_SUPPORT_SCAN,
                 tau_scan=0.90, conflict_policy="allow", merge_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.scan_every = int(scan_every)
        self.min_support_scan = int(min_support_scan)
        self.tau_scan = float(tau_scan)
        self.conflict_policy = conflict_policy
        self.merge_enabled = bool(merge_enabled)

        self.n_create_events = 0
        self.n_cap_evictions = 0
        self.n_baseline_merge_calls = 0
        self.n_scans = 0
        self.n_merges = 0
        self.n_conflict_merges = 0
        self.n_vetoed = 0
        self.merge_log = []
        self.merge_geometry = []      # full centers per merge event, for the cloud figures
        self.created_log = []         # (t, center, sigma) for every rule ever created
        self.popped = []              # (t, center, support, sigma) for every rule the cap destroyed

    def _maybe_merge_last_rule(self):
        self.n_baseline_merge_calls += 1

    def _create_rule(self, x, y, sigma):
        self.n_create_events += 1
        x = np.asarray(x, dtype=float).ravel()
        self.created_log.append((self.K, x.copy(), float(sigma)))
        before = [(id(r), r.center.copy(), int(r.support), float(r.sigma)) for r in self.rules]
        super()._create_rule(x, y, sigma)
        after_ids = {id(r) for r in self.rules}
        if len(self.rules) == len(before):
            self.n_cap_evictions += 1
            gone = [(c, s, sg) for rid, c, s, sg in before if rid not in after_ids]
            if gone:
                self.popped.append((self.K, gone[0][0], gone[0][1], gone[0][2]))
            else:
                self.popped.append((self.K, x.copy(), 1, float(sigma)))

    def _activation_of(self, rule, x):
        a = gaussian_membership(x, rule.center, rule.sigma)
        h = rule.w * a + (1.0 - rule.w) * self.e
        return unim_aggregate(h, e=self.e)

    def scan_and_merge(self, t, in_band, last_gain, weak_q, max_merges_per_scan=50):
        """Merge eligible pairs above tau_scan, strongest similarity first.

        The similarity matrix is recomputed after every merge, so a pair is never
        merged on a value that a previous merge in the same scan invalidated.
        Rules are handled by object identity because absorbing one shifts indices.
        """
        if not self.merge_enabled or self.n_rules_ < 2:
            return 0
        self.n_scans += 1
        scan_index = self.n_scans
        done = 0
        vetoed = set()
        while done < max_merges_per_scan and self.n_rules_ >= 2:
            S = similarity_matrix(self)
            sup = np.array([r.support for r in self.rules])
            eligible = sup >= self.min_support_scan
            S = np.where(eligible[:, None] & eligible[None, :], S, -1.0)
            if vetoed:
                ids = [id(r) for r in self.rules]
                for a, b in vetoed:
                    if a in ids and b in ids:
                        ia, ib = ids.index(a), ids.index(b)
                        S[ia, ib] = S[ib, ia] = -1.0
            iu = np.triu_indices(S.shape[0], k=1)
            vals = S[iu]
            if vals.size == 0 or float(vals.max()) < self.tau_scan:
                break
            k = int(np.argmax(vals))
            r_i, r_j = self.rules[int(iu[0][k])], self.rules[int(iu[1][k])]
            merged, _ = self._merge_pair(r_i, r_j, t, float(vals[k]), scan_index,
                                         in_band, last_gain, weak_q)
            if not merged:
                vetoed.add((id(r_i), id(r_j)))
                continue
            done += 1
        return done

    def _merge_pair(self, surv, abso, t, sim, scan_index, in_band, last_gain, weak_q):
        """Absorb `abso` into `surv`. The survivor is the higher-support rule.

        Returns (merged, absorbed_id). The swap means the caller cannot assume
        which of the two was consumed, so the identity is handed back.
        """
        if surv.support < abso.support:
            surv, abso = abso, surv

        p_s, p_a = surv.class_probs(), abso.class_probs()
        c_s, c_a = int(np.argmax(p_s)), int(np.argmax(p_a))
        m_s = float(np.sort(p_s)[-1] - np.sort(p_s)[-2])
        m_a = float(np.sort(p_a)[-1] - np.sort(p_a)[-2])
        s_surv, s_abs = int(surv.support), int(abso.support)
        sigma_surv, sigma_abs = float(surv.sigma), float(abso.sigma)
        center_surv = surv.center.copy()
        conflict = bool(c_s != c_a)

        row = dict(
            t=int(t), scan_index=int(scan_index), sim=sim,
            sup_surv=s_surv, sup_abs=s_abs,
            sup_ratio=float(max(s_surv, s_abs) / max(1, min(s_surv, s_abs))),
            sup_min_pair=int(min(s_surv, s_abs)),
            class_surv=c_s, class_abs=c_a, conflict=conflict,
            margin_surv=m_s, margin_abs=m_a,
            stale_surv=float(t - last_gain[id(surv)]) if id(surv) in last_gain else np.nan,
            stale_abs=float(t - last_gain[id(abso)]) if id(abso) in last_gain else np.nan,
            weak_surv=bool(s_surv <= weak_q), weak_abs=bool(s_abs <= weak_q),
            sigma_surv=sigma_surv, sigma_abs=sigma_abs, sigma_merged=np.nan,
            center_shift=np.nan, in_band=bool(in_band),
            act_surv=np.nan, act_abs=np.nan,
            class_before=np.nan, class_after=np.nan, flip=np.nan,
            margin_before=np.nan, margin_after=np.nan, margin_delta=np.nan,
            n_rules_before=self.n_rules_, n_rules_after=self.n_rules_,
            vetoed=False, arm="", stream="", rep=-1,
        )
        geom = dict(t=int(t), center_surv=surv.center.copy(), center_abs=abso.center.copy(),
                    sigma_surv=sigma_surv, sigma_abs=sigma_abs,
                    sup_surv=s_surv, sup_abs=s_abs, conflict=conflict)

        if conflict and self.conflict_policy == "veto":
            self.n_vetoed += 1
            row["vetoed"] = True
            self.merge_log.append(row)
            self.merge_geometry.append(dict(geom, center_new=None, vetoed=True))
            return False, None

        tot = s_surv + s_abs
        w_s, w_a = s_surv / float(tot), s_abs / float(tot)
        c_new = w_s * surv.center + w_a * abso.center
        sig_new = float(w_s * sigma_surv + w_a * sigma_abs)

        # probe the conflict at the point the merged rule will represent
        a_s = float(self._activation_of(surv, c_new))
        a_a = float(self._activation_of(abso, c_new))
        denom = a_s + a_a
        p_before = (a_s * p_s + a_a * p_a) / denom if denom > 0 else 0.5 * (p_s + p_a)
        c_before = int(np.argmax(p_before))
        m_before = float(np.sort(p_before)[-1] - np.sort(p_before)[-2])

        # the baseline's own blend algebra, applied to an arbitrary pair
        surv.center = c_new
        surv.sigma = sig_new
        surv.w = w_s * surv.w + w_a * abso.w
        surv.class_counts = surv.class_counts * w_s + abso.class_counts * w_a
        surv.support = tot
        idx = next(k for k, r in enumerate(self.rules) if r is abso)
        del self.rules[idx]

        p_after = surv.class_probs()
        c_after = int(np.argmax(p_after))
        m_after = float(np.sort(p_after)[-1] - np.sort(p_after)[-2])

        row.update(
            sigma_merged=sig_new,
            center_shift=float(np.linalg.norm(c_new - center_surv)),
            act_surv=a_s, act_abs=a_a,
            class_before=c_before, class_after=c_after, flip=bool(c_before != c_after),
            margin_before=m_before, margin_after=m_after, margin_delta=m_after - m_before,
            n_rules_after=self.n_rules_,
        )
        self.merge_log.append(row)
        self.merge_geometry.append(dict(geom, center_new=surv.center.copy(), vetoed=False))
        self.n_merges += 1
        self.n_conflict_merges += int(conflict)
        return True, id(abso)


def local_uncertainty(model, x, acts=None):
    """Top-two rule competition at x, read before the sample is trained on."""
    if acts is None:
        acts, _ = activations(model, x)
    n = model.n_rules_
    if n < 2:
        return dict(top1=float(acts[0]) if n == 1 else np.nan, top2=np.nan, gap=np.nan,
                    rule1=0 if n == 1 else -1, rule2=np.nan, class1=np.nan, class2=np.nan,
                    conflict=np.nan, rule_margin1=np.nan, rule_margin2=np.nan,
                    class_margin=np.nan, n_rules=n, stale2=np.nan, sup1=np.nan, sup2=np.nan)
    order = np.argsort(-acts, kind="stable")
    i1, i2 = int(order[0]), int(order[1])
    r1, r2 = model.rules[i1], model.rules[i2]
    p1, p2 = r1.class_probs(), r2.class_probs()
    srt1, srt2 = np.sort(p1), np.sort(p2)
    s = float(acts.sum())
    if s > 0:
        agg = (acts / s) @ class_probs_all(np.stack([r.class_counts for r in model.rules]))
        srt = np.sort(agg)
        class_margin = float(srt[-1] - srt[-2])
    else:
        class_margin = np.nan
    return dict(
        top1=float(acts[i1]), top2=float(acts[i2]), gap=float(acts[i1] - acts[i2]),
        rule1=i1, rule2=i2, class1=int(np.argmax(p1)), class2=int(np.argmax(p2)),
        conflict=bool(np.argmax(p1) != np.argmax(p2)),
        rule_margin1=float(srt1[-1] - srt1[-2]), rule_margin2=float(srt2[-1] - srt2[-2]),
        class_margin=class_margin, n_rules=n, stale2=np.nan,
        sup1=float(r1.support), sup2=float(r2.support),
    )


ARM_SPECS = {
    # The reconstructed supervisor config: unlimited rules, raised threshold,
    # shipped guards, and the baseline's own merge call site. Reference arm.
    "baseline_dead": dict(max_rules=None, tau_merge=0.90, merge_enabled=False),
    # Same threshold, but the scan is revived: isolates whether the dead call
    # site or the threshold itself is what stops merging.
    "scan_tau90": dict(max_rules=None, tau_merge=0.90, tau_scan=0.90),
    # Frozen threshold with the shipped support floor of 10.
    "scan_tau62_ms10": dict(max_rules=None, tau_merge=0.62, tau_scan=0.62,
                            min_support_scan=10),
    # Frozen threshold, support floor lifted so aged weak rules can merge.
    "scan_tau62_ms1": dict(max_rules=None, tau_merge=0.62, tau_scan=0.62,
                           min_support_scan=1),
    # Conflict-rich arm: low threshold so class-conflicting pairs actually meet.
    "scan_tau40_ms1": dict(max_rules=None, tau_merge=0.40, tau_scan=0.40,
                           min_support_scan=1),
    # Improvement candidate: same as scan_tau62_ms1 but class conflicts are refused.
    "scan_tau62_ms1_veto": dict(max_rules=None, tau_merge=0.62, tau_scan=0.62,
                                min_support_scan=1, conflict_policy="veto"),
    # The frozen cap: rules are popped by eviction, never merged.
    "cap5_evict": dict(max_rules=5, tau_merge=0.62, merge_enabled=False),
}
ARMS = list(ARM_SPECS)


def make_arm(arm, n_features, n_classes, base_kwargs, tau_scan=None,
             min_support_scan=None, conflict_policy=None):
    """One experimental arm. base_kwargs is the frozen dict; cap and tau come from the spec."""
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown arm {arm!r}; known arms: {ARMS}")
    spec = dict(ARM_SPECS[arm])
    if tau_scan is not None:
        spec["tau_scan"] = spec["tau_merge"] = float(tau_scan)
    if min_support_scan is not None:
        spec["min_support_scan"] = int(min_support_scan)
    if conflict_policy is not None:
        spec["conflict_policy"] = conflict_policy
    kw = {k: v for k, v in base_kwargs.items() if k not in ("max_rules", "tau_merge")}
    return PeriodicMergeENF(n_features=n_features, n_classes=n_classes,
                            random_state=0, **spec, **kw)


def run_one(arm, stream, rep, ns, n=UNCERTAINTY_LENGTH, **arm_overrides):
    """Prequential test-then-train for one (arm, stream, rep)."""
    spec = ns["STREAMS"][stream]
    X_raw, y, names = ns["load_stream"](spec["build"](rep), n)
    X = ns["min_max_scale"](X_raw)
    n = min(n, len(y))
    X, y = X[:n], np.asarray(y)[:n]
    d, C = X.shape[1], int(y.max()) + 1

    p, w = spec.get("p"), spec.get("w")
    if p is None:
        band_lo, band_hi = -1, -1
    else:
        band_lo = int(p - ns["HALF_SPAN"] * w)
        band_hi = int(p + ns["HALF_SPAN"] * w)

    model = make_arm(arm, d, C, ns["BASELINE_KWARGS"], **arm_overrides)
    t0 = time.time()
    rows, gained, hit, peak = [], {}, np.zeros(n, dtype=bool), 0

    for t in range(n):
        x = X[t]
        packed = stack_rules(model.rules) if model.n_rules_ else None
        acts, _ = activations(model, x, packed)
        y_hat = 0 if t == 0 else model._predict_one(x)
        hit[t] = bool(y_hat != y[t])

        u = local_uncertainty(model, x, acts)
        in_band = bool(band_lo <= t <= band_hi) if band_hi >= 0 else False
        if model.n_rules_ >= 2:
            i2 = int(np.argsort(-acts, kind="stable")[1])
            r2 = model.rules[i2]
            u["stale2"] = float(t - gained[id(r2)]) if id(r2) in gained else np.nan

        rows.append(dict(t=t, arm=arm, stream=stream, rep=rep, y=int(y[t]),
                         y_hat=int(y_hat), err=float(hit[t]), in_band=in_band, **u))

        sup_before = packed[3] if packed is not None else np.zeros(0, dtype=int)
        ids_before = [id(r) for r in model.rules]
        model._update_one(x, int(y[t]))
        peak = max(peak, model.n_rules_)

        # A support gain is the model's own "this rule absorbed the sample" event,
        # so staleness needs no activation threshold: the sigmas here are wide
        # enough that almost every rule clears any fixed activation floor.
        after = {id(r): r for r in model.rules}
        for rid, s0 in zip(ids_before, sup_before):
            r = after.get(rid)
            if r is not None and r.support > s0:
                gained[rid] = t
        before_set = set(ids_before)
        for rid in after:
            if rid not in before_set:
                gained[rid] = t

        sup = np.array([r.support for r in model.rules]) if model.n_rules_ else np.zeros(0)
        weak_q = float(np.quantile(sup, WEAK_SUPPORT_Q)) if sup.size >= 4 else -1.0

        if model.scan_every > 0 and (t + 1) % model.scan_every == 0:
            model.scan_and_merge(t, in_band, gained, weak_q)
            if len(gained) > 4 * max(model.n_rules_, 1):
                live = {id(r) for r in model.rules}
                for k in [k for k in gained if k not in live]:
                    del gained[k]

    post = band_hi + 1 if band_hi >= 0 else int(n * 0.75)
    tail = max(n - 2000, 0)
    sup_f = [r.support for r in model.rules]
    summary = dict(
        arm=arm, stream=stream, rep=rep, n=n, seconds=time.time() - t0,
        accuracy=float(1.0 - hit.mean()),
        acc_pre=float(1.0 - hit[:band_lo].mean()) if band_lo > 0 else np.nan,
        acc_band=float(1.0 - hit[band_lo:band_hi + 1].mean()) if band_hi >= 0 else np.nan,
        acc_post=float(1.0 - hit[post:].mean()),
        acc_tail=float(1.0 - hit[tail:].mean()),
        band_lo=band_lo, band_hi=band_hi,
        final_rules=model.n_rules_, peak_rules=peak,
        created=model.n_create_events, cap_evictions=model.n_cap_evictions,
        baseline_merge_calls=model.n_baseline_merge_calls,
        scans=model.n_scans, merges=model.n_merges,
        conflict_merges=model.n_conflict_merges, vetoed=model.n_vetoed,
        sup_mean=float(np.mean(sup_f)) if sup_f else 0.0,
        sup_min=int(min(sup_f, default=0)), sup_max=int(max(sup_f, default=0)),
        sigma_mean=float(np.mean([r.sigma for r in model.rules])) if model.rules else np.nan,
        max_rules=-1 if model.max_rules is None else int(model.max_rules),
        tau_scan=model.tau_scan, min_support_scan=model.min_support_scan,
        conflict_policy=model.conflict_policy, merge_enabled=int(model.merge_enabled),
    )
    merge_rows = [dict(r, arm=arm, stream=stream, rep=rep) for r in model.merge_log]
    pop_rows = [dict(t=int(tt), arm=arm, stream=stream, rep=rep, support=int(ss),
                     sigma=float(sg), **{f"c{k}": float(v) for k, v in enumerate(cc)})
                for tt, cc, ss, sg in model.popped]
    created = model.created_log
    created_arr = dict(
        t=np.array([c[0] for c in created], dtype=int),
        sigma=np.array([c[2] for c in created], dtype=float),
        center=np.stack([c[1] for c in created]) if created else np.zeros((0, d)),
    )
    return dict(rows=rows, merges=merge_rows, pops=pop_rows, summary=summary,
                geometry=model.merge_geometry, created=created_arr, model=model)
