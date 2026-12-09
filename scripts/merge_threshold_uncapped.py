"""Raise tau_merge on the uncapped stream, now that merging can actually fire.

Usage:
    python merge_threshold_uncapped.py REP OUT [TAU TAU ...]

    REP  replicate index (AgrawalDrift_gradual reseeds the stream per rep)
    OUT  file to write one RESULT line per tau to
    TAU  similarity thresholds, default 0.62 0.70 0.80 0.90

Same harness as forgetting_vs_rule_limit.py: notebook cells 0, 1, 9 and 13, the
20000-sample gradual Agrawal stream, prequential test-then-train, max_rules=None.
forget_counts stays at the 0.99 baseline and the merge guards stay at their
shipped defaults, so tau_merge is the only moving part. RESULT lines reuse the
forgetting sweep's field names so the two sets can be read side by side.
"""
import json
import sys
from pathlib import Path

import numpy as np

NB = Path(__file__).resolve().parents[1] / "notebooks" / "Drift_Analysis.ipynb"
WANT = [0, 1, 9, 13]
KEY = "AgrawalDrift_gradual"

cells = [c for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
ns = {}
for idx in WANT:
    src = "".join(cells[idx]["source"]).replace("%matplotlib inline", "")
    exec(compile(src, f"cell{idx}", "exec"), ns)

STREAMS = ns["STREAMS"]
load_stream = ns["load_stream"]
min_max_scale = ns["min_max_scale"]
Base = ns["DriftInstrumentedENF"]
N = ns["STREAM_LENGTHS"][KEY]


def run(tau, X, y, post_start):
    n = len(y)
    d, C = X.shape[1], int(y.max()) + 1
    m = Base(n_features=d, n_classes=C, max_rules=None, tau_merge=tau,
             forget_counts=0.99, random_state=0,
             **{k: v for k, v in ns["BASELINE_KWARGS"].items()
                if k not in ("max_rules", "tau_merge")})
    tail_start = n - 2000
    hit = np.zeros(n, dtype=bool)
    peak = 0
    for t in range(n):
        x = X[t]
        hit[t] = (0 if t == 0 else m._predict_one(x)) != y[t]
        m._update_one(x, int(y[t]))
        peak = max(peak, m.n_rules_)
    return dict(
        acc=1.0 - hit.mean(),
        acc_post=1.0 - hit[post_start:].mean(),
        acc_tail=1.0 - hit[tail_start:].mean(),
        rules=len(m.rules),
        peak=peak,
        created=m.n_create_events,
        merged=m.n_merge_events,
        sup_min=min((r.support for r in m.rules), default=0),
        sup_max=max((r.support for r in m.rules), default=0),
        sup_mean=float(np.mean([r.support for r in m.rules])) if m.rules else 0.0,
    )


def main():
    rep = int(sys.argv[1])
    out = Path(sys.argv[2])
    taus = [float(a) for a in sys.argv[3:]] or [0.62, 0.70, 0.80, 0.90]

    spec = STREAMS[KEY]
    X_raw, y, _ = load_stream(spec["build"](rep), N)
    X = min_max_scale(X_raw)
    post_start = int(spec["p"] + ns["HALF_SPAN"] * spec["w"])

    with out.open("w") as fh:
        for tau in taus:
            r = run(tau, X, y, post_start)
            fh.write(
                f"RESULT cap=None rep={rep} tau={tau:.3f} "
                f"acc={r['acc']:.4f} acc_post={r['acc_post']:.4f} acc_tail={r['acc_tail']:.4f} "
                f"rules={r['rules']} peak={r['peak']} created={r['created']} "
                f"merged={r['merged']} support={r['sup_min']}-{r['sup_max']} "
                f"sup_mean={r['sup_mean']:.1f}\n")
            fh.flush()
            print(f"  rep={rep} tau={tau:.3f} merged={r['merged']} rules={r['rules']} "
                  f"acc={r['acc']:.4f}", flush=True)
    print(f"done cap=None rep={rep} -> {out}")


if __name__ == "__main__":
    main()
