"""Shard runner: one (arm, stream, rep) per process.

Usage:
    python run_merge_uncertainty.py ARM STREAM REP OUTDIR [N]

Writes that shard's per-sample log, merge log, pop log and merge geometry into
OUTDIR, and appends one row to OUTDIR/summary.csv. Appends are flushed per
shard so partial results are readable while the rest of the sweep runs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_uncertainty_lib as L  # noqa: E402


def main():
    arm, stream, rep, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
    n = int(sys.argv[5]) if len(sys.argv) > 5 else L.UNCERTAINTY_LENGTH
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{arm}__{stream}__rep{rep}"

    head, digest = L.verify_baseline()
    ns = L.load_harness()
    out = L.run_one(arm, stream, rep, ns, n=n)

    pd.DataFrame(out["rows"]).to_csv(outdir / f"log_{tag}.csv.gz", index=False)
    pd.DataFrame(out["merges"]).to_csv(outdir / f"merges_{tag}.csv", index=False)
    pd.DataFrame(out["pops"]).to_csv(outdir / f"pops_{tag}.csv", index=False)

    geom = out["geometry"]
    if geom:
        np.savez_compressed(
            outdir / f"geom_{tag}.npz",
            t=np.array([g["t"] for g in geom]),
            conflict=np.array([g["conflict"] for g in geom]),
            vetoed=np.array([g["vetoed"] for g in geom]),
            sup_surv=np.array([g["sup_surv"] for g in geom]),
            sup_abs=np.array([g["sup_abs"] for g in geom]),
            sigma_surv=np.array([g["sigma_surv"] for g in geom]),
            sigma_abs=np.array([g["sigma_abs"] for g in geom]),
            center_surv=np.stack([g["center_surv"] for g in geom]),
            center_abs=np.stack([g["center_abs"] for g in geom]),
            center_new=np.stack([g["center_new"] if g["center_new"] is not None
                                 else np.full_like(g["center_surv"], np.nan) for g in geom]),
        )

    cr = out["created"]
    np.savez_compressed(outdir / f"created_{tag}.npz",
                        t=cr["t"], sigma=cr["sigma"], center=cr["center"])

    s = dict(out["summary"], baseline_commit=head, baseline_sha256=digest, n_requested=n)
    summary_path = outdir / "summary.csv"
    new_file = not summary_path.exists()
    pd.DataFrame([s]).to_csv(summary_path, mode="a", header=new_file, index=False)

    print(f"DONE {tag} acc={s['accuracy']:.4f} rules={s['final_rules']} peak={s['peak_rules']} "
          f"merges={s['merges']} conflict={s['conflict_merges']} vetoed={s['vetoed']} "
          f"evict={s['cap_evictions']} {s['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
