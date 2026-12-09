#!/usr/bin/env bash
# Launch the merge / local-uncertainty sweep: one detached process per arm,
# each running all (stream, rep) shards for that arm and writing its own
# results directory, so no two processes append to the same summary file.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python3}
OUT=$ROOT/notebooks/results_merge
N=${N:-12000}
mkdir -p "$OUT/logs"

for ARM in baseline_dead scan_tau90 scan_tau62_ms10 scan_tau62_ms1 scan_tau40_ms1 scan_tau62_ms1_veto cap5_evict; do
  SCRIPT="$OUT/logs/job_$ARM.sh"
  cat > "$SCRIPT" <<EOF
cd "$ROOT"
for STREAM in Agrawal_stationary AgrawalDrift_gradual AgrawalDrift_abrupt; do
  for REP in 0 1 2 3 4; do
    OMP_NUM_THREADS=1 $PY scripts/run_merge_uncertainty.py $ARM \$STREAM \$REP "$OUT/$ARM" $N
  done
done
echo "ARM_COMPLETE $ARM"
EOF
  chmod +x "$SCRIPT"
  nohup "$SCRIPT" > "$OUT/logs/$ARM.log" 2>&1 &
  echo "launched $ARM pid $!"
done
wait
echo "ALL_ARMS_COMPLETE"
