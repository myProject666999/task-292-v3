#!/usr/bin/env bash
# Literal long-run memory soak: run the BigMLP workload continuously for about
# 24 hours of training steps and analyse the RSS slope with the same code as
# verify/test_soak.py.  The step count is derived from a calibrated per-step
# time so the wall duration is ~24h on the target machine.
#
# Usage:
#   bash verify/run_soak_24h.sh                 # calibrate then ~24h run
#   STEP_SEC=0.10 SOAK_STEPS=864000 bash verify/run_soak_24h.sh
#
# The run writes verify/reports/soak.json and verify/reports/soak_rss_series.csv.
# It is intentionally NOT part of run_all.sh (too long for CI).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python3

STEP_SEC="${STEP_SEC:-}"
if [ -z "$STEP_SEC" ]; then
  echo "==> Calibrating median step time with a short 60-step run ..."
  "$PYTHON" verify/workload.py --scenario soak --steps 60 \
    --micro-batch-size 64 --accumulation-steps 1 --world-size 1 \
    --threads-per-rank 2 --checkpoint-every-steps 0 \
    --checkpoint-dir verify/runs/soak24/calib/ckpt --run-dir verify/runs/soak24/calib/run \
    --result-json verify/reports/soak24_calib.json >/dev/null 2>&1 || true
  STEP_SEC=$("$PYTHON" - <<'PY'
import json, statistics
try:
    r = json.load(open("verify/reports/soak24_calib.json"))
    print(r.get("step_time_median") or 0.15)
except Exception:
    print(0.15)
PY
)
  echo "==> calibrated median step time: ${STEP_SEC}s"
fi

# 24h = 86400s; leave margin for checkpoint/IO overhead (use 0.9 factor).
SOAK_STEPS="${SOAK_STEPS:-$(python3 -c "print(max(1000, int(86400*0.9/$STEP_SEC)))")}"
echo "==> Running $SOAK_STEPS steps (~24h at ${STEP_SEC}s/step)"
exec "$PYTHON" verify/test_soak.py --steps "$SOAK_STEPS" \
  --checkpoint-every 500 --gate-slope-mb-per-1k 1.0 --gate-growth-mb 512
