#!/usr/bin/env bash
# Run the full trainlib verification suite and aggregate reports.
#
# Usage:
#   bash verify/run_all.sh            # full acceptance-grade run (~20-40 min on 8 CPU)
#   QUICK=1 bash verify/run_all.sh    # shorter smoke run
#
# Environment knobs:
#   PYTHON          python interpreter (default: .venv/bin/python, bootstraps via setup_env.sh)
#   EQ_STEPS        equivalence matrix steps (default 500)
#   RESUME_W1_TRIALS / RESUME_W4_TRIALS
#   PERF_ROUNDS     alternating S1/W4 rounds (default 3)
#   SOAK_STEPS      compressed memory-soak steps (default 4000)
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [ -z "${PYTHON:-}" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
  else
    echo "==> .venv not found; bootstrapping environment via scripts/setup_env.sh"
    bash "$ROOT/scripts/setup_env.sh"
    PYTHON="$ROOT/.venv/bin/python"
  fi
fi
echo "==> Using Python: $PYTHON"
"$PYTHON" -c "import torch, trainlib; print('torch', torch.__version__, 'trainlib', trainlib.__version__)"

mkdir -p verify/reports verify/runs
rm -f verify/reports/SUMMARY.md

if [ "${QUICK:-0}" = "1" ]; then
  EQ_STEPS="${EQ_STEPS:-30}"
  RESUME_W1_TRIALS="${RESUME_W1_TRIALS:-1}"
  RESUME_W4_TRIALS="${RESUME_W4_TRIALS:-0}"
  PERF_ROUNDS="${PERF_ROUNDS:-1}"
  PERF_MICRO="${PERF_MICRO:-128}"
  PERF_ACCUM="${PERF_ACCUM:-24}"
  PERF_STEPS="${PERF_STEPS:-12}"
  SOAK_STEPS="${SOAK_STEPS:-300}"
else
  EQ_STEPS="${EQ_STEPS:-500}"
  RESUME_W1_TRIALS="${RESUME_W1_TRIALS:-3}"
  RESUME_W4_TRIALS="${RESUME_W4_TRIALS:-1}"
  PERF_ROUNDS="${PERF_ROUNDS:-2}"
  # E4 uses matched threads_per_rank for S1 and every W4 rank.  The amortized
  # geometry (large micro + accumulation) keeps the once-per-step gloo
  # reduction small relative to compute; on a dedicated 8-core box the default
  # m=64/A=8 geometry also reaches ~4x.  Override via PERF_* env vars.
  PERF_MICRO="${PERF_MICRO:-128}"
  PERF_ACCUM="${PERF_ACCUM:-24}"
  PERF_STEPS="${PERF_STEPS:-30}"
  SOAK_STEPS="${SOAK_STEPS:-4000}"
fi

run_stage() {
  local name="$1"; shift
  echo
  echo "================================================================"
  echo "==> STAGE $name: $*"
  echo "================================================================"
  "$@"
  local rc=$?
  echo "==> STAGE $name exit code: $rc"
  echo "$rc" >> verify/reports/stage_exit_codes.txt
  return 0
}

: > verify/reports/stage_exit_codes.txt
run_stage E1-equivalence      "$PYTHON" verify/test_equivalence.py --steps "$EQ_STEPS"
run_stage E3-overflow         "$PYTHON" verify/test_overflow.py
run_stage E5-memory           "$PYTHON" verify/test_memory.py
run_stage E6-checkpoints      "$PYTHON" verify/test_checkpoints.py
run_stage E7-failure          "$PYTHON" verify/test_failure.py
run_stage E2-resume-bitwise   "$PYTHON" verify/test_resume_bitwise.py \
      --trials-w1 "$RESUME_W1_TRIALS" --trials-w4 "$RESUME_W4_TRIALS"
run_stage E2b-ckpt-write-kill "$PYTHON" verify/test_crash_during_checkpoint.py
run_stage E4-perf             "$PYTHON" verify/test_perf.py --rounds "$PERF_ROUNDS" \
      --steps "$PERF_STEPS" --micro "$PERF_MICRO" --accum "$PERF_ACCUM"
run_stage E8-soak             "$PYTHON" verify/test_soak.py --steps "$SOAK_STEPS"

echo
echo "================================================================"
echo "==> Aggregating reports"
echo "================================================================"
"$PYTHON" verify/summarize.py
SUMMARY_RC=$?
echo
echo "Stage exit codes (in order):"; cat verify/reports/stage_exit_codes.txt
echo "Summary exit: $SUMMARY_RC"
exit "$SUMMARY_RC"
