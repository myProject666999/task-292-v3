#!/usr/bin/env bash
# Fetch the CPU-only PyTorch wheel for the interpreter this task ships with
# (Python 3.14 / cp314 / manylinux x86_64) using parallel range requests,
# because the single-connection throughput from download-r2.pytorch.org is low.
#
# This script is idempotent: a complete wheel (sha256 verified) is reused.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WHEEL_DIR="$ROOT/.wheels"
PARTS="$WHEEL_DIR/parts"
WHEEL="$WHEEL_DIR/torch-2.9.1+cpu-cp314-cp314-manylinux_2_28_x86_64.whl"
URL="https://download-r2.pytorch.org/whl/cpu/torch-2.9.1%2Bcpu-cp314-cp314-manylinux_2_28_x86_64.whl"
EXPECT_SHA="88adf5157db5da1d54b1c9fe4a6c1d20ceef00e75d854e206a87dbf69e3037dc"
SIZE=184378318
N="${TORCH_FETCH_PARALLEL:-12}"

mkdir -p "$PARTS"

if [ -f "$WHEEL" ] && echo "$EXPECT_SHA  $WHEEL" | sha256sum -c --status 2>/dev/null; then
  echo "torch wheel already present and verified: $WHEEL"
  exit 0
fi

CHUNK=$(( (SIZE + N - 1) / N ))
echo "Fetching torch wheel in $N chunks of ~$CHUNK bytes ..."

fetch_part() {
  local i="$1"
  local start=$(( i * CHUNK ))
  local end=$(( start + CHUNK - 1 ))
  if [ "$end" -ge "$SIZE" ]; then end=$(( SIZE - 1 )); fi
  local want=$(( end - start + 1 ))
  local p="$PARTS/part-$i"
  for attempt in 1 2 3 4 5 6 7 8; do
    local have=0
    [ -f "$p" ] && have=$(stat -c%s "$p" 2>/dev/null || echo 0)
    if [ "$have" -eq "$want" ]; then
      echo "part $i complete ($want bytes)"
      return 0
    fi
    rm -f "$p"
    if curl -sS -L --fail --retry 3 --retry-all-errors \
         --connect-timeout 20 --max-time 600 \
         -r "${start}-${end}" -o "$p" "$URL"; then
      have=$(stat -c%s "$p" 2>/dev/null || echo 0)
      if [ "$have" -eq "$want" ]; then
        echo "part $i complete ($want bytes)"
        return 0
      fi
    fi
    echo "part $i attempt $attempt: got $have/$want bytes, retrying" >&2
    sleep 2
  done
  echo "part $i FAILED" >&2
  return 1
}

pids=()
for i in $(seq 0 $((N-1))); do
  fetch_part "$i" &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
if [ "$fail" -ne 0 ]; then
  echo "One or more chunks failed." >&2
  exit 1
fi

echo "Concatenating parts ..."
: > "$WHEEL"
for i in $(seq 0 $((N-1))); do
  cat "$PARTS/part-$i" >> "$WHEEL"
done
got_size=$(stat -c%s "$WHEEL")
if [ "$got_size" -ne "$SIZE" ]; then
  echo "Size mismatch: expected $SIZE got $got_size" >&2
  exit 1
fi
echo "$EXPECT_SHA  $WHEEL" | sha256sum -c
echo "OK: $WHEEL"
