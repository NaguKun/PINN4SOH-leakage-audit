#!/bin/bash
# Wait for a Kaggle kernel to finish (network errors tolerated), then download its output (capped at 10 min).
#   bash kaggle/wait_dl.sh <kernel-slug> <output-dir>
slug=$1; dir=$2; K=${KAGGLE:-~/Library/Python/3.9/bin/kaggle}
for i in $(seq 1 600); do
  s=$($K kernels status natsukiseba/$slug 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*')
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 120
done
echo "$slug: $s"
mkdir -p "$dir"
$K kernels output natsukiseba/$slug -p "$dir" > "$dir/download.log" 2>&1 &
pid=$!
for j in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 10; done
kill $pid 2>/dev/null
ls -la "$dir" | tail -n +2
