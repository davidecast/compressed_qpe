#!/bin/bash
# run every config listed in a queue file, one after the other
cd "$(dirname "$0")/.."
while read -r cfg; do
  [[ -z "$cfg" ]] && continue
  tag=$(basename "$cfg" .json); tag=${tag#cfg_}
  python3 scripts/scan.py "$cfg" --procs 2 >> "results/${tag}.log" 2>&1
done < "$1"
echo QUEUE_DONE >> results/queue.log
