#!/bin/bash
# Runs every calculation of the paper, then makes the figures.  Usage (from anywhere):
#     bash paper/run_all.sh [NPROC]
# Data go to paper/data/*.h5 (one HDF5 file per study, raw data of every run; resumable:
# completed runs are skipped) with a CSV of the scalar results next to each file, logs to
# paper/data/logs/, figures to paper/figures/ (with the plotted numbers in
# paper/figures/data/). Figures can be redone from the data alone:
#     python3 paper/make_figures.py
# Estimated cost: ~6 CPU hours in total (largest single run ~1-7 min).
set -e
cd "$(dirname "$0")/.."
NPROC=${1:-4}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p paper/data/logs
python3 paper/make_configs.py > /dev/null
while read -r cfg; do
  [[ -z "$cfg" ]] && continue
  tag=$(basename "$cfg" .json)
  echo "== scan $tag"
  python3 scripts/scan.py "$cfg" --procs "$NPROC" > "paper/data/logs/${tag}.log" 2>&1
done < paper/configs/queue.txt
echo "== single-figure experiments"
python3 paper/experiments.py convergence music initial_state fft_music --procs "$NPROC" \
    > paper/data/logs/experiments.log 2>&1
echo "== checks"
python3 paper/check_data.py --replay 3 > paper/data/logs/check_data.log 2>&1 || echo "check_data reported problems: see paper/data/logs/check_data.log"
echo "== figures"
python3 paper/make_figures.py
