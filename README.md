# cqpe — compressed (off-the-grid) QPE with IVDST + MUSIC

**Quick start** — one calculation on one system, with the settings of the paper:

```bash
python3 example.py                          # LiH, N = 1024, 100 shots per sample
python3 example.py --system h8 --N 2048 --shots 50 --seed 3
```

Clean rewrite of the code behind *Heisenberg limited multiple eigenvalue estimation via
off-the-grid compressed sensing* (Castaldo & Corni, arXiv:2507.12438). Only NumPy, SciPy,
PySCF and matplotlib are needed (no JAX / numba / PennyLane / Overlapper).

```
cqpe/
  molecule.py    exact sector spectrum (PySCF FCI) + approximate multi-state input |psi0>
  systems.py     test systems: H4 (rerun) and LiH / H8 (paper), with their time steps
  signals.py     z(t) = sum_i w_i e^{-i E_i t}; Hadamard-test shot noise (binomial)
  toeplitz.py    FFT Toeplitz products / Toeplitz projection of low-rank matrices
  ivdst.py       modified IVDST (Alg. 1), corrected; dense and FFT/Lanczos backends
  music.py       single-snapshot MUSIC: FFT imaging function, gridless peak refinement,
                 Hungarian matching to reference energies
  estimation.py  variable-projection NLS refinement (real or complex amplitudes), Cramer-Rao bounds
  pipeline.py    sampling schedules (uniform / half-Gaussian), cost accounting, one run
  multistage.py  progressive-length recovery with physically-informed warm starts
scripts/
  scan.py        parameter scans from a JSON config (resumable, multiprocessing)
  run_queue.sh   run a list of configs
  experiments.py Fig. 2 / 5 / 7 / 8 analogues, eigenvalue-gap study
  benchmark.py   timings vs the original implementation
  analyze.py     statistics, scaling fits, scaling figures
  make_figures.py all figures of the report
  replay_nls.py  regenerates the samples of every stored run from its seed and refits with NLS
  make_figures_alg.py figures of the algorithmic note (docs/cqpe_algorithms.pdf)
  summary_table.py scaling-exponent table of the report
tests/           unit tests (pytest)
results/         raw scan results (.pkl), configs (.json), logs
figures/         generated figures
```

Conventions: time step `dt = 0.5` a.u. (`E dt` stays inside (-pi, pi) for every populated
state); sample `n` is the Hadamard test at `t_n = n dt`, with `M` shots for Re and `M`
shots for Im; total runtime `T = M sum_n t_n` (paper Eq. 2), `T_max = max_n t_n`.

Quick start
```bash
pip install numpy scipy pyscf matplotlib pytest
python -m pytest -q tests
python scripts/scan.py results/cfg_weak_ss_const100.json --procs 2
python scripts/analyze.py weak_ss_const100
```

Recommended settings (used everywhere in the rerun): `tau=1e-3, step=0.5, max_iter=600,
tol=1e-6, rank_cap=20, variant="paper", t_mode="trace", balanced_init=True`, constant shots
per sample (M=100), `s log s log N` uniformly drawn samples, three-stage recovery
(`run_multistage(..., n_stages=3, alloc="paper", stage_max_iter=200)`) for N > 2000, and the
NLS refinement with real amplitudes (`nls_amplitudes="real"`, now the default; the stored scan
results used complex amplitudes, see `results/nls_replay.pkl` for the real-amplitude refits).

The algorithmic changes are documented in `docs/cqpe_algorithms.pdf` (LaTeX source alongside).

**Revised paper (LiH and H8, as in arXiv:2507.12438):** everything is in `paper/` — see
`paper/README.md`. One command reruns all calculations and regenerates every figure and the
SI table: `bash paper/run_all.sh <nproc>`. Every calculation is stored with its raw data in
`paper/data/*.h5` (format described in `cqpe/datastore.py`); `python3 paper/make_figures.py`
redoes the figures from these files alone and `python3 paper/check_data.py` checks them.

Reproducing the report (about 8 h on 2 cores)
```bash
scripts/run_queue.sh results/queue1.txt   # main scans: weak/strong x (1-stage, 3-stage, Gaussian, shot rules)
scripts/run_queue.sh results/queue2.txt   # low overlap, fixed samples, Fig. 9, shots at fixed N, tau
python3 scripts/experiments.py fig2_convergence fig5_music_short fig8_fft_vs_music fig8_table eigen_gap fig7_initial_state
scripts/run_queue.sh results/queue3.txt   # extends the main scans to 12 runs per N
ORIG_DIR=/path/to/old/repo python3 scripts/benchmark.py
python3 scripts/make_figures.py && python3 scripts/summary_table.py
```
Each scan resumes where it stopped (rows are keyed by (N, seed)). `results/*.pkl` hold one dict per
run (errors per target for MUSIC and NLS, CRB, cost, timings); `results/strongnd2s4_*` are the
low-overlap runs with s = 4, kept to document that failure mode.

See `AUDIT.md` for the bugs found in the previous code.
