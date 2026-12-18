# cqpe — compressed (off-the-grid) QPE with IVDST + MUSIC

Code for *Heisenberg limited multiple eigenvalue estimation via off-the-grid compressed
sensing* (Castaldo & Corni, [arXiv:2507.12438](https://arxiv.org/abs/2507.12438)).
Requires NumPy, SciPy, PySCF, h5py and matplotlib:

```bash
pip install numpy scipy pyscf matplotlib h5py
```

## Layout

```
cqpe/
  molecule.py    exact sector spectrum (PySCF FCI) + approximate multi-state input |psi0>
  systems.py     test systems (H4, LiH, H8) and their time steps
  signals.py     z(t) = sum_i w_i e^{-i E_i t}; Hadamard-test shot noise
  toeplitz.py    FFT Toeplitz products / Toeplitz projection
  ivdst.py       modified IVDST (Alg. 1); dense and FFT/Lanczos backends
  music.py       single-snapshot MUSIC with gridless peak refinement
  estimation.py  nonlinear least-squares refinement, Cramer-Rao bounds
  pipeline.py    sampling schedules, cost accounting, one full run
  multistage.py  progressive-length recovery with warm starts
  datastore.py   HDF5 storage of runs (raw samples, recovered signal, estimates)
scripts/
  scan.py        parameter scans from a JSON config (resumable, multiprocessing)
  run_queue.sh   run a list of scan configs
  experiments.py single-figure experiments (convergence, MUSIC resolution, initial state, ...)
  analyze.py, make_figures.py, summary_table.py   statistics, scaling fits, figures
  replay_nls.py  refit stored runs with NLS (regenerates samples from the seeds)
  benchmark.py, svd_test.py, make_figures_alg.py  timings and algorithmic checks
test.py          quick end-to-end example on LiH (IVDST -> MUSIC -> NLS, with plots)
data.zip         raw data of the paper calculations (see below)
```

## Quick start

```bash
python test.py                                   # single-stage run on LiH
python scripts/scan.py <config.json> --procs 2   # parameter scan
python scripts/experiments.py fig2_convergence   # one of the single-figure experiments
```

The results in the paper use the three-stage recovery (`cqpe.multistage.run_multistage`) and
the NLS refinement with real amplitudes.

## Data

`data.zip` unpacks to `data/` and contains every calculation of the paper: for each study an
HDF5 file (format in `cqpe/datastore.py`) with the raw samples and estimates of every run, a
CSV of the scalar results, and the run logs in `data/logs/`.

- `lih_single`, `lih_multistage`, `h8_single`, `h8_multistage` — scaling studies
- `lih_shots_M{30,100,300,1000,3000}` — shots per sample
- `fig2_convergence`, `fig5_music`, `fig7_initial_state`, `si_fft_music` — single-figure experiments

## Conventions

Sample `n` is the Hadamard test at `t_n = n dt`, with `M` shots each for Re and Im; total
runtime `T = M sum_n t_n`, `T_max = max_n t_n`. The time step `dt` is set per system in
`cqpe/systems.py` (0.25 a.u. for LiH, 0.5 a.u. otherwise) so that `|E dt| < pi`.
