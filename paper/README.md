# Calculations of the revised paper (arXiv:2507.12438)

Everything needed to run the calculations of the revised manuscript, store their data, check
the data and make the figures and the table from it.

```
pip install numpy scipy pyscf matplotlib h5py pandas    # pandas only for Study.table()
bash paper/run_all.sh 4                                  # 4 = number of worker processes
```

`run_all.sh` (from any directory):

1. writes the scan configurations (`paper/configs/*.json`);
2. runs the scans (`scripts/scan.py`) and the single-figure calculations (`experiments.py`);
   every calculation is stored as soon as it finishes in `paper/data/<study>.h5`, with a CSV
   of the scalar results next to it (`<study>_runs.csv`), logs in `paper/data/logs/`;
3. checks the data (`check_data.py`, report in `paper/data/logs/check_data.log`);
4. makes the figures and the table (`make_figures.py` → `paper/figures/`), the plotted numbers
   (`paper/figures/data/<figure>.csv`) and the numbers quoted in the text
   (`paper/figures/summary.txt`).

The run can be interrupted and resumed: completed calculations are skipped. A study file is
never overwritten with different settings (the script stops); delete the file to redo a study.
Runtime of the reference run on 2 cores: about 3 h (LiH scans 20 min, H8 scans 42 min,
shots sweep 3 min, Figs. 2 and 5 2 min, Fig. 7 67 min, SI table 4 min, checks 8 min,
figures 1 min); the data take 42 MB. In Fig. 7, input states with s = 2 have only ~11
samples per stage and a few of their recoveries at N = 2048 need up to 7 min.

**Redoing the figures needs only the data files:** `python3 paper/make_figures.py`
(about a minute). Options: `--unresolved all|nearest|hide` (how signal lengths that do not
resolve the targeted eigenvalues are drawn, see below), `--metric avg_err_ee|avg_err`.

## Data format

One HDF5 file per study (format `cqpe-study`, version 1, see `cqpe/datastore.py`):

```
/                     attrs: study, description, created, command, code_hash (sha256 of the
                             .py files), versions (python, numpy, scipy, pyscf, h5py, platform),
                             config (JSON: every setting of the study)
/systems/<name>/      energies, weights (|<E_i|psi0>|^2 of every eigenstate), s2,
                      target_idx, target_energies, target_overlaps, singlet_idx;
                      attrs dt, definition (JSON: geometry, basis, targets, input-state recipe)
/runs/<run_id>/       one group per calculation (run_id = N01024_seed03, ndet0120_N00512_seed01, ...)
    attrs             scalars: N, seed, shots, m (samples), t_max, runtime, cf, wall time, IVDST
                      iterations and rank, errors (music_*, nls_* = real-amplitude least squares,
                      nlsc_* = complex-amplitude least squares), ...
    idx               sampled indices n (t_n = n dt)
    z                 measured samples (Hadamard test, M shots for Re and M for Im)
    x_rec             recovered signal of length N (last stage)
    *_est, *_err      estimated energies and errors per target (MUSIC, nls, nlsc; fft for the SI)
    stage_*           multistage record: stage lengths, samples, iterations, rank, estimates
    other arrays      curves of the figure (J(E), FFT spectrum, convergence history, ...)
```

Units: Hartree and atomic units. Reading the data in Python:

```python
from cqpe.datastore import Study
st = Study("paper/data/h8_multistage.h5")
st.config, st.meta["versions"]          # settings and software versions
df = st.table()                         # one row per calculation (pandas)
a = st.arrays("N01024_seed03")          # idx, z, x_rec, estimates, ...
sy = st.system("h8")                    # spectrum and input-state weights
```

Any HDF5 reader works as well (h5py, HDFView, MATLAB `h5read`, ...); the CSV files contain the
scalar columns for a quick look in a spreadsheet.

`check_data.py [--replay K] [--resimulate K]` checks every file: format, completeness
against the configuration, consistency of every run (indices, Hadamard-test grid of the
measured values for the stored M, T_max, runtime, errors recomputed from the stored
estimates); it regenerates the samples and the shot noise of K random runs per file from the
stored spectrum and seed (must be identical), and repeats the recovery of K random runs from
the stored samples (estimates must agree within 1e-7 Ha).

## Files

| file | what it does |
|---|---|
| `make_configs.py` | JSON configurations of the scans (systems, signal lengths, repetitions, shots, IVDST and multistage settings) |
| `run_all.sh` | runs everything |
| `experiments.py` | single-figure calculations: Fig. 2 (`convergence`), Fig. 5 (`music`), Fig. 7 (`initial_state`), SI FFT vs MUSIC (`fft_music`) |
| `check_data.py` | checks of the data files (see above) |
| `make_figures.py` | figures, SI table, plotted numbers, `summary.txt`, from the data files only |

| figure (revised manuscript) | figure file | data file(s) in `paper/data/` |
|---|---|---|
| Fig. 2 warm start | `convergence_warmstart.png` | `fig2_convergence.h5` |
| Fig. 3 LiH scaling | `error_EE_lih_plot_paper.png` | `lih_multistage.h5` |
| Fig. 4 H8 scaling | `error_h8_plot_paper.png` | `h8_multistage.h5` |
| Fig. 5 MUSIC resolution | `music_transition_plot_h8.png` | `fig5_music.h5` |
| Fig. 6 compression factor | `compressing_factor_plot_{lih,h8}.png` | `{lih,h8}_{multistage,single}.h5` |
| Fig. 7 initial state | `overlap_vs_dets_plot.png`, `overlap_vs_error_plot.png`, `samples_vs_determinants_plot.png` | `fig7_initial_state.h5` |
| SI FFT vs MUSIC + Table | `fft2music_comparison.png`, `si_fft_music_table.tex` | `si_fft_music.h5` |
| SI least squares | `si_ls_refinement.png` | `{lih,h8}_multistage.h5`, `lih_shots_M*.h5` |
| SI multistage | `si_multistage.png` | `{lih,h8}_{single,multistage}.h5` |

Copy `paper/figures/*.png` and `si_fft_music_table.tex` into the manuscript folder.

## Settings (for the Computational details section)

Systems (PySCF, STO-3G, RHF orbitals, exact diagonalization in the singlet sector):

* LiH, r = 1.66 A. Targets: GS, S1, S4, S5. Input state: for each target, the CISD root
  truncated to the determinants with |c| > 0.1, the four states summed with equal weights and
  normalized. Overlaps with the exact targets: 0.283, 0.179, 0.271, 0.260 (sum 0.994).
  Time step dt = 0.25 a.u.
* H8 chain, r_HH = 2 A. Targets: GS, S2, S4, S6. Input state: the 120 largest FCI
  determinants of each target, summed and normalized. Overlaps: 0.170, 0.131, 0.146, 0.116
  (sum 0.564; the paper quotes 0.55 for the same recipe, the difference comes from ties in the
  determinant ranking, now broken deterministically). dt = 0.5 a.u.
* H8, S4 only (Fig. 7): 5 to 800 largest FCI determinants of S4.

The time step is chosen so that |E dt| < pi for every populated eigenvalue (no aliasing, no
energy shift). T_max is the longest sampled time (at most (N - 1) dt).

Sampling and noise:

* Hadamard test with M = 100 shots per sample for Re z and M = 100 for Im z, binomial noise.
  The number of shots does **not** depend on N. Runtime = M sum_n t_n (Eq. 3).
* Samples: s log s log N_k uniformly drawn points per stage (s = 4 for LiH and H8; for Fig. 7,
  s = number of eigencomponents with weight >= 0.02 in the input state, at least 2); for the
  shortest signals this exceeds the number of available points and every point is sampled.
* Multistage: K = 3 stages, windows [0, T/4], [0, T/2], [0, T]; stage k samples only the
  newly opened interval and recovers with all samples so far; stage 1 is initialized with
  Alg. 3 (measured samples, zero elsewhere), stages 2-3 with Alg. 2 from the frequencies and
  least-squares amplitudes of the previous stage. Single-stage runs (SI) draw all the
  s log s log N samples at once over [0, T].
* Signal lengths (factor sqrt 2): LiH N = 45 ... 4096 (T_max = 11 ... 1020 a.u.),
  H8 N = 64 ... 8192 (T_max = 32 ... 4090 a.u.), 10 repetitions (seeds 0-9) per length;
  Fig. 5: N = 128, 256, 724, 2048; Fig. 7: N = 128 ... 2048, 3 seeds; SI table:
  N = 128 ... 4096, 5 seeds. The seed fixes both the sampled points and the shot noise.

Recovery and estimation:

* IVDST (Alg. 1): eigenvalue shrinkage tau = 1e-3, gradient step delta = 0.5 (constant), FISTA
  momentum, corner element t = Tr(T~), trace-balanced initial guess, rank cap 20, stopping
  threshold 1e-6 on the relative change of T, at most 600 iterations (200 for stages 2 and 3).
* MUSIC on the conjugate-extended recovered signal (2N - 1 points, square Hankel matrix),
  signal-space dimension s = 4, imaging function evaluated with an FFT on a grid oversampled
  32 times, local refinement of each of the s highest peaks.
* Least-squares refinement (Eq. 9): real amplitudes, variable projection, weights 1/sigma_n^2
  with sigma_n^2 estimated from the measured values, each frequency constrained within
  +- pi/T_max of the MUSIC estimate.

Statistics of the figures:

* A calculation is successful when every targeted eigenvalue is within 10 mHa (the s highest
  peaks are matched to the targets by minimum total error). A signal length is resolved from
  the smallest N for which this and every longer signal succeed in >= 80% of the repetitions
  (LiH: N >= 181, H8: N >= 724 in the reference run).
* Resolved lengths (filled symbols): mean and standard deviation over the successful
  repetitions, at the mean runtime (or T_max) of the group. Fits: y = a x^-b, least squares in
  log-log over all successful calculations at resolved lengths.
* Unresolved lengths (open symbols): median and interquartile range over all repetitions,
  same error definition (`--unresolved all`). When fewer peaks than targets are resolved, the
  remaining estimates are spurious peaks anywhere in the band |E| < pi/dt, so the matched
  errors are of the order of 1 Ha. `--unresolved nearest` compares each target with its
  closest estimate instead (the error is then set by the resolution), `--unresolved hide`
  omits these points.
* Error metric: average absolute error on the three excitation energies ("Error EE");
  `--metric avg_err` for the average error on the four energies.
* Fig. 7: error = distance between E(S4) and the closest of the s estimates; median and
  interquartile range over all signal lengths (N = 128 ... 2048) and seeds (27 calculations
  per point).

Classical cost: the multistage recovery of the longest signals (N = 4096 LiH, 8192 H8) takes
about 18 s (LiH, at most 21 s) and 42 s (H8, at most 51 s) on one core; the least-squares refinement takes a few milliseconds.
