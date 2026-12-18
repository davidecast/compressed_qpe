"""Timing: original IVDST/MUSIC (jax/numba code from the old repository, copied to
ORIG_DIR) vs the new dense and FFT implementations. Run on an otherwise idle machine."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from cqpe.ivdst import ivdst
from cqpe.music import music_frequencies

ORIG_DIR = os.environ.get("ORIG_DIR", "/home/claude/audit")
out = {"ivdst": [], "music": []}


def problem(N, seed=0):
    rng = np.random.default_rng(seed)
    E = np.array([-2.18, -1.92, -1.82, -1.70]) * 0.5
    z = np.exp(-1j * np.outer(np.arange(N), E)) @ np.full(4, 0.25)
    z = z + 0.1 * (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)
    m = int(np.ceil(4 * np.log(4) * np.log(N)))
    idx = np.sort(rng.choice(N, m, replace=False))
    return z, idx


def per_iter(fn, iters):
    t0 = time.perf_counter(); fn(); return (time.perf_counter() - t0) / iters


have_orig = os.path.isdir(ORIG_DIR)
if have_orig:
    sys.path.insert(0, ORIG_DIR)
    import ivdst as orig_ivdst
    import music as orig_music

for N in [128, 256, 512, 1024, 2048, 4096]:
    z, idx = problem(N)
    row = dict(N=N)
    it = 20
    kw = dict(tau=1e-3, step=0.5, tol=0, rank_cap=20, variant="paper", t_mode="trace", balanced_init=True)
    if N <= 1024:
        ivdst(z[idx], idx, N, max_iter=2, backend="dense", **kw)
        row["dense"] = per_iter(lambda: ivdst(z[idx], idx, N, max_iter=it, backend="dense", **kw), it)
    ivdst(z[idx], idx, N, max_iter=2, backend="fft", **kw)
    row["fft"] = per_iter(lambda: ivdst(z[idx], idx, N, max_iter=it, backend="fft", **kw), it)
    # steady state (low rank reached): time iterations 300..320 of a warm run
    r = ivdst(z[idx], idx, N, max_iter=300, backend="fft", **kw)
    row["fft_late"] = per_iter(lambda: ivdst(z[idx], idx, N, max_iter=it, backend="fft", x0=r.x, **kw), it)
    if have_orig and N <= 1024:
        oi = 3 if N >= 1024 else 10
        orig_ivdst.run_ivdst_from_file(z, non_null_indices=idx, max_iterations=2, verbose=False,
                                       step_size=0.5, lam_threshold=1e-3)
        row["orig"] = per_iter(lambda: orig_ivdst.run_ivdst_from_file(
            z, non_null_indices=idx, max_iterations=oi, verbose=False, step_size=0.5,
            lam_threshold=1e-3), oi)
    print(row, flush=True)
    out["ivdst"].append(row)

for N in [256, 512, 1024, 2048, 4096]:
    z, idx = problem(N)
    row = dict(N=N)
    t0 = time.perf_counter(); music_frequencies(z, 4, 0.5); row["new"] = time.perf_counter() - t0
    if have_orig and N <= 512:
        y = np.concatenate([np.conj(z[::-1]), z[1:]])
        t0 = time.perf_counter(); orig_music.process_signal(y, N, 2.0, 4)
        row["orig"] = time.perf_counter() - t0
    print(row, flush=True)
    out["music"].append(row)

json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "benchmark.json"), "w"), indent=1)
