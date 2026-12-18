"""Shrinkage step of Alg. 1: eigenvalue shrinkage (current) vs singular-value shrinkage.

    eig      : T~ = V max(D - tau, 0) V^H                      (current code)
    svd      : T~ = U max(S - tau, 0) W^H, t = sum(S~)        (Alg. 1 as printed in v1)
    svd_flip : T~ = U max(S - tau, 0) U^H, t = sum(S~)        (original code)

Everything else as in the paper runs (multistage, M = 100, real least squares, 3 stages).
Also a single-stage set (all samples at once, Alg. 3 initialization), closer to the
original protocol. Output: results/svd_test.pkl and a printed table.

    python scripts/svd_test.py --procs 2
"""
import argparse, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cqpe.systems import get_system, get_dt
from cqpe.multistage import run_multistage
from cqpe.pipeline import run_single, n_samples_paper

IVDST = dict(tau=1e-3, step=0.5, max_iter=600, tol=1e-6, rank_cap=20, t_mode="trace",
             balanced_init=True)
CASES = [("lih", N) for N in (512, 1448, 4096)] + [("h8", N) for N in (1024, 2896)]
SEEDS = range(5)
VARIANTS = ("eig", "svd", "svd_flip")


def job(args):
    system, N, seed, shrink, mode = args
    spec = get_system(system)
    dt = get_dt(system)
    rng = np.random.default_rng(seed)
    kw = dict(IVDST, shrink=shrink)
    t0 = time.time()
    s = len(spec.target_idx)
    if mode == "multistage":
        row = run_multistage(spec, dt, N, n_samples_paper(s, N), 100, rng, n_stages=3, growth=2.0, alloc="paper",
                             ivdst_kw=kw, refine_nls=True, stage_max_iter=200, with_crb=False)
    else:
        row = run_single(spec, dt, N, n_samples_paper(s, N), 100, rng, ivdst_kw=kw,
                         refine_nls=True, with_crb=False)
    row.update(system=system, N=N, seed=seed, shrink=shrink, mode=mode, wall=time.time() - t0)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    jobs = [(sy, N, sd, v, mode) for mode in ("multistage", "single") for (sy, N) in CASES
            for sd in SEEDS for v in VARIANTS]
    with Pool(a.procs) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    out = os.path.join(os.path.dirname(__file__), "..", "results", "svd_test.pkl")
    pickle.dump(rows, open(out, "wb"))
    for mode in ("multistage", "single"):
        print(f"\n== {mode}: successful runs (all targets < 10 mHa) / median error EE after LS [Ha] / median IVDST rank")
        print(f"{'case':12s}" + "".join(f"{v:>28s}" for v in VARIANTS))
        for sy, N in CASES:
            line = f"{sy + ' ' + str(N):12s}"
            for v in VARIANTS:
                rr = [r for r in rows if r["mode"] == mode and r["system"] == sy and r["N"] == N
                      and r["shrink"] == v]
                ok = [r for r in rr if r["nls_max_err"] < 1e-2]
                med = np.median([r["nls_avg_err_ee"] for r in ok]) if ok else np.nan
                rk = np.median([r["ivdst_rank"] for r in rr])
                line += f"{len(ok):>8d}/{len(rr)}  {med:9.2e}  r={rk:4.1f}"
            print(line)


if __name__ == "__main__":
    main()
