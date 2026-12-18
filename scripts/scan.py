"""Generic parameter scan: every (N, seed) pair -> one compressed-QPE run.

Output: cfg["out"] ending in .h5 -> HDF5 study file (cqpe.datastore: raw samples, recovered
signal and estimates of every run, plus a CSV of the scalar results); otherwise a pickle
of result rows (legacy format of the H4 rerun)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, time, pickle, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from cqpe.systems import get_system, get_dt
from cqpe.pipeline import run_single, n_samples_paper
from cqpe import pipeline as pl


def shots_rule(rule, s, N):
    if rule.startswith("const"):
        return int(rule.split(":")[1])
    if rule.startswith("log"):            # c * log N
        return int(np.ceil(float(rule.split(":")[1]) * np.log(N)))
    if rule == "same_as_samples":         # #shots = #samples = s log s log N (paper Fig. 9)
        return n_samples_paper(s, N)
    if rule == "paper":                   # sqrt(s log s) * N log N   (Sec. II A of the paper)
        return int(np.ceil(np.sqrt(s * np.log(s)) * N * np.log(N)))
    raise ValueError(rule)


def samples_rule(rule, s, N):
    if rule == "paper":
        return n_samples_paper(s, N)
    if rule == "same_as_samples":
        return n_samples_paper(s, N)
    if rule.startswith("const"):
        return int(rule.split(":")[1])
    if rule.startswith("x"):              # multiple of paper rule
        return int(np.ceil(float(rule[1:]) * n_samples_paper(s, N)))
    raise ValueError(rule)


def job(args):
    cfg, N, seed = args
    spec = get_system(cfg["system"], **cfg.get("system_overrides", {}))
    DT = get_dt(cfg["system"])
    s = len(spec.target_idx)
    s_music = None
    if cfg.get("s_music"):                 # "auto:<w>" -> number of components with weight >= w
        from cqpe.pipeline import n_dominant
        s_music = n_dominant(spec, float(cfg["s_music"].split(":")[1]))
        s = s_music
    rng = np.random.default_rng(seed)
    M = shots_rule(cfg["shots"], s, N)
    m = samples_rule(cfg["samples"], s, N)
    ivkw = dict(cfg.get("ivdst", {}))
    if cfg.get("pii"):        # physically-informed init: guesses off by U(lo, hi) Ha, random sign
        lo, hi = cfg["pii"]
        grng = np.random.default_rng(10 ** 6 + seed)     # separate stream: same samples as zero-init runs
        g = spec.target_energies + grng.choice([-1, 1], s) * grng.uniform(lo, hi, s)
        ivkw.update(init="pii", guess_freqs=g * DT)
    t0 = time.time()
    h5 = cfg["out"].endswith(".h5")
    if cfg.get("multistage"):
        from cqpe.multistage import run_multistage
        res = run_multistage(spec, DT, N, m, M, rng, **cfg["multistage"],
                             ivdst_kw=ivkw, refine_nls=cfg.get("nls", True), s_music=s_music,
                             with_crb=cfg.get("crb", False), return_data=h5)
    else:
        res = run_single(spec, DT, N, m, M, rng, sampling=cfg.get("sampling", "uniform"),
                         sampling_kw=cfg.get("sampling_kw", {}), ivdst_kw=ivkw,
                         refine_nls=cfg.get("nls", True), s_music=s_music,
                         with_crb=cfg.get("crb", False), return_data=h5)
    row, data = res if h5 else (res, None)
    row.update(seed=seed, wall=time.time() - t0, tag=cfg["tag"], system=cfg["system"], dt=DT,
               samples_requested=m)
    if data is not None:
        data.pop("warm_kw", None)
    return row, data


def run_id(N, seed):
    return f"N{N:05d}_seed{seed:02d}"


def main_h5(cfg, procs):
    """HDF5 output (cqpe.datastore): raw data of every run, resumable."""
    from cqpe import datastore as ds
    from cqpe.systems import system_definition
    out = cfg["out"]
    ds.create_study(out, cfg["tag"], cfg.get("description", ""), cfg)
    spec = get_system(cfg["system"], **cfg.get("system_overrides", {}))
    ds.add_system(out, cfg["system"], spec, get_dt(cfg["system"]),
                  system_definition(cfg["system"], **cfg.get("system_overrides", {})))
    have = ds.done_runs(out)
    s0 = cfg.get("seed0", 0)
    jobs = [(cfg, N, seed) for N in cfg["N"] for seed in range(s0, s0 + cfg["repeats"])
            if run_id(N, seed) not in have]
    jobs.sort(key=lambda j: -j[1])
    print(f"{cfg['tag']}: {len(jobs)} jobs", flush=True)
    with Pool(procs) as pool:
        for k, (row, data) in enumerate(pool.imap_unordered(job, jobs)):
            scal, arr = ds.split_row(row)
            arr.update(data)
            ds.add_run(out, run_id(row["N"], row["seed"]), scal, arr)
            print(f"[{k+1}/{len(jobs)}] N={row['N']} seed={row['seed']} music_avg={row['music_avg_err']:.2e} "
                  f"nls_avg={row.get('nls_avg_err', np.nan):.2e} wall={row['wall']:.1f}s", flush=True)
    ds.export_csv(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    out = cfg["out"]
    if out.endswith(".h5"):
        main_h5(cfg, a.procs)
        sys.exit(0)
    done = []
    if os.path.exists(out):
        done = pickle.load(open(out, "rb"))
    have = {(r["N"], r["seed"]) for r in done}
    jobs = [(cfg, N, seed) for N in cfg["N"] for seed in range(cfg.get("seed0", 0), cfg.get("seed0", 0) + cfg["repeats"]) if (N, seed) not in have]
    jobs.sort(key=lambda j: -j[1])
    print(f"{cfg['tag']}: {len(jobs)} jobs", flush=True)
    with Pool(a.procs) as pool:
        for k, (row, _) in enumerate(pool.imap_unordered(job, jobs)):
            done.append(row)
            pickle.dump(done, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
            print(f"[{k+1}/{len(jobs)}] N={row['N']} seed={row['seed']} music_avg={row['music_avg_err']:.2e} "
                  f"nls_avg={row.get('nls_avg_err', np.nan):.2e} wall={row['wall']:.1f}s", flush=True)
