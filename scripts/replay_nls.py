"""Re-create the measured samples of every stored run from its seed (sampling and shot
noise do not depend on the recovery) and refit the frequencies with NLS using complex or
real amplitudes, starting from the stored MUSIC estimates. Also adds the real-amplitude CRB.
Check: the complex-amplitude refit reproduces the stored NLS estimates."""
import os, sys, json, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from multiprocessing import Pool
from cqpe.systems import get_system, get_dt
from cqpe.pipeline import sample_indices, measure, _noise_sigma, crb_for, n_dominant, summarize
from cqpe.estimation import nls_refine
from cqpe.multistage import stage_plan
from cqpe.pipeline import n_samples_paper
from scan import shots_rule, samples_rule

RES = os.path.join(os.path.dirname(__file__), "..", "results")
TAGS = ["weak_ss_const100", "weak_ms3_const100", "strong_ss_const100", "strong_ms3_const100",
        "weak_ss_paperShots", "strong_ss_paperShots", "weak_ss_log", "strong_ss_log",
        "weak_gauss05_const100", "strong_gauss05_const100", "weak_ms3_const100_m120",
        "strongnd2_ss_const100", "strongnd2_ms3_const100"] + \
       [f"weak_shots{M}_N1024" for M in (10, 30, 100, 300, 1000, 3000)]


def replay_samples(cfg, spec, N, seed):
    DT = get_dt(cfg["system"])
    s = len(spec.target_idx)
    if cfg.get("s_music"):
        s = n_dominant(spec, float(cfg["s_music"].split(":")[1]))
    M = shots_rule(cfg["shots"], s, N)
    m = samples_rule(cfg["samples"], s, N)
    rng = np.random.default_rng(seed)
    if cfg.get("multistage"):
        ms_cfg = cfg["multistage"]
        Ns, ms = stage_plan(N, m, ms_cfg["n_stages"], ms_cfg.get("growth", 2.0), ms_cfg.get("alloc", "equal"))
        if ms_cfg.get("alloc") == "paper":
            ms = [n_samples_paper(s, Nk) for Nk in Ns]
        idx_all = np.array([], dtype=int); z_all = np.array([], dtype=complex); lo = 0
        for Nk, mk in zip(Ns, ms):
            pool = np.setdiff1d(np.arange(lo, Nk), idx_all)
            new = np.sort(rng.choice(pool, size=min(mk, pool.size), replace=False))
            zh_new, _ = measure(spec, DT, new, M, rng)
            idx_all = np.concatenate([idx_all, new]); z_all = np.concatenate([z_all, zh_new])
            o = np.argsort(idx_all); idx_all, z_all = idx_all[o], z_all[o]
            lo = Nk
        return idx_all, z_all, M
    idx = sample_indices(cfg.get("sampling", "uniform"), N, m, rng, **cfg.get("sampling_kw", {}))
    zh, _ = measure(spec, DT, idx, M, rng)
    return idx, zh, M


def job(args):
    tag, k = args
    cfg = json.load(open(os.path.join(RES, f"cfg_{tag}.json")))
    row = pickle.load(open(os.path.join(RES, f"{tag}.pkl"), "rb"))[k]
    spec = get_system(cfg["system"], **cfg.get("system_overrides", {}))
    idx, zh, M = replay_samples(cfg, spec, row["N"], row["seed"])
    DT = get_dt(cfg["system"])
    assert idx.size == row["m"], (tag, k, idx.size, row["m"])
    sr, si = _noise_sigma(zh, M)
    sig = np.sqrt(0.5 * (sr ** 2 + si ** 2))
    om0 = np.asarray(row["music_est"]) * DT
    out = dict(tag=tag, N=row["N"], seed=row["seed"], runtime=row["runtime"], t_max=row["t_max"],
               shots=M, m=row["m"], music_err=row["music_err"], music_avg_err=row["music_avg_err"],
               music_max_err=row["music_max_err"], crb_c=np.asarray(row["crb"]),
               crb_r=crb_for(spec, DT, idx, M, amplitudes="real"))
    for amp in ("complex", "real"):
        est = nls_refine(zh, idx.astype(float), om0, sigma=sig, max_shift=np.pi / row["N"], amplitudes=amp) / DT
        sm = summarize(est, spec.target_energies)
        out[f"nls_{amp}_err"] = sm["err"]; out[f"nls_{amp}_avg_err"] = sm["avg_err"]; out[f"nls_{amp}_max_err"] = sm["max_err"]
        if amp == "complex" and "nls_est" in row:
            out["replay_check"] = float(np.max(np.abs(np.sort(est) - np.sort(row["nls_est"]))))
    return out


if __name__ == "__main__":
    jobs = []
    for tag in TAGS:
        rows = pickle.load(open(os.path.join(RES, f"{tag}.pkl"), "rb"))
        jobs += [(tag, k) for k in range(len(rows))]
    with Pool(2) as p:
        res = p.map(job, jobs, chunksize=8)
    pickle.dump(res, open(os.path.join(RES, "nls_replay.pkl"), "wb"))
    chk = np.array([r.get("replay_check", 0) for r in res])
    print(len(res), "runs; max |complex refit - stored NLS| =", chk.max(), "Ha; >1e-8:", int(np.sum(chk > 1e-8)))
