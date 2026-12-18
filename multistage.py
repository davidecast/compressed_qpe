"""Multistage (progressive-length) compressed QPE.

Stage k works on the signal length N_k = N / growth^(K-k) (k = 1..K).  New samples are
drawn uniformly in the newly opened window [N_{k-1}, N_k) (stage 1: [0, N_1)), the
IVDST of stage k uses every sample collected so far and is warm-started with the
physically informed initialization (Alg. 2) built from the stage k-1 frequency
estimates and their least-squares amplitudes, i.e. the previous model extrapolated to
the longer window.  The quantum cost is the same as a single-stage run that uses the
same sample set; the gain is in robustness/convergence of the classical recovery.
"""
import time
import numpy as np

from .pipeline import measure, recover_and_estimate, summarize, cost, crb_for, add_estimates
from .estimation import lstsq_amplitudes


def stage_plan(N, m, n_stages, growth=2.0, alloc="equal"):
    Ns = [int(round(N / growth ** (n_stages - k))) for k in range(1, n_stages + 1)]
    Ns[-1] = N
    if alloc == "equal":
        ms = [m // n_stages] * n_stages
        ms[-1] += m - sum(ms)
    elif alloc == "paper":      # every stage is a full CS problem: s log s log N_k new samples
        ms = [None] * n_stages     # filled in by run_multistage (needs s)
    elif alloc == "log":        # ~ s log s log N_k per stage, rescaled to total m
        w = np.log(np.array(Ns, float))
        ms = list(np.maximum(1, np.round(m * w / w.sum())).astype(int))
        ms[-1] += m - sum(ms)
    else:
        raise ValueError(alloc)
    return Ns, ms


def acquire_multistage(spec, dt, Ns, ms, shots, rng, window="new"):
    """Quantum part: stage k draws ms[k] new indices uniformly in [N_{k-1}, N_k) (all of
    [0, N_k) not yet sampled if window != "new") and measures them (Hadamard test)."""
    idx_all = np.array([], dtype=int)
    z_all = np.array([], dtype=complex)
    lo = 0
    for Nk, mk in zip(Ns, ms):
        left = lo if window == "new" else 0
        pool = np.setdiff1d(np.arange(left, Nk), idx_all)
        new = np.sort(rng.choice(pool, size=min(mk, pool.size), replace=False))
        zh_new, _ = measure(spec, dt, new, shots, rng)
        idx_all = np.concatenate([idx_all, new])
        z_all = np.concatenate([z_all, zh_new])
        order = np.argsort(idx_all)
        idx_all, z_all = idx_all[order], z_all[order]
        lo = Nk
    return idx_all, z_all


def recover_multistage(idx_all, z_all, Ns, dt, s, shots, ivdst_kw=None, refine_nls=True,
                       stage_max_iter=None):
    """Classical part of the multistage protocol, from measured data only.

    Stage k uses every sample with index < N_k (i.e. the samples of stages 1..k) and is
    warm-started (k > 1) from the frequencies and least-squares amplitudes of stage k-1.
    Returns the output of the last stage and the per-stage record."""
    ivdst_kw = dict(ivdst_kw or {})
    idx_all = np.asarray(idx_all, dtype=int)
    z_all = np.asarray(z_all, dtype=complex)
    order = np.argsort(idx_all)
    idx_all, z_all = idx_all[order], z_all[order]
    prev_est = None
    t_ivdst = t_music = 0.0
    rec = dict(stage_iter=[], stage_rank=[], stage_est_music=[], stage_est_nls=[])
    last_kw = None
    for Nk in Ns:
        sel = idx_all < Nk
        idx_k, z_k = idx_all[sel], z_all[sel]
        kw = dict(ivdst_kw)
        if prev_est is not None:
            om = prev_est * dt
            c = lstsq_amplitudes(z_k, idx_k.astype(float), om)
            kw.update(init="pii", guess_freqs=om, guess_weights=c)
            if stage_max_iter is not None:
                kw["max_iter"] = stage_max_iter
        last_kw = dict(kw)
        out = recover_and_estimate(z_k, idx_k, Nk, dt, s, kw, refine_nls=refine_nls, shots=shots)
        t_ivdst += out["t_ivdst"]
        t_music += out["t_music"]
        rec["stage_iter"].append(out["res"].n_iter)
        rec["stage_rank"].append(out["res"].rank)
        rec["stage_est_music"].append(out["est_music"])
        rec["stage_est_nls"].append(out.get("est_nls", out["est_music"]))
        prev_est = out["est_nls"] if refine_nls else out["est_music"]
    out["t_ivdst"], out["t_music"] = t_ivdst, t_music
    rec = {k: np.asarray(v) for k, v in rec.items()}
    return out, rec, last_kw


def run_multistage(spec, dt, N, m, shots, rng, n_stages=3, growth=2.0, alloc="equal",
                   window="new", ivdst_kw=None, refine_nls=True, stage_max_iter=None,
                   with_crb=True, s_music=None, return_data=False):
    """Sample and measure stage by stage (new samples only in the newly opened window),
    then recover with recover_multistage. The random stream is used only for the samples
    and the shot noise, in the order stage 1, 2, ..., K.

    return_data=True also returns the raw data: sampled indices `idx`, measured samples `z`,
    recovered signal of the last stage `x_rec`, per-stage record and the warm-start
    arguments of the last stage (`warm_kw`, used for Fig. 2)."""
    s = len(spec.target_idx) if s_music is None else int(s_music)
    Ns, ms = stage_plan(N, m, n_stages, growth, alloc)
    if alloc == "paper":
        from .pipeline import n_samples_paper
        ms = [n_samples_paper(s, Nk) for Nk in Ns]
    idx_all, z_all = acquire_multistage(spec, dt, Ns, ms, shots, rng, window)
    out, rec, last_kw = recover_multistage(idx_all, z_all, Ns, dt, s, shots, ivdst_kw,
                                           refine_nls, stage_max_iter)
    ref = spec.target_energies
    row = dict(N=N, m=int(idx_all.size), shots=shots, sampling=f"multistage{n_stages}", s_music=s,
               **cost(idx_all, dt, shots), cf=idx_all.size / N,
               ivdst_iter=int(rec["stage_iter"].sum()), ivdst_rank=out["res"].rank,
               t_ivdst=out["t_ivdst"], t_music=out["t_music"],
               stage_N=Ns, stage_m=[int(np.sum((idx_all >= a) & (idx_all < b)))
                                    for a, b in zip([0] + Ns[:-1], Ns)])
    add_estimates(row, out, ref)
    if with_crb:
        row["crb"] = crb_for(spec, dt, idx_all, shots)
    if return_data:
        data = dict(idx=idx_all, z=z_all, x_rec=out["res"].x, warm_kw=last_kw, **rec)
        return row, data
    return row
