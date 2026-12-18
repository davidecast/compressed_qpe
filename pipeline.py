"""End-to-end compressed QPE experiment: sample -> IVDST -> MUSIC (-> optional NLS)."""
import time
import numpy as np

from .signals import autocorrelation, hadamard_estimate
from .ivdst import ivdst
from .music import music_frequencies, match_errors
from .estimation import nls_refine, crb_frequencies, lstsq_amplitudes


# ------------------------------------------------------------------ sampling schedules
def n_samples_paper(s, N):
    """#samples = s log s log N (paper, Sec. II A)."""
    return int(np.ceil(s * np.log(s) * np.log(N)))


def sample_uniform(N, m, rng):
    return np.sort(rng.choice(N, size=min(m, N), replace=False))


def sample_gaussian(N, m, rng, width=0.5):
    """Half-Gaussian density p(n) ~ exp(-n^2 / (2 (width N)^2)) on n = 0..N-1."""
    n = np.arange(N)
    p = np.exp(-0.5 * (n / (width * N)) ** 2)
    return np.sort(rng.choice(N, size=min(m, N), replace=False, p=p / p.sum()))


def sample_indices(kind, N, m, rng, **kw):
    if kind == "uniform":
        return sample_uniform(N, m, rng)
    if kind == "gaussian":
        return sample_gaussian(N, m, rng, kw.get("width", 0.5))
    raise ValueError(kind)


# ------------------------------------------------------------------ experiment
def measure(spec, dt, idx, shots, rng):
    times = idx * dt
    z = autocorrelation(spec.energies, spec.weights, times)
    zh = hadamard_estimate(z, shots, rng) if shots is not None else z
    return zh, z


def _noise_sigma(zh, shots):
    if shots is None:
        return np.ones(zh.size), np.ones(zh.size)
    sr = np.sqrt(np.clip(1 - zh.real ** 2, 0.05, 1) / shots)
    si = np.sqrt(np.clip(1 - zh.imag ** 2, 0.05, 1) / shots)
    return sr, si


def recover_and_estimate(zh, idx, N, dt, s, ivdst_kw, refine_nls=True, shots=None,
                         music_window=None, nls_amplitudes="real"):
    t0 = time.time()
    res = ivdst(zh, idx, N, **ivdst_kw)
    t_ivdst = time.time() - t0
    t0 = time.time()
    est_music = music_frequencies(res.x, s, dt, window=music_window)
    t_music = time.time() - t0
    out = dict(res=res, est_music=est_music, t_ivdst=t_ivdst, t_music=t_music)
    if refine_nls:
        sr, si = _noise_sigma(zh, shots)
        sig = np.sqrt(0.5 * (sr ** 2 + si ** 2))
        om = nls_refine(zh, idx.astype(float), est_music * dt, sigma=sig,
                        max_shift=np.pi / N, amplitudes=nls_amplitudes)
        out["est_nls"] = om / dt
        if nls_amplitudes == "real":
            # complex-amplitude fit on the same data, kept for comparison only
            omc = nls_refine(zh, idx.astype(float), est_music * dt, sigma=sig,
                             max_shift=np.pi / N, amplitudes="complex")
            out["est_nlsc"] = omc / dt
    return out


def add_estimates(row, out, ref):
    """Store errors of every estimator present in `out` (MUSIC, NLS real, NLS complex)."""
    for key, name in (("est_music", "music"), ("est_nls", "nls"), ("est_nlsc", "nlsc")):
        if key in out:
            sm = summarize(out[key], ref)
            row.update({f"{name}_{k}": v for k, v in sm.items()})
            row[f"{name}_est"] = out[key]
    return row


def summarize(est, ref):
    err = match_errors(est, ref)
    ref = np.asarray(ref)
    ee_true = ref - ref.min()
    # excitation energies w.r.t. the estimate matched to the ground state
    from scipy.optimize import linear_sum_assignment
    C = np.abs(ref[:, None] - np.asarray(est)[None, :])
    r, c = linear_sum_assignment(C)
    est_m = np.full(ref.size, np.nan)
    est_m[r] = np.asarray(est)[c]
    ee_est = est_m - est_m[np.argmin(ref)]
    ee_err = np.abs(ee_est - ee_true)
    ee_err = ee_err[ref != ref.min()]
    avg_ee = float(np.nanmean(ee_err)) if np.any(np.isfinite(ee_err)) else float("nan")
    return dict(err=err, err_gs=err[np.argmin(ref)], avg_err=float(np.mean(err)),
                max_err=float(np.max(err)), avg_err_ee=avg_ee)


def cost(idx, dt, shots):
    t = idx * dt
    return dict(t_max=float(t.max()), runtime=float(shots * t.sum()), n_samples=int(idx.size))


def crb_for(spec, dt, idx, shots, amplitudes="complex"):
    tgt = spec.target_idx
    om = spec.energies[tgt] * dt
    amps = spec.weights[tgt].astype(complex)
    z = autocorrelation(spec.energies, spec.weights, idx * dt)
    sr = np.sqrt((1 - z.real ** 2) / shots)
    si = np.sqrt((1 - z.imag ** 2) / shots)
    return crb_frequencies(idx.astype(float), om, amps, sr, si, amplitudes=amplitudes) / dt


def n_dominant(spec, threshold):
    """Number of eigencomponents of the input state with weight >= threshold."""
    return int(max(len(spec.target_idx), np.sum(spec.weights >= threshold)))


def run_single(spec, dt, N, m, shots, rng, sampling="uniform", sampling_kw=None,
               ivdst_kw=None, refine_nls=True, idx=None, with_crb=True, s_music=None,
               return_data=False):
    """s_music: number of frequencies MUSIC (and NLS) extract; default = number of targets.
    With a poor input state, set it to the number of dominant components: the targets are
    then picked out of the s_music estimates by optimal matching."""
    sampling_kw = sampling_kw or {}
    ivdst_kw = dict(ivdst_kw or {})
    s = len(spec.target_idx) if s_music is None else int(s_music)
    if idx is None:
        idx = sample_indices(sampling, N, m, rng, **sampling_kw)
    zh, _ = measure(spec, dt, idx, shots, rng)
    out = recover_and_estimate(zh, idx, N, dt, s, ivdst_kw, refine_nls, shots)
    ref = spec.target_energies
    row = dict(N=N, m=int(idx.size), shots=shots, sampling=sampling, s_music=s, **cost(idx, dt, shots),
               cf=idx.size / N, ivdst_iter=out["res"].n_iter, ivdst_rank=out["res"].rank,
               t_ivdst=out["t_ivdst"], t_music=out["t_music"])
    add_estimates(row, out, ref)
    if with_crb:
        row["crb"] = crb_for(spec, dt, idx, shots)
    if return_data:
        return row, dict(idx=np.asarray(idx), z=zh, x_rec=out["res"].x)
    return row
