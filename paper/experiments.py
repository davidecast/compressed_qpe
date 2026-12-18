"""Single-figure experiments of the paper (run from the repository root):

  convergence     Fig. 2  IVDST convergence at the last multistage stage: cold start (Alg. 3,
                          zero-filled samples) vs warm start from the previous stage (LiH)
  music           Fig. 5  MUSIC imaging function for four signal lengths (H8)
  initial_state   Fig. 7  H8, single target S4, input = S4 truncated to n determinants
  fft_music       SI Fig. + Table: FFT vs MUSIC vs MUSIC + least squares on the recovered H8 signal

usage:  python paper/experiments.py convergence music initial_state fft_music [--procs 2]

Every calculation is stored in paper/data/<study>.h5 (format: cqpe/datastore.py) with its
raw data (sampled indices, measured samples, recovered signal) and the curves plotted in
the figures; completed runs are skipped when a study is restarted.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, argparse
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import numpy as np
from multiprocessing import Pool
from cqpe.systems import get_system, get_dt, system_definition
from cqpe.pipeline import n_samples_paper, n_dominant, _noise_sigma
from cqpe.multistage import run_multistage
from cqpe.ivdst import ivdst
from cqpe.music import music_frequencies, conj_extend, match_errors
from cqpe.estimation import nls_refine, final_amplitudes, most_intense
from cqpe import datastore as ds

DATA = os.path.join(ROOT, "paper", "data")
IVDST = dict(tau=1e-3, step=0.5, max_iter=600, tol=1e-6, rank_cap=20, backend="auto",
             variant="paper", t_mode="trace", balanced_init=True)     # = cqpe.ivdst defaults
MULTI = dict(n_stages=3, growth=2.0, alloc="paper", stage_max_iter=200)
SHOTS = 50


def _path(study):
    return os.path.join(DATA, f"{study}.h5")


def _open(study, description, config, systems):
    """Create (or reopen) the study file and store the systems it uses."""
    path = _path(study)
    config = dict(config, ivdst=IVDST, multistage=MULTI, shots=SHOTS)
    ds.create_study(path, study, description, config)
    for name, overrides in systems:
        full = name if not overrides else name + "_" + "_".join(f"{k}{v}" for k, v in overrides.items())
        ds.add_system(path, full, get_system(name, **overrides), get_dt(name),
                      system_definition(name, **overrides))
    return path


def _store(path, run_id, row, data=None, extra=None):
    scal, arr = ds.split_row(row)
    if data:
        arr.update({k: v for k, v in data.items() if k != "warm_kw"})
    if extra:
        arr.update(extra)
    ds.add_run(path, run_id, scal, arr)


def _final_estimates(x, z, idx, N, dt, s, shots):
    est_m = music_frequencies(x, s, dt)
    sr, si = _noise_sigma(z, shots)
    sig = np.sqrt(0.5 * (sr ** 2 + si ** 2))
    est_r = nls_refine(z, idx.astype(float), est_m * dt, sigma=sig, max_shift=np.pi / N,
                       amplitudes="real") / dt
    return est_m, est_r


# ------------------------------------------------------------------------- Fig. 2
def convergence(system="lih", N=2048, seed=0, iters=(5, 10, 25, 50, 100, 200, 400, 600)):
    path = _open("fig2_convergence",
                 "Fig. 2: last stage of a multistage run recovered from the same samples with the "
                 "cold start (Alg. 3) and the warm start from stage 2; convergence history and "
                 "errors after K iterations (IVDST stopped at K, tol = 0)",
                 dict(system=system, N=N, seed=seed, iters=list(iters)), [(system, {})])
    if len(ds.done_runs(path)) == 3:
        return
    spec, dt = get_system(system), get_dt(system)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    row, data = run_multistage(spec, dt, N, n_samples_paper(4, N), SHOTS, rng, **MULTI,
                               ivdst_kw=IVDST, with_crb=False, return_data=True)
    row.update(system=system, seed=seed, dt=dt, wall=time.time() - t0)
    warm_kw = data["warm_kw"]
    _store(path, "multistage_run", row, data,
           dict(warm_guess_freqs=np.asarray(warm_kw["guess_freqs"]) / dt,
                warm_guess_weights=np.asarray(warm_kw["guess_weights"])))
    idx, z = data["idx"], data["z"]
    base = {k: v for k, v in warm_kw.items()
            if k not in ("init", "guess_freqs", "guess_weights", "max_iter", "tol")}
    for lab, kw in (("cold", dict(init="zero")),
                    ("warm", dict(init="pii", guess_freqs=warm_kw["guess_freqs"],
                                  guess_weights=warm_kw["guess_weights"]))):
        r = ivdst(z, idx, N, **base, **kw, max_iter=max(iters), tol=0, record=True)
        err_m, err_r, rank = [], [], []
        for K in iters:
            rK = ivdst(z, idx, N, **base, **kw, max_iter=K, tol=0)
            em, er = _final_estimates(rK.x, z, idx, N, dt, 4, SHOTS)
            err_m.append(np.mean(match_errors(em, spec.target_energies)))
            err_r.append(np.mean(match_errors(er, spec.target_energies)))
            rank.append(rK.rank)
        _store(path, lab, dict(system=system, N=N, seed=seed, init=kw["init"], dt=dt,
                               metric="mean |error| over the 4 eigenvalues (Ha)"), None,
               dict(conv=[h["conv"] for h in r.history], rank_history=[h["rank"] for h in r.history],
                    K=np.asarray(iters), err_music_K=err_m, err_nls_K=err_r, rank_K=rank))


# ------------------------------------------------------------------------- Fig. 5
def music(system="h8", Ns=(128, 256, 724, 2048), seed=0, window=(-3.85, -3.68)):
    path = _open("fig5_music", "Fig. 5: MUSIC imaging function J(E) of signals of different "
                 "length recovered with the multistage strategy (seed 0); J stored on the plotted window",
                 dict(system=system, N=list(Ns), seed=seed, window=list(window)), [(system, {})])
    done = ds.done_runs(path)
    spec, dt = get_system(system), get_dt(system)
    for N in Ns:
        rid = f"N{N:05d}_seed{seed:02d}"
        if rid in done:
            continue
        rng = np.random.default_rng(seed)
        t0 = time.time()
        row, data = run_multistage(spec, dt, N, n_samples_paper(4, N), SHOTS, rng, **MULTI,
                                   ivdst_kw=IVDST, with_crb=False, return_data=True)
        _, (E, J, sv) = music_frequencies(data["x_rec"], 4, dt, return_spectrum=True)
        sel = (E > window[0]) & (E < window[1])
        row.update(system=system, seed=seed, dt=dt, wall=time.time() - t0)
        _store(path, rid, row, data, dict(E=E[sel], J=J[sel], svals=sv[:12]))


# ------------------------------------------------------------------------- Fig. 7
def _init_job(args):
    ndet, N, seed, wmin = args
    spec, dt = get_system("h8_s4", ndet=ndet), get_dt("h8_s4")
    s = n_dominant(spec, wmin)            # dominant components (weight >= wmin), >= 1
    s_eff = max(s, 2)                     # s log s log N needs s >= 2
    rng = np.random.default_rng(seed)
    t0 = time.time()
    row, data = run_multistage(spec, dt, N, n_samples_paper(s_eff, N), SHOTS, rng, **MULTI,
                               ivdst_kw=IVDST, with_crb=False, s_music=s_eff, return_data=True)
    e = spec.target_energies[0]
    est_m, est_r = np.asarray(row["music_est"]), np.asarray(row["nls_est"])
    # target peak = most intense peak: largest amplitude of the final least-squares fit
    amp = final_amplitudes(data["z"], data["idx"] * dt, est_r, SHOTS)
    data["nls_amp"] = amp
    row.update(system=f"h8_s4_ndet{ndet}", ndet=ndet, seed=seed, dt=dt, s=s_eff,
               overlap=float(spec.target_overlaps[0]),
               fidelity=float(spec.info["state_fidelities"][0]),
               err_nls_intense=float(abs(most_intense(est_r, amp) - e)),
               err_music=float(np.min(np.abs(est_m - e))), err_nls=float(np.min(np.abs(est_r - e))),
               err_definition="err_nls_intense: |E_S4 - most intense of the s estimates| (Ha), used in "
                              "Fig. 7; err_nls, err_music: |E_S4 - closest of the s estimates| (Ha)",
               wall=time.time() - t0)
    return f"ndet{ndet:04d}_N{N:05d}_seed{seed:02d}", row, data


def initial_state(ndets=(5, 10, 20, 40, 60, 80, 120, 160, 200, 300, 400, 600, 800),
                  Ns=(128, 181, 256, 362, 512, 724, 1024, 1448, 2048), seeds=(0, 1, 2),
                  wmin=0.02, procs=2):
    path = _open("fig7_initial_state",
                 "Fig. 7: H8, target S4, input state = S4 truncated to its ndet largest FCI "
                 "determinants; s = number of components with weight >= wmin (at least 2); multistage",
                 dict(system="h8_s4", ndet=list(ndets), N=list(Ns), seeds=list(seeds), wmin=wmin),
                 [("h8_s4", dict(ndet=nd)) for nd in ndets])
    done = ds.done_runs(path)
    jobs = [(nd, N, sd, wmin) for nd in ndets for N in Ns for sd in seeds
            if f"ndet{nd:04d}_N{N:05d}_seed{sd:02d}" not in done]
    jobs.sort(key=lambda j: -j[1])
    print(f"initial_state: {len(jobs)} jobs", flush=True)
    with Pool(procs) as p:
        for k, (rid, row, data) in enumerate(p.imap_unordered(_init_job, jobs)):
            _store(path, rid, row, data)
            print(f"  [{k + 1}/{len(jobs)}] {rid} err={row['err_nls']:.1e} wall={row['wall']:.0f}s", flush=True)


# ------------------------------------------------------------------------- SI: FFT vs MUSIC
def _fft_peaks(x, dt, s, window):
    y = conj_extend(x)
    P = 1 << 22
    F = np.abs(np.fft.fft(y, P)) / y.size
    Ef = -2 * np.pi * np.fft.fftfreq(P) / dt          # y_n ~ e^{-i E dt n} peaks at w = -E dt
    sel = (Ef > window[0]) & (Ef < window[1])
    Es, Fs = Ef[sel], F[sel]
    o = np.argsort(Es); Es, Fs = Es[o], Fs[o]
    pk = np.where((Fs[1:-1] > Fs[:-2]) & (Fs[1:-1] >= Fs[2:]))[0] + 1
    pk = pk[np.argsort(-Fs[pk])][:s]
    return np.sort(Es[pk]), (Es, Fs)


def _fft_job(args):
    system, N, seed, window = args
    spec, dt = get_system(system), get_dt(system)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    row, data = run_multistage(spec, dt, N, n_samples_paper(4, N), SHOTS, rng, **MULTI,
                               ivdst_kw=IVDST, with_crb=False, return_data=True)
    est_f, spec_f = _fft_peaks(data["x_rec"], dt, 4, window)
    ref = spec.target_energies
    row.update(system=system, seed=seed, dt=dt, wall=time.time() - t0)
    extra = dict(fft_est=est_f, fft_err=match_errors(est_f, ref))
    if seed == 0:                         # spectra for the SI figure (FFT decimated x4)
        _, (E, J, _) = music_frequencies(data["x_rec"], 4, dt, return_spectrum=True)
        sel = (E > window[0]) & (E < window[1])
        extra.update(E_music=E[sel], J=J[sel], E_fft=spec_f[0][::4], F=spec_f[1][::4])
    return f"N{N:05d}_seed{seed:02d}", row, data, extra


def fft_music(system="h8", Ns=(128, 256, 512, 1024, 2048, 2896, 4096), seeds=(0, 1, 2, 3, 4),
              window=(-3.95, -3.55), procs=2):
    path = _open("si_fft_music", "SI: FFT peaks vs MUSIC vs MUSIC + least squares on the same "
                 "recovered H8 signal (multistage); FFT of the conjugate-extended signal zero-padded "
                 "to 2^22 points, peaks searched in the window",
                 dict(system=system, N=list(Ns), seeds=list(seeds), window=list(window)),
                 [(system, {})])
    done = ds.done_runs(path)
    jobs = [(system, N, sd, window) for N in Ns for sd in seeds
            if f"N{N:05d}_seed{sd:02d}" not in done]
    with Pool(procs) as p:
        for rid, row, data, extra in p.imap_unordered(_fft_job, jobs):
            _store(path, rid, row, data, extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="+")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    for w in a.which:
        t0 = time.time()
        fn = globals()[w]
        fn(procs=a.procs) if "procs" in fn.__code__.co_varnames else fn()
        ds.export_csv(_path({"convergence": "fig2_convergence", "music": "fig5_music",
                             "initial_state": "fig7_initial_state", "fft_music": "si_fft_music"}[w]))
        print(f"{w} done in {time.time() - t0:.0f}s", flush=True)
