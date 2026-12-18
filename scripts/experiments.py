"""Single-figure experiments: convergence (Fig. 2), MUSIC resolution (Fig. 5), initial
state (Fig. 7), FFT vs MUSIC (Fig. 8 / Table I), eigenvalue gap of T (threshold study)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, pickle, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from cqpe.systems import get_system, DT
from cqpe.pipeline import measure, sample_uniform, n_samples_paper, run_single
from cqpe.ivdst import ivdst
from cqpe.music import music_frequencies, match_errors
from cqpe.toeplitz import toeplitz_dense
from cqpe.signals import autocorrelation

RES = os.path.join(os.path.dirname(__file__), "..", "results")
IV = dict(tau=1e-3, step=0.5, max_iter=600, tol=1e-6, rank_cap=20, backend="fft",
          variant="paper", t_mode="trace", balanced_init=True)


def fig2_convergence(N=1024, seed=0, shots=100):
    """Convergence of IVDST with the original (Alg. 3) and physically informed (Alg. 2) init."""
    spec = get_system("h4_weak")
    rng = np.random.default_rng(seed)
    idx = sample_uniform(N, n_samples_paper(4, N), rng)
    zh, _ = measure(spec, DT, idx, shots, rng)
    grng = np.random.default_rng(123)
    g = spec.target_energies + grng.choice([-1, 1], 4) * grng.uniform(0.01, 0.1, 4)
    out = {}
    for lab, kw in [("alg3", {}), ("pii", dict(init="pii", guess_freqs=g * DT))]:
        hist = []
        for K in [10, 25, 50, 100, 200, 400, 600, 1000]:
            r = ivdst(zh, idx, N, **dict(IV, max_iter=K, tol=0, record=(K == 1000)), **kw)
            est = music_frequencies(r.x, 4, DT)
            hist.append((K, float(np.mean(match_errors(est, spec.target_energies)))))
        out[lab] = dict(conv=[h["conv"] for h in r.history], err_vs_iter=hist)
    pickle.dump(out, open(os.path.join(RES, "fig2_convergence.pkl"), "wb"))


def fig5_music(Ns=(256, 724, 2048), seed=0, shots=100, system="h4_strong"):
    spec = get_system(system)
    out = dict(targets=spec.target_energies, curves={})
    for N in Ns:
        rng = np.random.default_rng(seed)
        idx = sample_uniform(N, n_samples_paper(4, N), rng)
        zh, _ = measure(spec, DT, idx, shots, rng)
        r = ivdst(zh, idx, N, **IV)
        est, (E, J, sv) = music_frequencies(r.x, 4, DT, return_spectrum=True)
        sel = (E > -2.3) & (E < -1.4)
        out["curves"][N] = dict(E=E[sel], J=J[sel], est=est, err=match_errors(est, spec.target_energies),
                                svals=sv[:12], t_max=float(idx.max() * DT))
    pickle.dump(out, open(os.path.join(RES, f"fig5_music_{system}.pkl"), "wb"))


def _fig7_job(args):
    ndet, N, seed, target, shots = args
    spec = get_system("h4_strong", state_method="fci_ndet", ndet=ndet, target_singlets=(target,))
    w = spec.weights
    s_eff = int(max(1, np.sum(w > 0.02)))          # number of dominant frequencies in the signal
    rng = np.random.default_rng(seed)
    m = n_samples_paper(max(s_eff, 2), N)
    idx = sample_uniform(N, m, rng)
    zh, _ = measure(spec, DT, idx, shots, rng)
    t0 = time.time()
    r = ivdst(zh, idx, N, **IV)
    est = music_frequencies(r.x, s_eff, DT)
    err = float(np.min(np.abs(est - spec.target_energies[0])))
    return dict(ndet=ndet, N=N, seed=seed, overlap=float(spec.target_overlaps[0]), s_eff=s_eff,
                m=m, shots=shots, err=err, runtime=float(shots * idx.sum() * DT),
                t_max=float(idx.max() * DT), wall=time.time() - t0,
                fidelity=float(spec.info["state_fidelities"][0]))


def fig7_initial_state(ndets=(1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30), Ns=(724, 1448, 2896),
                       seeds=(0, 1, 2), target=5, shots=100, procs=2):
    jobs = [(nd, N, s, target, shots) for nd in ndets for N in Ns for s in seeds]
    with Pool(procs) as p:
        rows = p.map(_fig7_job, jobs)
    pickle.dump(rows, open(os.path.join(RES, "fig7_initial_state.pkl"), "wb"))


def fig8_fft_vs_music(N=2048, seed=0, shots=100, system="h4_strong", save=True):
    spec = get_system(system)
    rng = np.random.default_rng(seed)
    idx = sample_uniform(N, n_samples_paper(4, N), rng)
    zh, _ = measure(spec, DT, idx, shots, rng)
    r = ivdst(zh, idx, N, **IV)
    est_m, (E, J, _) = music_frequencies(r.x, 4, DT, return_spectrum=True)
    # FFT of the reconstructed (conjugate-extended) signal, zero padded
    from cqpe.music import conj_extend
    y = conj_extend(r.x)
    P = 1 << 22
    F = np.abs(np.fft.fft(y, P)) / y.size
    w = 2 * np.pi * np.fft.fftfreq(P)            # sum_n y_n e^{-i w n}, y_n ~ e^{-i E dt n} -> peak at w = -E dt
    Ef = -w / DT
    sel = (Ef > -2.3) & (Ef < -1.4)
    Es, Fs = Ef[sel], F[sel]
    o = np.argsort(Es); Es, Fs = Es[o], Fs[o]
    pk = np.where((Fs[1:-1] > Fs[:-2]) & (Fs[1:-1] >= Fs[2:]))[0] + 1
    pk = pk[np.argsort(-Fs[pk])][:4]
    est_f = np.sort(Es[pk])
    out = dict(targets=spec.target_energies, E_music=E, J=J, E_fft=Es, F=Fs,
               err_fft=match_errors(est_f, spec.target_energies),
               err_music=match_errors(est_m, spec.target_energies), t_max=float(idx.max() * DT))
    if save:
        pickle.dump(out, open(os.path.join(RES, f"fig8_fft_music_{system}.pkl"), "wb"))
    return out


def _fig8_job(args):
    N, seed, system = args
    o = fig8_fft_vs_music(N=N, seed=seed, system=system, save=False)
    return dict(N=N, seed=seed, system=system, err_fft=o["err_fft"], err_music=o["err_music"], t_max=o["t_max"])


def fig8_table(Ns=(181, 256, 512, 1024, 2048), seeds=(0, 1, 2, 3, 4), procs=2):
    jobs = [(N, sd, sy) for sy in ("h4_strong", "h4_weak") for N in Ns for sd in seeds]
    with Pool(procs) as p:
        rows = p.map(_fig8_job, jobs)
    pickle.dump(rows, open(os.path.join(RES, "fig8_table.pkl"), "wb"))


def fig5_music_short():
    fig5_music(Ns=(128, 256, 2048))


def _eig_job(args):
    system, N, seed, shots = args
    spec = get_system(system)
    rng = np.random.default_rng(seed)
    idx = sample_uniform(N, n_samples_paper(4, N), rng)
    zh, _ = measure(spec, DT, idx, shots, rng)
    r = ivdst(zh, idx, N, **IV)
    from scipy.sparse.linalg import eigsh, LinearOperator
    from cqpe.toeplitz import ToeplitzOperator
    op = ToeplitzOperator(r.u)
    ev = eigsh(LinearOperator((N, N), matvec=op.matmat, dtype=complex), k=12, which="LA",
               return_eigenvectors=False)
    return dict(system=system, N=N, seed=seed, shots=shots, eig=np.sort(ev)[::-1])


def eigen_gap(Ns=(256, 512, 1024, 2048, 4096), seeds=(0, 1, 2), shots=100, procs=2):
    jobs = [(s, N, sd, shots) for s in ("h4_weak",) for N in Ns for sd in seeds]
    with Pool(procs) as p:
        rows = p.map(_eig_job, jobs)
    pickle.dump(rows, open(os.path.join(RES, "eigen_gap.pkl"), "wb"))


if __name__ == "__main__":
    which = sys.argv[1:]
    for w in which:
        t0 = time.time()
        globals()[w]()
        print(w, f"done in {time.time() - t0:.0f}s", flush=True)
