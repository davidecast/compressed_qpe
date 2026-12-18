"""Single-snapshot MUSIC (Liao & Fannjiang) -- FFT based, gridless peak refinement.

Original implementation (music.py) issues fixed here:
  * imaging function evaluated with a python loop over 6e5 frequencies, each an N x N
    mat-vec (O(6e5 N^2)), and Hankel/projector built with python double loops;
  * frequency grid fixed at 2*pi*eta/6e5 (8.4e-5 Ha for eta=8): accuracy floor ~4e-5 Ha,
    i.e. Heisenberg scaling could not be resolved below ~1e-4 Ha;
  * peaks: all maxima above a fixed height (5) were kept, sorted by energy and compared
    with the first K reference values -> a single spurious low-energy peak shifted the
    assignment of every state. Here the s strongest peaks are kept and matched to the
    references with an optimal (Hungarian) assignment.
"""
import numpy as np
from scipy import fft as sfft
from scipy.optimize import minimize_scalar, linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, svds


def conj_extend(x):
    """[conj(x[N-1]),...,conj(x[1]), x[0], ..., x[N-1]] : signal on t = -(N-1)..N-1."""
    x = np.asarray(x)
    return np.concatenate([np.conj(x[::-1]), x[1:]])


def hankel_signal_subspace(y, L, s):
    """Top-s left singular vectors of the L x (len(y)-L+1) Hankel matrix H[i,j]=y[i+j]."""
    y = np.asarray(y, dtype=complex)
    K = y.size - L + 1
    if L * K <= 300 * 300:
        H = y[np.arange(L)[:, None] + np.arange(K)[None, :]]
        U, S, _ = np.linalg.svd(H, full_matrices=False)
        return U[:, :s], S
    n = y.size + max(L, K)
    Fy = sfft.fft(y, n)
    Fyc = sfft.fft(np.conj(y), n)

    def mv(v):
        v = np.asarray(v).reshape(K, -1)
        Fv = sfft.fft(v[::-1], n, axis=0)
        return sfft.ifft(Fy[:, None] * Fv, axis=0)[K - 1:K - 1 + L]

    def rmv(u):
        u = np.asarray(u).reshape(L, -1)
        Fu = sfft.fft(u[::-1], n, axis=0)
        return sfft.ifft(Fyc[:, None] * Fu, axis=0)[L - 1:L - 1 + K]

    op = LinearOperator((L, K), matvec=mv, rmatvec=rmv, matmat=mv, rmatmat=rmv, dtype=complex)
    U, S, _ = svds(op, k=min(s + 4, min(L, K) - 1), tol=1e-12)
    order = np.argsort(-S)
    return U[:, order[:s]], S[order]


def music_spectrum(U, dt, oversample=32):
    """Imaging function J(E) = 1/sqrt(||P_noise a(E)||^2 / L) on a uniform grid of E
    covering (-pi/dt, pi/dt]; steering vector a_l = exp(-i E dt l) (z(t) ~ e^{-iEt})."""
    L = U.shape[0]
    P = 1 << int(np.ceil(np.log2(oversample * L)))
    G = sfft.fft(np.conj(U), P, axis=0)               # sum_l conj(u_l) e^{-i w l}, w = 2 pi n/P
    proj = np.sum(np.abs(G) ** 2, axis=1)
    denom = np.maximum(L - proj, 1e-300)
    w = 2 * np.pi * np.arange(P) / P
    w = np.where(w > np.pi, w - 2 * np.pi, w)
    order = np.argsort(w)
    return w[order] / dt, np.sqrt(L / denom[order])


def _neg_proj(E, U, dt):
    l = np.arange(U.shape[0])
    a = np.exp(-1j * E * dt * l)
    return -np.sum(np.abs(U.conj().T @ a) ** 2)


def music_frequencies(x, s, dt, L=None, oversample=32, refine=True, window=None,
                      return_spectrum=False):
    """Estimate the s dominant energies of x(t_n = n dt), n = 0..N-1, with MUSIC on the
    conjugate-extended signal (Hankel size L = N by default, as in the paper)."""
    y = conj_extend(x)
    N = len(x)
    L = N if L is None else L
    U, svals = hankel_signal_subspace(y, L, s)
    E, J = music_spectrum(U, dt, oversample)
    if window is not None:
        sel = (E >= window[0]) & (E <= window[1])
    else:
        sel = np.ones_like(E, dtype=bool)
    Jm = np.where(sel, J, -np.inf)
    peaks = np.where((Jm[1:-1] > Jm[:-2]) & (Jm[1:-1] >= Jm[2:]))[0] + 1
    peaks = peaks[np.argsort(-Jm[peaks])][:s]
    est = E[peaks]
    if refine:
        dE = E[1] - E[0]
        est = np.array([minimize_scalar(_neg_proj, bounds=(e - dE, e + dE), args=(U, dt),
                                        method="bounded", options=dict(xatol=1e-13)).x
                        for e in est])
    est = np.sort(est)
    if return_spectrum:
        return est, (E, J, svals)
    return est


def match_errors(est, ref):
    """Optimal one-to-one assignment of estimated to reference energies.
    Returns per-reference absolute errors (inf if a reference is unmatched)."""
    est = np.asarray(est, float)
    ref = np.asarray(ref, float)
    err = np.full(ref.size, np.inf)
    if est.size == 0:
        return err
    C = np.abs(ref[:, None] - est[None, :])
    r, c = linear_sum_assignment(C)
    err[r] = C[r, c]
    return err
