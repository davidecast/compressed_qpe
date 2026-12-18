"""Modified IVDST (Alg. 1 of the paper) -- corrected and accelerated.

Problem (atomic-norm denoising/completion, Eq. 13):
    min_{u,x,t}  1/2 ||x_S - z_S||^2 + tau * tr(Z) + I_{PSD}(Z),
    Z = [[T(u), x], [x^H, t]]

Iteration (proximal gradient with FISTA momentum):
    1. momentum extrapolation of (x, u, t)
    2. gradient step on the data term (only sampled entries of x move)
    3. shrinkage-thresholding of T: eigenvalues lambda -> max(lambda - tau, 0)
    4. PSD conditioning of Z with rank(T~) + 1
    5. Toeplitz projection of the upper-left block.

Bugs fixed with respect to the original implementation (ivdst.py):
  * momentum was a no-op (loop variable rebinding) and used t_k = 1 + sqrt(4t^2+1)/2
    instead of (1 + sqrt(4t^2+1))/2;
  * step 3 used an SVD of the Hermitian T and rebuilt U S U^H, which turns negative
    eigenvalues into positive ones (|T| instead of T_+): noise-induced negative directions
    were promoted to spurious atoms;
  * Toeplitz averaging was done in complex64 (numba helper);
  * all products with the sampling mask used dense N x N matrices.

Two backends with identical maths:
  * "dense": full eigendecompositions (reference, O(N^3) per iteration);
  * "fft":   Lanczos with FFT Toeplitz products + exact (r+2)-dimensional reduction of
             the Z step + FFT Toeplitz averaging (O(r N log N) per iteration).
"""
from dataclasses import dataclass, field
import numpy as np
import scipy.linalg as sla
from scipy.sparse.linalg import LinearOperator, eigsh, ArpackNoConvergence

from .toeplitz import (ToeplitzOperator, toeplitz_dense, toeplitz_average_lowrank,
                       toeplitz_weighted_norm)


@dataclass
class IVDSTResult:
    x: np.ndarray
    u: np.ndarray
    t: float
    n_iter: int
    converged: bool
    rank: int
    history: list = field(default_factory=list)


# --------------------------------------------------------------------------- eigensolvers
def _resolve_tau(tau, lam_max):
    """tau > 0: absolute threshold; tau < 0: relative threshold |tau| * lambda_max."""
    return tau if tau >= 0 else -tau * max(lam_max, 0.0)


def _top_eigs_dense(M, tau, rank_cap):
    if tau < 0:
        lmax = sla.eigh(M, eigvals_only=True, subset_by_index=(M.shape[0] - 1, M.shape[0] - 1))[0]
        tau = _resolve_tau(tau, lmax)
    lam, V = sla.eigh(M, subset_by_value=(tau, np.inf), driver="evr")
    if rank_cap is not None and lam.size > rank_cap:
        lam, V = lam[-rank_cap:], V[:, -rank_cap:]
    return lam, V, tau


def _top_eigs_lanczos(matvec, n, tau, k0, rank_cap, v0=None, tol=1e-12):
    """All eigenpairs with eigenvalue > tau (at most rank_cap) of a Hermitian operator."""
    kmax = min(n - 2, rank_cap if rank_cap is not None else n - 2)
    k = int(min(max(k0, 2), kmax))
    op = LinearOperator((n, n), matvec=matvec, matmat=matvec, dtype=complex)
    while True:
        try:
            lam, V = eigsh(op, k=k, which="LA", v0=v0, tol=tol, maxiter=20 * n)
        except ArpackNoConvergence as e:
            lam, V = e.eigenvalues, e.eigenvectors
        order = np.argsort(lam)
        lam, V = lam[order], V[:, order]
        tau_abs = _resolve_tau(tau, lam[-1] if lam.size else 0.0)
        if lam.size == 0 or lam[0] <= tau_abs or k >= kmax:
            break
        k = min(2 * k, kmax)
    keep = lam > tau_abs
    return lam[keep], V[:, keep], tau_abs


def _top_abs_eigs(M_or_matvec, n, tau, k0, rank_cap, dense):
    """Eigenpairs with |eigenvalue| > tau (at most rank_cap, largest |lambda| first kept);
    used only by the SVD-type shrinkage variants (shrink="svd", "svd_flip")."""
    if dense:
        lam, V = sla.eigh(M_or_matvec)
    else:
        kmax = min(n - 2, rank_cap if rank_cap is not None else n - 2)
        k = int(min(max(k0, 2), kmax))
        op = LinearOperator((n, n), matvec=M_or_matvec, matmat=M_or_matvec, dtype=complex)
        while True:
            try:
                lam, V = eigsh(op, k=k, which="LM", tol=1e-12, maxiter=20 * n)
            except ArpackNoConvergence as e:
                lam, V = e.eigenvalues, e.eigenvectors
            if lam.size == 0 or np.min(np.abs(lam)) <= tau or k >= kmax:
                break
            k = min(2 * k, kmax)
    keep = np.abs(lam) > tau
    lam, V = lam[keep], V[:, keep]
    order = np.argsort(np.abs(lam))
    lam, V = lam[order], V[:, order]
    if rank_cap is not None and lam.size > rank_cap:
        lam, V = lam[-rank_cap:], V[:, -rank_cap:]
    return lam, V


# --------------------------------------------------------------------------- main routine
def initial_state(z_obs, idx, N, init="zero", guess_freqs=None, guess_weights=None,
                  x0=None, balanced=False):
    """Alg. 3 ("zero": zero-filled measurements) or Alg. 2 ("pii": physically informed
    synthetic signal from guessed frequencies, in rad per time step). x0 overrides both."""
    if x0 is None:
        if init == "zero":
            x0 = np.zeros(N, dtype=complex)
            x0[idx] = z_obs
        elif init == "pii":
            guess_freqs = np.asarray(guess_freqs, dtype=float)
            if guess_weights is None:
                guess_weights = np.full(guess_freqs.size, 1.0 / guess_freqs.size)
            x0 = np.exp(-1j * np.outer(np.arange(N), guess_freqs)) @ guess_weights
        else:
            raise ValueError(init)
    x0 = np.asarray(x0, dtype=complex)
    if balanced:
        # Z0 = [[T(x0 x0^H)/|x0|, x0], [x0^H, |x0|]]: rank-one, trace-balanced (for a single
        # atom x = c a this is exactly the minimiser of tr Z, i.e. t = |c| sqrt(N)).
        nx = np.linalg.norm(x0)
        u0 = toeplitz_average_lowrank(x0[:, None], [1.0 / nx])
        t0 = float(nx)
    else:
        u0 = toeplitz_average_lowrank(x0[:, None], [1.0])
        t0 = float(np.real(u0[0]))       # Tr(T0)/N  (Alg. 2/3 of the paper)
    return x0, u0, t0


def ivdst(z_obs, idx, N, tau=1e-3, step=0.5, max_iter=600, tol=1e-6, init="zero",
          guess_freqs=None, guess_weights=None, x0=None, variant="paper",
          t_mode="trace", backend="auto", rank_cap=20, momentum=True,
          min_iter=5, record=False, balanced_init=True, restart=False, shrink="eig"):
    """Recover the full length-N autocorrelation from samples z_obs at indices idx.

    variant  : "paper"  -> Alg. 1 (shrink T, then PSD-condition Z with rank r+1)
               "joint"  -> single eigen-shrinkage of the whole Z (proper prox of tau*tr Z)
    t_mode   : value of the corner element used to build Z in step 4 of the paper variant:
               "momentum" (Alg. 1 as printed, t_g = t-bar) or "trace" (what the original
               code does: t = tr(T~)). "momentum" lets T collapse (t grows while tau
               keeps shrinking T); "trace" is the default.
    balanced_init : scale the initial Z to be trace-balanced (T0 = T(x0 x0^H)/|x0|,
               t0 = |x0|) instead of t0 = Tr(T0)/N (Alg. 2/3); default True.
    rank_cap : at most this many eigenpairs are kept in the shrinkage step (default 20).
    shrink   : "eig" (default): T~ = V max(D - tau, 0) V^H (prox of tau tr + PSD).
               For comparison only (paper variant, absolute tau):
               "svd":      singular-value thresholding with both singular-vector sets,
                           T~ = U max(S - tau, 0) W^H (Alg. 1 as printed in v1): negative
                           eigenvalues survive with their sign; corner t = sum(S~).
               "svd_flip": T~ = U max(S - tau, 0) U^H (original code): negative eigenvalues
                           become positive; corner t = sum(S~).
    Defaults (tau=1e-3, step=0.5, 600 iterations, tol=1e-6) are the settings used for
    every result of the rerun.
    backend  : "dense", "fft" or "auto" (fft for N > 256).
    tau      : shrinkage threshold; a negative value -r means r * (largest eigenvalue) at
               every iteration (scale-free relative threshold).
    """
    idx = np.asarray(idx, dtype=int)
    z_obs = np.asarray(z_obs, dtype=complex)
    if backend == "auto":
        backend = "fft" if N > 256 else "dense"
    x, u, t = initial_state(z_obs, idx, N, init, guess_freqs, guess_weights, x0,
                            balanced=balanced_init)
    x_prev, u_prev, t_prev = x, u, t
    theta = 1.0
    r_prev = 4
    v0 = None
    history = []
    converged = False
    rank = 0
    for it in range(1, max_iter + 1):
        # 1. momentum (FISTA)
        theta_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * theta * theta))
        beta = (theta - 1.0) / theta_new if momentum else 0.0
        xb = x + beta * (x - x_prev)
        ub = u + beta * (u - u_prev)
        tb = t + beta * (t - t_prev)
        theta = theta_new
        # 2. gradient step on 1/2||x_S - z_S||^2
        xg = xb.copy()
        xg[idx] -= step * (xb[idx] - z_obs)

        if variant == "paper":
            # 3. shrinkage-thresholding of T(u-bar)
            if shrink != "eig":
                if backend == "dense":
                    lam, V = _top_abs_eigs(toeplitz_dense(ub), N, tau, 0, rank_cap, True)
                else:
                    lam, V = _top_abs_eigs(ToeplitzOperator(ub).matmat, N, tau, r_prev + 3,
                                           rank_cap, False)
                n_neg = int(np.sum(lam < 0))
                sv = np.abs(lam) - tau
                lam = sv if shrink == "svd_flip" else np.sign(lam) * sv
                tau_k = None
            elif backend == "dense":
                lam, V, tau_k = _top_eigs_dense(toeplitz_dense(ub), tau, rank_cap)
            else:
                Top = ToeplitzOperator(ub)
                lam, V, tau_k = _top_eigs_lanczos(Top.matmat, N, tau, r_prev + 3, rank_cap, v0)
            if shrink == "eig":
                lam = lam - tau_k
                n_neg = 0
            r = lam.size
            if shrink != "eig":
                tg = float(np.sum(np.abs(lam)))            # sum of the shrunk singular values
            else:
                tg = tb if t_mode == "momentum" else float(np.real(np.sum(lam)))
            # 4. PSD conditioning of Z = [[V L V^H, xg],[xg^H, tg]] -- exact in span{V, xg, e_N}
            q = xg - V @ (V.conj().T @ xg)
            nq = np.linalg.norm(q)
            Q = np.hstack([V, (q / nq)[:, None]]) if nq > 1e-14 * max(1, np.linalg.norm(xg)) else V
            k = Q.shape[1]
            S = np.zeros((k + 1, k + 1), dtype=complex)
            S[:r, :r] = np.diag(lam)
            S[:k, k] = Q.conj().T @ xg
            S[k, :k] = np.conj(S[:k, k])
            S[k, k] = tg
            mu, W = np.linalg.eigh(S)
            mu, W = mu[-(r + 1):], W[:, -(r + 1):]
            pos = mu > 0
            mu, W = mu[pos], W[:, pos]
            Wtop = Q @ W[:k]                       # N x (r+1)
            wlast = W[k]
            # 5. extract and project
            x_new = Wtop @ (mu * np.conj(wlast))
            t_new = float(np.sum(mu * np.abs(wlast) ** 2))
            u_new = toeplitz_average_lowrank(Wtop, mu)
            rank = r
            if V.shape[1]:
                v0 = V[:, -1]
        elif variant == "joint":
            if backend == "dense":
                Z = np.zeros((N + 1, N + 1), dtype=complex)
                Z[:N, :N] = toeplitz_dense(ub)
                Z[:N, N] = xg
                Z[N, :N] = np.conj(xg)
                Z[N, N] = tb
                lam, V, tau_k = _top_eigs_dense(Z, tau, rank_cap)
            else:
                Top = ToeplitzOperator(ub)

                def zmat(X, Top=Top, xg=xg, tb=tb):
                    X = np.asarray(X)
                    vec = X.ndim == 1
                    X = X[:, None] if vec else X
                    Y = np.empty_like(X, dtype=complex)
                    Y[:N] = Top.matmat(X[:N]) + np.outer(xg, X[N])
                    Y[N] = xg.conj() @ X[:N] + tb * X[N]
                    return Y[:, 0] if vec else Y
                lam, V, tau_k = _top_eigs_lanczos(zmat, N + 1, tau, r_prev + 3, rank_cap, v0)
            mu = lam - tau_k
            Wtop, wlast = V[:N], V[N]
            x_new = Wtop @ (mu * np.conj(wlast))
            t_new = float(np.sum(mu * np.abs(wlast) ** 2))
            u_new = toeplitz_average_lowrank(Wtop, mu)
            rank = mu.size
            if V.shape[1]:
                v0 = V[:, -1]
        else:
            raise ValueError(variant)

        r_prev = max(rank, 1)
        conv = toeplitz_weighted_norm(u_new - u) / max(toeplitz_weighted_norm(u), 1e-300)
        if restart and momentum and it > 1:
            # gradient-based adaptive restart (O'Donoghue & Candes): reset momentum when the
            # step direction opposes the previous one
            if np.real(np.vdot(x_new - x, x - x_prev)) < 0:
                theta = 1.0
        if record:
            history.append(dict(it=it, conv=conv, rank=rank,
                                n_neg=n_neg if variant == "paper" else 0,
                                resid=float(np.linalg.norm(x_new[idx] - z_obs))))
        x_prev, u_prev, t_prev = x, u, t
        x, u, t = x_new, u_new, t_new
        if it >= min_iter and conv <= tol:
            converged = True
            break
    return IVDSTResult(x=x, u=u, t=t, n_iter=it, converged=converged, rank=rank,
                       history=history)
