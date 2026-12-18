"""Hermitian Toeplitz helpers (FFT based).

A Hermitian Toeplitz matrix T(u) of size N is stored by its first column u (u[k] = T[k, 0]),
so that T[j, l] = u[j - l] for j >= l and conj(u[l - j]) otherwise.
"""
import numpy as np
from scipy import fft as sfft
from scipy.linalg import toeplitz as _sp_toeplitz

_WORKERS = 2


def toeplitz_dense(u):
    u = np.asarray(u)
    return _sp_toeplitz(u, np.conj(u))


def _circulant_symbol(u):
    """FFT of the 2N circulant embedding of T(u)."""
    N = u.size
    c = np.zeros(2 * N, dtype=complex)
    c[:N] = u
    c[N + 1:] = np.conj(u[1:][::-1])
    return sfft.fft(c, workers=_WORKERS)


class ToeplitzOperator:
    """Fast products with T(u) via a 2N circulant embedding (O(N log N))."""

    def __init__(self, u):
        self.u = np.asarray(u, dtype=complex)
        self.N = self.u.size
        self.symbol = _circulant_symbol(self.u)

    def matmat(self, X):
        X = np.asarray(X)
        vec = X.ndim == 1
        if vec:
            X = X[:, None]
        F = sfft.fft(X, n=2 * self.N, axis=0, workers=_WORKERS)
        Y = sfft.ifft(F * self.symbol[:, None], axis=0, workers=_WORKERS)[: self.N]
        return Y[:, 0] if vec else Y


def toeplitz_average_dense(A):
    """Projection of a square matrix onto Hermitian Toeplitz matrices (average of each
    diagonal, then Hermitian part). Returns the first column u."""
    N = A.shape[0]
    lower = np.array([np.mean(np.diagonal(A, -k)) for k in range(N)])
    upper = np.array([np.mean(np.diagonal(A, k)) for k in range(N)])
    return 0.5 * (lower + np.conj(upper))


def toeplitz_average_lowrank(V, lam):
    """First column of the Toeplitz projection of V diag(lam) V^H (lam real),
    u[k] = 1/(N-k) * sum_i lam_i sum_j V[j+k, i] conj(V[j, i]), computed with FFTs."""
    V = np.asarray(V)
    if V.ndim == 1:
        V = V[:, None]
    N = V.shape[0]
    if V.shape[1] == 0:
        return np.zeros(N, dtype=complex)
    F = sfft.fft(V, n=2 * N, axis=0, workers=_WORKERS)
    acf = sfft.ifft((np.abs(F) ** 2) @ np.asarray(lam, dtype=float), workers=_WORKERS)[:N]
    return acf / (N - np.arange(N))


def toeplitz_weighted_norm(u):
    """Frobenius norm of T(u) from its first column."""
    N = u.size
    w = 2.0 * (N - np.arange(N))
    w[0] = N
    return np.sqrt(np.sum(w * np.abs(u) ** 2))
