"""Autocorrelation signals and Hadamard-test shot noise."""
import numpy as np


def autocorrelation(energies, weights, times):
    """z(t) = sum_i w_i exp(-i E_i t) for an array of (physical) times."""
    times = np.asarray(times, dtype=float)
    out = np.zeros(times.shape, dtype=complex)
    keep = weights > 1e-14
    # chunk to keep memory bounded
    for sl in np.array_split(np.arange(times.size), max(1, times.size // 4096)):
        out.flat[sl] = np.exp(-1j * np.outer(times.ravel()[sl], energies[keep])) @ weights[keep]
    return out


def hadamard_estimate(z, shots, rng):
    """Hadamard-test estimate of complex z with `shots` shots for Re and `shots` for Im.

    Each shot returns +-1 with P(+1) = (1+Re z)/2 (resp. (1+Im z)/2), so the estimate is
    unbiased with Var[Re] = (1-Re^2)/M, Var[Im] = (1-Im^2)/M.

    NOTE: the original code called the sampler separately on Re(z) and Im(z) arrays and the
    sampler itself estimated both Re and Im of its (real) input, so each component picked
    up an extra pure-noise term (Hadamard test at p=1/2): the noise variance was doubled
    and 4M instead of 2M shots were simulated per point.
    """
    z = np.asarray(z)
    shots = np.broadcast_to(np.asarray(shots), z.shape)
    pr = np.clip(0.5 * (1 + z.real), 0, 1)
    pi = np.clip(0.5 * (1 + z.imag), 0, 1)
    re = 2.0 * rng.binomial(shots, pr) / shots - 1.0
    im = 2.0 * rng.binomial(shots, pi) / shots - 1.0
    return re + 1j * im
