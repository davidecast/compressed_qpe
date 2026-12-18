"""Nonlinear least-squares refinement (variable projection) and Cramer-Rao bounds."""
import numpy as np
from scipy.optimize import least_squares


def _design(times, omegas):
    return np.exp(-1j * np.outer(times, omegas))


def lstsq_amplitudes(z, times, omegas, sigma=None):
    A = _design(times, omegas)
    wgt = 1.0 if sigma is None else 1.0 / sigma
    c, *_ = np.linalg.lstsq(A * np.atleast_1d(wgt)[:, None] if sigma is not None else A,
                            z * wgt, rcond=None)
    return c


def nls_refine(z, times, omegas0, sigma=None, max_shift=None, amplitudes="complex"):
    """Variable-projection NLS: min_w sum_n |z_n - sum_k c_k e^{-i w_k t_n}|^2 / sigma_n^2,
    amplitudes c eliminated linearly. omegas in rad per unit of `times`.

    amplitudes="complex": c_k in C (3 real parameters per component).
    amplitudes="real":    c_k in R, the exact form of an autocorrelation function
                          z(t) = sum_k |<k|psi>|^2 e^{-i E_k t}  (2 parameters per component);
                          equivalent to fitting z(-t) = conj z(t) as well."""
    times = np.asarray(times, float)
    z = np.asarray(z, complex)
    wgt = np.ones_like(times) if sigma is None else 1.0 / np.asarray(sigma)

    if amplitudes == "complex":
        def resid(om):
            A = _design(times, om) * wgt[:, None]
            b = z * wgt
            c, *_ = np.linalg.lstsq(A, b, rcond=None)
            r = A @ c - b
            return np.concatenate([r.real, r.imag])
    elif amplitudes == "real":
        b = np.concatenate([(z * wgt).real, (z * wgt).imag])

        def resid(om):
            A = _design(times, om) * wgt[:, None]
            Ar = np.vstack([A.real, A.imag])
            c, *_ = np.linalg.lstsq(Ar, b, rcond=None)
            return Ar @ c - b
    else:
        raise ValueError(amplitudes)

    om0 = np.asarray(omegas0, float)
    if max_shift is not None:
        bounds = (om0 - max_shift, om0 + max_shift)
    else:
        bounds = (-np.inf, np.inf)
    sol = least_squares(resid, om0, bounds=bounds, x_scale=1.0 / max(times.max(), 1.0),
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200)
    return np.sort(sol.x)


def crb_frequencies(times, omegas, amps, sigma_re, sigma_im, amplitudes="complex"):
    """Cramer-Rao bound (std) for the frequencies of sum_k c_k e^{-i w_k t} observed at
    `times` with independent Gaussian noise on Re/Im. The amplitudes are nuisance
    parameters: complex (3 real parameters per component) or real (2 per component)."""
    t = np.asarray(times, float)
    A = _design(t, omegas)                     # n x s
    s = len(omegas)
    npar = 3 if amplitudes == "complex" else 2
    # derivatives of mu(t) w.r.t. (w_k, Re c_k[, Im c_k])
    D = np.zeros((t.size, npar * s), dtype=complex)
    D[:, :s] = -1j * t[:, None] * A * amps[None, :]
    D[:, s:2 * s] = A
    if npar == 3:
        D[:, 2 * s:] = 1j * A
    Wr = 1.0 / np.asarray(sigma_re) ** 2
    Wi = 1.0 / np.asarray(sigma_im) ** 2
    J = (D.real.T * Wr) @ D.real + (D.imag.T * Wi) @ D.imag
    C = np.linalg.pinv(J)
    return np.sqrt(np.clip(np.diag(C)[:s], 0, None))


def final_amplitudes(z, times, energies, shots=None):
    """Real amplitudes of the components at the final (refined) energies: weighted linear least
    squares of the measured samples z(t_n) ~ sum_k c_k exp(-i E_k t_n), c_k real, with the same
    noise weights as the least-squares refinement (nls_refine with amplitudes="real"); at the
    refined energies these are the amplitudes of the final fit. c_k estimates |<k|psi>|^2, and the
    most intense peak is argmax_k c_k."""
    from .pipeline import _noise_sigma
    times, z, energies = np.asarray(times, float), np.asarray(z, complex), np.asarray(energies, float)
    sr, si = _noise_sigma(z, shots)
    sig = np.sqrt(0.5 * (sr ** 2 + si ** 2))
    A = _design(times, energies) / sig[:, None]
    b = z / sig
    c, *_ = np.linalg.lstsq(np.vstack([A.real, A.imag]), np.concatenate([b.real, b.imag]), rcond=None)
    return c


def most_intense(estimates, amplitudes):
    """Estimate with the largest amplitude (the peak taken as the target when no reference energy
    is used)."""
    return float(np.asarray(estimates)[int(np.argmax(amplitudes))])
