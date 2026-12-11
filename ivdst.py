"""Modified IVDST (Iterative Vandermonde Decomposition and Shrinkage-Thresholding).

Revision (Dec 2026): the public functions and the IVDSTSolver class keep their names and
signatures, and `run_ivdst_from_file` keeps its inputs and outputs (mirrored signal of the
input length, sampled indices), so test.py and compressed_qpe.py run unchanged. Inside,
the algorithm is now the one of the current version of the paper:

  Corrections of the iteration (also applied to the legacy dense functions below)
  * FISTA momentum: the extrapolation was a no-op (the loop rebound a local variable) and
    the coefficient was 1 + sqrt(4t^2+1)/2 instead of (1 + sqrt(4t^2+1))/2;
  * shrinkage: T was rebuilt as U max(S - tau, 0) U^H from the SVD of the Hermitian T,
    which turns negative eigenvalues into positive ones; now eigenvalue shrinkage
    T~ = V max(D - tau, 0) V^H (proximal map of tau*tr on the PSD cone);
  * Toeplitz averaging in complex128 (was complex64);
  * at most `rank_cap` = 20 eigenpairs are kept; the stopping criterion (relative change
    of T below `tol`) is evaluated at every iteration.

  Speed (identical maths): the eigenpairs of T above tau are computed with Lanczos (ARPACK)
  using FFT products with the Toeplitz matrix, the PSD step on Z is done exactly in the
  subspace spanned by these eigenvectors and x, and the Toeplitz averaging of the low-rank
  result uses FFTs: O(r N log N) per iteration instead of O(N^3).

  Data handling: the signal is recovered on t >= 0 (N = (L+1)/2 points of the mirrored
  input of length L) from the sampled points, each measured value being the average of the
  two independent values stored in the file at t and -t (conj); the result is extended to
  t < 0 by conjugate symmetry, z(-t) = conj z(t), and returned with the input length.
  The initial guess of Alg. 3 is trace-balanced (T0 = T(x0 x0^H)/|x0|, t0 = |x0|).

  Optional (keyword arguments of run_ivdst_from_file, off by default):
  * stages=K: multistage sampling and recovery (windows N/2^(K-k), new samples only in
    the newly opened part of the window, warm start from the frequencies and amplitudes
    estimated at the previous stage);
  * return_estimates=True: also returns the MUSIC estimates of the n_targets dominant
    energies and their least-squares refinement on the measured samples (real
    amplitudes), which is the estimator used in the paper.

Frequencies are in radians per time step (energies divided by the Hamiltonian
normalisation, 8 in this repository); `hamiltonian_norm` converts the returned estimates
to energies.
"""
import numpy as np
import jax.numpy as jnp
import jax
#from jax.scipy.linalg import eigh
from scipy.linalg import eigh

from jax import jit
jax.config.update("jax_enable_x64", True)
import numba as nb
from utils_ivdst import guess_autocorr, randomly_select_points

import scipy.linalg as sla
from scipy import fft as sfft
from scipy.optimize import least_squares, minimize_scalar
from scipy.sparse.linalg import LinearOperator, eigsh, svds, ArpackNoConvergence


# Helper functions for matrix operations
def load_data(file_name, samples = 50):
    z = np.load(file_name)
    _, _, _, _, non_null_indices = randomly_select_points(z, samples)
    return z, non_null_indices

def create_modified_identity_matrix(size, zero_indexes):
    """
    Create an identity matrix with selected diagonal elements set to 0.
    """
    I = np.zeros((size, size))
    I[zero_indexes, zero_indexes] = 1
    return I

@nb.jit
def compute(mat, n):
    output = np.zeros(n*2-1, dtype=np.complex128)          # was complex64
    for i in range(n-1, -1, -1):
        output[i:i+n] += mat[n-1-i]
    output[0:n] /= np.arange(1, n+1, 1).astype(np.complex128)
    output[n:]  /= np.arange(n-1, 0, -1).astype(np.complex128)
    return output

def make_toeplitz_matrix(matrix):
    # Get the shape of the input matrix
    n, m = matrix.shape
    
    row_and_column = compute(np.asarray(matrix, dtype=np.complex128), n)

    first_column = jnp.flip(row_and_column[:n])
    first_row = row_and_column[n-1:]

    toeplitz_matrix = jax.scipy.linalg.toeplitz(first_column, first_row)
    
    return toeplitz_matrix


def toeplitz_to_hankel(toeplitz_matrix):

    hankel_matrix = jnp.flipud(toeplitz_matrix)
    
    return hankel_matrix


class IVDSTSolver:
    """
    IVDST (Iterative Vandermonde Decomposition with Soft Thresholding) Solver.
    
    This class encapsulates the IVDST algorithm for signal reconstruction
    from compressed measurements.
    """
    
    def __init__(self, step_size=0.5, lam_threshold=1e-3, max_iterations=800):
        """
        Initialize the IVDST solver.
        
        Args:
            step_size: Step size for gradient descent
            lam_threshold: Threshold for soft thresholding
            max_iterations: Maximum number of iterations
        """
        self.step_size = step_size
        self.lam_threshold = lam_threshold
        self.max_iterations = max_iterations
        self.z = None
        self.T_matrix = None
        self.scalar_ni = None
        self.mask = None
        self.non_null_indices = None
        
    def initialize_from_file(self, filename, samples=20, guess_frequencies=None):
        """
        Initialize solver from a file.
        
        Args:
            filename: Path to data file
            samples: Number of samples to use
            guess_frequencies: Optional initial frequency guess
            
        Returns:
            self for method chaining
        """
        self.z, self.non_null_indices = load_data(filename, samples)
        
        if guess_frequencies is None:
            mask = create_modified_identity_matrix(len(self.z), self.non_null_indices)
            masked_z = jnp.dot(jnp.transpose(mask), self.z)
            r0 = jnp.outer(masked_z, jnp.conj(masked_z))
            init_z = masked_z
        else:
            artificial_z = guess_autocorr(guess_frequencies, len(self.z))
            r0 = jnp.outer(artificial_z, jnp.conj(artificial_z))
            init_z = artificial_z
        
        self.T_matrix = make_toeplitz_matrix(r0)
        self.scalar_ni = jnp.trace(self.T_matrix) / jnp.shape(r0)[0]
        self.mask = create_modified_identity_matrix(len(self.z), self.non_null_indices)
        
        return init_z
    
    def initialize(self, molecule, samples, steps, guess_frequencies=None):
        """
        Initialize solver from molecule data.
        
        Args:
            molecule: Molecule identifier
            samples: Number of samples
            steps: Number of steps
            guess_frequencies: Optional initial frequency guess
            
        Returns:
            Initial signal
        """
        self.z, self.non_null_indices = load_data(molecule, samples, steps)
        
        if guess_frequencies is None:
            init_z = self.z
        else:
            init_z = guess_autocorr(guess_frequencies, len(self.z))
        
        r0 = jnp.outer(init_z, jnp.conj(init_z))
        self.T_matrix = make_toeplitz_matrix(r0)
        self.scalar_ni = jnp.trace(self.T_matrix) / jnp.shape(r0)[0]
        self.mask = create_modified_identity_matrix(len(self.z), self.non_null_indices)
        
        return init_z
    
    def one_step_iteration(self, variables, previous_variables, iteration_numb, last_momentum_coeff):
        """
        Perform one iteration of the IVDST algorithm.
        
        Args:
            variables: Current variables (signal, T_matrix, scalar_ni)
            previous_variables: Previous iteration variables
            iteration_numb: Current iteration number
            last_momentum_coeff: Momentum coefficient from last iteration
            
        Returns:
            Tuple of (new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence)
        """
        mod_variables, old_momentum_coeff = self._apply_momentum(
            variables, previous_variables, iteration_numb, last_momentum_coeff
        )
        
        descended_variables = self._apply_gradient_descent(mod_variables)
        
        new_variables = self._apply_proximal_mapping(descended_variables)
        
        convergence, new_iteration_numb = self._check_convergence(
            new_variables[1], variables[1], iteration_numb, compute=True
        )
        
        return new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence
    
    def _apply_momentum(self, variables, previous_variables, iteration_numb, last_momentum_coeff):
        """Apply momentum to variables."""
        return apply_momentum(variables, previous_variables, iteration_numb, last_momentum_coeff)
    
    def _apply_gradient_descent(self, variables):
        """Apply gradient descent step."""
        return apply_gradient_descent(variables, self.z, self.mask, self.step_size)
    
    def _apply_proximal_mapping(self, variables):
        """Apply proximal mapping operator."""
        return apply_proximal_mapping(variables, self.lam_threshold)
    
    def _check_convergence(self, new_T_matrix, old_T_matrix, iteration_numb, compute=False):
        """Check convergence criterion."""
        return check_convergence(new_T_matrix, old_T_matrix, iteration_numb, compute)
        
    def solve_from_file(self, filename, guess_frequencies=None, samples=50, **kwargs):
        """
        Main solving method for file input (fast solver, see run_ivdst_from_file).
        
        Args:
            filename: Path to data file
            guess_frequencies: Optional initial frequency guess
            samples: Number of samples to use
            **kwargs: optional arguments of run_ivdst_from_file (stages, seed, ...)
            
        Returns:
            Tuple of (reconstructed_signal, non_null_indices)
        """
        out = run_ivdst_from_file(filename, guess_frequencies, samples,
                                  step_size=self.step_size, lam_threshold=self.lam_threshold,
                                  max_iterations=self.max_iterations, **kwargs)
        self.non_null_indices = out[1]
        return out
    
    def solve(self, molecule, samples, steps, guess_frequencies=None, convergence_threshold=1e-6):
        """
        Main solving method for molecule data.
        
        Args:
            molecule: Molecule identifier
            samples: Number of samples
            steps: Number of steps
            guess_frequencies: Optional initial frequency guess
            convergence_threshold: Threshold for convergence
            
        Returns:
            Tuple of (reconstructed_signal, non_null_indices)
        """
        init_z = self.initialize(molecule, samples, steps, guess_frequencies)
        
        variables = (init_z, self.T_matrix, self.scalar_ni)
        
        new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence = \
            self.one_step_iteration(variables, None, 0, None)
        print("Convergence at iter. num " + str(new_iteration_numb) + " is : " + str(convergence))
        
        conv = convergence
        
        while conv > convergence_threshold and new_iteration_numb < self.max_iterations:
            new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence = \
                self.one_step_iteration(new_variables, variables, new_iteration_numb, old_momentum_coeff)
            conv = convergence
            print("Convergence at iter. num " + str(new_iteration_numb) + " is : " + str(convergence))
        
        return new_variables[0], self.non_null_indices


# Legacy functions for backward compatibility
def initialization_from_file(filename, samples = 20):
    z, non_null_indices = load_data(filename, samples)
    mask = create_modified_identity_matrix(len(z), non_null_indices)
    masked_z = jnp.dot(jnp.transpose(mask), z)

    r0 = jnp.outer(masked_z, jnp.conj(masked_z))

    T0 = make_toeplitz_matrix(r0)

    ni0 = jnp.trace(T0) / jnp.shape(r0)[0]

    return z, T0, ni0, non_null_indices, masked_z

def initialization_theoretical_guess_from_file(filename, guess_freq, samples = 20):  #### here we have to ensure that we are taking the gradients w.r.t. measurements only
    z, non_null_indices = load_data(filename, samples)

    artificial_z = guess_autocorr(guess_freq, len(z))

    r0 = jnp.outer(artificial_z, jnp.conj(artificial_z))

    T0 = make_toeplitz_matrix(r0)

    ni0 = jnp.trace(T0) / jnp.shape(r0)[0]
    return z, T0, ni0, non_null_indices, artificial_z

def initialization(molecule, samples, steps):
    z, non_null_indices = load_data(molecule, samples, steps)
    r0 = jnp.outer(z, jnp.conj(z))

    T0 = make_toeplitz_matrix(r0)

    ni0 = jnp.trace(T0) / jnp.shape(r0)[0]

    return z, T0, ni0, non_null_indices

def initialization_theoretical_guess(molecule, samples, steps, guess_freq):
    z, non_null_indices = load_data(molecule, samples, steps)

    artificial_z = guess_autocorr(guess_freq, len(z))

    r0 = jnp.outer(artificial_z, jnp.conj(artificial_z))

    T0 = make_toeplitz_matrix(r0)

    ni0 = jnp.trace(T0) / jnp.shape(r0)[0]
    return z, T0, ni0, non_null_indices


def one_step_iteration(measurements, mask, variables, previous_variables, iteration_numb, last_momentum_coeff, step_size, lam_threshold):

    mod_variables, old_momentum_coeff = apply_momentum(variables, previous_variables, iteration_numb, last_momentum_coeff)

    descended_variables = apply_gradient_descent(mod_variables, measurements, mask, step_size)

    new_variables = apply_proximal_mapping(descended_variables, lam_threshold)

    convergence, new_iteration_numb  = check_convergence(new_variables[1], variables[1], iteration_numb, compute = True)
    
    return new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence


def apply_momentum(variables, previous_variables, iteration_numb, last_momentum_coeff):
    """FISTA extrapolation: theta_k = (1 + sqrt(4 theta_{k-1}^2 + 1)) / 2,
    v = v_k + (theta_{k-1} - 1)/theta_k (v_k - v_{k-1}).  (Previously a no-op.)"""

    if iteration_numb != 0 and previous_variables is not None:

        new_momentum_coeff = 0.5 * (1 + jnp.sqrt(4 * jnp.power(last_momentum_coeff, 2) + 1))

        beta = (last_momentum_coeff - 1) / new_momentum_coeff
        new_variables = tuple(element1 + (element1 - element2) * beta
                              for element1, element2 in zip(variables, previous_variables))

    else:

        new_variables = variables

        new_momentum_coeff = 1.0

    return new_variables, new_momentum_coeff


@jit
def build_Z_matrix(variables):

    r, T, t_reshaped = variables

    r_reshaped = jnp.reshape(r, (len(r), 1))
    r_H_reshaped = jnp.transpose(jnp.append(jnp.conj(r_reshaped), t_reshaped))

    first_row = jnp.hstack([T, r_reshaped])
    #second_row = jnp.hstack([r_H_reshaped, t_reshaped])
    second_row = r_H_reshaped

    Z = jnp.vstack([first_row, second_row])

    return Z

@jit
def apply_gradient_descent(variables, z, P, step_size = 5e-3):
    
    signal, T_matrix, scalar_ni = variables
    measurements = jnp.dot(P, z)
    updated_signal = signal - step_size * jnp.dot(P, (jnp.dot(P, signal) - measurements))

    return (updated_signal, T_matrix, scalar_ni)

@jit
def soft_threshold_psd_svd(matrix, lam):
    """
    Eigenvalue shrinkage of a Hermitian matrix: V max(D - lam, 0) V^H (proximal map of
    lam * trace on the PSD cone). The name is kept for compatibility: the previous version
    used the SVD and rebuilt U S U^H, which turned negative eigenvalues into positive ones.
    
    Args:
        matrix (jnp.ndarray): Input Hermitian matrix (complex or real).
        lam (float): Threshold value for soft thresholding.
    
    Returns:
        jnp.ndarray: Processed matrix after ensuring PSD and applying soft thresholding.
    """
    # Step 1: Symmetrize to ensure Hermitian property
    hermitian_matrix = 0.5 * (matrix + matrix.conj().T)
    
    # Step 2: Eigendecomposition
    D, V = jnp.linalg.eigh(hermitian_matrix)
    
    # Step 3: Soft threshold the eigenvalues (negative ones are set to zero)
    D_shrink = jnp.maximum(D - lam, 0)
    
    # Step 4: Reconstruct the matrix
    processed_matrix = V @ jnp.diag(D_shrink) @ V.conj().T
    
    return processed_matrix, D_shrink

@jit
def project_onto_psd_top_k(X, K):
    """
    Projects a Hermitian matrix X onto the PSD cone, retaining only the top K largest positive eigenvalues.

    Parameters:
    X (jax.numpy.ndarray): Hermitian matrix.
    K (int): Number of largest positive eigenvalues to retain.

    Returns:
    jax.numpy.ndarray: PSD matrix closest to X with rank at most K.
    """
    # Step 1: Eigen decomposition
    d, V = jnp.linalg.eigh(X)  # d: eigenvalues, V: eigenvectors

    # Step 2: Ensure positive eigenvalues and sort them in descending order
    idx = jnp.argsort(d)[::-1]  # Indices for sorting eigenvalues in descending order
    d_sorted = d[idx]  # Sorted eigenvalues
    V_sorted = V[:, idx]  # Corresponding eigenvectors

    # Step 3: Retain the top K positive eigenvalues
    d_top_k = jnp.where((jnp.arange(len(d_sorted)) < K) & (d_sorted > 0), d_sorted, 0)

    # Step 4: Reconstruct the matrix
    D_top_k = jnp.diag(d_top_k)  # Diagonal matrix of top K positive eigenvalues
    X_proj = V_sorted @ D_top_k @ jnp.conj(V_sorted.T)

    return X_proj


def apply_proximal_mapping(variables, lam_threshold, rank_cap = 20):
    
    signal, T_matrix, scalar_ni = variables

    # eigenvalue shrinkage of T, at most rank_cap eigenvalues kept (ascending order)
    hermitian = np.asarray(T_matrix)
    hermitian = 0.5 * (hermitian + hermitian.conj().T)
    D_all, V_all = np.linalg.eigh(hermitian)
    D_threshold = np.maximum(D_all - lam_threshold, 0)
    D_threshold[:-rank_cap] = 0
    T_low_rank = (V_all * D_threshold) @ V_all.conj().T

    new_scalar_ni = jnp.sum(D_threshold)

    Z = build_Z_matrix((signal, T_low_rank, new_scalar_ni))

    Z_np = np.array(Z)

    num_eigvecs = int(np.count_nonzero(D_threshold) + 1)
    
    eigvals, eigvecs = eigh(Z_np, subset_by_index = [Z_np.shape[0] - num_eigvecs, Z_np.shape[0] - 1])
    D = jnp.diag(eigvals)
    D_threshold = jnp.where(D > 0, D, 0)
    Z_thresholded = eigvecs @ D_threshold @ jnp.conj(jnp.transpose(eigvecs))

    N = len(signal)

    new_T_matrix = make_toeplitz_matrix(Z_thresholded[:N, :N])

    new_signal = Z_thresholded[:N, -1]

    new_scalar_ni = Z_thresholded[-1, -1]

    return (new_signal, new_T_matrix, new_scalar_ni)


def check_convergence(new_T_matrix, old_T_matrix, iteration_numb, compute = False):
    
    if compute == True:
        convergence = jnp.linalg.norm(new_T_matrix - old_T_matrix) / jnp.linalg.norm(old_T_matrix)
    else:
        convergence = None

    iteration_numb = iteration_numb + 1
    return convergence, iteration_numb


# =====================================================================================
# Fast solver (current version of the algorithm)
# =====================================================================================
def _toeplitz_symbol(u):
    """FFT of the 2N circulant embedding of the Hermitian Toeplitz matrix T(u)
    (u = first column, T[j, l] = u[j-l] for j >= l, conj(u[l-j]) otherwise)."""
    N = u.size
    c = np.zeros(2 * N, dtype=complex)
    c[:N] = u
    c[N + 1:] = np.conj(u[1:][::-1])
    return sfft.fft(c)


def _toeplitz_matmat(symbol, N, X):
    X = np.asarray(X)
    vec = X.ndim == 1
    X = X[:, None] if vec else X
    Y = sfft.ifft(sfft.fft(X, n=2 * N, axis=0) * symbol[:, None], axis=0)[:N]
    return Y[:, 0] if vec else Y


def _toeplitz_average_lowrank(V, lam):
    """First column of the Toeplitz projection (diagonal averages) of V diag(lam) V^H."""
    V = np.asarray(V)
    V = V[:, None] if V.ndim == 1 else V
    N = V.shape[0]
    if V.shape[1] == 0:
        return np.zeros(N, dtype=complex)
    F = sfft.fft(V, n=2 * N, axis=0)
    acf = sfft.ifft((np.abs(F) ** 2) @ np.asarray(lam, dtype=float))[:N]
    return acf / (N - np.arange(N))


def _toeplitz_norm(u):
    """Frobenius norm of T(u) from its first column."""
    w = 2.0 * (u.size - np.arange(u.size))
    w[0] = u.size
    return np.sqrt(np.sum(w * np.abs(u) ** 2))


def _top_eigs(u, tau, k0, rank_cap, v0=None):
    """Eigenpairs of T(u) with eigenvalue > tau (at most rank_cap)."""
    N = u.size
    if N <= 256:
        lam, V = sla.eigh(sla.toeplitz(u, np.conj(u)), subset_by_value=(tau, np.inf), driver="evr")
        return (lam[-rank_cap:], V[:, -rank_cap:]) if lam.size > rank_cap else (lam, V)
    symbol = _toeplitz_symbol(u)
    mv = lambda X: _toeplitz_matmat(symbol, N, X)
    op = LinearOperator((N, N), matvec=mv, matmat=mv, dtype=complex)
    kmax = min(N - 2, rank_cap)
    k = int(min(max(k0, 2), kmax))
    while True:
        try:
            lam, V = eigsh(op, k=k, which="LA", v0=v0, tol=1e-12, maxiter=20 * N)
        except ArpackNoConvergence as e:
            lam, V = e.eigenvalues, e.eigenvectors
        order = np.argsort(lam)
        lam, V = lam[order], V[:, order]
        if lam.size == 0 or lam[0] <= tau or k >= kmax:
            break
        k = min(2 * k, kmax)
    keep = lam > tau
    return lam[keep], V[:, keep]


def ivdst_fast(z_obs, idx, N, tau=1e-3, step=0.5, max_iter=600, tol=1e-6, rank_cap=20,
               x0=None, min_iter=5):
    """Modified IVDST (Alg. 1 of the paper) on a signal of N points t = 0..N-1.

    z_obs: measured values at the indices idx. x0: initial signal (default: zero-filled
    measurements, Alg. 3); the initial Z is trace-balanced. Returns (x, n_iter, rank)."""
    idx = np.asarray(idx, dtype=int)
    z_obs = np.asarray(z_obs, dtype=complex)
    if x0 is None:
        x0 = np.zeros(N, dtype=complex)
        x0[idx] = z_obs
    x = np.asarray(x0, dtype=complex)
    nx = np.linalg.norm(x)
    u = _toeplitz_average_lowrank(x[:, None], [1.0 / nx])
    t = float(nx)
    x_prev, u_prev, t_prev = x, u, t
    theta, r_prev, v0, rank = 1.0, 4, None, 0
    for it in range(1, max_iter + 1):
        # 1. momentum (FISTA)
        theta_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * theta * theta))
        beta = (theta - 1.0) / theta_new
        xb, ub, tb = x + beta * (x - x_prev), u + beta * (u - u_prev), t + beta * (t - t_prev)
        theta = theta_new
        # 2. gradient step on 1/2 ||x_S - z_S||^2
        xg = xb.copy()
        xg[idx] -= step * (xb[idx] - z_obs)
        # 3. eigenvalue shrinkage of T
        lam, V = _top_eigs(ub, tau, r_prev + 3, rank_cap, v0)
        lam = lam - tau
        r = lam.size
        tg = float(np.sum(lam))                       # corner element t = tr(T~)
        # 4. PSD conditioning of Z = [[V L V^H, xg], [xg^H, tg]] with rank r + 1,
        #    exact in the subspace spanned by V and xg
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
        Wtop, wlast = Q @ W[:k], W[k]
        # 5. new iterate; Toeplitz projection of the upper-left block
        x_new = Wtop @ (mu * np.conj(wlast))
        t_new = float(np.sum(mu * np.abs(wlast) ** 2))
        u_new = _toeplitz_average_lowrank(Wtop, mu)
        rank = r
        if V.shape[1]:
            v0 = V[:, -1]
        r_prev = max(rank, 1)
        conv = _toeplitz_norm(u_new - u) / max(_toeplitz_norm(u), 1e-300)
        x_prev, u_prev, t_prev = x, u, t
        x, u, t = x_new, u_new, t_new
        if it >= min_iter and conv <= tol:
            break
    return x, it, rank


def conj_extend(x):
    """Signal on t = -(N-1)..(N-1) from t = 0..N-1, using z(-t) = conj z(t)."""
    x = np.asarray(x)
    return np.concatenate([np.conj(x[::-1]), x[1:]])


def music_theta(x, s, oversample=32):
    """MUSIC estimates (radians per time step, z ~ exp(-i theta n)) of the s dominant
    frequencies of x (t = 0..N-1), on the conjugate-extended signal with a square Hankel
    matrix; FFT imaging function, s highest maxima refined locally."""
    y = conj_extend(np.asarray(x, dtype=complex))
    L = len(x)
    K = y.size - L + 1
    if L * K <= 300 * 300:
        H = y[np.arange(L)[:, None] + np.arange(K)[None, :]]
        U = np.linalg.svd(H, full_matrices=False)[0][:, :s]
    else:
        n = y.size + max(L, K)
        Fy, Fyc = sfft.fft(y, n), sfft.fft(np.conj(y), n)
        mv = lambda v: sfft.ifft(Fy[:, None] * sfft.fft(np.asarray(v).reshape(K, -1)[::-1], n, axis=0), axis=0)[K - 1:K - 1 + L]
        rmv = lambda u: sfft.ifft(Fyc[:, None] * sfft.fft(np.asarray(u).reshape(L, -1)[::-1], n, axis=0), axis=0)[L - 1:L - 1 + K]
        op = LinearOperator((L, K), matvec=mv, rmatvec=rmv, matmat=mv, rmatmat=rmv, dtype=complex)
        U, S, _ = svds(op, k=min(s + 4, min(L, K) - 1), tol=1e-12)
        U = U[:, np.argsort(-S)[:s]]
    P = 1 << int(np.ceil(np.log2(oversample * L)))
    J = 1.0 / np.maximum(L - np.sum(np.abs(sfft.fft(np.conj(U), P, axis=0)) ** 2, axis=1), 1e-300)
    w = 2 * np.pi * np.arange(P) / P                  # theta = w (mod 2 pi)
    pk = np.where((J > np.roll(J, 1)) & (J >= np.roll(J, -1)))[0]
    pk = pk[np.argsort(-J[pk])][:s]
    l = np.arange(L)
    neg_proj = lambda th: -np.sum(np.abs(U.conj().T @ np.exp(-1j * th * l)) ** 2)
    dw = 2 * np.pi / P
    est = [minimize_scalar(neg_proj, bounds=(w[p] - dw, w[p] + dw), method="bounded",
                           options=dict(xatol=1e-13)).x for p in pk]
    est = np.mod(np.asarray(est) + np.pi, 2 * np.pi) - np.pi
    return np.sort(est)


def _noise_sigma(z):
    """Relative standard deviation of a Hadamard-test sample (the number of shots is a
    common factor that does not change the least-squares solution)."""
    return np.sqrt(0.5 * (np.clip(1 - z.real ** 2, 0.05, 1) + np.clip(1 - z.imag ** 2, 0.05, 1)))


def ls_amplitudes(z, n, theta, sigma=None):
    """Real amplitudes of sum_k a_k exp(-i theta_k n) fitted to the samples z at times n."""
    w = np.ones(len(n)) if sigma is None else 1.0 / np.asarray(sigma)
    A = np.exp(-1j * np.outer(n, theta)) * w[:, None]
    b = np.asarray(z) * w
    return np.linalg.lstsq(np.vstack([A.real, A.imag]), np.concatenate([b.real, b.imag]), rcond=None)[0]

    
def ls_refine(z, n, theta0, max_shift, sigma=None):
    """Least-squares refinement of the frequencies on the measured samples (real
    amplitudes eliminated linearly, each frequency within +-max_shift of theta0)."""
    n = np.asarray(n, float)
    z = np.asarray(z, complex)
    w = np.ones_like(n) if sigma is None else 1.0 / np.asarray(sigma)
    b = np.concatenate([(z * w).real, (z * w).imag])

    def resid(th):
        A = np.exp(-1j * np.outer(n, th)) * w[:, None]
        Ar = np.vstack([A.real, A.imag])
        c = np.linalg.lstsq(Ar, b, rcond=None)[0]
        return Ar @ c - b

    th0 = np.asarray(theta0, float)
    sol = least_squares(resid, th0, bounds=(th0 - max_shift, th0 + max_shift),
                        x_scale=1.0 / max(n.max(), 1.0), xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=200)
    return np.sort(sol.x)


def _half_measurements(z_file, n_sel):
    """Measured values at t = n >= 0 from a mirrored file of length L = 2N-1 (index N-1 is
    t = 0): average of the independent values stored at t and -t (conjugated)."""
    c = (len(z_file) - 1) // 2
    n_sel = np.asarray(n_sel, dtype=int)
    return 0.5 * (np.asarray(z_file)[c + n_sel] + np.conj(np.asarray(z_file)[c - n_sel]))


def _estimate(x, z_obs, n_obs, s, N):
    """MUSIC on the recovered signal, then least-squares refinement on the samples."""
    th_music = music_theta(x, s)
    th_ls = ls_refine(z_obs, n_obs, th_music, np.pi / N, _noise_sigma(z_obs))
    return th_music, th_ls


def run_ivdst_from_file(filename, frequencies = None, samples = 50, *, stages = 1,
                        n_targets = 4, seed = None, step_size = 0.5, lam_threshold = 1e-3,
                        max_iterations = 600, tol = 1e-6, rank_cap = 20,
                        stage_max_iterations = 200, return_estimates = False,
                        hamiltonian_norm = 8, verbose = True):
    """Recover the autocorrelation function stored (mirrored, length L) in `filename`.

    frequencies: optional initial guess (Alg. 2), in radians per time step (energies divided
        by the Hamiltonian normalisation); values larger than pi are taken as energies and
        divided by `hamiltonian_norm`.
    samples: number of sampled times (stages=1), or of new samples per stage (stages > 1;
        None: n_targets log(n_targets) log(N_k) per stage, as in the paper).
    seed: seed of the random choice of the samples (None: as before, time based for
        stages=1).
    Returns (reconstructed mirrored signal of length L, sampled indices of the mirrored
    signal), plus a dict of energy estimates if return_estimates is True ('music' and
    'least_squares', in units of hamiltonian_norm * radians per step; 'amplitudes': real
    least-squares weights of the 'least_squares' frequencies; 'most_intense': the estimate
    with the largest weight)."""
    z_file = np.load(filename)
    L = len(z_file)
    c = (L - 1) // 2
    N = c + 1                                          # points with t >= 0
    if frequencies is not None:
        frequencies = np.asarray(frequencies, dtype=float)
        if np.max(np.abs(frequencies)) > np.pi:
            frequencies = frequencies / hamiltonian_norm
    kw = dict(tau=lam_threshold, step=step_size, tol=tol, rank_cap=rank_cap)
    s = int(n_targets)

    if stages <= 1:
        if seed is None:
            _, sel, _, _, non_null_indices = randomly_select_points(z_file, samples)
            n_obs = np.sort(c - np.asarray(sel, dtype=int))
        else:
            rng = np.random.default_rng(seed)
            n_obs = np.sort(rng.choice(N, size=min(samples, N), replace=False))
            non_null_indices = np.concatenate([c - n_obs, c + n_obs])
        z_obs = _half_measurements(z_file, n_obs)
        x0 = None
        if frequencies is not None:
            x0 = np.exp(-1j * np.outer(np.arange(N), frequencies)).mean(axis=1)
        x, n_it, rank = ivdst_fast(z_obs, n_obs, N, max_iter=max_iterations, x0=x0, **kw)
        if verbose:
            print(f"IVDST: {n_it} iterations, rank {rank}, {n_obs.size} samples")
        est = _estimate(x, z_obs, n_obs, s, N) if return_estimates else None
    else:
        rng = np.random.default_rng(seed)
        Ns = [int(round(N / 2.0 ** (stages - k))) for k in range(1, stages + 1)]
        Ns[-1] = N
        n_obs = np.array([], dtype=int)
        lo = 0
        for Nk in Ns:                                  # new samples only in [N_{k-1}, N_k)
            mk = samples if samples is not None else int(np.ceil(s * np.log(s) * np.log(Nk)))
            pool = np.setdiff1d(np.arange(lo, Nk), n_obs)
            n_obs = np.sort(np.concatenate([n_obs, rng.choice(pool, size=min(mk, pool.size), replace=False)]))
            lo = Nk
        z_all = _half_measurements(z_file, n_obs)
        x0, est = None, None
        if frequencies is not None:
            x0 = np.exp(-1j * np.outer(np.arange(Ns[0]), frequencies)).mean(axis=1)
        for k, Nk in enumerate(Ns):
            sel = n_obs < Nk
            nk, zk = n_obs[sel], z_all[sel]
            if k > 0:                                  # warm start from the previous stage
                th = est[1]
                a = np.linalg.lstsq(np.exp(-1j * np.outer(nk, th)), zk, rcond=None)[0]
                x0 = np.exp(-1j * np.outer(np.arange(Nk), th)) @ a
            x, n_it, rank = ivdst_fast(zk, nk, Nk, x0=x0, max_iter=max_iterations if k == 0
                                       else stage_max_iterations, **kw)
            est = _estimate(x, zk, nk, s, Nk)
            if verbose:
                print(f"IVDST stage {k + 1}/{len(Ns)}: N = {Nk}, {nk.size} samples, "
                      f"{n_it} iterations, rank {rank}")
        non_null_indices = np.concatenate([c - n_obs, c + n_obs])
    out = (conj_extend(x), non_null_indices)
    if return_estimates:
        th_music, th_ls = est
        n_fit = n_obs if stages <= 1 else nk
        z_fit = z_obs if stages <= 1 else zk
        amp = ls_amplitudes(z_fit, n_fit, th_ls, _noise_sigma(z_fit))
        out = out + (dict(music=np.sort(th_music * hamiltonian_norm),
                          least_squares=np.sort(th_ls * hamiltonian_norm),
                          amplitudes=amp,
                          most_intense=th_ls[np.argmax(amp)] * hamiltonian_norm),)
    return out

def run_ivdst(molecule, samples, steps, frequencies = None):
    if frequencies is None:
        z, T2, ni0, non_null_indices = initialization(molecule, samples, steps)
    else:
        z, T2, ni0, non_null_indices = initialization_theoretical_guess(molecule, samples, steps, frequencies)

    variables = (z, T2, ni0)

    mask = create_modified_identity_matrix(len(z), non_null_indices)

#start = time.time()

    new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence = one_step_iteration(z, mask, variables, None, 0, None, 1e-2, 1e-3)
    print("Convergence at iter. num " + str(new_iteration_numb) + " is : " + str(convergence))

    conv = convergence

    while conv > 1e-6:

        new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence = one_step_iteration(z, mask, new_variables, variables, new_iteration_numb, old_momentum_coeff, 1e-2, 1e-3)
        conv = convergence
        print("Convergence at iter. num " + str(new_iteration_numb) + " is : " + str(convergence))

    return new_variables[0], non_null_indices


def ivdst_algorithm(hadamard_signal, sampled_indices):
    z = hadamard_signal
    r0 = jnp.outer(z, jnp.conj(z))

    T0 = make_toeplitz_matrix(r0)

    ni0 = jnp.trace(T0) / jnp.shape(r0)[0]

    variables = (z, T0, ni0)
    mask = create_modified_identity_matrix(len(z), sampled_indices)

    new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence = one_step_iteration(z, mask, variables, None, 0, None, 1e-2, 5e-3)
    print("Convergence at iter. num " + str(new_iteration_numb) + " is : " + str(convergence))

    conv = convergence

    while conv > 1e-6:

        new_variables, variables, new_iteration_numb, old_momentum_coeff, convergence = one_step_iteration(z, mask, new_variables, variables, new_iteration_numb, old_momentum_coeff, 1e-2, 5e-3)
        conv = convergence
        print("Convergence at iter. num " + str(new_iteration_numb) + " is : " + str(convergence))

    return new_variables[0]
