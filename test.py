"""Quick test of the code on LiH, with the structure of test.py of the earlier code base
(compressed_qpe-main): load a noisy autocorrelation function from file, recover it from a few
random samples with the modified IVDST, once starting from the measured samples (Alg. 3) and
once from guessed frequencies (Alg. 2, "gg"), extract the energies with MUSIC, compare them with
the exact ones and plot the two MUSIC spectra.

Differences with the earlier test.py, which follow the current code:
  * energies are in Ha and the time step is the one of the system (dt = 0.25 a.u. for LiH),
    instead of the Hamiltonian divided by 8 with a unit time step;
  * the data file holds the noisy signal at t_n = n dt, n = 0..N-1 (positive times only); it
    is generated with the shot noise of the Hadamard test the first time the script runs;
  * the number of samples defaults to s log s log N (paper) instead of 10;
  * the MUSIC estimates are also refined by the least-squares fit with real amplitudes
    (the estimator used in the paper).
This is a single-stage calculation; the results of the paper use the multistage strategy
(cqpe.multistage.run_multistage).

Run from the folder that contains cqpe/:  python cqpe/test.py   (or  python -m cqpe.test)
"""
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cqpe.systems import get_system, get_dt
from cqpe.signals import autocorrelation, hadamard_estimate


###### now let's test on real data! ######

from cqpe.ivdst import ivdst


molecule = 'lih'
N = 1024          # length of the signal (points t_n = n dt)
shots = 50        # shots per sample, for the real and for the imaginary part
samples = None    # number of sampled points; None: s log s log N, as in the paper
s = 4             # number of targeted eigenvalues (GS, S1, S4, S5)
seed = 0          # random choice of the sampled points (data file: seed + 1)

spec = get_system(molecule)
dt = get_dt(molecule)

filename = f'{molecule}_hadamard_measurements_{N}_steps_{shots}_shots.npy'
if not os.path.exists(filename):
    z_exact = autocorrelation(spec.energies, spec.weights, np.arange(N) * dt)
    np.save(filename, hadamard_estimate(z_exact, shots, np.random.default_rng(seed + 1)))

z = np.load(filename)
rng = np.random.default_rng(seed)
if samples is None:
    samples = int(np.ceil(s * np.log(s) * np.log(N)))
indices = np.sort(rng.choice(N, size=samples, replace=False))

guess_freq = [-7.9, -7.7, -7.3, -7.2]                 # Ha
guess_freq = [element * dt for element in guess_freq]  # rad per time step

start = time.time()

reconstructed_signal = ivdst(z[indices], indices, N).x
reconstructed_signal_gg = ivdst(z[indices], indices, N, init='pii', guess_freqs=guess_freq).x


from cqpe.music import music_frequencies, match_errors
from cqpe.estimation import nls_refine

end = time.time()

estimated_frequencies, (x_axis, y_axis, _) = music_frequencies(reconstructed_signal, s, dt, return_spectrum=True)
estimated_frequencies_gg, (x_axis_gg, y_axis_gg, _) = music_frequencies(reconstructed_signal_gg, s, dt, return_spectrum=True)

# least-squares refinement on the measured samples (real amplitudes, each energy within
# half a frequency bin of the MUSIC estimate); sigma: variance of the Hadamard test
zs = z[indices]
sigma = np.sqrt(0.5 * (np.clip(1 - zs.real ** 2, 0.05, 1) + np.clip(1 - zs.imag ** 2, 0.05, 1)) / shots)
refined_frequencies = nls_refine(zs, indices.astype(float), estimated_frequencies * dt, sigma=sigma,
                                 max_shift=np.pi / N, amplitudes='real') / dt
refined_frequencies_gg = nls_refine(zs, indices.astype(float), estimated_frequencies_gg * dt, sigma=sigma,
                                    max_shift=np.pi / N, amplitudes='real') / dt

true_freqs = np.sort(spec.energies[spec.target_idx])   # exact (FCI) energies, Ha
# earlier test.py: true_freqs = [-7.880873948, -7.75139657, -7.32777980, -7.236480038]


def errors(estimated):
    """Errors on the eigenvalues (optimal assignment) and average error on the excitation energies."""
    error = match_errors(estimated, true_freqs)
    true_ee = true_freqs - np.min(true_freqs)
    estimated_ee = np.sort(estimated) - np.min(estimated)
    return error, np.mean(error), np.mean(abs(true_ee[1:] - estimated_ee[1:]))


error, average_error, average_error_ee = errors(estimated_frequencies)
error_gg, average_error_gg, average_error_ee_gg = errors(estimated_frequencies_gg)
error_ls, average_error_ls, average_error_ee_ls = errors(refined_frequencies)
error_ls_gg, average_error_ls_gg, average_error_ee_ls_gg = errors(refined_frequencies_gg)


print(f'{molecule}: N = {N} (T_tot = {(N - 1) * dt} a.u., T_max = {indices.max() * dt} a.u.), '
      f'{samples} samples, {shots} shots per sample')
print('exact energies:', true_freqs)
print('-------------- MUSIC -----------------')
print(estimated_frequencies)
print(error)
print(average_error)
print(average_error_ee)
print('-------------- MUSIC + least squares -----------------')
print(refined_frequencies)
print(error_ls)
print(average_error_ls)
print(average_error_ee_ls)
print('-------------- gg: MUSIC -----------------')
print(estimated_frequencies_gg)
print(error_gg)
print(average_error_gg)
print(average_error_ee_gg)
print('-------------- gg: MUSIC + least squares -----------------')
print(refined_frequencies_gg)
print(error_ls_gg)
print(average_error_ls_gg)
print(average_error_ee_ls_gg)

print(end - start)

plt.plot(x_axis, y_axis, label='initialization from the samples')
plt.plot(x_axis_gg, y_axis_gg, label='initialization from the guess (gg)')
plt.xlabel('E [Ha]')
plt.ylabel('J(E)')
plt.legend()

plt.show()
