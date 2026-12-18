"""Markdown table of scaling exponents for the report."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from analyze import load, fit_runs, FAIL

ROWS = [("weak_ss_const100", "Weak", "M = 100", "uniform, 1 stage"),
        ("weak_ms3_const100", "Weak", "M = 100", "3-stage"),
        ("weak_ms3_const100_m120", "Weak", "M = 100", "3-stage, 120 samples (fixed)"),
        ("weak_gauss05_const100", "Weak", "M = 100", "half-Gaussian 0.5 N"),
        ("weak_gauss025_const100", "Weak", "M = 100", "half-Gaussian 0.25 N"),
        ("weak_ss_log", "Weak", "M = 11.1 ln N", "uniform, 1 stage"),
        ("weak_ss_paperShots", "Weak", "M = sqrt(s log s) N log N", "uniform, 1 stage"),
        ("strong_ss_const100", "Strong", "M = 100", "uniform, 1 stage"),
        ("strong_ms3_const100", "Strong", "M = 100", "3-stage"),
        ("strong_gauss05_const100", "Strong", "M = 100", "half-Gaussian 0.5 N"),
        ("strong_ss_log", "Strong", "M = 11.1 ln N", "uniform, 1 stage"),
        ("strong_ss_paperShots", "Strong", "M = sqrt(s log s) N log N", "uniform, 1 stage"),
        ("strongnd2_ss_const100", "Strong, overlap 0.65", "M = 100", "uniform, 1 stage, s = 9"),
        ("strongnd2_ms3_const100", "Strong, overlap 0.65", "M = 100", "3-stage, s = 9")]


def prod(rows, N, est):
    rr = [x for x in rows if x["N"] == N and x[f"{est}_max_err"] < FAIL]
    return np.median([x[f"{est}_avg_err"] * x["runtime"] for x in rr]) if rr else np.nan


print("| System | Shots/sample | Sampling | Runs | Success, N >= 181 | Slope vs T, MUSIC | Slope vs T, +NLS | eps*T at N=256 / 4096, +NLS [Ha a.u.] |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for tag, sysn, shots, samp in ROWS:
    r = load(tag)
    if not r:
        continue
    b, sb, _ = fit_runs(r, "runtime", "music")
    bn, sbn, _ = fit_runs(r, "runtime", "nls")
    succ = np.mean([x["music_max_err"] < FAIL for x in r if x["N"] >= 181])
    nrep = len(r) // len({x["N"] for x in r})
    print(f"| {sysn} | {shots} | {samp} | {len(r)} ({nrep}/N) | {100*succ:.0f}% | {b:.2f} ± {sb:.2f} | {bn:.2f} ± {sbn:.2f} | {prod(r,256,'nls'):.0f} / {prod(r,4096,'nls'):.0f} |")
