"""Figures for the algorithmic LaTeX report (least-squares refinement, multistage)."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib.pyplot as plt
from analyze import C, INK, MUTED, CHEM_ACC, FAIL, FIG, RES

R = pickle.load(open(os.path.join(RES, "nls_replay.pkl"), "rb"))
SQ = np.sqrt(2 / np.pi)
EST = [("music", "IVDST + MUSIC", C[0], "o"), ("nls_complex", "+ NLS, complex amplitudes", C[1], "s"),
       ("nls_real", "+ NLS, real amplitudes", C[2], "D")]


def rows(tag):
    return [r for r in R if r["tag"] == tag]


def med_curve(rr, key, xkey="runtime"):
    Ns = sorted({r["N"] for r in rr})
    x, y, lo, hi = [], [], [], []
    for N in Ns:
        a = [r for r in rr if r["N"] == N and r[f"{key}_max_err"] < FAIL]
        if len(a) < 2:
            continue
        e = np.array([r[f"{key}_avg_err"] for r in a])
        x.append(np.mean([r[xkey] for r in a])); y.append(np.median(e))
        lo.append(np.quantile(e, .25)); hi.append(np.quantile(e, .75))
    return [np.array(v) for v in (x, y, lo, hi)]


def crb_curve(rr, xkey="runtime"):
    Ns = sorted({r["N"] for r in rr})
    return (np.array([np.mean([r[xkey] for r in rr if r["N"] == N]) for N in Ns]),
            np.array([SQ * np.median([np.mean(r["crb_r"]) for r in rr if r["N"] == N]) for N in Ns]))


def style(ax):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axhline(CHEM_ACC, color=MUTED, lw=0.7, ls="-.")


# ---------------------------------------------------------------- Fig. NLS
fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))
fig.subplots_adjust(wspace=0.32)
for ax, tag, ttl in [(axs[0], "weak_ss_const100", "(a) M = 100 shots/sample, weak H4"),
                     (axs[1], "weak_ss_paperShots", r"(b) M = $\sqrt{s\log s}\,N\log N$, weak H4")]:
    rr = rows(tag)
    for key, lab, col, mk in EST:
        x, y, lo, hi = med_curve(rr, key)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk + "-", color=col, ms=4, capsize=2, lw=1.3, label=lab)
    xc, yc = crb_curve(rr)
    ax.plot(xc, yc, "--", color=INK, lw=1.0, label=r"$\sqrt{2/\pi}\,$CRB (real amplitudes)")
    style(ax); ax.set_xlabel(r"total runtime $T = M\sum_n t_n$ [a.u.]"); ax.set_title(ttl, fontsize=9, loc="left")
axs[0].set_ylabel("median mean |E - E_FCI| over 4 targets [Ha]")
axs[0].legend(fontsize=7, loc="lower left")
ax = axs[2]
Ms = [30, 100, 300, 1000, 3000]
for key, lab, col, mk in EST:
    y = [np.median([r[f"{key}_avg_err"] for r in rows(f"weak_shots{M}_N1024")]) for M in Ms]
    ax.plot(Ms, y, mk + "-", color=col, ms=4, lw=1.3, label=lab)
ax.plot(Ms, [SQ * np.median([np.mean(r["crb_r"]) for r in rows(f"weak_shots{M}_N1024")]) for M in Ms], "--", color=INK, lw=1.0)
style(ax); ax.set_xlabel("shots per sample M  (N = 1024 fixed)"); ax.set_title("(c) more shots at fixed N, weak H4", fontsize=9, loc="left")
fig.savefig(os.path.join(FIG, "alg_nls_role.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. multistage
fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.6))
fig.subplots_adjust(wspace=0.32)
ax = axs[0]
for k, (sysn, ls) in enumerate([("weak", "-"), ("strong", "--")]):
    for j, (cfg, lab) in enumerate([("ss", "single stage"), ("ms3", "3-stage")]):
        rr = rows(f"{sysn}_{cfg}_const100")
        Ns = sorted({r["N"] for r in rr})
        s = [np.mean([r["nls_real_max_err"] < FAIL for r in rr if r["N"] == N]) for N in Ns]
        ax.plot(Ns, 100 * np.array(s), "o" + ls, color=C[j], ms=4, lw=1.3, label=f"{lab}, {sysn}")
ax.set_xscale("log"); ax.set_ylim(-5, 105); ax.set_xlabel("signal length N")
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter
_t = [128, 256, 512, 1024, 2048, 4096]
ax.xaxis.set_major_locator(FixedLocator(_t)); ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in _t])); ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylabel("runs with all 4 targets < 10 mHa [%]")
ax.set_title("(a) success rate (12 runs per N)", fontsize=9, loc="left"); ax.legend(fontsize=7, loc="lower left")
for ax, xkey, xl, ttl in [(axs[1], "t_max", r"$T_{max}$ [a.u.]", "(b) error at equal circuit depth"),
                          (axs[2], "runtime", r"total runtime $T$ [a.u.]", "(c) error at equal total runtime")]:
    for k, (sysn, mk) in enumerate([("weak", "o"), ("strong", "s")]):
        for j, (cfg, lab) in enumerate([("ss", "single stage"), ("ms3", "3-stage")]):
            x, y, lo, hi = med_curve(rows(f"{sysn}_{cfg}_const100"), "nls_real", xkey)
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=mk + ("-" if sysn == "weak" else "--"), color=C[j], ms=4,
                        capsize=2, lw=1.2, mfc=C[j] if sysn == "weak" else "white", label=f"{lab}, {sysn}")
    style(ax); ax.set_xlabel(xl); ax.set_title(ttl, fontsize=9, loc="left")
axs[1].set_ylabel("median mean error, NLS (real) [Ha]"); axs[1].legend(fontsize=7, loc="lower left")
fig.savefig(os.path.join(FIG, "alg_multistage.png")); plt.close(fig)
print("ok")
