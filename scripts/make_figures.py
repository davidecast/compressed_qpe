"""All figures of the rerun report (reads results/*.pkl, writes figures/*.png)."""
import os, sys, json, pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib.pyplot as plt
from analyze import load, per_N, fit_runs, C, INK, MUTED, GRID, CHEM_ACC, FAIL, FIG, RES

SQ2PI = np.sqrt(2 / np.pi)     # E|e| = sqrt(2/pi) sigma for Gaussian errors


def _series_stats(rows, xkey, est):
    st = per_N(rows, est)
    x, med, lo, hi, crb, succ = [], [], [], [], [], []
    for s in st:
        rr = [r for r in rows if r["N"] == s["N"] and r[f"{est}_max_err"] < FAIL]
        e = np.array([r[f"{est}_avg_err"] for r in rr])
        x.append(s[xkey]); succ.append(s["success"]); crb.append(s["crb"])
        if e.size:
            med.append(np.median(e)); lo.append(np.quantile(e, .25)); hi.append(np.quantile(e, .75))
        else:
            med.append(np.nan); lo.append(np.nan); hi.append(np.nan)
    return [np.array(v) for v in (x, med, lo, hi, crb, succ)]


def scaling_panel(ax, series, xkey, est="music", crb=True, ref=-1.0, mark_fail=True):
    """Median over successful runs (IQR bars); open marker = some run failed (>10 mHa)."""
    for k, (lab, rows, col) in enumerate(series):
        if not rows:
            continue
        x, med, lo, hi, cr, succ = _series_stats(rows, xkey, est)
        b, sb, _ = fit_runs(rows, xkey, est)
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o-", color=col, ms=4, capsize=2,
                    lw=1.4, label=f"{lab}  (slope {b:.2f}±{sb:.2f})")
        if mark_fail:
            bad = (succ < 1) & np.isfinite(med)
            ax.plot(x[bad], med[bad], "o", ms=6, mfc="white", mec=col, mew=1.3, zorder=5)

        if crb:
            ax.plot(x, SQ2PI * cr, ":", color=col, lw=1.1)
    if ref is not None and series and series[0][1]:
        x, med, *_ = _series_stats(series[0][1], xkey, est)
        g = np.isfinite(med)
        a = np.exp(np.median(np.log(med[g]) - ref * np.log(x[g])))
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, a * xx ** ref, "--", color=MUTED, lw=1.0, label=fr"$\propto x^{{{ref:g}}}$")
    ax.axhline(CHEM_ACC, color=MUTED, lw=0.7, ls="-.")
    ax.set_xscale("log"); ax.set_yscale("log")


def fig_scaling(system, tags, labels, fname, title):
    series = [(lab, load(t), C[k]) for k, (t, lab) in enumerate(zip(tags, labels))]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for ax, xkey, xl in [(axs[0], "runtime", "total runtime  T = M Σ t_n  [a.u.]"),
                         (axs[1], "t_max", r"$T_{max}$  [a.u.]")]:
        scaling_panel(ax, series, xkey)
        ax.set_xlabel(xl)
        ax.legend(fontsize=6.5, loc="lower left")
    axs[0].set_ylabel("median of mean |E - E_FCI| over 4 targets [Ha]")
    fig.suptitle(title, fontsize=9, x=0.01, ha="left", color=INK)
    fig.subplots_adjust(top=0.84)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_estimators(tags, labels, fname, title, xkey="runtime", xl="total runtime  T = M Σ t_n  [a.u.]"):
    series = [(lab, load(t), C[k]) for k, (t, lab) in enumerate(zip(tags, labels))]
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    for ax, est, ttl in [(axs[0], "music", "IVDST + MUSIC"), (axs[1], "nls", "IVDST + MUSIC + NLS refinement")]:
        scaling_panel(ax, series, xkey, est=est)
        ax.set_xlabel(xl); ax.set_title(ttl, fontsize=8, loc="left", color=INK)
        ax.legend(fontsize=6.5, loc="lower left")
    axs[0].set_ylabel("median of mean |E - E_FCI| over 4 targets [Ha]")
    fig.suptitle(title, fontsize=9, x=0.01, ha="left", color=INK)
    fig.subplots_adjust(top=0.84)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_compression():
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    for ax, sysn, ttl in [(axs[0], "weak", "H4 weak (rectangle)"), (axs[1], "strong", "H4 strong (square)")]:
        for k, (tag, lab) in enumerate([(f"{sysn}_ss_const100", "single stage"),
                                         (f"{sysn}_ms3_const100", "3-stage")]):
            st = per_N(load(tag))
            if not st:
                continue
            ax.errorbar([s["t_max"] for s in st], [s["cf"] for s in st], yerr=[s["cf_std"] for s in st],
                        fmt="o-", color=C[k], ms=4, capsize=2, label=lab)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$T_{max}$ [a.u.]"); ax.set_title(ttl, fontsize=9, loc="left")
    axs[0].set_ylabel(r"compression factor $N_{sampled}/N$"); axs[0].legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig6_compression.png")); plt.close(fig)


def fig_shots():
    Ms = [10, 30, 100, 300, 1000, 3000]
    rows = {M: load(f"weak_shots{M}_N1024") for M in Ms}
    Ms = [M for M in Ms if rows[M]]
    if not Ms:
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    for est, col, lab in [("music", C[0], "IVDST+MUSIC"), ("nls", C[1], "+NLS")]:
        med = [np.median([r[f"{est}_avg_err"] for r in rows[M]]) for M in Ms]
        q1 = [np.quantile([r[f"{est}_avg_err"] for r in rows[M]], .25) for M in Ms]
        q3 = [np.quantile([r[f"{est}_avg_err"] for r in rows[M]], .75) for M in Ms]
        b, sb, _ = fit_runs(sum((rows[M] for M in Ms if M >= 30), []), "shots", est)
        ax.errorbar(Ms, med, yerr=[np.subtract(med, q1), np.subtract(q3, med)], fmt="o-", color=col,
                    ms=4, capsize=2, label=f"{lab} (slope {b:.2f}±{sb:.2f}, M≥30)")
    crb = [SQ2PI * np.median([np.mean(r["crb"]) for r in rows[M]]) for M in Ms]
    ax.plot(Ms, crb, ":", color=MUTED, label="√(2/π)·CRB")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("shots per sample M (N = 1024 fixed)"); ax.set_ylabel("median mean error [Ha]")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig_shots_fixedN.png")); plt.close(fig)


def fig_tau():
    taus = [1e-4, 1e-3, 1e-2, 1e-1]
    if not load("weak_tau0.001_bal1_N1024"):
        return
    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    for k, (bal, lab) in enumerate([(1, "balanced init"), (0, "paper init (t0 = Tr T0/N)")]):
        med, succ, tt = [], [], []
        for tau in taus:
            rr = load(f"weak_tau{tau:g}_bal{bal}_N1024")
            if not rr:
                continue
            tt.append(tau)
            med.append(np.median([r["music_avg_err"] for r in rr]))
            succ.append(np.mean([r["music_max_err"] < FAIL for r in rr]))
        ax.plot(tt, med, "o-", color=C[k], ms=4, label=lab)
        for t_, m_, s_ in zip(tt, med, succ):
            ax.annotate(f"{int(100 * s_)}%", (t_, m_), textcoords="offset points", xytext=(3, 4), fontsize=6, color=C[k])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"shrinkage threshold $\tau$")
    ax.set_ylabel("median mean error [Ha] (N = 1024, M = 100)"); ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig_tau.png")); plt.close(fig)


def fig_eigen_gap():
    fn = os.path.join(RES, "eigen_gap.pkl")
    if not os.path.exists(fn):
        return
    rows = pickle.load(open(fn, "rb"))
    Ns = sorted({r["N"] for r in rows})
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for j in range(8):
        y = [np.median([r["eig"][j] for r in rows if r["N"] == N]) for N in Ns]
        ax.plot(Ns, y, "o-" if j < 4 else "s--", color=C[0] if j < 4 else C[1], ms=3, lw=1.0,
                label=("eigenvalues 1-4 (signal)" if j == 0 else "eigenvalues 5-8" if j == 4 else None))
    ax.axhline(1e-3, color=MUTED, ls="-.", lw=0.8)
    ax.text(Ns[-1], 1.4e-3, r"$\tau = 10^{-3}$", fontsize=7, color=MUTED, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("signal length N"); ax.set_ylabel("eigenvalues of recovered T(u)")
    from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter
    ax.xaxis.set_major_locator(FixedLocator(Ns)); ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in Ns]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title("H4 weak, M = 100: median over 3 runs", fontsize=8, loc="left", color=INK)
    ax.legend(fontsize=7, loc="center left")
    fig.savefig(os.path.join(FIG, "fig_eigen_gap.png")); plt.close(fig)


def fig2():
    fn = os.path.join(RES, "fig2_convergence.pkl")
    if not os.path.exists(fn):
        return
    d = pickle.load(open(fn, "rb"))
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for k, (lab, key) in enumerate([("Alg. 3 (zero-filled samples)", "alg3"), ("Alg. 2 (PII, 0.01-0.1 Ha guesses)", "pii")]):
        axs[0].semilogy(np.arange(1, len(d[key]["conv"]) + 1), d[key]["conv"], color=C[k], lw=1.0, label=lab)
        K, e = zip(*d[key]["err_vs_iter"])
        axs[1].loglog(K, e, "o-", color=C[k], ms=4, label=lab)
    axs[0].set_xlabel("iteration"); axs[0].set_ylabel(r"$\|T_{i+1}-T_i\|_F/\|T_i\|_F$")
    axs[1].set_xlabel("iterations"); axs[1].set_ylabel("mean error of 4 eigenvalues [Ha]")
    axs[1].axhline(CHEM_ACC, color=MUTED, ls="-.", lw=0.7)
    axs[0].legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig2_convergence.png")); plt.close(fig)


def fig5():
    fn = os.path.join(RES, "fig5_music_h4_strong.pkl")
    if not os.path.exists(fn):
        return
    d = pickle.load(open(fn, "rb"))
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    for k, (N, c) in enumerate(sorted(d["curves"].items())):
        ax.semilogy(c["E"], c["J"], color=C[k], lw=1.1, label=fr"N={N} ($T_{{max}}$={c['t_max']:.0f} a.u.)")
    for e in d["targets"]:
        ax.axvline(e, color=MUTED, ls="--", lw=0.7)
    ax.set_xlim(d["targets"].min() - 0.08, d["targets"].max() + 0.08)
    ax.set_xlabel("E [Ha]"); ax.set_ylabel("MUSIC imaging function J(E)"); ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig5_music_resolution.png")); plt.close(fig)


def fig7():
    fn = os.path.join(RES, "fig7_initial_state.pkl")
    if not os.path.exists(fn):
        return
    rows = pickle.load(open(fn, "rb"))
    nds = sorted({r["ndet"] for r in rows})
    ov = [rows[[r["ndet"] for r in rows].index(nd)]["overlap"] for nd in nds]
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.2))
    fig.subplots_adjust(wspace=0.38)
    axs[0].plot(nds, ov, "o-", color=C[0], ms=4); axs[0].set_xscale("log")
    axs[0].set_xlabel("determinants in input state"); axs[0].set_ylabel(r"$|\langle\psi_{in}|S_5\rangle|^2$")
    for k, N in enumerate(sorted({r["N"] for r in rows})):
        med = [np.median([r["err"] for r in rows if r["ndet"] == nd and r["N"] == N]) for nd in nds]
        lo = [np.quantile([r["err"] for r in rows if r["ndet"] == nd and r["N"] == N], .25) for nd in nds]
        hi = [np.quantile([r["err"] for r in rows if r["ndet"] == nd and r["N"] == N], .75) for nd in nds]
        axs[1].errorbar(ov, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt="o-", color=C[k], ms=4, capsize=2, label=f"N={N}")
        rt = [np.mean([r["runtime"] for r in rows if r["ndet"] == nd and r["N"] == N]) for nd in nds]
        axs[2].plot(ov, rt, "o-", color=C[k], ms=4, label=f"N={N}")
    axs[1].axhline(CHEM_ACC, color=MUTED, ls="-.", lw=0.7)
    axs[1].set_yscale("log"); axs[1].set_xlabel("overlap with target"); axs[1].set_ylabel("|E - E_FCI(S5)| [Ha]"); axs[1].legend(fontsize=7, loc="lower left")
    axs[2].set_yscale("log"); axs[2].set_xlabel("overlap with target"); axs[2].set_ylabel("total runtime [a.u.]")
    fig.savefig(os.path.join(FIG, "fig7_initial_state.png")); plt.close(fig)


def fig8():
    fn = os.path.join(RES, "fig8_fft_music_h4_strong.pkl")
    if not os.path.exists(fn):
        return
    d = pickle.load(open(fn, "rb"))
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    sel = (d["E_music"] > d["E_fft"].min()) & (d["E_music"] < d["E_fft"].max())
    ax.semilogy(d["E_music"][sel], d["J"][sel] / d["J"][sel].max(), color=C[1], lw=1.1, label="MUSIC J(E) (normalised)")
    ax.semilogy(d["E_fft"], d["F"] / d["F"].max(), color=C[0], lw=1.0, ls="-.", label="|FFT| of recovered signal (normalised)")
    for e in d["targets"]:
        ax.axvline(e, color=MUTED, ls="--", lw=0.7)
    ax.set_xlim(d["targets"].min() - 0.15, d["targets"].max() + 0.15)
    ax.set_xlabel("E [Ha]"); ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "fig8_fft_vs_music.png")); plt.close(fig)


def fig9():
    series = [("Alg. 3 init", load("weak_fig9_zero"), C[0]), ("PII init (Alg. 2)", load("weak_fig9_pii"), C[1])]
    if not series[0][1]:
        return
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
    for ax, xkey, xl in [(axs[0], "t_max", r"$T_{max}$ [a.u.]"), (axs[1], "runtime", "total runtime [a.u.]")]:
        scaling_panel(ax, series, xkey, crb=False, ref=None)
        ax.set_xlabel(xl); ax.legend(fontsize=7)
    axs[0].set_ylabel("median mean error [Ha]")
    fig.savefig(os.path.join(FIG, "fig9_pii_vs_alg3.png")); plt.close(fig)


def fig_benchmark():
    fn = os.path.join(RES, "benchmark.json")
    if not os.path.exists(fn):
        return
    d = json.load(open(fn))
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    rows = d["ivdst"]
    for k, (key, lab) in enumerate([("orig", "original (jax/numba)"), ("dense", "new, dense"),
                                     ("fft", "new, FFT/Lanczos (first 20 it.)"), ("fft_late", "new, FFT/Lanczos (steady state)")]):
        xs = [r["N"] for r in rows if key in r]; ys = [r[key] for r in rows if key in r]
        axs[0].loglog(xs, ys, "o-", color=C[k], ms=4, label=lab)
    axs[0].set_xlabel("N"); axs[0].set_ylabel("seconds per IVDST iteration"); axs[0].legend(fontsize=7)
    rows = d["music"]
    for k, (key, lab) in enumerate([("orig", "original MUSIC"), ("new", "new MUSIC")]):
        xs = [r["N"] for r in rows if key in r]; ys = [r[key] for r in rows if key in r]
        axs[1].loglog(xs, ys, "o-", color=C[k], ms=4, label=lab)
    axs[1].set_xlabel("N"); axs[1].set_ylabel("seconds per MUSIC call"); axs[1].legend(fontsize=7)
    from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter
    for ax in axs:
        ticks = [128, 256, 512, 1024, 2048, 4096]
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
    fig.savefig(os.path.join(FIG, "fig_benchmark.png")); plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8})
    fig_scaling("weak", ["weak_ss_const100", "weak_ms3_const100"], ["single stage", "3-stage"],
                "fig3_weak_scaling.png", "H4 rectangle 1.0×1.5 Å (weak correlation), 6-31G, GS+S1+S2+S3, M = 100 shots/sample")
    fig_scaling("strong", ["strong_ss_const100", "strong_ms3_const100"], ["single stage", "3-stage"],
                "fig4_strong_scaling.png", "H4 square 2.0 Å (strong correlation), 6-31G, GS+S1+S2+S3, M = 100 shots/sample")
    fig_scaling("strongnd2", ["strongnd2_ss_const100", "strongnd2_ms3_const100"], ["single stage", "3-stage"],
                "fig4b_strong_lowoverlap_scaling.png", "H4 square 2.0 Å, input from 2 determinants per state (total overlap 0.65), M = 100")
    fig_estimators(["weak_ss_const100", "weak_ss_log", "weak_ss_paperShots"],
                ["M = 100 (constant)", "M = 11.1 ln N (previous scripts)", r"M = $\sqrt{s\log s}\,N\log N$ (paper)"],
                "fig_shot_rules_weak.png", "Shot-allocation rules, H4 weak, single-stage uniform sampling")
    fig_estimators(["strong_ss_const100", "strong_ss_log", "strong_ss_paperShots"],
                ["M = 100 (constant)", "M = 11.1 ln N (previous scripts)", r"M = $\sqrt{s\log s}\,N\log N$ (paper)"],
                "fig_shot_rules_strong.png", "Shot-allocation rules, H4 strong, single-stage uniform sampling")
    fig_scaling("weak", ["weak_ss_const100", "weak_gauss05_const100", "weak_gauss025_const100", "weak_ms3_const100", "weak_ms3_const100_m120"],
                ["uniform", "half-Gaussian, width 0.5 N", "half-Gaussian, width 0.25 N", "3-stage, s log s log N_k per stage", "3-stage, 40 per stage (fixed)"],
                "fig_sampling_weak.png", "Sampling strategies, H4 weak, M = 100")
    fig_scaling("strong", ["strong_ss_const100", "strong_gauss05_const100", "strong_ms3_const100"],
                ["uniform", "half-Gaussian, width 0.5 N", "3-stage, s log s log N_k per stage"],
                "fig_sampling_strong.png", "Sampling strategies, H4 strong, M = 100")
    fig_compression(); fig_shots(); fig_tau(); fig_eigen_gap(); fig2(); fig5(); fig7(); fig8(); fig9(); fig_benchmark()
    print("figures written to", FIG)
