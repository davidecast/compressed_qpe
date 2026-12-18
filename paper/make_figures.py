"""Figures, table and numbers of the revised paper, from the data files paper/data/*.h5 only
(no calculation is repeated).  Usage, from the repository root:

    python3 paper/make_figures.py [--unresolved all|nearest|hide] [--metric avg_err_ee|avg_err]

Main text (same file names as in the manuscript):
  convergence_warmstart.png        Fig. 2   IVDST convergence, cold vs warm start (LiH)
  error_EE_lih_plot_paper.png      Fig. 3   LiH: error vs total runtime and vs T_max
  error_h8_plot_paper.png          Fig. 4   H8:  error vs total runtime and vs T_max
  error_eig_lih_plot.png           as Fig. 3, average error on the eigenvalues instead of the
  error_eig_h8_plot.png            as Fig. 4,   excitation energies (additional figures)
  signal_recovery_h8.png           H8: exact z(t), measured samples and multistage recovery
                                   (one stored run, whole window; (a) Re, (b) Im)
  music_transition_plot_h8.png     Fig. 5   MUSIC imaging function for four signal lengths (H8)
  compressing_factor_plot_lih.png  Fig. 6a  compression factor vs T_max (LiH)
  compressing_factor_plot_h8.png   Fig. 6b  compression factor vs T_max (H8)
  overlap_vs_dets_plot.png         Fig. 7a  overlap of the S4 input vs number of determinants
  overlap_vs_error_plot.png        Fig. 7b  error on S4 (most intense peak) vs number of determinants
  samples_vs_determinants_plot.png Fig. 7c  samples per run vs number of determinants
Supplemental material:
  fft2music_comparison.png         FFT vs MUSIC on a recovered H8 signal (+ si_fft_music_table.tex)
  si_ls_refinement.png             MUSIC vs MUSIC + least squares (real / complex amplitudes)
  si_multistage.png                single stage vs multistage recovery
Every plotted number is also written to paper/figures/data/<figure>.csv, and the numbers
quoted in the text to paper/figures/summary.txt.

Style: no titles; panels labelled (a), (b), ... inside the axes; markers with black edges
(open symbols of the previous version are drawn with a light fill of the series colour);
figures saved at DPI dots per inch.

Conventions. Final protocol: multistage recovery + MUSIC + real-amplitude least squares.
A run is successful when every targeted eigenvalue is within 10 mHa (estimates matched to
the targets by minimum total error). Signal lengths are "resolved" from the smallest N
from which every longer signal has >= 80% successful runs. Resolved lengths: mean +- std
over the successful runs (filled symbols); fits y = a x^-b by least squares in log-log over
all successful runs at resolved lengths. Unresolved lengths (open symbols), --unresolved:
  all      median and interquartile range over all runs, same error definition (default)
  nearest  same, but each eigenvalue is compared with the closest estimate (no matching)
  hide     not shown
"""
import os, sys, json, csv, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, LogLocator, LogFormatterSciNotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from cqpe.estimation import final_amplitudes, most_intense
from cqpe.datastore import Study

DATA, FIG = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
FAIL = 1e-2
CHEM = 1.6e-3
SER = ["#1f3fdc", "#e8590c", "#12a37f"]                     # series colours (blue, orange, green)
OPT = dict(unresolved="all", metric="avg_err_ee")
SUMMARY = []
_CACHE = {}
DPI = 400
LEG = 11                                                    # legend font size
plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "xtick.labelsize": 12,
                     "ytick.labelsize": 12, "legend.fontsize": LEG,
                     "lines.markeredgecolor": "k", "lines.markeredgewidth": 0.8})


def panel_label(ax, text, x=0.025, y=0.975):
    """Panel label, e.g. '(a)', inside the axes (top left)."""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=16, fontweight="bold", ha="left", va="top",
            zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))


def headroom(ax, f=3.0):
    """Extend a log y axis upwards so that the panel label does not hide the data."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * f)


def light(color, f=0.6):
    """Colour mixed with white (fill of the symbols of unresolved signal lengths)."""
    from matplotlib.colors import to_rgb
    return tuple(1 - f * (1 - c) for c in to_rgb(color))


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    SUMMARY.append(line)


def ylab():
    return ylab_of(OPT["metric"])


def ylab_of(metric):
    return {"avg_err_ee": "Error EE [Ha]", "avg_err": "Error eigenvalues [Ha]"}[metric]


def load(study):
    """Study object (rows = list of dicts) or None if the file is missing."""
    fn = os.path.join(DATA, f"{study}.h5")
    if not os.path.exists(fn):
        return None
    if fn not in _CACHE:
        _CACHE[fn] = Study(fn)
    return _CACHE[fn]


def rows_of(study):
    st = load(study)
    return None if st is None else st.rows


def targets(study):
    st = load(study)
    return st.system(st.systems[0])["target_energies"]


# ---------------------------------------------------------------------------- figure data
class Points:
    """Collects the plotted numbers of one figure and writes them as CSV."""
    def __init__(self, name):
        self.name, self.lines = name, []

    def add(self, panel, series, x, y, lo=None, hi=None, n=None, N=None, kind=""):
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        lo = np.full(x.shape, np.nan) if lo is None else np.atleast_1d(lo)
        hi = np.full(x.shape, np.nan) if hi is None else np.atleast_1d(hi)
        n = np.full(x.shape, np.nan) if n is None else np.atleast_1d(n)
        N = np.full(x.shape, np.nan) if N is None else np.atleast_1d(N)
        for row in zip(x, y, lo, hi, n, N):
            self.lines.append([panel, series, kind] + [float(v) for v in row])

    def write(self):
        os.makedirs(os.path.join(FIG, "data"), exist_ok=True)
        with open(os.path.join(FIG, "data", self.name + ".csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["panel", "series", "kind", "x", "y", "y_low", "y_high", "n_runs", "N"])
            w.writerows(self.lines)


# ---------------------------------------------------------------------------- statistics
def ok(r, est):
    return r[f"{est}_max_err"] < FAIL


def nearest_metric(r, est, ref, metric):
    """Error with each target compared to its closest estimate (no one-to-one matching)."""
    e = np.asarray(r[f"{est}_est"], float)
    near = np.array([e[np.argmin(np.abs(e - t))] for t in ref])
    if metric == "avg_err":
        return float(np.mean(np.abs(near - ref)))
    g = np.argmin(ref)
    ee = np.abs((near - near[g]) - (ref - ref[g]))
    return float(np.mean(np.delete(ee, g)))


def success_table(rows, est="nls"):
    return {N: (sum(ok(r, est) for r in rows if r["N"] == N), sum(1 for r in rows if r["N"] == N))
            for N in sorted({r["N"] for r in rows})}


def nmin_resolved(rows, est="nls", frac=0.8):
    """Smallest N from which every longer signal has >= frac successful runs."""
    tab = success_table(rows, est)
    Ns = sorted(tab)
    good = [N for N in Ns if tab[N][0] >= frac * tab[N][1]]
    for i, N in enumerate(Ns):
        if all(M in good for M in Ns[i:]):
            return N
    return Ns[-1] + 1


def groups(rows, est, xkey, ref=None, nmin=None, metric=None):
    """Per signal length: (x, y, y_low, y_high, n, N, resolved).
    Resolved lengths: mean +- std over successful runs. Unresolved lengths: median and
    interquartile range over all runs (OPT['unresolved'] == 'all' or 'nearest')."""
    metric = metric or OPT["metric"]
    nmin = nmin_resolved(rows, "nls") if nmin is None else nmin
    out = []
    for N in sorted({r["N"] for r in rows}):
        rr = [r for r in rows if r["N"] == N]
        if N >= nmin:
            good = [r for r in rr if ok(r, est)]
            if not good:
                continue
            e = np.array([r[f"{est}_{metric}"] for r in good])
            x = np.mean([r[xkey] for r in good])
            out.append((x, e.mean(), e.mean() - e.std(), e.mean() + e.std(), len(good), N, True))
        elif OPT["unresolved"] != "hide":
            if OPT["unresolved"] == "nearest":
                e = np.array([nearest_metric(r, est, ref, metric) for r in rr])
            else:
                e = np.array([r[f"{est}_{metric}"] for r in rr])
            q1, q2, q3 = np.percentile(e, [25, 50, 75])
            out.append((np.mean([r[xkey] for r in rr]), q2, q1, q3, len(rr), N, False))
    return out


def fit(rows, est, xkey, metric=None, nmin=0):
    metric = metric or OPT["metric"]
    rr = [r for r in rows if ok(r, est) and r["N"] >= nmin and np.isfinite(r[f"{est}_{metric}"])]
    if len(rr) < 3:
        return np.nan, np.nan, np.nan
    x = np.log([r[xkey] for r in rr]); y = np.log([r[f"{est}_{metric}"] for r in rr])
    (b, la), cov = np.polyfit(x, y, 1, cov=True)
    return np.exp(la), b, np.sqrt(cov[0, 0])


def draw(ax, pts, g, panel, series, color, marker="o", ls="none", label=None, ulabel=None, ms=6):
    """Filled symbols for resolved lengths, open symbols for unresolved ones."""
    for res, lab in ((True, label), (False, ulabel)):
        sel = [p for p in g if p[6] == res]
        if not sel:
            continue
        a = np.array([p[:6] for p in sel], float)
        yerr = np.vstack([np.clip(a[:, 1] - a[:, 2], 0, None), np.clip(a[:, 3] - a[:, 1], 0, None)])
        ax.errorbar(a[:, 0], a[:, 1], yerr=yerr, fmt=marker, ls=ls if res else "none", color=color,
                    ms=ms, capsize=2, mfc=color if res else light(color), label=lab)
        pts.add(panel, series, a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5],
                "mean_std_successful" if res else f"median_iqr_all_runs_{OPT['unresolved']}")


def style(ax, xl, yl=None):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="major")
    for axis, (lo, hi) in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        if hi / lo < 30:      # less than ~1.5 decades: label the 2x and 5x minor ticks
            axis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            axis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False))
        else:
            axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xl); ax.set_ylabel(yl or ylab())


def ylim_for(gs, floor=1e-5):
    ys = [p[2] for g in gs for p in g if p[2] > 0] + [p[3] for g in gs for p in g]
    lo = min([floor] + [y for y in ys if y > 0])
    hi = max([1e-1] + ys)
    return 10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi))


def unresolved_label():
    return {"all": "not resolved: median, IQR of all runs",
            "nearest": "not resolved: closest-peak error, median, IQR",
            "hide": None}[OPT["unresolved"]]


# =========================================================================== Fig. 3 / 4
def fig_scaling(system, fname, est="nls", metric=None):
    metric = metric or OPT["metric"]
    rows = rows_of(f"{system}_multistage")
    if rows is None:
        return
    ref = targets(f"{system}_multistage")
    nmin = nmin_resolved(rows, est)
    pts = Points(os.path.splitext(fname)[0])
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    gs = []
    for ax, xkey, xl, panel in ((axs[0], "runtime", "Total Runtime", "a"),
                                (axs[1], "t_max", r"$T_{max}$ [a.u.]", "b")):
        g = groups(rows, est, xkey, ref, nmin, metric=metric)
        gs.append(g)
        draw(ax, pts, g, panel, "compressed QPE", "blue", label="Mean ± Std", ulabel=unresolved_label())
        a, b, sb = fit(rows, est, xkey, metric, nmin=nmin)
        xr = [p[0] for p in g if p[6]]
        if xr and np.isfinite(b):
            xx = np.array([min(xr), max(xr)])
            ax.plot(xx, a * xx ** b, "r--", label=f"Fit $y = a x^{{-b}}$: a={a:.3g}, b={-b:.2f}±{sb:.2f}")
            pts.add(panel, "fit", xx, a * xx ** b, kind=f"fit a={a:.6g} b={-b:.6g} sb={sb:.6g}")
        else:                          # no resolved regime (or too few points): no fit line
            tab = success_table(rows, est)
            say(f"WARNING [{fname}] {system}: no resolved regime (>= 80% successful runs for a length and "
                f"all longer ones), no fit drawn; successful runs per N: "
                + ", ".join(f"{N}:{k}/{n}" for N, (k, n) in tab.items()))
        ax.axhline(CHEM, color="gray", ls=":", lw=1, label="chemical accuracy")
        panel_label(ax, f"({panel})")
        say(f"[{fname}] {system} multistage {est} {metric}: eps ~ {xkey}^{b:.3f} +- {sb:.3f} (a={a:.3g}), "
            f"fit over N >= {nmin}")
    yl = ylim_for(gs)
    for ax, xl in ((axs[0], "Total Runtime"), (axs[1], r"$T_{max}$ [a.u.]")):
        ax.set_yscale("log"); ax.set_ylim(yl[0] / 10, yl[1] * 3); style(ax, xl, ylab_of(metric))
        lo, hi = ax.get_xlim(); ax.set_xlim(lo / 2.5, hi)        # room for the panel label
        ax.legend(loc="lower left")
    for p in gs[1]:
        if not p[6]:
            say(f"[{fname}] {system} unresolved N={p[5]} T_max={p[0]:.0f}: median {p[1]:.2e} (IQR {p[2]:.1e}-{p[3]:.1e})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=DPI); plt.close(fig)
    pts.write()


# =========================================================================== Fig. 6
def fig_compression(system, fname, panel=""):
    pts = Points(os.path.splitext(fname)[0])
    fig, ax = plt.subplots(figsize=(6, 5))
    for lab, cfg, col in (("multistage", "multistage", SER[0]), ("single stage", "single", SER[1])):
        rr = rows_of(f"{system}_{cfg}")
        if rr is None:
            continue
        Ns = sorted({r["N"] for r in rr})
        x = np.array([np.mean([r["t_max"] for r in rr if r["N"] == N]) for N in Ns])
        y = np.array([np.mean([r["cf"] for r in rr if r["N"] == N]) for N in Ns])
        e = np.array([np.std([r["cf"] for r in rr if r["N"] == N]) for N in Ns])
        ax.errorbar(x, y, yerr=e, fmt="o", color=col, label=lab)
        pts.add(panel.strip("()"), lab, x, y, y - e, y + e, [sum(r["N"] == N for r in rr) for N in Ns], Ns,
                "mean_std_all_runs")
        say(f"[{fname}] {system} {lab}: compression factor {y[0]:.3f} (T_max={x[0]:.0f}) -> {y[-1]:.4f} (T_max={x[-1]:.0f})")
    ax.axhline(0.05, color="gray", ls=":", lw=1)
    style(ax, r"$T_{max}$ [a.u.]", r"$N_{sampled}/N_{tot}$"); ax.legend()
    if panel:
        headroom(ax, 2); panel_label(ax, panel)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=DPI); plt.close(fig)
    pts.write()


# =========================================================================== Fig. 2
def fig_convergence():
    st = load("fig2_convergence")
    if st is None or "cold" not in st.run_ids:
        return
    pts = Points("convergence_warmstart")
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for lab, key, col in (("cold start (Alg. 3)", "cold", "red"), ("warm start (previous stage)", "warm", "blue")):
        d = st.arrays(key)
        c = d["conv"]
        it = np.arange(1, c.size + 1)
        axs[0].plot(it, c, "-o", lw=1.2, ms=5, markevery=20, color=col, label=lab)
        pts.add("a", key, it, c, kind="relative change of T")
        axs[1].plot(d["K"], d["err_music_K"], "o--", color=col, label=lab + ", MUSIC")
        axs[1].plot(d["K"], d["err_nls_K"], "s-", color=col, mfc="white", label=lab + ", MUSIC + least squares")
        pts.add("b", key + " MUSIC", d["K"], d["err_music_K"])
        pts.add("b", key + " MUSIC+LS", d["K"], d["err_nls_K"])
        first = lambda th: next((i + 1 for i, v in enumerate(c) if v < th), None)
        say(f"[convergence] {key}: conv after {c.size} it = {c[-1]:.2e}; first < 1e-3 at it {first(1e-3)}; "
            f"rank at K = {dict(zip(d['K'].tolist(), d['rank_K'].tolist()))}; MUSIC error at K "
            + ", ".join(f"{k}:{v:.1e}" for k, v in zip(d["K"], d["err_music_K"]))
            + "; LS " + ", ".join(f"{k}:{v:.2e}" for k, v in zip(d["K"], d["err_nls_K"])))
    r = next(x for x in st.rows if x["run_id"] == "multistage_run")
    say(f"[convergence] system {r['system']} N={r['N']} seed={r['seed']} T_max={r['t_max']:.1f} samples={r['m']}")
    axs[0].set_yscale("log"); axs[0].grid(True); axs[0].set_xlabel("iteration"); headroom(axs[0], 4)
    axs[0].set_ylabel(r"$\|T_{i+1}-T_i\|_F / \|T_i\|_F$"); axs[0].legend()
    panel_label(axs[0], "(a)"); panel_label(axs[1], "(b)")
    axs[1].axhline(CHEM, color="gray", ls=":", lw=1)
    style(axs[1], "IVDST iterations", "Error (mean over the 4 eigenvalues) [Ha]"); axs[1].legend(fontsize=LEG - 1)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "convergence_warmstart.png"), dpi=DPI); plt.close(fig)
    pts.write()


# =========================================================================== signal recovery (H8)
SIGNAL_RUN = ("h8_multistage", "h8", "N01024_seed00")     # study, system, run shown


def fig_signal():
    """Exact autocorrelation function (black), measured samples (symbols) and signal recovered
    by the multistage IVDST (red dashed) for one stored run, on the time grid t_n = n dt over the
    whole window [0, T_tot]: (a) real part, (b) imaginary part. The exact z(t) is computed from
    the stored spectrum and weights of the system."""
    study, sysn, rid = SIGNAL_RUN
    st = load(study)
    if st is None or rid not in st.run_ids:
        return
    sy = st.system(sysn)
    dt, E, w = sy["dt"], np.asarray(sy["energies"]), np.asarray(sy["weights"])
    d = st.arrays(rid)
    x = d["x_rec"]
    N = x.size
    t = np.arange(N) * dt
    z = np.exp(-1j * np.outer(t, E)) @ w
    ts, zs = d["idx"] * dt, d["z"]
    r = next(r for r in st.rows if r["run_id"] == rid)
    pts = Points("signal_recovery_h8")
    fig, axs = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for ax, (f, name), pan in zip(axs, ((np.real, "Re"), (np.imag, "Im")), "ab"):
        ax.plot(t, f(z), "k-", lw=0.8, label="exact")
        ax.plot(t, f(x), "r--", lw=0.8, label="recovered (multistage)")
        ax.plot(ts, f(zs), "o", ms=6, color=SER[0], ls="none", zorder=5, label="sampled points")
        pts.add(pan, f"{name} exact", t, f(z))
        pts.add(pan, f"{name} recovered", t, f(x))
        pts.add(pan, f"{name} samples", ts, f(zs), kind=f"{r['shots']} shots per sample")
        ax.set_xlim(-0.06 * t[-1], 1.01 * t[-1])
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.2 * (hi - lo))
        ax.set_ylabel(fr"{name} $z(t)$"); ax.grid(True)
        panel_label(ax, f"({pan})")
    axs[1].set_xlabel("t [a.u.]")
    axs[0].legend(loc="upper right", ncol=3)
    nst = [int(v) for v in d["stage_m"]] if "stage_m" in d else []
    say(f"[signal] {study}/{rid}: N={N}, dt={dt}, T_tot={t[-1]:.1f}, T_max={r['t_max']:.1f}, {zs.size} samples "
        f"(per stage {nst}), {r['shots']} shots; ||x_rec - z|| / ||z|| = "
        f"{np.linalg.norm(x - z) / np.linalg.norm(z):.2f} (weight of the targets "
        f"{np.sum(sy['target_overlaps']):.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "signal_recovery_h8.png"), dpi=DPI); plt.close(fig)
    pts.write()


# =========================================================================== Fig. 5
def fig_music():
    st = load("fig5_music")
    if st is None:
        return
    pts = Points("music_transition_plot_h8")
    fig, ax = plt.subplots(figsize=(7, 5))
    cols = SER + ["#7a3db8"]
    for k, r in enumerate(sorted(st.rows, key=lambda r: r["N"])):
        d = st.arrays(r["run_id"])
        ax.semilogy(d["E"], d["J"], color=cols[k % 4], lw=1.4, label=fr"$T_{{max}}$ = {r['t_max']:.0f} a.u.")
        pts.add("", f"N={r['N']} T_max={r['t_max']:.0f}", d["E"], d["J"], kind="J(E)")
        say(f"[music] N={r['N']} T_max={r['t_max']:.0f}: MUSIC errors {np.array2string(np.asarray(r['music_err']), precision=1)}, "
            f"+LS {np.array2string(np.asarray(r['nls_err']), precision=1)}")
    for e in targets("fig5_music"):
        ax.axvline(e, color="k", ls="--", lw=0.8)
    ax.set_xlabel("E [Ha]"); ax.set_ylabel("J(E)"); ax.legend(); ax.grid(True)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "music_transition_plot_h8.png"), dpi=DPI); plt.close(fig)
    pts.write()


# =========================================================================== Fig. 7
FIG7_GROUPS = ((128, 181, 256), (362, 512, 724), (1024, 1448, 2048))
FIG7_TOP_TICKS = (5, 10, 20, 40, 80, 200, 400, 800)      # Fig. 7b: points labelled with their overlap


def fig7_target_error(st, r):
    """Fig. 7 error: |E_S4 - most intense of the s estimates|, the most intense peak being the
    one with the largest amplitude of the final least-squares fit. Uses the stored amplitudes
    (nls_amp) when present, otherwise rebuilds them from the stored samples and estimates."""
    if "err_nls_intense" in r:
        return r["err_nls_intense"]
    d = st.arrays(r["run_id"])
    amp = d["nls_amp"] if "nls_amp" in d else final_amplitudes(d["z"], d["idx"] * r["dt"], d["nls_est"], r["shots"])
    e = float(np.atleast_1d(st.system(r["system"])["target_energies"])[0])
    return float(abs(most_intense(d["nls_est"], amp) - e))


def fig_initial_state():
    st = load("fig7_initial_state")
    if st is None:
        return
    rows = st.rows
    for r in rows:                     # error of the most intense peak (cached in the rows)
        if "err_target" not in r:
            r["err_target"] = fig7_target_error(st, r)
    nds = sorted({r["ndet"] for r in rows})
    ov = [next(r["overlap"] for r in rows if r["ndet"] == nd) for nd in nds]
    pts = Points("overlap_vs_dets_plot")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(nds, ov, "o-", color="blue"); ax.set_xscale("log"); ax.grid(True)
    pts.add("a", "overlap", nds, ov)
    ax.set_xlabel("# determinants"); ax.set_ylabel(r"$|\langle S_4 | S_{4,FCI}\rangle|^2$")
    panel_label(ax, "(a)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "overlap_vs_dets_plot.png"), dpi=DPI); plt.close(fig)
    pts.write()
    Ns_all = sorted({r["N"] for r in rows})
    grp = [tuple(N for N in g if N in Ns_all) for g in FIG7_GROUPS]
    grp = [g for g in grp if g]
    tmin, tmax = min(r["t_max"] for r in rows), max(r["t_max"] for r in rows)
    lab = fr"all signal lengths ($T_{{max}}$ = {tmin:.0f}-{tmax:.0f} a.u.)"
    for key, fname, yl, panel in (("err_target", "overlap_vs_error_plot", "Error [Ha]", "b"),
                                  ("m", "samples_vs_determinants_plot", "# samples per run", "c")):
        pts = Points(fname)
        fig, ax = plt.subplots(figsize=(5, 4))
        q = np.array([np.percentile([r[key] for r in rows if r["ndet"] == nd], [25, 50, 75]) for nd in nds])
        n = [sum(1 for r in rows if r["ndet"] == nd) for nd in nds]
        ax.errorbar(nds, q[:, 1], yerr=np.vstack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]]), fmt="o",
                    color="blue", ms=5, capsize=2)
        pts.add(panel, lab, nds, q[:, 1], q[:, 0], q[:, 2], n, kind="median_iqr_all_runs_all_lengths")
        if key == "err_target":
            ax.axhline(CHEM, color="gray", ls=":", lw=1)
            ax.set_yscale("log"); ax.set_ylim(1e-5, max(1e-2, 50 * q[:, 2].max()))
            style(ax, "# determinants", yl)
            # top axis: overlap of the input state with the exact S4 at the same points
            top = ax.twiny()
            top.set_xscale("log"); top.set_xlim(ax.get_xlim())
            sel = [k for k, nd in enumerate(nds) if nd in FIG7_TOP_TICKS]
            top.set_xticks([nds[k] for k in sel])
            top.set_xticklabels([f"{ov[k]:.2f}" for k in sel], fontsize=10)
            top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            top.set_xlabel(r"$|\langle S_4 | S_{4,FCI}\rangle|^2$")
        else:
            ax.set_xscale("log"); ax.grid(True); ax.set_xlabel("# determinants"); ax.set_ylabel(yl)
            ax.set_ylim(0, 1.2 * q[:, 2].max())                   # room for the panel label
        panel_label(ax, f"({panel})")
        fig.tight_layout(); fig.savefig(os.path.join(FIG, fname + ".png"), dpi=DPI); plt.close(fig)
        pts.write()
    say("[initial state] Fig. 7b: error of the most intense peak (largest amplitude of the final least-squares fit); "
        "'closest' = error of the estimate closest to the exact E(S4), for comparison")
    say(f"[initial state] Fig. 7b,c: median and interquartile range over {len(Ns_all)} signal lengths x {len({r['seed'] for r in rows})} seeds, "
        f"T_max = {tmin:.0f}-{tmax:.0f} a.u.")
    for nd, o in zip(nds, ov):
        rr = [r for r in rows if r["ndet"] == nd]
        e = np.array([r["err_target"] for r in rr])
        ec = np.array([r["err_nls"] for r in rr])
        miss = [r["t_max"] for r in rr if r["err_target"] >= CHEM]
        q1, q2, q3 = np.percentile(e, [25, 50, 75])
        say(f"[initial state] ndet={nd:4d} overlap={o:.3f} all lengths: LS median {q2:.1e} (IQR {q1:.1e}-{q3:.1e}), "
            f"mean {e.mean():.1e}, max {e.max():.1e}, "
            f"chem {np.mean(e < CHEM):.2f}" + (f" (misses up to T_max={max(miss):.0f})" if miss else "")
            + f"; closest: median {np.median(ec):.1e}, chem {np.mean(ec < CHEM):.2f}"
            + f", MUSIC {np.mean([r['err_music'] for r in rr]):.1e}, samples {np.mean([r['m'] for r in rr]):.0f}")
    for nd, o in zip(nds, ov):
        rr = [r for r in rows if r["ndet"] == nd]
        parts = []
        for g in grp:
            q = [r for r in rr if r["N"] in g]
            parts.append(f"N{g[0]}-{g[-1]}: LS {np.mean([r['err_target'] for r in q]):.1e} (chem {np.mean([r['err_target'] < CHEM for r in q]):.2f}),"
                         f" MUSIC {np.mean([r['err_music'] for r in q]):.1e}, samples {np.mean([r['m'] for r in q]):.0f}")
        say(f"[initial state] ndet={nd:4d} overlap={o:.3f} s={rr[0]['s']} | " + " | ".join(parts))


# =========================================================================== SI: FFT vs MUSIC
def fig_fft_music():
    st = load("si_fft_music")
    if st is None:
        return
    rows = st.rows
    big = [r for r in rows if r["seed"] == 0]
    if big:
        r = sorted(big, key=lambda r: abs(r["t_max"] - 1000))[0]
        d = st.arrays(r["run_id"])
        pts = Points("fft2music_comparison")
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.semilogy(d["E_fft"], d["F"] / d["F"].max(), "k-.", lw=1, label="FFT")
        ax.semilogy(d["E_music"], d["J"] / d["J"].max(), "r-", lw=1.2, label="MUSIC")
        pts.add("", "FFT", d["E_fft"], d["F"] / d["F"].max())
        pts.add("", "MUSIC", d["E_music"], d["J"] / d["J"].max())
        for e in targets("si_fft_music"):
            ax.axvline(e, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("E [Ha]"); ax.set_ylabel("normalised spectrum"); ax.legend(); ax.grid(True)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, "fft2music_comparison.png"), dpi=DPI); plt.close(fig)
        pts.write()
    Ns = sorted({r["N"] for r in rows})
    lines = [r"\begin{tabular}{c c c c c c}", r"\toprule",
             r"$T_{max}$ [a.u.] & & $\epsilon_{|GS\rangle}$ & $\epsilon_{|S_2\rangle}$ & $\epsilon_{|S_4\rangle}$ & $\epsilon_{|S_6\rangle}$ \\",
             r"\midrule"]
    pts = Points("si_fft_music_table")
    for N in Ns:
        rr = [r for r in rows if r["N"] == N]
        tm = np.mean([r["t_max"] for r in rr])
        for k, (key, lab) in enumerate((("fft_err", "FFT"), ("music_err", "MUSIC"), ("nls_err", "MUSIC + LS"))):
            med = np.median([np.asarray(r[key]) for r in rr], axis=0)
            first = f"{tm:.0f}" if k == 0 else ""
            lines.append(f"{first} & {lab} & " + " & ".join(f"{v:.1e}" for v in med) + r" \\")
            pts.add("", lab, [tm] * 4, med, n=[len(rr)] * 4, N=[N] * 4, kind="median error GS,S2,S4,S6")
            say(f"[fft vs music] N={N} T_max={tm:.0f} {lab}: median errors " + " ".join(f"{v:.1e}" for v in med))
        lines.append(r"\midrule" if N != Ns[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(os.path.join(FIG, "si_fft_music_table.tex"), "w").write("\n".join(lines) + "\n")
    pts.write()


# =========================================================================== SI: least squares
def fig_ls():
    have = [s for s in ("lih", "h8") if load(f"{s}_multistage") is not None]
    if not have:
        return
    shots = {M: rows_of(f"lih_shots_M{M}") for M in (30, 100, 300, 1000, 3000)}
    shots = {M: r for M, r in shots.items() if r is not None}
    ncol = len(have) + (1 if shots else 0)
    pts = Points("si_ls_refinement")
    fig, axs = plt.subplots(1, ncol, figsize=(5.6 * ncol, 4.6))
    axs = np.atleast_1d(axs)
    names = (("music", "MUSIC"), ("nlsc", "MUSIC + LS, complex amplitudes"), ("nls", "MUSIC + LS, real amplitudes"))
    for ax, sysn, lab, panel in zip(axs, have, [{"lih": "(a) LiH", "h8": "(b) H$_8$"}[s] for s in have], "ab"):
        rows = rows_of(f"{sysn}_multistage")
        nmin = nmin_resolved(rows, "nls")
        rr_res = [r for r in rows if r["N"] >= nmin]
        for k, (est, name) in enumerate(names):
            g = groups(rr_res, est, "runtime", nmin=nmin)
            draw(ax, pts, g, panel, name, SER[k], ls="-", label=name, ms=4)
            a, b, sb = fit(rows, est, "runtime", nmin=nmin)
            say(f"[LS] {sysn} multistage {name}: slope vs runtime {b:.2f}+-{sb:.2f}")
        rr = [r for r in rr_res if ok(r, "music") and ok(r, "nls")]
        q = np.array([r[f"nls_{OPT['metric']}"] / r[f"music_{OPT['metric']}"] for r in rr])
        qc = np.array([r[f"nls_{OPT['metric']}"] / r[f"nlsc_{OPT['metric']}"] for r in rr if ok(r, "nlsc")])
        say(f"[LS] {sysn} (N >= {nmin}): real LS better than MUSIC in {np.mean(q < 1):.2f} of runs, median ratio {np.median(q):.2f}; "
            f"real vs complex: better in {np.mean(qc < 1):.2f}, median ratio {np.median(qc):.2f}")
        ax.axhline(CHEM, color="gray", ls=":", lw=1)
        style(ax, "Total Runtime"); headroom(ax, 2.5); panel_label(ax, lab); ax.legend(fontsize=LEG - 1)
    if shots:
        ax = axs[-1]
        Ms = sorted(shots)
        for k, (est, name) in enumerate(names):
            m = np.array([np.mean([r[f"{est}_{OPT['metric']}"] for r in shots[M] if ok(r, est)]) for M in Ms])
            s = np.array([np.std([r[f"{est}_{OPT['metric']}"] for r in shots[M] if ok(r, est)]) for M in Ms])
            n = [sum(ok(r, est) for r in shots[M]) for M in Ms]
            ax.errorbar(Ms, m, yerr=s, fmt="o-", color=SER[k], ms=4, capsize=2, label=name)
            pts.add("c", name, Ms, m, m - s, m + s, n, kind="mean_std_successful (x = shots per sample)")
            say(f"[LS] LiH N=1024 shots sweep {name}: " + ", ".join(f"M={M}:{v:.1e} ({c}/10)" for M, v, c in zip(Ms, m, n)))
        style(ax, "shots per sample M (N = 1024)"); headroom(ax, 5); panel_label(ax, "(c) LiH")
        ax.legend(fontsize=LEG - 1)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "si_ls_refinement.png"), dpi=DPI); plt.close(fig)
    pts.write()


# =========================================================================== SI: multistage
def fig_multistage():
    have = [s for s in ("lih", "h8") if load(f"{s}_single") is not None and load(f"{s}_multistage") is not None]
    if not have:
        return
    pts = Points("si_multistage")
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.6))
    gs = []
    for sysn in have:
        name = {"lih": "LiH", "h8": "H$_8$"}[sysn]
        mk, ls = ("o", "-") if sysn == "lih" else ("s", "--")
        ref = targets(f"{sysn}_multistage")
        nmin = nmin_resolved(rows_of(f"{sysn}_multistage"), "nls")
        for j, (cfg, lab) in enumerate((("single", "single stage"), ("multistage", "multistage"))):
            rows = rows_of(f"{sysn}_{cfg}")
            tab = success_table(rows, "nls")
            Ns = sorted(tab)
            col = SER[1 - j]                  # single stage orange, multistage blue (as Fig. 6)
            sr = [100 * tab[N][0] / tab[N][1] for N in Ns]
            axs[0].plot(Ns, sr, mk + ls, color=col, label=f"{name}, {lab}")
            pts.add("a", f"{sysn} {lab}", Ns, sr, n=[tab[N][1] for N in Ns], N=Ns, kind="success rate [%]")
            say(f"[multistage] {sysn} {lab}: success " + ", ".join(f"N={N}:{tab[N][0]}/{tab[N][1]}" for N in Ns))
            for ax, xkey, panel in ((axs[1], "t_max", "b"), (axs[2], "runtime", "c")):
                # resolved = signal lengths with >= 80% successful runs for THIS strategy
                g = []
                for N in Ns:
                    sub = [r for r in rows if r["N"] == N]
                    g += groups(sub, "nls", xkey, ref, nmin=N if tab[N][0] >= 0.8 * tab[N][1] else N + 1)
                gs.append(g)
                draw(ax, pts, g, panel, f"{sysn} {lab}", col, marker=mk, ls=ls, label=f"{name}, {lab}", ms=4)
        s_rows, m_rows = rows_of(f"{sysn}_single"), rows_of(f"{sysn}_multistage")
        for xkey in ("t_max", "runtime"):
            a1, b1, _ = fit(s_rows, "nls", xkey, nmin=nmin); a2, b2, _ = fit(m_rows, "nls", xkey, nmin=nmin)
            xs = np.median([r[xkey] for r in m_rows if r["N"] >= nmin])
            say(f"[multistage] {sysn}: error ratio multistage/single at {xkey}={xs:.3g} (fits over N >= {nmin}): "
                f"{(a2 * xs ** b2) / (a1 * xs ** b1):.2f}")
        Ns = sorted({r["N"] for r in m_rows})
        say(f"[multistage] {sysn}: runtime ratio multistage/single per N "
            + ", ".join(f"{N}:{np.mean([r['runtime'] for r in m_rows if r['N']==N]) / np.mean([r['runtime'] for r in s_rows if r['N']==N]):.2f}" for N in Ns)
            + f"; mean wall time single {np.mean([r['wall'] for r in s_rows]):.1f}s, multistage {np.mean([r['wall'] for r in m_rows]):.1f}s")
    axs[0].set_xscale("log"); axs[0].set_ylim(-5, 105); axs[0].grid(True)
    ticks = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    axs[0].set_xticks(ticks); axs[0].set_xticklabels([str(t) for t in ticks])
    axs[0].xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_xlabel("signal length N"); axs[0].set_ylabel("successful runs [%]"); axs[0].legend(fontsize=LEG - 1)
    panel_label(axs[0], "(a)")
    yl = ylim_for(gs)
    for ax, xl, panel in ((axs[1], r"$T_{max}$ [a.u.]", "(b)"), (axs[2], "Total Runtime", "(c)")):
        ax.axhline(CHEM, color="gray", ls=":", lw=1)
        ax.set_yscale("log"); ax.set_ylim(yl[0], yl[1] * 3); style(ax, xl)
        lo, hi = ax.get_xlim(); ax.set_xlim(lo / 2.5, hi); panel_label(ax, panel)
    axs[1].legend(fontsize=LEG - 2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "si_multistage.png"), dpi=DPI); plt.close(fig)
    pts.write()


def fits_table():
    for s in ("lih", "h8"):
        rows = rows_of(f"{s}_multistage")
        if rows is None:
            continue
        nmin = nmin_resolved(rows, "nls")
        tab = success_table(rows, "nls")
        say(f"[fits] {s} multistage: resolved from N = {nmin}; success per N "
            + ", ".join(f"{N}:{a}/{b}" for N, (a, b) in tab.items()))
        for est in ("music", "nls"):
            for xkey in ("runtime", "t_max"):
                for metric in ("avg_err_ee", "avg_err"):
                    a, b, sb = fit(rows, est, xkey, metric, nmin=nmin)
                    say(f"[fits] {s} multistage {est} {metric} vs {xkey}: b={b:.3f}+-{sb:.3f}")
        rr = [r for r in rows if r["N"] == max(tab)]
        say(f"[fits] {s} longest signal N={max(tab)}: T_max={np.mean([r['t_max'] for r in rr]):.0f}, "
            f"mean error EE={np.mean([r['nls_avg_err_ee'] for r in rr]):.2e}, "
            f"eps*T_max={np.mean([r['nls_avg_err_ee'] for r in rr]) * np.mean([r['t_max'] for r in rr]):.3f}")


def provenance():
    for fn in sorted(os.listdir(DATA)):
        if fn.endswith(".h5"):
            st = load(fn[:-3])
            say(f"[data] {fn}: {len(st)} runs, created {st.meta['created']}, code {st.meta['code_hash']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unresolved", choices=("all", "nearest", "hide"), default="all")
    ap.add_argument("--metric", choices=("avg_err_ee", "avg_err"), default="avg_err_ee")
    a = ap.parse_args()
    OPT.update(unresolved=a.unresolved, metric=a.metric)
    os.makedirs(FIG, exist_ok=True)
    say(f"[options] unresolved={OPT['unresolved']} metric={OPT['metric']}")
    provenance()
    fig_convergence()
    fig_scaling("lih", "error_EE_lih_plot_paper.png")
    fig_scaling("h8", "error_h8_plot_paper.png")
    fig_scaling("lih", "error_eig_lih_plot.png", metric="avg_err")
    fig_scaling("h8", "error_eig_h8_plot.png", metric="avg_err")
    fits_table()
    fig_music()
    fig_signal()
    fig_compression("lih", "compressing_factor_plot_lih.png", "(a)")
    fig_compression("h8", "compressing_factor_plot_h8.png", "(b)")
    fig_initial_state()
    fig_fft_music()
    fig_ls()
    fig_multistage()
    open(os.path.join(FIG, "summary.txt"), "w").write("\n".join(SUMMARY) + "\n")
    print("figures in", FIG)
