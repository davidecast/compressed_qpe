"""Aggregate scan results, fit scaling exponents, make figures."""
import os
import sys
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

C = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#008300"]   # categorical, fixed order
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CHEM_ACC = 1.6e-3
FAIL = 1e-2          # a run "fails" if some targeted eigenvalue is off by > 10 mHa

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(tag):
    fn = os.path.join(RES, f"{tag}.pkl")
    return pickle.load(open(fn, "rb")) if os.path.exists(fn) else []


def per_N(rows, est="music", metric="avg_err"):
    Ns = sorted({r["N"] for r in rows})
    out = []
    for N in Ns:
        rr = [r for r in rows if r["N"] == N]
        e = np.array([r[f"{est}_{metric}"] for r in rr])
        mx = np.array([r[f"{est}_max_err"] for r in rr])
        ok = mx < FAIL
        out.append(dict(N=N, n=len(rr), runtime=np.mean([r["runtime"] for r in rr]),
                        t_max=np.mean([r["t_max"] for r in rr]),
                        cf=np.mean([r["cf"] for r in rr]), cf_std=np.std([r["cf"] for r in rr]),
                        med=np.median(e), q1=np.quantile(e, 0.25), q3=np.quantile(e, 0.75),
                        med_ok=np.median(e[ok]) if ok.any() else np.nan,
                        mean_ok=np.mean(e[ok]) if ok.any() else np.nan,
                        std_ok=np.std(e[ok]) if ok.any() else np.nan,
                        success=ok.mean(), chem=np.mean(mx < CHEM_ACC),
                        crb=np.median([np.mean(r["crb"]) for r in rr]),
                        wall=np.mean([r["wall"] for r in rr]),
                        t_ivdst=np.mean([r["t_ivdst"] for r in rr])))
    return out


def fit_slope(x, y, nboot=2000, rng=np.random.default_rng(0)):
    """log-log least squares slope with a bootstrap standard error (over points)."""
    x, y = np.log(np.asarray(x)), np.log(np.asarray(y))
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size < 3:
        return np.nan, np.nan, np.nan
    b, a = np.polyfit(x, y, 1)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, x.size, x.size)
        if np.unique(x[i]).size > 2:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    return b, np.std(bs), np.exp(a)


def fit_runs(rows, xkey, est="music", Nmin=0, only_ok=True):
    """Fit over individual successful runs (more honest than fitting medians)."""
    rr = [r for r in rows if r["N"] >= Nmin and (not only_ok or r[f"{est}_max_err"] < FAIL)]
    return fit_slope([r[xkey] for r in rr], [r[f"{est}_avg_err"] for r in rr])


def plot_scaling(series, xkey, fname, title, est="music", ref_slope=-1.0, xlabel=None,
                 show_crb=False, nmin_fit=None):
    """series: list of (label, rows). Median over successful runs, IQR bars."""
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for k, (lab, rows) in enumerate(series):
        st = per_N(rows, est)
        x = np.array([s[xkey] for s in st])
        ys = []
        for s in st:
            rr = [r for r in rows if r["N"] == s["N"] and r[f"{est}_max_err"] < FAIL]
            e = np.array([r[f"{est}_avg_err"] for r in rr])
            ys.append((np.median(e), np.quantile(e, .25), np.quantile(e, .75)) if e.size else (np.nan,) * 3)
        ys = np.array(ys)
        ax.errorbar(x, ys[:, 0], yerr=[ys[:, 0] - ys[:, 1], ys[:, 2] - ys[:, 0]], fmt="o-",
                    color=C[k], ms=4, capsize=2, lw=1.4, label=lab)
        if show_crb:
            ax.plot(x, [s["crb"] for s in st], ":", color=C[k], lw=1.2)
    # Heisenberg reference through the first series
    if series:
        st = per_N(series[0][1], est)
        x = np.array([s[xkey] for s in st])
        y0 = np.nanmedian([s["med_ok"] * s[xkey] ** (-ref_slope) for s in st])
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, y0 * xx ** ref_slope, "--", color=MUTED, lw=1.0,
                label=r"$\propto T^{%g}$" % ref_slope)
    ax.axhline(CHEM_ACC, color=MUTED, lw=0.8, ls="-.")
    ax.text(ax.get_xlim()[0] if False else x.min(), CHEM_ACC * 1.15, "1.6 mHa", color=MUTED, fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel or xkey); ax.set_ylabel("mean |E_est - E_FCI| over targets [Ha]")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def table(rows, est="music"):
    lines = ["   N   n   runtime     Tmax   cf     median_err  IQR                 success chem  CRB       wall"]
    for s in per_N(rows, est):
        lines.append(f"{s['N']:5d} {s['n']:2d} {s['runtime']:9.3g} {s['t_max']:7.1f} {s['cf']:.3f}  "
                     f"{s['med']:.2e}  [{s['q1']:.1e},{s['q3']:.1e}]  {s['success']:.2f}    {s['chem']:.2f}  "
                     f"{s['crb']:.2e}  {s['wall']:.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        rows = load(tag)
        print(f"== {tag} ({len(rows)} runs)")
        for est in ("music", "nls"):
            print(f"-- {est}")
            print(table(rows, est))
            for nmin in (0, 362, 1024):
                b, sb, _ = fit_runs(rows, "runtime", est, Nmin=nmin)
                bt, sbt, _ = fit_runs(rows, "t_max", est, Nmin=nmin)
                print(f"   fit N>={nmin}: eps ~ runtime^{b:.2f}+-{sb:.2f}   eps ~ Tmax^{bt:.2f}+-{sbt:.2f}")
