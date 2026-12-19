"""Panels of the figures.  Each function draws one panel for one model case from the
result files (data/results/<case>_*.csv, .npz), either in a figure of its own (as shown in the
notebooks) or in given axes.  compose.py draws the figures of the paper, each as one
matplotlib figure as wide as the text, with these functions."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PANEL = (2.4, 1.9)           # inches, a panel shown on its own in a notebook
STATE_ORDER = ["near cycle", "moderate", "farther", "far"]
STATE_LABEL = {"near cycle": "near"}     # names of the states in the paper (legends)
# categorical slots 1, 2, 3, 7 of the reference palette, with markers as secondary encoding
STATE_STYLE = {
    "near cycle": dict(color="#257de0", marker="o"),
    "moderate": dict(color="#f47230", marker="s"),
    "farther": dict(color="#00b894", marker="^"),
    "far": dict(color="#6a4ce2", marker="D"),
}
INK = "#191919"
REF = dict(color=INK, linestyle=(0, (1.0, 1.6)), linewidth=1.15)      # predicted rates: dotted, black
SECOND = "-."                       # remainder after the second-order term
LATERAL = (0, (5.0, 1.5))           # y-dependent part of the remainder (rectangle)
CASE_TITLE = {"SL": "SL", "FHN-II": "FHN", "Bruss-I": r"Bruss ($L=9$)",
              "FHN-I": r"FHN-I, $\epsilon=0.0295$", "Bruss-II": r"Bruss ($L=20$)"}
# defaults of the panels (number of periods or returns shown)
PHASE_NMAX = {"SL": 16, "FHN-I": 30, "FHN-II": 40, "Bruss-I": 24, "Bruss-II": 60}
AMPLITUDE_MMAX = {"SL": 24}
CASE_TITLE.update({"SL-2D": r"SL ($\pi\times 2$)", "FHN-II-2D": r"FHN ($80\times 13.3$)",
                   "Bruss-I-2D": r"Bruss ($9\times 6$)", "Bruss-II-2D": r"Bruss ($20\times 13$)"})
PHASE_NMAX.update({"SL-2D": 16, "FHN-II-2D": 40, "Bruss-I-2D": 24, "Bruss-II-2D": 60})
AMPLITUDE_MMAX.update({"SL-2D": 24})
# second-order profile: names of the two components
COMPONENTS = {"SL": ("Re", "Im"), "SL-2D": ("Re", "Im")}
COMP_STYLE = [dict(color=INK), dict(color="#8c8c8c")]
# Floquet vector and covector at three phases (a sequence, not states: other colours)
PHASE_STYLE = [dict(color=INK, ls="-"), dict(color="#6a4ce2", ls="-"), dict(color="#ec4647", ls="--")]


def setup_style():
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)   # font subsetting notes when saving PDF
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0, "axes.titlepad": 3.5,
        "lines.linewidth": 1.0, "lines.markersize": 3.0, "axes.grid": False,
        "legend.frameon": False, "legend.handlelength": 2.2, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.3, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.3,
        "legend.borderpad": 0.2,
        "savefig.dpi": 300, "figure.dpi": 150, "axes.edgecolor": "0.3", "pdf.fonttype": 42,
        "axes.labelcolor": INK, "xtick.color": "0.3", "ytick.color": "0.3", "xtick.labelcolor": INK,
        "ytick.labelcolor": INK, "text.color": INK,
    })


def save(fig, name, figdir="figures"):
    figdir = Path(figdir); figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(figdir / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    return figdir / f"{name}.pdf"


def _load(case, name, resdir):
    return pd.read_csv(Path(resdir) / f"{case}_{name}.csv")


def _axes(ax, size=PANEL):
    if ax is None:
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        return fig, ax
    return ax.figure, ax


def _title(ax, case):
    ax.set_title(CASE_TITLE.get(case, case))


def _ref_line(ax, x0, y0, factor, x1, scale=3.0):
    xs = np.array([x0, x1])
    ax.semilogy(xs, scale * y0 * factor ** (xs - x0), **REF)


def _ref(ax, x, y, factor, x0=2, floor=1e-14, scale=3.0, **kw):
    """Reference line factor^(x - x0), anchored (times scale) at the curve value at x0."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    i0 = int(np.argmin(np.abs(x - x0))); y0 = y[i0]
    if not (np.isfinite(y0) and y0 > 0):
        return
    x1 = min(x.max(), x[i0] + np.log(floor / y0) / np.log(factor))
    xs = np.array([x[i0], x1])
    st = dict(REF); st.update(kw)
    ax.semilogy(xs, scale * y0 * factor ** (xs - x[i0]), **st)


# ---------------------------------------------------------------------------
# legend entries; the figures of the paper show them below the panels
def state_handles(states=STATE_ORDER, line=True):
    return [Line2D([0], [0], color=STATE_STYLE[s]["color"], marker=STATE_STYLE[s]["marker"],
                   lw=1.0 if line else 0, ls="-" if line else "none", ms=3.4, label=STATE_LABEL.get(s, s))
            for s in states]


def style_handle(label, ls="-", marker=None, open_marker=False, color=INK, **_):
    return Line2D([0], [0], color=color, ls=ls, lw=1.0, marker=marker, ms=3.4,
                  mfc="white" if open_marker else color, mew=0.7, label=label)


def ref_handle(label="predicted"):
    return Line2D([0], [0], label=label, **REF)


LEGENDS = {
    "phase": lambda: state_handles() + [style_handle("linear isochron", "-", "o"),
                                        style_handle("probe-section returns", "--", "o", True), ref_handle()],
    "amplitude": lambda: state_handles() + [style_handle("quadratic seed", "-", "o"),
                                            style_handle("linear seed", "--", "o", True), ref_handle()],
    "section": lambda: state_handles() + [ref_handle()],
    "expansion": lambda: state_handles(line=False) + [style_handle("deviation", "-", "o"),
                                                      style_handle("remainder", "--", "o", True),
                                                      style_handle(r"remainder after $e^{2\lambda_\star t}\psi^2 w$", SECOND),
                                                      ref_handle()],
    "states": lambda: state_handles(),
    "mean": lambda: state_handles() + [ref_handle()],
    "corollary": lambda: [style_handle("equal phase and amplitude", "-", color="#257de0"),
                          style_handle(r"equal phase, $\psi_2\neq\psi_1$", "--", color="#f47230"),
                          ref_handle()],
}


def legend_strip(kind="states", width=6.5):
    """The legend of a set of panels as a figure of its own (shown in the notebooks below the panels)."""
    h = LEGENDS[kind]()
    fig = plt.figure(figsize=(width, 0.3))
    fig.legend(handles=h, loc="center", ncol=len(h) if len(h) <= 7 else (len(h) + 1) // 2)
    if len(h) > 7:
        fig.set_size_inches(width, 0.45)
    return fig


# ---------------------------------------------------------------------------
def spectrum(case, resdir, ax=None, nshow=12):
    """Floquet multipliers in the complex plane, with the circles |z| = a, a^2."""
    df = _load(case, "E1_multipliers", resdir).head(nshow)
    fig, ax = _axes(ax)
    a = df.modulus.values[1] if abs(df.re.values[0] - 1) < 1e-6 else df.modulus.values[0]
    t = np.linspace(0, 2 * np.pi, 400)
    for r, ls in [(1, "-"), (a, "--"), (a * a, ":")]:
        ax.plot(r * np.cos(t), r * np.sin(t), color="0.6", lw=0.6, ls=ls)
    ax.plot(df.re, df.im, "o", color="#257de0", ms=3.0)
    ax.set_aspect("equal"); ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08)
    ax.set_xlabel(r"Re $\mu$"); ax.set_ylabel(r"Im $\mu$"); _title(ax, case)
    return fig


SPACETIME = {"SL": (r"$\arg W-\langle\arg W\rangle$", "RdBu_r"), "FHN-I": ("$u$", "viridis"),
             "FHN-II": ("$u$", "viridis"), "Bruss-I": (r"$u-\langle u\rangle$", "RdBu_r"),
             "Bruss-II": (r"$u-\langle u\rangle$", "RdBu_r")}


def spacetime(case, t, x, U, ax=None, label=None, cmap=None, T=None, cax=None):
    """Space-time plot; with cax, a horizontal colour bar in cax (below the panel)."""
    fig, ax = _axes(ax)
    label = SPACETIME[case][0] if label is None else label; cmap = cmap or SPACETIME[case][1]
    tt = t / T if T else t
    kw = {}
    if cmap in ("RdBu_r", "RdBu", "coolwarm", "seismic", "bwr"):     # signed field: white = 0
        vmax = float(np.nanmax(np.abs(U))); kw = dict(vmin=-vmax, vmax=vmax)
    im = ax.pcolormesh(x, tt, U, shading="auto", cmap=cmap, rasterized=True, **kw)
    if cax is None:
        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    else:                                       # vertical bar in the given axes
        cb = fig.colorbar(im, cax=cax)
        cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    cb.ax.tick_params(width=0.4, length=2.0, pad=1.5)
    cb.outline.set_linewidth(0.5)
    if label and cax is not None:              # composed figures: quantity above the bar
        cb.ax.set_title(label, fontsize=7, pad=3.0)
    elif label:
        cb.set_label(label, labelpad=1.5)
    ax.set_xlabel("$x$"); ax.set_ylabel("$t/T$" if T else "$t$"); _title(ax, case)
    return fig


def multipliers_overview(rows, ax=None):
    """Moduli of the leading transverse multipliers of several cases.
    rows: list of (name, moduli, a, rho_f) or (name, moduli, a, rho_f, l); with l (index of the
    mode cos(l pi y/Ly) on a rectangle) the modes with l >= 1 are drawn as crosses."""
    fig, ax = _axes(ax)
    for i, row in enumerate(rows):
        name, mods, a, rho = row[:4]
        mods = np.asarray(mods)
        ly = np.asarray(row[4]) if len(row) > 4 else np.zeros(len(mods), int)
        ax.semilogy([i] * int((ly == 0).sum()), mods[ly == 0], "_", color="0.45", ms=12, mew=0.9)
        if (ly > 0).any():
            ax.semilogy([i + 0.22] * int((ly > 0).sum()), mods[ly > 0], "x", color="0.45", ms=3.6, mew=0.8)
        ax.semilogy([i], [a], "o", color="#257de0", ms=4.2)
        ax.semilogy([i], [rho], "s", color="#f47230", ms=3.8, mfc="white", mew=0.9)
        ax.semilogy([i - 0.3, i + 0.3], [a ** 2] * 2, "--", color="#00b894", lw=1.1)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows])
    ax.set_xlim(-0.6, len(rows) - 0.4); ax.set_ylim(1e-3, 1.5); ax.set_ylabel(r"$|\mu|$")
    ax.tick_params(axis="x", length=0)
    return fig


MULTIPLIER_HANDLES = lambda: [Line2D([0], [0], ls="none", marker="o", color="#257de0", ms=4.2, label=r"$a$"),
                              Line2D([0], [0], ls="none", marker="s", color="#f47230", mfc="white", mew=0.9,
                                     ms=3.8, label=r"$\rho_f$"),
                              Line2D([0], [0], ls="--", color="#00b894", lw=1.1, label=r"$a^2$"),
                              Line2D([0], [0], ls="none", marker="_", color="0.45", ms=9, mew=0.9, label="others")]
MULTIPLIER_HANDLES_2D = lambda: MULTIPLIER_HANDLES()[:3] + [
    Line2D([0], [0], ls="none", marker="_", color="0.45", ms=9, mew=0.9, label="$l=0$"),
    Line2D([0], [0], ls="none", marker="x", color="0.45", ms=3.6, mew=0.8, label=r"$l\geq 1$")]


def field_map(x, y, F, ax=None, label=None, cmap="RdBu_r", cax=None, title=None, aspect="equal"):
    """A field F(x, y) on the rectangle (array (len(x), len(y))), true aspect ratio; signed fields
    with white at 0; with cax a vertical colour bar there, with the quantity above it."""
    fig, ax = _axes(ax)
    vmax = float(np.nanmax(np.abs(F)))
    im = ax.pcolormesh(x, y, np.asarray(F).T, shading="gouraud", cmap=cmap, vmin=-vmax, vmax=vmax, rasterized=True)
    ax.set_aspect(aspect, adjustable="box", anchor="C")
    cb = fig.colorbar(im, cax=cax) if cax is not None else fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    cb.ax.tick_params(width=0.4, length=2.0, pad=1.5); cb.outline.set_linewidth(0.5)
    if label and cax is not None:
        cb.ax.set_title(label, fontsize=7, pad=3.0, loc="left")   # starts at the bar, clear of the panel title
    elif label:
        cb.set_label(label, labelpad=1.5)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    if title:
        ax.set_title(title)
    return fig


def floquet_profiles(x, curves, ylabel, ax=None):
    """u components of the Floquet vector or of the adjoint covector at three phases.
    curves: list of (label, values)."""
    standalone = ax is None
    fig, ax = _axes(ax)
    if standalone:
        fig.legend(handles=phase_handles([c[0] for c in curves]), loc="outside lower center", ncol=3)
    for st, (lab, y) in zip(PHASE_STYLE, curves):
        ax.plot(x, y, lw=1.0, label=lab, **st)
    ax.set_xlabel("$x$"); ax.set_ylabel(ylabel); ax.set_xlim(x[0], x[-1])
    return fig


def phase_handles(labels):
    return [Line2D([0], [0], lw=1.0, label=lab, **st) for st, lab in zip(PHASE_STYLE, labels)]


# ---------------------------------------------------------------------------
def phase(case, resdir, pred, ax=None, nmax=None, anchor="farther"):
    """Phase error after n periods: linear-isochron phase of Phi^{nT}u (filled markers) and
    the forward return times of the probe section (open markers)."""
    df = _load(case, "E2_phase", resdir)
    nmax = nmax or PHASE_NMAX.get(case)
    fig, ax = _axes(ax)
    for s in STATE_ORDER:
        st = STATE_STYLE[s]
        for cons, ls, mfc in [("linear isochron", "-", None), ("probe-section returns", "--", "white")]:
            g = df[(df.state == s) & (df.construction == cons)]
            if nmax: g = g[g.n <= nmax]
            ax.semilogy(g.n, np.maximum(g.error, 1e-16), ls=ls, color=st["color"], marker=st["marker"],
                        mfc=mfc or st["color"], mew=0.6, ms=2.6, lw=0.8)
    for cons, sc in [("probe-section returns", 3.0), ("linear isochron", 0.2)]:
        g = df[(df.state == anchor) & (df.construction == cons)]
        if nmax: g = g[g.n <= nmax]
        _ref(ax, g.n, g.error, pred[("E2 phase", cons)], x0=2 if cons != "linear isochron" else 1, scale=sc)
    ax.set_ylim(1e-16, 1); ax.set_xlabel("periods $n$"); ax.set_ylabel(r"phase error / $T$")
    _title(ax, case)
    return fig


def amplitude(case, resdir, pred, ax=None, mmax=None, anchor="farther"):
    """Relative Cauchy differences |psi_{m+1}-psi_m|/|psi| of the return iteration
    on the reference isochron (solid: quadratic seed, dashed: linear seed)."""
    df = _load(case, "E3_amplitude", resdir)
    mmax = mmax or AMPLITUDE_MMAX.get(case)
    fig, ax = _axes(ax)
    for s in STATE_ORDER:
        st = STATE_STYLE[s]
        for seed, ls, mfc in [("quadratic", "-", None), ("linear", "--", "white")]:
            g = df[(df.state == s) & (df.seed == seed)]
            if mmax: g = g[g.m <= mmax]
            ax.semilogy(g.m, np.maximum(g.cauchy, 1e-17), ls=ls, color=st["color"], marker=st["marker"],
                        mfc=mfc or st["color"], mew=0.6, ms=2.4, lw=0.8)
    a_q = pred[("E3 amplitude", "quadratic seed")]; a_l = pred[("E3 amplitude", "linear seed")]
    g = df[(df.state == anchor) & (df.seed == "quadratic")]
    if mmax: g = g[g.m <= mmax]
    _ref(ax, g.m, g.cauchy, a_q, x0=2)
    if abs(a_l - a_q) > 1e-3:
        g = df[(df.state == anchor) & (df.seed == "linear")]
        if mmax: g = g[g.m <= mmax]
        _ref(ax, g.m, g.cauchy, a_l, x0=2, scale=0.2)
    ax.set_ylim(1e-16, 1); ax.set_xlabel("returns $m$"); ax.set_ylabel(r"$|\psi_{m+1}-\psi_m|/|\psi|$")
    _title(ax, case)
    return fig


def section_amplitude(case, resdir, pred, ax=None, anchor="farther"):
    """Ordinary (probe) section with the actual return times: relative difference to psi."""
    df = _load(case, "E3S_section", resdir)
    fig, ax = _axes(ax)
    for s in STATE_ORDER:
        st = STATE_STYLE[s]; g = df[df.state == s]
        ax.semilogy(g.m, np.maximum(g.err, 1e-17), "-", color=st["color"], marker=st["marker"], ms=2.4, lw=0.8)
    g = df[df.state == anchor]
    _ref(ax, g.m, g.err, pred[("E3S section", "actual return times")], x0=2, floor=1e-13)
    ax.set_ylim(1e-15, 1); ax.set_xlabel("returns $m$"); ax.set_ylabel(r"$|\psi^{S}_m-\psi|/|\psi|$")
    _title(ax, case)
    return fig


# ---------------------------------------------------------------------------
def expansion(case, resdir, pred, ax=None, states=None, second=True, anchor="farther", strobe=True):
    """H^1 norms of the deviation (solid), of the remainder after the leading
    Floquet term (dashed) and, if available, after the second-order term (dash-dotted).
    strobe=True: only the samples once per period (phase_index 0, t = nT - Theta), the
    samples from which the decay factors are fitted; the norms oscillate within a
    period because the Floquet vector does.  strobe=False: all samples."""
    df = _load(case, "E6_expansion", resdir)
    if strobe:
        df = df[df.phase_index == 0]
    fig, ax = _axes(ax)
    states = states or STATE_ORDER
    for s in states:
        st = STATE_STYLE[s]; g = df[df.state == s]
        mk = dict(ms=2.2, mew=0.6, markevery=max(1, len(g) // 16)) if strobe else dict(ms=0)
        ax.semilogy(g.t_over_T, g.deviation, "-", color=st["color"], lw=0.8, marker=st["marker"], **mk)
        ax.semilogy(g.t_over_T, g.remainder, "--", color=st["color"], lw=0.8, marker=st["marker"],
                    mfc="white", **mk)
        if second and "remainder2" in g and g.remainder2.notna().any():
            ax.semilogy(g.t_over_T, g.remainder2, SECOND, color=st["color"], lw=0.8)
    g = df[df.state == anchor]
    _ref(ax, g.t_over_T, g.deviation, pred[("E6 expansion", "deviation")], x0=2, floor=1e-12)
    _ref(ax, g.t_over_T, g.remainder, pred[("E6 expansion", "remainder")], x0=2, floor=1e-11, scale=0.25)
    ax.set_ylim(1e-13, None)
    ax.set_xlabel("$t/T$"); ax.set_ylabel("$H^1$ norm")
    _title(ax, case)
    return fig


def inversion(case, resdir, ax=None):
    """Inversion formula: e^{-lam t} q(t+Theta).(Phi^t u - gamma(t+Theta)) -> psi."""
    df = _load(case, "E6_expansion", resdir)
    fig, ax = _axes(ax)
    for s in STATE_ORDER:
        st = STATE_STYLE[s]; g = df[df.state == s]
        err = np.abs(g.inversion - g.psi) / np.abs(g.psi)
        ax.semilogy(g.t_over_T, np.maximum(err, 1e-16), "-", color=st["color"], lw=0.85)
    ax.set_xlabel("$t/T$"); ax.set_ylabel(r"inversion error (rel.)"); _title(ax, case)
    return fig


def second_order_profile(case, x, w_num, w_ref=None, ax=None, comp_labels=None, N1=None, ylabel=None,
                         label_pos=None):
    """Scaled remainder e^{-2 lam t} R(t)/psi^2 at a late time (open markers) against w(s) (lines).
    The two components are named in the panel, at label_pos (axes coordinates) if given."""
    standalone = ax is None
    fig, ax = _axes(ax)
    comp_labels = comp_labels or COMPONENTS.get(case, ("$u$", "$v$"))
    if standalone:
        fig.legend(handles=[style_handle(f"$w(0)$, {lab}", "-", **COMP_STYLE[k]) for k, lab in enumerate(comp_labels)]
                   + PROFILE_HANDLES()[1:], loc="outside lower center", ncol=3)
    for k, lab in enumerate(comp_labels):
        sl = slice(k * N1, (k + 1) * N1); st = COMP_STYLE[k]
        ax.plot(x, w_ref[sl], "-", lw=1.0, **st)
        ax.plot(x[::4], w_num[sl][::4], "o", ms=2.6, mfc="white", mew=0.7, **st)
        if label_pos is not None:
            ax.text(*label_pos[k], lab, transform=ax.transAxes, ha="center", va="center", color=st["color"])
    ax.set_xlabel("$x$"); ax.set_ylabel(ylabel or r"$w(0)$, $e^{-2\lambda_\star t}R/\psi^2$")
    ax.set_xlim(x[0], x[-1]); _title(ax, case)
    return fig


PROFILE_HANDLES = lambda ymean=False: [style_handle(r"$w(0)$", "-"), style_handle(
    r"$e^{-2\lambda_\star t}\langle R(t)\rangle_y/\psi^2$" if ymean else r"$e^{-2\lambda_\star t}R(t)/\psi^2$",
    "none", "o", True)]


def _valid_until(t, y, ref, tol, tmin):
    """Last time before the scaled quantity y leaves the band |y - ref| <= tol
    after t >= tmin (beyond it the factor e^{-2 lambda t} amplifies rounding)."""
    t = np.asarray(t); bad = (t >= tmin) & (np.abs(np.asarray(y) - np.asarray(ref)) > tol)
    return t[np.argmax(bad)] if bad.any() else t[-1]


def mean_field(case, resdir, ax=None, comp="u", factor=None, anchor="farther"):
    """Convergence of the scaled mean deviation e^{-2 lam t}<u - gamma_u>/psi^2 to its limit
    <w_u>(t + Theta): largest difference over each period, relative to max|<w_u>|.
    Dotted line: the decay factor `factor` per period (if given)."""
    df = _load(case, "E8_mean_field", resdir)
    fig, ax = _axes(ax)
    ref = f"w_mean_{comp}"
    span = float(np.max(np.abs(df[ref])))
    curves = {}
    for s in STATE_ORDER:
        st = STATE_STYLE[s]; g = df[df.state == s]
        err = np.abs(g[f"scaled_{comp}"].values - g[ref].values) / span
        n = np.floor(g.t_over_T.values + 1e-9).astype(int)
        per = pd.Series(err).groupby(n).max()
        curves[s] = per
        ax.semilogy(per.index, per.values, "-", color=st["color"], marker=st["marker"], ms=2.2, lw=0.8,
                    markevery=3)
    if factor is not None:
        per = curves[anchor]; n0 = 3
        _ref_line(ax, n0, per.loc[n0], factor, 30, scale=2.0)
    ax.set_ylim(1e-7, 3.0)
    ax.set_xlabel("$t/T$"); ax.set_ylabel("mean-field error (rel.)")
    _title(ax, case)
    return fig


DOMAIN_STYLE = {"k1": dict(color="#ec4647", ls="-", lw=1.2), "k0": dict(color="#008a17", ls="-", lw=1.2),
                "a2": dict(color="0.45", ls=(0, (4, 2)), lw=1.0)}
DOMAIN_HANDLES = lambda: [Line2D([0], [0], label="$k=1$", **DOMAIN_STYLE["k1"]),
                          Line2D([0], [0], label="$k=0$", **DOMAIN_STYLE["k0"]),
                          Line2D([0], [0], label="$a^2$", **DOMAIN_STYLE["a2"])]


def domain_size(df, marks=(9, 20), ax=None):
    """Brusselator: multipliers of the phase-diffusion mode k=1 and of the uniform amplitude mode k=0
    against the domain length L, and a^2 (dashed).  Vertical lines: the lengths at which the slowest
    mode changes and at which rho_f = a^2; dots: the two lengths used in the paper."""
    fig, ax = _axes(ax)
    L = df.L.values; m1 = df.mu_k1.values; m0 = df.mu_k0.values
    a = np.maximum(m1, m0)
    ax.plot(L, m1, **DOMAIN_STYLE["k1"])
    ax.plot(L, m0, **DOMAIN_STYLE["k0"])
    ax.plot(L, a ** 2, **DOMAIN_STYLE["a2"])
    for Lc in (float(df.L_mode.iloc[0]), float(df.L_regime.iloc[0])):
        ax.axvline(Lc, color=INK, lw=0.5, ls=":")
    for Lm in marks:
        ax.plot([Lm], [np.interp(Lm, L, a)], "o", color=INK, ms=3.2, zorder=5)
    ax.set_xlim(L.min(), L.max()); ax.set_ylim(0, 1)
    ax.set_xlabel("$L$"); ax.set_ylabel(r"$|\mu|$")
    return fig


MAP_COLORS = {"(0, 0)": "#cfe8d4", "(1, 0)": "#f9d3c9", "(0, 1)": "#d6e4f7"}
MAP_LABEL = {"(0, 0)": "$(0,0)$", "(1, 0)": "$(1,0)$", "(0, 1)": "$(0,1)$"}


MAP_LABEL_AT = {"(0, 0)": (7.6, 9.7), "(1, 0)": (25.5, 8.5), "(0, 1)": (8.5, 23.0)}


def domain_map(df, marks=((9, 6), (20, 13)), ax=None, labels=True):
    """Brusselator on Lx x Ly: region of the slowest mode (k, l) (colours), the curves
    rho_f = a^2 (dashed: the second-order term is visible where rho_f < a^2), and the two rectangles used."""
    from matplotlib.colors import ListedColormap
    fig, ax = _axes(ax)
    Lx = np.unique(df.Lx.values); Ly = np.unique(df.Ly.values)
    keys = list(MAP_COLORS)
    code = df.slow.map({k: i for i, k in enumerate(keys)}).fillna(len(keys)).values.reshape(len(Lx), len(Ly))
    cmap = ListedColormap([MAP_COLORS[k] for k in keys] + ["#eeeeee"])
    ax.pcolormesh(Lx, Ly, code.T, cmap=cmap, vmin=-0.5, vmax=len(keys) + 0.5, shading="nearest", rasterized=True)
    g = (df.rho_f / df.a ** 2).values.reshape(len(Lx), len(Ly))
    ax.contour(Lx, Ly, g.T, levels=[1.0], colors=INK, linewidths=0.8, linestyles="--")
    for X, Y in marks:
        ax.plot([X], [Y], "o", color=INK, ms=3.2, zorder=5)
    if labels:                       # the mode of each region, inside it and clear of the dots and the dashed curves
        XX, YY = np.meshgrid(Lx, Ly, indexing="ij")
        for i, k in enumerate(keys):
            sel = code == i
            if sel.any():
                x0, y0 = MAP_LABEL_AT.get(k, (XX[sel].mean(), YY[sel].mean()))
                ax.text(x0, y0, MAP_LABEL[k], ha="center", va="center", fontsize=7, color=INK)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$L_x$"); ax.set_ylabel("$L_y$")
    return fig


DOMAIN_MAP_HANDLES = lambda: [matplotlib.patches.Patch(facecolor=MAP_COLORS[k], edgecolor="0.6", lw=0.4,
                                                       label=MAP_LABEL[k]) for k in MAP_COLORS] + \
    [Line2D([0], [0], color=INK, lw=0.8, ls="--", label=r"$\rho_f=a^2$")]


def band_edges(d):
    """Wave numbers where the largest multiplier modulus crosses 1 (linear interpolation of log|mu|)."""
    q, m = d.q.values, np.log(d.abs1.values)
    i = np.where(np.diff(np.sign(m)) != 0)[0]
    return [q[k] - m[k] * (q[k + 1] - q[k]) / (m[k + 1] - m[k]) for k in i]


def transverse_scan(df, q_mark=None, mu_mark=None, a=None, ax=None, legend=True):
    """FHN stripe: largest multiplier modulus of the block cos(xi_y y) against the wavenumber xi_y along y
    (column q of the table); shaded: xi_y with modulus > 1 (stripe transversally unstable); dot: the value
    used (l = 1 on the chosen Ly)."""
    fig, ax = _axes(ax)
    d = df.sort_values("q")
    ax.semilogy(d.q, d.abs1, "-", color=INK, lw=0.9, marker="o", ms=2.2)
    ax.axhline(1.0, color="0.5", lw=0.5)
    if a is not None:
        ax.axhline(a, color="#257de0", lw=0.8, ls="--"); ax.axhline(a ** 2, color="#00b894", lw=0.8, ls="--")
    edges = band_edges(d)
    if len(edges) == 2:
        ax.axvspan(*edges, color="#ec4647", alpha=0.12, lw=0)
    if q_mark is not None:
        ax.plot([q_mark], [mu_mark], "s", color="#f47230", mfc="white", mew=0.9, ms=3.8, zorder=5)
    if legend:
        h = [Line2D([0], [0], color=INK, lw=0.9, marker="o", ms=2.2, label=r"$\max|\mu(\xi_y)|$")]
        if a is not None:
            h += [Line2D([0], [0], color="#257de0", lw=0.8, ls="--", label="$a$"),
                  Line2D([0], [0], color="#00b894", lw=0.8, ls="--", label="$a^2$")]
        if q_mark is not None:
            h += [Line2D([0], [0], ls="none", marker="s", color="#f47230", mfc="white", mew=0.9, ms=3.8,
                         label=r"$\rho_f$ ($l=1$)")]
        ax.legend(handles=h, loc="lower left", fontsize=6.5, handlelength=1.6)
    ax.set_xlabel(r"$\xi_y$"); ax.set_ylabel(r"$|\mu|$")
    return fig


def sl_ratio(resdir, lam, ax=None, case="SL"):
    """Phase-free ratio (1-|M|)/|C_1|^2 of the mean field M and first cosine mode C_1,
    shown until amplified rounding moves it out of a band about the limit."""
    df = _load(case, "E8_mean_field", resdir)
    fig, ax = _axes(ax)
    lim = 1 / (4 * (1 + lam))
    tend = 0.0
    for s in STATE_ORDER:
        st = STATE_STYLE[s]; g = df[df.state == s]
        tc = _valid_until(g.t_over_T, g.ratio, lim, 0.02, 4.0); tend = max(tend, tc)
        g = g[g.t_over_T <= tc]
        ax.plot(g.t_over_T, g.ratio, "-", color=st["color"], lw=0.9)
    ax.axhline(lim, **REF)
    ax.set_ylim(lim - 0.03, lim + 0.03); ax.set_xlim(0, tend)
    ax.set_xlabel("$t/T$"); ax.set_ylabel(r"$(1-|M|)/|C_1|^2$")
    _title(ax, case)
    return fig


def corollary(case, resdir, pred, ax=None, strobe=True):
    """Distance between two trajectories with equal phase: equal amplitude
    (decay at rho_f) and amplitudes differing by a factor (decay at a).
    strobe=True: once per period (t/T integer), the samples of the fits."""
    df = _load(case, "E7_corollary", resdir)
    if strobe:
        f = df.t_over_T % 1
        df = df[np.isclose(f, 0) | np.isclose(f, 1)]
    fig, ax = _axes(ax)
    sty = {"equal amplitude": dict(color="#257de0", ls="-"), "different amplitude": dict(color="#f47230", ls="--")}
    for p, g in df.groupby("pair", sort=False):
        ax.semilogy(g.t_over_T, g.distance, lw=0.9, **sty[p])
    g = df[df.pair == "different amplitude"]
    _ref(ax, g.t_over_T, g.distance, pred[("E7 corollary", "different amplitude")], x0=2, floor=1e-12)
    g = df[df.pair == "equal amplitude"]
    _ref(ax, g.t_over_T, g.distance, pred[("E7 corollary", "equal amplitude")], x0=1, floor=1e-12, scale=0.2)
    ax.set_xlabel("$t/T$"); ax.set_ylabel(r"$\|\Phi^t u_1-\Phi^t u_2\|_{H^1}$")
    ax.set_ylim(1e-14, None)
    _title(ax, case)
    return fig


def lateral_remainder(case, resdir, rho, ax=None, anchor="farther", nmax=50):
    """FHN stripe: H1 norm of the y-dependent part R - <R>_y of the first remainder (solid, filled
    markers; modes l >= 1 only) and the remainder after the second-order term (dash-dot, open), at the
    periods; dotted: the lateral multiplier rho per period."""
    df = _load(case, "lateral_remainder", resdir)
    fig, ax = _axes(ax)
    for s in STATE_ORDER:
        st = STATE_STYLE[s]; g = df[(df.state == s) & (df.n <= nmax)]
        ax.semilogy(g.t_over_T, np.maximum(g.ypart, 1e-16), ls=LATERAL, color=st["color"], marker=st["marker"],
                    mew=0.6, ms=2.4, lw=0.8, markevery=2)
        ax.semilogy(g.t_over_T, g.remainder2, SECOND, color=st["color"], marker=st["marker"], mfc="white",
                    mew=0.6, ms=2.4, lw=0.8, markevery=2)
    g = df[df.state == anchor]
    _ref(ax, g.t_over_T, g.ypart, rho, x0=2, floor=1e-14)
    ax.set_ylim(1e-14, 1e2); ax.set_xlabel("$t/T$"); ax.set_ylabel("$H^1$ norm")
    return fig
