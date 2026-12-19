"""The nine figures of the paper, each as one file:

    figures/figure_N_<name>.pdf   vector graphics, included by the paper at its natural width
    figures/figure_N_<name>.png   preview shown in 3_brusselator.ipynb

Each figure is drawn as one matplotlib figure exactly as wide as the text of the paper
(6.27 in), so that it is not scaled: the type is 7-8 pt.  All axes of a figure have the
same height, the axes of a column the same horizontal position and width, and the legend
is at the bottom.  Panels that show the same quantity for the three examples share the
vertical axis, whose tick labels and label are then shown once, at the left.  The panels
are drawn by the functions of plots.py from the result files written by notebooks 1-3."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

import plots as P

# lengths in inches
WIDTH = 6.27                       # text width of the paper (A4, 1 in margins: 452.97 pt)
LEFT, RIGHT, TOP, BOTTOM = 0.50, 0.08, 0.03, 0.03
GAP_SHARED, GAP_FREE = 0.14, 0.60  # between the axes of a row: shared / own vertical axis
TITLE = 0.20                       # band for the panel titles
XAXIS = 0.37                       # tick labels and label of the horizontal axis
ROWGAP = 0.07
LEGPAD, LEGLINE = 0.05, 0.17       # legend band: space above it, height of one line
LETTER = 0.19                      # panel letter (a), (b), ... centred below the panel
CBAR = (0.05, 0.08, 0.30)          # colour bar right of a panel: gap, bar, tick labels
HEIGHT = 1.20                      # height of the axes

CASES = ["SL", "FHN-II", "Bruss-I"]          # the three columns of figures 2-8
NAME = {"SL": "SL", "FHN-II": "FHN", "Bruss-I": r"Bruss ($L=9$)"}
EXTRA = "Bruss-II"                           # the case of the domain-size figure
# the examples on rectangles (models2d): same layout, figures 1 and 9 with maps over (x, y)
CASES_2D = ["SL-2D", "FHN-II-2D", "Bruss-I-2D"]
NAME_2D = {"SL-2D": r"SL ($\pi\times 2$)", "FHN-II-2D": r"FHN ($80\times 13.3$)", "Bruss-I-2D": r"Bruss ($9\times 6$)",
           "Bruss-II-2D": r"Bruss ($20\times 13$)"}
DIM = 1


def use_cases(dim):
    """Select the examples of the figures: 1 (intervals) or 2 (rectangles)."""
    global CASES, NAME, EXTRA, DIM
    DIM = dim
    if dim == 2:
        CASES, NAME, EXTRA = list(CASES_2D), dict(NAME_2D), "Bruss-II-2D"
    else:
        CASES, NAME, EXTRA = ["SL", "FHN-II", "Bruss-I"], {"SL": "SL", "FHN-II": "FHN", "Bruss-I": r"Bruss ($L=9$)"}, "Bruss-II"


class Grid:
    """Axes of a figure: rows of ncols panels with fixed margins (inches)."""

    def __init__(self, nrows=1, ncols=3, shared=True, below=None, legend_lines=1, height=HEIGHT, cbar=False,
                 gap=None, rowgap=ROWGAP):
        self.ncols = ncols
        self.gap = gap if gap is not None else (GAP_SHARED if shared else GAP_FREE)
        self.cb = sum(CBAR) if cbar else 0.0      # room for a colour bar right of each panel
        self.w = (WIDTH - LEFT - RIGHT - self.gap * (ncols - 1) - self.cb * ncols) / ncols
        self.step = self.w + self.cb + self.gap
        below = below or [XAXIS + LETTER] * nrows
        self.H = H = (TOP + sum(TITLE + height + b for b in below) + rowgap * (nrows - 1)
                      + (LEGPAD + LEGLINE * legend_lines if legend_lines else 0) + BOTTOM)
        self.fig = plt.figure(figsize=(WIDTH, H))
        self.axes, self.rect = [], []
        y = H - TOP
        for b in below:
            y -= TITLE + height
            row = []
            for c in range(ncols):
                x = LEFT + c * self.step
                row.append(self.fig.add_axes([x / WIDTH, y / H, self.w / WIDTH, height / H]))
                self.rect.append((x, y, self.w, height))
            self.axes.append(row)
            y -= b + rowgap
        self.legend_top = y + rowgap          # top of the legend band
        self.letter = 0

    def title(self, ax, text=""):
        """Centred title and the panel letter centred below the panel."""
        ax.set_title("", loc="left")
        ax.set_title(text, loc="center")
        p = ax.get_position()
        self.fig.text((p.x0 + p.x1) / 2, p.y0 - XAXIS / self.H, f"({chr(ord('a') + self.letter)})",
                      ha="center", va="top", fontsize=8.5)
        self.letter += 1

    def share_y(self, row, ylim):
        """Same vertical axis for the panels of a row; labels only at the left."""
        lo, hi = np.log10(ylim[0]), np.log10(ylim[1])
        for c, ax in enumerate(row):
            ax.set_ylim(*ylim)
            if ax.get_yscale() == "log":           # labels at 10^0, 10^-3, ...; minor ticks at every decade
                ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(np.floor(hi / 3) * 3, lo - 0.5, -3)))
                ax.yaxis.set_minor_locator(FixedLocator(10.0 ** np.arange(np.floor(hi), lo - 0.5, -1)))
                ax.yaxis.set_minor_formatter(NullFormatter())
            if c:
                ax.set_ylabel(""); ax.tick_params(labelleft=False)

    def legend(self, handles, c0=0, c1=None, ncol=None, line=0, align="center", **kw):
        """Legend below the columns c0..c1 (centred, or flush with their right edge),
        in the given line of the legend band."""
        c1 = self.ncols - 1 if c1 is None else c1
        x0 = LEFT + c0 * self.step; x1 = LEFT + c1 * self.step + self.w
        y = self.legend_top - LEGPAD - line * LEGLINE
        x = (x0 + x1) / 2 if align == "center" else x1
        self.fig.legend(handles=handles, loc=f"upper {align}", ncol=ncol or len(handles),
                        bbox_to_anchor=(x / WIDTH, y / self.H), borderaxespad=0.0, borderpad=0.0,
                        handleheight=0.6, **kw)

    def cbar_axes(self, ax):
        """Axes for a vertical colour bar right of ax."""
        p = ax.get_position()
        return self.fig.add_axes([p.x1 + CBAR[0] / WIDTH, p.y0, CBAR[1] / WIDTH, p.height])


def _row(g, func, ylim, titles=None, **kw):
    row = g.axes[0]
    for ax, c in zip(row, CASES):
        func(c, ax, **kw)
        g.title(ax, (titles or NAME)[c])
    g.share_y(row, ylim)
    return row


def _npz(res, name):
    return np.load(Path(res) / f"{name}.npz")


# ---------------------------------------------------------------------------
def figure_1_2d(res, od, pred):
    """(a) SL and (c) Bruss: the farther initial state as a map; (b) FHN: u(x, t) of the stripe over a
    period (the cycle does not depend on y); (d) multipliers, modes with l >= 1 as crosses; (e, f) FHN v_u, q_u."""
    # maps fill the axes (same height as the colour bar); narrower gaps between the columns
    g = Grid(nrows=2, shared=False, cbar=True, legend_lines=2, gap=0.36, rowgap=0.0)
    sl, fhn, br = CASES
    for ax, c in zip(g.axes[0], CASES):
        if c == fhn:
            d = _npz(res, "FHN-II_spacetime")
            P.spacetime("FHN-II", d["t"], d["x"], d["U"], ax=ax, label="", T=float(d["T"]), cax=g.cbar_axes(ax))
        else:
            d = _npz(res, f"{c}_map")
            P.field_map(d["x"], d["y"], d["F"], ax=ax, cax=g.cbar_axes(ax), aspect="auto")
        g.title(ax, NAME[c])
    ax = g.axes[1][0]
    rows = []
    for c in CASES:
        E1 = pd.read_csv(Path(res) / f"{c}_E1_multipliers.csv")
        rows.append((NAME[c].split(" (")[0], E1.modulus.values[1:12], od[c].a, od[c].rho_f, E1.l.values[1:12]))
    P.multipliers_overview(rows, ax=ax)
    g.title(ax, "")
    d = _npz(res, "FHN-II_floquet")
    labels = ["$s=0$" if s == 0 else f"$s={s:.2f}\\,T$" for s in d["s"]]
    for ax, key, ylab in [(g.axes[1][1], "v", "$v_u(x,s)$"), (g.axes[1][2], "q", "$q_u(x,s)$")]:
        P.floquet_profiles(d["x"], list(zip(labels, d[key])), ylab, ax=ax)
        g.title(ax, "FHN")
    h = P.MULTIPLIER_HANDLES_2D()
    g.legend(h[:3], 0, 0, line=0, handlelength=1.5, columnspacing=1.0)
    g.legend(h[3:], 0, 0, line=1, handlelength=1.5, columnspacing=1.0)
    g.legend(P.phase_handles(labels), 1, 2)
    return g.fig


def figure_9_2d(res, od, pred):
    """Row 1, Brusselator: (a) slowest mode over (Lx, Ly) and the curves rho_f = a^2; (b) Floquet
    expansion and (c) mean field on 20 x 13.  Row 2, FHN stripe: (d) largest multiplier of the block
    cos(xi_y y) against the wavenumber xi_y along y; (e) the lateral Floquet vector (l = 1, u component);
    (f) y-dependent part of the first remainder against the remainder after the second-order term."""
    g = Grid(nrows=2, shared=False, legend_lines=3, cbar=True, gap=0.48, rowgap=0.0)
    ax = g.axes[0][0]
    P.domain_map(pd.read_csv(Path(res) / "Bruss-2D_domain_map.csv"), ax=ax)
    g.cbar_axes(ax).set_visible(False)
    g.title(ax, "Bruss")
    ax = g.axes[0][1]
    P.expansion(EXTRA, res, pred[EXTRA], ax=ax)
    g.cbar_axes(ax).set_visible(False)
    g.title(ax, NAME[EXTRA])
    ax = g.axes[0][2]
    o = od[EXTRA]
    # the mean field follows the uniform amplitude mode (0, 0) of the kinetics, not rho_f
    mu00 = abs(pd.read_csv(Path(res) / "Bruss_block_multipliers.csv").mu2.apply(complex).values[0])
    P.mean_field(EXTRA, res, ax=ax, comp="u", factor=mu00 / o.a ** 2)
    g.cbar_axes(ax).set_visible(False)
    g.title(ax, NAME[EXTRA])
    lat = _npz(res, "FHN-II-2D_lateral")
    ax = g.axes[1][0]
    P.transverse_scan(pd.read_csv(Path(res) / "FHN-II-2D_transverse_scan.csv"), q_mark=np.pi / float(lat["Ly"]),
                      mu_mark=abs(complex(lat["mu"])), a=od["FHN-II-2D"].a, ax=ax)
    g.cbar_axes(ax).set_visible(False)
    g.title(ax, "FHN stripe")
    ax = g.axes[1][1]
    x = lat["x"]; Ly = float(lat["Ly"]); yy = np.linspace(0, Ly, 41); f = np.real(lat["f"])[:len(x)]
    P.field_map(x, yy, np.outer(f, np.cos(np.pi * yy / Ly)), ax=ax, cax=g.cbar_axes(ax), aspect="auto")
    g.title(ax, r"FHN stripe, $l=1$")
    ax = g.axes[1][2]
    P.lateral_remainder("FHN-II-2D", res, abs(complex(lat["mu"])), ax=ax)
    g.cbar_axes(ax).set_visible(False)
    g.title(ax, NAME["FHN-II-2D"])
    g.legend(P.state_handles(line=False), line=0)
    g.legend([P.style_handle("deviation", "-", "o"), P.style_handle("remainder", "--", "o", True),
              P.style_handle(r"remainder after $e^{2\lambda_\star t}\psi^2 w$", P.SECOND, "o", True)], line=1)
    g.legend([P.style_handle(r"$y$-dependent part of the remainder", P.LATERAL, "o"), P.ref_handle()], line=2)
    return g.fig


def figure_1(res, od, pred):
    if DIM == 2:
        return figure_1_2d(res, od, pred)
    g = Grid(nrows=2, shared=False, cbar=True)
    for ax, c in zip(g.axes[0], CASES):
        d = _npz(res, f"{c}_spacetime")
        P.spacetime(c, d["t"], d["x"], d["U"], ax=ax, label="", T=float(d["T"]), cax=g.cbar_axes(ax))
        g.title(ax, NAME[c])
    ax = g.axes[1][0]
    rows = []
    for c in CASES:
        E1 = pd.read_csv(Path(res) / f"{c}_E1_multipliers.csv")
        rows.append((NAME[c].replace(" (", "\n("), E1.modulus.values[1:9], od[c].a, od[c].rho_f))
    P.multipliers_overview(rows, ax=ax)
    g.title(ax, "")
    d = _npz(res, "FHN-II_floquet")
    labels = ["$s=0$" if s == 0 else f"$s={s:.2f}\\,T$" for s in d["s"]]
    for ax, key, ylab, text in [(g.axes[1][1], "v", "$v_u(x,s)$", "FHN"),
                                (g.axes[1][2], "q", "$q_u(x,s)$", "FHN")]:
        P.floquet_profiles(d["x"], list(zip(labels, d[key])), ylab, ax=ax)
        g.title(ax, text)
    g.legend(P.MULTIPLIER_HANDLES(), 0, 0, handlelength=1.5, columnspacing=1.0)
    g.legend(P.phase_handles(labels), 1, 2)
    return g.fig


def figure_2(res, od, pred):
    g = Grid(legend_lines=2)
    _row(g, lambda c, ax: P.phase(c, res, pred[c], ax=ax), (1e-16, 1))
    h = P.LEGENDS["phase"]()
    g.legend(h[:4], line=0)
    g.legend(h[4:], line=1)
    return g.fig


def figure_3(res, od, pred):
    g = Grid(legend_lines=2)
    _row(g, lambda c, ax: P.amplitude(c, res, pred[c], ax=ax), (1e-16, 1))
    h = P.LEGENDS["amplitude"]()
    g.legend(h[:4], line=0)
    g.legend(h[4:], line=1)
    return g.fig


def figure_4(res, od, pred):
    g = Grid()
    _row(g, lambda c, ax: P.section_amplitude(c, res, pred[c], ax=ax), (1e-15, 1))
    g.legend(P.LEGENDS["section"]())
    return g.fig


def figure_5(res, od, pred):
    g = Grid(legend_lines=2)
    _row(g, lambda c, ax: P.expansion(c, res, pred[c], ax=ax), (1e-13, 1e2))
    h = P.LEGENDS["expansion"]()
    g.legend(h[:4], line=0)
    g.legend(h[4:], line=1)
    return g.fig


def figure_6(res, od, pred):
    g = Grid()
    _row(g, lambda c, ax: P.inversion(c, res, ax=ax), (1e-13, 1e1))
    g.legend(P.LEGENDS["states"]())
    return g.fig


def figure_7(res, od, pred):
    g = Grid(shared=False, legend_lines=2)
    pos = {"SL": [(0.5, 0.62), (0.88, 0.84)], "FHN-II": [(0.80, 0.62), (0.11, 0.22)]}
    pos.update({"SL-2D": pos["SL"], "FHN-II-2D": pos["FHN-II"]})
    for ax, c in zip(g.axes[0][:2], CASES[:2]):
        d = _npz(res, f"{c}_w_profile")
        yl = r"$w(0)$, $e^{-2\lambda_\star t}\langle R\rangle_y/\psi^2$" if bool(d.get("ymean", False)) else None
        P.second_order_profile(c, d["x"], d["num"], d["w"], N1=int(d["N1"]), ax=ax, label_pos=pos[c], ylabel=yl)
        g.title(ax, NAME[c])
    ax = g.axes[0][2]
    P.sl_ratio(res, od[CASES[0]].lam, ax=ax, case=CASES[0])
    g.title(ax, NAME[CASES[0]])
    g.legend(P.state_handles(), line=0)
    ym = bool(_npz(res, f"{CASES[0]}_w_profile").get("ymean", False))
    g.legend(P.PROFILE_HANDLES(ym) + [P.ref_handle(r"$1/(4(1+\lambda_\star))$")], line=1)
    return g.fig


def figure_8(res, od, pred):
    g = Grid()
    _row(g, lambda c, ax: P.corollary(c, res, pred[c], ax=ax), (1e-14, 1e1))
    g.legend(P.LEGENDS["corollary"]())
    return g.fig


def figure_9(res, od, pred):
    if DIM == 2:
        return figure_9_2d(res, od, pred)
    g = Grid(shared=False, legend_lines=2)
    ax = g.axes[0][0]
    P.domain_size(pd.read_csv(Path(res) / "Bruss_domain_scan.csv"), ax=ax)
    g.title(ax, "Bruss")
    ax = g.axes[0][1]
    P.expansion("Bruss-II", res, pred["Bruss-II"], ax=ax)
    g.title(ax, r"Bruss ($L=20$)")
    ax = g.axes[0][2]
    o = od["Bruss-II"]
    P.mean_field("Bruss-II", res, ax=ax, comp="u", factor=o.rho_f / o.a ** 2)
    g.title(ax, r"Bruss ($L=20$)")
    g.legend(P.DOMAIN_HANDLES(), 0, 0)
    g.legend(P.state_handles(line=False), 1, 2, line=0)
    g.legend([P.style_handle("deviation", "-", "o"), P.style_handle("remainder", "--", "o", True),
              P.style_handle(r"remainder after $e^{2\lambda_\star t}\psi^2 w$", P.SECOND), P.ref_handle()], 1, 2,
             line=1, align="right")
    return g.fig


FIGURES = [("figure_1_examples", figure_1), ("figure_2_phase", figure_2), ("figure_3_amplitude", figure_3),
           ("figure_4_section", figure_4), ("figure_5_expansion", figure_5), ("figure_6_inversion", figure_6),
           ("figure_7_second_order", figure_7), ("figure_8_corollary", figure_8),
           ("figure_9_domain_size", figure_9)]


def compose_all(figdir, res, od, pred, show=None, dpi=200):
    """Draw and save all figures of the paper; od and pred: spectral data (a, rho_f, lam)
    and predicted rates per case (see paper.py).  show(fig, name) is called for each figure (default: close it)."""
    figdir = Path(figdir); names = []
    for name, func in FIGURES:
        fig = func(res, od, pred)
        fig.savefig(figdir / f"{name}.pdf", metadata={"CreationDate": None})     # same data, same file
        fig.savefig(figdir / f"{name}.png", dpi=dpi)
        (show or (lambda f, n: plt.close(f)))(fig, name)
        names.append(name)
    return names
