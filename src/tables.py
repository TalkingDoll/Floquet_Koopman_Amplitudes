"""The four tables of the paper, written as LaTeX rows (no tabular environment) to tables/:

    cases.tex     Table 1  the examples: discretisation, period, leading multipliers
    rates.tex     Table 3  predicted and fitted decay factors per period
    accuracy.tex  Table 4  accuracy of the amplitude and of its identities, resolution
    states.tex    Table 2  phases and amplitudes of the initial states

Only the result files data/results/<case>_*.csv written by notebooks 1-3 are read (no orbit
data), so the tables can be rebuilt at any time:  python src/paper.py
The paper has the same rows typed in its own source and does not read these files.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from cases import CASES

# rows of Table 3: (experiment, variant) of the rate tables
RATE_ROWS = [("E2 phase", "probe-section returns"), ("E2 phase", "linear isochron"),
             ("E3 amplitude", "quadratic seed"), ("E3 amplitude", "linear seed"),
             ("E3S section", "actual return times"), ("E6 expansion", "deviation"),
             ("E6 expansion", "remainder"), ("E6 expansion", "remainder2"),
             ("E7 corollary", "equal amplitude"), ("E7 corollary", "different amplitude")]
RATE_LABEL = {
    ("E2 phase", "probe-section returns"): r"E2 & phase from probe crossings, \eqref{eq:phase-returns} & $a$",
    ("E2 phase", "linear isochron"): r"E2 & phase from the linear isochron, \eqref{eq:phase-lin} & $a^2$",
    ("E3 amplitude", "quadratic seed"): r"E3 & return iteration \eqref{eq:section-laplace}, quadratic seed & $a$",
    ("E3 amplitude", "linear seed"): r"E3 & return iteration, linear seed & $a$",
    ("E3S section", "actual return times"): r"E3S & amplitude from return times, \eqref{eq:any-section} & $a$",
    ("E6 expansion", "deviation"): r"E6 & deviation from the orbit & $a$",
    ("E6 expansion", "remainder"): r"E6 & remainder after the leading term, \eqref{eq:floquet-state-asymptotics} & $\max\{\rho_f,a^2\}$",
    ("E6 expansion", "remainder2"): r"E6 & remainder after the second-order term, \eqref{eq:second-order-expansion} & $\max\{\rho_f,a^3\}$",
    ("E7 corollary", "equal amplitude"): r"E7 & distance, equal phase and amplitude & $\rho_f$",
    ("E7 corollary", "different amplitude"): r"E7 & distance, equal phase, different amplitude & $a$"}
# columns of Table 3 (code case names)
RATE_CASES = ["SL", "FHN-II", "Bruss-I", "Bruss-II"]
RATE_CASES_2D = ["SL-2D", "FHN-II-2D", "Bruss-I-2D", "Bruss-II-2D"]
# predictions faster than the general bound because of symmetries (odd linear seed, SL symmetries)
RATE_SYMM = {("SL", ("E2 phase", "linear isochron")), ("SL", ("E3 amplitude", "linear seed")),
             ("SL", ("E3S section", "actual return times")), ("Bruss-II", ("E3 amplitude", "linear seed"))}
RATE_SYMM |= {(c + "-2D", k) for c, k in RATE_SYMM}
# near state dominated by rho_f over the computed range
RATE_DAGGER = {("SL", ("E6 expansion", "remainder2")), ("Bruss-II", ("E6 expansion", "remainder2"))}
# column specification of a tabular for the rows of tables/rates.tex (needs \usepackage{makecell})
RATES_COLSPEC = r"@{}l >{\raggedright\arraybackslash}p{38mm} l cccc@{}"


def sig4(v):
    """Four significant digits, trailing zeros kept: 0.6 -> 0.6000, 0.0108467 -> 0.01085."""
    return f"{v:#.4g}"


def rate_cell(rates, case, key):
    """'lo--hi' (or one value) over the initial states, predicted value on a second line."""
    g = rates[(rates.case == case) & (rates.experiment == key[0]) & (rates.variant == key[1])]
    g = g[np.isfinite(g.fitted)]
    if len(g) == 0:
        return "--"
    lo, hi, pr = sig4(g.fitted.min()), sig4(g.fitted.max()), sig4(g.predicted.iloc[0])
    fit = lo if lo == hi else f"{lo}--{hi}"
    mark = r"$^\ast$" if (case, key) in RATE_SYMM else r"$^\dagger$" if (case, key) in RATE_DAGGER else ""
    return rf"\makecell{{{fit}\\({pr}){mark}}}"


def rates_tex(rates, cases=RATE_CASES):
    """Rows of Table 3 (no tabular environment)."""
    lines = []
    for key in RATE_ROWS:
        lines.append(" & ".join([RATE_LABEL[key]] + [rate_cell(rates, c, key) for c in cases]) + r" \\")
    return "\n".join(lines) + "\n"


def rates_per_state(rates, cases=RATE_CASES):
    """All per-state fitted factors behind Table 3."""
    r = rates[rates.case.isin(cases)].copy()
    keys = pd.Series(list(zip(r.experiment, r.variant)), index=r.index)
    r = r[keys.isin(RATE_ROWS)]
    r["test"] = [RATE_LABEL[(e, v)].split(" & ")[0] + ": " + v for e, v in zip(r.experiment, r.variant)]
    r["mark"] = ["*" if (c, (e, v)) in RATE_SYMM else "dagger" if (c, (e, v)) in RATE_DAGGER else ""
                 for c, e, v in zip(r.case, r.experiment, r.variant)]
    return r[["case", "test", "experiment", "variant", "state", "fitted", "predicted", "ratio", "npoints", "mark"]]


def rate_counts(rates, tol=(0.01, 0.05)):
    """Number of fitted factors per case and how many agree with the prediction within tol."""
    r = rates[np.isfinite(rates.fitted) & np.isfinite(rates.predicted)].copy()
    r["dev"] = (r.fitted / r.predicted - 1).abs()
    rows = [dict(case=c, fits=len(g), **{f"within_{round(100 * t)}pc": int((g.dev <= t).sum()) for t in tol},
                 largest_deviation=g.dev.max()) for c, g in r.groupby("case", sort=False)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
SLOW_MODE = {"SL": "phase diffusion, $k=1$", "FHN-I": "breathing of the spot", "FHN-II": "breathing of the spot",
             "Bruss-I": "amplitude relaxation, $k=0$", "Bruss-II": "phase diffusion, $k=1$",
             "SL-2D": "phase diffusion, $(1,0)$", "FHN-II-2D": "breathing of the stripe",
             "Bruss-I-2D": "amplitude relaxation, $(0,0)$", "Bruss-II-2D": "phase diffusion, $(1,0)$"}
SECOND_MODE = {"SL-2D": "$(0,1)$", "FHN-II-2D": "$l=1$", "Bruss-I-2D": "$(1,0)$", "Bruss-II-2D": "$(0,1)$"}
STATES = ["near cycle", "moderate", "farther", "far"]


def sci(v):
    """1.2e-07 -> 1.2\\times10^{-7} (for math mode); exact zeros as 0."""
    if v == 0:
        return "0"
    m, e = f"{v:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def spectral(res, case, N, K):
    """Period and leading multipliers of a case from its result files:
    dict(T, a, rho_f, mu3) with mu3 the (signed) second transverse multiplier."""
    E1 = pd.read_csv(Path(res) / f"{case}_E1_multipliers.csv")
    df = pd.read_csv(Path(res) / f"{case}_resolution.csv")
    base = df[(df.N == N) & (df.K == K)].iloc[0]
    return dict(T=float(base["T"]), a=float(E1.modulus.values[1]), rho_f=float(E1.modulus.values[2]),
                mu3=float(E1.re.values[2]))


def cases_tex(res, names, grid):
    """Table 1.  names: {case: name in the paper} in the order of the rows; grid: {case: (N, K)}."""
    lines = []
    for c, name in names.items():
        N, K = grid[c]; s = spectral(res, c, N, K)
        branch = r"$\rho_f$" if s["rho_f"] > s["a"] ** 2 else r"$a^2$"
        lines.append(f"{name} & {N} & {K} & {s['T']:.4f} & {s['a']:.4f} & {s['a'] ** 2:.4f} & "
                     f"${s['mu3']:+.4f}$ & {branch} & {SLOW_MODE[c]} \\\\")
    return "\n".join(lines) + "\n"


def accuracy_row(res, case, N, K):
    """Largest values over the initial states: agreement of the amplitudes from the two seeds (E3),
    Koopman relation (E4), gradient on the orbit (E5), best accuracy of the inversion formula (E6),
    and the largest relative change of psi when N or K is halved and doubled."""
    res = Path(res)
    E4 = pd.read_csv(res / f"{case}_E4_koopman.csv"); E5 = pd.read_csv(res / f"{case}_E5_derivative.csv")
    E6 = pd.read_csv(res / f"{case}_E6_expansion.csv"); am = pd.read_csv(res / f"{case}_amplitudes.csv")

    def inv(g):     # smallest 3-point running maximum (an isolated dip at a sign change is not an accuracy)
        e = (np.abs(g.inversion - g.psi) / np.abs(g.psi)).values
        return np.nanmin(np.maximum(np.maximum(e[:-2], e[1:-1]), e[2:]))
    df = pd.read_csv(res / f"{case}_resolution.csv")
    psicols = [k for k in df.columns if k.startswith("psi[")]
    base = df[(df.N == N) & (df.K == K)].iloc[0]
    rel = lambda d: max((np.abs(d[k] - base[k]) / abs(base[k])).max() for k in psicols)
    return dict(case=case, seeds=am.seed_agreement.max(), koopman=E4.rel_discrepancy.max(),
                gradient=E5.abs_error.max() / np.abs(E5.adjoint).max(),
                inversion=max(inv(g) for _, g in E6.groupby("state", sort=False)),
                psi_N=rel(df[df.K == K]), psi_K=rel(df[df.N == N]))


def accuracy_tex(res, names, grid):
    """Table 4."""
    lines = []
    for c, name in names.items():
        s = accuracy_row(res, c, *grid[c])
        lines.append(f"{name} & " + " & ".join(f"${sci(s[k])}$" for k in
                     ("seeds", "koopman", "gradient", "inversion", "psi_N", "psi_K")) + " \\\\")
    return "\n".join(lines) + "\n"


def states_tex(res, names):
    """Table 2: phase / T and amplitude of the four initial states."""
    lines = []
    for c, name in names.items():
        am = pd.read_csv(Path(res) / f"{c}_amplitudes.csv").set_index("state")
        nd = 5 if c.startswith("FHN") else 6        # FHN: discretization error of psi about 4e-5
        cells = [name]
        for st in STATES:
            cells += [f"{am.loc[st, 'theta_over_T']:.4f}", f"${am.loc[st, 'psi']:+.{nd}g}$"]
        lines.append(" & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# the examples on rectangles (cases.CASES2D)
def spectral_2d(res, case, T):
    E1 = pd.read_csv(Path(res) / f"{case}_E1_multipliers.csv")
    return dict(T=T, a=float(E1.modulus.values[1]), rho_f=float(E1.modulus.values[2]), mu3=float(E1.re.values[2]),
                mu3_im=float(E1.im.values[2]), l3=int(E1.l.values[2]))


def cases_2d_tex(res, names, spec):
    """Table 1 for the rectangles.  spec: {case: dict(Lx, Ly, Nx, Ny, K, T)}; columns: name (which
    carries Lx x Ly), grid points, K, T, a, a^2, second multiplier (signed), the larger of rho_f and a^2, slowest mode, second mode."""
    lines = []
    for c, name in names.items():
        p = spec[c]; s = spectral_2d(res, c, p["T"])
        branch = r"$\rho_f$" if s["rho_f"] > s["a"] ** 2 else r"$a^2$"
        mu3 = f"${s['mu3']:+.4f}$" if abs(s["mu3_im"]) < 1e-12 else f"$|\\mu|={s['rho_f']:.4f}$"
        lines.append(f"{name} & ${p['Nx'] + 1}\\times{p['Ny'] + 1}$ & {p['K']} & "
                     f"{s['T']:.4f} & {s['a']:.4f} & {s['a'] ** 2:.4f} & {mu3} & {branch} & {SLOW_MODE[c]} & "
                     f"{SECOND_MODE[c]} \\\\")
    return "\n".join(lines) + "\n"


def accuracy_2d_row(res, case):
    """As accuracy_row; the resolution columns are the largest relative changes of psi (moderate and
    farther state) when Nx is halved and doubled (FHN: 192, 320), when K is halved and doubled
    (data/results/res2d/), and when the number of y-intervals is multiplied by 1.5 and 2
    (data/results/<case>_resolution_y.csv), where available."""
    res = Path(res)
    E4 = pd.read_csv(res / f"{case}_E4_koopman.csv"); E5 = pd.read_csv(res / f"{case}_E5_derivative.csv")
    E6 = pd.read_csv(res / f"{case}_E6_expansion.csv"); am = pd.read_csv(res / f"{case}_amplitudes.csv")

    def inv(g):
        e = (np.abs(g.inversion - g.psi) / np.abs(g.psi)).values
        return np.nanmin(np.maximum(np.maximum(e[:-2], e[1:-1]), e[2:]))
    out = dict(case=case, seeds=am.seed_agreement.max(), koopman=E4.rel_discrepancy.max(),
               gradient=E5.abs_error.max() / np.abs(E5.adjoint).max(),
               inversion=max(inv(g) for _, g in E6.groupby("state", sort=False)), psi_y=np.nan)
    p = res / "res2d"
    parts = sorted(p.glob(f"{case}_*.csv")) if p.exists() else []
    out.update(psi_N=np.nan, psi_K=np.nan)
    if parts:                    # changes with Nx at the base K and with K at the base Nx (scripts/run2d.py rxk:)
        d = pd.concat([pd.read_csv(f) for f in parts]); cb = CASES[CASES[case]["base"]]
        base = am.set_index("state").psi
        rel = lambda g: max(abs(r.psi - base[r.state]) / abs(base[r.state]) for r in g.itertuples()) if len(g) else np.nan
        out["psi_N"] = rel(d[(d.K == cb["K"]) & (d.Nx != cb["N"])])
        out["psi_K"] = rel(d[(d.Nx == cb["N"]) & (d.K != cb["K"])])
    p = res / f"{case}_resolution_y.csv"
    if p.exists():
        d = pd.read_csv(p); ny0 = d.Ny.min()
        base = d[d.Ny == ny0].set_index("state").psi
        out["psi_y"] = max(abs(r.psi - base[r.state]) / abs(base[r.state]) for r in d[d.Ny > ny0].itertuples())
    return out


def accuracy_2d_tex(res, names):
    lines = []
    for c, name in names.items():
        s = accuracy_2d_row(res, c)
        lines.append(f"{name} & " + " & ".join("--" if not np.isfinite(s[k]) else f"${sci(s[k])}$" for k in
                     ("seeds", "koopman", "gradient", "inversion", "psi_N", "psi_K", "psi_y")) + " \\\\")
    return "\n".join(lines) + "\n"
