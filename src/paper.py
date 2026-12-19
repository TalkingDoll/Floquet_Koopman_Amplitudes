"""Everything the paper takes from this repository: the rows of its four tables (tables/) and
the nine figures figures/figure_N_<name>.pdf.  They are built from the result files
data/results/<case>_* written by notebooks 1-3 (no orbit data is needed).  The paper includes the
figure files; the table rows are typed in its own source, which does not read tables/:

    python src/paper.py          or, in a notebook,  paper.build(ROOT)

The paper shows the examples on rectangles (dim=2: SL pi x 2, the FHN stripe 80 x 13.3,
Bruss 9 x 6, and Bruss 20 x 13 in Table 1, Table 3 and Figure 9).  dim=1 builds the
earlier version with the intervals (SL, FHN, Bruss L=9 and L=20)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from cases import CASES, PAPER, PAPER_NAME, PAPER_EXTRA
import tables as TB

DIM = 2                                      # the paper: examples on rectangles
EXAMPLES_2D = {"SL-2D": r"SL ($\pi\times 2$)", "FHN-II-2D": r"FHN ($80\times 13.3$)", "Bruss-I-2D": r"Bruss ($9\times 6$)"}
ALL_NAMES_2D = EXAMPLES_2D | {"Bruss-II-2D": r"Bruss ($20\times 13$)"}
EXAMPLES = dict(PAPER_NAME)                  # the three examples: rows of Tables 2 and 4
ALL_NAMES = EXAMPLES | PAPER_EXTRA           # with Bruss (L=20): rows of Table 1, columns of Table 3
GRID = {c: (CASES[c]["N"], CASES[c]["K"]) for c in CASES}


def _T(res, c):
    """Period of the cycle of a case (on a rectangle: that of its base case on the interval)."""
    b = CASES[c].get("base", c)
    return TB.spectral(res, b, *GRID[b])["T"]


def spectra(res, dim=None):
    """Per case: T, a, rho_f and lam = log(a)/T, as needed by the reference lines of the figures."""
    out = {}
    if (dim or DIM) == 2:
        for c in ALL_NAMES_2D:
            s = TB.spectral_2d(res, c, _T(res, c))
            out[c] = SimpleNamespace(T=s["T"], a=s["a"], rho_f=s["rho_f"], lam=np.log(s["a"]) / s["T"])
        return out
    for c in ALL_NAMES:
        s = TB.spectral(res, c, *GRID[c])
        out[c] = SimpleNamespace(T=s["T"], a=s["a"], rho_f=s["rho_f"], lam=np.log(s["a"]) / s["T"])
    return out


LATERAL_FITS = "lateral/FHN-II-2D_c2_fits.csv"     # scripts/lateral_e6.py 2 ... ; --collect 2


def load_rates(res, cases=None, dim=None):
    """Fitted factors of the cases.  FHN stripe: the remainder after the second-order term is taken
    from the four states with a stronger lateral part (scripts/lateral_e6.py), since in the states of
    the paper the block l = 1 is excited too weakly to show rho_f before the floor."""
    cases = cases or tuple(ALL_NAMES_2D if (dim or DIM) == 2 else ALL_NAMES)
    df = pd.concat([pd.read_csv(Path(res) / f"{c}_rates.csv") for c in cases], ignore_index=True)
    f = Path(res) / LATERAL_FITS
    if "FHN-II-2D" in cases and f.exists():
        lat = pd.read_csv(f); lat = lat[lat.variant == "remainder2"][df.columns]
        for _, r in lat.iterrows():                  # in place, row by row (the order of the tables is kept)
            i = df.index[(df.case == "FHN-II-2D") & (df.variant == "remainder2") & (df.state == r.state)]
            df.loc[i, list(df.columns)] = r.values
    return df


def write_tables(res, tab, dim=None):
    """Write the four table bodies and data/results/table2_rates_per_state.csv; returns {file: text}."""
    res, tab = Path(res), Path(tab); tab.mkdir(exist_ok=True)
    if (dim or DIM) == 2:
        rates = load_rates(res, dim=2)
        spec = {}
        for c in ALL_NAMES_2D:
            b = CASES[c]["base"]; cb = CASES[b]
            spec[c] = dict(Lx=cb.get("L", 80.0), Ly=CASES[c]["Ly"], Nx=cb["N"], Ny=CASES[c]["Ny"], K=cb["K"], T=_T(res, c))
        out = {"cases.tex": TB.cases_2d_tex(res, ALL_NAMES_2D, spec),
               "rates.tex": TB.rates_tex(rates, TB.RATE_CASES_2D),
               "accuracy.tex": TB.accuracy_2d_tex(res, EXAMPLES_2D), "states.tex": TB.states_tex(res, EXAMPLES_2D)}
        for name, text in out.items():
            (tab / name).write_text(text)
        TB.rates_per_state(rates, TB.RATE_CASES_2D).to_csv(res / "table2_rates_per_state.csv", index=False)
        return out
    rates = load_rates(res)
    out = {"cases.tex": TB.cases_tex(res, ALL_NAMES, GRID), "rates.tex": TB.rates_tex(rates),
           "accuracy.tex": TB.accuracy_tex(res, EXAMPLES, GRID), "states.tex": TB.states_tex(res, EXAMPLES)}
    for name, text in out.items():
        (tab / name).write_text(text)
    TB.rates_per_state(rates).to_csv(res / "table2_rates_per_state.csv", index=False)
    return out


def counts(res, dim=None):
    """Fitted factors per case and their agreement with the predictions (Sec. 4.9 of the paper),
    with the numbers below and above the prediction, and the sum over the three examples in the last row."""
    two = (dim or DIM) == 2
    rates = load_rates(res, dim=dim)
    df = TB.rate_counts(rates)
    r = rates[np.isfinite(rates.fitted) & np.isfinite(rates.predicted)]
    df["below"] = [int((g.fitted < g.predicted).sum()) for _, g in r.groupby("case", sort=False)]
    df["above"] = [int((g.fitted > g.predicted).sum()) for _, g in r.groupby("case", sort=False)]
    ex = list(EXAMPLES_2D) if two else PAPER
    tot = df[df.case.isin(ex)].sum(numeric_only=True)
    tot["largest_deviation"] = df[df.case.isin(ex)].largest_deviation.max()
    df.loc[len(df)] = dict(case=" + ".join(ex), **tot)
    return df.astype({k: int for k in df.columns if k.startswith(("fits", "within", "below", "above"))})


def write_figures(res, figdir, show=None, dim=None):
    """Draw and save the nine figures; show(fig, name) is called for each (default: close it)."""
    import experiments as X
    import plots as P
    import compose
    P.setup_style()
    compose.use_cases(dim or DIM)
    od = spectra(res, dim)
    pred = {c: X.predicted_rates(c, od[c]) for c in od}
    return compose.compose_all(figdir, res, od, pred, show=show)


def build(root=".", show=None, dim=None):
    """Tables and figures of the paper; returns the names of the files written."""
    root = Path(root)
    res = root / "data" / "results"
    t = write_tables(res, root / "tables", dim=dim)
    f = write_figures(res, root / "figures", show=show, dim=dim)
    return [f"tables/{k}" for k in t] + [f"figures/{k}.pdf" for k in f]


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    here = Path(__file__).resolve().parent.parent
    for name in build(here):
        print(name)
    print(counts(here / "data" / "results").to_string(index=False))
