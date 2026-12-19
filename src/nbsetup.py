"""Common set-up for the notebooks: paths, plotting style, cached results."""
import os, sys
from pathlib import Path

ROOT = Path(os.environ.get("KOOP_ROOT", Path.cwd()))
os.environ.setdefault("KOOP_DATA", str(ROOT / "data" / "orbits"))
os.environ.setdefault("KOOP_SEEDS", str(ROOT / "data" / "seeds"))
os.environ.setdefault("KOOP_RESULTS", str(ROOT / "data" / "results"))
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

import experiments as X
import plots as P
import checks as C
from build import get_orbit
from cases import CASES, initial_states

RES = Path(os.environ["KOOP_RESULTS"]); RES.mkdir(parents=True, exist_ok=True)
FIG = ROOT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
X.RESULTS = RES
P.setup_style()
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda v: f"{v:.6g}")


def ensure_case(case, recompute=False):
    """Orbit/Floquet data (built once, cached in data/orbits) and the result
    tables of E1--E8 (computed if missing or if recompute=True)."""
    od = get_orbit(case, verbose=True)
    if recompute or not (RES / f"{case}_E7_corollary.csv").exists():
        X.run_all(case, od)
    R = X.load_results(case)
    rates = X.rates_summary(case, od, E2=R.get("E2"), E3=R.get("E3"), E3S=R.get("E3S"),
                            E6=R.get("E6"), E7=R.get("E7"))
    rates.to_csv(RES / f"{case}_rates.csv", index=False)     # read by src/paper.py (Table 3)
    return od, R, rates


def cached(name, func, recompute=False):
    """Load data/results/<name>.csv, or compute it with func() and save it."""
    p = RES / f"{name}.csv"
    if p.exists() and not recompute:
        return pd.read_csv(p)
    df = func()
    df.to_csv(p, index=False)
    return df


def keep(name, **arrays):
    """Save the arrays behind a panel as data/results/<name>.npz (read by compose.py)."""
    np.savez(RES / f"{name}.npz", **arrays)


def show(fig, name):
    """Save a panel as figures/<name>.pdf/.png and display it."""
    P.save(fig, name, FIG)
    plt.show()
    plt.close(fig)


def orbit_table(case, od):
    d = od.diag
    m = od.m
    grid = f"{m.Nx + 1}x{m.Ny + 1}" if getattr(m, "dim", 1) == 2 else m.N
    return pd.DataFrame([dict(case=case, N=grid, K=od.K, T=od.T, mu_star=od.mu, a2=od.a ** 2,
                              rho_f=od.rho_f, branch="a^2" if od.a ** 2 > od.rho_f else "rho_f",
                              closure=d.get("closure"), qv_minus_1=d.get("qv-1", d.get("qv_minus_1")),
                              probe=f"{od.sec_info['component']}(x0={od.sec_info['x0']:.3g}"
                                    + (f", y0={od.sec_info['y0']:.3g})" if "y0" in od.sec_info else ")"))])


def resolution_y(case, recompute=False):
    """psi and Theta of two states for Ny, 1.5 Ny and 2 Ny (data/results/<case>_resolution_y.csv; scripts/run2d.py res:CASE)."""
    p = RES / f"{case}_resolution_y.csv"
    if recompute or not p.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("run2d", ROOT / "scripts" / "run2d.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        mod.job(f"res:{case}")
    return pd.read_csv(p)


def resolution_xk(case, recompute=False):
    """psi and Theta of the moderate and farther states with Nx halved and doubled (FHN: 192, 320) and K
    halved and doubled; the states of the base grid are mapped by cosine interpolation in x
    (data/results/res2d/, scripts/run2d.py rxk:CASE:NX:K).  Missing runs are computed (FHN: about 20-80 min each)."""
    import importlib.util
    cb = CASES[CASES[case]["base"]]; N, K = cb["N"], cb["K"]
    nx = (192, 320) if cb["model"] == "FHN" else (N // 2, 2 * N)
    grid = [(n, K) for n in nx] + [(N, K // 2), (N, 2 * K)]
    spec = importlib.util.spec_from_file_location("run2d", ROOT / "scripts" / "run2d.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rows = []
    for n, k in grid:
        for st in ("moderate", "farther"):
            p = RES / "res2d" / f"{case}_{n}_{k}_{st}.csv"
            if recompute or not p.exists():
                mod.job(f"rxk:{case}:{n}:{k}:{st}")
            rows.append(pd.read_csv(p))
    return pd.concat(rows, ignore_index=True)


def rates_table(rates):
    r = rates.copy()
    return r[["experiment", "state", "variant", "fitted", "predicted", "ratio", "npoints"]]


def paper_outputs(display_all=False):
    """Rebuild the tables and figures of the paper (src/paper.py) from the result files of all
    cases.  With display_all the tables, the counts of the fitted factors and the nine figures
    are shown; otherwise only the names of the files written."""
    import paper
    if not display_all:
        print("written:", ", ".join(paper.build(ROOT)))
        return
    for name, text in paper.write_tables(RES, ROOT / "tables").items():
        display(Markdown(f"**`tables/{name}`**")); print(text)
    display(Markdown("**Fitted factors and their agreement with the predictions**")); display(paper.counts(RES))

    def show_figure(fig, name):
        display(Markdown(f"**Figure {int(name.split('_')[1])}**: `figures/{name}.pdf`"))
        plt.show(); plt.close(fig)
    paper.write_figures(RES, FIG, show=show_figure)
