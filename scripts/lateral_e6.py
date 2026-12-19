"""FHN stripe on the rectangle: the four states of the paper with a stronger lateral part, so that the
second remainder (after psi^2 w) shows the multiplier rho_f of the block l = 1 instead of a^3.
To each state, c * F_s(x) cos(pi y/Ly) is added, F_s the Floquet vector of the block l = 1 carried to the
phase s of the state (for the far state its asymptotic phase, theta/T = 0.284), normalised to max |F_u| = 1.  Then the amplitude (linear
seed), E6 and the y-dependent part of the remainder, as in the paper.
usage:  python scripts/lateral_e6.py C STATE [STATE ...]      (STATE: near_cycle moderate farther far)
        python scripts/lateral_e6.py --collect C               fits and table
Output: data/results/lateral/FHN-II-2D_c<C>_<STATE>_{E6.csv,lat.csv,amp.csv}."""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd

CASE = "FHN-II-2D"
OUT = os.path.join(ROOT, "data", "results", "lateral")
TAGX = os.environ.get("LAT_TAG", "")
SFRAC = {"near cycle": 0.10, "moderate": 0.45, "farther": 0.80, "far": float(os.environ.get("LAT_FAR_S", 0.284))}


def lateral_at(od1, Ly, sfrac):
    """Floquet vector of the block l = 1 at phase sfrac * T (function of x, both components)."""
    import models2d as M2
    m1 = od1.m
    cache = os.path.join(OUT, f"{CASE}_l1_vector.npz")
    if os.path.exists(cache):
        z = np.load(cache); mu, f = complex(z["mu"]), z["f"]
    else:
        mu, f = M2.transverse_vector(od1, Ly)
        os.makedirs(OUT, exist_ok=True); np.savez(cache, mu=mu, f=f)
    m = M2.extend(m1, 2, Ly); gam = M2.lift(m, od1.gam[:-1])
    V = np.zeros((m.n, 1)); V4 = V.reshape(2, m1.N1, 3, 1)
    F = f.real.reshape(2, m1.N1)
    V4[:, :, 0, 0] = F; V4[:, :, 2, 0] = -F
    for j in range(int(round(sfrac * od1.K)) % od1.K):
        _, V = m.step(gam[j], od1.h, V)
    F = V.reshape(2, m1.N1, 3, 1)[:, :, 0, 0]
    return mu, F / np.max(np.abs(F[0]))


def states(c, names):
    from build import get_orbit
    from cases import CASES, initial_states
    od = get_orbit(CASE); od1 = get_orbit(CASES[CASE]["base"]); m = od.m
    cy = np.cos(np.pi * m.yg / m.Ly)
    out = []
    for name, y in initial_states(CASE, od):
        if name not in names:
            continue
        mu, F = lateral_at(od1, m.Ly, SFRAC[name])
        add = (F[:, :, None] * cy[None, None, :]).ravel()
        out.append((name, y + c * add))
    return od, out, mu


def run(c, names):
    import experiments as X
    from koopman import amplitude
    from cases import CASES
    os.makedirs(OUT, exist_ok=True)
    X._save = lambda df, case, name: df
    od, st, mu = states(c, names); m = od.m; cc = CASES[CASE]
    for name, y in st:
        t0 = time.time(); tag = f"{CASE}_c{c:g}{TAGX}_{name.replace(' ', '_')}"
        A = amplitude(od, y, nph=cc["NPH"], mmax=cc["MSEQ"], rate=X.seed_rate(CASE, od))
        pd.DataFrame([dict(state=name, c=c, psi=A["psi"], tau=A["tau"], theta_over_T=A["theta"] / od.T,
                           mu_l1=abs(mu), minutes=(time.time() - t0) / 60)]).to_csv(os.path.join(OUT, tag + "_amp.csv"), index=False)
        print(name, "psi", A["psi"], f"{(time.time() - t0) / 60:.1f} min", flush=True)
        E6, R = X.E6_expansion(CASE, od, [(name, y)], {name: dict(psi=A["psi"], tau=A["tau"])})
        E6.to_csv(os.path.join(OUT, tag + "_E6.csv"), index=False)
        g = E6[E6.phase_index == 0].reset_index(drop=True); Rn = R[name]
        rows = [dict(state=name, n=k, t_over_T=g.t_over_T[k], ypart=m.h1(Rn[k] - m.ymean(Rn[k])),
                     remainder=g.remainder[k], remainder2=g.remainder2[k]) for k in range(min(len(g), len(Rn)))]
        pd.DataFrame(rows).to_csv(os.path.join(OUT, tag + "_lat.csv"), index=False)
        print(name, "done", f"{(time.time() - t0) / 60:.1f} min", flush=True)


def collect(c):
    import experiments as X
    from build import get_orbit
    from koopman import fit_decay
    X._save = lambda df, case, name: df            # do not touch the tables of the paper
    od = get_orbit(CASE)
    rows = []
    for name in SFRAC:
        tag = f"{CASE}_c{c:g}{TAGX}_{name.replace(' ', '_')}"
        f = os.path.join(OUT, tag + "_E6.csv")
        if not os.path.exists(f):
            continue
        fits = X.rates_summary(CASE, od, E6=pd.read_csv(f))
        lat = pd.read_csv(os.path.join(OUT, tag + "_lat.csv"))
        fy, ky = fit_decay(lat.t_over_T.values, lat.ypart.values, nmin=2)
        fits = pd.concat([fits, pd.DataFrame([dict(case=CASE, experiment="E6 expansion", state=name, variant="ypart",
                                                   fitted=fy, npoints=ky, predicted=od.rho_f)])], ignore_index=True)
        fits["ratio"] = fits.fitted / fits.predicted
        rows.append(fits)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, f"{CASE}_c{c:g}{TAGX}_fits.csv"), index=False)
    print(df[["state", "variant", "fitted", "npoints", "predicted", "ratio"]].to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "--collect":
        collect(float(sys.argv[2]))
    else:
        run(float(sys.argv[1]), [s.replace("_", " ") for s in sys.argv[2:]])
