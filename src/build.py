"""Build (or load) orbit/Floquet data for a case."""
import os, sys
import numpy as np
from cases import CASES, make_model, v_scale, v_orient
from floquet import OrbitData, Loaded

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root (src/..)
DATA = os.environ.get("KOOP_DATA", os.path.join(_ROOT, "data", "orbits"))


def orbit_guess(case, m):
    c = CASES[case]
    if c["model"] == "SL":
        return np.concatenate([np.ones(m.N1), np.zeros(m.N1)]), 2 * np.pi / c["omega0"]
    if c["model"] == "Bruss":
        from reference import bruss_cycle
        yc, Tc, _ = bruss_cycle(c["A"], c["B"])
        return np.concatenate([np.full(m.N1, yc[0]), np.full(m.N1, yc[1])]), Tc
    raise ValueError("FHN orbits are built from the stored seeds (build_fhn.py)")


def get_orbit(case, K=None, N=None, verbose=False, rebuild=False, second_order=True, Ny=None):
    c = CASES[case]
    if "base" in c:          # rectangle: tensor extension of the one-dimensional data (models2d)
        from models2d import extend, tensor_orbit
        od1 = get_orbit(c["base"], K=K, N=N, verbose=verbose, rebuild=rebuild, second_order=second_order)
        m = extend(od1.m, Ny or c["Ny"], c["Ly"])
        path = os.path.join(DATA, f"transverse_{c['base']}_{od1.m.N}_{od1.K}_Ly{c['Ly']}.npz")
        if os.path.exists(path) and not rebuild:          # multipliers of the blocks l = 1..3 (do not depend on Ny)
            d = np.load(path); tm = [(int(l), complex(z)) for l, z in zip(d["l"], d["mu"])]
        else:
            from models2d import transverse_multipliers
            tm = transverse_multipliers(od1, c["Ly"])
            np.savez(path, l=np.array([t[0] for t in tm]), mu=np.array([t[1] for t in tm]))
        od = tensor_orbit(od1, m, tm=tm)
        return _with_probe(case, od)
    K = K or c["K"]; N = N or c["N"]
    m = make_model(case, N=N)
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"od_{case}_{N}_{K}.npz")
    if os.path.exists(path) and not rebuild:
        return _with_probe(case, Loaded(m, path))
    if c["model"] == "FHN":
        from fhn_seed import fhn_guess
        y0, T0 = fhn_guess(c["eps"], N)
    else:
        y0, T0 = orbit_guess(case, m)
    od = OrbitData(m, y0, T0, K, verbose=verbose, scale=v_scale(case, m), orient=v_orient(case, m))
    if second_order and od.mu > 0 and od.rho_f < od.a ** 2:
        od.second_order_term()
    od.save(path)
    return _with_probe(case, Loaded(m, path))


def _with_probe(case, od):
    from cases import section_probe
    od.sec_n, od.sec_info = section_probe(case, od)
    return od
