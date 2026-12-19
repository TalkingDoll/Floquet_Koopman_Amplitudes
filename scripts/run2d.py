"""Run the experiments of the rectangle cases in parallel processes (one thread each).
usage:  python scripts/run2d.py JOB [JOB ...]      e.g.  FHN-II-2D:E2  FHN-II-2D:E3  FHN-II-2D:E5  FHN-II-2D:E7  res:SL-2D
  CASE:E2   phase (E2)
  CASE:E3   amplitudes and everything that uses them (E3, E3S, E6, E8, E4)
  CASE:E5   gradient on the orbit
  CASE:E7   equal phase, equal or different amplitude
  CASE      all of them in one process
  res:CASE  psi and Theta of two states for Ny, 1.5 Ny and 2 Ny (data/results/CASE_resolution_y.csv)
  rxk:CASE:NX:K[:STATE]  psi and Theta of the moderate and farther states (or one of them) with Nx
            x-intervals and K steps per period; the states of the base grid are mapped by cosine
            interpolation in x (data/results/res2d/CASE_NX_K_STATE.csv, collected by collect_resolution)
Logs: logs2d/<job>.txt.  The orbit data of the base case must be in data/orbits."""
import os, sys, subprocess, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = {"E2": ("E2",), "E3": ("E3", "E3S", "E6", "E8", "E4"), "E5": ("E5",), "E7": ("E7",)}


def job(spec):
    sys.path.insert(0, os.path.join(ROOT, "src"))
    if spec.startswith("res:"):
        import pandas as pd
        import experiments as X
        from build import get_orbit
        from cases import CASES, initial_states
        from koopman import amplitude
        case = spec[4:]; c = CASES[case]; rows = []
        for Ny in (c["Ny"], 3 * c["Ny"] // 2, 2 * c["Ny"]):
            od = get_orbit(case, Ny=Ny)
            for name, y in initial_states(case, od)[1:3]:
                A = amplitude(od, y, nph=c["NPH"], mmax=c["MSEQ"], rate=X.seed_rate(case, od))
                rows.append(dict(Ny=Ny, state=name, psi=A["psi"], theta_over_T=A["theta"] / od.T))
                X.log(case, "res", Ny, name, A["psi"])
        pd.DataFrame(rows).to_csv(X.RESULTS / f"{case}_resolution_y.csv", index=False)
        return
    if spec.startswith("rxk:"):
        import numpy as np, pandas as pd
        import experiments as X
        from build import get_orbit
        from cases import CASES, initial_states
        from koopman import amplitude
        from fhn_seed import interp
        parts = spec.split(":"); case, N, K = parts[1], int(parts[2]), int(parts[3])
        which = parts[4:] or ["moderate", "farther"]
        c = CASES[case]; od0 = get_orbit(case); N0, Ny = od0.m.Nx, od0.m.Ny
        st = {n: y for n, y in initial_states(case, od0) if n in which}
        del od0
        od = get_orbit(case, N=N, K=K)
        out = os.path.join(X.RESULTS, "res2d"); os.makedirs(out, exist_ok=True)
        for name, y in st.items():
            if N != N0:
                Y = y.reshape(2, N0 + 1, Ny + 1)
                cols = [interp(np.concatenate([Y[0, :, j], Y[1, :, j]]), N0, N) for j in range(Ny + 1)]
                y = np.stack([np.stack([cl[:N + 1], cl[N + 1:]]) for cl in cols], axis=-1).ravel()
            A = amplitude(od, y, nph=c["NPH"], mmax=c["MSEQ"], rate=X.seed_rate(case, od))
            pd.DataFrame([dict(case=case, Nx=N, K=K, Ny=Ny, T=od.T, mu_star=od.mu, rho_f=od.rho_f, state=name,
                               psi=A["psi"], theta_over_T=A["theta"] / od.T)]).to_csv(
                os.path.join(out, f"{case}_{N}_{K}_{name.replace(' ', '_')}.csv"), index=False)
            X.log(case, "rxk", N, K, name, A["psi"])
        return
    import experiments as X
    case, _, part = spec.partition(":")
    X.run_all(case, only=PARTS[part] if part else None)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--job":
        job(sys.argv[2]); sys.exit()
    os.makedirs(os.path.join(ROOT, "logs2d"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = []
    for spec in sys.argv[1:]:
        log = open(os.path.join(ROOT, "logs2d", spec.replace(":", "_") + ".txt"), "w")
        procs.append((spec, subprocess.Popen([sys.executable, __file__, "--job", spec], stdout=log, stderr=subprocess.STDOUT, env=env)))
    t0 = time.time()
    for spec, p in procs:
        p.wait(); print(f"{spec}: exit {p.returncode} after {(time.time() - t0) / 60:.1f} min", flush=True)
