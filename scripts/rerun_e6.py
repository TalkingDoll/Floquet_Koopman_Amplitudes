"""Rerun E6 (and the w profile) of a case with the amplitudes of data/results/<case>_amplitudes.csv."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, pandas as pd
import experiments as X
from build import get_orbit
from cases import initial_states
case = sys.argv[1]; od = get_orbit(case); states = initial_states(case, od)
if len(sys.argv) > 2:
    states = [s for s in states if s[0].replace(" ", "_") in sys.argv[2:]]
am = pd.read_csv(X.RESULTS / f"{case}_amplitudes.csv").set_index("state")
tag = "" if len(sys.argv) == 2 else "_" + "_".join(sys.argv[2:])
if tag:                      # one part of the states: do not overwrite the table of the case
    X._save = lambda df, case, name: df
amps = {n: dict(psi=am.loc[n, "psi"], tau=am.loc[n, "tau"]) for n, _ in states}
E6, R = X.E6_expansion(case, od, states, amps)
if tag:
    E6.to_csv(X.RESULTS / f"part_{case}_E6{tag}.csv", index=False)
    np.savez_compressed(X.RESULTS / f"part_{case}_E6{tag}.npz", **{k.replace(' ', '_'): v for k, v in R.items()})
else:
    np.savez_compressed(X.RESULTS / f"{case}_E6_remainders.npz", **{k.replace(' ', '_'): v for k, v in R.items()})
    if "w_profile_err" in E6:
        X.profile_line(case, od)
