"""Rerun E4 (Koopman relation) of a case with the amplitudes of data/results/<case>_amplitudes.csv."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import pandas as pd
import experiments as X
from build import get_orbit
from cases import initial_states
case = sys.argv[1]; od = get_orbit(case); states = initial_states(case, od)
am = pd.read_csv(X.RESULTS / f"{case}_amplitudes.csv").set_index("state")
amps = {n: dict(psi=am.loc[n, "psi"]) for n, _ in states}
print(X.E4_koopman(case, od, states, amps).to_string(index=False))
