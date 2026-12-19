"""Run all experiments of one case:  python run_case.py CASE [only...]
Environment: KOOP_RESULTS (tables), KOOP_DATA (orbit data), KOOP_SEEDS (FHN seeds)."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "src"))
import experiments as X
from build import get_orbit
case = sys.argv[1]
only = sys.argv[2:] or None
od = get_orbit(case, verbose=True)
out = X.run_all(case, od, only=only)
R = X.load_results(case)
X.rates_summary(case, od, E2=R.get("E2"), E3=R.get("E3"), E3S=R.get("E3S"), E6=R.get("E6"), E7=R.get("E7"))
