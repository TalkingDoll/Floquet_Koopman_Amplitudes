"""Resolution studies and independent checks:  python run_checks.py WHAT...
WHAT in: sl_exact sl_legacy sl_res bruss_ode bruss_pd bruss1_res bruss2_res fhn1_res fhn2_res"""
import os, sys, time
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "src"))
import numpy as np
import experiments as X
import checks as C
from build import get_orbit
R = X.RESULTS; R.mkdir(exist_ok=True)
for what in sys.argv[1:]:
    t0 = time.time()
    if what == "sl_exact":
        C.sl_exact_check().to_csv(R / "SL_check_exact.csv", index=False)
    elif what == "sl_legacy":
        C.sl_legacy_check(get_orbit("SL")).to_csv(R / "SL_check_legacy.csv", index=False)
    elif what == "sl_res":
        C.resolution("SL", [(32, 600), (64, 600), (128, 600), (64, 300), (64, 1200)], get_orbit("SL"),
                     nphase=40, mmax=20).to_csv(R / "SL_resolution.csv", index=False)
    elif what == "bruss_ode":
        C.bruss_ode_check(get_orbit("Bruss-I")).to_csv(R / "Bruss-I_check_ode.csv", index=False)
    elif what == "bruss_pd":
        df, alpha = C.bruss_phase_diffusion_check()
        df["alpha"] = alpha
        df.to_csv(R / "Bruss_phase_diffusion.csv", index=False)
    elif what == "bruss1_res":
        C.resolution("Bruss-I", [(32, 800), (64, 800), (128, 800), (64, 400), (64, 1600)], get_orbit("Bruss-I"),
                     nphase=32, mmax=22).to_csv(R / "Bruss-I_resolution.csv", index=False)
    elif what == "bruss2_res":
        C.resolution("Bruss-II", [(32, 800), (64, 800), (128, 800), (64, 400), (64, 1600)], get_orbit("Bruss-II"),
                     nphase=110, mmax=60).to_csv(R / "Bruss-II_resolution.csv", index=False)
    elif what in ("fhn1_res", "fhn2_res"):
        case = "FHN-I" if what == "fhn1_res" else "FHN-II"
        nphase, mmax = (70, 36) if case == "FHN-I" else (110, 56)
        C.resolution(case, [(192, 2000), (256, 2000), (320, 2000), (256, 1000), (256, 4000)], get_orbit(case),
                     nphase=nphase, mmax=mmax).to_csv(R / f"{case}_resolution.csv", index=False)
    X.log(what, "done in", time.time() - t0)
