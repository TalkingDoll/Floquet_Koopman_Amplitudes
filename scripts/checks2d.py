"""Independent checks of the amplitudes on the rectangle (cf. checks.sl_legacy_check, checks.bruss_ode_check).
  python scripts/checks2d.py sl      SL pi x 2: moderate and farther state, Strang splitting (exact reaction
                                     and diffusion, co-rotating frame) with Richardson extrapolation
  python scripts/checks2d.py bruss   Bruss 9 x 6: spatially uniform states on the rectangle against the
                                     amplitude of the kinetics ODE (DOP853)
Results: data/results/SL-2D_strang_check.csv, data/results/Bruss-I-2D_ode_check.csv."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import checks as C

if __name__ == "__main__":
    print({"sl": C.sl_strang_2d, "bruss": C.bruss_ode_2d}[sys.argv[1]]())
