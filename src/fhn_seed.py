import os
import numpy as np
from scipy.fft import dct
SEEDS = os.environ.get("KOOP_SEEDS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "seeds"))


def interp(y, N0, N):
    out = []
    for f in (y[:N0 + 1], y[N0 + 1:]):
        c = dct(f, type=1) / N0; c[0] *= .5; c[-1] *= .5
        cc = np.zeros(N + 1); n = min(N0, N) + 1; cc[:n] = c[:n]
        xs = np.linspace(0, np.pi, N + 1)
        out.append(np.cos(np.outer(xs, np.arange(N + 1))) @ cc)
    return np.concatenate(out)


def fhn_guess(eps, N):
    d = np.load(os.path.join(SEEDS, f"orbit_seed_{eps}.npz"))
    y0 = interp(d["y0"], 128, N) if N != 128 else d["y0"]
    return y0, float(d["T"])
