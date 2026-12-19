"""Model cases: parameters, discretisation, initial states, depths (PAPER lists the cases of the paper)."""
import numpy as np
from models import StuartLandau, FHN, Brusselator

CASES = {
    # diffusive Stuart--Landau: phase-diffusion mode dominant, rho_f = a^4 < a^2
    "SL": dict(model="SL", N=64, L=np.pi, d=0.12, omega0=1.0, K=600,
               NPH=24, MSEQ=30, MBEST=14, MBEST_Q=20, NRET_S=20, label="Stuart--Landau"),
    # FitzHugh--Nagumo oscillating spot (Nakao et al.): breathing mode dominant
    "FHN-I": dict(model="FHN", N=256, eps=0.0295, K=2000, NPH=45, MSEQ=45, MBEST=30, MBEST_Q=30, NRET_S=36,
                  label=r"FitzHugh--Nagumo, $\epsilon=0.0295$"),
    "FHN-II": dict(model="FHN", N=256, eps=0.0303, K=2000, NPH=65, MSEQ=55, MBEST=48, MBEST_Q=48, NRET_S=54,
                   label=r"FitzHugh--Nagumo, $\epsilon=0.0303$"),
    # Brusselator, uniform oscillation; small domain: amplitude mode dominant (rho_f > a^2)
    # KAPPA_Q: coefficient of the quadratic seed p = c + kappa c^2.  For Bruss-I the
    # amplitude happens to be chi = c + 0.99 c^2 + ... along the slow direction, so
    # kappa = 1 would be nearly exact there and hide the generic rate a; use -1.
    "Bruss-I": dict(model="Bruss", N=64, L=9.0, A=1.0, B=2.15, Du=1.0, Dv=2.0, K=800,
                    NPH=20, MSEQ=26, MBEST=15, MBEST_Q=15, NRET_S=21, KAPPA_Q=-1.0, label=r"Brusselator, $L=9$"),
    # large domain: phase-diffusion mode dominant (rho_f < a^2)
    "Bruss-II": dict(model="Bruss", N=64, L=20.0, A=1.0, B=2.15, Du=1.0, Dv=2.0, K=800,
                     NPH=60, MSEQ=70, MBEST=38, MBEST_Q=55, NRET_S=100, label=r"Brusselator, $L=20$"),
}

# The same models on rectangles (0,Lx) x (0,Ly), Neumann (models2d): the cycle does not depend
# on y, the states do.  base: the one-dimensional case that supplies the orbit and Floquet data.
CASES2D = {
    # (1,0) phase diffusion along x dominant; (0,1) along y second, rho_f = a^2.47 between a^3 and a^2
    "SL-2D": dict(base="SL", Ny=32, Ly=2.0, label=r"Stuart--Landau, $\pi\times 2$"),
    # (0,0) amplitude relaxation dominant, (1,0) second: as on the interval L = 9
    "Bruss-I-2D": dict(base="Bruss-I", Ny=32, Ly=6.0, label=r"Brusselator, $9\times 6$"),
    # (1,0) phase diffusion along x dominant, (0,1) along y second (no counterpart on the interval)
    "Bruss-II-2D": dict(base="Bruss-II", Ny=40, Ly=13.0, label=r"Brusselator, $20\times 13$"),
    # oscillating stripe (beta depends on x only): breathing mode dominant, the y-mode l = 1 second
    # (rho_f between a^3 and a^2); the stripe is transversally unstable for Ly > 14.0
    "FHN-II-2D": dict(base="FHN-II", Ny=32, Ly=13.3, label=r"FitzHugh--Nagumo stripe, $80\times 13.3$"),
}
for _k, _v in CASES2D.items():
    CASES[_k] = dict(CASES[_v["base"]]) | _v


# The paper shows three examples, under the names SL, FHN and Bruss (L=9), Bruss for short (the
# columns of its figures and tables).  Bruss-II, called Bruss (L=20), the Brusselator on the longer
# domain, where the slowest mode is a different one, is the subject of one subsection and one figure
# of the paper and has a row in its table of the examples.
# FHN-I is an additional parameter set, treated in the notebooks only.
PAPER = ["SL", "FHN-II", "Bruss-I"]
PAPER_NAME = {"SL": "SL", "FHN-II": "FHN", "Bruss-I": r"Bruss ($L=9$)"}
PAPER_EXTRA = {"Bruss-II": r"Bruss ($L=20$)"}


def make_model(case, **over):
    c = dict(CASES[case]); c.update(over)
    if c["model"] == "SL":
        return StuartLandau(N=c["N"], L=c["L"], d=c["d"], omega0=c["omega0"])
    if c["model"] == "FHN":
        return FHN(N=c["N"], eps=c["eps"])
    return Brusselator(N=c["N"], L=c["L"], A=c["A"], B=c["B"], Du=c["Du"], Dv=c["Dv"])


def v_scale(case, m):
    """Normalisation functional for the Floquet vector v(0) (fixes the scale of psi)."""
    kind = CASES[case]["model"]
    if kind == "SL":            # v(0) = i cos(pi x/L): first cosine coefficient of Im W equals 1
        return lambda v: m.series(v[m.N1:])[1]
    if case == "Bruss-II":      # first cosine coefficient of u equals 1 at phase 0
        return lambda v: m.series(v[:m.N1])[1]
    return None                 # unit L2 norm (FHN: u > 0 at the spot centre; Bruss-I: u-mean > 0)


def v_orient(case, m):
    kind = CASES[case]["model"]
    if kind == "FHN":
        return lambda v: v[m.N1 // 2]
    if case == "Bruss-I":
        return lambda v: np.mean(v[:m.N1])
    return None


def cosmode(m, k, l=0):
    """cos(k pi x/Lx) cos(l pi y/Ly) on the grid of m (flat); on the interval l must be 0."""
    if getattr(m, "dim", 1) == 1:
        assert l == 0
        return np.cos(k * np.pi * m.x / m.L)
    return (np.cos(k * np.pi * m.X / m.Lx) * np.cos(l * np.pi * m.Y / m.Ly)).ravel()


def cospoly(m, seed, kmax=3, lmax=2, ywt=1.0, ny_ref=None):
    """Smooth field satisfying the Neumann condition exactly: a cosine polynomial with fixed
    pseudo-random coefficients decaying like 1/(1+k+l) (those with l >= 1 times ywt);
    generic, so without reflection symmetry.  Scaled to max 1 on the grid; with ny_ref the
    maximum is taken on the grid with ny_ref y-intervals, so that the same function is
    obtained on every y-grid (resolution tests)."""
    r = np.random.default_rng(seed)
    co = r.normal(size=(kmax + 1, lmax + 1)) / (1 + np.add.outer(np.arange(kmax + 1), np.arange(lmax + 1)))
    co[:, 1:] *= ywt
    f = sum(co[k, l] * cosmode(m, k, l) for k in range(kmax + 1) for l in range(lmax + 1))
    if ny_ref is None or ny_ref == m.Ny:
        return f / np.max(np.abs(f))
    yr = np.linspace(0.0, m.Ly, ny_ref + 1)
    fr = sum(co[k, l] * np.outer(np.cos(k * np.pi * m.xg / m.Lx), np.cos(l * np.pi * yr / m.Ly))
             for k in range(kmax + 1) for l in range(lmax + 1))
    return f / np.max(np.abs(fr))


def initial_states_2d(case, od):
    """Four states on the rectangle: the cycle plus a cosine polynomial in x and y
    (Neumann-compatible, no reflection symmetry in x or y), and a far state."""
    m = od.m; kind = CASES[case]["model"]
    from koopman import gamma_at
    amps = {"SL": (0.05, 0.20, 0.40), "Bruss": (0.05, 0.15, 0.30), "FHN": (0.10, 0.15, 0.30)}[kind]
    # FHN: y-content small against psi^2, since rho_f/a^2 = 0.89 (the first remainder shows a^2 late)
    kx, ywt = (8, 0.2) if kind == "FHN" else (3, 1.0)
    out = []
    for (name, sfrac), amp, sd in zip([("near cycle", 0.10), ("moderate", 0.45), ("farther", 0.80)], amps, (11, 12, 13)):
        g = gamma_at(od, sfrac * od.T)
        ny = CASES[case]["Ny"]
        d = amp * np.concatenate([cospoly(m, sd, kx, ywt=ywt, ny_ref=ny), 0.6 * cospoly(m, sd + 100, kx, ywt=ywt, ny_ref=ny)])
        j = int(round(sfrac * od.K)) % od.K       # slow-mode content, so that psi is not accidentally small
        sg = 1.0 if od.qs[j] @ d >= 0 else -1.0
        d = d + sg * 0.6 * amp * od.vs[j] / np.max(np.abs(od.vs[j]))
        out.append((name, g + d))
    c = lambda k, l=0: cosmode(m, k, l)
    if kind == "FHN":            # the crude spot of the interval, widened in y by a small l = 1 part
        X = m.X.ravel()
        u0 = np.where(np.abs(X - 40) < 6, 1.0, -0.8) + 0.05 * c(0, 1)
        out.append(("far", np.concatenate([u0, u0 / 2])))
        return out
    if kind == "SL":
        re = 0.15 + 0.25 * c(1) - 0.1 * c(2) + 0.1 * c(0, 1) + 0.06 * c(1, 1)
        im = 0.08 + 0.2 * c(2) + 0.12 * c(1) - 0.08 * c(0, 1) + 0.05 * c(2, 1)
    else:
        re = m.A + 0.05 + 0.25 * c(1) + 0.12 * c(2) - 0.08 * c(3) + 0.15 * c(0, 1) + 0.08 * c(1, 2)
        im = m.B / m.A - 0.2 * c(1) + 0.1 * c(0, 1) + 0.06 * c(2, 1)
    out.append(("far", np.concatenate([re, im])))
    return out


def initial_states(case, od):
    """Four initial states: near the cycle, moderate, farther, far in the basin.
    None of them has a symmetry (reflection or conjugation)."""
    if "base" in CASES[case]:
        return initial_states_2d(case, od)
    m = od.m; x = m.x; L = m.L
    kind = CASES[case]["model"]
    from koopman import gamma_at
    if kind == "SL":
        def W(phi, re, im):
            Z = re + 1j * im
            Wc = np.exp(1j * phi) * Z
            return np.concatenate([Wc.real, Wc.imag])
        c1, c2, c3 = np.cos(x), np.cos(2 * x), np.cos(3 * x)
        th = 1.1 * c1 + 0.35 * c2 + 0.2 * np.cos(3 * x)
        far = (0.15 + 0.25 * c1 - 0.1 * c2) + 1j * (0.08 + 0.2 * c2 + 0.12 * c1)
        return [
            ("near cycle", W(0.30, 1 + 0.05 * c1 + 0.04 * c2, 0.10 * c1 + 0.06 * c2 + 0.04)),
            ("moderate", W(1.70, 0.85 - 0.18 * c1 + 0.10 * c3, 0.45 * c1 - 0.15 * c2 + 0.12)),
            ("farther", W(3.90, (0.7 + 0.25 * c3) * np.cos(th), (0.7 + 0.25 * c3) * np.sin(th))),
            ("far", np.concatenate([far.real, far.imag])),
        ]
    if kind == "FHN":
        specs = [("near cycle", 0.10, 0.05, 28.0), ("moderate", 0.45, 0.15, 47.0), ("farther", 0.80, 0.30, 33.0)]
        out = []
        for name, sfrac, A, xc in specs:
            g = gamma_at(od, sfrac * od.T)
            du = A * np.exp(-((x - xc) / 6.0) ** 2)
            dv = 0.5 * A * np.cos(2 * np.pi * x / L + 0.3)
            out.append((name, g + np.concatenate([du, dv])))
        u0 = np.where(np.abs(x - 40) < 6, 1.0, -0.8)
        out.append(("far", np.concatenate([u0, u0 / 2])))       # the crude spot used to find the orbit
        return out
    # Brusselator
    A, B = m.A, m.B
    bump = lambda xc, s: np.exp(-((x - xc) / s) ** 2)
    out = []
    for name, sfrac, amp, xc in [("near cycle", 0.10, 0.05, 0.3 * L), ("moderate", 0.45, 0.15, 0.62 * L),
                                 ("farther", 0.80, 0.30, 0.41 * L)]:
        g = gamma_at(od, sfrac * od.T)
        du = amp * (bump(xc, 0.12 * L) + 0.5 * np.cos(np.pi * x / L + 0.4))
        dv = -0.6 * amp * (bump(L - 0.8 * xc, 0.15 * L) - 0.4 * np.cos(2 * np.pi * x / L))
        d = np.concatenate([du, dv])
        if name != "farther":       # add some slow-mode content so that psi is not accidentally small
            j = int(round(sfrac * od.K)) % od.K
            sg = 1.0 if od.qs[j] @ d >= 0 else -1.0
            d = d + sg * 0.6 * amp * od.vs[j] / np.max(np.abs(od.vs[j]))
        out.append((name, g + d))
    u0 = A + 0.25 * np.cos(np.pi * x / L) + 0.12 * np.cos(2 * np.pi * x / L + 0.7) + 0.05
    v0 = B / A - 0.2 * np.cos(np.pi * x / L) + 0.1 * bump(0.7 * L, 0.1 * L)
    out.append(("far", np.concatenate([u0, v0])))                 # near the unstable steady state
    return out


def section_probe(case, od):
    """Probe section used for the return-time constructions: the threshold
    crossing of one local signal, {u_c(x0) = gamma_c(x0, 0)}, crossed in the
    direction of the cycle.  A generic transversal section; the section normal
    to f(gamma(0)) is avoided because in the spatially uniform cycles it is
    blind to the zero-mean slow mode (its phase error then decays like a^2 or
    faster, a special case rather than the generic rate a)."""
    m = od.m; kind = CASES[case]["model"]
    if getattr(m, "dim", 1) == 2:    # Im W (SL) or u (Brusselator) at (0.3 Lx, 0.3 Ly)
        comp = 1 if kind == "SL" else 0
        i, j = int(round(0.3 * m.Nx)), int(round(0.3 * m.Ny))
        if kind == "FHN":            # x of the steepest front of the spot (left half) at phase 0, as on the interval
            fu = np.abs(m.grid(od.fs[0][:m.N1])[:, 0]); fu[m.Nx // 2:] = 0.0; i = int(np.argmax(fu))
        idx = comp * m.N1 + i * (m.Ny + 1) + j
        n = np.zeros(m.n); n[idx] = 1.0
        return n, dict(component="uv"[comp], x0=float(m.xg[i]), y0=float(m.yg[j]), index=idx)
    if kind == "SL":                 # Im W at x0 = 0.3 L
        comp, j = 1, int(round(0.3 * m.N))
    elif kind == "Bruss":            # u at x0 = 0.3 L
        comp, j = 0, int(round(0.3 * m.N))
    else:                            # FHN: u at the steepest front of the spot (left half) at phase 0
        fu = np.abs(od.fs[0][:m.N1]); fu[m.N1 // 2:] = 0.0
        comp, j = 0, int(np.argmax(fu))
    n = np.zeros(m.n); n[comp * m.N1 + j] = 1.0
    return n, dict(component="uv"[comp], x0=float(m.x[j]), index=comp * m.N1 + j)
