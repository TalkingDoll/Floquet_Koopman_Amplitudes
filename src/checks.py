"""Resolution studies and independent cross-checks.

resolution(case, grid, od_base, ...): Floquet multipliers and amplitudes of two
    states for several spatial (N) and temporal (K steps per period)
    resolutions.  The amplitude is computed with the ordinary-section formula
    (probe section, actual return times), which needs only gamma(0), T and the
    monodromy matrix of each discretisation.
sl_exact_check: SL multipliers and second-order term against the exact formulas.
sl_legacy_check: SL amplitudes of the reflection--conjugation symmetric
    phase-zero states of the earlier notebook, recomputed with an independent
    second-order Strang splitting (exact reaction flow, exact diffusion) in the
    co-rotating frame, for three time steps.
bruss_ode_check: Brusselator L = 9; for spatially uniform states the PDE
    amplitude must equal the amplitude of the ODE limit cycle (continuous-time
    DOP853 integration, ordinary section).
bruss_phase_diffusion_check: k = 1 Floquet exponent versus Kuramoto's
    phase-diffusion law -alpha (pi/L)^2 for increasing L.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.fft import dct, idct, dctn, idctn
from cases import CASES, make_model, initial_states, v_scale, v_orient, section_probe
from floquet import find_orbit
from fhn_seed import interp


class _Mini:
    """gamma(0), T, multipliers, w, v(0) and f(gamma(0)) for one discretisation."""

    def __init__(self, case, N, K, y0, T0):
        self.m = m = make_model(case, N=N)
        self.K = K
        y0, T, M = find_orbit(m, y0, T0, K, verbose=False)
        self.T = T; self.h = T / K
        mu, R = np.linalg.eig(M); order = np.argsort(-np.abs(mu)); mu, R = mu[order], R[:, order]
        i1 = int(np.argmin(np.abs(mu - 1))); cand = [i for i in range(len(mu)) if i != i1]
        self.mu_all = mu; self.mu = float(mu[cand[0]].real); self.a = abs(self.mu)
        self.rho_f = float(abs(mu[cand[1]])); self.mu_next = mu[cand[1]]
        v0 = np.real(R[:, cand[0]])
        sc = v_scale(case, m)
        if sc is not None:
            v0 = v0 / sc(v0)
        else:
            v0 /= m.l2(v0)
            o = v_orient(case, m)
            if o is not None and o(v0) < 0:
                v0 = -v0
        muL, Lv = np.linalg.eig(M.T); j = int(np.argmin(np.abs(muL - self.mu)))
        w = np.real(Lv[:, j]); self.w = w / (w @ v0); self.v0 = v0
        self.y0 = y0
        samp = [y0.copy()]; yy = y0.copy()
        for j in range(K):
            yy = m.step(yy, self.h)
            if (j + 1) % max(1, K // 50) == 0:
                samp.append(yy.copy())
        self.gam = np.array(samp)                 # coarse orbit samples (radius test only)
        self.fs = np.array([m.rhs(y0)])
        self.sec_n, self.sec_info = section_probe(case, self)


def section_amplitude(mini, y, nret):
    """Ordinary-section values e^{-lam s_m} w.(Phi^{s_m} y - gamma(0)), m = 1..nret."""
    from koopman import hyperplane_hits
    hits, st = hyperplane_hits(mini, y, nret, record=True)
    lam = np.log(mini.mu) / mini.T
    return np.array([np.exp(-lam * s) * (mini.w @ (x - mini.y0)) for s, x in zip(hits, st)])


def best_of(vals, mmin=2):
    """Value of a convergent sequence at its smallest Cauchy difference (before
    the amplified discretisation/rounding errors take over): (value, m, cauchy)."""
    vals = np.asarray(vals)
    d = np.abs(np.diff(vals)) / np.abs(vals[1:])
    j = mmin + int(np.argmin(d[mmin:]))
    return vals[j + 1], j + 1, d[j]


def probe_amplitude(mini, y, nphase, mmax):
    """Amplitude from forward evolution with the minimal orbit data of one
    discretisation: phase from the probe-section return times (error O(a^n)),
    then the return iteration chi_m = mu^{-m} w.(P^m Phi^tau y - gamma(0))
    on the time grid.  Returns (psi, m*, cauchy, Theta)."""
    from koopman import hyperplane_hits
    hits = hyperplane_hits(mini, y, nphase)
    theta = (-hits[-1]) % mini.T
    tau = (mini.T - theta) % mini.T
    n = int(np.floor(tau / mini.h + 1e-12)); r = tau - n * mini.h
    ys = y.copy()
    for _ in range(n):
        ys = mini.m.step(ys, mini.h)
    if r > 1e-13:
        ys = mini.m.step(ys, r)
    lam = np.log(mini.mu) / mini.T
    vals = [np.exp(-lam * tau) * (mini.w @ (ys - mini.y0))]
    for k in range(1, mmax + 1):
        for _ in range(mini.K):
            ys = mini.m.step(ys, mini.h)
        vals.append(np.exp(-lam * tau) * mini.mu ** (-k) * (mini.w @ (ys - mini.y0)))
    psi, mstar, cauchy = best_of(vals)
    return psi, mstar, cauchy, theta


def map_state(y, N0, N):
    return interp(y, N0, N) if N != N0 else y.copy()


def resolution(case, grid, od_base, nphase, mmax, states_idx=(1, 2)):
    """grid: list of (N, K).  Initial states are defined on the base grid and
    mapped spectrally (cosine interpolation) to the other grids.  For each
    discretisation: T, mu_star, rho_f, and the phase and amplitude of two states."""
    c = CASES[case]; N0 = c["N"]
    states = initial_states(case, od_base)
    rows = []
    for N, K in grid:
        mini = _Mini(case, N, K, map_state(od_base.gam[0], N0, N), od_base.T)
        row = dict(case=case, N=N, K=K, T=mini.T, mu_star=mini.mu, rho_f=mini.rho_f)
        for i in states_idx:
            name, y = states[i]
            psi, mstar, cauchy, theta = probe_amplitude(mini, map_state(y, N0, N), nphase, mmax)
            row[f"theta/T[{name}]"] = theta / mini.T
            row[f"psi[{name}]"] = psi
            row[f"cauchy[{name}]"] = cauchy
        rows.append(row)
        print(case, {k: (f"{v:.12g}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def sl_exact_check(Ks=(300, 600, 1200), N=64):
    """Multipliers and the second-order term of the SL cycle against the exact values."""
    from floquet import OrbitData
    from reference import sl_exact_multipliers, sl_exact_w
    c = CASES["SL"]; rows = []
    exact = sl_exact_multipliers(c["d"], c["L"], c["omega0"])
    mu_ex = [e for e in exact if not (e[0] == 0 and e[1] == "phase")]
    mu_star, rho_ex = mu_ex[0][2], mu_ex[1][2]
    for K in Ks:
        m = make_model("SL", N=N)
        y0 = np.concatenate([np.ones(m.N1), np.zeros(m.N1)])
        od = OrbitData(m, y0, 2 * np.pi / c["omega0"], K, verbose=False, scale=v_scale("SL", m))
        od.second_order_term()
        # exact w in the lab frame at phase s: rotate the co-rotating (radial) profile
        x = m.x; wr = sl_exact_w(c["d"], c["L"], c["omega0"], x)
        errs = []
        for j in range(0, K, K // 10):
            s = j * od.h; ph = np.exp(1j * c["omega0"] * s)
            g = od.gam[j][:m.N1] + 1j * od.gam[j][m.N1:]
            rot = g / np.abs(g)                     # e^{i(omega s + phase of gamma(0))}
            W = rot * wr
            wex = np.concatenate([W.real, W.imag])
            errs.append(m.h1(od.ws[j] - wex) / m.h1(wex))
        rows.append(dict(K=K, N=N, T_err=abs(od.T - 2 * np.pi), mu_err=abs(od.mu - mu_star),
                         rho_f_err=abs(od.rho_f - rho_ex), w_rel_err=max(errs)))
        print("SL exact", rows[-1], flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def _strang_sl(Z, dt, d, kw):
    def reac(z, h):
        r2 = np.abs(z) ** 2
        return z / np.sqrt(r2 + (1 - r2) * np.exp(-2 * h))

    def diff(z, h):
        cr = dct(z.real, type=1); ci = dct(z.imag, type=1)
        E = np.exp(-d * kw ** 2 * h)
        return idct(cr * E, type=1) + 1j * idct(ci * E, type=1)
    return reac(diff(reac(Z, dt / 2), dt), dt / 2)


def sl_legacy_amplitude(Z0, steps_per_period, nret=16, N=64):
    """psi of a phase-zero co-rotating state by chi_m = mu^{-m} c_1(Im P^m Z0),
    Strang splitting with dt = T/steps; mu taken as the exact multiplier."""
    c = CASES["SL"]; L, d = c["L"], c["d"]
    kw = np.arange(N + 1) * np.pi / L
    T = 2 * np.pi / c["omega0"]; dt = T / steps_per_period
    mu = np.exp(-d * (np.pi / L) ** 2 * T)
    x = np.linspace(0, L, N + 1)

    def c1(f):
        a = dct(f, type=1) / N; a[0] *= .5; a[-1] *= .5
        return a[1]
    Z = Z0.astype(complex).copy(); vals = [c1(Z.imag)]
    for mret in range(1, nret + 1):
        for _ in range(steps_per_period):
            Z = _strang_sl(Z, dt, d, kw)
        vals.append(mu ** (-mret) * c1(Z.imag))
    return np.array(vals)


def sl_legacy_check(od, steps=(300, 600, 1200, 2400), nph=24, mmax=14):
    """Symmetric phase-zero states Z0 = (1 + r cos 2x) + i (s cos x + f cos 3x)
    of the earlier notebook: amplitude by the present code (ETDRK4, lab frame)
    and by the independent Strang code (co-rotating frame)."""
    from koopman import amplitude
    m = od.m; x = m.x
    specs = [("near cycle", 0.08, 0.06, 0.04), ("moderate", 0.20, 0.10, 0.08), ("farther in basin", 0.35, 0.14, 0.12)]
    legacy = {"near cycle": 0.07784551, "moderate": 0.18937802, "farther in basin": 0.32004751}
    rows = []
    for name, s, f, r in specs:
        Z0 = (1 + r * np.cos(2 * x)) + 1j * (s * np.cos(x) + f * np.cos(3 * x))
        y = np.concatenate([Z0.real, Z0.imag])
        A = amplitude(od, y, nph=nph, mmax=mmax + 6, mbest=mmax + 6)
        row = dict(state=name, theta_over_T=((A["theta"] / od.T + 0.5) % 1) - 0.5, psi_present=A["psi"],
                   psi_legacy_notebook=legacy[name])
        for st in steps:
            row[f"psi_strang_{st}"] = sl_legacy_amplitude(Z0, st)[-1]
        rows.append(row)
        print("SL legacy", row, flush=True)
    df = pd.DataFrame(rows)
    # Richardson extrapolation of the second-order Strang values
    s1, s2 = steps[-2], steps[-1]
    df["psi_strang_extrapolated"] = (4 * df[f"psi_strang_{s2}"] - df[f"psi_strang_{s1}"]) / 3
    df["rel_diff_extrap_vs_present"] = np.abs(df.psi_strang_extrapolated - df.psi_present) / np.abs(df.psi_present)
    return df


# ---------------------------------------------------------------------------
def bruss_ode_check(od, amps=(0.05, 0.15, 0.3), phases=(0.1, 0.45, 0.8), nret=40):
    """Uniform perturbations of the L = 9 cycle stay uniform; their PDE amplitude
    must coincide with the ODE amplitude for the same normalisation of v(0)."""
    from koopman import amplitude, gamma_at
    from reference import bruss_ode_amplitude
    c = CASES["Bruss-I"]; m = od.m; N1 = m.N1
    g0 = np.array([od.gam[0][0], od.gam[0][N1]]); v0 = np.array([od.v0[0], od.v0[N1]])
    rows = []
    for A_, sf in zip(amps, phases):
        g = gamma_at(od, sf * od.T)
        du, dv = A_, -0.7 * A_
        y = g + np.concatenate([np.full(N1, du), np.full(N1, dv)])
        Ap = amplitude(od, y, nph=c["NPH"], mmax=c["MBEST"] + 8)
        Ap["psi"] = best_of(Ap["psi_seqs"][0])[0]      # value at the smallest Cauchy difference
        T, mus, lam, out = bruss_ode_amplitude(c["A"], c["B"], g0, v0, np.array([y[0], y[N1]]), nret=nret)
        psi_ode, mstar, cau = best_of(out[:, 1])
        rows.append(dict(perturbation=A_, start_phase_over_T=sf, psi_pde=Ap["psi"], psi_ode=psi_ode,
                         ode_returns=mstar, ode_cauchy=cau, rel_diff=abs(Ap["psi"] - psi_ode) / abs(psi_ode),
                         T_pde=od.T, T_ode=T, mu_pde=od.mu, mu_ode=mus))
        print("Bruss ODE", rows[-1], flush=True)
    return pd.DataFrame(rows)


def bruss_phase_diffusion_check(Ls=(9, 12, 16, 20, 30, 40, 60)):
    from reference import bruss_mode_multipliers, bruss_phase_diffusion
    c = CASES["Bruss-I"]
    alpha, T = bruss_phase_diffusion(c["A"], c["B"], c["Du"], c["Dv"])
    rows = []
    for L in Ls:
        T_, out = bruss_mode_multipliers(c["A"], c["B"], c["Du"], c["Dv"], L, kmax=3)
        k1 = [z for k, z in out if k == 1]
        mu1 = max(k1, key=abs)
        lam1 = np.log(abs(mu1)) / T_
        k0 = [z for k, z in out if k == 0 and abs(z - 1) > 1e-6][0]
        rows.append(dict(L=L, lam_k1=lam1, kuramoto=-alpha * (np.pi / L) ** 2,
                         ratio=lam1 / (-alpha * (np.pi / L) ** 2), mu_k1=abs(mu1), mu_k0=abs(k0),
                         dominant="k=1 (phase)" if abs(mu1) > abs(k0) else "k=0 (amplitude)"))
    df = pd.DataFrame(rows); df.attrs["alpha"] = alpha
    return df, alpha


def bruss_domain_scan(Ls=None):
    """Brusselator: multipliers of the phase-diffusion mode k=1 and of the uniform amplitude mode k=0
    as functions of the domain length L, and the lengths at which
    L_mode:          the slowest mode changes (mu_k1 = mu_k0),
    L_regime:        the regime of the remainder changes on the long side (mu_k1^2 = mu_k0),
    L_regime_short:  it changes on the short side (mu_k1 = mu_k0^2),
    L_complex:       the two k=1 multipliers meet; below it they are a complex pair."""
    from reference import bruss_mode_multipliers
    from scipy.optimize import brentq
    c = CASES["Bruss-I"]
    def k1(L):
        _, out = bruss_mode_multipliers(c["A"], c["B"], c["Du"], c["Dv"], L, kmax=2)
        return out, [z for k, z in out if k == 1]
    def mus(L):
        out, z1 = k1(L)
        mu0 = [abs(z) for k, z in out if k == 0 and abs(z - 1) > 1e-6][0]
        return max(abs(z) for z in z1), mu0
    def disc(L):            # (z1 - z2)^2 of the k=1 pair: negative for a complex pair
        z = k1(L)[1]
        return ((z[0] - z[1]) ** 2).real
    Ls = np.linspace(6.0, 30.0, 49) if Ls is None else np.asarray(Ls, float)
    rows = [dict(L=L, mu_k1=mus(L)[0], mu_k0=mus(L)[1]) for L in Ls]
    df = pd.DataFrame(rows)
    L_mode = brentq(lambda L: mus(L)[0] - mus(L)[1], 9.0, 14.0, xtol=1e-4)
    L_regime = brentq(lambda L: mus(L)[0] ** 2 - mus(L)[1], 11.0, 20.0, xtol=1e-4)
    L_regime_short = brentq(lambda L: mus(L)[0] - mus(L)[1] ** 2, 7.0, 9.0, xtol=1e-4)
    L_complex = brentq(disc, 8.0, 9.5, xtol=1e-4)
    return df.assign(L_mode=L_mode, L_regime=L_regime, L_regime_short=L_regime_short, L_complex=L_complex)


def bruss_domain_map(Lx=None, Ly=None, kmax=3):
    """Brusselator on the rectangle Lx x Ly: slowest and second slowest decay factor over the
    cosine modes (k, l), k, l <= kmax, from the block multipliers (reference.bruss_block_multipliers,
    interpolated in q^2).  For (k, l) = (0, 0) the multiplier 1 of the phase is left out.
    Columns: Lx, Ly, slow (k, l of the slowest mode), a, second (its k, l), rho_f, regime
    (rho_f < a^2: second-order term visible)."""
    from reference import bruss_block_multipliers
    c = CASES["Bruss-I"]
    Lx = np.linspace(5.0, 30.0, 101) if Lx is None else np.asarray(Lx, float)
    Ly = Lx if Ly is None else np.asarray(Ly, float)
    qmax = (kmax * np.pi / min(Lx.min(), Ly.min())) ** 2 * 2
    q2 = np.concatenate([[0.0], np.geomspace(1e-4, qmax, 400)])
    mu = bruss_block_multipliers(c["A"], c["B"], c["Du"], c["Dv"], q2)
    lead = np.abs(mu[:, 0]); lead[0] = abs(mu[0, 1])          # q = 0: the non-unit multiplier
    f = lambda q: np.interp(np.log(q + 1e-4), np.log(q2 + 1e-4), np.log(lead))
    modes = [(k, l) for k in range(kmax + 1) for l in range(kmax + 1)]
    rows = []
    for X in Lx:
        for Y in Ly:
            m = np.exp([f((k * np.pi / X) ** 2 + (l * np.pi / Y) ** 2) for k, l in modes])
            i = np.argsort(-m)
            rows.append(dict(Lx=X, Ly=Y, slow=str(modes[i[0]]), a=m[i[0]], second=str(modes[i[1]]), rho_f=m[i[1]],
                             regime="rho_f<a^2" if m[i[1]] < m[i[0]] ** 2 else "rho_f>a^2"))
    return pd.DataFrame(rows), pd.DataFrame(dict(q2=q2, mu1=mu[:, 0], mu2=mu[:, 1]))


def transverse_scan(case_1d, qs, k=10, iters=8):
    """Cycle independent of y (FHN stripe): the three largest multipliers of the block cos(q y) of the
    period map for each wave number q along y (xi_y in the paper), by subspace iteration with k vectors (the leading multipliers are
    well separated from the rest).  Columns q, Ly1 = pi/q (Ly for which l = 1 has this q), mu1, mu2, abs1, abs2."""
    import models2d as M2
    from build import get_orbit
    od1 = get_orbit(case_1d); m1 = od1.m; n1 = m1.n
    rows = []
    for q in qs:
        m = M2.extend(m1, 2, np.pi / q); gam = M2.lift(m, od1.gam[:-1])
        Q = np.linalg.qr(np.random.default_rng(0).normal(size=(n1, k)))[0]
        for _ in range(iters):
            V = np.zeros((m.n, k)); V4 = V.reshape(2, m1.N1, 3, k); Q4 = Q.reshape(2, m1.N1, k)
            V4[:, :, 0, :] = Q4; V4[:, :, 2, :] = -Q4
            for j in range(od1.K):
                _, V = m.step(gam[j], od1.h, V)
            W = V.reshape(2, m1.N1, 3, k)[:, :, 0, :].reshape(n1, k)
            H = Q.T @ W; Q = np.linalg.qr(W)[0]
        ev = np.linalg.eigvals(H); ev = ev[np.argsort(-np.abs(ev))]
        rows.append(dict(q=q, Ly1=np.pi / q, mu1=ev[0], mu2=ev[1], abs1=abs(ev[0]), abs2=abs(ev[1])))
    return pd.DataFrame(rows)


def lateral_vector(case_2d, res):
    """Leading multiplier of the block l = 1 and its Floquet vector at s = 0 (function of x), for the
    first figure of the domain section: data/results/<case>_lateral.npz."""
    import models2d as M2
    from build import get_orbit
    c = CASES[case_2d]; od1 = get_orbit(c["base"])
    mu, f = M2.transverse_vector(od1, c["Ly"])
    np.savez_compressed(Path(res) / f"{case_2d}_lateral.npz", x=od1.m.x, Ly=c["Ly"], mu=mu, f=f,
                        gamma_u=od1.gam[0][:od1.m.N1], v_u=od1.vs[0][:od1.m.N1])
    return mu


# ---------------------------------------------------------------------------
# independent checks on the rectangle (scripts/checks2d.py)
def RESULTS_DIR():
    import experiments as X
    return X.RESULTS


def strang_period_map(m, d, steps):
    """One period T = 2 pi of SL in the co-rotating frame by Strang splitting with dt = T/steps."""
    dt = 2 * np.pi / steps; E = np.exp(-d * m.q2 * dt)
    reac = lambda z, h: z / np.sqrt(np.abs(z) ** 2 + (1 - np.abs(z) ** 2) * np.exp(-2 * h))
    diff = lambda z: idctn(dctn(z.real, type=1) * E, type=1) + 1j * idctn(dctn(z.imag, type=1) * E, type=1)

    def P(Z):
        for _ in range(steps):
            Z = reac(diff(reac(Z, dt / 2)), dt / 2)
        return Z
    return P


def sl_strang_2d(steps=(1200, 2400), nph=12, nret=20):
    from build import get_orbit
    case = "SL-2D"; c = CASES["SL"]; od = get_orbit(case); m = od.m
    d, w0 = c["d"], c["omega0"]; T = 2 * np.pi / w0
    lam = -d * (np.pi / m.Lx) ** 2; mu = np.exp(lam * T)
    am = pd.read_csv(RESULTS_DIR() / f"{case}_amplitudes.csv").set_index("state")
    c10 = lambda Z: m.series(Z.imag)[1, 0]
    rows = []
    for name, y in initial_states(case, od)[1:3]:
        Z0 = (y[:m.N1] + 1j * y[m.N1:]).reshape(m.shape)
        row = dict(state=name, psi_etdrk4=am.loc[name, "psi"])
        for st in steps:
            P = strang_period_map(m, d, st)
            Z = Z0.copy()                       # phase: the mean field after nph periods (linear isochron of SL)
            for _ in range(nph):
                Z = P(Z)
            M = np.sum(m.wq * Z.ravel()) / (m.Lx * m.Ly)
            Zr = Z0 * np.exp(-1j * np.angle(M))   # rotation to the isochron of phase 0 (psi is rotation invariant)
            vals = [c10(Zr)]
            for k in range(1, nret + 1):
                Zr = P(Zr); vals.append(mu ** (-k) * c10(Zr))
            vals = np.array(vals); r = mu ** 2                  # the linear seed is odd: rate mu^2
            E = vals[1:] + (vals[1:] - vals[:-1]) * r / (1 - r)  # leading term removed
            k = int(np.argmin(np.abs(np.diff(E)))) + 1
            row[f"psi_strang_{st}"] = E[k]; row[f"theta_over_T_strang_{st}"] = (np.angle(M) / w0 / T) % 1.0
        s1, s2 = steps
        row["psi_strang_extrapolated"] = (4 * row[f"psi_strang_{s2}"] - row[f"psi_strang_{s1}"]) / 3
        row["theta_over_T_etdrk4"] = am.loc[name, "theta_over_T"]
        row["rel_diff"] = abs(row["psi_strang_extrapolated"] - row["psi_etdrk4"]) / abs(row["psi_etdrk4"])
        rows.append(row); print(row, flush=True)
    df = pd.DataFrame(rows); df.to_csv(RESULTS_DIR() / f"{case}_strang_check.csv", index=False); return df


def bruss_ode_2d(amps=(0.05, 0.15, 0.3), phases=(0.1, 0.45, 0.8), nret=40):
    from koopman import amplitude, gamma_at
    from reference import bruss_ode_amplitude
    from build import get_orbit
    case = "Bruss-I-2D"; c = CASES["Bruss-I"]; od = get_orbit(case); m = od.m; N1 = m.N1
    g0 = np.array([od.gam[0][0], od.gam[0][N1]]); v0 = np.array([od.vs[0][0], od.vs[0][N1]])
    rows = []
    for A_, sf in zip(amps, phases):
        g = gamma_at(od, sf * od.T)
        y = g + np.concatenate([np.full(N1, A_), np.full(N1, -0.7 * A_)])
        Ap = amplitude(od, y, nph=c["NPH"], mmax=c["MBEST"] + 8)
        psi_pde = best_of(Ap["psi_seqs"][0])[0]
        Tode, mus, lam, out = bruss_ode_amplitude(c["A"], c["B"], g0, v0, np.array([y[0], y[N1]]), nret=nret)
        psi_ode, mstar, cau = best_of(out[:, 1])
        rows.append(dict(perturbation=A_, start_phase_over_T=sf, psi_pde_2d=psi_pde, psi_ode=psi_ode, ode_cauchy=cau,
                         rel_diff=abs(psi_pde - psi_ode) / abs(psi_ode), T_pde=od.T, T_ode=Tode))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(RESULTS_DIR() / f"{case}_ode_check.csv", index=False); return df


