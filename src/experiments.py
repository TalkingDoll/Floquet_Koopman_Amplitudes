"""Numerical experiments E1--E8 for one model case.  Each function returns a
pandas DataFrame and writes it to data/results/<case>_<name>.csv.

E1 Floquet spectrum and orbit diagnostics           (assumptions; Sec. 2)
E2 asymptotic phase from forward returns            (Theorem 2.3(ii); Eqs. (4.1), (4.2), Section 4.2)
E3 return iteration for the amplitude, two seeds    (Theorem 2.3(i); rate a^m, a^{2m} for odd seeds, App. C.4)
E3S amplitude on an ordinary section, actual return times (Theorem 2.3(i); Eq. (4.3), Section 4.4)
E4 Koopman relation / entry-time independence       (Theorem 2.3(i))
E5 derivative of psi on the orbit vs q(s)           (Theorem 2.3(i); Eq. (2.11))
E6 leading Floquet term, remainder, inversion        (Theorem 2.3(ii); Eq. (4.4), Section 4.5)
E6W second-order term psi^2 w(s)                    (Theorem 2.3(ii), rho_f < a^2)
E7 equal phase: equal amplitude iff distance o(a^{t/T}) (Theorem 2.3(iii))
E8 mean-field observable                            (Eq. (4.5), Section 4.6)
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from koopman import (evolve_to, periods, wrap, gamma_at, theta_lin, asymptotic_phase, extrapolated_limit,
                     theta_hyperplane_returns, hyperplane_hits, seed_linear, seed_quadratic,
                     chi_sequence, amplitude, amplitude_section, fit_factor)
from cases import CASES, initial_states

RESULTS = Path(__import__("os").environ.get("KOOP_RESULTS", Path(__file__).resolve().parent.parent / "data" / "results"))


def _save(df, case, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / f"{case}_{name}.csv", index=False)
    return df


def log(case, *s):
    print(f"[{case} {time.strftime('%H:%M:%S')}]", *s, flush=True)


# ---------------------------------------------------------------------------
def E1_spectrum(case, od, nshow=10):
    mu = od.mu_all[:nshow]
    df = pd.DataFrame({"index": range(len(mu)), "re": mu.real, "im": mu.imag,
                       "modulus": np.abs(mu), "exponent_re": np.log(np.abs(mu)) / od.T})
    if hasattr(od, "modes"):         # rectangle: index l of the mode cos(l pi y/Ly) (0: as on the interval)
        df["l"] = [l for l, _ in od.modes[:nshow]]
    df.attrs["diag"] = od.diag
    return _save(df, case, "E1_multipliers")


# ---------------------------------------------------------------------------
def E2_phase(case, od, states, nph=None, nref_extra=25, nret=None):
    c = CASES[case]; nph = nph or c["NPH"]; nret = nret or nph
    rows = []
    for name, y in states:
        th_ref, seq, _ = asymptotic_phase(od, y, nper=nph + nref_extra, return_sequence=True)
        thr, hits = theta_hyperplane_returns(od, y, nret)
        for n, s in enumerate(seq[:nph + 1]):
            rows.append(dict(state=name, construction="linear isochron", n=n, theta_n=s,
                             error=abs(wrap(s - th_ref, od.T)) / od.T, theta=th_ref))
        for k, s in enumerate(thr):
            rows.append(dict(state=name, construction="probe-section returns", n=k + 1, theta_n=s,
                             error=abs(wrap(s - th_ref, od.T)) / od.T, theta=th_ref))
        log(case, "E2", name, "Theta/T =", th_ref / od.T)
    return _save(pd.DataFrame(rows), case, "E2_phase")


# ---------------------------------------------------------------------------
def E3_amplitude(case, od, states, quadratic=True, every=None):
    """Return iteration on the reference isochron with the linear seed (and a
    quadratic seed p = c + c^2, c = w.(x - gamma(0))).  Returns the table and a
    dict with the amplitude, phase and (optionally) the fine-sampled states."""
    c = CASES[case]
    seeds = [seed_linear(od)] + ([seed_quadratic(od, c.get("KAPPA_Q", 1.0))] if quadratic else [])
    rows, amps = [], {}
    for name, y in states:
        A = amplitude(od, y, nph=c["NPH"], mmax=c["MSEQ"], seeds=seeds, every=every, rate=seed_rate(case, od))
        psi = A["psi"]
        if quadratic:     # independent estimate of the same limit from the second seed
            A["psi_q"], A["mstar_q"], A["acc_q"] = extrapolated_limit(A["psi_seqs"][1], od.mu)
        for si, seq in enumerate(A["psi_seqs"]):
            sname = "linear" if si == 0 else "quadratic"
            for k in range(len(seq)):
                rows.append(dict(state=name, seed=sname, m=k, psi_m=seq[k],
                                 cauchy=(abs(seq[k + 1] - seq[k]) / abs(psi)) if k + 1 < len(seq) else np.nan,
                                 err_vs_linear=abs(seq[k] - psi) / abs(psi)))
        amps[name] = A
        log(case, "E3", name, "psi =", psi, "Theta/T =", A["theta"] / od.T)
    return _save(pd.DataFrame(rows), case, "E3_amplitude"), amps


def E3S_section(case, od, states, amps, nret=None):
    c = CASES[case]; nret = nret or c.get("NRET_S", c["MBEST"] + 6)
    rows = []
    for name, y in states:
        vals, hits = amplitude_section(od, y, nret)
        psi = amps[name]["psi"]
        for k, (v, s) in enumerate(zip(vals, hits)):
            rows.append(dict(state=name, m=k + 1, s_m=s, psi_S=v, err=abs(v - psi) / abs(psi)))
        log(case, "E3S", name, "last rel. diff", abs(vals[-1] - psi) / abs(psi))
    return _save(pd.DataFrame(rows), case, "E3S_section")


# ---------------------------------------------------------------------------
def E4_koopman(case, od, states, amps, shifts=(0.37, 1.5, 2.8), which=(1, 2)):
    c = CASES[case]; rows = []
    lamr = np.log(od.mu) / od.T
    for i in which:
        name, y = states[i]
        base = amps[name]["psi"]
        rows.append(dict(state=name, shift_over_T=0.0, value=base, rel_discrepancy=0.0))
        for sh in shifts:
            ysh = evolve_to(od, y, sh * od.T)
            val = np.exp(-lamr * sh * od.T) * amplitude(od, ysh, nph=c["NPH"], mmax=c["MSEQ"],
                                                        rate=seed_rate(case, od))["psi"]
            rows.append(dict(state=name, shift_over_T=sh, value=val, rel_discrepancy=abs(val - base) / abs(base)))
        log(case, "E4", name)
    return _save(pd.DataFrame(rows), case, "E4_koopman")


# ---------------------------------------------------------------------------
def E5_derivative(case, od, fd=1e-3, phases=(0.0, 1 / 3, 2 / 3), nph=None, mmax=None):
    c = CASES[case]; m = od.m
    nph = nph or max(12, c["NPH"] // 2); mmax = mmax or max(10, c["MBEST"] // 2)

    def smooth_dir(seed):
        if getattr(m, "dim", 1) == 2:
            from cases import cospoly
            d = np.concatenate([cospoly(m, 1000 + seed), cospoly(m, 2000 + seed)]); return d / m.l2(d)
        x, L = m.x, m.L
        r = np.random.default_rng(seed)
        cu = r.normal(size=6) / (1 + np.arange(6)); cv = r.normal(size=6) / (1 + np.arange(6))
        du = sum(cu[k] * np.cos(k * np.pi * x / L) for k in range(6))
        dv = sum(cv[k] * np.cos(k * np.pi * x / L) for k in range(6))
        d = np.concatenate([du, dv]); return d / m.l2(d)
    rows = []
    for sfrac in phases:
        j = int(round(sfrac * od.K)) % od.K
        g = od.gam[j]
        dirs = [("Floquet vector v(s)", od.vs[j] / m.l2(od.vs[j])),
                ("orbit tangent", od.fs[j] / m.l2(od.fs[j])),
                ("smooth direction 1", smooth_dir(1)), ("smooth direction 2", smooth_dir(2))]
        for dname, d in dirs:
            vp = amplitude(od, g + fd * d, nph=nph, mmax=mmax, rate=seed_rate(case, od))["psi"]
            vm = amplitude(od, g - fd * d, nph=nph, mmax=mmax, rate=seed_rate(case, od))["psi"]
            num = (vp - vm) / (2 * fd)
            rows.append(dict(phase_over_T=sfrac, direction=dname, numerical=num, adjoint=float(od.qs[j] @ d),
                             abs_error=abs(num - od.qs[j] @ d)))
        log(case, "E5", sfrac)
    return _save(pd.DataFrame(rows), case, "E5_derivative")


# ---------------------------------------------------------------------------
def E6_expansion(case, od, states, amps, nper=None, every=None, with_w=None):
    """Deviation, remainder after the leading term, inversion formula and, if
    the second-order term is available, the remainder after the second term.
    The state is first moved to the reference isochron (time tau); all later
    samples are on the time grid, so the orbit data are used without interpolation."""
    c = CASES[case]; m = od.m
    nper = nper or c["MSEQ"]; every = every or od.K // 20
    lamr = np.log(od.mu) / od.T
    if with_w is None:
        with_w = hasattr(od, "ws") and od.ws is not None and od.rho_f < od.a ** 2
    rows, rem_strobe = [], {}
    for name, y in states:
        A = amps[name]; psi, tau = A["psi"], A["tau"]
        ys = evolve_to(od, y, tau)
        _, fine = periods(od, ys, nper, every=every)
        R = []
        for i, st in enumerate(fine):
            j = (i * every) % od.K
            t = tau + i * every * od.h
            dev = st - od.gam[j]
            lead = np.exp(lamr * t) * psi * od.vs[j]
            rem = dev - lead
            row = dict(state=name, t=t, t_over_T=t / od.T, psi=psi, phase_index=j,
                       deviation=m.h1(dev), remainder=m.h1(rem),
                       inversion=np.exp(-lamr * t) * float(od.qs[j] @ dev))
            if with_w:
                sec = np.exp(2 * lamr * t) * psi ** 2 * od.ws[j]
                scaled = rem * np.exp(-2 * lamr * t) / psi ** 2
                row.update(remainder2=m.h1(rem - sec), w_profile_err=m.h1(scaled - od.ws[j]) / m.h1(od.ws[j]))
                if getattr(m, "dim", 1) == 2:     # w does not depend on y: compare the y-mean, free of the l >= 1 modes
                    row.update(w_ymean_err=m.h1(m.ymean(scaled) - od.ws[j]) / m.h1(od.ws[j]))
            rows.append(row)
            if j == 0:
                R.append(rem)
        rem_strobe[name] = np.array(R)
        log(case, "E6", name)
    df = _save(pd.DataFrame(rows), case, "E6_expansion")
    return df, rem_strobe


# ---------------------------------------------------------------------------
def E7_corollary(case, od, base_state, d2, factor, nper=30, pre_periods=4, every=None):
    """Two states with the same phase, with equal amplitudes and with amplitudes
    differing by the given factor.  Phase matching by forward evolution only:
    u2 = Phi^delta(y), delta = Theta(u1) - Theta(y) mod T."""
    c = CASES[case]; every = every or od.K // 20
    lamr = np.log(od.mu) / od.T
    u1 = evolve_to(od, base_state, pre_periods * od.T)
    A1 = amplitude(od, u1, nph=c["NPH"], mmax=c["MSEQ"], rate=seed_rate(case, od)); th1, psi1 = A1["theta"], A1["psi"]
    j1 = int(round(th1 / od.h)) % od.K
    vdir = od.vs[j1]

    def make(beta):
        y = u1 + d2 + beta * vdir
        Ay = amplitude(od, y, nph=c["NPH"], mmax=c["MSEQ"], rate=seed_rate(case, od))
        delta = od.T + wrap(th1 - Ay["theta"], od.T)
        u2 = evolve_to(od, y, delta)
        return u2, np.exp(lamr * delta) * Ay["psi"], delta

    def solve(target):
        b0, b1 = 0.0, 0.05 * abs(psi1) + 1e-3
        _, p0, _ = make(b0); _, p1, _ = make(b1)
        u2 = None
        for it in range(10):
            b2 = b1 - (p1 - target) * (b1 - b0) / (p1 - p0)
            u2, p2, delta = make(b2)
            b0, p0, b1, p1 = b1, p1, b2, p2
            if abs(p2 - target) < 1e-9 * max(1.0, abs(psi1)):
                break
        return u2, p2
    pairs = {"equal amplitude": solve(psi1), "different amplitude": solve(factor * psi1)}
    _, traj1 = periods(od, u1, nper, every=every)
    rows = []
    for pname, (u2, p2) in pairs.items():
        th2 = asymptotic_phase(od, u2, nper=c["NPH"])
        _, traj2 = periods(od, u2, nper, every=every)
        for i in range(len(traj1)):
            t = i * every * od.h
            rows.append(dict(pair=pname, t=t, t_over_T=t / od.T, distance=od.m.h1(traj1[i] - traj2[i]),
                             theta1=th1, theta2=th2, psi1=psi1, psi2=p2))
        log(case, "E7", pname, "phase diff/T", wrap(th2 - th1, od.T) / od.T, "psi2/psi1", p2 / psi1)
    return _save(pd.DataFrame(rows), case, "E7_corollary")


# ---------------------------------------------------------------------------
ODD_SLOW_MODE = {"SL", "Bruss-II", "SL-2D", "Bruss-II-2D"}     # slow Floquet vector odd under x -> L - x, cycle uniform


def seed_rate(case, od):
    """Convergence ratio of the linear-seed iteration: mu_star, or mu_star^2 when the
    seed is odd under the reflection x -> L - x and rho_f < a^2 (Lemma odd-seed)."""
    return od.mu ** 2 if (case in ODD_SLOW_MODE and od.rho_f < od.a ** 2) else od.mu


def predicted_rates(case, od):
    """Rates predicted by the theory (decay factor per period)."""
    a, rho = od.a, od.rho_f
    odd = case in ODD_SLOW_MODE
    return {
        ("E2 phase", "linear isochron"): a * a,
        ("E2 phase", "probe-section returns"): a,
        ("E3 amplitude", "linear seed"): max(a * a, rho) if odd else a,
        ("E3 amplitude", "quadratic seed"): a,
        ("E3S section", "actual return times"): a,
        ("E6 expansion", "deviation"): a,
        ("E6 expansion", "remainder"): max(rho, a * a),
        ("E6 expansion", "remainder2"): max(rho, a ** 3),
        ("E7 corollary", "equal amplitude"): rho,
        ("E7 corollary", "different amplitude"): a,
    } | SYMMETRIC_RATES.get(case, lambda a, rho: {})(a, rho)


# Stuart--Landau: the reflection x -> L - x combined with complex conjugation fixes
# the phase-zero slow manifold, so the linear-isochron phase is exact on it and its
# error comes from the products c^2 y of the slow and the fastest (k = 2) phase
# mode: a^2 rho_f = a^6.  The section values are observed to converge at a^2,
# faster than the generic bound a (a consequence of the symmetries of the model).
SYMMETRIC_RATES = {
    "SL": lambda a, rho: {("E2 phase", "linear isochron"): a * a * rho,
                          ("E3S section", "actual return times"): a * a},
    # rectangle: the reflections in x and y and the conjugation remove the (0,1) terms of the
    # linear-isochron error down to a^6.93, so a^6 as on the interval
    "SL-2D": lambda a, rho: {("E2 phase", "linear isochron"): a ** 6,
                             ("E3S section", "actual return times"): a * a},
}


def rates_summary(case, od, E2=None, E3=None, E3S=None, E6=None, E7=None, **fitkw):
    """Fitted decay factors per period over the asymptotic geometric range
    (koopman.decay_window: before the floor, at least 30x above it, over at most 2.5 decades)."""
    from koopman import fit_decay
    P = predicted_rates(case, od)
    out = []

    def add(exp, state, variant, n, e, nmin=2, **kw):
        f, k = fit_decay(n, e, nmin=nmin, **(fitkw | kw))
        out.append(dict(case=case, experiment=exp, state=state, variant=variant, fitted=f, npoints=k,
                        predicted=P.get((exp, variant), np.nan)))
    if E2 is not None:
        for (name, cons), g in E2.groupby(["state", "construction"], sort=False):
            add("E2 phase", name, cons, g.n.values, g.error.values)
    if E3 is not None:
        for (name, seed), g in E3.groupby(["state", "seed"], sort=False):
            add("E3 amplitude", name, seed + " seed", g.m.values, g.cauchy.values)
    if E3S is not None:
        for name, g in E3S.groupby("state", sort=False):
            add("E3S section", name, "actual return times", g.m.values, g.err.values)
    if E6 is not None:
        for name, g in E6.groupby("state", sort=False):
            g = g[g.phase_index == 0]
            for col in ("deviation", "remainder", "remainder2"):
                if col in g:
                    add("E6 expansion", name, col, g.t_over_T.values, g[col].values, nmin=2)
    if E7 is not None:
        for name, g in E7.groupby("pair", sort=False):
            g = g[np.isclose(g.t_over_T % 1, 0) | np.isclose(g.t_over_T % 1, 1)]
            # different amplitudes: no floor is reached and the slow mode takes over only
            # late (weak separation in FHN-I), so fit the last decades.  Equal amplitudes:
            # the fit stops before the residual difference of the computed amplitudes
            # (a slow component of relative size ~1e-9) takes over.
            add("E7 corollary", "farther+perturbation", name, g.t_over_T.values, g.distance.values, nmin=2,
                tail=(name == "different amplitude"))
    df = pd.DataFrame(out)
    df["ratio"] = df.fitted / df.predicted
    return _save(df, case, "rates")


# ---------------------------------------------------------------------------
def E8_mean_field(case, od, states, amps, nper=None, every=None):
    """Spatial means: the mean field M(t) = <Phi^t u> and its predicted
    second-order deviation <w>(s) when the slow Floquet vector has zero mean.
    For the Stuart--Landau case also the phase-free ratio (1-|M|)/|C_1|^2,
    with M and C_1 the mean and the first cosine coefficient of W = u + i v."""
    c = CASES[case]; m = od.m; N1 = m.N1
    nper = nper or c["MSEQ"]; every = every or od.K // 20
    lamr = np.log(od.mu) / od.T
    mean2 = lambda y: np.array([m.mean(y[:N1]), m.mean(y[N1:])])
    rows = []
    has_w = hasattr(od, "ws") and od.ws is not None
    for name, y in states:
        A = amps[name]; psi, tau = A["psi"], A["tau"]
        ys = evolve_to(od, y, tau)
        _, fine = periods(od, ys, nper, every=every)
        for i, st in enumerate(fine):
            j = (i * every) % od.K
            t = tau + i * every * od.h
            Mdev = mean2(st) - mean2(od.gam[j])
            row = dict(state=name, t=t, t_over_T=t / od.T, phase_index=j, psi=psi,
                       Mdev_u=Mdev[0], Mdev_v=Mdev[1],
                       scaled_u=Mdev[0] * np.exp(-2 * lamr * t) / psi ** 2,
                       scaled_v=Mdev[1] * np.exp(-2 * lamr * t) / psi ** 2)
            if has_w:
                wb = mean2(od.ws[j]); row.update(w_mean_u=wb[0], w_mean_v=wb[1])
            if CASES[case]["model"] == "SL":
                Wc = st[:N1] + 1j * st[N1:]
                Mc = m.mean(Wc.real) + 1j * m.mean(Wc.imag)
                s1 = (lambda f: m.series(f)[1]) if getattr(m, "dim", 1) == 1 else (lambda f: m.series(f)[1, 0])
                C1 = s1(Wc.real) + 1j * s1(Wc.imag)
                row.update(absM=abs(Mc), absC1=abs(C1), ratio=(1 - abs(Mc)) / abs(C1) ** 2)
            rows.append(row)
        log(case, "E8", name)
    return _save(pd.DataFrame(rows), case, "E8_mean_field")


# ---------------------------------------------------------------------------
def state_map(case, od, states, name="farther"):
    """Rectangle: one initial state as a map over (x, y), for the first figure: SL arg W - <arg W>,
    otherwise u - <u>.  data/results/<case>_map.npz with x, y, F (shape (Nx+1, Ny+1))."""
    m = od.m; y = dict(states)[name]
    if CASES[case]["model"] == "SL":
        F = np.angle(np.exp(1j * (np.arctan2(y[m.N1:], y[:m.N1]) - 0.0)))
        Z = np.exp(1j * F); F = np.angle(Z * np.conj(np.sum(m.wq * Z) / abs(np.sum(m.wq * Z))))
    else:
        F = y[:m.N1] - m.mean(y[:m.N1])
    np.savez_compressed(RESULTS / f"{case}_map.npz", x=m.xg, y=m.yg, F=m.grid(F), state=name)


# ---------------------------------------------------------------------------
def corollary_perturbation(case, od):
    """Perturbation d2 used to build the second state of the corollary test."""
    m = od.m
    if getattr(m, "dim", 1) == 2:
        from cases import cospoly
        amp = 0.02 if CASES[case]["model"] == "SL" else 0.03
        return amp * np.concatenate([cospoly(m, 31), 0.5 * cospoly(m, 32)])
    x = m.x; L = m.L
    if CASES[case]["model"] == "SL":
        return np.concatenate([0.02 * np.cos(2 * x) + 0.01, 0.015 * np.cos(3 * x) - 0.01 * np.cos(2 * x)])
    return np.concatenate([0.03 * np.exp(-((x - 0.69 * L) / (0.0625 * L)) ** 2), 0.015 * np.cos(3 * np.pi * x / L)])


def run_all(case, od=None, only=None):
    """Run E1--E8 for one case and write all tables to RESULTS."""
    from build import get_orbit
    t0 = time.time()
    c = CASES[case]
    od = od or get_orbit(case, verbose=True)
    want = lambda e: only is None or e in only
    log(case, "orbit", "T", od.T, "mu", od.mu, "rho_f", od.rho_f, "a2", od.a ** 2, "probe", getattr(od, "sec_info", None))
    E1_spectrum(case, od, nshow=16 if hasattr(od, "modes") else 10)
    states = initial_states(case, od)
    if getattr(od.m, "dim", 1) == 2:
        state_map(case, od, states)
    out = {}
    if want("E2"):
        out["E2"] = E2_phase(case, od, states)
    if only is not None and not set(only) & {"E3", "E3S", "E6", "E8", "E4"}:
        return _run_rest(case, od, states, c, out, want, t0)
    E3, amps = E3_amplitude(case, od, states)
    out["E3"] = E3
    pd.DataFrame([dict(state=k, psi=v["psi"], theta=v["theta"], theta_over_T=v["theta"] / od.T, tau=v["tau"],
                       m_star=v["mstar"], accuracy=v["acc"], psi_quadratic=v.get("psi_q", np.nan),
                       seed_agreement=abs(v.get("psi_q", np.nan) - v["psi"]) / abs(v["psi"]))
                  for k, v in amps.items()]).to_csv(RESULTS / f"{case}_amplitudes.csv", index=False)
    if want("E3S"):
        out["E3S"] = E3S_section(case, od, states, amps)
    if want("E6"):
        E6, R = E6_expansion(case, od, states, amps); out["E6"] = E6
        np.savez_compressed(RESULTS / f"{case}_E6_remainders.npz", **{k.replace(' ', '_'): v for k, v in R.items()})
    if want("E8"):
        out["E8"] = E8_mean_field(case, od, states, amps)
    if want("E4"):
        out["E4"] = E4_koopman(case, od, states, amps)
    return _run_rest(case, od, states, c, out, want, t0)


def _run_rest(case, od, states, c, out, want, t0):
    """E5 and E7 (they do not use the amplitudes of E3)."""
    if want("E5"):
        fd = {"SL": 1e-4, "Bruss": 1e-4, "FHN": 1e-3}[c["model"]]
        out["E5"] = E5_derivative(case, od, fd=fd)
    if want("E7"):
        factor = {"FHN-I": 1.2, "FHN-II": 1.05}.get(c.get("base", case), 1.1)
        out["E7"] = E7_corollary(case, od, states[2][1], corollary_perturbation(case, od), factor,
                                 nper=c.get("NPER7", 30))
    log(case, "done in", time.time() - t0)
    return out


def load_results(case, names=("E1_multipliers", "E2_phase", "E3_amplitude", "E3S_section", "E4_koopman",
                              "E5_derivative", "E6_expansion", "E7_corollary", "E8_mean_field", "amplitudes")):
    out = {}
    for n in names:
        p = RESULTS / f"{case}_{n}.csv"
        if p.exists():
            out[n.split("_")[0] if n != "amplitudes" else n] = pd.read_csv(p)
    return out


STATE_NAMES = ("near cycle", "moderate", "farther", "far")


def lateral_remainder(case, od):
    """Rectangle: H1 norm of the y-dependent part R - <R>_y of the first remainder R(t) (E6, at the
    periods t = tau + nT), against the second remainder; the y-dependent part contains only the
    modes l >= 1 and decays at the largest multiplier of these blocks.  data/results/<case>_lateral_remainder.csv."""
    m = od.m
    E6 = pd.read_csv(RESULTS / f"{case}_E6_expansion.csv"); rem = np.load(RESULTS / f"{case}_E6_remainders.npz")
    rows = []
    for state in STATE_NAMES:
        g = E6[(E6.state == state) & (E6.phase_index == 0)].reset_index(drop=True)
        R = rem[state.replace(" ", "_")]
        for k in range(min(len(g), len(R))):
            rows.append(dict(state=state, n=k, t_over_T=g.t_over_T[k], ypart=m.h1(R[k] - m.ymean(R[k])),
                             remainder=g.remainder[k], remainder2=g.remainder2[k]))
    return _save(pd.DataFrame(rows), case, "lateral_remainder")


def profile_line(case, od, state="farther", y_frac=0.3):
    """Rectangle: the y-mean of the scaled remainder e^{-2 lam t} r(t)/psi^2 (the field on the line
    y = y_frac Ly if E6 has no y-mean column) at the period of best agreement with w (E6), and the
    second-order term w(0) of the cycle (independent of y),
    as functions of x: data/results/<case>_w_profile.npz (x, num, w, N1) in the layout of the interval."""
    m = od.m
    E6 = pd.read_csv(RESULTS / f"{case}_E6_expansion.csv"); rem = np.load(RESULTS / f"{case}_E6_remainders.npz")
    g = E6[(E6.state == state) & (E6.phase_index == 0)].reset_index(drop=True)
    col = "w_ymean_err" if "w_ymean_err" in g else "w_profile_err"
    k = int(np.nanargmin(g[col].values))
    W = rem[state.replace(" ", "_")][k] * np.exp(-2 * od.lam * g.t[k]) / g.psi[k] ** 2
    if col == "w_ymean_err":      # w does not depend on y: its y-mean is free of the modes l >= 1
        W = m.ymean(W)
    j = int(round(y_frac * m.Ny))
    line = lambda f: np.asarray(f).reshape(2, m.Nx + 1, m.Ny + 1)[:, :, j].ravel()
    np.savez_compressed(RESULTS / f"{case}_w_profile.npz", x=m.xg, num=line(W), w=line(od.ws[0]), N1=m.Nx + 1,
                        y0=m.yg[j], t_over_T=g.t_over_T[k], err=g[col][k], ymean=(col == "w_ymean_err"))
    return g.t_over_T[k], g[col][k]
