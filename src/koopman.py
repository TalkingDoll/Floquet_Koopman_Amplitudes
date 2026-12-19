"""Asymptotic phase and Koopman amplitude by forward evolution only.

Theta : (i) return-time construction (hits of the hyperplane through gamma(0)
        normal to the vector field), error O(a^n);
        (ii) linear-isochron phase z(s).(x-gamma(s)) = 0 of Phi^{nT}u, error O(a^{2n}).
psi   : (i) return iteration on the reference isochron Sigma = Theta^{-1}(0),
            psi_m(u) = e^{-lam tau} mu^{-m} p(P^m Phi^tau u),  tau = -Theta(u) mod T;
        (ii) iteration on the ordinary hyperplane section with the actual return
            times s_m:  psi_m^S(u) = e^{-lam s_m} p(Phi^{s_m} u)    (no phase needed).
"""
import numpy as np


def evolve_to(od, y, t):
    """Positive-time evolution by t: steps of size h, then one partial step."""
    assert t >= -1e-12, t
    n = int(np.floor(t / od.h + 1e-12)); r = t - n * od.h
    for _ in range(n):
        y = od.m.step(y, od.h)
    if r > 1e-13:
        y = od.m.step(y, r)
    return y


def periods(od, y, nper, every=None):
    """Evolve nper periods on the step grid; states at multiples of T
    (and, if every is given, every `every` steps)."""
    out = [y.copy()]; fine = [y.copy()] if every else None
    for _ in range(nper):
        for j in range(od.K):
            y = od.m.step(y, od.h)
            if every and (j + 1) % every == 0:
                fine.append(y.copy())
        out.append(y.copy())
    return (np.array(out), np.array(fine)) if every else np.array(out)


def wrap(d, T):
    return (d + 0.5 * T) % T - 0.5 * T


def gamma_at(od, s):
    s = s % od.T
    j = int(np.floor(s / od.h)); r = s - j * od.h
    if j >= od.K:
        j, r = 0, 0.0
    g = od.gam[j]
    return od.m.step(g, r) if r > 1e-13 else g.copy()


def _interp(arr, od, s):
    """Cubic (four-point Lagrange) interpolation of periodic grid data arr[0..K]."""
    s = s % od.T
    t = s / od.h; j = int(np.floor(t)); r = t - j
    j = min(j, od.K - 1)
    K = od.K
    idx = [(j - 1) % K, j % K, (j + 1) % K, (j + 2) % K]
    c = [-r * (r - 1) * (r - 2) / 6, (r + 1) * (r - 1) * (r - 2) / 2,
         -(r + 1) * r * (r - 2) / 2, (r + 1) * r * (r - 1) / 6]
    return sum(ci * arr[ii] for ci, ii in zip(c, idx))


def z_at(od, s):
    return _interp(od.zs, od, s)


def theta_lin(od, x, s_guess=None):
    """Linear-isochron phase: z(s).(x - gamma(s)) = 0 (error O(|x - Gamma|^2))."""
    if s_guess is None:
        d = np.sum((od.gam[:-1] - x) ** 2, axis=1)
        s = int(np.argmin(d)) * od.h
    else:
        s = s_guess
    for _ in range(40):
        g = z_at(od, s) @ (x - gamma_at(od, s))
        ds = 1e-3 * od.h
        g2 = z_at(od, s + ds) @ (x - gamma_at(od, s + ds))
        step = -g / ((g2 - g) / ds)
        s = s + step
        if abs(step) < 1e-14 * od.T:
            break
    return s % od.T


def asymptotic_phase(od, y, nper=60, return_sequence=False):
    states = periods(od, y, nper)
    th = np.array([theta_lin(od, x) for x in states])
    return (th[-1], th, states) if return_sequence else th[-1]


def section_normal(od):
    """Normal of the ordinary section through gamma(0).  If od.sec_n is set (a
    probe section, e.g. the unit vector of one grid value u(x0)), it is used;
    otherwise the normal is f(gamma(0)).  Crossings are counted in the
    direction of the flow, n.f(gamma(0)) > 0."""
    n = getattr(od, "sec_n", None)
    if n is None:
        n = od.fs[0] / np.linalg.norm(od.fs[0])
    n = np.asarray(n, float)
    return n if n @ od.fs[0] > 0 else -n


def probe_normal(od, comp, x0):
    """Unit vector of the grid value of component comp (0: u, 1: v) at the grid
    point nearest x0: the section {u_comp(x0) = gamma_comp(x0, 0)} is the
    threshold crossing of a local probe signal."""
    m = od.m; j = int(round(x0 / m.L * m.N))
    n = np.zeros(m.n); n[comp * m.N1 + j] = 1.0
    return n


def hyperplane_hits(od, y, nret, record=False, near_frac=0.25):
    """Successive forward hits t_k of S = {n.(x - gamma(0)) = 0} (crossing in the
    direction of the flow, near gamma(0)), with the states there if record=True."""
    m = od.m; nvec = section_normal(od); g0 = od.gam[0]
    gfun = lambda yy: nvec @ (yy - g0)
    rad = near_frac * np.max(np.linalg.norm(od.gam - g0, axis=1))
    hits, states = [], []
    t = 0.0; yprev = y.copy(); gprev = gfun(y)
    while len(hits) < nret:
        ynew = m.step(yprev, od.h); gnew = gfun(ynew)
        if gprev < 0 <= gnew and np.linalg.norm(ynew - g0) < rad:
            lo, hi = 0.0, od.h; glo, ghi = gprev, gnew
            r = od.h * (-glo) / (ghi - glo)
            for _ in range(60):           # safeguarded secant / bisection on the partial step
                gr = gfun(m.step(yprev, r))
                if abs(gr) < 1e-15:
                    break
                if gr < 0:
                    lo, glo = r, gr
                else:
                    hi, ghi = r, gr
                rn = lo + (hi - lo) * (-glo) / (ghi - glo)
                if not (lo < rn < hi):
                    rn = 0.5 * (lo + hi)
                if abs(rn - r) < 1e-15 * od.h:
                    r = rn; break
                r = rn
            hits.append(t + r)
            if record:
                states.append(m.step(yprev, r))
        yprev, gprev = ynew, gnew; t += od.h
    hits = np.array(hits)
    return (hits, np.array(states)) if record else hits


def theta_hyperplane_returns(od, y, nret):
    hits = hyperplane_hits(od, y, nret)
    return np.mod(-hits, od.T), hits


# ---------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------
def seed_linear(od):
    g0, w = od.gam[0], od.w
    return lambda x: float(w @ (x - g0))


def seed_quadratic(od, kappa=1.0):
    g0, w = od.gam[0], od.w
    def p(x):
        c = float(w @ (x - g0))
        return c + kappa * c * c
    return p


# ---------------------------------------------------------------------------
# amplitude
# ---------------------------------------------------------------------------
def chi_sequence(od, y_on_section, mmax, seeds, every=None):
    """chi_m = mu^{-m} p(P^m y), m = 0..mmax, for each seed p."""
    res = periods(od, y_on_section, mmax, every=every)
    st = res[0] if every else res
    chis = [np.array([od.mu ** (-k) * p(st[k]) for k in range(mmax + 1)]) for p in seeds]
    return chis, res


def extrapolated_limit(seq, r, mmin=2):
    """Limit of a sequence with psi_m - psi = C r^m + O(eta^m), |eta| < |r|.
    The leading geometric term is removed, E_m = psi_m + (psi_m - psi_{m-1}) r/(1-r),
    and E_m is taken at the depth where its successive differences (3-point running
    maximum) are smallest, i.e. before amplified rounding errors dominate.
    Returns (value, m, relative size of the smallest difference)."""
    seq = np.asarray(seq)
    if len(seq) < 6:
        return seq[-1], len(seq) - 1, np.nan
    E = seq[1:] + (seq[1:] - seq[:-1]) * r / (1 - r)          # E[k] belongs to m = k + 1
    d = np.abs(np.diff(E))                                     # d[k] = |E[k+1] - E[k]|
    s = np.maximum(np.maximum(d[:-2], d[1:-1]), d[2:])         # s[j] ~ around d[j+1]
    j0 = max(0, mmin - 1)
    j = j0 + int(np.argmin(s[j0:]))
    k = j + 2                                                  # E index after the smallest step
    return float(E[k]), k + 1, float(s[j] / abs(E[k]))


def amplitude(od, y, nph, mmax, seeds=None, every=None, mbest=None, theta=None, rate=None):
    """Theta from the linear-isochron limit (or given), then chi_m on the reference isochron.
    psi: value of the first seed's sequence at depth mbest if given; otherwise the
    extrapolated limit of that sequence (extrapolated_limit) with the convergence ratio
    `rate` (default mu_star; mu_star^2 for a seed that is odd under a symmetry)."""
    if seeds is None:
        seeds = [seed_linear(od)]
    th = asymptotic_phase(od, y, nper=nph) if theta is None else theta
    tau = (od.T - th) % od.T
    ys = evolve_to(od, y, tau)
    chis, res = chi_sequence(od, ys, mmax, seeds, every=every)
    lamr = np.log(od.mu) / od.T if od.mu > 0 else np.log(abs(od.mu)) / od.T
    psis = [np.exp(-lamr * tau) * c for c in chis]
    if mbest is not None:
        seq = psis[0]
        psi, mstar = seq[mbest], mbest
        acc = abs(seq[mbest + 1] - seq[mbest]) / abs(seq[mbest]) if mbest + 1 < len(seq) else np.nan
    else:
        psi, mstar, acc = extrapolated_limit(psis[0], od.mu if rate is None else rate)
    return dict(theta=th, tau=tau, psi_seqs=psis, psi=psi, mstar=mstar, acc=acc, states=res)


def amplitude_section(od, y, nret, seed=None):
    """Eq. (4.3) of the paper (Section 4.4): psi = lim e^{-lam s_m} p(Phi^{s_m} u), s_m = actual hits of the hyperplane."""
    if seed is None:
        seed = seed_linear(od)
    hits, st = hyperplane_hits(od, y, nret, record=True)
    lamr = np.log(od.mu) / od.T
    vals = np.array([np.exp(-lamr * s) * seed(x) for s, x in zip(hits, st)])
    return vals, hits


def fit_factor(n, e):
    n, e = np.asarray(n, float), np.asarray(e, float)
    ok = np.isfinite(e) & (e > 0)
    return float(np.exp(np.polyfit(n[ok], np.log(e[ok]), 1)[0]))


def decay_window(n, e, nmin=2, floor_factor=30.0, span=2.5, cap=None, tail=False):
    """Boolean mask of the asymptotic geometric range of a decaying sequence e(n).
    Floor = the smaller of the median of the last quarter of the sequence (the rounding or
    discretisation level) and ten times its smallest entry (for error curves that turn up
    again, whose last quarter lies above the floor);
    window = n >= nmin, before e first drops to floor_factor * floor, and
    within span decades of that level (the latest, most asymptotic part).  If fewer than three
    entries lie in this range, the last three entries above that level are taken.
    tail=True: a sequence that reaches no floor is fitted over its last span decades."""
    n, e = np.asarray(n, float), np.asarray(e, float)
    tail_mode = tail
    ok = np.isfinite(e) & (e > 0) & (n >= nmin)
    idx = np.where(ok)[0]
    if len(idx) < 3:
        return np.zeros(len(e), bool)
    tail = e[idx[-max(3, len(idx) // 4):]]
    q = tail[1:] / tail[:-1]
    if tail_mode and np.all(q < 1) and tail[-1] < 0.5 * tail[0] and q.max() < 1.5 * q.min():
        # no floor reached (e.g. distances of two trajectories): use the last decades
        lo = max(0.999 * tail[-1], 1e-9 * np.max(e[idx]))   # stay clear of the rounding level
    else:
        lo = floor_factor * min(np.median(tail), np.min(e[idx]) * 10)
    below = idx[e[idx] <= lo]
    iend = below[0] if len(below) else len(e)
    hi = lo * 10 ** span if cap is None else min(lo * 10 ** span, cap)
    ar = np.arange(len(e))
    mask = ok & (ar < iend) & (e > lo) & (e < hi)
    if mask.sum() < 3:          # very fast decay: the last three points above the floor
        cand = np.where(ok & (ar < iend) & (e > lo))[0]
        mask = np.zeros(len(e), bool); mask[cand[-3:]] = True
    return mask


def fit_decay(n, e, **kw):
    """Fitted decay factor per unit n over decay_window; (factor, nfit)."""
    mask = decay_window(n, e, **kw)
    if mask.sum() < 3:
        return np.nan, int(mask.sum())
    return fit_factor(np.asarray(n, float)[mask], np.asarray(e, float)[mask]), int(mask.sum())
