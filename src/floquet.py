"""Periodic orbit, monodromy and Floquet data of the discrete semiflow.

All objects are computed for the time-h map of ETDRK4 with h = T/K.  The
adjoint Floquet covectors are obtained from transposed products of the exact
step Jacobians along the orbit (linear algebra on the orbit only; no
nonlinear backward evolution).
"""
import numpy as np


def monodromy(m, y0, T, K):
    h = T / K
    y = y0.copy(); V = np.eye(m.n)
    for _ in range(K):
        y, V = m.step(y, h, V)
    return y, V


def flow(m, y0, t, K_per_T=None, h=None):
    if h is None:
        h = t / K_per_T
    n = int(np.floor(t / h + 1e-12)); r = t - n * h
    y = y0.copy()
    for _ in range(n):
        y = m.step(y, h)
    if r > 1e-14:
        y = m.step(y, r)
    return y


def find_orbit(m, y0, T, K, tol=1e-12, maxit=25, verbose=True):
    """Newton shooting for the discrete flow with step T/K (T is an unknown)."""
    M = None
    for it in range(maxit):
        yT, M = monodromy(m, y0, T, K)
        r = yT - y0
        dT = 1e-6 * T
        # derivative of the end point with respect to T (step h=T/K changes with T)
        yp = y0.copy(); ym = y0.copy()
        for _ in range(K):
            yp = m.step(yp, (T + dT) / K); ym = m.step(ym, (T - dT) / K)
        dPhidT = (yp - ym) / (2 * dT)
        f0 = m.rhs(y0)
        n = m.n
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = M - np.eye(n); A[:n, n] = dPhidT
        A[n, :n] = f0 / np.linalg.norm(f0)
        d = np.linalg.solve(A, np.concatenate([-r, [0.0]]))
        y0 = y0 + d[:n]; T = T + d[n]
        res = np.linalg.norm(r) / np.sqrt(n)
        if verbose:
            print(f"  Newton {it}: |r|={res:.3e} |dy|={np.linalg.norm(d[:n]):.3e} T={T:.12f}", flush=True)
        if res < tol and np.linalg.norm(d[:n]) < 1e-10:
            break
    yT, M = monodromy(m, y0, T, K)
    return y0, T, M


class OrbitData:
    """Orbit samples gamma_j = gamma(j h), multipliers, Floquet vector v(s),
    adjoint covectors q(s) (slow mode) and z(s) (phase), j = 0..K."""

    def __init__(self, m, y_guess, T_guess, K, verbose=True, scale=None, orient=None):
        self.m = m; self.K = K
        y0, T, M = find_orbit(m, y_guess, T_guess, K, verbose=verbose)
        self.T, self.h = T, T / K
        self.omega = 2 * np.pi / T
        h = self.h
        g = [y0.copy()]; y = y0.copy()
        for _ in range(K):
            y = m.step(y, h); g.append(y.copy())
        self.gam = np.array(g)
        self.closure = float(np.linalg.norm(self.gam[-1] - self.gam[0]))
        self.M = M
        mu, R = np.linalg.eig(M)
        order = np.argsort(-np.abs(mu)); mu, R = mu[order], R[:, order]
        self.mu_all = mu
        i1 = int(np.argmin(np.abs(mu - 1.0)))
        cand = [i for i in range(len(mu)) if i != i1]
        i2 = cand[0]
        if abs(mu[i2].imag) > 1e-10:
            raise ValueError(f"leading transverse multiplier not real: {mu[i2]}")
        self.mu = float(mu[i2].real); self.a = abs(self.mu)
        # next transverse multiplier (skip the conjugate partner if complex)
        self.mu_next = mu[cand[1]]
        self.rho_f = float(np.abs(mu[cand[1]]))
        # branch: real exponent for mu>0; for mu<0 use log|mu|/T + i omega/2
        if self.mu > 0:
            self.lam = np.log(self.mu) / T
        else:
            self.lam = np.log(abs(self.mu)) / T + 0.5j * self.omega
        muL, Lv = np.linalg.eig(M.T)
        jL = int(np.argmin(np.abs(muL - self.mu)))
        jL1 = int(np.argmin(np.abs(muL - 1.0)))
        v0 = np.real(R[:, i2]); w = np.real(Lv[:, jL]); z0 = np.real(Lv[:, jL1])
        # normalisation of the Floquet vector (fixes the normalisation of psi):
        # scale(v0) = 1 if a functional is given, otherwise unit L2 norm and orientation
        if scale is not None:
            v0 = v0 / scale(v0)
        else:
            v0 /= m.l2(v0)
            if orient is not None and orient(v0) < 0:
                v0 = -v0
        w /= w @ v0
        f0 = m.rhs(y0)
        z0 /= z0 @ f0
        self.v0, self.w, self.z0, self.f0 = v0, w, z0, f0
        # forward: V(s_j,0) v0 and the periodic v(s_j) = e^{-lam s_j} V(s_j,0) v0 (mu>0)
        Vs = [v0.copy()]; vv = v0.copy()
        for j in range(K):
            _, vv = m.step(self.gam[j], h, vv)
            Vs.append(vv.copy())
        self.Vs = np.array(Vs)                       # unscaled, Vs[K] = mu v0
        tj = np.arange(K + 1) * h
        if self.mu > 0:
            self.vs = self.Vs * np.exp(-np.log(self.mu) / T * tj)[:, None]
        else:
            self.vs = None                           # complex/antiperiodic; use Vs
        # backward: q(s_j) = mu^{-1}... solve the adjoint recursion q_j = c q_{j+1} J_j
        qs = np.zeros((K + 1, m.n)); zs = np.zeros((K + 1, m.n))
        qs[K] = w; zs[K] = z0
        I = np.eye(m.n)
        self.Js = None
        # unscaled adjoint: Q_j = Q_{j+1} J_j, with Q_K = w ; then Q_0 = w M = mu w
        Qs = np.zeros((K + 1, m.n)); Qs[K] = w
        for j in range(K - 1, -1, -1):
            _, J = m.step(self.gam[j], h, I)
            Qs[j] = Qs[j + 1] @ J
            zs[j] = zs[j + 1] @ J
        # Q_j = w V(T, s_j); q(s_j) = e^{lam s_j} w V(s_j... ) normalisation: q(s).V(s,0)v0 = mu^{?}
        # For mu>0: q(s_j) = e^{-lam (T - s_j)} Q_j  (periodic, q(0)=w, q(T)=w)
        self.Qs = Qs
        if self.mu > 0:
            lamr = np.log(self.mu) / T
            self.qs = Qs * np.exp(-lamr * (T - tj))[:, None]
        else:
            self.qs = None
        self.zs = zs
        self.fs = np.array([m.rhs(gj) for gj in self.gam])
        d = dict(closure=self.closure,
                 z_periodicity=float(np.linalg.norm(zs[0] - z0) / np.linalg.norm(z0)),
                 zf_minus_1=float(np.max(np.abs(np.einsum('ij,ij->i', zs, self.fs) - 1))),
                 QV_const=float(np.max(np.abs(np.einsum('ij,ij->i', Qs, self.Vs) / self.mu - 1))))
        if self.mu > 0:
            d.update(q_periodicity=float(np.linalg.norm(self.qs[0] - w) / np.linalg.norm(w)),
                     v_periodicity=float(np.linalg.norm(self.vs[-1] - v0)),
                     qv_minus_1=float(np.max(np.abs(np.einsum('ij,ij->i', self.qs, self.vs) - 1))),
                     qf=float(np.max(np.abs(np.einsum('ij,ij->i', self.qs, self.fs)))),
                     zv=float(np.max(np.abs(np.einsum('ij,ij->i', zs, self.vs)))))
        self.diag = d

    # -------------------------------------------------------------------
    def second_order_term(self):
        """T-periodic solution w(s_j) of the discrete second-order equation
        w_{j+1} = e^{-2 lam h} [ J_j w_j + (1/2) D^2 Phi_h(gamma_j)[v_j, v_j] ],  w_K = w_0
        (discrete analogue of w' = (A + DF(gamma) - 2 lam) w + (1/2) D^2 F(gamma)[v, v])."""
        assert self.mu > 0
        m, K, h = self.m, self.K, self.h
        lam = np.log(self.mu) / self.T
        ez = np.zeros(m.n)
        g = np.zeros(m.n)                      # particular solution with w_0 = 0
        part = [g.copy()]
        for j in range(K):
            Y0, Y1, Y2 = m.step_jet2(self.gam[j], h, self.vs[j], ez)
            # Y1 = J_j v_j,  2 Y2 = D^2 Phi_h[v_j, v_j]
            _, Jg = m.step(self.gam[j], h, g)
            g = np.exp(-2 * lam * h) * (Jg + Y2)
            part.append(g.copy())
        part = np.array(part)
        A = np.eye(m.n) - np.exp(-2 * lam * self.T) * self.M
        w0 = np.linalg.solve(A, part[-1])
        # w_j = e^{-2 lam s_j} V(s_j,0) w0 + part_j
        ws = [w0.copy()]; y = w0.copy()
        for j in range(K):
            _, y = m.step(self.gam[j], h, y)
            y = np.exp(-2 * lam * h) * y
            ws.append(y + part[j + 1])
        self.ws = np.array(ws)
        self.diag['w_periodicity'] = float(np.linalg.norm(self.ws[-1] - self.ws[0]) / np.linalg.norm(self.ws[0]))
        return self.ws

    def save(self, path):
        d = dict(T=self.T, K=self.K, gam=self.gam, Vs=self.Vs, Qs=self.Qs, zs=self.zs, fs=self.fs,
                 mu_all=self.mu_all, mu=self.mu, rho_f=self.rho_f, w=self.w, z0=self.z0, v0=self.v0,
                 M=self.M, mu_next=self.mu_next, diag=__import__('json').dumps(self.diag))
        if self.mu > 0:
            d.update(vs=self.vs, qs=self.qs)
        if hasattr(self, 'ws'):
            d['ws'] = self.ws
        np.savez_compressed(path, **d)


class Loaded:
    """Reload saved OrbitData for a given model instance."""

    def __init__(self, m, path):
        dd = np.load(path)
        for k in dd.files:
            setattr(self, k, dd[k])
        self.m = m
        self.T = float(self.T); self.K = int(self.K); self.mu = float(self.mu); self.rho_f = float(self.rho_f)
        self.h = self.T / self.K; self.a = abs(self.mu)
        self.omega = 2 * np.pi / self.T
        self.mu_next = complex(self.mu_next)
        self.diag = __import__('json').loads(str(self.diag)) if hasattr(self, 'diag') else {}
        if self.mu > 0:
            self.lam = np.log(self.mu) / self.T
        else:
            self.lam = np.log(abs(self.mu)) / self.T + 0.5j * self.omega
