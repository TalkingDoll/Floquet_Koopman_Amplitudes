"""Two-component reaction--diffusion systems on (0,L) with homogeneous Neumann
boundary conditions, discretised by a cosine pseudospectral method on the
N+1 endpoint-inclusive points x_j = jL/N (DCT-I) and integrated by ETDRK4
(Cox--Matthews; coefficients by the contour integrals of Kassam--Trefethen).

The linear part is diagonal in cosine space (diffusion and, optionally, linear
damping).  For every model the exact first-order tangent of the discrete step
and its second-order jet are provided; they are used for the Floquet data and
for the second-order Floquet term.

State vector: y = [u_0..u_N, v_0..v_N] in physical space.
Models: StuartLandau (diffusive Stuart--Landau / lambda--omega system),
        FHN (FitzHugh--Nagumo oscillating spot of Nakao et al.),
        Brusselator.
"""
import numpy as np
from scipy.fft import dct, idct


class RD2:
    name = "generic"

    def __init__(self, N, L, lin_u, lin_v):
        self.N, self.L = N, L
        self.N1 = N + 1
        self.n = 2 * (N + 1)
        self.x = np.linspace(0.0, L, N + 1)
        self.k = np.arange(N + 1) * np.pi / L
        self.lin = np.concatenate([lin_u(self.k ** 2), lin_v(self.k ** 2)])
        w = np.full(N + 1, L / N); w[0] *= 0.5; w[-1] *= 0.5
        self.wq = w                                   # trapezoid weights
        self._coef = {}

    # --- transforms --------------------------------------------------------
    def to_c(self, y):
        N1 = self.N1
        return np.concatenate([dct(y[:N1], type=1, axis=0),
                               dct(y[N1:], type=1, axis=0)], axis=0)

    def to_p(self, c):
        N1 = self.N1
        return np.concatenate([idct(c[:N1], type=1, axis=0),
                               idct(c[N1:], type=1, axis=0)], axis=0)

    def series(self, f):
        """cosine-series coefficients a_k of a grid function, f = sum a_k cos(k pi x/L)."""
        c = dct(f, type=1, axis=0) / self.N
        c[0] *= 0.5; c[-1] *= 0.5
        return c

    # --- model specific ----------------------------------------------------
    def react(self, y):
        raise NotImplementedError

    def react_jac_apply(self, y, dy):
        raise NotImplementedError

    def react_hess_apply(self, y, d1, d2):
        """D^2 f(y)[d1, d2] (pointwise, symmetric)."""
        raise NotImplementedError

    def rhs(self, y):
        lin = self.lin if y.ndim == 1 else self.lin[:, None]
        return self.react(y) + self.to_p(lin * self.to_c(y))

    # --- ETDRK4 ------------------------------------------------------------
    def coef(self, h):
        key = float(h)
        if key in self._coef:
            return self._coef[key]
        Lh = h * self.lin
        E = np.exp(Lh); E2 = np.exp(Lh / 2)
        M = 64
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = Lh[:, None] + r[None, :]
        Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
        f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
        f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
        f3 = h * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))
        c = (E, E2, Q, f1, f2, f3)
        if len(self._coef) > 64:
            self._coef.clear()
        self._coef[key] = c
        return c

    def step(self, y, h, V=None):
        E, E2, Q, f1, f2, f3 = self.coef(h)
        c = self.to_c(y)
        Nv = self.to_c(self.react(y))
        a_c = E2 * c + Q * Nv
        a = self.to_p(a_c)
        Na = self.to_c(self.react(a))
        b_c = E2 * c + Q * Na
        b = self.to_p(b_c)
        Nb = self.to_c(self.react(b))
        cc_c = E2 * a_c + Q * (2 * Nb - Nv)
        cs = self.to_p(cc_c)
        Nc = self.to_c(self.react(cs))
        ynew = self.to_p(E * c + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3)
        if V is None:
            return ynew
        col = (lambda q: q[:, None]) if V.ndim == 2 else (lambda q: q)
        E_, E2_, Q_, f1_, f2_, f3_ = map(col, (E, E2, Q, f1, f2, f3))
        dc = self.to_c(V)
        dNv = self.to_c(self.react_jac_apply(y, V))
        da_c = E2_ * dc + Q_ * dNv
        dNa = self.to_c(self.react_jac_apply(a, self.to_p(da_c)))
        db_c = E2_ * dc + Q_ * dNa
        dNb = self.to_c(self.react_jac_apply(b, self.to_p(db_c)))
        dcc_c = E2_ * da_c + Q_ * (2 * dNb - dNv)
        dNc = self.to_c(self.react_jac_apply(cs, self.to_p(dcc_c)))
        dnew = E_ * dc + dNv * f1_ + 2 * (dNa + dNb) * f2_ + dNc * f3_
        return ynew, self.to_p(dnew)

    def step_jet2(self, y, h, y1, y2):
        """Second-order jet of one step: Phi(y + e y1 + e^2 y2) = Y0 + e Y1 + e^2 Y2 + O(e^3).
        Returns (Y0, Y1, Y2); with y2 = 0, 2*Y2 = D^2 Phi(y)[y1, y1]."""
        E, E2, Q, f1, f2, f3 = self.coef(h)
        J, H = self.react_jac_apply, self.react_hess_apply

        def Njet(p0, p1, p2):
            return (self.to_c(self.react(p0)), self.to_c(J(p0, p1)),
                    self.to_c(J(p0, p2) + 0.5 * H(p0, p1, p1)))
        c0, c1, c2 = self.to_c(y), self.to_c(y1), self.to_c(y2)
        Nv = Njet(y, y1, y2)
        A = [E2 * ci + Q * ni for ci, ni in zip((c0, c1, c2), Nv)]
        Na = Njet(*[self.to_p(q) for q in A])
        Bc = [E2 * ci + Q * ni for ci, ni in zip((c0, c1, c2), Na)]
        Nb = Njet(*[self.to_p(q) for q in Bc])
        Cc = [E2 * A[i] + Q * (2 * Nb[i] - Nv[i]) for i in range(3)]
        Nc = Njet(*[self.to_p(q) for q in Cc])
        out = [self.to_p(E * ci + Nv[i] * f1 + 2 * (Na[i] + Nb[i]) * f2 + Nc[i] * f3)
               for i, ci in enumerate((c0, c1, c2))]
        return tuple(out)

    # --- norms -------------------------------------------------------------
    def l2(self, y):
        N1 = self.N1
        return np.sqrt(np.sum(self.wq * (y[:N1] ** 2 + y[N1:] ** 2)))

    def h1(self, y):
        """H^1 norm (both components) from the cosine coefficients."""
        tot = 0.0
        wts = np.full(self.N1, self.L / 2); wts[0] = self.L; wts[-1] = self.L
        for f in (y[:self.N1], y[self.N1:]):
            c = self.series(f)
            tot += np.sum(wts * c ** 2 * (1 + self.k ** 2))
        return np.sqrt(tot)

    def mean(self, f):
        return float(np.sum(self.wq * f) / self.L)


class StuartLandau(RD2):
    """W_t = d W_xx + (1 - |W|^2) W + i omega0 W,   W = u + i v."""
    name = "SL"

    def __init__(self, N=64, L=np.pi, d=0.12, omega0=1.0):
        self.d, self.omega0 = d, omega0
        super().__init__(N, L, lambda k2: -d * k2, lambda k2: -d * k2)

    def react(self, y):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        r = 1.0 - u * u - v * v
        return np.concatenate([r * u - self.omega0 * v, r * v + self.omega0 * u], axis=0)

    def react_jac_apply(self, y, dy):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        if dy.ndim == 2:
            u, v = u[:, None], v[:, None]
        du, dv = dy[:N1], dy[N1:]
        r = 1.0 - u * u - v * v
        s = -2.0 * (u * du + v * dv)
        return np.concatenate([r * du + s * u - self.omega0 * dv,
                               r * dv + s * v + self.omega0 * du], axis=0)

    def react_hess_apply(self, y, d1, d2):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        a1, b1, a2, b2 = d1[:N1], d1[N1:], d2[:N1], d2[N1:]
        # f = r z, r = 1-|z|^2 : D^2 f[d1,d2] = -2(z.d2) d1 - 2(z.d1) d2 - 2(d1.d2) z
        zd1 = u * a1 + v * b1; zd2 = u * a2 + v * b2; d12 = a1 * a2 + b1 * b2
        return np.concatenate([-2 * zd2 * a1 - 2 * zd1 * a2 - 2 * d12 * u,
                               -2 * zd2 * b1 - 2 * zd1 * b2 - 2 * d12 * v], axis=0)


class FHN(RD2):
    """u_t = u(u-beta(x))(1-u) - v + u_xx,  v_t = eps(u - gamma v) + delta v_xx
    (Nakao, Yanagita & Kawamura, PRX 4, 021032 (2014)),
    beta(x) = beta0 + (beta1 - beta0)(2x/L - 1)^2."""
    name = "FHN"

    def __init__(self, N=256, L=80.0, eps=0.0303, gamma=2.0, kappa=1.0, delta=2.5,
                 beta0=-1.1, beta1=-1.6):
        self.eps, self.gamma, self.kappa, self.delta = eps, gamma, kappa, delta
        super().__init__(N, L, lambda k2: -kappa * k2, lambda k2: -eps * gamma - delta * k2)
        self.beta = beta0 + (beta1 - beta0) * (2 * self.x / L - 1.0) ** 2

    def react(self, y):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        b = self.beta if y.ndim == 1 else self.beta[:, None]
        return np.concatenate([u * (u - b) * (1.0 - u) - v, self.eps * u], axis=0)

    def react_jac_apply(self, y, dy):
        N1 = self.N1
        u = y[:N1]; b = self.beta
        fp = -3.0 * u ** 2 + 2.0 * (1.0 + b) * u - b
        if dy.ndim == 2:
            fp = fp[:, None]
        du, dv = dy[:N1], dy[N1:]
        return np.concatenate([fp * du - dv, self.eps * du], axis=0)

    def react_hess_apply(self, y, d1, d2):
        N1 = self.N1
        u = y[:N1]; b = self.beta
        fpp = -6.0 * u + 2.0 * (1.0 + b)
        return np.concatenate([fpp * d1[:N1] * d2[:N1], np.zeros(N1)], axis=0)


class Brusselator(RD2):
    """u_t = Du u_xx + A - (B+1) u + u^2 v,   v_t = Dv v_xx + B u - u^2 v."""
    name = "Bruss"

    def __init__(self, N=64, L=20.0, A=1.0, B=2.15, Du=1.0, Dv=2.0):
        self.A, self.B, self.Du, self.Dv = A, B, Du, Dv
        super().__init__(N, L, lambda k2: -Du * k2, lambda k2: -Dv * k2)

    def react(self, y):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        q = u * u * v
        return np.concatenate([self.A - (self.B + 1) * u + q, self.B * u - q], axis=0)

    def react_jac_apply(self, y, dy):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        if dy.ndim == 2:
            u, v = u[:, None], v[:, None]
        du, dv = dy[:N1], dy[N1:]
        dq = 2 * u * v * du + u * u * dv
        return np.concatenate([-(self.B + 1) * du + dq, self.B * du - dq], axis=0)

    def react_hess_apply(self, y, d1, d2):
        N1 = self.N1
        u, v = y[:N1], y[N1:]
        a1, b1, a2, b2 = d1[:N1], d1[N1:], d2[:N1], d2[N1:]
        d2q = 2 * v * a1 * a2 + 2 * u * (a1 * b2 + a2 * b1)
        return np.concatenate([d2q, -d2q], axis=0)


def make_model(spec):
    kind = spec["model"]
    kw = {k: v for k, v in spec.items() if k not in ("model", "K", "case", "label")}
    return {"SL": StuartLandau, "FHN": FHN, "Bruss": Brusselator}[kind](**kw)
