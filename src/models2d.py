"""The same models on a rectangle (0,Lx) x (0,Ly) with homogeneous Neumann conditions:
tensor grid (Nx+1) x (Ny+1), two-dimensional DCT-I, the same ETDRK4 step.

When the limit cycle does not depend on y, its orbit and Floquet data are those of the
one-dimensional problem on (0,Lx), extended constantly in y (vectors) or by the mean
over y (covectors).  The tangent map is block diagonal in the cosine modes cos(l pi y/Ly);
the block l = 0 is the one-dimensional monodromy, and the blocks l >= 1 are computed on
a three-point grid in y (transverse_multipliers)."""
from types import SimpleNamespace
import numpy as np
from scipy.fft import dctn, idctn


class Rect:
    """Mixin replacing the grid, transforms and norms of models.RD2 (state: [u.ravel(), v.ravel()],
    index (i, j) -> i (Ny+1) + j)."""
    dim = 2

    def _setup(self, m1, Ny, Ly):
        Nx, Lx, n1 = m1.N, m1.L, m1.N1
        self.Nx, self.Ny, self.Lx, self.Ly = Nx, Ny, Lx, Ly
        self.shape = (Nx + 1, Ny + 1)
        self.N1 = (Nx + 1) * (Ny + 1); self.n = 2 * self.N1
        self.xg, self.yg = np.linspace(0, Lx, Nx + 1), np.linspace(0, Ly, Ny + 1)
        self.X, self.Y = np.meshgrid(self.xg, self.yg, indexing="ij")
        kx, ky = np.arange(Nx + 1) * np.pi / Lx, np.arange(Ny + 1) * np.pi / Ly
        self.q2 = kx[:, None] ** 2 + ky[None, :] ** 2
        # the linear part is affine in the squared wave number: add the transverse part
        self.diff = [(m1.lin[c * n1 + 1] - m1.lin[c * n1]) / kx[1] ** 2 for c in (0, 1)]
        self.lin = np.concatenate([(m1.lin[c * n1:(c + 1) * n1, None] + self.diff[c] * ky[None, :] ** 2).ravel()
                                   for c in (0, 1)])
        wx = np.full(Nx + 1, Lx / Nx); wx[[0, -1]] *= 0.5
        wy = np.full(Ny + 1, Ly / Ny); wy[[0, -1]] *= 0.5
        self.wx, self.wy = wx, wy
        self.wq = np.outer(wx, wy).ravel()
        hx = np.full(Nx + 1, Lx / 2); hx[[0, -1]] = Lx
        hy = np.full(Ny + 1, Ly / 2); hy[[0, -1]] = Ly
        self.hw = np.outer(hx, hy)
        if hasattr(m1, "beta"):                      # coefficient depending on x
            self.beta = np.repeat(m1.beta, Ny + 1)
        for k in ("x", "k", "N", "L"):               # one-dimensional attributes do not apply
            self.__dict__.pop(k, None)
        self._coef = {}

    def _r(self, y):
        return y.reshape((2,) + self.shape + y.shape[1:])

    def to_c(self, y):
        return dctn(self._r(y), type=1, axes=(1, 2)).reshape(y.shape)

    def to_p(self, c):
        return idctn(self._r(c), type=1, axes=(1, 2)).reshape(c.shape)

    def series(self, f):
        """coefficients a_kl of f = sum a_kl cos(k pi x/Lx) cos(l pi y/Ly)."""
        c = dctn(np.asarray(f).reshape(self.shape), type=1) / (self.Nx * self.Ny)
        c[[0, -1], :] *= 0.5; c[:, [0, -1]] *= 0.5
        return c

    def l2(self, y):
        return np.sqrt(np.sum(self.wq * (y[:self.N1] ** 2 + y[self.N1:] ** 2)))

    def h1(self, y):
        return np.sqrt(sum(np.sum(self.hw * self.series(f) ** 2 * (1 + self.q2))
                           for f in (y[:self.N1], y[self.N1:])))

    def mean(self, f):
        return float(np.sum(self.wq * f) / (self.Lx * self.Ly))

    def ymean(self, y):
        """Mean over y of a state (both components), as a state constant in y."""
        Y = np.asarray(y).reshape(2, self.Nx + 1, self.Ny + 1)
        M = Y @ (self.wy / self.Ly)
        return np.repeat(M[:, :, None], self.Ny + 1, axis=2).ravel()

    def grid(self, f):
        """grid function (flat) -> array (Nx+1, Ny+1)."""
        return np.asarray(f).reshape(self.shape)


def extend(m1, Ny, Ly):
    """The model of the one-dimensional instance m1 on the rectangle (0, m1.L) x (0, Ly)."""
    cls = type(type(m1).__name__ + "2D", (Rect, type(m1)), {})
    m = cls.__new__(cls)
    m.__dict__.update(m1.__dict__)
    m._setup(m1, Ny, Ly)
    return m


def lift(m, a):
    """vectors on the x grid, shape (..., 2 (Nx+1)) -> constant in y."""
    a = np.asarray(a); s = a.shape[:-1]
    a = a.reshape(s + (2, m.Nx + 1, 1))
    return np.broadcast_to(a, s + (2, m.Nx + 1, m.Ny + 1)).reshape(s + (m.n,)).copy()


def lift_covector(m, a):
    """covectors on the x grid -> mean over y (trapezoid weights)."""
    a = np.asarray(a); s = a.shape[:-1]
    a = a.reshape(s + (2, m.Nx + 1, 1)) * (m.wy / m.Ly)
    return a.reshape(s + (m.n,))


def transverse_multipliers(od1, Ly, lmax=3, nshow=6):
    """Multipliers of the blocks l = 1..lmax of the period map (perturbations
    f(x) cos(l pi y/Ly) of the y-independent cycle): [(l, multiplier)], by modulus."""
    m1 = od1.m; n1 = m1.n; out = []
    for l in range(1, lmax + 1):
        m = extend(m1, 2, Ly / l)                    # three points in y carry the mode cos(pi y/(Ly/l))
        V = np.zeros((m.n, n1))
        V.reshape(2, m1.N1, 3, n1)[:, :, 0, :] = np.eye(n1).reshape(2, m1.N1, n1)
        V.reshape(2, m1.N1, 3, n1)[:, :, 2, :] = -np.eye(n1).reshape(2, m1.N1, n1)
        gam = lift(m, od1.gam[:-1])
        for j in range(od1.K):
            _, V = m.step(gam[j], od1.h, V)
        M = V.reshape(2, m1.N1, 3, n1)[:, :, 0, :].reshape(n1, n1)
        ev = np.linalg.eigvals(M)
        ev = ev[np.argsort(-np.abs(ev))][:nshow]
        out += [(l, complex(z)) for z in ev]
    out.sort(key=lambda t: -abs(t[1]))
    return out


def tensor_orbit(od1, m, lmax=3, tm=None):
    """Orbit and Floquet data on the rectangle from the one-dimensional data od1."""
    od = SimpleNamespace(m=m, K=od1.K, T=od1.T, h=od1.h, omega=od1.omega, mu=od1.mu, a=od1.a, lam=od1.lam,
                         gam=lift(m, od1.gam), fs=lift(m, od1.fs), zs=lift_covector(m, od1.zs),
                         diag=dict(od1.diag))
    if od1.mu > 0:
        od.vs, od.qs = lift(m, od1.vs), lift_covector(m, od1.qs)
    od.w, od.z0, od.v0 = lift_covector(m, od1.w), lift_covector(m, od1.z0), lift(m, od1.v0)
    tm = transverse_multipliers(od1, m.Ly, lmax) if tm is None else tm
    od.transverse = tm
    mu1 = [(0, complex(z)) for z in np.asarray(od1.mu_all)]
    allm = sorted(mu1 + tm, key=lambda t: -abs(t[1]))
    od.modes = allm
    od.mu_all = np.array([z for _, z in allm])
    rho_t = abs(tm[0][1])
    if rho_t >= od1.a:
        raise ValueError(f"transverse multiplier {rho_t:.6f} >= a = {od1.a:.6f}: the slowest mode depends on y")
    od.rho_f = max(od1.rho_f, rho_t)
    od.mu_next = tm[0][1] if rho_t > od1.rho_f else od1.mu_next
    od.rho_f_1d, od.rho_transverse = od1.rho_f, rho_t
    if hasattr(od1, "ws") and od1.ws is not None:
        od.ws = lift(m, od1.ws)
    # checks of the extension with the tangent map on the rectangle
    r = np.random.default_rng(0); err = 0.0
    for j in (0, od.K // 7, (2 * od.K) // 3):
        d = r.normal(size=m.n)
        _, Jd = m.step(od.gam[j], od.h, d)
        err = max(err, abs(od.zs[j + 1] @ Jd - od.zs[j] @ d) / abs(od.zs[j] @ d))
        if od1.mu > 0:
            err = max(err, abs(od.qs[j + 1] @ Jd - np.exp(od.lam * od.h) * (od.qs[j] @ d)) / abs(od.qs[j] @ d))
            _, Jv = m.step(od.gam[j], od.h, od.vs[j])
            err = max(err, np.linalg.norm(Jv - np.exp(od.lam * od.h) * od.vs[j + 1]) / np.linalg.norm(Jv))
    od.diag["extension_check"] = float(err)
    return od


def transverse_vector(od1, Ly, l=1):
    """Leading multiplier of the block l and its Floquet vector at s = 0, as a function of x
    (the perturbation is f(x) cos(l pi y/Ly)); normalised to max |f_u| = 1, f_u > 0 where |f_u| is largest."""
    m1 = od1.m; n1 = m1.n
    m = extend(m1, 2, Ly / l)
    V = np.zeros((m.n, n1))
    V.reshape(2, m1.N1, 3, n1)[:, :, 0, :] = np.eye(n1).reshape(2, m1.N1, n1)
    V.reshape(2, m1.N1, 3, n1)[:, :, 2, :] = -np.eye(n1).reshape(2, m1.N1, n1)
    gam = lift(m, od1.gam[:-1])
    for j in range(od1.K):
        _, V = m.step(gam[j], od1.h, V)
    M = V.reshape(2, m1.N1, 3, n1)[:, :, 0, :].reshape(n1, n1)
    ev, W = np.linalg.eig(M); i = int(np.argmax(np.abs(ev)))
    f = W[:, i].real if abs(ev[i].imag) < 1e-12 else W[:, i]
    k = int(np.argmax(np.abs(f[:m1.N1]))); f = f / f[k]
    return complex(ev[i]), f
