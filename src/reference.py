"""Independent reference computations (continuous time, DOP853):
the exact Stuart--Landau spectrum and second-order term, and the Brusselator
limit cycle with its mode-by-mode Floquet multipliers."""
import numpy as np
from scipy.integrate import solve_ivp


def sl_exact_multipliers(d, L, omega0, nmax=6):
    T = 2 * np.pi / omega0; k2 = (np.arange(nmax + 1) * np.pi / L) ** 2
    phase = [(n, "phase", np.exp(-d * k2[n] * T)) for n in range(nmax + 1)]
    radial = [(n, "radial", np.exp((-2 - d * k2[n]) * T)) for n in range(nmax + 1)]
    return sorted(phase + radial, key=lambda t: -t[2])


def sl_exact_w(d, L, omega0, x):
    """Second-order term in co-rotating coordinates (radial component), v = i cos(pi x/L)."""
    lam = -d * (np.pi / L) ** 2
    return -1 / (4 * (1 + lam)) - np.cos(2 * np.pi * x / L) / (4 * (1 + lam + 2 * d * (np.pi / L) ** 2))


def _bf(t, y, A, B):
    u, v = y
    return [A - (B + 1) * u + u * u * v, B * u - u * u * v]


def _bJ(y, A, B):
    u, v = y
    return np.array([[-(B + 1) + 2 * u * v, u * u], [B - 2 * u * v, -u * u]])


def bruss_cycle(A, B):
    s = solve_ivp(_bf, (0, 400), [A + 0.1, B / A], args=(A, B), rtol=1e-11, atol=1e-12, dense_output=True)
    ts = np.linspace(200, 400, 200001); us = s.sol(ts)[0]
    idx = np.where((us[:-1] < A) & (us[1:] >= A))[0]
    tc = [ts[i] + (A - us[i]) / (us[i + 1] - us[i]) * (ts[1] - ts[0]) for i in idx]
    T = np.mean(np.diff(tc[-5:])); y0 = s.sol(tc[-1])
    for _ in range(8):
        def full(t, z):
            y = z[:2]; P = z[2:].reshape(2, 2)
            return np.concatenate([_bf(t, y, A, B), (_bJ(y, A, B) @ P).ravel()])
        r = solve_ivp(full, (0, T), np.concatenate([y0, np.eye(2).ravel()]), method="DOP853", rtol=1e-13, atol=1e-14)
        yT = r.y[:2, -1]; M = r.y[2:, -1].reshape(2, 2)
        Ae = np.zeros((3, 3)); Ae[:2, :2] = M - np.eye(2); Ae[:2, 2] = _bf(0, yT, A, B); Ae[2, :2] = [1, 0]
        d = np.linalg.solve(Ae, np.concatenate([y0 - yT, [0]])); y0 = y0 + d[:2]; T = T + d[2]
    return y0, T, M


def bruss_mode_multipliers(A, B, Du, Dv, L, kmax=8):
    """Floquet multipliers of the uniform oscillation, mode by mode (k = 0..kmax)."""
    y0, T, M = bruss_cycle(A, B)
    out = []
    for k in range(kmax + 1):
        k2 = (k * np.pi / L) ** 2
        def full(t, z):
            y = z[:2]; P = z[2:].reshape(2, 2)
            Jk = _bJ(y, A, B) - np.diag([Du * k2, Dv * k2])
            return np.concatenate([_bf(t, y, A, B), (Jk @ P).ravel()])
        r = solve_ivp(full, (0, T), np.concatenate([y0, np.eye(2).ravel()]), method="DOP853", rtol=1e-13, atol=1e-14)
        Mk = r.y[2:, -1].reshape(2, 2)
        for z in np.linalg.eigvals(Mk):
            out.append((k, complex(z)))
    out.sort(key=lambda t: -abs(t[1]))
    return T, out


def bruss_ode_amplitude(A, B, gamma0, v0, y, nret=30, rtol=1e-13, atol=1e-14):
    """Amplitude of the Brusselator ODE limit cycle at the state y (continuous time,
    DOP853), with the reference point gamma0 and the Floquet vector v0 of the PDE
    (uniform components).  Uses the ordinary-section formula
        psi = lim e^{-lam s_m} w.(phi^{s_m} y - gamma0),
    s_m the successive crossings of the line through gamma0 normal to f(gamma0)."""
    f0 = np.array(_bf(0, gamma0, A, B)); nrm = f0 / np.linalg.norm(f0)
    # the ODE cycle crosses the section line at a point gamma0' that differs from the
    # PDE's discrete gamma0 by the time-discretisation error; locate it (the hits of
    # the trajectory through gamma0 converge to it at rate a per period)
    evc = lambda t, yy, *args: nrm @ (yy - gamma0)
    evc.direction = 1
    sc = solve_ivp(_bf, (0, 40 * 6.5), gamma0, args=(A, B), method="DOP853", rtol=rtol, atol=atol,
                   events=evc, dense_output=True)
    gamma0 = sc.sol(sc.t_events[0][-1])
    # Floquet data of the ODE at gamma0
    def full(t, z):
        yy = z[:2]; P = z[2:].reshape(2, 2)
        return np.concatenate([_bf(t, yy, A, B), (_bJ(yy, A, B) @ P).ravel()])
    ev = lambda t, z: nrm @ (z[:2] - gamma0)
    ev.direction = 1
    r = solve_ivp(full, (0, 20), np.concatenate([gamma0, np.eye(2).ravel()]), method="DOP853",
                  rtol=rtol, atol=atol, events=ev, dense_output=True)
    te = [t for t in r.t_events[0] if t > 1.0][0]
    T = te; M = r.sol(T)[2:].reshape(2, 2)
    mu, R = np.linalg.eig(M); i = int(np.argmin(np.abs(mu))); mus = float(mu[i].real)
    muL, Lv = np.linalg.eig(M.T); j = int(np.argmin(np.abs(muL - mus)))
    w = np.real(Lv[:, j]); w = w / (w @ v0)
    lam = np.log(mus) / T
    ev2 = lambda t, yy, *args: nrm @ (yy - gamma0)
    ev2.direction = 1
    s = solve_ivp(_bf, (0, (nret + 2) * T), y, args=(A, B), method="DOP853", rtol=rtol, atol=atol,
                  events=ev2, dense_output=True)
    out = []
    for te in s.t_events[0]:
        yy = s.sol(te)
        if np.linalg.norm(yy - gamma0) < 0.5:
            out.append((te, np.exp(-lam * te) * (w @ (yy - gamma0))))
    return T, mus, lam, np.array(out)


def bruss_phase_diffusion(A, B, Du, Dv, n=4000):
    """Kuramoto's linear phase-diffusion coefficient alpha = <Z . D f(gamma)>
    of the uniform oscillation (Z the phase response curve with Z . f = 1)."""
    y0, T, M = bruss_cycle(A, B)
    # adjoint (phase response) by backward integration of the linear adjoint equation
    s = solve_ivp(_bf, (0, T), y0, args=(A, B), method="DOP853", rtol=1e-13, atol=1e-14, dense_output=True)
    mu, R = np.linalg.eig(M.T); j = int(np.argmin(np.abs(mu - 1))); Z0 = np.real(R[:, j])
    Z0 = Z0 / (Z0 @ np.array(_bf(0, y0, A, B)))
    adj = lambda t, z: -(_bJ(s.sol(t), A, B).T @ z)
    za = solve_ivp(adj, (T, 0), Z0, method="DOP853", rtol=1e-13, atol=1e-14, dense_output=True)
    ts = np.linspace(0, T, n, endpoint=False)
    D = np.diag([Du, Dv])
    vals = [za.sol(t) @ D @ np.array(_bf(0, s.sol(t), A, B)) for t in ts]
    return float(np.mean(vals)), T


def bruss_block_multipliers(A, B, Du, Dv, q2s):
    """Floquet multipliers of the uniform oscillation in the block of one Laplacian
    eigenvalue -q^2 (perturbations f(t) phi(x) with -Lap phi = q^2 phi), for each q^2 in q2s:
    array (len(q2s), 2), ordered by modulus.  On an interval q^2 = (k pi/L)^2, on a
    rectangle q^2 = (k pi/Lx)^2 + (l pi/Ly)^2."""
    y0, T, _ = bruss_cycle(A, B)
    out = []
    for q2 in q2s:
        def full(t, z):
            y = z[:2]; P = z[2:].reshape(2, 2)
            return np.concatenate([_bf(t, y, A, B), ((_bJ(y, A, B) - np.diag([Du * q2, Dv * q2])) @ P).ravel()])
        r = solve_ivp(full, (0, T), np.concatenate([y0, np.eye(2).ravel()]), method="DOP853", rtol=1e-13, atol=1e-14)
        z = np.linalg.eigvals(r.y[2:, -1].reshape(2, 2))
        out.append(z[np.argsort(-np.abs(z))])
    return np.array(out)
