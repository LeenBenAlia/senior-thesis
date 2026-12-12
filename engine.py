"""Monte Carlo engines (BS, LV, Heston-LSV), leverage calibration, autocallable payoff,
and a Crank-Nicolson PDE pricer for the autocallable under LV (used for hedge ratios).

State variable throughout: X_t = log(S_t / F(0,t)),  F(0,t) = S0 exp((r-q) t).
"""
import numpy as np
import market as mk

DT = 1.0 / 252


# ----------------------------------------------------------------------------- product
class Autocall:
    """Single-asset autocallable barrier reverse convertible (Farkas et al. benchmark).

    Notional 1. Observation dates t_1..t_n (equally spaced, t_n = T).
    - Coupon Y (p.a.) accrues per period; Y*tau paid at every observation date while alive
      (no coupon barrier, no memory needed since coupons are unconditional).
    - Autocall at t_i (i<n) if S_{t_i} >= H_ac*S0: redeem 1 (plus that period's coupon).
    - At T: 1 if S_T >= B*S0, else S_T/(K*S0) (European knock-in, strike K, gearing 1/K).
    """

    def __init__(self, T=1.0, n_obs=4, H_ac=1.0, B=0.8, K=1.0, step_down=0.0):
        self.T, self.n = T, n_obs
        self.tau = T / n_obs
        self.obs = np.array([(i + 1) * self.tau for i in range(n_obs)])
        self.H = np.array([H_ac - step_down * i for i in range(n_obs)])
        self.B, self.K = B, K


def obs_steps(prod, dt=DT):
    return np.round(prod.obs / dt).astype(int)


def payoff_components(prod, Sratio_obs, r=mk.R):
    """Given S_t/S0 at the observation dates (n_paths x n_obs), return per-path
    discounted principal A, coupon annuity B (value per unit of Y p.a.), call index."""
    npth = Sratio_obs.shape[0]
    alive = np.ones(npth, bool)
    A = np.zeros(npth); Bann = np.zeros(npth)
    call_idx = np.full(npth, prod.n - 1)
    for i, t in enumerate(prod.obs):
        df = np.exp(-r * t)
        Bann[alive] += prod.tau * df
        s = Sratio_obs[:, i]
        if i < prod.n - 1:
            c = alive & (s >= prod.H[i])
            A[c] += df
            call_idx[c] = i
            alive &= ~c
        else:
            red = np.where(s >= prod.B, 1.0, s / prod.K)
            A[alive] += df * red[alive]
    return A, Bann, call_idx


def summarize(prod, Sratio_obs, r=mk.R, Y=None):
    A, Bann, ci = payoff_components(prod, Sratio_obs, r)
    Ystar = (1 - A.mean()) / Bann.mean()
    out = dict(Ystar=Ystar, A=A.mean(), Bann=Bann.mean(),
               call_prob=np.bincount(ci, minlength=prod.n) / len(ci),
               exp_life=prod.obs[ci].mean(),
               ki_prob=np.mean((ci == prod.n - 1) & (Sratio_obs[:, -1] < prod.B)))
    # std error of the fair coupon via delta method on paired (A, Bann) samples
    Yc = Ystar
    resid = (1 - A) - Yc * Bann
    out["Ystar_se"] = resid.std(ddof=1) / np.sqrt(len(A)) / Bann.mean()
    if Y is not None:
        V = A + Y * Bann
        out["V"] = V.mean(); out["V_se"] = V.std(ddof=1) / np.sqrt(len(V))
    out["_A"], out["_B"] = A, Bann
    return out


# ----------------------------------------------------------------------------- RNG
def normals(n, rng, antithetic=True):
    if antithetic:
        z = rng.standard_normal(n // 2)
        return np.concatenate([z, -z])
    return rng.standard_normal(n)


# ----------------------------------------------------------------------------- BS / LV
def simulate_lv(prod, n_paths, seed=1, lv=None, const_vol=None, r=mk.R, q=mk.Q, dt=DT):
    """Log-Euler MC under LV (or constant vol). Returns S/S0 at observation dates."""
    rng = np.random.default_rng(seed)
    steps = obs_steps(prod, dt)
    X = np.zeros(n_paths)
    out = np.empty((n_paths, prod.n))
    j = 0
    for n in range(1, steps[-1] + 1):
        t = (n - 1) * dt
        sig = const_vol if const_vol is not None else lv(np.full(1, max(t, 1e-3))[0], X)
        X += -0.5 * sig ** 2 * dt + sig * np.sqrt(dt) * normals(n_paths, rng)
        if n == steps[j]:
            out[:, j] = np.exp(X + (r - q) * n * dt)
            j += 1
    return out


# ----------------------------------------------------------------------------- Heston QE
HESTON = dict(kappa=3.7764, theta=0.0365, eta=0.9555, rho=-0.7946, v0=0.0141)  # Farkas Tab. 6


def qe_step(V, h, dt, rng):
    k, th, eta = h["kappa"], h["theta"], h["eta"]
    e = np.exp(-k * dt)
    m = th + (V - th) * e
    s2 = V * eta ** 2 * e * (1 - e) / k + th * eta ** 2 * (1 - e) ** 2 / (2 * k)
    psi = s2 / m ** 2
    Vn = np.empty_like(V)
    lo = psi <= 1.5
    if lo.any():
        ip = 1 / psi[lo]
        b2 = 2 * ip - 1 + np.sqrt(2 * ip) * np.sqrt(2 * ip - 1)
        a = m[lo] / (1 + b2)
        Vn[lo] = a * (np.sqrt(b2) + rng.standard_normal(lo.sum())) ** 2
    hi = ~lo
    if hi.any():
        p = (psi[hi] - 1) / (psi[hi] + 1)
        beta = (1 - p) / m[hi]
        U = rng.random(hi.sum())
        Vn[hi] = np.where(U <= p, 0.0, np.log((1 - p) / np.maximum(1 - U, 1e-300)) / beta)
    return Vn


def x_step(X, V, Vn, L, h, dt, rng):
    """Spot step given QE variance step (Andersen-style substitution for the
    correlated part), with leverage L applied over the step."""
    k, th, eta, rho = h["kappa"], h["theta"], h["eta"], h["rho"]
    Vbar = 0.5 * (V + Vn)
    corr = (Vn - V - k * th * dt + k * Vbar * dt) / eta      # = int sqrt(V) dW_v
    return (X - 0.5 * L ** 2 * Vbar * dt + L * rho * corr
            + L * np.sqrt(np.maximum((1 - rho ** 2) * Vbar * dt, 0)) * rng.standard_normal(len(X)))


class Leverage:
    """L(t,x) tabulated per time step on an x-grid."""

    def __init__(self, xs, L2):
        self.xs, self.L2 = xs, L2      # L2 shape (n_steps, len(xs))

    def __call__(self, n, X):
        n = min(n, self.L2.shape[0] - 1)
        return np.sqrt(np.interp(X, self.xs, self.L2[n]))


def calibrate_leverage(lv, h, T, n_paths=2 ** 16, n_bins=100, seed=7, dt=DT,
                       xs=np.linspace(-1.5, 0.8, 231)):
    """Leverage function by MC binning (van der Stoep et al., 2014):
       L^2(t,x) = sigma_LV^2(t,x) / E[V_t | X_t = x]."""
    rng = np.random.default_rng(seed)
    nsteps = int(round(T / dt))
    X = np.zeros(n_paths); V = np.full(n_paths, h["v0"])
    L2 = np.empty((nsteps + 1, len(xs)))
    # t = 0: E[V|X] = v0
    L2[0] = lv(1e-3, xs) ** 2 / h["v0"]
    for n in range(nsteps):
        t = n * dt
        if n > 0:
            idx = np.argsort(X)
            Xs, Vs = X[idx], V[idx]
            nb = n_bins
            cuts = np.linspace(0, n_paths, nb + 1).astype(int)
            xm = np.add.reduceat(Xs, cuts[:-1]) / np.diff(cuts)
            vm = np.add.reduceat(Vs, cuts[:-1]) / np.diff(cuts)
            EV = np.interp(xs, xm, vm)            # flat extrapolation outside bins
            L2[n] = lv(max(t, 1e-3), xs) ** 2 / np.maximum(EV, 1e-6)
        L = np.sqrt(np.interp(X, xs, L2[n]))
        Vn = qe_step(V, h, dt, rng)
        X = x_step(X, V, Vn, L, h, dt, rng)
        V = Vn
    tl = nsteps * dt
    idx = np.argsort(X); cuts = np.linspace(0, n_paths, n_bins + 1).astype(int)
    xm = np.add.reduceat(X[idx], cuts[:-1]) / np.diff(cuts)
    vm = np.add.reduceat(V[idx], cuts[:-1]) / np.diff(cuts)
    L2[nsteps] = lv(tl, xs) ** 2 / np.maximum(np.interp(xs, xm, vm), 1e-6)
    return Leverage(xs, L2)


def simulate_lsv(prod, n_paths, lev, h=HESTON, seed=1, r=mk.R, q=mk.Q, dt=DT,
                 record_steps=None):
    """MC under Heston-LSV (lev=None gives pure Heston). Returns S/S0 at obs dates."""
    rng = np.random.default_rng(seed)
    steps = obs_steps(prod, dt)
    X = np.zeros(n_paths); V = np.full(n_paths, h["v0"])
    out = np.empty((n_paths, prod.n)); j = 0
    rec = {}
    for n in range(steps[-1]):
        L = lev(n, X) if lev is not None else 1.0
        Vn = qe_step(V, h, dt, rng)
        X = x_step(X, V, Vn, L, h, dt, rng)
        V = Vn
        if record_steps is not None and (n + 1) in record_steps:
            rec[n + 1] = X.copy()
        if n + 1 == steps[j]:
            out[:, j] = np.exp(X + (r - q) * (n + 1) * dt)
            j += 1
    return (out, rec) if record_steps is not None else out


def vanilla_check_paths_lv(lv, T_list, n_paths, seed=3, dt=DT):
    rng = np.random.default_rng(seed)
    steps = [int(round(T / dt)) for T in T_list]
    X = np.zeros(n_paths); rec = {}
    for n in range(1, max(steps) + 1):
        t = (n - 1) * dt
        sig = lv(max(t, 1e-3), X)
        X += -0.5 * sig ** 2 * dt + sig * np.sqrt(dt) * normals(n_paths, rng)
        if n in steps:
            rec[n] = X.copy()
    return rec


# ----------------------------------------------------------------------------- PDE (LV)
def pde_autocall(prod, Y, sigma_fn, r=mk.R, q=mk.Q, nx=1500, xmin=-2.5, xmax=1.2,
                 steps_per_day=4, store=False):
    """Crank-Nicolson (with Rannacher start after each payoff discontinuity) for
       V_t + 1/2 s^2 (V_xx - V_x) - r V = 0 in x = log(S/F(0,t)).
       sigma_fn(t, x) -> local vol. Returns V(0, x=0) and optionally the grids."""
    xs = np.linspace(xmin, xmax, nx); dx = xs[1] - xs[0]
    dt = DT / steps_per_day
    N = int(round(prod.T / dt))
    obs_n = set(np.round(prod.obs / dt).astype(int))
    S_rat = lambda n: np.exp(xs + (r - q) * n * dt)
    s = S_rat(N)
    # cell-averaged discontinuities (smooths the digital at the barrier on the grid)
    wgt = lambda n, H: np.clip((xs + dx / 2 - (np.log(H) - (r - q) * n * dt)) / dx, 0, 1)
    wB = wgt(N, prod.B)
    V = Y * prod.tau + wB * 1.0 + (1 - wB) * s / prod.K
    from scipy.linalg import solve_banded
    store_every = steps_per_day
    Vs, ts = [], []
    if store:
        Vs.append(V.copy()); ts.append(N * dt)
    rannacher = 4
    for n in range(N, 0, -1):
        t_mid = (n - 0.5) * dt
        sig2 = sigma_fn(t_mid, xs) ** 2
        a = 0.5 * sig2 / dx ** 2 + 0.25 * sig2 / dx      # coeff of V_{j-1}
        c = 0.5 * sig2 / dx ** 2 - 0.25 * sig2 / dx      # coeff of V_{j+1}
        b = -sig2 / dx ** 2 - r                          # coeff of V_j
        theta = 1.0 if rannacher > 0 else 0.5
        # (I - theta dt Lop) V^{n-1} = (I + (1-theta) dt Lop) V^n
        rhs = V.copy()
        LV_ = np.zeros_like(V)
        LV_[1:-1] = a[1:-1] * V[:-2] + b[1:-1] * V[1:-1] + c[1:-1] * V[2:]
        rhs[1:-1] += (1 - theta) * dt * LV_[1:-1]
        ab = np.zeros((3, nx))
        ab[0, 2:] = -theta * dt * c[1:-1]
        ab[1, 1:-1] = 1 - theta * dt * b[1:-1]
        ab[2, :-2] = -theta * dt * a[1:-1]
        # boundaries: linear extrapolation (V_xx = 0) -> keep simple Dirichlet from rhs
        ab[1, 0] = 1; ab[1, -1] = 1
        rhs[0] = V[0] * np.exp(-r * dt); rhs[-1] = V[-1] * np.exp(-r * dt)
        V = solve_banded((1, 1), ab, rhs)
        rannacher = max(rannacher - 1, 0)
        nm1 = n - 1
        if store and nm1 % store_every == 0:      # continuation value V(t^+)
            Vs.append(V.copy()); ts.append(nm1 * dt)
        if nm1 in obs_n and nm1 > 0:
            i = int(np.where(np.round(prod.obs / dt).astype(int) == nm1)[0][0])
            wH = wgt(nm1, prod.H[i])
            V = wH * 1.0 + (1 - wH) * V + Y * prod.tau
            rannacher = 4
    v0 = np.interp(0.0, xs, V)
    if store:
        return v0, dict(xs=xs, ts=np.array(ts[::-1]), V=np.array(Vs[::-1]))
    return v0
