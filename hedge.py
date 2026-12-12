"""Discrete delta hedging of a short autocallable position with LV (PDE) hedge ratios,
with market paths generated either by the LV model itself or by Heston-LSV."""
import numpy as np
import market as mk
import engine as e


def lv_delta_grid(prod, Y, lv):
    v0, G = e.pde_autocall(prod, Y, lv, store=True)
    xs, ts, V = G["xs"], G["ts"], G["V"]
    Vx = np.gradient(V, xs, axis=1)
    return v0, xs, ts, V, Vx


def run_hedge(prod, Y, grid, world, n_paths=20000, seed=5, rebalance_every=1,
              lev=None, h=e.HESTON, cost_bp=0.0, r=mk.R, q=mk.Q, dt=e.DT):
    """world in {'LV','LSV'}. Returns dict with per-path discounted hedging error
    (positive = issuer gain), outcome labels, and turnover."""
    v0, xs, ts, Vg, Vxg = grid
    lv = mk.LVGrid(2.1) if world == "LV" else None
    rng = np.random.default_rng(seed)
    steps = e.obs_steps(prod, dt)
    N = steps[-1]
    X = np.zeros(n_paths); Vv = np.full(n_paths, h["v0"])
    s = np.ones(n_paths)
    alive = np.ones(n_paths, bool)
    HE = np.zeros(n_paths); outcome = np.zeros(n_paths, int)   # 0 called,1 matured >=B,2 knocked in
    turnover = np.zeros(n_paths)

    def delta(n, Xc, sc):
        i = min(n, len(ts) - 1)
        return np.interp(Xc, xs, Vxg[i]) / sc

    cash = np.full(n_paths, v0)          # premium received (=1 at fair coupon)
    D = delta(0, X, s)
    cash -= D * s
    turnover += np.abs(D) * s
    cash -= cost_bp * 1e-4 * np.abs(D) * s
    j = 0
    for n in range(N):
        # evolve market
        if world == "LV":
            sig = lv(max(n * dt, 1e-3), X)
            X = X - 0.5 * sig ** 2 * dt + sig * np.sqrt(dt) * rng.standard_normal(n_paths)
        else:
            L = lev(n, X)
            Vn = e.qe_step(Vv, h, dt, rng)
            X = e.x_step(X, Vv, Vn, L, h, dt, rng); Vv = Vn
        s_new = np.exp(X + (r - q) * (n + 1) * dt)
        cash = cash * np.exp(r * dt) + D * s * q * dt        # interest + dividends on stock
        s = s_new
        df = np.exp(-r * (n + 1) * dt)
        if n + 1 == steps[j]:
            port = cash + D * s
            # coupon
            port_alive = port - Y * prod.tau
            if j < prod.n - 1:
                called = alive & (s >= prod.H[j])
                HE[called] = (port_alive[called] - 1.0) * df
                outcome[called] = 0
                alive &= ~called
                cash = np.where(alive, cash - Y * prod.tau, cash)
            else:
                red = np.where(s >= prod.B, 1.0, s / prod.K)
                HE[alive] = (port_alive[alive] - red[alive]) * df
                outcome[alive] = np.where(s[alive] >= prod.B, 1, 2)
                alive[:] = False
            j += 1
            if not alive.any():
                break
        if (n + 1) % rebalance_every == 0 or (j < prod.n and n + 1 == steps[j - 1]):
            Dn = np.where(alive, delta(n + 1, X, s), 0.0)
            dD = Dn - D
            cash -= dD * s + cost_bp * 1e-4 * np.abs(dD) * s
            turnover += np.abs(dD) * s
            D = Dn
    return dict(HE=HE, outcome=outcome, turnover=turnover, v0=v0)
