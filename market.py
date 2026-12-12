"""Market set-up for SPX on 2020-01-23: eSSVI implied-variance surface,
Dupire local volatility, rates.

eSSVI (Hendriks & Martini, 2019) total implied variance in log-forward-moneyness k:
    w(k, t) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))
with theta = theta(t) the ATM total variance and
    phi(theta) = eta / (theta^lam * (1 + theta)^(1 - lam))      (power law)
    rho(theta) = rho_m + (rho_0 - rho_m) * exp(-a * theta)      (maturity-dependent skew)
Parameters eta, lam, rho_m, rho_0, a: Farkas et al. (2022), Table 5 (SPX, 2020-01-23).
NOTE: the functional form of rho(theta) above is our assumption about how those
parameters enter; to be checked against the paper / replaced by our own IvyDB fit.
"""
import numpy as np

S0 = 3325.54          # SPX close 2020-01-23 (IvyDB secprd)
R = 0.0160            # assumed flat USD rate (to be replaced by IvyDB zerocd)
Q = 0.0185            # assumed SPX dividend yield (to be replaced by IvyDB idxdvd)

ESSVI = dict(eta=0.6066, lam=0.5929, rho_m=-0.7564, rho_0=-0.4245, a=651.0968)

# Stylized ATM implied-vol term structure (approximate Jan-2020 SPX levels):
# theta(t) = s_inf^2 t - (s_inf^2 - s_0^2)(1 - e^{-kap t})/kap
ATM = dict(s0=0.105, sinf=0.185, kap=1.0)


def theta(t, p=ATM):
    t = np.asarray(t, float)
    a, b, k = p["sinf"] ** 2, p["s0"] ** 2, p["kap"]
    return a * t - (a - b) * (1 - np.exp(-k * t)) / k


def atm_vol(t):
    return np.sqrt(theta(t) / t)


def phi(th, p=ESSVI):
    return p["eta"] / (th ** p["lam"] * (1 + th) ** (1 - p["lam"]))


def rho(th, p=ESSVI):
    return p["rho_m"] + (p["rho_0"] - p["rho_m"]) * np.exp(-p["a"] * th)


def w(k, t, p=ESSVI):
    th = theta(t)
    ph, r = phi(th, p), rho(th, p)
    return 0.5 * th * (1 + r * ph * k + np.sqrt((ph * k + r) ** 2 + 1 - r ** 2))


def implied_vol(k, t):
    return np.sqrt(w(k, t) / t)


def local_var(k, t, dk=1e-4, dt=1e-5):
    """Dupire local variance in total-variance form (Gatheral, 2006, eq. 1.10)."""
    k = np.asarray(k, float)
    t = np.asarray(t, float)
    W = w(k, t)
    wk = (w(k + dk, t) - w(k - dk, t)) / (2 * dk)
    wkk = (w(k + dk, t) - 2 * W + w(k - dk, t)) / dk ** 2
    wt = (w(k, t + dt) - w(k, np.maximum(t - dt, 1e-8))) / (t + dt - np.maximum(t - dt, 1e-8))
    den = 1 - k / W * wk + 0.25 * (-0.25 - 1 / W + k ** 2 / W ** 2) * wk ** 2 + 0.5 * wkk
    return wt / den, den, wt


def durrleman_g(k, t, dk=1e-4):
    """Butterfly-arbitrage function g(k) >= 0 (Gatheral & Jacquier, 2014)."""
    W = w(k, t)
    wk = (w(k + dk, t) - w(k - dk, t)) / (2 * dk)
    wkk = (w(k + dk, t) - 2 * W + w(k - dk, t)) / dk ** 2
    return (1 - k * wk / (2 * W)) ** 2 - wk ** 2 / 4 * (1 / W + 0.25) + wkk / 2


class LVGrid:
    """Local vol tabulated on a (t, k) grid with bilinear interpolation (fast for MC)."""

    def __init__(self, T, nt=400, kmin=-1.5, kmax=0.8, nk=461, cap=(0.03, 1.5)):
        self.ts = np.linspace(1e-3, T, nt)
        self.ks = np.linspace(kmin, kmax, nk)
        Kg, Tg = np.meshgrid(self.ks, self.ts)
        lv, den, wt = local_var(Kg, Tg)
        bad = (den <= 1e-6) | (lv <= 0) | ~np.isfinite(lv)
        self.n_bad = int(bad.sum())
        lv = np.where(bad, np.nan, lv)
        sig = np.sqrt(lv)
        # fill any bad points by nearest valid value along k
        for i in range(nt):
            row = sig[i]
            m = np.isfinite(row)
            if not m.all():
                sig[i] = np.interp(self.ks, self.ks[m], row[m])
        self.sig = np.clip(sig, *cap)
        self.dk = self.ks[1] - self.ks[0]
        self.dt = self.ts[1] - self.ts[0]

    def __call__(self, t, k):
        i = np.clip((t - self.ts[0]) / self.dt, 0, len(self.ts) - 1.000001)
        i0 = int(i) if np.ndim(i) == 0 else i.astype(int)
        fi = i - i0
        j = np.clip((k - self.ks[0]) / self.dk, 0, len(self.ks) - 1.000001)
        j0 = j.astype(int)
        fj = j - j0
        s = self.sig
        a = s[i0, j0] * (1 - fj) + s[i0, j0 + 1] * fj
        b = s[np.minimum(i0 + 1, len(self.ts) - 1), j0] * (1 - fj) + s[np.minimum(i0 + 1, len(self.ts) - 1), j0 + 1] * fj
        return a * (1 - fi) + b * fi


def bs_call_fwd(k, t, vol):
    """Undiscounted BS call in forward units: E[(e^X - e^k)^+] with F=1."""
    from scipy.stats import norm
    s = vol * np.sqrt(t)
    d1 = (-k + 0.5 * s ** 2) / s
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - s)


def implied_vol_from_fwd_price(c, k, t):
    from scipy.optimize import brentq
    c = np.atleast_1d(c); k = np.atleast_1d(k)
    out = np.full(c.shape, np.nan)
    for i in range(c.size):
        f = lambda v: bs_call_fwd(k[i], t, v) - c[i]
        try:
            out[i] = brentq(f, 1e-4, 3.0)
        except ValueError:
            pass
    return out
