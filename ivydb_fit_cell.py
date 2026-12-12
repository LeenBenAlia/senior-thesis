# ---- eSSVI fit to IvyDB SPX quotes on 2020-01-23 (paste into your notebook; uses `db`) ----
import numpy as np, pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

DATE, SID, LIB = "2020-01-23", 108105, "optionm"

def load_quotes(db):
    q = db.raw_sql(f"""select exdate, cp_flag, strike_price, best_bid, best_offer, am_settlement
                       from {LIB}.opprcd{DATE[:4]} where secid = {SID} and date = '{DATE}'""", date_cols=["exdate"])
    for c in ["strike_price", "best_bid", "best_offer", "am_settlement"]:
        q[c] = pd.to_numeric(q[c], errors="coerce")
    S0 = float(pd.to_numeric(db.raw_sql(f"select close from {LIB}.secprd where secid={SID} and date='{DATE}'")["close"]).iloc[0])
    zc = db.raw_sql(f"select days, rate from {LIB}.zerocd where date = '{DATE}' order by days").apply(pd.to_numeric)
    return q, S0, zc

def clean(q, zc):
    q = q.copy()
    q["K"] = q.strike_price / 1000
    q["T"] = (q.exdate - pd.Timestamp(DATE)).dt.days / 365
    q = q[(q["T"] > 7 / 365) & (q["T"] < 3) & (q.best_offer > q.best_bid) & (q.best_bid > 0)]
    both = q.groupby("exdate")["am_settlement"].transform("nunique") > 1      # keep AM where AM & PM coexist
    q = q[~both | (q.am_settlement == 1)]
    q["mid"] = 0.5 * (q.best_bid + q.best_offer)
    q["r"] = np.interp(q["T"] * 365, zc.days, zc.rate) / 100                  # zerocd: % p.a., cont. comp.
    return q

def implied_forwards(q):
    """F(T) from put-call parity at the 5 strikes where |C-P| is smallest."""
    out = {}
    for T, g in q.groupby("T"):
        p = g.pivot_table(index="K", columns="cp_flag", values="mid").dropna()
        if len(p) < 3:
            continue
        r = g.r.iloc[0]
        p["F"] = p.index + np.exp(r * T) * (p["C"] - p["P"])
        out[T] = float(p.loc[(p["C"] - p["P"]).abs().nsmallest(5).index, "F"].median())
    return out

def bs_fwd_call(k, T, v):
    s = v * np.sqrt(T); d1 = (-k + 0.5 * s * s) / s
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - s)

def add_iv(q, fwd):
    q = q[q["T"].isin(fwd)].copy()
    q["F"] = q["T"].map(fwd); q["k"] = np.log(q.K / q.F)
    q = q[((q.cp_flag == "C") & (q.k >= 0)) | ((q.cp_flag == "P") & (q.k < 0))]   # OTM only
    q = q[q.best_bid >= 0.10]                                                    # bid >= 2 x min tick
    c = q.mid * np.exp(q.r * q["T"]) / q.F                                       # undiscounted, forward units
    c = np.where(q.cp_flag == "P", c + 1 - np.exp(q.k), c)                       # put -> call by parity
    iv = []
    for ci, ki, Ti in zip(c, q.k, q["T"]):
        try: iv.append(brentq(lambda v: bs_fwd_call(ki, Ti, v) - ci, 1e-3, 3))
        except ValueError: iv.append(np.nan)
    q["iv"] = iv
    q = q.dropna(subset=["iv"])
    q["vega"] = norm.pdf((-q.k + 0.5 * q.iv ** 2 * q["T"]) / (q.iv * np.sqrt(q["T"]))) * np.sqrt(q["T"])
    return q

def essvi_w(k, th, p):
    eta, lam, rm, r0, a = p
    phi = eta / (th ** lam * (1 + th) ** (1 - lam)); rho = rm + (r0 - rm) * np.exp(-a * th)
    return 0.5 * th * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho ** 2))

def fit_essvi(q):
    # market ATM total variance per expiry, interpolated at k = 0
    theta = {T: float(np.interp(0, g.sort_values("k").k, (g.sort_values("k").iv ** 2) * T)) for T, g in q.groupby("T")}
    th = q["T"].map(theta).values
    def res(p):
        return np.sqrt(q.vega.values) * (np.sqrt(essvi_w(q.k.values, th, p) / q["T"].values) - q.iv.values)
    p0 = [0.6066, 0.5929, -0.7564, -0.4245, 651.0968]                         # Farkas et al. Table 5 as start
    fit = least_squares(res, p0, bounds=([1e-3, 0, -0.999, -0.999, 0], [5, 1, 0.999, 0.999, 1e5]))
    err = (np.sqrt(essvi_w(q.k.values, th, fit.x) / q["T"].values) - q.iv.values) * 1e4
    return fit.x, theta, err

# ---- run ----
q_raw, S0, zc = load_quotes(db)
q = clean(q_raw, zc)
fwd = implied_forwards(q)
q = add_iv(q, fwd)
params, theta, err = fit_essvi(q)
print(f"S0 = {S0}, quotes used = {len(q)}, expiries = {len(theta)}")
print("eSSVI [eta, lambda, rho_m, rho_0, a] =", np.round(params, 4))
print(f"IV error (bp of vol): RMSE {np.sqrt(np.mean(err**2)):.1f}, median abs {np.median(np.abs(err)):.1f}")
T1 = min(fwd, key=lambda T: abs(T - 1))
r1 = float(q.loc[q["T"] == T1, "r"].iloc[0])
print(f"1y-ish expiry T={T1:.3f}: r = {r1:.4%}, implied q = {r1 - np.log(fwd[T1] / S0) / T1:.4%}")
print("PASTE BACK ->", {"S0": S0, "params": [float(x) for x in params],
       "theta": {round(T, 4): round(v, 6) for T, v in theta.items()},
       "fwd": {round(T, 4): round(v, 2) for T, v in fwd.items()},
       "zc": {int(d): float(r) for d, r in zip(zc.days, zc.rate)}})
