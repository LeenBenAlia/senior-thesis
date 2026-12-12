"""Runs every experiment reported in the fall report and writes ../out/results.json."""
import json, time, pickle, numpy as np
from scipy.stats import norm
import market as mk, engine as e, hedge as hg

OUT = {}
t00 = time.time()
lv = mk.LVGrid(2.1)
OUT["surface"] = dict(S0=mk.S0, r=mk.R, q=mk.Q, essvi=mk.ESSVI, atm=mk.ATM,
                      lv_bad_points=lv.n_bad,
                      atm_vols={str(t): float(mk.atm_vol(t)) for t in [1/12, .25, .5, 1, 2]},
                      iv90={str(t): float(mk.implied_vol(np.log(.9), t)) for t in [.25, .5, 1, 2]},
                      iv110={str(t): float(mk.implied_vol(np.log(1.1), t)) for t in [.25, .5, 1, 2]})
ks = np.linspace(-1.5, 0.8, 600)
OUT["surface"]["g_min"] = float(min(mk.durrleman_g(ks, t).min() for t in np.linspace(0.01, 2.5, 100)))
ts = np.linspace(0.005, 2.5, 600)
W = np.array([mk.w(ks, t) for t in ts])
OUT["surface"]["calendar_violations"] = int((np.diff(W, axis=0) < -1e-12).sum())


def fair_pde(prod, sigfn):
    a0 = e.pde_autocall(prod, 0.0, sigfn); a1 = e.pde_autocall(prod, 1.0, sigfn)
    return (1 - a0) / (a1 - a0)


def strip(s):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in s.items() if not k.startswith("_")}


# ---------------------------------------------------------------- 1. BS validation
sig = 0.20; r, q = mk.R, mk.Q
bs = {}
p1 = e.Autocall(T=1, n_obs=1)
d1 = (np.log(1 / p1.B) + (r - q + .5 * sig ** 2)) / sig; d2 = d1 - sig
A_cf = np.exp(-r) * (norm.cdf(d2) + np.exp(r - q) * norm.cdf(-d1))
bs["one_obs"] = dict(closed=float((1 - A_cf) / np.exp(-r)),
                     pde=float(fair_pde(p1, lambda t, x: np.full_like(x, sig))))
mc = [e.summarize(p1, e.simulate_lv(p1, 2 ** 18, const_vol=sig, seed=s)) for s in range(1, 5)]
bs["one_obs"]["mc"] = float(np.mean([m["Ystar"] for m in mc]))
bs["one_obs"]["mc_se"] = float(np.sqrt(np.mean([m["Ystar_se"] ** 2 for m in mc]) / 4))
p = e.Autocall()
bs["quarterly"] = dict(pde=float(fair_pde(p, lambda t, x: np.full_like(x, sig))))
mc = [e.summarize(p, e.simulate_lv(p, 2 ** 18, const_vol=sig, seed=s)) for s in range(1, 5)]
bs["quarterly"]["mc"] = float(np.mean([m["Ystar"] for m in mc]))
bs["quarterly"]["mc_se"] = float(np.sqrt(np.mean([m["Ystar_se"] ** 2 for m in mc]) / 4))
bs["quarterly"]["call_prob"] = np.mean([m["call_prob"] for m in mc], axis=0).tolist()
bs["quarterly"]["exp_life"] = float(np.mean([m["exp_life"] for m in mc]))
OUT["bs"] = bs
print("BS done", time.time() - t00)

# ---------------------------------------------------------------- 2. LV & LSV calibration checks
Ts = [0.25, 0.5, 1.0]
Kc = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
kc = np.log(Kc)
rec = e.vanilla_check_paths_lv(lv, Ts, 2 ** 18)
lev1 = e.calibrate_leverage(lv, e.HESTON, T=1.0, n_paths=2 ** 18, n_bins=200)
pickle.dump(lev1, open("../out/lev_base_1y.pkl", "wb"))
S_lsv, recL = e.simulate_lsv(p, 2 ** 18, lev1, seed=11, record_steps=[63, 126, 252])
vc = {"K": Kc, "LV": {}, "LSV": {}}
for T in Ts:
    n = int(round(T / e.DT))
    for name, X in [("LV", rec[n]), ("LSV", recL[n])]:
        c = np.array([np.mean(np.maximum(np.exp(X) - np.exp(k), 0)) for k in kc])
        vc[name][str(T)] = ((mk.implied_vol_from_fwd_price(c, kc, T) - mk.implied_vol(kc, T)) * 1e4).tolist()
OUT["vanilla_check"] = vc
# leverage slices for figure
OUT["leverage_slices"] = {str(t): np.sqrt(lev1.L2[int(round(t / e.DT))]).tolist() for t in [0.1, 0.25, 0.5, 1.0]}
OUT["leverage_xs"] = lev1.xs.tolist()
print("calib done", time.time() - t00)

# ---------------------------------------------------------------- 3. benchmark LV vs LSV vs Heston
bench = {}
S_lv = e.simulate_lv(p, 2 ** 18, lv=lv, seed=11)
bench["LV"] = strip(e.summarize(p, S_lv))
bench["LV"]["pde"] = float(fair_pde(p, lv))
bench["LSV"] = strip(e.summarize(p, S_lsv))
S_h = e.simulate_lsv(p, 2 ** 18, None, seed=11)
bench["Heston"] = strip(e.summarize(p, S_h))
Y_lv = bench["LV"]["pde"]
s = e.summarize(p, S_lsv, Y=Y_lv)
bench["V_LSV_at_YLV_bp"] = float((s["V"] - 1) * 1e4); bench["V_LSV_at_YLV_se_bp"] = float(s["V_se"] * 1e4)
# convergence eta -> 0
h0 = dict(e.HESTON); h0["eta"] = e.HESTON["eta"] * 0.02
lev0 = e.calibrate_leverage(lv, h0, T=1.0, n_paths=2 ** 17, n_bins=200)
bench["LSV_eta_small"] = strip(e.summarize(p, e.simulate_lsv(p, 2 ** 18, lev0, h=h0, seed=11)))
OUT["bench"] = bench
print("bench done", time.time() - t00)

# ---------------------------------------------------------------- 4. sensitivity to Heston params
sens = {"eta_mult": [], "rho": []}
for mlt in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
    hh = dict(e.HESTON); hh["eta"] = e.HESTON["eta"] * mlt
    lv_ = e.calibrate_leverage(lv, hh, T=1.0, n_paths=2 ** 17, n_bins=200, seed=21)
    sm = e.summarize(p, e.simulate_lsv(p, 2 ** 18, lv_, h=hh, seed=11), Y=Y_lv)
    sens["eta_mult"].append(dict(x=mlt, eta=hh["eta"], Y=float(sm["Ystar"]), se=float(sm["Ystar_se"]),
                                 dV_bp=float((sm["V"] - 1) * 1e4), life=float(sm["exp_life"])))
for rho_ in [-0.95, -0.8, -0.6, -0.4, -0.2, 0.0]:
    hh = dict(e.HESTON); hh["rho"] = rho_
    lv_ = e.calibrate_leverage(lv, hh, T=1.0, n_paths=2 ** 17, n_bins=200, seed=21)
    sm = e.summarize(p, e.simulate_lsv(p, 2 ** 18, lv_, h=hh, seed=11), Y=Y_lv)
    sens["rho"].append(dict(x=rho_, Y=float(sm["Ystar"]), se=float(sm["Ystar_se"]),
                            dV_bp=float((sm["V"] - 1) * 1e4), life=float(sm["exp_life"])))
OUT["sens"] = sens
print("sens done", time.time() - t00)

# ---------------------------------------------------------------- 5. tenor term structure
lev2 = e.calibrate_leverage(lv, e.HESTON, T=2.0, n_paths=2 ** 18, n_bins=200, seed=9)
ten = []
for T in [0.5, 0.75, 1.0, 1.5, 2.0]:
    pp = e.Autocall(T=T, n_obs=int(round(T / 0.25)))
    a = e.summarize(pp, e.simulate_lv(pp, 2 ** 18, lv=lv, seed=13))
    b = e.summarize(pp, e.simulate_lsv(pp, 2 ** 18, lev2, seed=13))
    ten.append(dict(T=T, Y_LV=float(a["Ystar"]), Y_LV_pde=float(fair_pde(pp, lv)), se_LV=float(a["Ystar_se"]),
                    Y_LSV=float(b["Ystar"]), se_LSV=float(b["Ystar_se"]),
                    life_LV=float(a["exp_life"]), life_LSV=float(b["exp_life"])))
OUT["tenor"] = ten
OUT["farkas_lv_coupons"] = {"0.5": 0.0594, "0.75": 0.0685, "1.0": 0.0719, "1.5": 0.0721, "2.0": 0.0701}
print("tenor done", time.time() - t00)

# ---------------------------------------------------------------- 6. hedging
grid = hg.lv_delta_grid(p, Y_lv, lv)
hedge = {}
HEraw = {}
for world in ["LV", "LSV"]:
    for reb, cost in [(1, 0.0), (5, 0.0), (1, 1.0)]:
        res = hg.run_hedge(p, Y_lv, grid, world, n_paths=40000, seed=5, rebalance_every=reb, lev=lev1, cost_bp=cost)
        H = res["HE"] * 1e4
        key = f"{world}_reb{reb}_cost{cost}"
        hedge[key] = dict(mean=float(H.mean()), se=float(H.std(ddof=1) / np.sqrt(len(H))), sd=float(H.std(ddof=1)),
                          q01=float(np.percentile(H, 1)), q05=float(np.percentile(H, 5)), q95=float(np.percentile(H, 95)),
                          cvar05=float(H[H <= np.percentile(H, 5)].mean()),
                          turnover=float(res["turnover"].mean()),
                          by_outcome=[dict(share=float((res["outcome"] == o).mean()),
                                           mean=float(H[res["outcome"] == o].mean()),
                                           sd=float(H[res["outcome"] == o].std(ddof=1))) for o in range(3)])
        if reb == 1 and cost == 0.0:
            HEraw[world] = H
np.savez("../out/hedge_raw.npz", **HEraw)
OUT["hedge"] = hedge
# delta profiles for figure
xs, tsg, Vxg, Vg = grid[1], grid[2], grid[4], grid[3]
OUT["delta_profiles"] = {}
for t in [0.0, 0.2, 0.45, 0.7, 0.95]:
    i = int(np.argmin(np.abs(tsg - t)))
    sgrid = np.exp(xs + (mk.R - mk.Q) * tsg[i])
    OUT["delta_profiles"][str(t)] = dict(s=sgrid.tolist(), delta=(Vxg[i] / sgrid).tolist())
OUT["runtime_s"] = time.time() - t00
json.dump(OUT, open("../out/results.json", "w"), indent=1)
print("all done", OUT["runtime_s"])
