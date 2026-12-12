import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import market as mk

d = json.load(open("../out/results.json"))
H = np.load("../out/hedge_raw.npz")
LV_C, LSV_C, HES_C, REF_C = "#257de0", "#f47230", "#00b894", "#404040"
BLUES = ["#b9d4f5", "#7fb0ec", "#4a92e4", "#1f6cc4", "#124b8c"]
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a8a",
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "xtick.color": "#444", "ytick.color": "#444",
    "savefig.bbox": "tight", "savefig.dpi": 300})
FIG = "../figs/"

# ---------------------------------------------------------------- surface + local vol
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
Ks = np.linspace(0.6, 1.3, 300); ks = np.log(Ks)
lv = mk.LVGrid(2.1)
lab = {1/12: "1M", .25: "3M", .5: "6M", 1: "1Y", 2: "2Y"}
for c, t in zip(BLUES, lab):
    ax[0].plot(Ks, 100 * mk.implied_vol(ks, t), color=c, label=lab[t])
    ax[1].plot(Ks, 100 * lv(np.full(1, t)[0], ks), color=c, label=lab[t])
ax[0].set_title("(a) eSSVI implied volatility", fontsize=9.5)
ax[1].set_title("(b) Dupire local volatility", fontsize=9.5)
for a in ax:
    a.set_xlabel("Forward moneyness $K/F(0,t)$"); a.set_ylabel("Volatility (%)")
    a.set_ylim(0, 45)
ax[1].legend(ncol=1, fontsize=8, loc="upper right", title="Maturity", title_fontsize=8)
fig.savefig(FIG + "surface.pdf"); plt.close(fig)

# ---------------------------------------------------------------- leverage
fig, ax = plt.subplots(figsize=(3.6, 2.7))
xs = np.array(d["leverage_xs"])
for c, (t, L) in zip(BLUES[1:], d["leverage_slices"].items()):
    m = (np.exp(xs) > 0.6) & (np.exp(xs) < 1.3)
    ax.plot(np.exp(xs[m]), np.array(L)[m], color=c, label=f"t = {float(t):g}y")
ax.axhline(1, color="#c2c2c2", lw=0.8)
ax.set_xlabel("$S_t/F(0,t)$"); ax.set_ylabel("Leverage $L(t,S_t)$"); ax.set_ylim(0.6, 1.6)
ax.legend(fontsize=8, ncol=2, loc="upper center")
fig.savefig(FIG + "leverage.pdf"); plt.close(fig)

# ---------------------------------------------------------------- tenor
fig, ax = plt.subplots(figsize=(3.6, 2.7))
T = [r["T"] for r in d["tenor"]]
ax.errorbar(T, [100 * r["Y_LV"] for r in d["tenor"]], yerr=[196 * r["se_LV"] for r in d["tenor"]], color=LV_C, marker="o", ms=4, capsize=2, label="LV")
ax.errorbar(T, [100 * r["Y_LSV"] for r in d["tenor"]], yerr=[196 * r["se_LSV"] for r in d["tenor"]], color=LSV_C, marker="o", ms=4, capsize=2, label="Heston LSV")
fk = d["farkas_lv_coupons"]
ax.plot([float(k) for k in fk], [100 * v for v in fk.values()], ls="none", marker="x", color=REF_C, ms=5, label="Farkas et al. (2022), LV")
ax.set_xlabel("Maturity $T$ (years), quarterly observations"); ax.set_ylabel("Fair coupon $Y^*$ (% p.a.)")
ax.legend(fontsize=8, loc="center right")
fig.savefig(FIG + "tenor.pdf"); plt.close(fig)

# ---------------------------------------------------------------- sensitivities
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
se = d["sens"]
ax[0].plot([r["eta"] for r in se["eta_mult"]], [r["dV_bp"] for r in se["eta_mult"]], color=LSV_C, marker="o", ms=4)
ax[0].axvline(0.9555, color="#c2c2c2", lw=0.8, ls="--"); ax[0].text(0.97, 5, "calibrated", fontsize=7.5, color="#666")
ax[0].set_xlabel(r"Vol-of-variance $\eta$"); ax[0].set_ylabel(r"$V^{LSV}(Y^*_{LV})-1$ (bp of notional)")
ax[1].plot([r["x"] for r in se["rho"]], [r["dV_bp"] for r in se["rho"]], color=LSV_C, marker="o", ms=4)
ax[1].axvline(-0.7946, color="#c2c2c2", lw=0.8, ls="--")
ax[1].set_xlabel(r"Spot-variance correlation $\rho$")
ax[0].set_ylim(0, 70)
fig.savefig(FIG + "sens.pdf"); plt.close(fig)

# ---------------------------------------------------------------- hedging histograms
fig, ax = plt.subplots(figsize=(7.2, 2.7))
bins = np.linspace(-1200, 600, 91)
for key, c, nm in [("LV", LV_C, "Market follows LV"), ("LSV", LSV_C, "Market follows Heston LSV")]:
    x = np.clip(H[key], bins[0], bins[-1])
    ax.hist(x, bins=bins, density=True, histtype="step", color=c, lw=1.6, label=nm)
    ax.axvline(H[key].mean(), color=c, lw=1, ls="--")
ax.set_yscale("log")
ax.set_xlabel("Discounted hedging error (bp of notional; positive = issuer gain)")
ax.set_ylabel("Density (log scale)")
ax.legend(fontsize=8, loc="upper left")
fig.savefig(FIG + "hedge_hist.pdf"); plt.close(fig)

# ---------------------------------------------------------------- delta profiles
fig, ax = plt.subplots(figsize=(3.6, 2.7))
for c, (t, v) in zip(BLUES, d["delta_profiles"].items()):
    s = np.array(v["s"]); dl = np.array(v["delta"]); m = (s > 0.55) & (s < 1.25)
    ax.plot(s[m], dl[m], color=c, lw=1.3, label=f"t = {float(t):.2f}y")
ax.set_xlabel("$S_t/S_0$"); ax.set_ylabel(r"LV delta $\partial V/\partial (S/S_0)$")
ax.set_ylim(-0.2, 2.6)
ax.legend(fontsize=7.5)
fig.savefig(FIG + "delta.pdf"); plt.close(fig)
print("ok")
