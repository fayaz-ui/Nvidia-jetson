import glob, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.metrics import mean_absolute_error
from part1 import FIG, TBL, ROOT, rmse, pick_cols, clean_df

runs = []
for p in sorted(glob.glob(os.path.join(ROOT, "**/*.csv"), recursive=True)):
    try:
        tmp = pd.read_csv(p)
        t, f = pick_cols(tmp)
        if len(tmp) >= 30 and len(f) >= 1 and t in tmp.columns:
            cdf, na = clean_df(tmp, [t] + f)
            if t in cdf.columns and len(cdf) >= 30 and cdf[t].nunique() >= 5 and cdf[t].std() > 1e-9:
                runs.append({"lbl": os.path.relpath(p, ROOT), "t": t, "f": f, "df": cdf, "na": na})
    except Exception: pass

print("Valid runs:", len(runs))
reg = [{"run": f"R{i+1}", "file": r["lbl"], "target": r["t"], "n": len(r["df"]), "mean": float(r["df"][r["t"]].mean()), "p95": float(np.percentile(r["df"][r["t"]], 95)), "p99": float(np.percentile(r["df"][r["t"]], 99))} for i, r in enumerate(runs[:8])]
reg_df = pd.DataFrame(reg); reg_df.to_csv(os.path.join(TBL, "01_regimes.csv"), index=False)
print("\n--- TABLE 1: REGIMES ---\n", reg_df.to_string(index=False))

pri = max(runs, key=lambda r: len(r["df"]))
s = pri["df"][pri["t"]].astype(float)
print(f"\nPrimary: {pri['lbl']} ({len(s)} rows, target={pri['t']})")

d_rows = []
for d in [0, 1, 2]:
    sd = s.copy()
    for _ in range(d): sd = sd.diff().dropna()
    if len(sd) < 10 or sd.std() < 1e-12:
        d_rows.append({"d": d, "adf": np.nan, "p": np.nan, "stat5": False, "note": "constant_or_short"})
        continue
    st, pv, _, _, _, _ = adfuller(sd, autolag="AIC")
    d_rows.append({"d": d, "adf": float(st), "p": float(pv), "stat5": bool(pv < 0.05), "note": "ok"})
d_df = pd.DataFrame(d_rows); d_df.to_csv(os.path.join(TBL, "02_adf.csv"), index=False)
print("\n--- TABLE 2: ADF ---\n", d_df.to_string(index=False))

valid_d = [x["d"] for x in d_rows if x["stat5"]]
cd = int(valid_d[0]) if valid_d else 0
s_fit = s.iloc[-4000:].reset_index(drop=True) if len(s) > 4000 else s.reset_index(drop=True)
sp = int(len(s_fit) * 0.8); tr, te = s_fit.iloc[:sp], s_fit.iloc[sp:]

cands = []
for p in [0, 1, 2]:
    for q in [0, 1, 2]:
        if p == 0 and q == 0: continue
        try:
            m = ARIMA(tr, order=(p, cd, q)).fit()
            if np.isfinite(m.aic) and np.isfinite(m.bic):
                cands.append({"order": f"({p},{cd},{q})", "p": p, "d": cd, "q": q, "aic": float(m.aic), "bic": float(m.bic)})
        except Exception: pass

nfc = pd.Series(np.concatenate([[tr.iloc[-1]], te.iloc[:-1].to_numpy()]), index=te.index)
comp = [{"model": "Naive", "mae": mean_absolute_error(te, nfc), "rmse": rmse(te, nfc)}]

if cands:
    c_df = pd.DataFrame(cands).sort_values("aic").reset_index(drop=True)
    c_df.to_csv(os.path.join(TBL, "03_arima.csv"), index=False)
    print("\n--- TABLE 3: ARIMA ---\n", c_df.head(6).to_string(index=False))
    bo = (int(c_df.iloc[0]["p"]), int(c_df.iloc[0]["d"]), int(c_df.iloc[0]["q"]))
    afc = pd.Series(ARIMA(tr, order=bo).fit().forecast(steps=len(te)), index=te.index)
    comp.append({"model": f"ARIMA{bo}", "mae": mean_absolute_error(te, afc), "rmse": rmse(te, afc)})
else:
    bo, afc = (0, cd, 0), None
    print("\nNo non-degenerate ARIMA candidate converged; using Naive & OLS.")

sf = [c for c in pri["f"] if pri["df"][c].std() > 1e-9][:5]
if sf:
    full_s = s.reset_index(drop=True)
    sp_full = int(len(full_s) * 0.8)
    Xtr = sm.add_constant(pri["df"][sf].iloc[:sp_full].reset_index(drop=True), has_constant="add")
    Xte = sm.add_constant(pri["df"][sf].iloc[sp_full:].reset_index(drop=True), has_constant="add")
    of = sm.OLS(full_s.iloc[:sp_full], Xtr).fit(); op = of.predict(Xte)
    jb_p = float(stats.jarque_bera(of.resid)[1]); bp_p = float(het_breuschpagan(of.resid, of.model.exog)[1])
    if len(sf) >= 2:
        vdf = pd.DataFrame([{"feat": Xtr.columns[i], "vif": float(variance_inflation_factor(Xtr.values, i))} for i in range(1, Xtr.shape[1])])
        vdf.to_csv(os.path.join(TBL, "05_vif.csv"), index=False)
        print("\n--- TABLE 5: VIF ---\n", vdf.to_string(index=False))
    diag = {"r2_tr": float(of.rsquared), "adj_r2_tr": float(of.rsquared_adj), "test_mae": float(mean_absolute_error(full_s.iloc[sp_full:], op)), "test_rmse": float(rmse(full_s.iloc[sp_full:], op)), "jb_p": jb_p, "bp_p": bp_p}
    pd.DataFrame([diag]).to_csv(os.path.join(TBL, "06_ols.csv"), index=False)
    print("\n--- TABLE 6: OLS ---\n", pd.DataFrame([diag]).to_string(index=False))
    comp.append({"model": "OLS", "mae": diag["test_mae"], "rmse": diag["test_rmse"]})

comp_df = pd.DataFrame(comp); comp_df.to_csv(os.path.join(TBL, "07_comp.csv"), index=False)
print("\n--- TABLE 7: TEST COMPARISON ---\n", comp_df.to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(te.index, te.values, c="k", label="Actual")
if afc is not None: ax[0].plot(afc.index, afc.values, "--", label=f"ARIMA{bo}")
ax[0].legend(); ax[0].set_title("Test Forecast")
sa = s_fit if cd == 0 else s_fit.diff(cd).dropna()
if sa.std() > 1e-12:
    nl = min(20, max(2, len(sa)//4))
    ax[1].stem(range(nl+1), acf(sa, nlags=nl, fft=False), basefmt=" "); ax[1].set_title(f"ACF (d={cd})")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "summary_plots.png")); plt.close()
