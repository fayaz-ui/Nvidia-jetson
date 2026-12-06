import os, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
from statsmodels.tsa.stattools import acf
from part1 import ROOT, TBL

T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))
s = raw[T].replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").astype(float)
w = s.iloc[-6000:].reset_index(drop=True)

a = acf(w, nlags=40)
print("ACF:", {k: round(a[k], 3) for k in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 40]})

sets = {"lags1-3": [1, 2, 3], "lags1-12": list(range(1, 13)),
        "lags1-3,5,10,20": [1, 2, 3, 5, 10, 20], "lags1-40": list(range(1, 41))}
truth, mean_p = [], []
preds = {k: [] for k in sets}
for a0 in range(3000, 6000, 600):               # same folds as rolling_eval.py
    truth.append(w.iloc[a0:a0 + 600].to_numpy())
    mean_p.append(np.full(600, w.iloc[:a0].mean()))
    for name, L in sets.items():
        X = sm.add_constant(pd.DataFrame({f"l{k}": w.shift(k) for k in L})); m = max(L)
        fit = sm.OLS(w.iloc[m:a0], X.iloc[m:a0]).fit()
        preds[name].append(fit.predict(X.iloc[a0:a0 + 600]).to_numpy())
y = np.concatenate(truth)
e0 = y - np.concatenate(mean_p)
rows = [{"model": "mean_train", "mae": np.abs(e0).mean(), "rmse": np.sqrt((e0 ** 2).mean()), "p_vs_mean": np.nan}]
for name, P in preds.items():
    e = y - np.concatenate(P); d = e0 ** 2 - e ** 2
    pv = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 10}).pvalues[0]
    rows.append({"model": "OLS " + name, "mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()), "p_vs_mean": pv})
res = pd.DataFrame(rows); print(res.to_string(index=False))
res.to_csv(os.path.join(TBL, "11_lag_models.csv"), index=False)
print("Reference: ARMA(4,4) RMSE 2.0726, MAE 1.4981 (rolling_eval.py)")
