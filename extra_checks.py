import os, itertools, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import kpss, adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from sklearn.metrics import mean_absolute_error
from part1 import ROOT, TBL, rmse

T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))
d = raw[[T, "compute_us"]].replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both")

# ---- 1. Stationarity on matched windows ----
for name, x in [("full", d[T]), ("tail4000", d[T].iloc[-4000:])]:
    print(name, "ADF p=%.3g" % adfuller(x, autolag="AIC")[1],
          "| KPSS(c) stat=%.3f" % kpss(x, regression="c", nlags="auto")[0],
          "| KPSS(ct) stat=%.3f" % kpss(x, regression="ct", nlags="auto")[0])

# ---- 2. Lagged regression (no leakage) ----
w = d.iloc[-4000:].reset_index(drop=True)
X = pd.DataFrame({**{f"jit_lag{k}": w[T].shift(k) for k in (1, 2, 3)},
                  **{f"comp_lag{k}": w["compute_us"].shift(k) for k in (1, 2, 3)}}).iloc[3:]
y = w[T].iloc[3:]
sp = int(len(y) * 0.8)
Xtr, Xte, ytr, yte = X.iloc[:sp], X.iloc[sp:], y.iloc[:sp], y.iloc[sp:]
ols = sm.OLS(ytr, sm.add_constant(Xtr)).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
p = ols.predict(sm.add_constant(Xte, has_constant="add"))
sse, sse0 = ((yte - p) ** 2).sum(), ((yte - ytr.mean()) ** 2).sum()
print(ols.summary().tables[1])
print("train R2=%.4f  test MAE=%.3f RMSE=%.3f | mean-baseline MAE=%.3f RMSE=%.3f | out-of-sample R2=%.4f" % (
    ols.rsquared, mean_absolute_error(yte, p), rmse(yte, p),
    mean_absolute_error(yte, np.full(len(yte), ytr.mean())), rmse(yte, np.full(len(yte), ytr.mean())), 1 - sse / sse0))
Xc = sm.add_constant(Xtr)
print("VIF:", {c: round(vif(Xc.values, i), 2) for i, c in enumerate(Xc.columns) if c != "const"})
r = ols.resid
print("JB p=%.3g  BP p=%.3g  LjungBox(10) p=%.3g" % (jarque_bera(r)[1], het_breuschpagan(r, Xc)[1], acorr_ljungbox(r, lags=[10])["lb_pvalue"].iloc[0]))

# ---- 3. Wider ARIMA grid ----
tr = d[T].iloc[-4000:].reset_index(drop=True)
tr1 = tr.iloc[:int(len(tr) * 0.8)]
rows = []
for pp, qq in itertools.product(range(5), range(5)):
    if pp == qq == 0: continue
    try:
        m = ARIMA(tr1, order=(pp, 0, qq)).fit()
        rows.append({"order": (pp, 0, qq), "aic": m.aic, "bic": m.bic})
    except Exception: pass
g = pd.DataFrame(rows).sort_values("bic"); print(g.head(5).to_string(index=False))
g.to_csv(os.path.join(TBL, "08_arima_grid_wide.csv"), index=False)
best = ARIMA(tr1, order=g.iloc[0]["order"]).fit()
print("Best-by-BIC Ljung-Box:\n", acorr_ljungbox(best.resid, lags=[10, 20]))

# ---- 4. Regime comparison with uncertainty ----
rng = np.random.default_rng(0)
ld = lambda n: pd.read_csv(os.path.join(ROOT, "ab_energy", n + ".csv"))[T].dropna().to_numpy()
for a, b in [("mn_p1_g1122", "mn_p10_g1122"), ("mn_p1_g918", "mn_p10_g918"), ("mn_p10_g1122", "mn_p10_g918")]:
    A, B = ld(a), ld(b)
    diffs = [np.percentile(rng.choice(A, len(A)), 99) - np.percentile(rng.choice(B, len(B)), 99) for _ in range(2000)]
    print(a, "vs", b, "| MannWhitney p=%.3g" % stats.mannwhitneyu(A, B)[1],
          "| p99 diff 95%% CI = (%.2f, %.2f)" % tuple(np.percentile(diffs, [2.5, 97.5])))
