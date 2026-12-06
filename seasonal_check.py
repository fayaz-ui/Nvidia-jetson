import os, warnings, numpy as np, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")
from statsmodels.tsa.arima.model import ARIMA
from part1 import ROOT, TBL

T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))
s = raw[T].replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").astype(float)
w = s.iloc[-6000:].reset_index(drop=True); pos = np.arange(len(w))
print("cycle step==1 share:", round(float((raw["cycle"].iloc[-6000:].diff().dropna() == 1).mean()), 4))

# Phase profile from the first 3000 points only (no test data)
for P in (5, 10):
    print(f"mean by position mod {P}:", w.iloc[:3000].groupby(pos[:3000] % P).mean().round(2).tolist())

def dum(P): return sm.add_constant(pd.get_dummies(pd.Series(pos % P), prefix="ph", drop_first=True).astype(float))
roll50 = w.rolling(50).mean().shift(1).rename("roll50")
X = {"dummies mod5": dum(5), "dummies mod10": dum(10), "dummies mod20": dum(20),
     "dummies mod10 + roll50": pd.concat([dum(10), roll50], axis=1),
     "OLS lags1-40": sm.add_constant(pd.DataFrame({f"l{k}": w.shift(k) for k in range(1, 41)}))}

def ols_pred(Xm, a0):
    Xt = Xm.iloc[:a0].dropna()
    return sm.OLS(w.loc[Xt.index], Xt).fit().predict(Xm.iloc[a0:a0 + 600]).to_numpy()

truth, P = [], {k: [] for k in ["mean_train", "ARMA(4,4)", *X]}
for a0 in range(3000, 6000, 600):                      # same folds as before
    truth.append(w.iloc[a0:a0 + 600].to_numpy())
    P["mean_train"].append(np.full(600, w.iloc[:a0].mean()))
    f = ARIMA(w.iloc[:a0], order=(4, 0, 4)).fit()
    P["ARMA(4,4)"].append(f.apply(w.iloc[:a0 + 600]).get_prediction(start=a0).predicted_mean.to_numpy())
    for k, Xm in X.items(): P[k].append(ols_pred(Xm, a0))
y = np.concatenate(truth); E = {k: y - np.concatenate(v) for k, v in P.items()}
r0 = np.sqrt((E["mean_train"] ** 2).mean())
rows = [{"model": k, "mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()),
         "rmse_gain_vs_mean_%": 100 * (1 - np.sqrt((e ** 2).mean()) / r0)} for k, e in E.items()]
res = pd.DataFrame(rows); print(res.round(3).to_string(index=False)); res.to_csv(os.path.join(TBL, "12_seasonal.csv"), index=False)

def dm(base, new):
    d = E[base] ** 2 - E[new] ** 2
    m = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    print(f"{new} vs {base}: gain {d.mean():.3f}, p={m.pvalues[0]:.3g}")
for base, new in [("mean_train", "dummies mod10"), ("ARMA(4,4)", "dummies mod10"), ("ARMA(4,4)", "OLS lags1-40"),
                  ("OLS lags1-40", "dummies mod10"), ("dummies mod10", "dummies mod10 + roll50")]:
    dm(base, new)
