import os, warnings, numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from scipy.signal import periodogram
from statsmodels.tsa.arima.model import ARIMA
from part1 import ROOT, TBL, FIG

T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))
s = raw[T].replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").astype(float)
w = s.iloc[-6000:].reset_index(drop=True)
roll50 = w.rolling(50).mean().shift(1)
naive = w.shift(1)

errs = {k: [] for k in ["mean_train", "roll50", "naive", "ARMA(2,2)", "ARMA(4,4)"]}
truth = []
for a in range(3000, 6000, 600):               # 5 expanding-window folds of 600 test points
    tr, idx = w.iloc[:a], np.arange(a, a + 600)
    truth.append(w.iloc[idx].to_numpy())
    errs["mean_train"].append(np.full(600, tr.mean()))
    errs["roll50"].append(roll50.iloc[idx].to_numpy())
    errs["naive"].append(naive.iloc[idx].to_numpy())
    for order in [(2, 0, 2), (4, 0, 4)]:
        f = ARIMA(tr, order=order).fit()
        errs[f"ARMA({order[0]},{order[2]})"].append(
            f.apply(w.iloc[:a + 600]).get_prediction(start=a).predicted_mean.to_numpy())
y = np.concatenate(truth); rows, E = [], {}
for k, v in errs.items():
    e = y - np.concatenate(v); E[k] = e
    fold = [np.sqrt(np.mean((truth[i] - v[i]) ** 2)) for i in range(5)]
    rows.append({"model": k, "mae": np.abs(e).mean(), "rmse": np.sqrt((e ** 2).mean()), "fold_rmse": np.round(fold, 2).tolist()})
res = pd.DataFrame(rows); print(res.to_string(index=False)); res.to_csv(os.path.join(TBL, "10_rolling_origin.csv"), index=False)

for base in ["mean_train", "roll50", "ARMA(2,2)"]:     # positive gain = ARMA(4,4) better
    d = E[base] ** 2 - E["ARMA(4,4)"] ** 2
    m = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    print(f"ARMA(4,4) vs {base}: mean sq-err gain {d.mean():.3f}, p={m.pvalues[0]:.3g}")

f = ARIMA(w.iloc[:5400], order=(4, 0, 4)).fit()
print("AR root moduli:", np.round(np.abs(f.arroots), 3)); print("MA root moduli:", np.round(np.abs(f.maroots), 3))
fr, P = periodogram(w - w.mean()); P[0] = 0
print("top periods (samples):", np.round(1 / fr[np.argsort(P)[-5:][::-1]], 1))
plt.semilogy(fr[1:], P[1:]); plt.xlabel("cycles/sample"); plt.ylabel("power")
plt.savefig(f"{FIG}/fig6_periodogram.png"); plt.close()
