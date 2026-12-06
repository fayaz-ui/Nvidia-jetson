import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error
from part1 import FIG, TBL, ROOT, rmse, clean_df

T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))

# ---- A. Leakage check (answers the R^2 = 1.0 question) ----
print("COLUMNS:", raw.columns.tolist())
print(raw.select_dtypes(include=[np.number]).corr()[T].sort_values())
if {"response_us", "compute_us"} <= set(raw.columns):
    print("response - compute - jitter:\n", (raw["response_us"] - raw["compute_us"] - raw[T]).describe())

# ---- B. Fair ARIMA evaluation (one-step-ahead) ----
s = clean_df(raw, [T])[0][T].astype(float)
s_fit = s.iloc[-4000:].reset_index(drop=True)
sp = int(len(s_fit) * 0.8); tr, te = s_fit.iloc[:sp], s_fit.iloc[sp:]
fit = ARIMA(tr, order=(2, 0, 2)).fit()
pred = fit.apply(s_fit).get_prediction(start=sp).predicted_mean   # one-step-ahead on test
naive = pd.Series(np.concatenate([[tr.iloc[-1]], te.iloc[:-1].to_numpy()]), index=te.index)
meanb = pd.Series(tr.mean(), index=te.index)
rows = [{"model": n, "mae": mean_absolute_error(te, p), "rmse": rmse(te, p)}
        for n, p in [("Mean(train)", meanb), ("Naive", naive), ("ARIMA(2,0,2) 1-step", pred)]]
res = pd.DataFrame(rows); res.to_csv(os.path.join(TBL, "07_fair_comparison.csv"), index=False); print(res)

# ---- C. Diagnostics ----
print(acorr_ljungbox(fit.resid, lags=[10, 20], return_df=True))
print("KPSS (null = stationary):", kpss(s_fit, regression="c", nlags="auto")[:2])

# ---- D. Figures ----
s_fit.plot(lw=.5); s_fit.rolling(100).mean().plot()
plt.title("Release jitter (last 4000 samples) with 100-pt rolling mean"); plt.xlabel("Sample"); plt.ylabel("us")
plt.savefig(f"{FIG}/fig1_timeseries.png"); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
plot_acf(s_fit, ax=ax[0], lags=40); plot_pacf(s_fit, ax=ax[1], lags=40)
plt.savefig(f"{FIG}/fig2_acf_pacf.png"); plt.close()

plt.plot(te.values[:200], label="actual"); plt.plot(pred.values[:200], label="ARIMA 1-step")
plt.plot(naive.values[:200], label="naive", alpha=.5); plt.legend(); plt.xlabel("Test sample"); plt.ylabel("us")
plt.savefig(f"{FIG}/fig3_forecast.png"); plt.close()

fit.plot_diagnostics(figsize=(10, 6)); plt.savefig(f"{FIG}/fig4_resid_diag.png"); plt.close()

names = ["mn_p10_g1122", "mn_p10_g918", "mn_p1_g1122", "mn_p1_g918"]
data = [pd.read_csv(os.path.join(ROOT, "ab_energy", n + ".csv"))[T].dropna() for n in names]
plt.boxplot(data, labels=names); plt.ylabel("release_jitter_us")
plt.savefig(f"{FIG}/fig5_regimes.png"); plt.close()
print("Figures saved to", FIG)
