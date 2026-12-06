import os, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import het_arch
from sklearn.metrics import mean_absolute_error
from part1 import ROOT, TBL, rmse

T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))
s = raw[T].replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").astype(float)

# 1. Drift across the full trace; train/test shift in the tail window
print(s.groupby(np.arange(len(s)) // 10000).agg(["mean", "std"]).round(2))
print("deadline_miss values:", raw["deadline_miss"].value_counts().to_dict())
w = s.iloc[-4000:].reset_index(drop=True); sp = int(len(w) * 0.8); tr, te = w.iloc[:sp], w.iloc[sp:]
print("train mean/std %.2f/%.2f | test mean/std %.2f/%.2f" % (tr.mean(), tr.std(), te.mean(), te.std()))

# 2. Out-of-sample one-step comparison, including the AIC/BIC winner
out = []
for order in [(1, 0, 1), (2, 0, 2), (4, 0, 4)]:
    f = ARIMA(tr, order=order).fit()
    p = f.apply(w).get_prediction(start=sp).predicted_mean
    out.append({"order": order, "mae": mean_absolute_error(te, p), "rmse": rmse(te, p),
                "arch_lm_p": het_arch(f.resid, nlags=10)[1]})
res = pd.DataFrame(out); print(res); res.to_csv(os.path.join(TBL, "09_oos_orders.csv"), index=False)

# 3. Regimes: moving-block bootstrap (respects autocorrelation)
rng = np.random.default_rng(0)
ld = lambda n: pd.read_csv(os.path.join(ROOT, "ab_energy", n + ".csv"))[T].dropna().to_numpy()
def mbb(x, L=50):
    nb = int(np.ceil(len(x) / L)); st = rng.integers(0, len(x) - L + 1, nb)
    return np.concatenate([x[i:i + L] for i in st])[:len(x)]
fns = {"mean": np.mean, "median": np.median, "p99": lambda v: np.percentile(v, 99)}
for a, b in [("mn_p1_g1122", "mn_p10_g1122"), ("mn_p1_g918", "mn_p10_g918"), ("mn_p10_g1122", "mn_p10_g918")]:
    A, B = ld(a), ld(b)
    for nm, fn in fns.items():
        dd = [fn(mbb(A)) - fn(mbb(B)) for _ in range(2000)]
        print(f"{a} - {b} | {nm}: obs {fn(A) - fn(B):.2f}, 95% CI ({np.percentile(dd, 2.5):.2f}, {np.percentile(dd, 97.5):.2f})")
