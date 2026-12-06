import glob, os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.expanduser("~/CS531_Edge_AI_DS")
FIG_DIR = os.path.join(BASE_DIR, "full_results/figures")
TBL_DIR = os.path.join(BASE_DIR, "full_results/tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TBL_DIR, exist_ok=True)

preferred_root = os.path.join(BASE_DIR, "dataset/original/jetson-latency-lab/results")
RESULTS_ROOT = preferred_root if os.path.isdir(preferred_root) else os.path.abspath(
    glob.glob(os.path.expanduser("**/dataset/original/jetson-latency-lab/results"), recursive=True)[0]
)
print("Using RESULTS_ROOT:", RESULTS_ROOT)
plt.rcParams.update({"figure.dpi": 220, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

rmse = lambda y_t, y_p: float(np.sqrt(mean_squared_error(y_t, y_p)))
def mape_safe(y_t, y_p):
    y_t, y_p = np.asarray(y_t, float), np.asarray(y_p, float)
    m = np.abs(y_t) > 1e-8
    return float(np.mean(np.abs((y_t[m] - y_p[m]) / y_t[m])) * 100.0) if np.any(m) else np.nan

def pick_target_and_features(df):
    cols = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() not in {"index", "unnamed: 0", "id", "step", "iter", "iteration"}]
    if len(cols) < 2:
        cols = list(df.select_dtypes(include=[np.number]).columns)
    target = next((c for c in cols if any(k in c.lower() for k in ["lat", "ms", "dur", "power", "mw", "watt", "temp"])), cols[0])
    return target, [c for c in cols if c != target]

def clean_numeric_df(df, cols):
    sub = df[cols].copy()
    raw_na = int(sub.isna().sum().sum())
    sub = sub.replace([np.inf, -np.inf], np.nan).interpolate(method="linear", limit_direction="both").ffill().bfill()
    valid = [c for c in sub.columns if not sub[c].isna().all()]
    return sub[valid], raw_na

def try_merge_power(path, df):
    if path.endswith(".power.csv"):
        return df, False
    pp = path[:-4] + ".power.csv"
    if os.path.exists(pp):
        try:
            p_num = pd.read_csv(pp).select_dtypes(include=[np.number])
            if len(p_num) > 0:
                if len(p_num) != len(df):
                    ox, nx = np.linspace(0, 1, len(p_num)), np.linspace(0, 1, len(df))
                    al = pd.DataFrame({f"pwr_{c}": np.interp(nx, ox, pd.to_numeric(p_num[c], errors="coerce").interpolate().ffill().bfill().to_numpy(float)) for c in p_num.columns if p_num[c].notna().any()}, index=df.index)
                else:
                    al = p_num.add_prefix("pwr_")
                return pd.concat([df.reset_index(drop=True), al.reset_index(drop=True)], axis=1), True
        except Exception:
            pass
    return df, False
