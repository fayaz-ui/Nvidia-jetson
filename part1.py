import glob, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE = os.path.expanduser("~/CS531_Edge_AI_DS")
FIG = os.path.join(BASE, "full_results/figures")
TBL = os.path.join(BASE, "full_results/tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TBL, exist_ok=True)
ROOT = os.path.join(BASE, "dataset/original/jetson-latency-lab/results")
plt.rcParams.update({"figure.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
rmse = lambda yt, yp: float(np.sqrt(mean_squared_error(yt, yp)))

def pick_cols(df):
    skip = {"index", "unnamed: 0", "id", "step", "iter", "iteration", "cycle"}
    cols = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() not in skip]
    if len(cols) < 2:
        cols = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() not in {"index", "unnamed: 0"}]
    keys = ["lat", "ms", "dur", "power", "mw", "watt", "temp", "gpu", "cpu", "mem", "freq", "util"]
    t = next((c for c in cols if any(k in c.lower() for k in keys)), cols[0] if cols else "cycle")
    return t, [c for c in cols if c != t]

def clean_df(df, cols):
    sub = df[cols].replace([np.inf, -np.inf], np.nan)
    na = int(sub.isna().sum().sum())
    sub = sub.interpolate(limit_direction="both").ffill().bfill()
    return sub[[c for c in sub.columns if not sub[c].isna().all()]], na
