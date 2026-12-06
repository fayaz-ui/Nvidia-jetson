import os, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from part1 import TBL, FIG
a = pd.read_csv(os.path.join(TBL, "12_seasonal.csv"))[["model", "mae", "rmse"]]
b = pd.read_csv(os.path.join(TBL, "10_rolling_origin.csv"))[["model", "mae", "rmse"]]
c = pd.read_csv(os.path.join(TBL, "11_lag_models.csv"))[["model", "mae", "rmse"]]
df = pd.concat([a, b[b.model.isin(["naive", "roll50", "ARMA(2,2)"])], c]).drop_duplicates("model").sort_values("rmse")
base = df.loc[df.model == "mean_train", "rmse"].iloc[0]
df["rmse_gain_vs_mean_%"] = 100 * (1 - df.rmse / base)
df.round(3).to_csv(os.path.join(TBL, "13_final_comparison.csv"), index=False); print(df.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(df.model[::-1], df.rmse[::-1])
ax.axvline(base, ls="--", c="k", lw=1, label="train-mean baseline"); ax.set_xlabel("One-step RMSE (us), 5 rolling-origin folds"); ax.legend()
plt.tight_layout(); plt.savefig(f"{FIG}/fig7_model_comparison.png"); plt.close()
