import os, numpy as np, pandas as pd
from part1 import ROOT
T = "release_jitter_us"
raw = pd.read_csv(os.path.join(ROOT, "campaign_g2/partB/emc2133_adv0_mobilenet.csv"))
w = raw[T].replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both").iloc[-6000:].reset_index(drop=True)
ev = np.where(w > w.quantile(0.975))[0]; g = np.diff(ev)
print("events:", len(ev)); print("gap counts:", pd.Series(g).value_counts().head(10).to_dict())
print("share of gaps divisible by 5: %.3f (chance about 0.2)" % (g % 5 == 0).mean())
for b in range(6):
    i = np.arange(b * 1000, (b + 1) * 1000)
    print(b, w.iloc[i].groupby(i % 10).mean().round(1).tolist())
