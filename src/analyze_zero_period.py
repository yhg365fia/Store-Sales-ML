"""Summarise B1/B2/A1/A2 Trial17-alone runs (results/zero_period_t17) vs Trial17 (no training).

Both sides get the same Zero28 + promo-safe post-processing; store-closure days inside the window
(18/25 in 2016 backtests) are excluded from scoring. Also reports the actual-0 and actual 1~10 rows.

    py src/analyze_zero_period.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/zero_period_t17"
CLOSURE_RUNS = [(18, "2016-08-15", "2016-12-02"), (25, "2016-08-22", "2016-10-26")]
CLOSURE6 = [18, 24, 25, 12, 14, 30]
PREOPEN = [36, 53, 20, 29, 21, 42, 22, 52]
ORDER = ["fold2", "fold3", "backtest1", "backtest3", "backtest2", "fold1"]
train = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])


def zero28(x):
    s = pd.Timestamp(x.date.min())
    h = train[(train.date < s) & (train.date >= s - pd.Timedelta(days=28))]
    g = h.groupby(["store_nbr", "family"]).sales.agg(["sum", "size"])
    keys = g[(g["sum"] == 0) & (g["size"] == 28)].index
    promo = x.groupby(["store_nbr", "family"]).onpromotion.transform("sum").to_numpy() > 0
    return np.asarray(pd.MultiIndex.from_frame(x[["store_nbr", "family"]]).isin(keys)) & ~promo


def rmsle(p, y):
    return float(np.sqrt(np.mean((np.maximum(p, 0) - y) ** 2))) if len(y) else np.nan


rows = []
for d in sorted(glob.glob(str(RUNS / "*"))):
    name = Path(d).name.rsplit("_", 3)[0]
    for f in glob.glob(d + "/*_paired_predictions.csv"):
        fold = Path(f).name.replace("_paired_predictions.csv", "")
        x = pd.read_csv(f, parse_dates=["date"])
        keep = np.ones(len(x), bool)
        for st, a, b in CLOSURE_RUNS:
            keep &= ~(x.store_nbr.eq(st) & x.date.between(a, b)).to_numpy()
        z = zero28(x)
        y = np.log1p(x.sales.to_numpy())
        b = np.where(z, 0.0, x.baseline_pred_log_unclipped.to_numpy())
        e = np.where(z, 0.0, x.experiment_pred_log_unclipped.to_numpy())
        s = x.sales.to_numpy()
        r = {"setting": name, "fold": fold, "n_scored": int(keep.sum())}
        for tag, m in [("all", keep), ("act0", keep & (s == 0)), ("act1_10", keep & (s >= 1) & (s <= 10))]:
            r[f"base_{tag}"] = rmsle(b[m], y[m])
            r[f"exp_{tag}"] = rmsle(e[m], y[m])
            r[f"delta_{tag}"] = r[f"exp_{tag}"] - r[f"base_{tag}"]
        # share of each subset's squared-error change in the overall MSE change
        sq = lambda p: (np.maximum(p, 0) - y) ** 2
        dmse = sq(e) - sq(b)
        r["dmse_share_act0"] = dmse[keep & (s == 0)].sum() / dmse[keep].sum()
        r["dmse_share_act1_10"] = dmse[keep & (s >= 1) & (s <= 10)].sum() / dmse[keep].sum()
        pre = x.store_nbr.isin(PREOPEN).to_numpy()
        r["dmse_share_preopen8"] = dmse[keep & pre].sum() / dmse[keep].sum()
        r["delta_excl_preopen8"] = rmsle(e[keep & ~pre], y[keep & ~pre]) - rmsle(b[keep & ~pre], y[keep & ~pre])
        st = pd.Series(dmse[keep], index=x.store_nbr[keep]).groupby(level=0).sum() / keep.sum()
        r["top_stores"] = " ".join(f"{k}:{v:+.5f}" for k, v in st.sort_values().head(4).items())
        r["worst_stores"] = " ".join(f"{k}:{v:+.5f}" for k, v in st.sort_values().tail(3).items())
        c6 = x.store_nbr.isin(CLOSURE6).to_numpy()
        r["delta_excl_closure6"] = rmsle(e[keep & ~c6], y[keep & ~c6]) - rmsle(b[keep & ~c6], y[keep & ~c6])
        r["delta_excl_store14"] = rmsle(e[keep & (x.store_nbr != 14).to_numpy()], y[keep & (x.store_nbr != 14).to_numpy()])             - rmsle(b[keep & (x.store_nbr != 14).to_numpy()], y[keep & (x.store_nbr != 14).to_numpy()])
        rows.append(r)
res = pd.DataFrame(rows)
res["fold"] = pd.Categorical(res.fold, ORDER, ordered=True)
res = res.sort_values(["setting", "fold"])
res.to_csv(RUNS / "summary_vs_trial17_zero28.csv", index=False)
pd.set_option("display.width", 200)
print(res[["setting", "fold", "base_all", "exp_all", "delta_all", "delta_act0", "delta_act1_10"]].round(6).to_string(index=False))
print(res[["setting", "fold", "dmse_share_preopen8", "delta_excl_preopen8", "top_stores", "worst_stores"]].to_string(index=False))
for v in ["delta_all", "delta_excl_closure6", "delta_excl_store14"]:
    print(v); print(res.pivot(index="setting", columns="fold", values=v).round(6).to_string())
