"""Break down per-family / per-store LightGBM backtest results vs Trial17 (no training).

Reads saved backtest paired predictions, adds the Zero Sales 28-day + promo-safe rule
(last 28 days all zero before the window and no promotion in the 16-day window -> predict 0),
and reports overall scores, group contributions and exclusion checks.
"""
import glob
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"family": "per_family_lgbm_backtest", "store": "per_store_lgbm_backtest"}
STARTS = {"backtest1": "2016-07-31", "backtest2": "2016-08-16"}

train = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])


def zero28_keys(start):
    s = pd.Timestamp(start)
    h = train[(train.date < s) & (train.date >= s - pd.Timedelta(days=28))]
    g = h.groupby(["store_nbr", "family"]).sales.agg(["sum", "size"])
    return set(g[(g["sum"] == 0) & (g["size"] == 28)].index)


def rmsle(p, y):
    return float(np.sqrt(np.mean((np.maximum(p, 0) - y) ** 2)))


out = ROOT / "results/group_backtest_breakdown" / datetime.now().strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
overall, contrib = [], []
for exp, folder in RUNS.items():
    d = Path(sorted(glob.glob(str(ROOT / f"results/{folder}/*/")))[-1])
    for bt, start in STARTS.items():
        x = pd.read_csv(d / f"{bt}_paired_predictions.csv")
        y = np.log1p(x.sales.to_numpy())
        b = x.baseline_pred_log_unclipped.to_numpy()
        e = x.experiment_pred_log_unclipped.to_numpy()
        m = 0.5 * b + 0.5 * e
        keys = zero28_keys(start)
        series = pd.MultiIndex.from_frame(x[["store_nbr", "family"]])
        promo = x.groupby(["store_nbr", "family"]).onpromotion.transform("sum").to_numpy() > 0
        z = series.isin(list(keys)) & ~promo
        preds = {"trial17": b, "exp": e, "blend50": m}
        zp = {k: np.where(z, 0.0, v) for k, v in preds.items()}
        zero_share = x.groupby("store_nbr").sales.apply(lambda s: (s == 0).mean())
        closed = zero_share[zero_share >= 0.5].index.tolist()
        keep = ~x.store_nbr.isin(closed).to_numpy()
        row = dict(experiment=exp, backtest=bt, zero28_rows=int(z.sum()), stores_zero_ge50=",".join(map(str, closed)))
        for tag, P in [("raw", preds), ("zero28", zp)]:
            for k, v in P.items():
                row[f"{tag}_{k}"] = rmsle(v, y)
                row[f"{tag}_{k}_excl"] = rmsle(v[keep], y[keep])
        overall.append(row)
        sq = lambda p: (np.maximum(p, 0) - y) ** 2
        n = len(y)
        for col in ["store_nbr", "family"]:
            for tag, P in [("raw", preds), ("zero28", zp)]:
                dsq = pd.Series(sq(P["exp"]) - sq(P["trial17"])).groupby(x[col]).sum() / n
                dsq50 = pd.Series(sq(P["blend50"]) - sq(P["trial17"])).groupby(x[col]).sum() / n
                for g in dsq.index:
                    s = x[col] == g
                    contrib.append(dict(experiment=exp, backtest=bt, baseline=tag, group_type=col, group=g,
                                        mse_contrib_exp=dsq[g], mse_contrib_blend50=dsq50[g],
                                        trial17=rmsle(P["trial17"][s], y[s]), exp=rmsle(P["exp"][s], y[s]),
                                        zero_share=float((x.sales[s] == 0).mean())))
ov = pd.DataFrame(overall)
ct = pd.DataFrame(contrib)
ov.to_csv(out / "overall.csv", index=False, encoding="utf-8-sig")
ct.to_csv(out / "group_contributions.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(ov.round(6).T.to_string())
for exp in RUNS:
    for bt in STARTS:
        for col in ["store_nbr", "family"]:
            s = ct[(ct.experiment == exp) & (ct.backtest == bt) & (ct.baseline == "zero28") & (ct.group_type == col)]
            s = s.sort_values("mse_contrib_exp")
            tot = s.mse_contrib_exp.sum()
            print(f"\n== {exp} {bt} {col} (zero28 baseline) total dMSE {tot:+.6f}")
            print(pd.concat([s.head(4), s.tail(4)])[["group", "mse_contrib_exp", "mse_contrib_blend50", "trial17", "exp", "zero_share"]].round(4).to_string(index=False))
print(out)
