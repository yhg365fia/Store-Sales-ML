"""B3: Zero-sales post-processing window 28 -> 21 / 14 days on Trial17 alone (no training).

Rule (same as Exp 44 Zero28): a store x family whose last N calendar days before the window
were all 0 and which has no promotion in the 16-day window -> all 16 predictions set to 0.
Only N changes. Trial17 predictions = cached fixed-iteration runs (F2/F3 cross, F1 Fold2 iter,
BT inner-holdout iter). Store-closure days (18/25 inside the window) are excluded from scoring.

    py src/analyze_zero_window.py
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results/trial17_fixediter_cache"
FOLDS = {  # name: (start, end, cache file)
    "fold2": ("2017-07-15", "2017-07-30", "fold2_iter7996.npy"),
    "fold3": ("2017-07-31", "2017-08-15", "fold3_iter6839.npy"),
    "fold1": ("2017-06-29", "2017-07-14", "fold1_iter6839.npy"),
    "backtest1": ("2016-07-31", "2016-08-15", "backtest1_iter7358.npy"),
    "backtest3": ("2016-09-01", "2016-09-16", "backtest3_iter6853.npy"),
    "backtest2": ("2016-08-16", "2016-08-31", "backtest2_iter1020.npy"),
}
CLOSURE_RUNS = [(18, "2016-08-15", "2016-12-02"), (24, "2014-04-14", "2014-07-23"), (25, "2016-08-22", "2016-10-26"),
                (12, "2015-03-30", "2015-05-28"), (14, "2014-08-04", "2014-09-10"), (30, "2013-07-08", "2013-07-30")]
WINDOWS = [28, 21, 14]
BASE_N = 28

train = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
                    parse_dates=["date"])


def zero_keys(start, days):
    h = train[(train.date < start) & (train.date >= start - pd.Timedelta(days=days))]
    g = h.groupby(["store_nbr", "family"]).sales.agg(["sum", "size"])
    return g[(g["sum"] == 0) & (g["size"] == days)].index


def score(p, y):
    return float(np.sqrt(np.mean((np.maximum(p, 0) - y) ** 2))) if len(y) else np.nan


out = ROOT / "results/zero_window" / datetime.now().strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
rows = []
for fold, (s, e, f) in FOLDS.items():
    start = pd.Timestamp(s)
    v = train[train.date.between(s, e)].sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    pred = np.load(CACHE / f)
    assert len(pred) == len(v) == 28512
    closed = np.zeros(len(v), bool)
    for st, a, b in CLOSURE_RUNS:
        closed |= (v.store_nbr.eq(st) & v.date.between(a, b)).to_numpy()
    keep = ~closed
    y = np.log1p(v.sales.to_numpy())
    series = pd.MultiIndex.from_frame(v[["store_nbr", "family"]])
    promo = v.groupby(["store_nbr", "family"]).onpromotion.transform("sum").to_numpy() > 0
    preds = {"none": pred}
    masks = {}
    for n in WINDOWS:
        z = np.asarray(series.isin(zero_keys(start, n))) & ~promo
        masks[n] = z
        preds[f"zero{n}"] = np.where(z, 0.0, pred)
    act0 = (v.sales.to_numpy() == 0) & keep
    act110 = (v.sales.to_numpy() >= 1) & (v.sales.to_numpy() <= 10) & keep
    base = preds[f"zero{BASE_N}"]
    for name, p in preds.items():
        n_zero = int(masks[int(name[4:])].sum()) if name != "none" else 0
        r = {"fold": fold, "variant": name, "rows_zeroed": n_zero,
             "rows_zeroed_actual_pos": int((masks[int(name[4:])] & (v.sales.to_numpy() > 0)).sum()) if name != "none" else 0,
             "n_scored": int(keep.sum()), "rmsle": score(p[keep], y[keep]),
             "rmsle_actual0": score(p[act0], y[act0]), "rmsle_actual1_10": score(p[act110], y[act110])}
        r["delta_vs_zero28"] = r["rmsle"] - score(base[keep], y[keep])
        r["delta_actual0"] = r["rmsle_actual0"] - score(base[act0], y[act0])
        r["delta_actual1_10"] = r["rmsle_actual1_10"] - score(base[act110], y[act110])
        rows.append(r)
        print(f"[{fold}] {name:7s} zeroed={n_zero:5d} RMSLE={r['rmsle']:.6f} d={r['delta_vs_zero28']:+.6f} "
              f"| act0 d={r['delta_actual0']:+.6f} | act1-10 d={r['delta_actual1_10']:+.6f}", flush=True)
res = pd.DataFrame(rows)
res.to_csv(out / "zero_window_trial17.csv", index=False)
print(out)
