"""Where the best-Public blend (0.41381) error concentrates on Fold2·3, no training.

Axes: store x family, date / weekday, actual sales level, zero-sales rows, promotion.
Each table: rows, RMSLE, share of total squared error, mean residual, under-prediction share of squared error.
Residual = clip(pred, 0) - log1p(sales) (<0 under-prediction).

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_best_public_detail.py
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "per_group_logs"
ROLL = {0.45: "past_rolling_7_14_dropclos", 0.20: "past_rolling_7_28_dropclos"}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
BINS = [-0.5, 0.5, 10, 100, 1000, np.inf]
LABELS = ["0", "1~10", "10~100", "100~1000", "1000+"]

dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
out = ROOT / "results" / "best_public_error_rank" / ("detail_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)


def summarize(df, by):
    g = df.groupby(by, observed=True)
    t = pd.DataFrame({"rows": g.size(), "rmsle": np.sqrt(g.sq.mean()), "sq_share": g.sq.sum() / df.sq.sum(),
                      "mean_res": g.res.mean(), "under_sq_share": g.sq_under.sum() / g.sq.sum(),
                      "zero_share": g.zero.mean(), "promo_share": g.promo.mean()})
    return t


frames = []
for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    ref, roll = None, 0.0
    for w, n in ROLL.items():
        d = pd.read_csv(ROOT / dirs[n] / f"{fold}_paired_predictions.csv", parse_dates=["date"])
        ref = d if ref is None else ref
        roll = roll + w * d.experiment_pred_log_unclipped.to_numpy()
    assert np.allclose(np.log1p(ref.sales.to_numpy()), y), "row order differs"
    best = np.where(ref.family.isin(EXCL).to_numpy(), fin, (1 - sum(ROLL)) * fin + roll)
    p = np.clip(np.where(zm, 0.0, best), 0, None)
    df = ref[["date", "store_nbr", "family", "sales", "onpromotion"]].copy()
    df["fold"], df["pred_log"], df["zero28"] = tag, p, zm
    df["res"] = p - y
    df["sq"] = df.res ** 2
    df["sq_under"] = np.where(df.res < 0, df.sq, 0.0)
    df["zero"] = df.sales.eq(0)
    df["promo"] = df.onpromotion.gt(0)
    df["dow"] = df.date.dt.day_name().str[:3]
    df["level"] = pd.cut(df.sales, BINS, labels=LABELS)
    df["pred_level"] = pd.cut(np.expm1(p), BINS, labels=LABELS)
    frames.append(df)

allx = pd.concat(frames, ignore_index=True)
res = {}
for tag, df in allx.groupby("fold"):
    print(f"\n######## {tag}: RMSLE {np.sqrt(df.sq.mean()):.6f}")
    sf = summarize(df, ["store_nbr", "family"]).sort_values("sq_share", ascending=False)
    res[(tag, "store_family")] = sf
    print("== store x family top 20 by squared-error share ==")
    print(sf.head(20).round(3).to_string())
    for name, by in [("date", "date"), ("dow", "dow"), ("level", "level"), ("pred_level", "pred_level"),
                     ("zero_promo", ["zero", "promo"]), ("zero28", "zero28")]:
        t = summarize(df, by)
        res[(tag, name)] = t
        print(f"== {name} ==")
        print(t.round(3).to_string())
    # zero-sales rows: what was predicted
    z = df[df.zero]
    print(f"zero-sales rows {len(z)} | pred sales==0 {np.mean(z.pred_log == 0):.3f} | "
          f"pred sales<1 {np.mean(np.expm1(z.pred_log) < 1):.3f} | pred sales>=5 {np.mean(np.expm1(z.pred_log) >= 5):.3f}")
    for s in [19, 26, 22, 14, 34]:
        t = summarize(df[df.store_nbr == s], "family").sort_values("sq_share", ascending=False).head(3)
        res[(tag, f"store{s}_family")] = t
    for f in ["GROCERY II", "LINGERIE", "SCHOOL AND OFFICE SUPPLIES", "CELEBRATION", "HARDWARE"]:
        sub = df[df.family == f]
        res[(tag, f"{f}_date")] = summarize(sub, "date")
        res[(tag, f"{f}_store")] = summarize(sub, "store_nbr").sort_values("sq_share", ascending=False).head(5)

for (tag, name), t in res.items():
    t.to_csv(out / f"{tag}_{name.replace(' ', '_').replace('/', '_')}.csv", encoding="utf-8-sig")
print("\nfocus tables (top 3 families of focus stores, top 5 stores / by-date of focus families) saved too")
print(f"saved -> {out}")
