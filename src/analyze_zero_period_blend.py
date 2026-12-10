"""B1/B2/A1/A2 Trial17-alone runs blended into the 0.41339 composition (no training).

Baseline (0.41339 = 12/06 best): C+11 with closure-removed components on stores 18·25 (F2/F3/BT1; BT2/BT3 as
saved) + closure-removed rolling 7·14 45% / 7·28 20% (4 families excluded) -> Zero28.
One setting at a time, shares 5/10/15/20/30%:
  slot  = inside C+11, Trial17 slot: c11 + w_T17 * a * (setting - its own-run Trial17)   (log, clipped)
          (the setting's change vs the same-run Trial17 is mixed in, so Trial17-version differences between the
           saved C+11 and the retrained runs do not enter)
  whole = (1 - a) * final + a * setting, before Zero28
Plus: Zero28 replaced by Zero21 / Zero14 on the baseline.
Scoring excludes 18·25 closure days; also reported with the 6 closure stores removed. F1 has no closure-removed
rolling -> not used (5 windows: F2 F3 BT1 BT3 BT2).

    py -u src/analyze_zero_period_blend.py
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dropclos_errors import windows
from analyze_dropclos_models import KEYS, LOGS, weights

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/zero_period_t17"
TAGS = {"F2": "fold2", "F3": "fold3", "BT1": "backtest1", "BT3": "backtest3", "BT2": "backtest2"}
ROLL = {"F2": "past_sales_fold23/past_rolling_{}_dropclos_early_20261130_162138",
        "F3": "past_sales_fold23/past_rolling_{}_dropclos_early_20261130_162138",
        "BT1": "past_sales_backtest/past_rolling_{}_dropclos_bt12_20261130_165553",
        "BT2": "past_sales_backtest/past_rolling_{}_dropclos_bt12_20261130_165553",
        "BT3": "past_sales_backtest/past_rolling_{}_dropclos_bt3_20261130_165553"}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
CLOSURE6 = [18, 24, 25, 12, 14, 30]
SHARES = [0.05, 0.10, 0.15, 0.20, 0.30]
train = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])


def zero_mask(ref, days):
    s = pd.Timestamp(ref.date.min())
    h = train[(train.date < s) & (train.date >= s - pd.Timedelta(days=days))]
    g = h.groupby(["store_nbr", "family"]).sales.agg(["sum", "size"])
    keys = g[(g["sum"] == 0) & (g["size"] == days)].index
    promo = ref.groupby(["store_nbr", "family"]).onpromotion.transform("sum").to_numpy() > 0
    return np.asarray(pd.MultiIndex.from_frame(ref[["store_nbr", "family"]]).isin(keys)) & ~promo


def c11_by_window():
    cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
    out = {t: cache[f"{t}_fin"].copy() for t in TAGS}
    for tag, m, ref, old, new, fin, zm, w, comp in windows():  # 18·25 closure-removed components (F2/F3/BT1)
        if tag in out:
            s = ref.store_nbr.isin([18, 25]).to_numpy()
            cl = (lambda v: v) if m == "tweedie" else (lambda v: np.clip(v, 0, None))
            out[tag] = out[tag] + np.where(s, w * (cl(new) - comp), 0.0)
    return out, cache


def main():
    c11, cache = c11_by_window()
    runs = {}
    for d in sorted(glob.glob(str(RUNS / "*_2026*"))):
        name = Path(d).name.rsplit("_", 3)[0]
        for f in glob.glob(d + "/*_paired_predictions.csv"):
            runs.setdefault(name, {})[Path(f).name.replace("_paired_predictions.csv", "")] = f
    rows = []
    for tag, fold in TAGS.items():
        ref = pd.read_csv(runs["preopen"][fold], parse_dates=["date"])  # row order = paired order
        y = np.log1p(ref.sales.to_numpy())
        assert np.allclose(y, cache[f"{tag}_y"]), f"{tag} row order"
        key = pd.MultiIndex.from_frame(ref[KEYS].assign(date=ref.date.dt.strftime("%Y-%m-%d")))
        r = []
        for w in ["7_14", "7_28"]:
            p = pd.read_csv(ROOT / "results" / ROLL[tag].format(w) / f"{fold}_paired_predictions.csv")
            r.append(np.clip(p.set_index(KEYS).experiment_pred_log_unclipped.reindex(key).to_numpy(), 0, None))
        assert np.isfinite(r[0]).all() and np.isfinite(r[1]).all()
        excl = ref.family.isin(EXCL).to_numpy()
        tot = ref.groupby(["date", "store_nbr"]).sales.transform("sum").to_numpy()
        sc = ~(ref.store_nbr.isin([18, 25]).to_numpy() & (tot == 0))
        sc6 = sc & ~ref.store_nbr.isin(CLOSURE6).to_numpy()
        zm = {n: zero_mask(ref, n) for n in (28, 21, 14)}
        assert (zm[28] == cache[f"{tag}_zm"]).all(), f"{tag} Zero28 mask differs from cache"
        w17 = weights(ref)["trial17"]

        def mix(c):
            return np.where(excl, c, 0.35 * c + 0.45 * r[0] + 0.20 * r[1])

        def score(p, m):
            return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))

        base = mix(c11[tag])
        b28 = np.where(zm[28], 0.0, base)
        b_all, b_6 = score(b28, sc), score(b28, sc6)
        print(f"[{tag}] 0.41339 composition RMSLE {b_all:.6f} (6 closure stores out {b_6:.6f})", flush=True)
        for n in (21, 14):
            p = np.where(zm[n], 0.0, base)
            rows.append(dict(setting=f"zero{n}", mode="post", share=np.nan, window=tag,
                             delta=score(p, sc) - b_all, delta_excl6=score(p, sc6) - b_6))
        for name, files in runs.items():
            if fold not in files:
                continue
            x = pd.read_csv(files[fold])
            assert (x.sales.to_numpy() == ref.sales.to_numpy()).all()
            e = np.clip(x.experiment_pred_log_unclipped.to_numpy(), 0, None)
            t = np.clip(x.baseline_pred_log_unclipped.to_numpy(), 0, None)
            for a in SHARES:
                for mode, p in [("slot", mix(c11[tag] + w17 * a * (e - t))), ("whole", (1 - a) * base + a * e)]:
                    p = np.where(zm[28], 0.0, p)
                    rows.append(dict(setting=name, mode=mode, share=a, window=tag,
                                     delta=score(p, sc) - b_all, delta_excl6=score(p, sc6) - b_6))
    g = pd.DataFrame(rows)
    g.to_csv(RUNS / "blend_into_041339_grid.csv", index=False)
    piv = g.pivot_table(index=["setting", "mode", "share"], columns="window", values=["delta", "delta_excl6"],
                        dropna=False)
    best = []
    for (s, m), sub in g.groupby(["setting", "mode"], dropna=False):
        pv = sub.pivot_table(index="share", columns="window", values=["delta", "delta_excl6"], dropna=False) \
            if m != "post" else None
        if m == "post":
            d = sub.set_index("window")
            best.append(dict(setting=s, mode=m, share=np.nan, F2=d.delta.get("F2"), F3=d.delta.get("F3"),
                             mean5=d.delta.mean(), mean5_excl6=d.delta_excl6.mean(), n_windows=len(d)))
            continue
        mean = pv["delta"].mean(axis=1)
        a = mean.idxmin()
        best.append(dict(setting=s, mode=m, share=a, F2=pv["delta"].loc[a].get("F2"), F3=pv["delta"].loc[a].get("F3"),
                         mean5=mean.loc[a], mean5_excl6=pv["delta_excl6"].loc[a].mean(),
                         n_windows=int(pv["delta"].loc[a].notna().sum())))
    best = pd.DataFrame(best)
    best.to_csv(RUNS / "blend_into_041339_best.csv", index=False)
    pd.set_option("display.width", 200)
    print(best.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
