"""Stores 18·25: rolling share on top of C+11 with closure-removed components (no training).

Baseline: C+11 whose 18·25 rows use the closure-removed components (Exp 62) + rolling 7·14 45% / 7·28 20%
(closure-removed rolling, Exp 61) on all rows, 4 families excluded, Zero28 last.
Variable: the rolling 7·14 / 7·28 shares on stores 18·25 rows only (5% grid, total <= 100%).
Scoring excludes the 18·25 actual closure days (store total sales 0). F1 has no closure-removed rolling.
BT2: no closure-removed C+11 components exist -> C+11 unchanged there (only store 25, 08-16~21, is scored).
BT3: every 18·25 day is a closure day -> nothing scored on 18·25.

Run from the project root:  py -u src/analyze_dropclos_s1825_rolling.py
"""
import numpy as np
import pandas as pd

from analyze_dropclos_errors import windows
from analyze_dropclos_models import KEYS, LOGS

ROLL = {"F2": ("past_sales_fold23/past_rolling_{}_dropclos_early_20261130_162138", "fold2"),
        "F3": ("past_sales_fold23/past_rolling_{}_dropclos_early_20261130_162138", "fold3"),
        "BT1": ("past_sales_backtest/past_rolling_{}_dropclos_bt12_20261130_165553", "backtest1"),
        "BT2": ("past_sales_backtest/past_rolling_{}_dropclos_bt12_20261130_165553", "backtest2")}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
STORES = [18, 25]
BASE = (0.45, 0.20)


def rolling(tag, ref):
    out = []
    key = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
    for w in ["7_14", "7_28"]:
        d, fold = ROLL[tag]
        p = pd.read_csv(LOGS.parent / d.format(w) / f"{fold}_paired_predictions.csv")
        s = p.set_index(KEYS).experiment_pred_log_unclipped.reindex(key).to_numpy()
        assert np.isfinite(s).all()
        out.append(np.clip(s, 0, None))
    return out


def build_acc():
    """Per window: reference frame, C+11 log prediction (18·25 closure-removed components), Zero28 mask."""
    acc = {}
    for tag, m, ref, old, new, fin, zm, w, comp in windows():
        a = acc.setdefault(tag, {"ref": ref, "fin": fin.copy(), "zm": zm, "models": []})
        s = ref.store_nbr.isin(STORES).to_numpy()
        cl = (lambda v: v) if m == "tweedie" else (lambda v: np.clip(v, 0, None))
        a["fin"] = a["fin"] + np.where(s, w * (cl(new) - comp), 0.0)  # 18·25 rows: closure-removed component
        a["models"].append(m)
    # BT2: C+11 unchanged (cache)
    cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
    bt2 = pd.read_csv(LOGS.parent / ROLL["BT2"][0].format("7_14") / "backtest2_paired_predictions.csv",
                      parse_dates=["date"])
    assert np.allclose(np.log1p(bt2.sales), cache["BT2_y"])
    acc["BT2"] = {"ref": bt2, "fin": cache["BT2_fin"], "zm": cache["BT2_zm"], "models": ["none (C+11 as saved)"]}
    return acc


def main():
    acc = build_acc()
    grid = [(a / 100, b / 100) for a in range(0, 101, 5) for b in range(0, 101 - a, 5)]
    rows = []
    for tag, a in acc.items():
        if tag not in ROLL:
            continue
        ref = a["ref"]
        y = np.log1p(ref.sales.to_numpy())
        r714, r728 = rolling(tag, ref)
        s = ref.store_nbr.isin(STORES).to_numpy()
        keep = ref.family.isin(EXCL).to_numpy()
        tot = ref.assign(_d=pd.to_datetime(ref.date)).groupby(["_d", "store_nbr"]).sales.transform("sum").to_numpy()
        closed = s & (tot == 0)
        sc = ~closed
        c11 = a["fin"]

        def final(sh):
            a714 = np.where(s, sh[0], BASE[0])
            a728 = np.where(s, sh[1], BASE[1])
            mix = (1 - a714 - a728) * c11 + a714 * r714 + a728 * r728
            return np.where(a["zm"], 0.0, np.where(keep, c11, mix))

        def r(p, mk):
            return np.sqrt(np.mean((np.clip(p[mk], 0, None) - y[mk]) ** 2))

        b = final(BASE)
        base_all, base_s = r(b, sc), r(b, s & sc)
        for sh in grid:
            p = final(sh)
            rows.append({"window": tag, "c11_swapped": "+".join(a["models"]), "r7_14": sh[0], "r7_28": sh[1],
                         "total": sh[0] + sh[1], "rmsle_all": r(p, sc), "delta_all": r(p, sc) - base_all,
                         "rmsle_1825": r(p, s & sc), "delta_1825": r(p, s & sc) - base_s,
                         "rows_1825_scored": int((s & sc).sum()), "closure_rows_excluded": int(closed.sum())})
        print(f"[{tag}] base all {base_all:.6f} | 18·25 {base_s:.6f} | 18·25 scored rows {int((s & sc).sum())} "
              f"| closure rows excluded {int(closed.sum())}", flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(LOGS / "dropclos_s1825_rolling_grid.csv", index=False)
    piv = g.pivot_table(index=["r7_14", "r7_28"], columns="window", values="delta_all")
    piv["mean_F2F3BT1"] = piv[["F2", "F3", "BT1"]].mean(axis=1)
    print(piv.sort_values("mean_F2F3BT1").head(10).round(6).to_string())
    for tag in ["F2", "F3", "BT1", "BT2"]:
        x = g[g.window == tag].nsmallest(1, "delta_all").iloc[0]
        print(f"[{tag}] best {x.r7_14:.2f}/{x.r7_28:.2f} delta_all {x.delta_all:+.6f} delta_1825 {x.delta_1825:+.6f}")
    for sh in [(0, 0), (0.10, 0.10), (0.25, 0.10), (0.45, 0.20), (0.60, 0.25), (0.70, 0.30)]:
        x = g[(g.r7_14.round(2) == sh[0]) & (g.r7_28.round(2) == sh[1])].set_index("window")
        print(sh, {k: (round(v.delta_all, 6), round(v.rmsle_1825, 4)) for k, v in x.iterrows()})


if __name__ == "__main__":
    main()
