"""Add closure stores 12·14·24·30 to the C+11 closure-removed component swap (no training).

Baseline (Public 0.41339 build): C+11 with closure-removed components on stores 18·25 + rolling 7·14 45% / 7·28 20%
(closure-removed rolling; F1 uses the original rolling, none closure-removed exists), 4 families excluded, Zero28.
Variable: swap stores = 18·25 + 12·14·24·30. Scoring excludes closure days (store total 0) of the 6 stores.
F2·F3: all 4 components swapped. F1·BT1: Trial17 stays original (no closure-removed Trial17 run).

Run from the project root:  py -u src/analyze_dropclos_stores_c11.py
"""
import numpy as np
import pandas as pd

from analyze_dropclos_errors import windows
from analyze_dropclos_models import KEYS, LOGS

ROLL = {"F2": ("past_sales_fold23/past_rolling_{}_dropclos_early_20261130_162138", "fold2"),
        "F3": ("past_sales_fold23/past_rolling_{}_dropclos_early_20261130_162138", "fold3"),
        "BT1": ("past_sales_backtest/past_rolling_{}_dropclos_bt12_20261130_165553", "backtest1"),
        "F1": ("past_sales_backtest/past_rolling_{}_f1bt3_20261127_{}", "fold1")}
F1_TS = {"7_14": "151009", "7_28": "153426"}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
BASE_STORES, NEW_STORES = [18, 25], [18, 25, 12, 14, 24, 30]
CLOSURE6 = [18, 24, 25, 12, 14, 30]


def rolling(tag, ref):
    key = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
    out = []
    for w in ["7_14", "7_28"]:
        d, fold = ROLL[tag]
        d = d.format(w, F1_TS[w]) if tag == "F1" else d.format(w)
        p = pd.read_csv(LOGS.parent / d / f"{fold}_paired_predictions.csv")
        s = p.set_index(KEYS).experiment_pred_log_unclipped.reindex(key).to_numpy()
        assert np.isfinite(s).all()
        out.append(np.clip(s, 0, None))
    return out


def main():
    acc = {}
    for tag, m, ref, old, new, fin, zm, w, comp in windows():
        a = acc.setdefault(tag, {"ref": ref, "fin": fin, "zm": zm, "d": {}, "models": []})
        cl = (lambda v: v) if m == "tweedie" else (lambda v: np.clip(v, 0, None))
        a["d"][m] = w * (cl(new) - comp)  # closure-removed component minus the one inside the saved C+11
        a["models"].append(m)
    rows = []
    for tag, a in acc.items():
        ref = a["ref"]
        y = np.log1p(ref.sales.to_numpy())
        st = ref.store_nbr.to_numpy()
        keep = ref.family.isin(EXCL).to_numpy()
        r714, r728 = rolling(tag, ref)
        tot = ref.assign(_d=pd.to_datetime(ref.date)).groupby(["_d", "store_nbr"]).sales.transform("sum").to_numpy()
        sc = ~(np.isin(st, CLOSURE6) & (tot == 0))

        def final(stores):
            c11 = a["fin"] + np.where(np.isin(st, stores), sum(a["d"].values()), 0.0)
            mix = 0.35 * c11 + 0.45 * r714 + 0.20 * r728
            return np.where(a["zm"], 0.0, np.where(keep, c11, mix))

        def r(p, mk):
            return float(np.sqrt(np.mean((np.clip(p[mk], 0, None) - y[mk]) ** 2)))

        b, e = final(BASE_STORES), final(NEW_STORES)
        row = {"window": tag, "c11_components_swapped": "+".join(a["models"]),
               "closure_rows_excluded": int((~sc).sum()), "base_all": r(b, sc), "new_all": r(e, sc)}
        row["delta_all"] = row["new_all"] - row["base_all"]
        for s in [12, 14, 24, 30, 18, 25]:
            mk = sc & (st == s)
            row[f"s{s}_base"], row[f"s{s}_delta"] = r(b, mk), r(e, mk) - r(b, mk)
            row[f"s{s}_mean_log_change"] = float((e - b)[mk].mean())
        rows.append(row)
        print(f"[{tag}] {row['base_all']:.6f} -> {row['new_all']:.6f} ({row['delta_all']:+.6f}) | "
              + " ".join(f"s{s} {row[f's{s}_delta']:+.4f}" for s in [12, 14, 24, 30]), flush=True)
    pd.DataFrame(rows).to_csv(LOGS / "dropclos_c11_stores6_summary.csv", index=False)


if __name__ == "__main__":
    main()
