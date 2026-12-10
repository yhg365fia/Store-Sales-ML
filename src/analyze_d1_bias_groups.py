"""Prediction level of the D1 'both worse' groups (SCHOOL AND OFFICE SUPPLIES, stores 46, 42), saved predictions only.

Per window (F2, F3, BT1, BT3, BT2): sum(pred) / sum(actual) and mean log bias (pred - actual) for
  (1) 0.40963 config (D1 15%), (2) the same without D1, (3) D1 alone, (4) Trial17 alone. Closure days unscored.
School supplies also by date. Test (8/16-31): (1) vs (2) level difference for the same groups.

Run from the project root:  py -u src/analyze_d1_bias_groups.py
"""
import numpy as np
import pandas as pd

from analyze_direct import MIX5, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import D1, WIN, ZP, aligned
from make_submission_dropd_groups import blend

GROUPS = {"SCHOOL": ("family", "SCHOOL AND OFFICE SUPPLIES"), "store 46": ("store_nbr", 46), "store 42": ("store_nbr", 42)}


def main():
    base = baseline()
    rows, daily = [], []
    for tag in MIX5:
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        dd = aligned(D1 / f"{WIN[tag]}_paired_predictions.csv", rkey,
                     ["experiment_pred_log_unclipped", "baseline_pred_log_unclipped", "closed"])
        D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
        f = ZP / f"w20_{'f23' if tag in ('F2', 'F3') else 'bt'}_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv"
        v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
        c = fin + weights(ref)["trial17"] * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                             - np.clip(v["baseline_pred_log_unclipped"], 0, None))
        allr = np.ones(len(c), bool)
        P = {"with D1": blend(c, r714, D, keep, ~allr, zm), "no D1": blend(c, r714, D, keep, allr, zm),
             "D1 alone": D, "Trial17 alone": np.clip(dd["baseline_pred_log_unclipped"], 0, None)}
        y = np.log1p(ref.sales.to_numpy())
        sc = ~dd["closed"].astype(bool)
        for g, (col, val) in GROUPS.items():
            m = sc & ref[col].eq(val).to_numpy()
            for k, p in P.items():
                p = np.clip(p, 0, None)
                rows.append({"group": g, "window": tag, "model": k, "ratio": np.expm1(p[m]).sum() / ref.sales.to_numpy()[m].sum(),
                             "bias": (p[m] - y[m]).mean(), "rmsle": np.sqrt(((p[m] - y[m]) ** 2).mean())})
        m = sc & ref.family.eq("SCHOOL AND OFFICE SUPPLIES").to_numpy()
        dts = pd.to_datetime(ref.date)[m].dt.strftime("%m-%d").to_numpy()
        d = pd.DataFrame({"window": tag, "date": dts, "actual": ref.sales.to_numpy()[m],
                          **{k: np.expm1(np.clip(p, 0, None))[m] for k, p in P.items()}})
        daily.append(d.groupby(["window", "date"]).sum().reset_index())
    r = pd.DataFrame(rows)
    dly = pd.concat(daily)
    out = OUT / "d1_full_config"
    r.to_csv(out / "bias_groups.csv", index=False)
    dly.to_csv(out / "school_daily.csv", index=False)
    pd.set_option("display.width", 250)
    for met in ["ratio", "bias"]:
        print(f"\n[{met}]\n", r.pivot_table(index=["group", "window"], columns="model", values=met, sort=False)
              [["with D1", "no D1", "D1 alone", "Trial17 alone"]].round(3).to_string())
    for tag, x in dly.groupby("window", sort=False):
        print(f"\n[school daily {tag}] ratio to actual")
        t = x.set_index("date")
        print(pd.DataFrame({"actual": t.actual.round(0), **{k: (t[k] / t.actual).round(2) for k in
                                                          ["with D1", "no D1", "D1 alone", "Trial17 alone"]}}).T.to_string())


if __name__ == "__main__":
    main()
