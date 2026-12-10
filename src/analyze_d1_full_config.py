"""Where does D1 help or hurt inside the full 0.40963 configuration? (saved predictions only, no training)

With D1  = 0.40963 config (0.40992 + A2 w2.0 Trial17 slot 100%; D1 15%).
Without  = same config, D1 0% everywhere (C+11 / rolling 7·14 at 0.40/0.85, 0.45/0.85; excluded families C+11 100%).
Contribution of a store / family = sum over its rows of (SE_with - SE_without) / all scored rows, x1e-6
(negative = D1 helps). Windows F2, F3, BT1, BT3, BT2 (F1 has no full blend). Zero28 last, closure days unscored.
Classes by the F2·F3 signs; consistency = BT windows (of 3) with the same sign as F3.

Run from the project root:  py -u src/analyze_d1_full_config.py
"""
import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, MIX5, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_group_d_a import cls
from analyze_new_base_040992 import D1, WIN, ZP, aligned
from make_submission_dropd_groups import blend


def main():
    base = baseline()
    rows = []
    for tag in MIX5:
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        dd = aligned(D1 / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
        D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
        f = ZP / f"w20_{'f23' if tag in ('F2', 'F3') else 'bt'}_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv"
        v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
        c = fin + weights(ref)["trial17"] * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                             - np.clip(v["baseline_pred_log_unclipped"], 0, None))
        y = np.log1p(ref.sales.to_numpy())
        sc = ~dd["closed"].astype(bool)
        allr = np.ones(len(y), bool)
        p1 = blend(c, r714, D, keep, ~allr, zm)   # with D1
        p0 = blend(c, r714, D, keep, allr, zm)    # D1 removed everywhere
        dse = ((np.clip(p1, 0, None) - y) ** 2 - (np.clip(p0, 0, None) - y) ** 2) / sc.sum() * 1e6
        d = ref[["store_nbr", "family"]].assign(dse=np.where(sc, dse, 0.0))
        tot = np.sqrt(np.mean((np.clip(p1, 0, None) - y)[sc] ** 2)) - np.sqrt(np.mean((np.clip(p0, 0, None) - y)[sc] ** 2))
        rows.append({"type": "total", "group": "all", "window": tag, "v": tot * 1e6})
        for col in ["store_nbr", "family"]:
            for k, val in d.groupby(col).dse.sum().items():
                rows.append({"type": col, "group": k, "window": tag, "v": val})
    r = pd.DataFrame(rows).pivot_table(index=["type", "group"], columns="window", values="v").reset_index()
    r["class"] = cls(r.F2, r.F3)
    r["n_same_bt"] = sum((np.sign(r[w]) == np.sign(r.F3)).astype(int) for w in ["BT1", "BT3", "BT2"])
    r["all5_worse"] = (r[MIX5] > 0).all(axis=1)
    r["all5_better"] = (r[MIX5] < 0).all(axis=1)
    r["closed6"] = r.type.eq("store_nbr") & r.group.isin(CLOSED6)
    out = OUT / "d1_full_config"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "d1_contrib_full_config.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(r[r.type == "total"][MIX5].round(1).to_string(index=False))
    for typ in ["store_nbr", "family"]:
        x = r[r.type == typ].copy()
        x["size"] = x.F2.abs() + x.F3.abs()
        for c in ["both better", "both worse", "F3 only", "F2 only"]:
            z = x[x["class"] == c].sort_values("size", ascending=False)
            print(f"\n[{typ} | {c}] n={len(z)} mean consistency {z.n_same_bt.mean():.2f}/3")
            print(z[["group", "closed6"] + MIX5 + ["n_same_bt"]].round(0).to_string(index=False))
    print("\n[all 5 windows worse with D1]\n", r[r.all5_worse][["type", "group", "closed6"] + MIX5].round(0).to_string(index=False))
    print("\n[all 5 windows better with D1]\n", r[r.all5_better][["type", "group", "closed6"] + MIX5].round(0).to_string(index=False))


if __name__ == "__main__":
    main()
