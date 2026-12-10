"""Where do D1/D2/D3 (20 origins) and A1/A2 improve or worsen vs Trial17 alone? Stores and families, F2·F3 (no training).

Contribution of a group = sum over its rows of (SE_model - SE_trial17) / all scored rows (dMSE share; negative = better).
Each group is classified by the signs of its F2 and F3 contributions: both better / both worse / F3 only / F2 only.
Closure days unscored (none in F2·F3).

Run from the project root:  py -u src/analyze_group_d_a.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DM, ZP = ROOT / "results/direct_model", ROOT / "results/zero_period_t17"
MODELS = {"D1": DM / "d1_20261206_203229", "D2": DM / "d2_20261206_203229", "D3": DM / "d3_20261206_203229",
          "A1 2015": ZP / "start2015_f23_20261206_155501", "A1 2016": ZP / "start2016_f23_20261206_155501",
          "A2 1.5": ZP / "w15_f23_20261206_155501", "A2 2.0": ZP / "w20_f23_20261206_155501"}
OUT = ROOT / "results/per_group_logs/direct_model/group_d_a"


def cls(f2, f3):
    return np.select([(f2 < 0) & (f3 < 0), (f2 > 0) & (f3 > 0), f3 < 0], ["both better", "both worse", "F3 only"],
                     "F2 only")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, run in MODELS.items():
        for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
            d = pd.read_csv(run / f"{fold}_paired_predictions.csv")
            if "closed" in d:
                d = d[~d.closed.astype(bool)]
            y = np.log1p(d.sales)
            se0 = (np.clip(d.baseline_pred_log_unclipped, 0, None) - y) ** 2
            se1 = (np.clip(d.experiment_pred_log_unclipped, 0, None) - y) ** 2
            d = d.assign(dse=(se1 - se0) / len(d))
            tot = np.sqrt(se1.mean()) - np.sqrt(se0.mean())
            for col in ["store_nbr", "family"]:
                g = d.groupby(col).dse.sum()
                for k, v in g.items():
                    rows.append({"model": name, "type": col, "group": k, "window": tag, "dmse": v})
            rows.append({"model": name, "type": "total", "group": "all", "window": tag, "dmse": tot})
    r = pd.DataFrame(rows)
    w = r.pivot_table(index=["type", "group", "model"], columns="window", values="dmse").reset_index()
    w["class"] = cls(w.F2, w.F3)
    w.to_csv(OUT / "group_class.csv", index=False)
    pd.set_option("display.width", 250)
    print("[total RMSLE delta vs Trial17]\n", w[w.type == "total"][["model", "F2", "F3"]].round(6).to_string(index=False))
    fam = {"D": ["D1", "D2", "D3"], "A": ["A1 2015", "A1 2016", "A2 1.5", "A2 2.0"]}
    common = []
    for typ in ["store_nbr", "family"]:
        x = w[w.type == typ]
        for gname, ms in fam.items():
            y = x[x.model.isin(ms)]
            agg = y.groupby("group").agg(n=("class", "size"), classes=("class", lambda s: ",".join(sorted(set(s)))),
                                         F2=("F2", "mean"), F3=("F3", "mean"))
            agg = agg[agg.n == len(ms)]
            for c in ["both better", "both worse", "F3 only", "F2 only"]:
                sel = agg[agg.classes == c].copy()
                sel["size"] = (sel.F2.abs() + sel.F3.abs())
                for k, v in sel.sort_values("size", ascending=False).iterrows():
                    common.append({"type": typ, "series": gname, "class": c, "group": k,
                                   "F2_x1e6": v.F2 * 1e6, "F3_x1e6": v.F3 * 1e6})
    c = pd.DataFrame(common)
    c.to_csv(OUT / "common_patterns.csv", index=False)
    for typ in ["store_nbr", "family"]:
        for gname in fam:
            print(f"\n[{typ} | all {gname} models agree]")
            x = c[(c.type == typ) & (c.series == gname)]
            for cl, z in x.groupby("class", sort=False):
                print(f"  {cl} ({len(z)}): " + ", ".join(f"{g} ({a:+.0f}/{b:+.0f})" for g, a, b in
                                                     z.head(6)[["group", "F2_x1e6", "F3_x1e6"]].itertuples(index=False)))
    # per-model short summary: counts and top contributors per class
    summ = []
    for (typ, m), x in w[w.type != "total"].groupby(["type", "model"]):
        cnt = x["class"].value_counts().to_dict()
        summ.append({"type": typ, "model": m, **{k: cnt.get(k, 0) for k in ["both better", "both worse", "F3 only", "F2 only"]}})
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "model_counts.csv", index=False)
    print("\n[counts per model]\n", s.to_string(index=False))


if __name__ == "__main__":
    main()
