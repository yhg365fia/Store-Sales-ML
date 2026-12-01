"""Error ranking of the best-Public blend (0.41381) on Fold2·3, no training.

Blend (same as make_submission_c11_rolling2.py --drop-closures, 45/20):
  mixed = 0.35*C+11 + 0.45*rolling7_14(dropclos) + 0.20*rolling7_28(dropclos)
  families GROCERY I / HOME CARE / MAGAZINES / PRODUCE keep C+11, then Zero28 -> 0.
C+11 and Zero28 mask from results/per_group_logs/c11_rolling_eval_cache.npz.
Reports per store / per family RMSLE, share of squared error, and delta vs C+11.

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_best_public_errors.py
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "per_group_logs"
ROLL = {0.45: "past_rolling_7_14_dropclos", 0.20: "past_rolling_7_28_dropclos"}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
GRID_DELTA = {"F2": -0.006227261085805014, "F3": -0.004542558401836205}  # dropclos_whole_blend_grid100 at 45/20

dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
out = ROOT / "results" / "best_public_error_rank" / datetime.now().strftime("%Y%m%d_%H%M%S")
out.mkdir(parents=True)
rmsle = lambda p, y: float(np.sqrt(np.mean((np.clip(p, 0, None) - y) ** 2)))

tables = []
for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    ref, roll_sum = None, 0.0
    for w, name in ROLL.items():
        d = pd.read_csv(ROOT / dirs[name] / f"{fold}_paired_predictions.csv")
        ref = d if ref is None else ref
        assert np.allclose(np.log1p(d.sales.to_numpy()), y), "row order differs"
        roll_sum = roll_sum + w * d.experiment_pred_log_unclipped.to_numpy()
    mixed = (1 - sum(ROLL)) * fin + roll_sum
    best = np.where(ref.family.isin(EXCL).to_numpy(), fin, mixed)
    best = np.where(zm, 0.0, best)
    c11 = np.where(zm, 0.0, fin)
    tot_b, tot_c = rmsle(best, y), rmsle(c11, y)
    print(f"[{tag}] best {tot_b:.6f} | C+11 {tot_c:.6f} | delta {tot_b - tot_c:+.6f} "
          f"(grid100 {GRID_DELTA[tag]:+.6f}, diff {tot_b - tot_c - GRID_DELTA[tag]:+.1e})", flush=True)
    sq_b = (np.clip(best, 0, None) - y) ** 2
    sq_c = (np.clip(c11, 0, None) - y) ** 2
    for col in ["store_nbr", "family"]:
        g = pd.DataFrame({"g": ref[col], "sb": sq_b, "sc": sq_c, "z": ref.sales.eq(0)}).groupby("g")
        t = pd.DataFrame({"rows": g.size(), "rmsle": np.sqrt(g.sb.mean()), "rmsle_c11": np.sqrt(g.sc.mean()),
                          "sq_share": g.sb.sum() / sq_b.sum(), "zero_share": g.z.mean()})
        t["delta_vs_c11"] = t.rmsle - t.rmsle_c11
        t["sq_share_delta"] = (g.sb.sum() - g.sc.sum()) / sq_b.sum()
        t["rank"] = t.rmsle.rank(ascending=False, method="min").astype(int)
        t = t.sort_values("rmsle", ascending=False).reset_index().rename(columns={"g": col})
        t.insert(0, "fold", tag)
        t.insert(1, "group_type", col)
        tables.append(t.rename(columns={col: "group"}))

allt = pd.concat(tables, ignore_index=True)
for col in ["store_nbr", "family"]:
    s = allt[allt.group_type == col]
    p = s.pivot(index="group", columns="fold", values=["rmsle", "rank", "sq_share", "delta_vs_c11"])
    p.columns = [f"{a}_{b}" for a, b in p.columns]
    n_top = 10
    p["top10_both"] = (p.rank_F2 <= n_top) & (p.rank_F3 <= n_top)
    p = p.sort_values("rmsle_F2", ascending=False)
    p.to_csv(out / f"{col}_F2F3_wide.csv", encoding="utf-8-sig")
    print(f"\n== {col}: top 15 by F2 RMSLE ==")
    print(p.head(15).round(4).to_string())
    print(f"top10 in both: {p.index[p.top10_both].tolist()}")
allt.to_csv(out / "rank_long.csv", index=False, encoding="utf-8-sig")
print(f"\nsaved -> {out}")
