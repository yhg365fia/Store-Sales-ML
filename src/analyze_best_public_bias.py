"""Over/under-prediction for the stores/families flagged in analyze_best_public_errors.py, Fold2·3, no training.

Models compared (log space):
  best   = Public 0.41381 blend (45/20 dropclos rolling, excl 4 families, Zero28)
  c11    = C+11 (cache), Zero28
  s8020  = earlier 80:20 (Trial17 / store CV / family uplift, no Tweedie), Zero28
  t17    = Trial17 alone, raw (no Zero28)
Residual = clip(pred, 0) - log1p(sales): >0 over-prediction, <0 under-prediction.

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_best_public_bias.py
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_dropclos_models import BASE_DIRS, weights  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "per_group_logs"
ROLL = {0.45: "past_rolling_7_14_dropclos", 0.20: "past_rolling_7_28_dropclos"}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
STORES = [19, 45, 26, 22, 13, 5, 14, 34, 10, 28, 20, 36, 50, 43, 38]
FAMS = ["GROCERY II", "LINGERIE", "SCHOOL AND OFFICE SUPPLIES", "CELEBRATION", "HARDWARE", "BEAUTY", "MAGAZINES",
        "AUTOMOTIVE", "LADIESWEAR", "SEAFOOD", "HOME AND KITCHEN I"]

dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
out = ROOT / "results" / "best_public_error_rank" / ("bias_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)

rows, overall = [], []
for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    comp, ref = {}, None
    for model, nd in BASE_DIRS.items():
        d = pd.read_csv(nd / f"{fold}_paired_predictions.csv")
        comp[model] = d.experiment_pred_log_unclipped.to_numpy()
        if ref is None:
            ref = d
            comp["trial17"] = d.baseline_pred_log_unclipped.to_numpy()
    assert np.allclose(np.log1p(ref.sales.to_numpy()), y), "row order differs"
    w = weights(ref)
    # 80:20 without Tweedie: give the Tweedie weight back to Trial17
    s8020 = sum(w[k] * np.clip(comp[k], 0, None) for k in ["store_cv", "family_uplift"]) \
        + (w["trial17"] + w["tweedie"]) * np.clip(comp["trial17"], 0, None)
    roll = sum(wt * pd.read_csv(ROOT / dirs[n] / f"{fold}_paired_predictions.csv")
               .experiment_pred_log_unclipped.to_numpy() for wt, n in ROLL.items())
    best = np.where(ref.family.isin(EXCL).to_numpy(), fin, (1 - sum(ROLL)) * fin + roll)
    preds = {"best": np.where(zm, 0, best), "c11": np.where(zm, 0, fin), "s8020": np.where(zm, 0, s8020),
             "t17": comp["trial17"]}
    res = {k: np.clip(v, 0, None) - y for k, v in preds.items()}
    overall.append({"fold": tag, **{k: float(np.sqrt(np.mean(r ** 2))) for k, r in res.items()}})
    for col, groups in [("store_nbr", STORES), ("family", FAMS)]:
        for g in groups:
            s = (ref[col] == g).to_numpy()
            row = {"fold": tag, "group_type": col, "group": g}
            for k, r in res.items():
                rg = r[s]
                sq = rg ** 2
                row[f"rmsle_{k}"] = float(np.sqrt(sq.mean()))
                row[f"mean_res_{k}"] = float(rg.mean())
                row[f"over_rate_{k}"] = float((rg > 0.05).mean())
                row[f"under_rate_{k}"] = float((rg < -0.05).mean())
                row[f"under_sq_share_{k}"] = float(sq[rg < 0].sum() / sq.sum())
            rows.append(row)

ov = pd.DataFrame(overall)
t = pd.DataFrame(rows)
ov.to_csv(out / "overall.csv", index=False, encoding="utf-8-sig")
t.to_csv(out / "group_bias.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 300)
print(ov.round(6).to_string(index=False))
for col in ["store_nbr", "family"]:
    for fold in ["F2", "F3"]:
        s = t[(t.group_type == col) & (t.fold == fold)].set_index("group")
        print(f"\n== {col} {fold} ==")
        cols = [c for c in s.columns if c.split("_")[0] in ("rmsle", "mean") or c.startswith("under_sq_share")]
        print(s[cols].round(3).to_string())
        print(s[[f"over_rate_best", "under_rate_best", "over_rate_t17", "under_rate_t17"]].round(3).to_string())
print(f"\nsaved -> {out}")
