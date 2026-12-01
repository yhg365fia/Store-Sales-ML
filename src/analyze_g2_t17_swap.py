"""Best-Public blend: replace the Trial17 component by Tweedie (or family721 uplift) on GROCERY II rows only.

Baseline: best = Zero28( keep4 ? C+11 : 0.35*C+11 + 0.45*roll7_14 + 0.20*roll7_28 )
Change  : on GROCERY II rows, C+11' = C+11 + w_t17 * (alt - clip(t17)); everything else fixed.
C+11 is rebuilt from components and checked against the cache before swapping.
F2·F3 = cross-fixed components, drop-closure rolling. F1 = saved 80:20 components (ridge_cv_fold1_selected),
Tweedie F1 run, earlier (non drop-closure) rolling F1 runs -> approximation of the best blend.

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_g2_t17_swap.py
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
KEYS = ["date", "store_nbr", "family"]
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
FAM = "GROCERY II"
dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
rd = lambda p: pd.read_csv(ROOT / p, parse_dates=["date"])
rmsle = lambda p, y: float(np.sqrt(np.mean((np.clip(p, 0, None) - y) ** 2)))

rows = []
for tag in ["F1", "F2", "F3"]:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    if tag == "F1":
        r14 = rd("results/past_sales_backtest/past_rolling_7_14_f1bt3_20261127_151009/fold1_paired_predictions.csv")
        r28 = rd("results/past_sales_backtest/past_rolling_7_28_f1bt3_20261127_153426/fold1_paired_predictions.csv")
        ref = r14
        tw = rd("results/tweedie_backtest/f1_bt3_20261125_154639/fold1_paired_predictions.csv")
        old = ref[KEYS].merge(rd("results/ridge_cv_fold1_selected/20261120_165234_245585/predictions.csv")
                              [KEYS + ["trial17", "cv", "family_uplift"]], on=KEYS, how="left")
        comp = {"trial17": np.log1p(old.trial17.to_numpy()), "store_cv": np.log1p(old.cv.to_numpy()),
                "family_uplift": np.log1p(old.family_uplift.to_numpy()),
                "tweedie": tw.experiment_pred_log_unclipped.to_numpy()}
    else:
        fold = {"F2": "fold2", "F3": "fold3"}[tag]
        r14, r28 = (rd(Path(dirs[n]) / f"{fold}_paired_predictions.csv")
                    for n in ["past_rolling_7_14_dropclos", "past_rolling_7_28_dropclos"])
        comp, ref = {}, None
        for model, nd in BASE_DIRS.items():
            d = pd.read_csv(nd / f"{fold}_paired_predictions.csv", parse_dates=["date"])
            comp[model] = d.experiment_pred_log_unclipped.to_numpy()
            if ref is None:
                ref = d
                comp["trial17"] = d.baseline_pred_log_unclipped.to_numpy()
    assert np.allclose(np.log1p(ref.sales.to_numpy()), y) and r14[KEYS].equals(ref[KEYS]) and r28[KEYS].equals(ref[KEYS])
    w = weights(ref)
    cl = {k: (np.clip(v, 0, None) if k != "tweedie" else v) for k, v in comp.items()}
    recon = sum(w[k] * cl[k] for k in w)
    err = float(np.abs(recon - fin).max())
    g = ref.family.eq(FAM).to_numpy()
    roll = 0.45 * r14.experiment_pred_log_unclipped.to_numpy() + 0.20 * r28.experiment_pred_log_unclipped.to_numpy()
    keep = ref.family.isin(EXCL).to_numpy()
    print(f"[{tag}] C+11 rebuild max|diff| {err:.1e} | GROCERY II weights in C+11: "
          + ", ".join(f"{k} {np.unique(np.round(w[k][g], 3)).tolist()}" for k in w)
          + f" | rolling share in final 0.65 (excluded: {FAM in EXCL})", flush=True)
    if tag == "F2":
        sc = ref.store_nbr.isin(__import__("analyze_dropclos_models").CFG["store_cv"]).to_numpy()
        print(f"     GROCERY II rows {g.sum()}: non-CV stores {int((g & ~sc).sum())}, CV stores {int((g & sc).sum())}")

    def final(c11):
        b = np.where(keep, c11, 0.35 * c11 + roll)
        return np.where(zm, 0.0, b)

    base = final(fin)
    alts = {"tweedie": comp["tweedie"], "family721": np.clip(comp["family_uplift"], 0, None)}
    for name, alt in [("baseline", None), *alts.items()]:
        c11 = fin if alt is None else np.where(g, fin + w["trial17"] * (alt - cl["trial17"]), fin)
        p = final(c11)
        pg, yg = np.clip(p[g], 0, None), y[g]
        rows.append({"fold": tag, "variant": name, "rebuild_err": err,
                     "rmsle_all": rmsle(p, y), "d_all": rmsle(p, y) - rmsle(base, y),
                     "rmsle_g2": rmsle(pg, yg), "d_g2": rmsle(pg, yg) - rmsle(base[g], yg),
                     "mean_res_g2": float(np.mean(pg - yg)),
                     "sum_ratio_g2": float(np.expm1(pg).sum() / np.expm1(yg).sum()),
                     "t17_w_share_in_final": float(np.mean(0.35 * w["trial17"][g]))})
t = pd.DataFrame(rows)
out = ROOT / "results" / "best_public_error_rank" / ("g2_t17swap_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)
t.to_csv(out / "scores.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(t.round(6).to_string(index=False))
print(f"saved -> {out}")
