"""Best-Public blend: on GROCERY II rows move a share a of the Trial17 component to Tweedie (a = 0..1), no training.

C+11'(a) = C+11 + a * w_t17 * (tweedie - clip(t17)) on GROCERY II rows; rolling 45/20, excl 4 families, Zero28 fixed.
C+11 is rebuilt from components and checked against results/per_group_logs/c11_rolling_eval_cache.npz.
Periods: F2·F3 (cross-fixed), BT1·BT2·BT3 (drop-closure rolling), F1 reference only (earlier rolling -> approximation).

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_g2_tweedie_ratio.py [--family "SCHOOL AND OFFICE SUPPLIES"]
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
FAM = sys.argv[sys.argv.index("--family") + 1] if "--family" in sys.argv else "GROCERY II"
SLUG = "g2" if FAM == "GROCERY II" else FAM.split()[0].lower()
ALT = sys.argv[sys.argv.index("--alt") + 1] if "--alt" in sys.argv else "tweedie"  # or family721
ALT_KEY = {"tweedie": "tweedie", "family721": "family_uplift"}[ALT]
GRID = np.round(np.arange(0, 1.0001, 0.1), 2)
PB = ROOT / "results/past_sales_backtest"
dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
rd = lambda p: pd.read_csv(ROOT / p, parse_dates=["date"])
rmsle = lambda p, y: float(np.sqrt(np.mean((np.clip(p, 0, None) - y) ** 2)))
col = "experiment_pred_log_unclipped"


def align(ref, d, cols):
    m = ref[KEYS].merge(d[KEYS + cols], on=KEYS, how="left")
    assert m[cols].notna().all().all(), "missing rows"
    return m


def load(tag):
    """-> ref keys/sales, comp dict (log), roll14, roll28"""
    if tag in ("F2", "F3"):
        fold = {"F2": "fold2", "F3": "fold3"}[tag]
        comp, ref = {}, None
        for model, nd in BASE_DIRS.items():
            d = pd.read_csv(nd / f"{fold}_paired_predictions.csv", parse_dates=["date"])
            comp[model] = d[col].to_numpy()
            if ref is None:
                ref = d
                comp["trial17"] = d.baseline_pred_log_unclipped.to_numpy()
        r14 = rd(Path(dirs["past_rolling_7_14_dropclos"]) / f"{fold}_paired_predictions.csv")
        r28 = rd(Path(dirs["past_rolling_7_28_dropclos"]) / f"{fold}_paired_predictions.csv")
        return ref, comp, r14, r28
    if tag == "F1":
        ref = rd(PB / "past_rolling_7_14_f1bt3_20261127_151009/fold1_paired_predictions.csv")
        r28 = rd(PB / "past_rolling_7_28_f1bt3_20261127_153426/fold1_paired_predictions.csv")
        tw = rd("results/tweedie_backtest/f1_bt3_20261125_154639/fold1_paired_predictions.csv")
        old = align(ref, rd("results/ridge_cv_fold1_selected/20261120_165234_245585/predictions.csv"),
                    ["trial17", "cv", "family_uplift"])
        comp = {"trial17": np.log1p(old.trial17), "store_cv": np.log1p(old.cv),
                "family_uplift": np.log1p(old.family_uplift), "tweedie": align(ref, tw, [col])[col]}
        return ref, {k: np.asarray(v) for k, v in comp.items()}, ref, r28
    n = tag[-1]
    sub = "bt3" if n == "3" else "bt12"
    r14 = rd(next(PB.glob(f"past_rolling_7_14_dropclos_{sub}_*")) / f"backtest{n}_paired_predictions.csv")
    r28 = rd(next(PB.glob(f"past_rolling_7_28_dropclos_{sub}_*")) / f"backtest{n}_paired_predictions.csv")
    ref = r14
    if n == "3":
        tw = rd("results/tweedie_backtest/f1_bt3_20261125_154639/backtest3_paired_predictions.csv")
    else:
        tw = rd(f"results/tweedie_backtest/inner_20261124_210720/backtest{n}_paired_predictions.csv")
    if n in ("1", "3"):
        old = align(ref, rd(f"results/ridge_10pct_backtests/20261120_170133_640280/backtest{n}_predictions.csv"),
                    ["trial17", "cv", "family_uplift"])
        comp = {"trial17": np.log1p(old.trial17), "store_cv": np.log1p(old.cv),
                "family_uplift": np.log1p(old.family_uplift)}
    else:
        b = align(ref, rd("results/trial17_fold1_backtest_results/20261111_140112_017715/backtest_paired_predictions.csv"),
                  ["baseline_pred_log_unclipped", col])
        u = align(ref, rd("results/family_uplift_backtest/bt2_inner_20261125_175238/backtest2_paired_predictions.csv"), [col])
        # C+11 BT2 cache uses the inner-validation Trial17 (same as the Tweedie run's baseline), CV from the old run
        t17 = align(ref, tw, ["baseline_pred_log_unclipped"]).baseline_pred_log_unclipped
        comp = {"trial17": t17, "store_cv": b[col], "family_uplift": u[col]}
    comp["tweedie"] = align(ref, tw, [col])[col]
    return ref, {k: np.asarray(v, dtype=float) for k, v in comp.items()}, r14, r28


def main():
    rows, info = [], []
    for tag in ["F2", "F3", "BT1", "BT3", "BT2", "F1"]:
        y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
        ref, comp, r14, r28 = load(tag)
        assert np.allclose(np.log1p(ref.sales.to_numpy()), y), f"{tag} row order differs"
        assert r14[KEYS].equals(ref[KEYS]) and r28[KEYS].equals(ref[KEYS])
        w = weights(ref)
        cl = {k: (np.clip(v, 0, None) if k != "tweedie" else v) for k, v in comp.items()}
        err = float(np.abs(sum(w[k] * cl[k] for k in w) - fin).max())
        g = ref.family.eq(FAM).to_numpy()
        roll = 0.45 * r14[col].to_numpy() + 0.20 * r28[col].to_numpy()
        keep = ref.family.isin(EXCL).to_numpy()
        shift = np.where(g, w["trial17"] * (np.clip(comp[ALT_KEY], 0, None) if ALT_KEY != "tweedie" else cl["tweedie"]) - w["trial17"] * cl["trial17"], 0.0)
        print(f"[{tag}] C+11 rebuild max|diff| {err:.1e} | {FAM} rows {int(g.sum())} | weights " + ", ".join(f"{k} {sorted(set(np.round(w[k][g], 3)))}" for k in w) + f" | rolling excluded: {FAM in EXCL}", flush=True)
        info.append({"period": tag, "rebuild_err": err})
        base_all = base_g = None
        for a in GRID:
            c11 = fin + a * shift
            p = np.where(zm, 0.0, np.where(keep, c11, 0.35 * c11 + roll))
            ra, rg = rmsle(p, y), rmsle(p[g], y[g])
            if a == 0:
                base_all, base_g = ra, rg
            pg = np.clip(p[g], 0, None)
            rows.append({"period": tag, "a": a, "rmsle_all": ra, "d_all": ra - base_all, "rmsle_g2": rg,
                         "d_g2": rg - base_g, "sum_ratio_g2": float(np.expm1(pg).sum() / np.expm1(y[g]).sum())})

    t = pd.DataFrame(rows)
    out = ROOT / "results" / "best_public_error_rank" / (f"{SLUG}_{ALT}_ratio_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    t.to_csv(out / "grid.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(info).to_csv(out / "rebuild_check.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.pivot(index="a", columns="period", values="d_all").mul(1e6).round(0).to_string())
    print(t.pivot(index="a", columns="period", values="d_g2").mul(1e4).round(1).to_string())
    five = t[t.period.isin(["F2", "F3", "BT1", "BT2", "BT3"])].groupby("a").d_all.mean()
    print("5-period mean d_all x1e6:", five.mul(1e6).round(0).to_dict())
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
