"""Exp 62: closure-row removal per model (Trial17 / Tweedie / store CV / family721 uplift), Fold2·3 cross-fixed.

Standalone: drop-closure run vs the same model's earlier cross-fixed run (same iterations).
In the blend: C+11 (80:20 + Tweedie 10% C+11 rows + Zero28) from results/per_group_logs/c11_rolling_eval_cache.npz,
swap only one component's log prediction: final' = final + W_model(row) * (new - old), then Zero28.

Run from the project root:  py -u src/analyze_dropclos_models.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "per_group_logs"
KEYS = ["date", "store_nbr", "family"]
BASE_DIRS = {  # earlier cross-fixed runs (no closure removal) = baselines
    "tweedie": ROOT / "results/tweedie_fold23/cross_20261124_200813",
    "store_cv": ROOT / "results/store_cv_fold23/cross_20261125_175238",
    "family_uplift": ROOT / "results/family_uplift_fold23/cross_20261124_203408",
}
F11 = ["GROCERY II", "GROCERY I", "PRODUCE", "EGGS", "HOME CARE", "DAIRY", "FROZEN FOODS", "PET SUPPLIES",
       "CLEANING", "BREAD/BAKERY", "PERSONAL CARE"]
CFG = json.loads((ROOT / "results/trial17_cv_family721_oilraw_results/20261119_164707_823423/config.json")
                 .read_text(encoding="utf-8"))


def rmsle(y_log, p_log):
    return float(np.sqrt(np.mean((np.clip(p_log, 0, None) - y_log) ** 2)))


def load(path, col="experiment_pred_log_unclipped"):
    d = pd.read_csv(path, parse_dates=["date"])
    return d, col  # file order = c11_rolling_eval_cache.npz order (checked)


def weights(ref):
    sc = ref.store_nbr.isin(CFG["store_cv"]).to_numpy()
    fc = ref.family.isin(CFG["family_cv"]).to_numpy()
    fu = ref.family.isin(CFG["family_uplift"]).to_numpy()
    ex = ref.family.eq("PLAYERS AND ELECTRONICS").to_numpy()
    f11 = ref.family.isin(F11).to_numpy()
    t17fam = ~fc & ~fu
    w = {"trial17": 0.8 * ~sc + 0.2 * t17fam, "store_cv": 0.8 * sc + 0.2 * fc, "family_uplift": 0.2 * fu,
         "tweedie": np.zeros(len(ref))}
    creg = ~sc & t17fam & ~ex
    w["trial17"] = np.where(creg, 0.9, w["trial17"])
    w["tweedie"] = np.where(creg, 0.1, 0.0)
    store_slot = f11 & ~sc & ~t17fam
    fam_slot = f11 & sc & t17fam
    w["trial17"] = w["trial17"] - 0.08 * store_slot - 0.02 * fam_slot
    w["tweedie"] = w["tweedie"] + 0.08 * store_slot + 0.02 * fam_slot
    return w


def main():
    dirs = dict(line.split() for line in (LOGS / "dropclos_models_dirs.txt").read_text().splitlines() if line.strip())
    cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
    rows = []
    for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
        y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
        old, new = {}, {}
        ref = None
        for model, nd in BASE_DIRS.items():
            d, c = load(nd / f"{fold}_paired_predictions.csv")
            old[model] = d[c].to_numpy()
            if ref is None:
                ref = d
                old["trial17"] = d["baseline_pred_log_unclipped"].to_numpy()
        assert np.allclose(np.log1p(ref.sales.to_numpy()), y), "cache row order differs"
        w = weights(ref)
        comp = {k: (np.clip(v, 0, None) if k != "tweedie" else v) for k, v in old.items()}
        recon = sum(w[k] * comp[k] for k in w)
        err = np.abs(recon - fin).max()
        print(f"[{tag}] C+11 reconstruction max |diff| {err:.2e} | weights sum "
              f"{min(sum(w.values())):.3f}~{max(sum(w.values())):.3f}", flush=True)
        if err > 1e-6:
            sys.exit("C+11 reconstruction failed; check component sources")
        base_final = np.where(zm, 0.0, fin)
        base_score = rmsle(y, base_final)
        for model, nd in dirs.items():
            path = Path(nd) / f"{fold}_paired_predictions.csv"
            if not path.exists():
                print(f"[{tag}] {model}: not finished", flush=True)
                continue
            d, c = load(path)
            assert d[KEYS].equals(ref[KEYS])
            new_v = d[c].to_numpy()
            new_c = np.clip(new_v, 0, None) if model != "tweedie" else new_v
            blend = np.where(zm, 0.0, fin + w[model] * (new_c - comp[model]))
            s_old, s_new = rmsle(y, old[model]), rmsle(y, new_v)
            rows.append({"fold": tag, "model": model, "single_base": s_old, "single_drop": s_new,
                         "single_delta": s_new - s_old, "c11_base": base_score, "c11_swap": rmsle(y, blend),
                         "c11_delta": rmsle(y, blend) - base_score,
                         "rows_weighted_share": float((w[model] > 0).mean()),
                         "store18_25_c11_delta": rmsle(y[ref.store_nbr.isin([18, 25])], blend[ref.store_nbr.isin([18, 25]).to_numpy()])
                         - rmsle(y[ref.store_nbr.isin([18, 25])], base_final[ref.store_nbr.isin([18, 25]).to_numpy()])})
    out = pd.DataFrame(rows)
    out.to_csv(LOGS / "dropclos_models_fold23_summary.csv", index=False)
    print(out.round(6).to_string(index=False))


SAVED_80_20 = {  # saved 80:20 components (sales scale) behind the C+11 cache, and the Tweedie run used in C+11
    "BT1": (ROOT / "results/ridge_10pct_backtests/20261120_170133_640280/backtest1_predictions.csv",
            ROOT / "results/tweedie_backtest/inner_20261124_210720/backtest1_paired_predictions.csv", "backtest1"),
    "F1": (ROOT / "results/ridge_cv_fold1_selected/20261120_165234_245585/predictions.csv",
           ROOT / "results/tweedie_backtest/f1_bt3_20261125_154639/fold1_paired_predictions.csv", "fold1"),
}


def main_bt1f1():
    """BT1 / Fold1: baseline blend = C+11 with the model's slot filled by the new no-drop run,
    experiment = same slot filled by the drop run (Tweedie no-drop = the run already inside C+11)."""
    dirs = dict(line.split() for line in (LOGS / "dropclos_models_bt1f1_dirs.txt").read_text().splitlines() if line.strip())
    cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
    rows = []
    for tag, (comp_path, tw_path, fold) in SAVED_80_20.items():
        y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
        ref = pd.read_csv(comp_path, parse_dates=["date"])
        tw = pd.read_csv(tw_path, parse_dates=["date"])
        assert np.allclose(np.log1p(ref.sales.to_numpy()), y) and (ref.store_nbr.to_numpy() == cache[f"{tag}_store"]).all()
        assert tw[KEYS].equals(ref[KEYS])
        comp = {"trial17": np.log1p(ref.trial17.to_numpy()), "store_cv": np.log1p(ref.cv.to_numpy()),
                "family_uplift": np.log1p(ref.family_uplift.to_numpy()),
                "tweedie": tw.experiment_pred_log_unclipped.to_numpy()}
        w = weights(ref)
        err = np.abs(sum(w[k] * comp[k] for k in w) - fin).max()
        print(f"[{tag}] C+11 reconstruction max |diff| {err:.2e}", flush=True)
        if err > 1e-6:
            sys.exit("C+11 reconstruction failed; check component sources")
        c11 = rmsle(y, np.where(zm, 0.0, fin))
        s1825 = ref.store_nbr.isin([18, 25]).to_numpy()

        def pred(path):
            d = pd.read_csv(path, parse_dates=["date"])
            assert d[KEYS].equals(ref[KEYS])
            return d.experiment_pred_log_unclipped.to_numpy(), d

        for model in ["tweedie", "store_cv", "family_uplift"]:
            if model == "tweedie":
                old_v = comp["tweedie"]
            else:
                p = Path(dirs.get(f"{model}_nodrop", "-")) / f"{fold}_paired_predictions.csv"
                if not p.exists():
                    print(f"[{tag}] {model} no-drop not finished", flush=True)
                    continue
                old_v, _ = pred(p)
            p = Path(dirs.get(f"{model}_drop", "-")) / f"{fold}_paired_predictions.csv"
            if not p.exists():
                print(f"[{tag}] {model} drop not finished", flush=True)
                continue
            new_v, _ = pred(p)
            clip = (lambda v: v) if model == "tweedie" else (lambda v: np.clip(v, 0, None))
            base_b = np.where(zm, 0.0, fin + w[model] * (clip(old_v) - comp[model]))
            exp_b = np.where(zm, 0.0, fin + w[model] * (clip(new_v) - comp[model]))
            rows.append({"fold": tag, "model": model, "single_base": rmsle(y, old_v), "single_drop": rmsle(y, new_v),
                         "single_delta": rmsle(y, new_v) - rmsle(y, old_v), "c11_saved": c11,
                         "c11_base": rmsle(y, base_b), "c11_swap": rmsle(y, exp_b),
                         "c11_delta": rmsle(y, exp_b) - rmsle(y, base_b),
                         "store18_25_c11_delta": rmsle(y[s1825], exp_b[s1825]) - rmsle(y[s1825], base_b[s1825]),
                         "excl18_25_c11_delta": rmsle(y[~s1825], exp_b[~s1825]) - rmsle(y[~s1825], base_b[~s1825])})
    out = pd.DataFrame(rows)
    out.to_csv(LOGS / "dropclos_models_bt1f1_summary.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main_bt1f1() if "--bt1f1" in sys.argv else main()
