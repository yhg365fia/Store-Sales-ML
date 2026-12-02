"""Exp 62 error analysis (no training): where does the closure-removal error change come from?

Per model x window (F2, F3, F1, BT1) and setting (single model / inside C+11):
  squared-error change per row  dSE = (e + d)^2 - e^2 = 2*e*d + d^2,
  e = baseline error (pred - actual, log space), d = prediction change (inside C+11: weight x component change).
Contributions are reported as sum(dSE)/N = dMSE (total dMSE ~= 2 * RMSLE * dRMSLE).

Run from the project root:  py -u src/analyze_dropclos_errors.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dropclos_models import BASE_DIRS, KEYS, LOGS, SAVED_80_20, weights

ROOT = Path(__file__).resolve().parent.parent
OUT = LOGS / "dropclos_error_analysis"
BUCKETS = [(-1, 0, "0"), (0, 5, "1~5"), (5, 50, "5~50"), (50, np.inf, ">50")]


def dirs(name):
    return dict(l.split() for l in (LOGS / name).read_text().splitlines() if l.strip())


def windows():
    """yield (window, model, frame with y, base pred, new pred, blend base, blend new) -- all log space."""
    cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
    d23 = dirs("dropclos_models_dirs.txt")
    for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
        fin, zm = cache[f"{tag}_fin"], cache[f"{tag}_zm"]
        old = {}
        for m, nd in BASE_DIRS.items():
            p = pd.read_csv(nd / f"{fold}_paired_predictions.csv", parse_dates=["date"])
            old[m] = p.experiment_pred_log_unclipped.to_numpy()
            ref = p
        old["trial17"] = ref.baseline_pred_log_unclipped.to_numpy()
        w = weights(ref)
        for m in ["trial17", "tweedie", "store_cv", "family_uplift"]:
            new = pd.read_csv(Path(d23[m]) / f"{fold}_paired_predictions.csv").experiment_pred_log_unclipped.to_numpy()
            yield tag, m, ref, old[m], new, fin, zm, w[m], np.clip(old[m], 0, None)
    dbt = dirs("dropclos_models_bt1f1_dirs.txt")
    for tag, (comp_path, tw_path, fold) in SAVED_80_20.items():
        fin, zm = cache[f"{tag}_fin"], cache[f"{tag}_zm"]
        ref = pd.read_csv(comp_path, parse_dates=["date"])
        saved = {"store_cv": np.log1p(ref.cv.to_numpy()), "family_uplift": np.log1p(ref.family_uplift.to_numpy()),
                 "tweedie": pd.read_csv(tw_path).experiment_pred_log_unclipped.to_numpy()}
        w = weights(ref)
        for m in ["tweedie", "store_cv", "family_uplift"]:
            rd = lambda k: pd.read_csv(Path(dbt[k]) / f"{fold}_paired_predictions.csv").experiment_pred_log_unclipped.to_numpy()
            old = saved["tweedie"] if m == "tweedie" else rd(f"{m}_nodrop")
            yield tag, m, ref, old, rd(f"{m}_drop"), fin, zm, w[m], saved[m]


def contrib(frame, key, n):
    g = frame.groupby(key, observed=True).agg(dmse=("dse", "sum"), cross=("cross", "sum"), sq=("sq", "sum"),
                                               rows=("dse", "size"), mean_d=("d", "mean"), mean_e=("e", "mean"))
    g[["dmse", "cross", "sq"]] /= n
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, parts = [], []
    for tag, m, ref, old, new, fin, zm, w, comp in windows():
        y = np.log1p(ref.sales.to_numpy())
        clip = (lambda v: v) if m == "tweedie" else (lambda v: np.clip(v, 0, None))
        base_blend = np.where(zm, 0.0, fin + w * (clip(old) - comp))
        new_blend = np.where(zm, 0.0, fin + w * (clip(new) - comp))
        for setting, p0, p1 in [("single", np.clip(old, 0, None), np.clip(new, 0, None)),
                                ("c11", base_blend, new_blend)]:
            e, d = p0 - y, p1 - p0
            n = len(y)
            f = pd.DataFrame({"store": ref.store_nbr.to_numpy(), "family": ref.family.to_numpy(),
                              "date": pd.to_datetime(ref.date).dt.strftime("%m-%d").to_numpy(),
                              "e": e, "d": d, "cross": 2 * e * d, "sq": d ** 2, "dse": 2 * e * d + d ** 2})
            f["actual"] = pd.cut(ref.sales.to_numpy(), [b[0] for b in BUCKETS] + [np.inf],
                                 labels=[b[2] for b in BUCKETS], right=True)
            f["s1825"] = np.where(f.store.isin([18, 25]), "18·25", "other")
            f["dir"] = np.select([d > 1e-12, d < -1e-12], ["up", "down"], "same")
            f["err_side"] = np.where(e > 0, "over", "under")
            r0, r1 = np.sqrt(np.mean(e ** 2)), np.sqrt(np.mean((e + d) ** 2))
            moved = np.abs(d) > 1e-12
            summary.append({"window": tag, "model": m, "setting": setting, "rmsle_base": r0, "drmsle": r1 - r0,
                            "dmse": f.dse.sum() / n, "cross": f.cross.sum() / n, "square": f.sq.sum() / n,
                            "moved_rows": int(moved.sum()), "mean_d_moved": float(d[moved].mean()),
                            "share_up_moved": float((d[moved] > 0).mean()),
                            "mean_e_moved": float(e[moved].mean()),
                            "corr_e_d_moved": float(np.corrcoef(e[moved], d[moved])[0, 1])})
            for key in ["actual", "s1825", "dir", "err_side", "store", "family", "date"]:
                g = contrib(f, key, n).reset_index().rename(columns={key: "group"})
                g.insert(0, "by", key)
                g.insert(0, "setting", setting)
                g.insert(0, "model", m)
                g.insert(0, "window", tag)
                parts.append(g)
        print(f"[{tag}] {m} done", flush=True)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.concat(parts, ignore_index=True).to_csv(OUT / "contributions.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
