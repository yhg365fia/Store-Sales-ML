"""Test submission: current best (Public 0.41339) + direct model D1 at a given share, Zero28 last.

final = Zero28( expm1( (1 - a) * log1p(best) + a * clip(D1_log, 0) ) )
D1 test model: origin 2017-08-15, 20 same-weekday origins before it (targets <= 2017-08-15), closure rows of the
6 stores dropped from training, Trial17 params, fixed iterations = mean of D1's own Fold2 / Fold3 early-stopping
counts (728 / 1167 -> 948), the same rule as Trial17's test count (6839 / 7996 -> 7418).

Run from the project root:  py -u src/make_submission_direct.py --share 0.30
"""
import argparse
import json
import gc
import importlib.util
import sys
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import modeling as M  # noqa: E402
from experiment import forecast_promotion_mask, zero_mask  # noqa: E402

spec = importlib.util.spec_from_file_location("final_submission", ROOT / "src" / "final submission.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)

SUB = ROOT / "submissions"
BEST = SUB / ("submission_store80_family20_c11_rolling_7-14_45_7-28_20_excl4fam_dropclos_c11dropclos_s18-25_zero28_"
              "20261206_150826.csv")
OWN_ITERS = {"fold2": 728, "fold3": 1167}  # D1 own early-stopping counts (results/direct_model/d1_20261206_203229)
CACHE = ROOT / "results" / "test_pred_cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=float, default=0.30)
    ap.add_argument("--mode", default="d1", choices=["d1"])
    ap.add_argument("--params", type=Path, help="JSON of LightGBM parameters overriding TRIAL17_PARAMS (e.g. Optuna)")
    ap.add_argument("--own-iters", type=int, nargs=2, metavar=("F2", "F3"),
                    help="own early-stopping counts of the parameter set (test count = their mean)")
    ap.add_argument("--tag", default="", help="cache name tag for a parameter set, e.g. optuna13")
    ap.add_argument("--train-only", action="store_true", help="train and cache the test prediction, no file")
    ap.add_argument("--origins", type=int, default=M.DIRECT_ORIGINS, help="same-weekday origins for training (default 20)")
    ap.add_argument("--best", type=Path, default=BEST, help="submission file the D model is mixed into (log space)")
    ap.add_argument("--best-tag", default="best041339", help="name tag of --best in the output file name")
    args = ap.parse_args()
    if sys.platform == "win32":  # below-normal priority so the laptop stays responsive
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    own = dict(zip(["fold2", "fold3"], args.own_iters)) if args.own_iters else OWN_ITERS
    params = json.loads(args.params.read_text()) if args.params else {}
    n_iter = int(round(np.mean(list(own.values()))))
    t0 = time.time()
    raw, original_test, _ = M.original_pipeline()
    df = M.prepare_features(raw)
    test = fs.prepare_test(original_test, fs.prepare_train(raw, M.add_lag_features))
    del raw, original_test
    gc.collect()
    test = test[["date"] + M.BASE23 + ["sales_lag_364", "id"]].copy()
    test["date"] = pd.to_datetime(test["date"])
    for c in M.CATEGORICAL:
        test[c] = test[c].astype(df[c].dtype)
    test["sales"] = np.nan
    test[M.TARGET] = np.nan
    ext = pd.concat([df[["date"] + M.BASE23 + ["sales_lag_364", "sales", M.TARGET]], test.drop(columns="id")],
                    ignore_index=True).sort_values(M.KEYS + ["date"], kind="mergesort").reset_index(drop=True)
    A = M.direct_arrays(ext)
    i = A["dates"].get_loc(pd.Timestamp("2017-08-15"))
    print(f"[DATA] {A['T']} days x {A['S']} series (test 16 days appended) | {time.time() - t0:.0f}s", flush=True)
    tr = M.direct_train(ext, A, i, args.origins)
    closed = M.closure_mask(tr)
    tr = tr.loc[~closed].reset_index(drop=True)
    te = M.direct_block(ext, A, i, 16)
    assert tr["sales"].notna().all() and te["sales"].isna().all() and len(te) == 28_512
    assert te[M.DIRECT_FEATURES].drop(columns=["days_since_sale"]).notna().all().all()
    print(f"[D1 TEST] train {len(tr):,} rows ({tr.origin.min().date()} ~ {tr.origin.max().date()}, closure dropped "
          f"{int(closed.sum()):,}) | test {len(te):,} | fixed {n_iter} iterations (mean of own F2 "
          f"{own['fold2']} / F3 {own['fold3']}) | origins {args.origins} | params {params or 'Trial17'}", flush=True)

    cache = CACHE / f"direct_{args.mode}{'_' + args.tag if args.tag else ''}_iter{n_iter}.npy"
    if cache.exists():
        pred = np.load(cache)
        print(f"[D1 TEST] cached {cache}", flush=True)
    else:
        xt, xp = M.make_matrices(tr, te, M.DIRECT_FEATURES)
        t1 = time.time()

        def progress(env):
            if (env.iteration + 1) % 100 == 0 or env.iteration + 1 == n_iter:
                print(f"  iteration {env.iteration + 1}/{n_iter} | {time.time() - t1:.0f}s", flush=True)

        model = lgb.LGBMRegressor(**{**M.TRIAL17_PARAMS, **params, "n_estimators": n_iter})
        model.fit(xt, tr[M.TARGET], categorical_feature=M.CATEGORICAL, callbacks=[progress])
        pred = model.predict(xp)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(cache, pred)
        print(f"[D1 TEST] trained {(time.time() - t1) / 60:.1f} min", flush=True)
    if args.train_only:
        print(f"[D1 TEST] cached {cache} (train only)", flush=True)
        return

    te["d1_log"] = np.clip(pred, 0, None)
    test_raw = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    key = pd.MultiIndex.from_frame(test_raw[["date", "store_nbr", "family"]])
    te["store_nbr"] = te["store_nbr"].astype(int)
    te["family"] = te["family"].astype(str)
    d1 = te.set_index(["date", "store_nbr", "family"]).d1_log.reindex(key).to_numpy()
    assert np.isfinite(d1).all()
    best = pd.read_csv(args.best).set_index("id").sales.reindex(test_raw.id).to_numpy()
    hist = pd.read_csv(ROOT / "data" / "train.csv", usecols=["date", "store_nbr", "family", "sales"],
                       parse_dates=["date"])
    zero, _ = zero_mask(hist, test_raw, test_raw.date.min(), 28)
    promo, _ = forecast_promotion_mask(test_raw)  # same Zero28 rule as make_submission_c11_rolling2.py
    zero = np.asarray(zero & ~promo, bool)
    print(f"[ZERO28] rows {int(zero.sum()):,} | best file zeros {int((best == 0).sum()):,} | "
          f"zero rows nonzero in best {int((best[zero] != 0).sum())}", flush=True)
    a = args.share
    mix = np.where(zero, 0.0, np.expm1((1 - a) * np.log1p(best) + a * d1))
    out = SUB / f"submission_{args.best_tag}_direct{args.mode}{'_' + args.tag if args.tag else ''}_{round(a * 100):g}pct_zero28_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame({"id": test_raw.id, "sales": mix}).to_csv(out, index=False)
    print(f"[SAVED] {out}", flush=True)

    # Difference vs the 0.41339 file (log space)
    f = test_raw[["date", "store_nbr", "family"]].copy()
    f["diff"] = np.log1p(mix) - np.log1p(best)
    f["d1_minus_best"] = np.where(zero, 0.0, d1 - np.log1p(best))
    print(f"\n[DIFF] mean log diff (new - best) {f['diff'].mean():+.4f} | mean |diff| {f['diff'].abs().mean():.4f} | "
          f"max {f['diff'].max():+.3f} min {f['diff'].min():+.3f} | sales sum ratio {mix.sum() / best.sum():.4f}")
    print(f"[DIFF] D1 alone vs best: mean log diff {f['d1_minus_best'].mean():+.4f} | "
          f"sales sum ratio {np.where(zero, 0, np.expm1(d1)).sum() / best.sum():.4f}")
    by_date = f.groupby(f.date.dt.strftime("%m-%d"))["diff"].agg(["mean", lambda s: s.abs().mean()])
    by_date.columns = ["mean", "mean_abs"]
    by_store = f.groupby("store_nbr")["diff"].agg(["mean", lambda s: s.abs().mean()])
    by_store.columns = ["mean", "mean_abs"]
    log = ROOT / "results" / "per_group_logs" / "direct_model"
    log.mkdir(parents=True, exist_ok=True)
    by_date.to_csv(log / f"test_diff_by_date_{out.stem}.csv")
    by_store.to_csv(log / f"test_diff_by_store_{out.stem}.csv")
    print("\n[BY DATE]\n" + by_date.round(4).to_string())
    print("\n[BY STORE] top 8 by mean |diff|\n" + by_store.sort_values("mean_abs", ascending=False).head(8).round(4).to_string())
    print("[BY STORE] mean range", round(by_store["mean"].min(), 4), "~", round(by_store["mean"].max(), 4))


if __name__ == "__main__":
    main()
