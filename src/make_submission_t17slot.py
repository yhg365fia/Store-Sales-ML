"""0.40992 configuration with the C+11 Trial17 component moved toward an A/B Trial17 variant (test files).

Variant test model = Trial17 (25 features, final-submission params, 7418 iterations = Trial17's F2/F3 mean, which the
variants shared via --same-iter) with one training change: A2 = sample weight w on the last 365 days before the
cutoff (2017-08-15), A1 = training rows from a start date. Closure rows are not dropped (same as the validation runs
and as the no-drop Trial17 test cache comp_t17_iter7418.npy, the reference).
C+11 Trial17 slot: C+11' = C+11 + a * w_trial17 * (variant - Trial17), then the 0.40992 blend, Zero28 last.

Run from the project root:  py -u src/make_submission_t17slot.py
"""
import gc
import sys
import time
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd

from analyze_dropclos_models import weights
from experiment import forecast_promotion_mask, zero_mask
from make_submission_direct import BEST, CACHE, ROOT, SUB, fs
from make_submission_direct_slots import EXCL

N_ITER = 7418
JOBS = {"a2w20": {"weight": 2.0, "share": 1.0, "label": "A2w2.0_t17slot100"},
        "a1s2015": {"start": "2015-01-01", "share": 0.6, "label": "A1-2015_t17slot60"}}
BASE040992 = SUB / "submission_best041339_d1-15_r714-45_r728-0_zero28_20261207_154642.csv"


def main():
    jobs = sys.argv[1:] or list(JOBS)
    test_raw = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    preds = {}
    need = [j for j in jobs if not (CACHE / f"comp_t17_{j}_iter{N_ITER}.npy").exists()]
    if need:
        from main import main as original_pipeline
        from feature_engineering import add_lag_features
        t0 = time.time()
        raw, original_test, _ = original_pipeline()
        train = fs.prepare_train(raw, add_lag_features)
        test = fs.prepare_test(original_test, train)
        del raw, original_test
        gc.collect()
        print(f"[DATA] train {len(train):,} test {len(test):,} | {time.time() - t0:.0f}s", flush=True)
        order = pd.Series(np.arange(len(test)), index=test["id"].to_numpy()).reindex(test_raw.id).to_numpy()
        np.save(CACHE / "test_prepare_order.npy", order)
    for j in jobs:
        cache = CACHE / f"comp_t17_{j}_iter{N_ITER}.npy"
        if cache.exists():
            preds[j] = np.load(cache)
            print(f"[{j}] cached {cache}", flush=True)
            continue
        cfg = JOBS[j]
        tr = train
        if "start" in cfg:
            tr = train.loc[train["date"] >= pd.Timestamp(cfg["start"])]
        w = None
        if "weight" in cfg:
            cutoff = tr["date"].max()
            recent = (tr["date"] > cutoff - pd.Timedelta(days=365)).to_numpy()
            w = np.where(recent, cfg["weight"], 1.0)
            print(f"[{j}] recent-365d weight {cfg['weight']}: {int(recent.sum()):,} / {len(tr):,} rows", flush=True)
        xt, xp = fs.make_matrices(tr, test, fs.BASE_FEATURES)
        t1 = time.time()
        print(f"[{j}] train {len(tr):,} rows from {tr['date'].min().date()} | fixed {N_ITER} iterations", flush=True)

        def cb(env, t1=t1):
            if (env.iteration + 1) % 500 == 0 or env.iteration + 1 == N_ITER:
                print(f"  [{j}] iteration {env.iteration + 1}/{N_ITER} | {(time.time() - t1) / 60:.1f} min", flush=True)

        model = lgb.LGBMRegressor(**{**fs.PARAMS, "n_estimators": N_ITER})
        model.fit(xt, tr[fs.TARGET], sample_weight=w, categorical_feature=fs.CATEGORICAL, callbacks=[cb])
        preds[j] = np.clip(model.predict(xp, num_iteration=N_ITER), 0, None)
        np.save(cache, preds[j])
        print(f"[{j}] done {(time.time() - t1) / 60:.1f} min", flush=True)
        del xt, xp, model
        gc.collect()

    order = np.load(CACHE / "test_prepare_order.npy")
    T = np.load(CACHE / f"comp_t17_iter{N_ITER}.npy")[order]
    best = pd.read_csv(BEST)
    B = np.log1p(best.sales.to_numpy())
    r714 = np.load(CACHE / "roll_7_14_dropclos_iter6183.npy")
    r728 = np.load(CACHE / "roll_7_28_dropclos_iter3654.npy")
    te = test_raw.sort_values(["store_nbr", "family", "date"], kind="mergesort")
    d1 = pd.Series(np.clip(np.load(CACHE / "direct_d1_iter948.npy"), 0, None), index=te.id.to_numpy()).reindex(test_raw.id).to_numpy()
    hist = pd.read_csv(ROOT / "data" / "train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])
    zero, _ = zero_mask(hist, test_raw, test_raw.date.min(), 28)
    promo, _ = forecast_promotion_mask(test_raw)
    zm = np.asarray(zero & ~promo, bool)
    keep = test_raw.family.isin(EXCL).to_numpy()
    c11 = np.where(keep, B, (B - 0.45 * r714 - 0.20 * r728) / 0.35)
    wt = weights(test_raw)["trial17"]

    def blend(c):
        p = np.where(keep, 0.85 * c + 0.15 * d1, 0.40 * c + 0.45 * r714 + 0.15 * d1)
        return np.where(zm, 0.0, np.expm1(np.clip(p, 0, None)))

    base = pd.read_csv(BASE040992)
    assert np.abs(blend(c11) - base.sales.to_numpy()).max() < 1e-6, "0.40992 file not reproduced"
    B2 = np.log1p(base.sales.to_numpy())
    print(f"[CHECK] 0.40992 file reproduced | Trial17 slot weight mean {wt.mean():.3f}", flush=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for j in jobs:
        cfg = JOBS[j]
        X = preds[j][order]
        print(f"\n[{j}] variant - Trial17 (test, log): mean {np.mean(X - T):+.4f} | mean |diff| {np.mean(np.abs(X - T)):.4f}")
        sales = blend(c11 + cfg["share"] * wt * (X - T))
        out = SUB / f"submission_best040992_{cfg['label']}_zero28_{ts}.csv"
        pd.DataFrame({"id": test_raw.id, "sales": sales}).to_csv(out, index=False)
        f = test_raw[["date", "store_nbr"]].copy()
        f["diff"] = np.log1p(sales) - B2
        by_date = f.groupby(f.date.dt.strftime("%m-%d"))["diff"].mean()
        by_store = f.groupby("store_nbr")["diff"].mean().sort_values()
        print(f"[{j}] {out.name}\n  vs 0.40992: mean log diff {f['diff'].mean():+.4f} | mean |diff| "
              f"{f['diff'].abs().mean():.4f} | range {f['diff'].min():+.3f} ~ {f['diff'].max():+.3f} | sales sum ratio "
              f"{sales.sum() / base.sales.sum():.4f}")
        print("  by date: " + " ".join(f"{k} {v:+.4f}" for k, v in by_date.items()))
        print("  stores lowest: " + ", ".join(f"{k} {v:+.4f}" for k, v in by_store.head(4).items())
              + " | highest: " + ", ".join(f"{k} {v:+.4f}" for k, v in by_store.tail(4)[::-1].items()))


if __name__ == "__main__":
    main()
