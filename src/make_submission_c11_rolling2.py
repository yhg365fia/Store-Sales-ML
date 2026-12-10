"""C+11 + rolling candidate 2 submission (Kaggle submission is done by the user).

Steps (all in log1p space):
1. 80:20 base = submissions/submission_trial17_cv_family721_store80_family20_log_blend.csv (before Zero28).
2. C+11: Tweedie 10% in Trial17 slots.
   - C rows (non-CV store x Trial17-routed family, PLAYERS excluded): final = 0.9*base + 0.1*tw.
   - The 11 families (GROCERY II, GROCERY I, PRODUCE, EGGS, HOME CARE, DAIRY, FROZEN FOODS, PET SUPPLIES,
     CLEANING, BREAD/BAKERY, PERSONAL CARE) also get 0.9*T17 + 0.1*tw in every other Trial17 slot:
     store side (non-CV stores, weight 0.8) and family side (Trial17-routed families, weight 0.2).
     Trial17 test predictions: submissions/submission_base23_lag364_lag28_optuna_trial17_fulltrain_iter7418_...csv
     (identical to the Trial17 component inside the 80:20 file).
3. Rolling candidate 2 on the whole final prediction: final = 0.55*final + 0.20*roll(7,14) + 0.15*roll(28,56)
   + 0.10*roll(7,28). Rolling models: Base23 + two shift-16 rolling means (lag364/lag28 removed), TRIAL17 params.
4. Zero28 (28 zero days + promo-safe) last.

Test models are trained on all data up to 2017-08-15 with fixed iterations reused from Fold3 early stopping,
because the 16-day inner holdout before the test period is exactly Fold3:
Tweedie 3338, rolling 7·14 4581, 28·56 6087, 7·28 3235.

Run from the project root:  py -u "src/make_submission_c11_rolling2.py"
"""
import gc
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from experiment import forecast_promotion_mask, zero_mask  # noqa: E402

spec = importlib.util.spec_from_file_location("final_submission", ROOT / "src" / "final submission.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)

SUB = ROOT / "submissions"
BASE = SUB / "submission_trial17_cv_family721_store80_family20_log_blend.csv"
T17 = SUB / "submission_base23_lag364_lag28_optuna_trial17_fulltrain_iter7418_20261029_182655_492521.csv"
BEST = SUB / "submission_store80_family20_zero28_tweedie10_trial17rows_40stores_18fam_20261125_172202.csv"
CFG = ROOT / "results" / "trial17_cv_family721_oilraw_results" / "20261119_164707_823423" / "config.json"
CACHE = ROOT / "results" / "test_pred_cache"
F11 = ["GROCERY II", "GROCERY I", "PRODUCE", "EGGS", "HOME CARE", "DAIRY", "FROZEN FOODS", "PET SUPPLIES",
       "CLEANING", "BREAD/BAKERY", "PERSONAL CARE"]
ITERS = {(7, 14): 4581, (28, 56): 6087, (7, 28): 3235}
# --drop-closures: rolling models trained without the >=23-day store-closure rows (Exp 61);
# iterations = Fold3 early stopping of the closure-removed runs
DROP_CLOSURES = "--drop-closures" in sys.argv
if DROP_CLOSURES:
    ITERS = {(7, 14): 6183, (7, 28): 3654}
# --roll "7,14:0.075 7,28:0.075" overrides the default (candidate 2: 7·14 20%, 28·56 15%, 7·28 10%)
_spec = "7,14:0.20 28,56:0.15 7,28:0.10"
if "--roll" in sys.argv:
    _spec = sys.argv[sys.argv.index("--roll") + 1]
ROLL = {}
for _item in _spec.split():
    _w, _v = _item.split(":")
    _k = tuple(int(x) for x in _w.split(","))
    ROLL[_k] = (float(_v), ITERS[_k])
TWEEDIE_ITER = 3338
# --roll-exclude "GROCERY I|HOME CARE": families that keep the C+11 value (no rolling)
ROLL_EXCLUDE = sys.argv[sys.argv.index("--roll-exclude") + 1].split("|") if "--roll-exclude" in sys.argv else []
ROLL_SLOT = "--roll-slot" in sys.argv  # mix rolling only into the Trial17(+Tweedie) slots of the 80:20 blend
# --c11-drop-stores "18,25": inside C+11, on these stores only, replace each component (Trial17, Tweedie, CV, uplift)
# by its closure-removed version (Exp 62): final += weight x (drop - no-drop). Same iterations for both versions:
# Trial17 7418 / uplift 6000 (existing test files), Tweedie 3338 (cache), CV 4416 (Fold3 early; both versions trained).
C11_DROP_STORES = ([int(s) for s in sys.argv[sys.argv.index("--c11-drop-stores") + 1].split(",")]
                   if "--c11-drop-stores" in sys.argv else [])
UPLIFT_CSV = SUB / "trial17_family_uplift_6000_20261114_183126_451319" / "submission_trial17_family_uplift_6000.csv"
COMP_ITERS = {"t17": 7418, "tw": TWEEDIE_ITER, "uplift": 6000, "cv": 4416}
_tag = "_".join(f"{a}-{b}_{round(w * 100, 1):g}" for (a, b), (w, _) in ROLL.items())
if ROLL_EXCLUDE:
    _tag += f"_excl{len(ROLL_EXCLUDE)}fam"
if ROLL_SLOT:
    _tag += "_t17slot"
if DROP_CLOSURES:
    _tag += "_dropclos"
if C11_DROP_STORES:
    _tag += "_c11dropclos_s" + "-".join(map(str, C11_DROP_STORES))
OUT = SUB / (f"submission_store80_family20_c11_rolling_{_tag}_zero28_"
             + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")


def progress(n):
    def cb(env):
        if (env.iteration + 1) % 500 == 0:
            print(f"  iteration {env.iteration + 1}/{n}", flush=True)
    return cb


def fit_predict(xt, yt, xp, n_iter, extra=None):
    params = {**fs.PARAMS, **(extra or {}), "n_estimators": n_iter}
    model = lgb.LGBMRegressor(**params)
    model.fit(xt, yt, categorical_feature=fs.CATEGORICAL, callbacks=[progress(n_iter)])
    return np.asarray(model.predict(xp, num_iteration=n_iter), dtype=np.float64)


def main():
    os.chdir(ROOT)
    CACHE.mkdir(parents=True, exist_ok=True)
    from main import main as original_pipeline
    from feature_engineering import add_lag_features, add_rolling_features

    t0 = time.time()
    raw, original_test, _ = original_pipeline()
    train = fs.prepare_train(raw, add_lag_features)
    test = fs.prepare_test(original_test, train)
    del raw, original_test
    gc.collect()
    print(f"[DATA] train {len(train):,} test {len(test):,} | {time.time() - t0:.0f}s", flush=True)

    preds = {}
    # Tweedie (raw sales target)
    cache = CACHE / f"tweedie_iter{TWEEDIE_ITER}.npy"
    if cache.exists():
        preds["tw"] = np.load(cache)
        print(f"[TWEEDIE] cached {cache}", flush=True)
    else:
        xt, xp = fs.make_matrices(train, test, fs.BASE_FEATURES)
        t1 = time.time()
        print(f"[TWEEDIE] full train {TWEEDIE_ITER} iterations", flush=True)
        raw_pred = fit_predict(xt, train["sales"], xp, TWEEDIE_ITER,
                               {"objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "None"})
        preds["tw"] = np.log1p(np.clip(raw_pred, 0, None))
        np.save(cache, preds["tw"])
        print(f"[TWEEDIE] done {(time.time() - t1) / 60:.1f} min", flush=True)
        del xt, xp
        gc.collect()

    # Rolling models (Base23 + two shift-16 rolling means; test rows only see sales up to 2017-08-15)
    keys = ["date", "store_nbr", "family"]
    both = pd.concat([train[keys + ["sales"]], test[keys].assign(sales=np.nan)], ignore_index=True)
    for wins, (_, n_iter) in ROLL.items():
        tag = f"roll_{wins[0]}_{wins[1]}{'_dropclos' if DROP_CLOSURES else ''}_iter{n_iter}"
        cache = CACHE / f"{tag}.npy"
        if cache.exists():
            preds[wins] = np.load(cache)
            print(f"[ROLL {wins}] cached {cache}", flush=True)
            continue
        out = add_rolling_features(both, shift=16, windows=wins).sort_index()
        cols = [f"sales_rolling_mean_16_{w}" for w in wins]
        tr = train.copy()
        te = test.copy()
        for c in cols:
            tr[c] = out[c].iloc[:len(train)].to_numpy()
            te[c] = out[c].iloc[len(train):].to_numpy()
        assert te[cols].notna().mean().min() > 0.95, "test rolling features mostly missing"
        if DROP_CLOSURES:  # features computed on unchanged data; only the training rows are removed
            from modeling import closure_mask
            closed = closure_mask(tr)
            print(f"[ROLL {wins}] drop closure rows from train: {int(closed.sum()):,} / {len(tr):,}", flush=True)
            tr = tr.loc[~closed].copy()
        feats = fs.BASE23 + cols
        xt, xp = fs.make_matrices(tr, te, feats)
        t1 = time.time()
        print(f"[ROLL {wins}] full train {n_iter} iterations | features {len(feats)}", flush=True)
        preds[wins] = np.clip(fit_predict(xt, tr[fs.TARGET], xp, n_iter), 0, None)
        np.save(cache, preds[wins])
        print(f"[ROLL {wins}] done {(time.time() - t1) / 60:.1f} min", flush=True)
        del xt, xp, tr, te, out
        gc.collect()

    comps = {}  # name -> (no-drop, drop) test log predictions, test (prepare_test) order
    if C11_DROP_STORES:
        from modeling import closure_mask
        fs.add_family_uplift(train, test)
        cv_name = "store_sales_cv_28d"
        daily = train.groupby(["date", "store_nbr"], observed=True).sales.sum().unstack().asfreq("D")
        hist = daily.reindex(pd.date_range(daily.index.min(), fs.TEST_START)).shift(1).rolling(28, min_periods=28)
        cvt = hist.std(ddof=1).div(hist.mean().where(hist.mean() > 0))
        train[cv_name] = cvt.stack().reindex(pd.MultiIndex.from_frame(train[["date", "store_nbr"]])).to_numpy()
        test[cv_name] = test.store_nbr.map(cvt.loc[fs.TEST_START]).astype(float).to_numpy()
        print(f"[COMP] test CV non-null {test[cv_name].notna().mean():.3f}, uplift non-null "
              f"{test[fs.UPLIFT_FEATURE].notna().mean():.3f}", flush=True)
        closed = closure_mask(train)
        print(f"[COMP] closure rows removed from train: {int(closed.sum()):,} / {len(train):,}", flush=True)
        tw_extra = {"objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "None"}
        # no-drop versions are retrained with this same code (Tweedie no-drop = existing cache) so that
        # drop - no-drop differs only in the training rows
        jobs = [("t17", fs.BASE_FEATURES, None, True), ("tw", fs.BASE_FEATURES, tw_extra, True),
                ("uplift", fs.FEATURES, None, True), ("cv", fs.BASE_FEATURES + [cv_name], None, True),
                ("cv", fs.BASE_FEATURES + [cv_name], None, False), ("t17", fs.BASE_FEATURES, None, False),
                ("uplift", fs.FEATURES, None, False)]
        for name, feats, extra, drop in jobs:
            n_iter = COMP_ITERS[name]
            cache = CACHE / f"comp_{name}{'_dropclos' if drop else ''}_iter{n_iter}.npy"
            if cache.exists():
                pred = np.load(cache)
                print(f"[COMP {name} drop={drop}] cached {cache}", flush=True)
            else:
                tr = train.loc[~closed] if drop else train
                xt, xp = fs.make_matrices(tr, test, feats)
                t1 = time.time()
                print(f"[COMP {name} drop={drop}] full train {n_iter} iterations | features {len(feats)} | "
                      f"train {len(tr):,}", flush=True)
                if name == "tw":
                    pred = np.log1p(np.clip(fit_predict(xt, tr["sales"], xp, n_iter, extra), 0, None))
                else:
                    pred = np.clip(fit_predict(xt, tr[fs.TARGET], xp, n_iter), 0, None)
                np.save(cache, pred)
                print(f"[COMP {name} drop={drop}] done {(time.time() - t1) / 60:.1f} min", flush=True)
                del xt, xp
                gc.collect()
            comps.setdefault(name, {})["drop" if drop else "nodrop"] = pred

    # Assemble on test.csv order
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    test_raw = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    order = pd.Series(np.arange(len(test)), index=test["id"].to_numpy()).reindex(test_raw.id).to_numpy()
    base = pd.read_csv(BASE)
    t17 = pd.read_csv(T17)
    assert base.id.equals(test_raw.id) and t17.id.equals(test_raw.id)
    b = np.log1p(base.sales.to_numpy())
    T = np.log1p(t17.sales.to_numpy())
    tw = preds["tw"][order]
    sc = test_raw.store_nbr.isin(cfg["store_cv"]).to_numpy()
    fc = test_raw.family.isin(cfg["family_cv"]).to_numpy()
    fu = test_raw.family.isin(cfg["family_uplift"]).to_numpy()
    ex = test_raw.family.eq("PLAYERS AND ELECTRONICS").to_numpy()
    f11 = test_raw.family.isin(F11).to_numpy()
    t17fam = ~fc & ~fu
    creg = ~sc & t17fam & ~ex
    check = np.abs(b[creg] - T[creg]).max()
    assert check < 1e-9, f"80:20 C rows differ from Trial17: {check}"

    final = b.copy()
    final[creg] = 0.9 * b[creg] + 0.1 * tw[creg]
    d = 0.1 * (tw - T)  # Tweedie 10% inside a Trial17 slot
    store_slot = f11 & ~sc & ~t17fam          # non-CV store, store side, family not Trial17-routed
    fam_slot = f11 & sc & t17fam              # CV store, family side Trial17
    final[store_slot] += 0.8 * d[store_slot]
    final[fam_slot] += 0.2 * d[fam_slot]
    c11 = final.copy()

    if C11_DROP_STORES:
        from analyze_dropclos_models import weights
        U = np.log1p(pd.read_csv(UPLIFT_CSV).set_index("id").sales.reindex(test_raw.id).to_numpy())
        chk = ~sc & fu
        print(f"[CHECK] 80:20 non-CV-store uplift rows = 0.8 T17 + 0.2 uplift: max diff "
              f"{np.abs(b[chk] - (0.8 * T[chk] + 0.2 * U[chk])).max():.2e}", flush=True)
        for name, saved in [("t17", T), ("uplift", U)]:
            re_ = comps[name]["nodrop"][order]
            print(f"[CHECK] retrained no-drop {name} vs saved test file: mean |log diff| "
                  f"{np.abs(re_ - saved).mean():.5f}, corr {np.corrcoef(re_, saved)[0, 1]:.6f}", flush=True)
        comps["tw"]["nodrop"] = preds["tw"]
        w = weights(test_raw)
        key = {"t17": "trial17", "tw": "tweedie", "cv": "store_cv", "uplift": "family_uplift"}
        rows = test_raw.store_nbr.isin(C11_DROP_STORES).to_numpy()
        for name, v in comps.items():
            new = v["drop"][order]
            old = v["nodrop"][order]
            delta = np.where(rows, w[key[name]] * (new - old), 0.0)
            final += delta
            print(f"[C11 DROP {name}] stores {C11_DROP_STORES}: mean log change {delta[rows].mean():+.5f} | "
                  f"weight mean {w[key[name]][rows].mean():.3f} | comp diff mean {(new - old)[rows].mean():+.4f}",
                  flush=True)
        c11 = final.copy()

    roll_w = sum(w for w, _ in ROLL.values())
    roll_sum = sum(w * preds[k][order] for k, (w, _) in ROLL.items())
    if ROLL_SLOT:
        # mix rolling only inside the Trial17(+Tweedie) slots before the 80:20 blend:
        # slot' = (1 - roll_w) * slot + roll_sum, slot = Trial17 (+10% Tweedie where C+11 applies)
        tw_rows = creg | ((f11 & ~ex))
        slot = np.where(tw_rows, 0.9 * T + 0.1 * tw, T)
        delta = roll_sum - roll_w * slot
        mixed = final + 0.8 * np.where(~sc, delta, 0) + 0.2 * np.where(t17fam, delta, 0)
    else:
        mixed = (1 - roll_w) * final + roll_sum
    keep = test_raw.family.isin(ROLL_EXCLUDE).to_numpy()
    final = np.where(keep, final, mixed)
    print(f"[ROLL] excluded families {ROLL_EXCLUDE} -> {int(keep.sum())} rows keep C+11", flush=True)

    hist = pd.read_csv(ROOT / "data" / "train.csv", usecols=keys + ["sales"], parse_dates=["date"])
    zero, _ = zero_mask(hist, test_raw, test_raw.date.min(), 28)
    promo, _ = forecast_promotion_mask(test_raw)
    zm = np.asarray(zero & ~promo)
    out = base.copy()
    out["sales"] = np.where(zm, 0.0, np.expm1(np.clip(final, 0, None)))
    assert len(out) == 28512 and out.id.equals(test_raw.id)
    assert out.sales.notna().all() and out.sales.ge(0).all() and np.isfinite(out.sales).all()
    out.to_csv(OUT, index=False)

    best = pd.read_csv(BEST)
    c11_sales = np.where(zm, 0.0, np.expm1(np.clip(c11, 0, None)))
    dl = np.log1p(out.sales) - np.log1p(best.sales)
    print(f"[CHECK] rows {len(out)} | zero28 rows {int(zm.sum())} | C rows {int(creg.sum())} | "
          f"11-family extra store-side rows {int(store_slot.sum())}, family-side rows {int(fam_slot.sum())}")
    print(f"[CHECK] C+11 vs current best (C): changed rows {int((~np.isclose(c11_sales, best.sales)).sum())}, "
          f"mean log diff {np.mean(np.log1p(c11_sales) - np.log1p(best.sales)):+.5f}")
    print(f"[CHECK] final vs current best: mean sales {best.sales.mean():.3f} -> {out.sales.mean():.3f} | "
          f"mean log diff {dl.mean():+.5f} | max |log diff| {np.abs(dl).max():.4f}")
    meta = {"weights": {**{f"rolling_{a}_{b_}": w for (a, b_), (w, _) in ROLL.items()}, "base_c11": 1 - sum(w for w, _ in ROLL.values())},
            "iterations": {"tweedie": TWEEDIE_ITER, **{f"rolling_{a}_{b_}": n for (a, b_), (_, n) in ROLL.items()}},
            "iterations_source": "Fold3 early stopping (inner holdout before test == Fold3)",
            "families_11": F11, "rolling_excluded_families": ROLL_EXCLUDE, "rolling_in_trial17_slots_only": ROLL_SLOT, "zero28_rows": int(zm.sum())}
    OUT.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
