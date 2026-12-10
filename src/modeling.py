"""Fold 2/3 ablations against Trial17 on all stores and families."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = (
    PROJECT_ROOT / "results" / "trial17_store_cv_28d_results" / "20261110_192821_456115"
)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from main import main as original_pipeline
from feature_engineering import add_lag_features


BASE23 = [
    "store_nbr", "family", "city", "state", "type", "cluster",
    "year", "month", "day", "dayofweek", "is_weekend",
    "onpromotion", "is_promotion", "holiday_count",
    "event_christmas", "event_new_year", "event_carnival",
    "event_mothers_day", "event_independence_day",
    "event_city_foundation", "event_good_friday",
    "event_labor_day", "event_other",
]
LAGS = (364, 28)
BASE_FEATURES = BASE23 + ["sales_lag_364", "sales_lag_28"]
RATIO_FEATURE = "store_sales_mean_ratio_7d_28d"
FAMILY_UPLIFT = "family_sales_uplift_7d_prev21d"
CATEGORICAL = ["store_nbr", "family", "city", "state", "type", "cluster"]
KEYS = ["store_nbr", "family"]
ROW_KEYS = ["date"] + KEYS
TARGET = "sales_log"
EXPECTED_FAMILIES = 33
EXPECTED_STORES = 54
EXPECTED_ROWS = 3_008_016
EXPECTED_VALID_ROWS = 28_512
MAX_ESTIMATORS = 8000
EARLY_STOPPING_ROUNDS = 150

EXPERIMENTS = {
    "store_ratio_only": [RATIO_FEATURE],
    "family_uplift_only": [FAMILY_UPLIFT],
    "store_ratio_and_family_uplift": [RATIO_FEATURE, FAMILY_UPLIFT],
}
FEATURE_SETS = {model: BASE_FEATURES + added_features for model, added_features in EXPERIMENTS.items()}
SUBMISSION_STORES = {4, 9, 11, 18, 21, 25, 31, 37, 47, 51, 52}

TRIAL17_PARAMS = {
    "boosting_type": "gbdt",
    "objective": "regression",
    "learning_rate": 0.023127655409786754,
    "n_estimators": 8000,
    "num_leaves": 127,
    "max_depth": -1,
    "min_child_samples": 50,
    "min_split_gain": 0.0,
    "subsample": 0.7742745551930794,
    "subsample_freq": 1,
    "colsample_bytree": 0.9621753805232081,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "metric": "rmse",  # unchanged: un-clipped log RMSE for early stopping
    "importance_type": "split",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

SPECS = {
    "fold2": {
        "train_end": "2017-07-14",
        "valid_start": "2017-07-15",
        "valid_end": "2017-07-30",
    },
    "fold3": {
        "train_end": "2017-07-30",
        "valid_start": "2017-07-31",
        "valid_end": "2017-08-15",
    },
}


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def save_model(model: lgb.LGBMRegressor, path: Path) -> None:
    """Save only the best boosting iterations (same as source script)."""
    temp = path.with_suffix(".txt.tmp")
    best_iteration = int(model.best_iteration_)
    content = model.booster_.model_to_string(num_iteration=best_iteration)
    temp.write_text(content, encoding="utf-8")
    restored = lgb.Booster(model_str=temp.read_text(encoding="utf-8"))
    if restored.num_trees() != best_iteration:
        raise ValueError("Saved LightGBM model iteration count mismatch")
    temp.replace(path)


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "sales"] + BASE23
    absent = [col for col in required if col not in raw.columns]
    if absent:
        raise ValueError(f"Required original main.py columns missing: {absent}")

    df = raw.loc[:, required].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["sales"] = pd.to_numeric(df["sales"])

    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Unexpected restored rows: {len(df):,} (expected {EXPECTED_ROWS:,})")
    if (df["date"].min() != pd.Timestamp("2013-01-01") or
            df["date"].max() != pd.Timestamp("2017-08-15")):
        raise ValueError("Unexpected restored training date range")
    if df.duplicated(KEYS + ["date"]).any():
        raise ValueError("Duplicate store/family/date in preprocessed data")
    if df[BASE23].isna().any().any():
        raise ValueError("Unexpected NaNs in Base23 columns")
    if df["family"].nunique() != EXPECTED_FAMILIES:
        raise ValueError(f"Expected {EXPECTED_FAMILIES} families")
    if df["sales"].isna().any() or (df["sales"] < 0).any():
        raise ValueError("Sales must be present and nonnegative")

    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    df = add_lag_features(df, lags=LAGS)  # EXACT ORIGINAL function
    for lag in LAGS:
        if f"sales_lag_{lag}" not in df.columns:
            raise ValueError(f"Lag{lag} not created by feature_engineering.py")

    df[TARGET] = np.log1p(df["sales"])
    if len(BASE_FEATURES) != 25:
        raise AssertionError("Expected 25 Trial17 features")
    return df


def add_store_sales_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Return store ratios indexed by the first day excluded from the history."""
    last_train_end = max(pd.Timestamp(spec["train_end"]) for spec in SPECS.values())
    history = df.loc[df["date"].le(last_train_end), ["date", "store_nbr", "sales"]]
    grouped = history.groupby(["date", "store_nbr"], observed=True)["sales"]
    if not grouped.size().eq(EXPECTED_FAMILIES).all():
        raise ValueError("Store sales totals require one row per family and date")
    totals = grouped.sum().unstack("store_nbr")
    dates = pd.date_range(totals.index.min(), last_train_end + pd.Timedelta(days=1))
    history_only = totals.reindex(dates).shift(1)

    mean_7d = history_only.rolling(7, min_periods=7).mean()
    mean_28d = history_only.rolling(28, min_periods=28).mean()
    ratio = (mean_7d / mean_28d.where(mean_28d.gt(0))) - 1
    by_date_store = ratio.rename_axis(index="date", columns="store_nbr").stack()
    keys = pd.MultiIndex.from_frame(df[["date", "store_nbr"]])
    df[RATIO_FEATURE] = by_date_store.reindex(keys).to_numpy(dtype=np.float64)
    return ratio


def add_family_sales_uplift(df: pd.DataFrame) -> pd.DataFrame:
    """Return family uplift indexed by the first day excluded from its history."""
    last_train_end = max(pd.Timestamp(spec["train_end"]) for spec in SPECS.values())
    history = df.loc[df["date"].le(last_train_end), ["date", "family", "sales"]]
    grouped = history.groupby(["date", "family"], observed=True)["sales"]
    if not grouped.size().eq(EXPECTED_STORES).all():
        raise ValueError("Family sales totals require one row per store and date")
    totals = grouped.sum().unstack("family")
    dates = pd.date_range(totals.index.min(), last_train_end + pd.Timedelta(days=1))
    totals = totals.reindex(dates)

    recent_7d = totals.shift(1).rolling(7, min_periods=7).mean()
    previous_21d = totals.shift(8).rolling(21, min_periods=21).mean()
    uplift = np.log1p(recent_7d) - np.log1p(previous_21d)
    by_date_family = uplift.rename_axis(index="date", columns="family").stack()
    keys = pd.MultiIndex.from_frame(df[["date", "family"]])
    df[FAMILY_UPLIFT] = by_date_family.reindex(keys).to_numpy(dtype=np.float64)
    return uplift


def make_split(
    df: pd.DataFrame, spec: dict, store_ratio: pd.DataFrame, family_uplift: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.Timestamp(spec["train_end"])
    start = pd.Timestamp(spec["valid_start"])
    end = pd.Timestamp(spec["valid_end"])
    if start != cutoff + pd.Timedelta(days=1) or (end - start).days + 1 != 16:
        raise ValueError("Invalid expanding-window 16-day validation")

    train = df.loc[df["date"] <= cutoff]
    valid = df.loc[df["date"].between(start, end)].copy()
    if len(valid) != EXPECTED_VALID_ROWS or valid["family"].nunique() != EXPECTED_FAMILIES:
        raise ValueError("Invalid validation row count or missing families")

    for lag in LAGS:
        name = f"sales_lag_{lag}"
        if end - pd.Timedelta(days=lag) > cutoff:
            raise ValueError(f"Validation {name} would leak validation target sales")
        if valid[name].isna().any():
            raise ValueError(f"Missing validation {name}")

    valid[RATIO_FEATURE] = valid["store_nbr"].map(store_ratio.loc[start]).to_numpy(dtype=np.float64)
    valid[FAMILY_UPLIFT] = valid["family"].map(family_uplift.loc[start]).to_numpy(dtype=np.float64)
    return train, valid


def make_matrices(
    train: pd.DataFrame, valid: pd.DataFrame, features: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    xt = train[features].copy()
    xv = valid[features].copy()
    for col in CATEGORICAL:
        categories = pd.Index(train[col].dropna().unique())
        xt[col] = pd.Categorical(xt[col], categories=categories)
        xv[col] = pd.Categorical(xv[col], categories=categories)
        if xv[col].isna().any():
            raise ValueError(f"Unknown categorical levels in validation: {col}")
    if any("oil" in name.lower() or "dcoil" in name.lower() for name in features):
        raise AssertionError("Oil feature included unexpectedly")
    if any("promo_high_response" in name for name in features):
        raise AssertionError("promo_high_response is NOT allowed")
    return xt, xv


def metrics(y_sales: np.ndarray, pred_log: np.ndarray) -> dict:
    y = np.asarray(y_sales, dtype=np.float64)
    p = np.asarray(pred_log, dtype=np.float64)
    if len(y) == 0 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid data to score")
    if (y < 0).any():
        raise ValueError("Negative true sales")
    true_log = np.log1p(y)
    clipped_log = np.maximum(p, 0.0)
    error = clipped_log - true_log  # positive=overprediction, negative=underprediction
    return {
        "n_rows": len(y),
        "rmsle": float(np.sqrt(np.mean(error ** 2))),
        "mean_log_error": float(np.mean(error)),
        "rmse_log_unclipped": float(np.sqrt(np.mean((p - true_log) ** 2))),
    }


def progress(env) -> None:
    step = env.iteration + 1
    if step % 500 == 0:
        print(f"  iteration {step}/{env.end_iteration}", flush=True)


def train_one(
    train: pd.DataFrame, valid: pd.DataFrame,
    fold: str, model_name: str, output: Path,
    save_models: bool = True,
) -> tuple[np.ndarray, dict]:
    features = FEATURE_SETS[model_name]
    xt, xv = make_matrices(train, valid, features)
    print(f"\n[{fold.upper()} / {model_name}] "
          f"train={len(train):,}, valid={len(valid):,}, features={len(features)}",
          flush=True)

    model = lgb.LGBMRegressor(**TRIAL17_PARAMS)
    model.fit(
        xt,
        train[TARGET],
        eval_set=[(xv, valid[TARGET])],
        eval_names=["valid"],
        eval_metric="rmse",  # UNCLIPPED log RMSE, original early stopping
        categorical_feature=CATEGORICAL,
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=EARLY_STOPPING_ROUNDS,
                first_metric_only=True, verbose=True,
            ),
            progress,
        ],
    )

    best = int(model.best_iteration_)
    if not 1 <= best <= MAX_ESTIMATORS:
        raise ValueError(f"Invalid best_iteration_ for {fold} {model_name}: {best}")
    pred_log = np.asarray(model.predict(xv, num_iteration=best), dtype=np.float64)
    scored = metrics(valid["sales"].to_numpy(), pred_log)
    result = {
        "fold": fold,
        "model": model_name,
        "n_features": len(features),
        "n_train": len(train),
        "n_valid": len(valid),
        "best_iteration": best,
        **scored,
    }
    print(f"[RESULT] best_iteration={best}; "
          f"RMSLE={scored['rmsle']:.6f}; "
          f"mean_log_error={scored['mean_log_error']:+.6f}; "
          f"raw_log_RMSE={scored['rmse_log_unclipped']:.6f}", flush=True)
    if best > MAX_ESTIMATORS - EARLY_STOPPING_ROUNDS:
        print("[NOTE] Best iteration is near max rounds", flush=True)

    if save_models:
        save_model(model, output / f"{fold}_{model_name}_model.txt")

    importance = pd.DataFrame({
        "feature": features,
        "gain": model.booster_.feature_importance("gain"),
        "split": model.booster_.feature_importance("split"),
    })
    save_csv(importance.sort_values("gain", ascending=False),
             output / f"{fold}_{model_name}_importance.csv")

    del xt, xv, model, importance
    gc.collect()
    return pred_log, result


def scored_pair(
    y: np.ndarray, b: np.ndarray, e: np.ndarray, fold: str, **labels
) -> dict:
    base = metrics(y, b)
    exp = metrics(y, e)
    return {
        "fold": fold,
        **labels,
        "n_rows": len(y),
        "baseline_rmsle": base["rmsle"],
        "experiment_rmsle": exp["rmsle"],
        "delta_rmsle": exp["rmsle"] - base["rmsle"],
        "improvement_rmsle": base["rmsle"] - exp["rmsle"],
        "baseline_mean_log_error": base["mean_log_error"],
        "experiment_mean_log_error": exp["mean_log_error"],
        "delta_mean_log_error": exp["mean_log_error"] - base["mean_log_error"],
        "delta_abs_mean_log_error": abs(exp["mean_log_error"]) - abs(base["mean_log_error"]),
    }


def row_group_report(
    valid: pd.DataFrame, base: np.ndarray, exp: np.ndarray,
    fold: str, column: str,
) -> pd.DataFrame:
    """Position-safe group evaluation (same samples for baseline and test)."""
    actual = valid["sales"].to_numpy(dtype=np.float64)
    groups = valid.groupby(column, sort=True, observed=True).indices
    out = []
    for label, indices in groups.items():
        i = np.asarray(indices, dtype=np.int64)
        out.append(scored_pair(actual[i], base[i], exp[i], fold, **{column: label}))
    return pd.DataFrame(out)


def load_trial17_predictions(
    valid: pd.DataFrame, fold: str, reference_dir: Path, reference_scores: pd.DataFrame,
) -> tuple[np.ndarray, dict]:
    path = reference_dir / f"{fold}_paired_predictions.csv"
    checked_columns = ["sales", "onpromotion"]
    columns = ROW_KEYS + checked_columns + ["baseline_pred_log_unclipped"]
    saved = pd.read_csv(path, usecols=columns, parse_dates=["date"])
    if len(saved) != len(valid) or saved.duplicated(ROW_KEYS).any():
        raise ValueError(f"Invalid Trial17 prediction keys: {path}")
    saved = saved.set_index(ROW_KEYS).reindex(pd.MultiIndex.from_frame(valid[ROW_KEYS]))
    for col in checked_columns:
        if not np.allclose(saved[col], valid[col], rtol=1e-12, atol=1e-12):
            raise ValueError(f"Trial17 predictions disagree with current {col}: {path}")
    pred = saved["baseline_pred_log_unclipped"].to_numpy(dtype=np.float64)
    scored = metrics(valid["sales"].to_numpy(), pred)
    reference = reference_scores.loc[fold]
    if not np.isclose(scored["rmsle"], reference["rmsle"], rtol=0, atol=1e-10):
        raise ValueError(f"Saved predictions do not reproduce the Trial17 RMSLE: {path}")
    return pred, {**reference.to_dict(), **scored, "fold": fold, "model": "trial17"}


RF_REFERENCE = PROJECT_ROOT / "results/trial17_cv_family721_oilraw_results/20261119_164707_823423"
CV = "store_sales_cv_28d"
FEATURES = BASE_FEATURES + [CV]
CANDIDATE_WEIGHT = 0.10


def routing(ref, cfg):
    store = ref.store_nbr.isin(cfg["store_cv"])
    family = ref.family.isin(cfg["family_cv"])
    uplift = ref.family.isin(cfg["family_uplift"])
    sw, fw = cfg["store_weight"], cfg["family_weight"]
    store_pred = np.where(store, ref.cv, ref.trial17)
    family_pred = np.select([family, uplift], [ref.cv, ref.uplift], default=ref.trial17)
    baseline = sw * np.log1p(store_pred) + fw * np.log1p(family_pred)
    np.testing.assert_allclose(baseline, np.log1p(ref.blend_original), atol=1e-9)
    return baseline, sw * store.astype(float) + fw * family.astype(float)


def make_ridge(features):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = [col for col in features if col not in CATEGORICAL]
    numeric_steps = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(with_mean=False),
    )
    preprocess = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CATEGORICAL),
            ("numeric", numeric_steps, numeric),
        ],
        sparse_threshold=1.0,
    )
    return make_pipeline(preprocess, Ridge(alpha=1.0, solver="lsqr", tol=1e-5))


def candidate_log_predictions(method, train, valid, fold):
    print(f"[{fold}] {method.upper()} | {len(train):,} training rows", flush=True)
    if method == "ridge":
        estimator = make_ridge(FEATURES)
        estimator.fit(train[FEATURES], train[TARGET])
        prediction = estimator.predict(valid[FEATURES])
        if not np.isfinite(prediction).all():
            raise ValueError(f"{fold}: nonfinite Ridge prediction")
        return prediction.clip(min=0)

    from sklearn.ensemble import RandomForestRegressor
    x, v = train[FEATURES].copy(), valid[FEATURES].copy()
    for col in CATEGORICAL:
        levels = pd.Index(train[col].dropna().unique())
        x[col] = pd.Categorical(x[col], categories=levels).codes
        v[col] = pd.Categorical(v[col], categories=levels).codes
    # Missing historical lags/CV use -1; observed sales lags and CV are nonnegative.
    rf = RandomForestRegressor(
        n_estimators=300, max_depth=None, min_samples_leaf=30,
        max_features=0.5, max_samples=0.3, random_state=42, n_jobs=-1,
    )
    print(f"{fold}: training RF on {len(train):,} rows", flush=True)
    rf.fit(x.fillna(-1).to_numpy(dtype=np.float32), train[TARGET])
    return rf.predict(v.fillna(-1).to_numpy(dtype=np.float32)).clip(min=0)


def run_candidate_fold23(method, reference_dir, output_dir, check_only):
    os.chdir(PROJECT_ROOT)
    cfg = json.loads((reference_dir / "config.json").read_text(encoding="utf-8-sig"))
    refs = {}
    for fold in SPECS:
        ref = pd.read_csv(reference_dir / f"{fold}_predictions.csv", parse_dates=["date"])
        routing(ref, cfg)
        if len(ref) != EXPECTED_VALID_ROWS or ref.family.nunique() != EXPECTED_FAMILIES:
            raise ValueError(f"{fold}: incomplete all-family reference")
        refs[fold] = ref
    if check_only:
        print("Fold 2/3 references and original routing verified.")
        return

    raw, test, holidays = original_pipeline()
    del test, holidays
    df = prepare_features(raw)
    del raw
    gc.collect()
    daily = df.groupby(["date", "store_nbr"], observed=True).sales.sum().unstack()
    daily = daily.asfreq("D")
    history = daily.shift(1).rolling(28, min_periods=28)
    mean = history.mean()
    cv = history.std(ddof=1).div(mean.where(mean > 0))
    keys = pd.MultiIndex.from_frame(df[["date", "store_nbr"]])
    df[CV] = cv.stack().reindex(keys).to_numpy()

    output = output_dir or PROJECT_ROOT / f"results/{method}_cv_fold23" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    scores = []
    for fold, spec in SPECS.items():
        train = df.loc[df.date <= spec["train_end"]]
        valid = df.loc[df.date.between(spec["valid_start"], spec["valid_end"])].copy()
        valid[CV] = valid.store_nbr.map(cv.loc[spec["valid_start"]]).astype(float)
        ref = valid[ROW_KEYS + ["sales"]].merge(
            refs[fold], on=ROW_KEYS, how="left", validate="one_to_one",
            suffixes=("_pipeline", ""), sort=False,
        )
        assert len(ref) == len(refs[fold]) == EXPECTED_VALID_ROWS
        np.testing.assert_allclose(ref.sales, ref.sales_pipeline)
        baseline, cv_share = routing(ref, cfg)

        candidate_log = candidate_log_predictions(method, train, valid, fold)
        cv_log = np.log1p(ref.cv)
        mixed_cv = cv_log + CANDIDATE_WEIGHT * (candidate_log - cv_log)
        mixed_final = baseline + cv_share * (mixed_cv - cv_log)
        actual = np.log1p(ref.sales)
        for scope, mask, before, after in [
            (f"{method}_only_all_rows_vs_cv", np.ones(len(ref), dtype=bool), cv_log, candidate_log),
            (f"{method}_only_all_rows_vs_final", np.ones(len(ref), dtype=bool), baseline, candidate_log),
            ("cv_component", cv_share > 0, cv_log, mixed_cv),
            ("final_all_rows", np.ones(len(ref), dtype=bool), baseline, mixed_final),
        ]:
            old = np.sqrt(np.mean((before[mask] - actual[mask]) ** 2))
            new = np.sqrt(np.mean((after[mask] - actual[mask]) ** 2))
            scores.append(dict(fold=fold, scope=scope, rows=int(mask.sum()),
                               baseline_rmsle=old, candidate_rmsle=new, delta=new-old))
        pred = ref[ROW_KEYS + ["sales", "cv", "blend_original"]].copy()
        pred["cv_share"] = cv_share
        pred[f"{method}_sales"] = np.expm1(candidate_log)
        pred[f"final_{method}_blend"] = np.expm1(mixed_final)
        save_csv(pred, output / f"{fold}_predictions.csv")
        save_csv(pd.DataFrame(scores), output / "scores.csv")
        del train, valid
        gc.collect()
    print(pd.DataFrame(scores).to_string(index=False))
    print(output)



def rmsle_raw_eval(y_true, y_pred):
    """Custom eval for raw-sales objectives (tweedie): RMSLE of the transformed prediction."""
    err = np.log1p(np.clip(y_true, 0, None)) - np.log1p(np.clip(y_pred, 0, None))
    return "rmsle", float(np.sqrt(np.mean(err ** 2))), False


def fit_fixed_or_early(xt, yt, xv, yv, n_iter=None, extra_params=None, init=None, init_v=None, eval_metric="rmse",
                       weight=None):
    """n_iter=None: early stopping on (xv, yv). Otherwise fixed n_iter rounds (valid only logged).
    init/init_v: optional base-margin (e.g. Ridge log prediction); returned prediction includes it."""
    params = {**TRIAL17_PARAMS, **(extra_params or {})}
    callbacks = [lgb.log_evaluation(500)]
    if n_iter is None:
        callbacks.insert(0, lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False))
    else:
        params["n_estimators"] = int(n_iter)
    model = lgb.LGBMRegressor(**params)
    model.fit(xt, yt, sample_weight=weight, init_score=init, eval_set=[(xv, yv)], eval_names=["valid"], eval_metric=eval_metric,
              eval_init_score=None if init_v is None else [init_v],
              categorical_feature=CATEGORICAL, callbacks=callbacks)
    best = int(n_iter) if n_iter is not None else int(model.best_iteration_ or MAX_ESTIMATORS)
    pred = model.predict(xv, num_iteration=best)
    return (pred if init_v is None else pred + init_v), best


NN_PARAMS = {"hidden": (256, 128, 64), "lr": 1e-3, "batch": 1024, "alpha": 1e-5, "max_epochs": 40, "patience": 5,
             "seed": 42}


def fit_nn_fixed_or_early(xt, yt, xv, yv, n_epochs=None, nn=None):
    """Tabular MLP (sklearn, adam) in place of LightGBM for the direct model. Same matrices as make_matrices:
    categoricals one-hot (levels of train), numerics median-filled (+ missing flag) and standardized (train stats,
    clipped to +-10), target standardized. n_epochs=None: early stopping on (xv, yv) RMSLE (patience), prediction
    of the best epoch; otherwise fixed n_epochs. Returns (log prediction, epochs)."""
    import time
    from sklearn.neural_network import MLPRegressor
    cfg = {**NN_PARAMS, **(nn or {})}
    num = [c for c in xt.columns if c not in CATEGORICAL]
    med = xt[num].median()
    miss = [c for c in num if xt[c].isna().any() or xv[c].isna().any()]

    def design(x):
        parts = [pd.get_dummies(x[c], prefix=c, dtype=np.float32) for c in CATEGORICAL]  # categories fixed by make_matrices
        z = x[num].fillna(med).astype(np.float32)
        parts += [z, x[miss].isna().astype(np.float32).add_suffix("_na")]
        return pd.concat(parts, axis=1)

    dt, dv = design(xt), design(xv)
    zcols = num
    mu, sd = dt[zcols].mean(), dt[zcols].std().replace(0, 1)
    dt[zcols] = ((dt[zcols] - mu) / sd).clip(-10, 10)
    dv[zcols] = ((dv[zcols] - mu) / sd).clip(-10, 10)
    Xt, Xv = dt.to_numpy(np.float32), dv.to_numpy(np.float32)
    ym, ys = float(np.mean(yt)), float(np.std(yt))
    Yt = ((np.asarray(yt, np.float64) - ym) / ys).astype(np.float32)
    yv_log = np.asarray(yv, np.float64)
    model = MLPRegressor(hidden_layer_sizes=cfg["hidden"], learning_rate_init=cfg["lr"], batch_size=cfg["batch"],
                         alpha=cfg["alpha"], random_state=cfg["seed"], shuffle=True)
    n_max = cfg["max_epochs"] if n_epochs is None else int(n_epochs)
    best, best_ep, best_pred, wait, t0 = np.inf, 0, None, 0, time.time()
    print(f"  [NN] inputs {Xt.shape[1]} ({len(num)} numeric, {len(miss)} missing flags) | train {len(Xt):,} valid "
          f"{len(Xv):,} | layers {cfg['hidden']} | {'early stopping' if n_epochs is None else f'fixed {n_max} epochs'}",
          flush=True)
    for ep in range(1, n_max + 1):
        model.partial_fit(Xt, Yt)
        pred = model.predict(Xv).astype(np.float64) * ys + ym
        score = float(np.sqrt(np.mean((np.clip(pred, 0, None) - yv_log) ** 2)))
        print(f"  [NN] epoch {ep}/{n_max} | train loss {model.loss_:.5f} | valid RMSLE {score:.6f} | "
              f"{time.time() - t0:.0f}s", flush=True)
        if n_epochs is not None:
            best_pred, best_ep = pred, ep
            continue
        if score < best - 1e-6:
            best, best_ep, best_pred, wait = score, ep, pred, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    return best_pred, best_ep


def run_variant_fold23(variant, reference_dir, output_dir, iter_mode="early", ridge_features=25, fixed_from=None,
                       specs=None, past_windows=None, drop_closures=False, bt_fixed_iter=None,
                       train_filter=None, train_start=None, recent_weight=None, same_iter=False):
    """Single global LightGBM variant vs Trial17 on folds 2/3 (25 features, TRIAL17_PARAMS, no post-processing).

    variant: "linear_tree" (linear_tree=True, linear_lambda=1.0) or
             "ridge_residual" (Ridge log prediction as init_score; final = Ridge + trees, Ridge in-sample on train).
    iter_mode: "early" (early stopping on scored fold, like Trial17) or "cross" (Trial17's other-fold iteration).
    fixed_from: with iter_mode="cross", an earlier early-stopping run dir of this variant; the variant then
                uses ITS OWN other-fold best_iteration (Trial17 still uses Trial17's other-fold iteration).
    """
    variant_iters = None
    if fixed_from is not None:
        prev = pd.read_csv(fixed_from / "overall_comparison.csv")
        variant_iters = dict(zip(prev["fold"], prev["experiment_best_iteration"].astype(int)))
    import time
    os.chdir(PROJECT_ROOT)
    other = {"fold2": "fold3", "fold3": "fold2"}
    reference_scores = pd.read_csv(reference_dir / "model_scores_and_iterations.csv")
    reference_scores = reference_scores.loc[reference_scores["model"].eq("baseline")].set_index("fold")
    raw, test, holidays = original_pipeline()
    df = prepare_features(raw)
    del raw, test, holidays
    gc.collect()
    store_ratio = add_store_sales_ratio(df)
    family_uplift = add_family_sales_uplift(df)
    past_cols = None
    if variant in ("past_rolling", "past_ema"):
        # Recent-sales model: lag364/lag28 replaced by two shift-16 rolling means / EMAs per store x family
        # (feature_engineering.add_rolling_features / add_ema_features, row-based shift 16 -> no leakage).
        from feature_engineering import add_ema_features, add_rolling_features
        t0 = time.time()
        if variant == "past_rolling":
            out = add_rolling_features(df[["date", "store_nbr", "family", "sales"]], shift=16, windows=past_windows)
            past_cols = [f"sales_rolling_mean_16_{w}" for w in past_windows]
        else:
            out = add_ema_features(df[["date", "store_nbr", "family", "sales"]], shift=16, spans=past_windows)
            past_cols = [f"sales_ema_16_{w}" for w in past_windows]
        for col in past_cols:
            df[col] = out[col].reindex(df.index).to_numpy()  # keep original row order (cached Trial17 is positional)
            print(f"{col}: NaN share {df[col].isna().mean():.4f} (NaN kept; LightGBM handles missing) | "
                  f"{time.time() - t0:.0f}s", flush=True)
        del out
    ridge_cols = BASE_FEATURES
    cv = None
    if (variant == "ridge_residual" and ridge_features == 26) or variant == "store_cv":
        daily = df.groupby(["date", "store_nbr"], observed=True).sales.sum().unstack().asfreq("D")
        history = daily.shift(1).rolling(28, min_periods=28)
        mean = history.mean()
        cv = history.std(ddof=1).div(mean.where(mean > 0))
        df[CV] = cv.stack().reindex(pd.MultiIndex.from_frame(df[["date", "store_nbr"]])).to_numpy()
        ridge_cols = FEATURES

    extra = {"linear_tree": True, "linear_lambda": 1.0} if variant == "linear_tree" else {}
    variant_features = BASE_FEATURES + [FAMILY_UPLIFT] if variant == "family_uplift" else BASE_FEATURES
    if variant == "store_cv":  # 80:20 store-side CV model: Trial17 + store_sales_cv_28d (26 features)
        variant_features = FEATURES
    if past_cols:
        variant_features = BASE23 + past_cols
    if variant == "tweedie":  # raw sales target, early stopping / logging on RMSLE only
        extra = {"objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "None"}
    output = output_dir or PROJECT_ROOT / f"results/{variant}_fold23" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    save_json({"variant": variant, "features": variant_features, "params": {**TRIAL17_PARAMS, **extra},
               "iter_mode": iter_mode, "variant_iters_from": str(fixed_from) if fixed_from else None,
               "ridge_features": ridge_cols if variant == "ridge_residual" else None,
               "ridge": "alpha=1.0 lsqr, one-hot categoricals, median impute + indicator, scaler; in-sample on train",
               "folds": specs or SPECS, "drop_closures": CLOSURE_RUNS if drop_closures else None,
               "train_filter": train_filter, "train_start": train_start, "recent_weight": recent_weight,
               "same_iter_as_trial17": same_iter, "reference_dir": str(reference_dir), "post_processing": "none",
               "backtest_iterations": "inner holdout (last 16 days before cutoff) early stopping, then full refit (Trial17 and variant)"},
              output / "config.json")
    print(f"{variant} | Fold 2 + Fold 3 | iter_mode={iter_mode} | output {output}", flush=True)

    overall = []
    for n_fold, (fold, spec) in enumerate((specs or SPECS).items(), 1):
        t_fold = time.time()
        train, valid = make_split(df, spec, store_ratio, family_uplift)
        if drop_closures:
            # Remove store-closure rows (>= 23 consecutive zero-sales days) from TRAINING only;
            # features were computed on the unchanged data, validation rows are untouched.
            closed = closure_mask(train)
            print(f"[{fold.upper()}] drop closure rows from train: {int(closed.sum()):,} / {len(train):,}", flush=True)
            train = train.loc[~closed].copy()
        train, weight = train_changes(train, fold, train_filter, train_start, recent_weight)
        if cv is not None:
            valid[CV] = valid.store_nbr.map(cv.loc[spec["valid_start"]]).astype(float)
        is_bt = fold not in SPECS
        if is_bt and fold == "fold1":
            # 2017 Fold1: both models use their own Fold2 early-stopping best_iteration (needs --fixed-iter-from).
            n_base = int(reference_scores.loc["fold2", "best_iteration"])
            n_var = n_base if same_iter else int(variant_iters["fold2"])
            print(f"\n[{fold.upper()} {n_fold}] fixed iterations from Fold2: Trial17 {n_base}, {variant} {n_var}",
                  flush=True)
        elif is_bt:
            # Backtests: nothing early-stops on the scored window. Inner holdout = the last 16 days
            # before the cutoff; both models early-stop there, then refit on the full train window.
            cutoff = pd.Timestamp(spec["train_end"])
            inner = {"train_end": str((cutoff - pd.Timedelta(days=16)).date()),
                     "valid_start": str((cutoff - pd.Timedelta(days=15)).date()), "valid_end": str(cutoff.date())}
            itr, iva = make_split(df, inner, store_ratio, family_uplift)
            if cv is not None:  # same as the scored window: CV frozen at the inner holdout start (no leakage)
                iva[CV] = iva.store_nbr.map(cv.loc[inner["valid_start"]]).astype(float)
            if drop_closures:
                itr = itr.loc[~closure_mask(itr)].copy()
            print(f"\n[{fold.upper()} {n_fold}] inner holdout {inner['valid_start']}~{inner['valid_end']} | "
                  f"train={len(itr):,}", flush=True)
            t0 = time.time()
            inner_cache = PROJECT_ROOT / "results/trial17_fixediter_cache" / f"{fold}_inner_best_iter.txt"
            if inner_cache.exists():  # Trial17 inner early stopping is identical for every variant
                n_base = int(inner_cache.read_text())
                print(f"[{fold.upper()}] Trial17 inner best_iter={n_base} (cached)", flush=True)
            else:
                xt, xv = make_matrices(itr, iva, BASE_FEATURES)
                _, n_base = fit_fixed_or_early(xt, itr[TARGET], xv, iva[TARGET])
                inner_cache.parent.mkdir(parents=True, exist_ok=True)
                inner_cache.write_text(str(n_base))
                print(f"[{fold.upper()}] Trial17 inner best_iter={n_base} | {(time.time() - t0) / 60:.1f} min",
                      flush=True)
            t0 = time.time()
            itr, w_in = train_changes(itr, fold + "-inner", train_filter, train_start, recent_weight)
            xt, xv = make_matrices(itr, iva, variant_features)
            if same_iter:  # variant refit with Trial17's own inner best_iter (no variant inner training)
                n_var = n_base
            elif bt_fixed_iter:  # same fixed iteration for every compared variant (no inner early stopping)
                n_var = int(bt_fixed_iter)
            elif variant == "tweedie":
                _, n_var = fit_fixed_or_early(xt, itr["sales"], xv, iva["sales"], None, extra,
                                              eval_metric=rmsle_raw_eval)
            else:
                _, n_var = fit_fixed_or_early(xt, itr[TARGET], xv, iva[TARGET], None, extra, weight=w_in)
            print(f"[{fold.upper()}] {variant} inner best_iter={n_var} | {(time.time() - t0) / 60:.1f} min", flush=True)
            del xt, xv, itr, iva
            gc.collect()
        else:
            base, base_score = load_trial17_predictions(valid, fold, reference_dir, reference_scores)
            print(f"\n[{fold.upper()} {n_fold}/2] Trial17 RMSLE={base_score['rmsle']:.6f} | "
                  f"train={len(train):,} valid={len(valid):,}", flush=True)
        if is_bt:
            print(f"[{fold.upper()}] Trial17 full refit {n_base} iterations | train={len(train):,} valid={len(valid):,}",
                  flush=True)
            cache = PROJECT_ROOT / "results/trial17_fixediter_cache" / f"{fold}_iter{n_base}.npy"
            if cache.exists():
                base = np.load(cache)
            else:
                xt, xv = make_matrices(train, valid, BASE_FEATURES)
                base, _ = fit_fixed_or_early(xt, train[TARGET], xv, valid[TARGET], n_base)
                del xt, xv
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, base)
            base_score = {**metrics(valid["sales"].to_numpy(), base), "best_iteration": n_base}
            print(f"[{fold.upper()}] Trial17 fixed-iter RMSLE={base_score['rmsle']:.6f} | "
                  f"{(time.time() - t_fold) / 60:.1f} min", flush=True)
        init = init_v = None
        ridge_score = ridge_train_score = None
        if variant == "ridge_residual":
            t0 = time.time()
            ridge = make_ridge(ridge_cols)
            ridge.fit(train[ridge_cols], train[TARGET])
            init = ridge.predict(train[ridge_cols])
            init_v = ridge.predict(valid[ridge_cols])
            ridge_score = metrics(valid["sales"].to_numpy(), init_v)["rmsle"]
            ridge_train_score = metrics(train["sales"].to_numpy(), init)["rmsle"]
            print(f"[{fold.upper()}] Ridge RMSLE train-period (in-sample) {ridge_train_score:.6f} | "
                  f"valid {ridge_score:.6f} | gap {ridge_score - ridge_train_score:+.6f}", flush=True)
            print(f"[{fold.upper()}] Ridge({len(ridge_cols)}) RMSLE={ridge_score:.6f} | "
                  f"train-period RMSE={np.sqrt(np.mean((init - train[TARGET]) ** 2)):.6f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
        n_iter = int(reference_scores.loc[other[fold], "best_iteration"]) if iter_mode == "cross" and not is_bt else None
        if iter_mode == "cross" and not is_bt:
            print(f"[{fold.upper()}] fixed {n_iter} iterations (Trial17 {other[fold]})", flush=True)
            # Fair baseline: Trial17 with the same cross-fold iteration (cached from the per-group rerun).
            cache = PROJECT_ROOT / "results/trial17_fixediter_cache" / f"{fold}_iter{n_iter}.npy"
            if not cache.exists():
                raise FileNotFoundError(f"Run the fixed-iteration Trial17 first: {cache}")
            base = np.load(cache)
            base_score = {**metrics(valid["sales"].to_numpy(), base), "best_iteration": n_iter}
            print(f"[{fold.upper()}] Trial17 fixed-iter RMSLE={base_score['rmsle']:.6f}", flush=True)
        if is_bt:
            n_iter = n_var
            print(f"[{fold.upper()}] {variant} full refit {n_iter} iterations (inner holdout)", flush=True)
        elif variant_iters is not None:
            n_iter = variant_iters[other[fold]]
            print(f"[{fold.upper()}] {variant} fixed {n_iter} iterations (own {other[fold]} best_iteration)", flush=True)
        xt, xv = make_matrices(train, valid, variant_features)
        t0 = time.time()
        if variant == "tweedie":
            raw, best = fit_fixed_or_early(xt, train["sales"], xv, valid["sales"], n_iter, extra,
                                           eval_metric=rmsle_raw_eval)
            pred = np.log1p(np.clip(raw, 0, None))
        elif variant == "nn":  # Trial17 features / rows, MLP in place of LightGBM; n_iter = epochs
            pred, best = fit_nn_fixed_or_early(xt, train[TARGET], xv, valid[TARGET], n_iter)
        else:
            pred, best = fit_fixed_or_early(xt, train[TARGET], xv, valid[TARGET], n_iter, extra, init, init_v,
                                            weight=weight)
        del xt, xv
        gc.collect()
        actual = valid["sales"].to_numpy(dtype=np.float64)
        row = {**scored_pair(actual, base, pred, fold, model=variant),
               "baseline_best_iteration": base_score["best_iteration"], "experiment_best_iteration": best,
               "ridge_only_rmsle": ridge_score, "ridge_train_rmsle": ridge_train_score, "minutes": (time.time() - t_fold) / 60}
        overall.append(row)
        print(f"[{fold.upper()} DONE] {variant} RMSLE={row['experiment_rmsle']:.6f} | Trial17 "
              f"{row['baseline_rmsle']:.6f} | diff {row['delta_rmsle']:+.6f} | best_iter={best} | "
              f"train {(time.time() - t0) / 60:.1f} min", flush=True)
        groups = []
        for column in ["store_nbr", "family"]:
            report = row_group_report(valid, base, pred, fold, column)
            report.insert(1, "group_type", column)
            groups.append(report.rename(columns={column: "group"}))
        save_csv(pd.concat(groups, ignore_index=True), output / f"{fold}_group_comparison.csv")
        paired = valid[ROW_KEYS + ["sales", "onpromotion"]].copy()
        paired["baseline_pred_log_unclipped"] = base
        paired["experiment_pred_log_unclipped"] = pred
        if init_v is not None:
            paired["ridge_pred_log"] = init_v
        save_csv(paired, output / f"{fold}_paired_predictions.csv")
        save_csv(pd.DataFrame(overall), output / "overall_comparison.csv")
        del train, valid, paired
        gc.collect()
    print(pd.DataFrame(overall).round(6).to_string(index=False))
    print("[COMPLETE]", output, flush=True)


CLOSURE_RUNS = [  # store-level daily total sales == 0 for >= 23 consecutive days (store 43's 4 days excluded)
    (18, "2016-08-15", "2016-12-02"), (24, "2014-04-14", "2014-07-23"), (25, "2016-08-22", "2016-10-26"),
    (12, "2015-03-30", "2015-05-28"), (14, "2014-08-04", "2014-09-10"), (30, "2013-07-08", "2013-07-30"),
]


def train_changes(train, label, train_filter=None, train_start=None, recent_weight=None):
    """Training-only row changes (features were computed on the unchanged data; validation untouched).

    train_filter "preopen": drop rows before each store's first day with store total sales > 0 (B1).
                 "prelaunch": drop rows before each store x family's first sale > 0 (B2; never-sold series
                 are dropped entirely). First-sale dates come from this training frame only (no leakage).
    train_start: drop rows before this date (A1).
    recent_weight: rows in the last 365 days before the cutoff get this sample weight, others 1 (A2).
    """
    n0 = len(train)
    # New Year: almost every store sells nothing on 01-01, so a first sale on 01-02 means the
    # series/store already existed -> start from 01-01 (nothing dropped because of the holiday).
    new_year = lambda d: d.where(~((d.dt.month == 1) & (d.dt.day == 2)), d - pd.Timedelta(days=1))
    if train_filter == "preopen":
        day = train.groupby(["store_nbr", "date"], observed=True).sales.sum()
        first = new_year(day[day > 0].reset_index().groupby("store_nbr", observed=True).date.min())
        late = first[first > train["date"].min()]
        print(f"[{label.upper()}] pre-open stores: " + ", ".join(f"{s}({d.date()})" for s, d in late.items()), flush=True)
        train = train.loc[train["date"] >= train["store_nbr"].map(first).astype("datetime64[ns]")]
    elif train_filter == "prelaunch":
        first = new_year(train.loc[train["sales"] > 0].groupby(KEYS, observed=True).date.min())
        key = pd.MultiIndex.from_frame(train[KEYS])
        start = pd.Series(first.reindex(key).to_numpy(), index=train.index)
        print(f"[{label.upper()}] late-start series: {int((first > train['date'].min()).sum())} / {len(first)}; "
              f"never sold in train: {int(start.isna().groupby([train[k] for k in KEYS], observed=True).all().sum())}",
              flush=True)
        train = train.loc[start.notna() & (train["date"] >= start)]
    if train_start:
        train = train.loc[train["date"] >= pd.Timestamp(train_start)]
    if len(train) != n0:
        print(f"[{label.upper()}] train rows {n0:,} -> {len(train):,} (dropped {n0 - len(train):,}; "
              f"filter={train_filter}, start={train_start}) | first date {train['date'].min().date()}", flush=True)
        train = train.copy()
    weight = None
    if recent_weight:
        cutoff = train["date"].max()
        recent = (train["date"] > cutoff - pd.Timedelta(days=365)).to_numpy()
        weight = np.where(recent, float(recent_weight), 1.0)
        print(f"[{label.upper()}] recent-365d weight {recent_weight}: {int(recent.sum()):,} / {len(train):,} rows "
              f"(from {(cutoff - pd.Timedelta(days=364)).date()})", flush=True)
    return train, weight


def closure_mask(frame: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=frame.index)
    for store, start, end in CLOSURE_RUNS:
        mask |= frame["store_nbr"].astype(int).eq(store) & frame["date"].between(start, end)
    return mask


BT_SPECS = {
    "backtest1": {"train_end": "2016-07-30", "valid_start": "2016-07-31", "valid_end": "2016-08-15"},
    "backtest2": {"train_end": "2016-08-15", "valid_start": "2016-08-16", "valid_end": "2016-08-31"},
    # 2017 Fold1: only with --fixed-iter-from (iterations from Fold2, no early stopping on Fold1)
    "fold1": {"train_end": "2017-06-28", "valid_start": "2017-06-29", "valid_end": "2017-07-14"},
    "backtest3": {"train_end": "2016-08-31", "valid_start": "2016-09-01", "valid_end": "2016-09-16"},
    # store 43 closure (2016-11-14~17) inside validation, and the same dates one year earlier
    "bt_s43_2016": {"train_end": "2016-11-09", "valid_start": "2016-11-10", "valid_end": "2016-11-25"},
    # one year after store 12's closure (2015-03-30~05-28); ends before the 2016-04-16 earthquake
    "bt_s12_2016": {"train_end": "2016-03-29", "valid_start": "2016-03-30", "valid_end": "2016-04-14"},
    "bt_s43_2015": {"train_end": "2015-11-09", "valid_start": "2015-11-10", "valid_end": "2015-11-25"},
}


RATE = "sales_rate_7_28"


def add_rate_7_28(df: pd.DataFrame) -> None:
    """Per store x family: log1p(mean last 7 days) - log1p(mean last 28 days), windows ending 16 days
    before the row date, so every validation row (horizon <= 16) only sees sales up to the cutoff."""
    wide = df.pivot_table(index="date", columns=["store_nbr", "family"], values="sales", observed=True).asfreq("D")
    hist = wide.shift(16)
    rate = np.log1p(hist.rolling(7, min_periods=5).mean()) - np.log1p(hist.rolling(28, min_periods=20).mean())
    idx = pd.MultiIndex.from_frame(df[["date", "store_nbr", "family"]])
    df[RATE] = rate.stack(["store_nbr", "family"], future_stack=True).reindex(idx).to_numpy()


def run_group_fold23(group_col, reference_dir, output_dir, fixed_from=None, specs=None, extra_feature=None,
                      only=None):
    """Per-group LightGBM (one model per store or family) vs global Trial17, folds 2/3.

    Only the training unit changes: same 25 features (constant ones kept), TRIAL17_PARAMS,
    early stopping on each group's own validation rows, no post-processing.
    only: train just this one group (e.g. one family); Trial17 is then skipped (baseline columns NaN).
    fixed_from: earlier early-stopping run dir; each model (groups and global Trial17) then uses
    the best_iteration chosen on the OTHER fold, with no early stopping on the scored fold.
    """
    other = {"fold2": "fold3", "fold3": "fold2", "fold1": "fold2"}
    fixed_iters = None
    if fixed_from is not None:
        prev = pd.read_csv(fixed_from / "group_iterations.csv")
        fixed_iters = {(r.fold, r[group_col]): int(r.best_iteration) for _, r in prev.iterrows()}
    import time
    os.chdir(PROJECT_ROOT)
    reference_scores = pd.read_csv(reference_dir / "model_scores_and_iterations.csv")
    reference_scores = reference_scores.loc[reference_scores["model"].eq("baseline")].set_index("fold")
    raw, test, holidays = original_pipeline()
    df = prepare_features(raw)
    del raw, test, holidays
    gc.collect()
    store_ratio = add_store_sales_ratio(df)
    family_uplift = add_family_sales_uplift(df)
    group_features = BASE_FEATURES
    if extra_feature and extra_feature.startswith("roll_"):
        # roll_<a>_<b>: lag364/lag28 replaced by two shift-16 rolling means (same as past_rolling variant)
        from feature_engineering import add_rolling_features
        wins = tuple(int(x) for x in extra_feature.split("_")[1:])
        out = add_rolling_features(df[["date", "store_nbr", "family", "sales"]], shift=16, windows=wins)
        cols = [f"sales_rolling_mean_16_{w}" for w in wins]
        for col in cols:
            df[col] = out[col].reindex(df.index).to_numpy()
        del out
        group_features = BASE23 + cols
        print(f"group features: Base23 + {cols}", flush=True)
    if extra_feature == "family721":  # same family 7/21 uplift as the 80:20 family-side uplift model
        group_features = BASE_FEATURES + [FAMILY_UPLIFT]
    if extra_feature == "rate7_28":
        add_rate_7_28(df)
        group_features = BASE_FEATURES + [RATE]  # group models only; Trial17 keeps 25 features
        print(f"{RATE}: non-null {df[RATE].notna().mean():.3f} | mean {df[RATE].mean():+.4f}", flush=True)
    if extra_feature == "lag350":  # last year's value 14 days later (364 - 14); 350 > 16 so no leakage
        df["sales_lag_350"] = df.groupby(KEYS, observed=True)["sales"].shift(350)
        group_features = BASE_FEATURES + ["sales_lag_350"]
        print(f"sales_lag_350: non-null {df['sales_lag_350'].notna().mean():.3f}", flush=True)
    start_fixed = {}  # feature -> wide table (date x store/family); validation rows take the valid_start value
    if extra_feature in ("recent7", "yoy7"):
        # Per store x family, history before the row date (d-7..d-1). Train rows: own date; validation rows:
        # fixed at valid_start (same convention as store ratio / family uplift).
        wide = df.pivot_table(index="date", columns=["store_nbr", "family"], values="sales", observed=True).asfreq("D")
        mean7 = wide.shift(1).rolling(7, min_periods=7).mean()
        if extra_feature == "recent7":
            col, table = "sales_mean7_prev", mean7
        else:  # this year's last 7 days vs the same 7 days one year (364 d) earlier; +1 avoids 0 division
            col = "sales_yoy7_log_ratio"
            table = np.log1p(mean7) - np.log1p(wide.shift(365).rolling(7, min_periods=7).mean())
        idx = pd.MultiIndex.from_frame(df[["date", "store_nbr", "family"]])
        df[col] = table.stack(["store_nbr", "family"], future_stack=True).reindex(idx).to_numpy()
        start_fixed[col] = table
        group_features = BASE_FEATURES + [col]
        print(f"{col}: non-null {df[col].notna().mean():.3f}", flush=True)

    tag = "store" if group_col == "store_nbr" else "family"
    retrain_base = specs is not None  # backtests: no saved Trial17 with identical settings -> retrain in-script
    specs = specs or SPECS
    suffix = (f"_{extra_feature}" if extra_feature else "") + (f"_only_{str(only).split()[0].lower()}" if only else "") + ("_fixediter" if fixed_iters else "") + ("_backtest" if retrain_base else "_fold23")
    output = output_dir or PROJECT_ROOT / f"results/per_{tag}_lgbm{suffix}" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    save_json({"group_col": group_col, "features": group_features, "params": TRIAL17_PARAMS,
               "early_stopping_rounds": EARLY_STOPPING_ROUNDS, "folds": specs, "only": only,
               "trial17": "retrained in-script, early stopping on scored window" if retrain_base else "saved predictions",
               "reference_dir": str(reference_dir), "post_processing": "none",
               "iterations": (f"fixed: other fold's best_iteration from {fixed_from}; Trial17 global "
                              "retrained with other fold's best_iteration" if fixed_iters
                              else "early stopping on scored fold")}, output / "config.json")
    print(f"Per-{tag} LightGBM | Fold 2 + Fold 3 | output {output}", flush=True)

    overall, groups_out, iters = [], [], []
    for fold, spec in specs.items():
        t_fold = time.time()
        train, valid = make_split(df, spec, store_ratio, family_uplift)
        for col, table in start_fixed.items():
            at_start = table.loc[pd.Timestamp(spec["valid_start"])]
            valid[col] = pd.MultiIndex.from_frame(valid[["store_nbr", "family"]]).map(at_start.to_dict()).to_numpy(dtype=float)
            if only is not None:
                v = valid.loc[valid[group_col].eq(only), col]
                print(f"[{fold.upper()}] {col} at {spec['valid_start']} ({only}): mean {v.mean():.4f} "
                      f"median {v.median():.4f} min {v.min():.4f} max {v.max():.4f} NaN {int(v.isna().sum())}", flush=True)
        base_score = None  # with retrain_base + fixed_iters, Trial17 is fitted below with fixed iterations
        if only is not None:
            print(f"\n[{fold.upper()}] only {only}: Trial17 skipped | train={len(train):,}", flush=True)
            base = np.full(len(valid), np.nan)
        elif retrain_base and fixed_iters:
            pass
        elif retrain_base:
            print(f"\n[{fold.upper()}] Trial17 global train (early stopping) | train={len(train):,}", flush=True)
            xt, xv = make_matrices(train, valid, BASE_FEATURES)
            base, n_base = fit_fixed_or_early(xt, train[TARGET], xv, valid[TARGET])
            del xt, xv
            gc.collect()
            base_score = {**metrics(valid["sales"].to_numpy(), base), "best_iteration": n_base}
            print(f"[{fold.upper()}] Trial17 best_iter={n_base} | {(time.time() - t_fold) / 60:.1f} min", flush=True)
        else:
            base, base_score = load_trial17_predictions(valid, fold, reference_dir, reference_scores)
        if base_score is not None:
            print(f"\n[{fold.upper()}] Trial17 RMSLE={base_score['rmsle']:.6f}", flush=True)
        if fixed_iters and only is None:
            n_base = int(reference_scores.loc[other[fold], "best_iteration"])
            print(f"[{fold.upper()}] Trial17 global retrain, fixed {n_base} iterations "
                  f"(from {other[fold]})", flush=True)
            t0 = time.time()
            cache = PROJECT_ROOT / "results/trial17_fixediter_cache" / f"{fold}_iter{n_base}.npy"
            if cache.exists():
                base = np.load(cache)
                print(f"[{fold.upper()}] reuse cached Trial17 fixed-iter predictions {cache}", flush=True)
            else:
                xt, xv = make_matrices(train, valid, BASE_FEATURES)
                base, _ = fit_fixed_or_early(xt, train[TARGET], xv, valid[TARGET], n_base)
                del xt, xv
                gc.collect()
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, base)
            base_score = {**metrics(valid["sales"].to_numpy(), base), "best_iteration": n_base}
            print(f"[{fold.upper()}] Trial17 fixed-iter RMSLE={base_score['rmsle']:.6f} | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        pred = np.full(len(valid), np.nan)
        labels = [only] if only is not None else sorted(valid[group_col].unique())
        for n, label in enumerate(labels, 1):
            t0 = time.time()
            tr = train.loc[train[group_col].eq(label)]
            vmask = valid[group_col].eq(label).to_numpy()
            va = valid.loc[vmask]
            xt, xv = make_matrices(tr, va, group_features)
            print(f"[{fold.upper()} {tag} {n}/{len(labels)}: {label}] train={len(tr):,} valid={len(va):,}", flush=True)
            n_fixed = fixed_iters[(other[fold], label)] if fixed_iters else None
            pred[vmask], best = fit_fixed_or_early(xt, tr[TARGET], xv, va[TARGET], n_fixed)
            g_base = metrics(va["sales"].to_numpy(), base[vmask])["rmsle"] if only is None else float("nan")
            g_exp = metrics(va["sales"].to_numpy(), pred[vmask])["rmsle"]
            iters.append(dict(fold=fold, **{group_col: label}, best_iteration=best, seconds=time.time() - t0))
            print(f"  best_iter={best} | RMSLE group {g_exp:.6f} (Trial17 {g_base:.6f}, "
                  f"diff {g_exp - g_base:+.6f}) | {time.time() - t0:.1f}s | fold elapsed {time.time() - t_fold:.0f}s",
                  flush=True)
            del xt, xv, tr, va
            gc.collect()
        actual = valid["sales"].to_numpy(dtype=np.float64)
        if only is not None:
            keep = valid[group_col].eq(only).to_numpy()
            paired = valid.loc[keep, ROW_KEYS + ["sales", "onpromotion"]].copy()
            paired["baseline_pred_log_unclipped"] = np.nan
            paired["experiment_pred_log_unclipped"] = pred[keep]
            save_csv(paired, output / f"{fold}_paired_predictions.csv")
            overall.append({"fold": fold, "group": only, "rows": int(keep.sum()),
                            "experiment_rmsle": metrics(actual[keep], pred[keep])["rmsle"],
                            "best_iteration": iters[-1]["best_iteration"], "minutes": (time.time() - t_fold) / 60})
            save_csv(pd.DataFrame(overall), output / "overall_comparison.csv")
            save_csv(pd.DataFrame(iters), output / "group_iterations.csv")
            print(f"[{fold.upper()} DONE] {only} RMSLE={overall[-1]['experiment_rmsle']:.6f} | "
                  f"best_iter {overall[-1]['best_iteration']} | {overall[-1]['minutes']:.1f} min", flush=True)
            del train, valid, paired
            gc.collect()
            continue
        overall.append({**scored_pair(actual, base, pred, fold, model=f"per_{tag}"),
                        "baseline_best_iteration": base_score["best_iteration"],
                        "blend50_rmsle": metrics(actual, 0.5 * base + 0.5 * pred)["rmsle"],
                        "minutes": (time.time() - t_fold) / 60})
        for column in ["store_nbr", "family"]:
            report = row_group_report(valid, base, pred, fold, column)
            report.insert(1, "group_type", column)
            report = report.rename(columns={column: "group"})
            groups_out.append(report)
        paired = valid[ROW_KEYS + ["sales", "onpromotion"]].copy()
        paired["baseline_pred_log_unclipped"] = base
        paired["experiment_pred_log_unclipped"] = pred
        save_csv(paired, output / f"{fold}_paired_predictions.csv")
        save_csv(pd.DataFrame(overall), output / "overall_comparison.csv")
        save_csv(pd.concat(groups_out, ignore_index=True), output / "group_comparison.csv")
        save_csv(pd.DataFrame(iters), output / "group_iterations.csv")
        print(f"[{fold.upper()} DONE] blend50 RMSLE={overall[-1]['blend50_rmsle']:.6f}", flush=True)
        print(f"[{fold.upper()} DONE] per_{tag} RMSLE={overall[-1]['experiment_rmsle']:.6f} | "
              f"Trial17 {overall[-1]['baseline_rmsle']:.6f} | diff {overall[-1]['delta_rmsle']:+.6f} | "
              f"{overall[-1]['minutes']:.1f} min", flush=True)
        del train, valid, paired
        gc.collect()
    print(pd.DataFrame(overall).round(6).to_string(index=False))
    print("[COMPLETE]", output, flush=True)


# ---------------- Direct multi-horizon model (D1 / D2 / D3) ----------------
# Origin = the day before each scored window (test: 2017-08-15). Training samples: the 20 earlier origins on the
# same weekday (origin - 7k, k=1..20), targets h=1..16 days after the origin, only targets <= the cutoff.
# Every feature uses sales up to the origin only (promotions of the next 16 days are known in advance).
DIRECT_SPLITS = {"d1": [(1, 16)], "d2": [(1, 4), (5, 8), (9, 16)], "d3": [(h, h) for h in range(1, 17)]}
DIRECT_ORIGINS = 20
DIRECT_HIST = (3, 7, 14, 28, 56)
DIRECT_NZ = (7, 28, 56)
DIRECT_FEATURES = (BASE23 + ["sales_lag_364", "h"] + [f"mean_{w}" for w in DIRECT_HIST]
                   + [f"nonzero_{w}" for w in DIRECT_NZ]
                   + ["days_since_sale", "dow_mean_4", "dow_mean_8", "promo_prev14", "promo_next16"])
DIRECT_PERIODS = {**SPECS, **{k: BT_SPECS[k] for k in ["backtest1", "backtest3", "backtest2", "fold1"]}}
T17_CACHE_ITER = {"fold2": 7996, "fold3": 6839, "fold1": 6839, "backtest1": 7358, "backtest2": 1020, "backtest3": 6853}
# Extra feature sets for D1 (--direct-extra), all computed from data up to the origin (calendar of the target excepted)
#  p1: upper-level flow (store total 7/28-day trend, family national 7/28-day trend, series share of its store, 28 days)
#  p2: series weekday ratio (same weekday mean over the last 8 weeks / 56-day mean, raw sales)
#  p3: zero / small sales (log mean on nonzero days 28/56, longest zero run in 56 days; the 28-day sale probability
#      and the current zero run are already nonzero_28 and days_since_sale)
#  p4: external (store transactions 7-day mean and 7/28 trend, target payday 15th/month end and days to it;
#      no oil feature: make_matrices forbids oil features in this project)
DIRECT_EXTRA = {"p1": ["store_tr_7_28", "fam_tr_7_28", "series_share_28"],
                "p2": ["dow_ratio_8"],
                "p3": ["nzmean_28", "nzmean_56", "max_zero_run_56"],
                "p4": ["tx_mean_7", "tx_tr_7_28", "payday", "days_to_payday"]}


def direct_external(dates: pd.DatetimeIndex, stores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transactions (dates x series, NaN if missing) and oil price (dates, forward-filled = past values only)."""
    tx = pd.read_csv(PROJECT_ROOT / "data/transactions.csv", parse_dates=["date"])
    tx = tx.pivot(index="date", columns="store_nbr", values="transactions").reindex(dates)
    oil = pd.read_csv(PROJECT_ROOT / "data/oil.csv", parse_dates=["date"]).set_index("date")["dcoilwtico"]
    oil = oil.reindex(dates.union(oil.index)).ffill().reindex(dates)
    return tx.reindex(columns=stores).to_numpy(np.float64), oil.to_numpy(np.float64)


def direct_arrays(df: pd.DataFrame) -> dict:
    """Wide (date x series) arrays; df must be sorted by store, family, date with every date present."""
    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    T = len(dates)
    S = len(df) // T
    if S * T != len(df) or not (df["date"].to_numpy().reshape(S, T) == dates.to_numpy()[None, :]).all():
        raise ValueError("Direct model needs df sorted by series then date, complete calendar")
    L = df[TARGET].to_numpy(dtype=np.float64).reshape(S, T).T
    P = df["onpromotion"].to_numpy(dtype=np.float64).reshape(S, T).T
    pos = np.where(L > 0, np.arange(T, dtype=np.float64)[:, None], np.nan)
    last = pd.DataFrame(pos).ffill().to_numpy()  # last index with sales > 0, up to and including each date
    store = df["store_nbr"].to_numpy()[::T].astype(int)
    fam = pd.factorize(df["family"].to_numpy()[::T])[0]
    tx, oil = direct_external(dates, store)
    return {"L": L, "P": P, "last": last, "T": T, "S": S, "dates": dates, "store": store, "fam": fam,
            "TX": tx, "oil": oil, "extra": []}


def direct_extra_features(out: pd.DataFrame, A: dict, i: int, hs: np.ndarray, back: np.ndarray) -> None:
    """Add the --direct-extra feature sets to a block (origin index i)."""
    L, S, H = A["L"], A["S"], len(hs)
    rep = lambda v: np.repeat(v, H)  # noqa: E731
    R = np.expm1(L[max(0, i - 55):i + 1])  # raw sales, last 56 days up to the origin
    grp = lambda v, g: pd.Series(v).groupby(g).transform("sum").to_numpy()  # noqa: E731
    if "p1" in A["extra"]:
        s7, s28 = R[-7:].sum(0), R[-28:].sum(0)
        st7, st28 = grp(s7, A["store"]), grp(s28, A["store"])
        fa7, fa28 = grp(s7, A["fam"]), grp(s28, A["fam"])
        out["store_tr_7_28"] = rep(np.log1p(st7 / 7) - np.log1p(st28 / 28))
        out["fam_tr_7_28"] = rep(np.log1p(fa7 / 7) - np.log1p(fa28 / 28))
        out["series_share_28"] = rep(np.where(st28 > 0, s28 / np.where(st28 > 0, st28, 1), np.nan))
    if "p2" in A["extra"]:
        m56 = R.mean(0)
        m = np.stack([np.expm1(L[i - b - 7 * np.arange(8)]).mean(0) for b in back], axis=1)  # S x H
        out["dow_ratio_8"] = np.where(m56[:, None] > 0, m / np.where(m56 > 0, m56, 1)[:, None], np.nan).ravel()
    if "p3" in A["extra"]:
        for w in (28, 56):
            x = L[i - w + 1:i + 1]
            n = (x > 0).sum(0)
            out[f"nzmean_{w}"] = rep(np.where(n > 0, x.sum(0) / np.maximum(n, 1), np.nan))
        run, mx = np.zeros(S), np.zeros(S)
        for row in L[i - 55:i + 1]:
            run = np.where(row > 0, 0, run + 1)
            mx = np.maximum(mx, run)
        out["max_zero_run_56"] = rep(mx)
    if "p4" in A["extra"]:
        TX = A["TX"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # stores without transactions yet -> NaN
            t7, t28 = np.nanmean(TX[i - 6:i + 1], 0), np.nanmean(TX[i - 27:i + 1], 0)
        out["tx_mean_7"] = rep(np.log1p(t7))
        out["tx_tr_7_28"] = rep(np.log1p(t7) - np.log1p(t28))
        d = pd.DatetimeIndex(out["date"])
        out["payday"] = ((d.day == 15) | d.is_month_end).astype(np.float64)
        to15 = np.where(d.day <= 15, 15 - d.day, np.inf)
        out["days_to_payday"] = np.minimum(to15, d.days_in_month - d.day).astype(np.float64)


def direct_linear_forecast(A: dict, i: int, hs: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Per-series linear trend model fitted on the 365 days up to origin i (log1p sales), forecast for i + hs.
    Design (shared by all series): intercept, trend, 6 weekday dummies, yearly Fourier k=4, holiday flag (date where
    most stores have a holiday). Ridge (alpha, intercept unpenalized), one solve for all series. Returns S x H."""
    L, dates = A["L"], A["dates"]
    tr = np.arange(i - 364, i + 1)

    def design(t):
        d = dates[t] if t.max() < len(dates) else dates[0] + pd.to_timedelta(t, unit="D")
        tt = (t - i) / 365.0
        doy = 2 * np.pi * np.asarray(d.dayofyear, float) / 365.25
        cols = [np.ones(len(t)), tt] + [(np.asarray(d.dayofweek) == k).astype(float) for k in range(1, 7)]
        cols += [f(k * doy) for k in range(1, 5) for f in (np.sin, np.cos)]
        cols.append(A["hol"][t])
        return np.column_stack(cols)

    X, Xf = design(tr), design(i + hs)
    pen = alpha * np.eye(X.shape[1])
    pen[0, 0] = 0
    B = np.linalg.solve(X.T @ X + pen, X.T @ L[tr])  # p x S
    return (Xf @ B).T


def direct_block(df: pd.DataFrame, A: dict, i: int, hmax: int) -> pd.DataFrame:
    """Rows for origin index i, horizons 1..hmax, ordered series-major then h (= store, family, date)."""
    L, P, T, S = A["L"], A["P"], A["T"], A["S"]
    if i - 55 < 0 or i - 6 - 7 * 7 < 0 or i + 16 > T - 1:
        raise ValueError(f"Origin {A['dates'][i].date()} lacks history or next-16-day promotions")
    hs = np.arange(1, hmax + 1)
    idx = (np.arange(S)[:, None] * T + (i + hs)[None, :]).ravel()
    out = df.iloc[idx][["date"] + BASE23 + ["sales_lag_364", "sales", TARGET]].reset_index(drop=True)
    rep = lambda v: np.repeat(v, hmax)  # noqa: E731
    for w in DIRECT_HIST:
        out[f"mean_{w}"] = rep(L[i - w + 1:i + 1].mean(0))
    for w in DIRECT_NZ:
        out[f"nonzero_{w}"] = rep((L[i - w + 1:i + 1] > 0).sum(0).astype(np.float64))
    out["days_since_sale"] = rep(i - A["last"][i])  # NaN if never sold
    out["promo_prev14"] = rep(P[i - 13:i + 1].sum(0))
    out["promo_next16"] = rep(P[i + 1:i + 17].sum(0))
    back = (7 * np.ceil(hs / 7) - hs).astype(int)  # latest date <= origin on the target's weekday = i - back
    for k in (4, 8):
        m = np.stack([L[i - b - 7 * np.arange(k)].mean(0) for b in back], axis=1)  # S x H
        out[f"dow_mean_{k}"] = m.ravel()
    if A["extra"]:
        direct_extra_features(out, A, i, hs, back)
    if A.get("linear"):
        out["lin_fc"] = direct_linear_forecast(A, i, hs).ravel()  # series-major then h, same as idx
    out["h"] = np.tile(hs, S)
    out["origin"] = A["dates"][i]
    if not (out["date"] == out["origin"] + pd.to_timedelta(out["h"], unit="D")).all():
        raise AssertionError("Target date != origin + h")
    return out


def direct_train(df: pd.DataFrame, A: dict, cutoff_i: int, n_origins: int | None = None) -> pd.DataFrame:
    """Samples for a cutoff: n same-weekday origins before it (default 20), only targets on or before the cutoff."""
    blocks = [direct_block(df, A, cutoff_i - 7 * k, min(16, 7 * k))
              for k in range(1, (n_origins or DIRECT_ORIGINS) + 1)]
    return pd.concat(blocks, ignore_index=True)


def direct_family_groups(df: pd.DataFrame, split: str) -> dict[str, list[str]]:
    """global: all families; family: one group each; group6: families sorted by 2016 mean log1p sales into 6 groups (group4: 4)
    (2016 = before every Fold window; the 2016 backtests would see their own year, so use only with F1-F3);
    vol4: families sorted by the coefficient of variation (std / mean) of their national daily sales in 2016, 4 groups."""
    fams = sorted(df["family"].astype(str).unique())
    if split == "global":
        return {"all": fams}
    if split == "family":
        return {f: [f] for f in fams}
    d16 = df.loc[df["date"].dt.year == 2016]
    if split == "vol4":  # coefficient of variation of the family's national daily sales in 2016, 4 equal groups
        daily = d16.groupby([d16["family"].astype(str), "date"])["sales"].sum()
        cv = daily.groupby(level=0).agg(lambda v: v.std() / v.mean() if v.mean() > 0 else np.inf).sort_values()
        return {f"v{k + 1}": list(c) for k, c in enumerate(np.array_split(cv.index.to_numpy(), 4))}
    if split == "sales7":  # 2016 mean daily sales per store, finer below 10: <2, 2-6, 6-10, 10-50, 50-300, 300-1000, >=1000
        m = d16.groupby(d16["family"].astype(str))["sales"].mean()
        cut = np.digitize(m.to_numpy(), [2, 6, 10, 50, 300, 1000])
        return {f"s{k + 1}": sorted(m.index[cut == k].tolist()) for k in range(7)}
    y = d16.groupby(d16["family"].astype(str))[TARGET].mean().sort_values()
    n = 4 if split == "group4" else 6
    return {f"g{k + 1}": list(c) for k, c in enumerate(np.array_split(y.index.to_numpy(), n))}


def direct_features(A: dict) -> list[str]:
    return list(DIRECT_FEATURES) + [c for p in A["extra"] for c in DIRECT_EXTRA[p]]


def direct_leak_check(df: pd.DataFrame, A: dict) -> None:
    """Features at an origin must not change when sales after the origin are scrambled."""
    rng = np.random.default_rng(0)
    for name in ["fold3", "backtest2"]:
        i = A["dates"].get_loc(pd.Timestamp(DIRECT_PERIODS[name]["train_end"]))
        a = direct_block(df, A, i, 16)
        L2 = A["L"].copy()
        L2[i + 1:] = rng.uniform(0, 8, L2[i + 1:].shape)
        pos = np.where(L2 > 0, np.arange(A["T"], dtype=np.float64)[:, None], np.nan)
        TX2, oil2 = A["TX"].copy(), A["oil"].copy()
        TX2[i + 1:] = rng.uniform(100, 5000, TX2[i + 1:].shape)
        oil2[i + 1:] = rng.uniform(20, 120, oil2[i + 1:].shape)
        A2 = {**A, "L": L2, "last": pd.DataFrame(pos).ffill().to_numpy(), "TX": TX2, "oil": oil2}
        b = direct_block(df, A2, i, 16)
        feats = [c for c in direct_features(A) if c not in CATEGORICAL]
        same = np.allclose(a[feats].to_numpy(float), b[feats].to_numpy(float), equal_nan=True)
        print(f"[LEAK CHECK] {name} origin {A['dates'][i].date()}: features unchanged after scrambling "
              f"future sales = {same}", flush=True)
        if not same:
            raise AssertionError("Future sales leak into direct features")
        print(a.loc[a.h.isin([1, 8, 16])].head(3)[["date", "store_nbr", "family", "h", "sales", "mean_7",
              "mean_28", "dow_mean_4", "days_since_sale", "promo_next16", "sales_lag_364"]].to_string(), flush=True)
        ex = [c for p in A["extra"] for c in DIRECT_EXTRA[p]]
        if ex:
            print(a.loc[a.h.isin([1, 16])].head(2)[["date", "store_nbr", "family", "h"] + ex].to_string(), flush=True)
            print("[EXTRA] NaN share: " + ", ".join(f"{c} {a[c].isna().mean():.3f}" for c in ex), flush=True)


def run_direct(mode: str, output_dir: Path | None, periods: list[str], check_only: bool = False,
               n_origins: int = DIRECT_ORIGINS, extra: list[str] | None = None, params: dict | None = None,
               bt_fixed_iter: int | None = None, split: str = "global", model: str = "lgbm",
               linear: str | None = None) -> None:
    """D1/D2/D3 direct model vs Trial17 (cached fixed-iteration predictions), closure rows dropped from training.

    Iterations (same protocol as run_variant_fold23): Fold2/Fold3 cross (each part early-stops on its own fold,
    the other fold uses that count); Fold1 uses its own Fold2 count; backtests: inner holdout = the origin 16 days
    before the cutoff (early stopping there), then refit on the full sample set. Closure days are not scored.
    """
    import time
    os.chdir(PROJECT_ROOT)
    t_all = time.time()
    raw, test, holidays = original_pipeline()
    df = prepare_features(raw)
    del raw, test, holidays
    gc.collect()
    A = direct_arrays(df)
    A["extra"] = list(extra or [])
    if model == "nn" and params and "n_layers" in params:  # Optuna NN json -> NN config
        params = {"hidden": tuple(max(32, params["width1"] // 2 ** k) for k in range(params["n_layers"])),
                  "lr": params["lr"], "alpha": params["alpha"], "batch": params["batch"]}
    if linear:  # (2) trend model: "alone" = linear forecast only, "init" = LightGBM on the residual (init_score)
        H = df["holiday_count"].to_numpy(dtype=np.float64).reshape(A["S"], A["T"]).T > 0
        A["hol"], A["linear"] = (H.mean(1) > 0.5).astype(float), linear
        print(f"[DIRECT] linear trend model ({linear}): holiday-flag dates {int(A['hol'].sum())}", flush=True)
    FEATS = direct_features(A)
    print(f"[DIRECT] extra feature sets {A['extra'] or 'none'}: {[c for p in A['extra'] for c in DIRECT_EXTRA[p]]}", flush=True)
    print(f"[DIRECT] arrays {A['T']} days x {A['S']} series | {(time.time() - t_all) / 60:.1f} min", flush=True)
    direct_leak_check(df, A)
    if check_only:
        i = A["dates"].get_loc(pd.Timestamp(SPECS["fold2"]["train_end"]))
        tr = direct_train(df, A, i)
        print(f"[CHECK] fold2 train samples {len(tr):,} | origins {tr.origin.nunique()} "
              f"({tr.origin.min().date()} ~ {tr.origin.max().date()}) | h counts {tr.h.value_counts().sort_index().tolist()}"
              f" | closure rows {int(closure_mask(tr).sum())}", flush=True)
        return
    groups = direct_family_groups(df, split)
    parts = [(lo, hi, g) for lo, hi in DIRECT_SPLITS[mode] for g in groups]
    print(f"[DIRECT] split {split}: {len(groups)} group(s) x {len(DIRECT_SPLITS[mode])} h part(s) = {len(parts)} models "
          f"per fit | " + " ; ".join(f"{g}: {len(f)} fam" for g, f in groups.items()), flush=True)
    output = output_dir or PROJECT_ROOT / "results/direct_model" / f"{mode}_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True)
    save_json({"mode": mode, "model": model, "linear": linear, "nn": {**NN_PARAMS, **(params or {})} if model == "nn" else None, "split": split, "groups": groups, "parts": parts, "features": FEATS, "extra": A["extra"], "params": {**TRIAL17_PARAMS, **(params or {})},
               "origins": f"{n_origins} same-weekday origins (origin-7k), targets <= cutoff",
               "drop_closures_train": CLOSURE_RUNS, "closure_days_scored": False, "periods": periods,
               "iterations": "F2/F3 cross, F1 = own F2, BT inner holdout (origin cutoff-16) then refit",
               "trial17": {k: f"results/trial17_fixediter_cache/{k}_iter{v}.npy" for k, v in T17_CACHE_ITER.items()}},
              output / "config.json")
    print(f"[DIRECT {mode.upper()}] origins {n_origins} | {len(parts)} model(s) per period | periods {periods} | output {output}", flush=True)

    def samples(cutoff_i, label):
        tr = direct_train(df, A, cutoff_i, n_origins)
        closed = closure_mask(tr)
        print(f"[{label}] train samples {len(tr):,} (closure rows dropped {int(closed.sum()):,}) | origins "
              f"{tr.origin.min().date()} ~ {tr.origin.max().date()}", flush=True)
        return tr.loc[~closed].reset_index(drop=True)

    def fit_parts(tr, va, iters, label):
        pred, best = np.full(len(va), np.nan), []
        for n_part, (lo, hi, g) in enumerate(parts):
            t0 = time.time()
            ft, fv = tr.family.astype(str).isin(groups[g]).to_numpy(), va.family.astype(str).isin(groups[g]).to_numpy()
            mt, mv = tr.h.between(lo, hi).to_numpy() & ft, va.h.between(lo, hi).to_numpy() & fv
            xt, xv = make_matrices(tr.loc[mt], va.loc[mv], FEATS)
            n_iter = None if iters is None else iters[n_part]
            print(f"[{label}] part {n_part + 1}/{len(parts)} h={lo}~{hi} group {g} | train {mt.sum():,} valid {mv.sum():,} | "
                  f"{'early stopping' if n_iter is None else f'fixed {n_iter} iterations'}", flush=True)
            if linear == "alone":  # linear forecast only (no trees)
                p, b = va.loc[mv, "lin_fc"].to_numpy(), 0
            elif linear == "init":  # trees on the residual of the linear forecast
                p, b = fit_fixed_or_early(xt, tr.loc[mt, TARGET], xv, va.loc[mv, TARGET], n_iter, extra_params=params,
                                          init=tr.loc[mt, "lin_fc"].to_numpy(), init_v=va.loc[mv, "lin_fc"].to_numpy())
            elif model == "nn":  # n_iter = epochs
                p, b = fit_nn_fixed_or_early(xt, tr.loc[mt, TARGET], xv, va.loc[mv, TARGET], n_iter, nn=params)
            else:
                p, b = fit_fixed_or_early(xt, tr.loc[mt, TARGET], xv, va.loc[mv, TARGET], n_iter, extra_params=params)
            pred[mv] = p
            best.append(b)
            print(f"[{label}] part {n_part + 1}/{len(parts)} done: best_iter={b} | "
                  f"part RMSLE {metrics(va.loc[mv, 'sales'].to_numpy(), p)['rmsle']:.6f} | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
            del xt, xv
            gc.collect()
        return pred, best

    own = {}
    overall = []
    for n_period, fold in enumerate(periods, 1):
        t_fold = time.time()
        spec = DIRECT_PERIODS[fold]
        ci = A["dates"].get_loc(pd.Timestamp(spec["train_end"]))
        label = f"{fold.upper()} {n_period}/{len(periods)}"
        print(f"\n=== [{label}] origin {spec['train_end']} -> scored {spec['valid_start']} ~ {spec['valid_end']}",
              flush=True)
        va = direct_block(df, A, ci, 16)
        tr = samples(ci, label)
        if fold in SPECS:
            other = {"fold2": "fold3", "fold3": "fold2"}[fold]
            for f in (fold, other):  # own early-stopping counts for both folds (cached within this run)
                if f not in own:
                    if f == fold:
                        _, own[f] = fit_parts(tr, va, None, f"{label} early-stop {f}")
                    else:
                        oi = A["dates"].get_loc(pd.Timestamp(SPECS[f]["train_end"]))
                        _, own[f] = fit_parts(samples(oi, f"{other.upper()} for iterations"),
                                              direct_block(df, A, oi, 16), None, f"{label} early-stop {f}")
            iters = own[other]
            print(f"[{label}] cross iterations from {other}: {iters}", flush=True)
        elif fold == "fold1":
            if "fold2" not in own:
                oi = A["dates"].get_loc(pd.Timestamp(SPECS["fold2"]["train_end"]))
                _, own["fold2"] = fit_parts(samples(oi, "FOLD2 for iterations"), direct_block(df, A, oi, 16),
                                            None, f"{label} early-stop fold2")
            iters = own["fold2"]
            print(f"[{label}] iterations from own Fold2: {iters}", flush=True)
        elif bt_fixed_iter:
            iters = [bt_fixed_iter] * len(parts)
            print(f"[{label}] fixed iterations {iters} (--direct-bt-iter, no inner holdout)", flush=True)
        else:
            ii = ci - 16
            print(f"[{label}] inner holdout origin {A['dates'][ii].date()}", flush=True)
            _, iters = fit_parts(samples(ii, f"{label} inner"), direct_block(df, A, ii, 16), None, f"{label} inner")
        pred, best = fit_parts(tr, va, iters, f"{label} final")
        base = np.load(PROJECT_ROOT / "results/trial17_fixediter_cache" / f"{fold}_iter{T17_CACHE_ITER[fold]}.npy")
        if len(base) != len(va):
            raise ValueError("Trial17 cache length mismatch")
        closed = closure_mask(va).to_numpy()
        sc = ~closed
        y = va["sales"].to_numpy(dtype=np.float64)
        d, b = metrics(y[sc], pred[sc]), metrics(y[sc], base[sc])
        row = {"fold": fold, "model": mode, "trial17_rmsle": b["rmsle"], "direct_rmsle": d["rmsle"],
               "delta_rmsle": d["rmsle"] - b["rmsle"], "direct_mean_log_error": d["mean_log_error"],
               "trial17_mean_log_error": b["mean_log_error"], "scored_rows": int(sc.sum()),
               "closure_rows_not_scored": int(closed.sum()), "iterations": str(best),
               "n_train": len(tr), "minutes": (time.time() - t_fold) / 60}
        overall.append(row)
        paired = va[ROW_KEYS + ["sales", "onpromotion", "h"]].copy()
        paired["closed"] = closed
        paired["baseline_pred_log_unclipped"] = base
        paired["experiment_pred_log_unclipped"] = pred
        save_csv(paired, output / f"{fold}_paired_predictions.csv")
        save_csv(pd.DataFrame(overall), output / "overall_comparison.csv")
        print(f"[{fold.upper()} DONE] {mode} RMSLE={d['rmsle']:.6f} | Trial17 {b['rmsle']:.6f} | "
              f"diff {row['delta_rmsle']:+.6f} | iters {best} | {row['minutes']:.1f} min | "
              f"elapsed {(time.time() - t_all) / 60:.1f} min", flush=True)
        del tr, va, paired
        gc.collect()
    print(pd.DataFrame(overall).round(6).to_string(index=False))
    print("[COMPLETE]", output, flush=True)


def main() -> None:
    if os.environ.get("LOW_PRIORITY") and sys.platform == "win32":  # keep the laptop responsive during long runs
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--no-save-models", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--ridge-cv-fold23", action="store_true", help="Evaluate Ridge on folds 2 and 3")
    modes.add_argument("--rf-cv-fold23", action="store_true",
                        help="Compare standalone RF and the fixed routed blend on folds 2/3")
    modes.add_argument("--group-fold23", choices=["store_nbr", "family"],
                        help="One Trial17 LightGBM per store or per family on folds 2/3")
    parser.add_argument("--fixed-iter-from", type=Path,
                        help="With --group-fold23: earlier run dir; use the other fold's best_iteration")
    # "trial17": plain Trial17 (25 features, TRIAL17_PARAMS) retrained by this function, e.g. with --drop-closures
    modes.add_argument("--variant-fold23", choices=["linear_tree", "ridge_residual", "tweedie", "family_uplift", "past_rolling", "past_ema", "store_cv", "trial17", "nn"],
                        help="Single global LightGBM variant vs Trial17 on folds 2/3")
    parser.add_argument("--group-extra-feature", choices=["rate7_28", "family721", "roll_7_28", "roll_28_56", "lag350", "recent7", "yoy7"],
                        help="With --group-fold23: add one feature to the group models only")
    parser.add_argument("--group-only", help="With --group-fold23: train only this one group (Trial17 skipped)")
    parser.add_argument("--iter-mode", choices=["early", "cross"], default="early")
    parser.add_argument("--backtests", nargs="+", choices=list(BT_SPECS),
                        help="With --group-fold23: run on 2016 backtests instead (Trial17 retrained in-script)")
    parser.add_argument("--ridge-features", type=int, choices=[25, 26], default=25)
    parser.add_argument("--past-windows", type=int, nargs=2,
                        help="With --variant-fold23 past_rolling/past_ema: two windows/spans (shift 16)")
    parser.add_argument("--bt-fixed-iter", type=int,
                        help="With --variant-fold23 --backtests: fixed variant iterations (no inner early stopping)")
    parser.add_argument("--drop-closures", action="store_true",
                        help="With --variant-fold23: drop the >=23-day store-closure rows from training only")
    parser.add_argument("--train-filter", choices=["preopen", "prelaunch"],
                        help="With --variant-fold23: drop rows before the store (preopen) / store x family "
                             "(prelaunch) first sale from training only")
    parser.add_argument("--train-start", help="With --variant-fold23: training rows from this date only")
    parser.add_argument("--recent-weight", type=float,
                        help="With --variant-fold23: sample weight for the last 365 days before the cutoff")
    parser.add_argument("--same-iter", action="store_true",
                        help="With --variant-fold23: variant uses Trial17's iterations (cross / Fold2 / inner)")
    modes.add_argument("--direct", choices=list(DIRECT_SPLITS),
                       help="Direct multi-horizon model: d1 (1 model), d2 (h 1-4/5-8/9-16), d3 (16 models)")
    parser.add_argument("--direct-periods", nargs="+", choices=list(DIRECT_PERIODS),
                        default=["fold2", "fold3", "backtest1", "backtest3", "backtest2", "fold1"])
    parser.add_argument("--direct-origins", type=int, default=DIRECT_ORIGINS,
                        help="With --direct: number of same-weekday origins (training samples)")
    parser.add_argument("--direct-params", type=Path,
                        help="With --direct: JSON file of LightGBM parameters overriding TRIAL17_PARAMS (e.g. Optuna)")
    parser.add_argument("--direct-bt-iter", type=int,
                        help="With --direct: fixed iterations for backtests instead of the inner-holdout early stop")
    parser.add_argument("--direct-split", choices=["global", "group6", "group4", "sales7", "vol4", "family"], default="global",
                        help="With --direct: one model (global), 6 family groups by sales level, or 33 family models")
    parser.add_argument("--direct-linear", choices=["alone", "init"],
                        help="With --direct: (2) per-series linear trend model alone, or as init_score of the trees")
    parser.add_argument("--direct-model", choices=["lgbm", "nn"], default="lgbm",
                        help="With --direct: LightGBM (default) or a tabular MLP (sklearn, same features/samples)")
    parser.add_argument("--direct-extra", nargs="+", choices=list(DIRECT_EXTRA), default=[],
                        help="With --direct: extra feature sets p1 (upper-level flow), p2 (weekday ratio), "
                             "p3 (zero/small sales), p4 (transactions, payday, oil)")
    args = parser.parse_args()
    if args.direct:
        run_direct(args.direct, args.output_dir.resolve() if args.output_dir else None, args.direct_periods,
                   args.check_only, args.direct_origins, args.direct_extra,
                   json.loads(args.direct_params.read_text()) if args.direct_params else None, args.direct_bt_iter,
                   args.direct_split, args.direct_model, args.direct_linear)
        return
    if args.variant_fold23:
        run_variant_fold23(args.variant_fold23, (args.reference_dir or REFERENCE_DIR).resolve(),
                           args.output_dir.resolve() if args.output_dir else None,
                           args.iter_mode, args.ridge_features,
                           args.fixed_iter_from.resolve() if args.fixed_iter_from else None,
                           {k: BT_SPECS[k] for k in args.backtests} if args.backtests else None,
                           args.past_windows, args.drop_closures, args.bt_fixed_iter,
                           args.train_filter, args.train_start, args.recent_weight, args.same_iter)
        return
    if args.group_fold23:
        run_group_fold23(args.group_fold23, (args.reference_dir or REFERENCE_DIR).resolve(),
                         args.output_dir.resolve() if args.output_dir else None,
                         args.fixed_iter_from.resolve() if args.fixed_iter_from else None,
                         {k: BT_SPECS[k] for k in args.backtests} if args.backtests else None,
                         args.group_extra_feature, args.group_only)
        return
    if args.rf_cv_fold23 or args.ridge_cv_fold23:
        method = "ridge" if args.ridge_cv_fold23 else "rf"
        run_candidate_fold23(method, (args.reference_dir or RF_REFERENCE).resolve(),
                      args.output_dir.resolve() if args.output_dir else None, args.check_only)
        return
    reference_dir = (args.reference_dir or REFERENCE_DIR).resolve()
    output = (
        args.output_dir.resolve() if args.output_dir is not None
        else PROJECT_ROOT / "results" / "trial17_single_feature_results"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    print("Fold 2 + Fold 3 | Trial17 feature experiments", flush=True)
    for model, added_features in EXPERIMENTS.items():
        print(f"  {model}: Base25 + {' + '.join(added_features)}", flush=True)
    print("Output:", output, flush=True)

    reference_scores = pd.read_csv(reference_dir / "model_scores_and_iterations.csv")
    reference_scores = reference_scores.loc[reference_scores["model"].eq("baseline")].set_index("fold")
    if Path.cwd() != PROJECT_ROOT:
        os.chdir(PROJECT_ROOT)
    raw, test, holidays = original_pipeline()
    df = prepare_features(raw)
    del raw, test, holidays
    gc.collect()

    store_ratio = add_store_sales_ratio(df)
    family_uplift = add_family_sales_uplift(df)
    if not args.check_only:
        save_json({
            "reference_dir": str(reference_dir),
            "features": {"trial17": BASE_FEATURES, **FEATURE_SETS},
            "params": TRIAL17_PARAMS,
            "folds": SPECS,
            "validation_features": "Both features use only sales before the fold and are frozen for 16 days.",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "early_stopping_metric": "unclipped log RMSE",
            "reported_metric": "clipped-sales RMSLE",
            "submission_stores": sorted(SUBMISSION_STORES),
        }, output / "config.json")

    model_scores = []
    overall = []
    store_reports = []
    family_reports = []
    selected_reports = []
    baseline_scores = {}
    columns = [
        "fold", "model", "baseline_rmsle", "experiment_rmsle", "delta_rmsle",
        "baseline_best_iteration", "experiment_best_iteration",
    ]
    for model, added_features in EXPERIMENTS.items():
        print(f"\n[EXPERIMENT] {model}", flush=True)
        for fold, spec in SPECS.items():
            train, valid = make_split(df, spec, store_ratio, family_uplift)
            base, baseline_score = load_trial17_predictions(valid, fold, reference_dir, reference_scores)
            print(f"[CHECK] {fold}: {len(train):,} train / {len(valid):,} valid rows; "
                  f"Trial17 RMSLE={baseline_score['rmsle']:.6f}; "
                  f"feature coverage={valid[added_features].notna().sum().to_dict()}",
                  flush=True)
            if args.check_only:
                continue

            baseline_scores[fold] = baseline_score
            actual = valid["sales"].to_numpy(dtype=np.float64)
            selected = valid["store_nbr"].isin(SUBMISSION_STORES).to_numpy()
            pred, score = train_one(train, valid, fold, model, output, save_models=not args.no_save_models)
            model_scores.append(score)
            overall.append({
                **scored_pair(actual, base, pred, fold, model=model, feature=" + ".join(added_features)),
                "baseline_best_iteration": baseline_score["best_iteration"],
                "experiment_best_iteration": score["best_iteration"],
            })
            for column, reports, filename in [
                ("store_nbr", store_reports, "store_comparison"),
                ("family", family_reports, "family_comparison"),
            ]:
                report = row_group_report(valid, base, pred, fold, column)
                report.insert(1, "model", model)
                reports.append(report)
                save_csv(report, output / f"{fold}_{model}_{filename}.csv")

            selected_reports.append(scored_pair(actual[selected], base[selected], pred[selected], fold, model=model))
            paired = valid[ROW_KEYS + ["sales", "onpromotion"] + added_features].copy()
            paired["baseline_pred_log_unclipped"] = base
            paired["experiment_pred_log_unclipped"] = pred
            paired["baseline_pred_sales"] = np.expm1(np.maximum(base, 0))
            paired["experiment_pred_sales"] = np.expm1(np.maximum(pred, 0))
            paired["baseline_log_error"] = np.maximum(base, 0) - np.log1p(actual)
            paired["experiment_log_error"] = np.maximum(pred, 0) - np.log1p(actual)
            save_csv(paired, output / f"{fold}_{model}_paired_predictions.csv")
            del train, valid, paired
            gc.collect()

        if args.check_only:
            continue

        comparison = pd.DataFrame(overall)
        save_csv(comparison, output / "overall_comparison.csv")
        save_csv(pd.DataFrame([*baseline_scores.values(), *model_scores]), output / "model_scores_and_iterations.csv")
        save_csv(pd.concat(store_reports, ignore_index=True), output / "store_comparison.csv")
        save_csv(pd.concat(family_reports, ignore_index=True), output / "family_comparison.csv")
        save_csv(pd.DataFrame(selected_reports), output / "submission_11_stores_comparison.csv")
        print(f"\n[RESULTS SAVED] {model} | {output}", flush=True)
        experiment_summary = comparison.loc[comparison["model"].eq(model), columns]
        print(experiment_summary.round(6).to_string(index=False), flush=True)

    if args.check_only:
        print("[CHECK OK] Both fold references and feature generation verified.", flush=True)
        return

    print("[COMPLETE]", output, flush=True)


if __name__ == "__main__":
    main()
