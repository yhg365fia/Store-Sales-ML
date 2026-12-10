"""Optuna tuning of D1 (20 origins, no extra features): only the LightGBM parameters change.

Objective (lower = better): 0.4 * F2 + 0.6 * F3, each = RMSLE change when D1 is swapped for the trial model at the
D slot of the 0.40963 configuration (C+11' 40 / 7·14 45 / D 15; excluded families C+11' 85 / D 15; Zero28 last).
Speed-up: each fold early-stops on itself (own iterations; optimistic for every trial alike). Final candidates are
re-run with the cross protocol on all 6 periods:  py -u src/modeling.py --direct d1 --direct-params <json>.
Fixed: features, 20 origins, closure rows dropped from training, closure days unscored. Process priority below normal.
Trial 0 = the current D1 parameters (reference). Study stored in sqlite (resumable).

Run from the project root:  py -u src/optuna_d1.py [minutes, default 90]
"""
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

import modeling as M
from analyze_direct import OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import D1, WIN, ZP, aligned
from make_submission_dropd_groups import blend

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL
MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 90
OUTD = OUT / "optuna_d1"
FOLDS = {"F2": "fold2", "F3": "fold3"}
WEIGHT = {"F2": 0.4, "F3": 0.6}


def setup(dref=D1):  # ref: D slot model of the reference config (D1 -> 0.40963, D13 run -> 0.40911)
    t0 = time.time()
    raw, test, hol = M.original_pipeline()
    df = M.prepare_features(raw)
    del raw, test, hol
    A = M.direct_arrays(df)
    base = baseline()
    data = {}
    for tag, fold in FOLDS.items():
        ci = A["dates"].get_loc(pd.Timestamp(M.SPECS[fold]["train_end"]))
        tr = M.direct_train(df, A, ci)
        tr = tr.loc[~M.closure_mask(tr)].reset_index(drop=True)
        va = M.direct_block(df, A, ci, 16)
        xt, xv = M.make_matrices(tr, va, M.DIRECT_FEATURES)
        vkey = pd.MultiIndex.from_arrays([va.date.dt.strftime("%Y-%m-%d"), va.store_nbr, va.family])
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        dd = aligned(dref / f"{fold}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
        f = ZP / f"w20_f23_20261206_155501" / f"{fold}_paired_predictions.csv"
        v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
        c = fin + weights(ref)["trial17"] * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                             - np.clip(v["baseline_pred_log_unclipped"], 0, None))
        y = np.log1p(ref.sales.to_numpy())
        sc = ~dd["closed"].astype(bool)
        no = np.zeros(len(y), bool)
        p0 = blend(c, r714, np.clip(dd["experiment_pred_log_unclipped"], 0, None), keep, no, zm)
        b0 = float(np.sqrt(np.mean((np.clip(p0, 0, None) - y)[sc] ** 2)))
        data[tag] = dict(xt=xt, yt=tr[M.TARGET], xv=xv, yv=va[M.TARGET], vkey=vkey, rkey=rkey, c=c, r714=r714,
                         keep=keep, zm=zm, y=y, sc=sc, b0=b0, no=no,
                         d1_alone=float(np.sqrt(np.mean((np.clip(dd["experiment_pred_log_unclipped"], 0, None) - y)[sc] ** 2))))
        print(f"[SETUP] {tag}: train {len(tr):,} valid {len(va):,} | 0.40963 cfg RMSLE {b0:.6f} | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return data


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    data = setup()
    log = OUTD / "trials.csv"

    def objective(trial):
        p = {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
             "num_leaves": trial.suggest_int("num_leaves", 31, 255),
             "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
             "subsample": trial.suggest_float("subsample", 0.5, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
             "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10, log=True),
             "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0)}
        t0 = time.time()
        res = {}
        for tag, d in data.items():
            pred, best = M.fit_fixed_or_early(d["xt"], d["yt"], d["xv"], d["yv"], None, extra_params=p)
            N = np.clip(pd.Series(pred, index=d["vkey"]).reindex(d["rkey"]).to_numpy(), 0, None)
            pb = blend(d["c"], d["r714"], N, d["keep"], d["no"], d["zm"])
            e = (np.clip(pb, 0, None) - d["y"])[d["sc"]]
            alone = float(np.sqrt(np.mean((N - d["y"])[d["sc"]] ** 2)))
            res[tag] = {"swap": float(np.sqrt(np.mean(e ** 2))) - d["b0"], "alone": alone - d["d1_alone"], "iter": best}
            trial.set_user_attr(f"{tag}_iter", best)
            trial.set_user_attr(f"{tag}_swap", res[tag]["swap"])
            trial.set_user_attr(f"{tag}_alone", res[tag]["alone"])
        obj = sum(WEIGHT[t] * res[t]["swap"] for t in res)
        mins = (time.time() - t0) / 60
        print(f"[TRIAL {trial.number}] obj {obj * 1e6:+.0f} | F2 swap {res['F2']['swap'] * 1e6:+.0f} (iter {res['F2']['iter']}) "
              f"| F3 swap {res['F3']['swap'] * 1e6:+.0f} (iter {res['F3']['iter']}) | alone vs D1 F2 "
              f"{res['F2']['alone'] * 1e6:+.0f} F3 {res['F3']['alone'] * 1e6:+.0f} | {mins:.1f} min | "
              + json.dumps({k: round(v, 4) for k, v in p.items()}), flush=True)
        row = {"trial": trial.number, "obj": obj, **{f"{t}_{k}": v for t in res for k, v in res[t].items()}, **p,
               "minutes": mins}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        return obj

    study = optuna.create_study(direction="minimize", study_name="d1", load_if_exists=True,
                                storage=f"sqlite:///{(OUTD / 'study.db').as_posix()}",
                                sampler=optuna.samplers.TPESampler(seed=42))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if len(study.trials) == 0:
        t = M.TRIAL17_PARAMS
        study.enqueue_trial({k: t[k] for k in ["learning_rate", "num_leaves", "min_child_samples", "subsample",
                                               "colsample_bytree", "reg_lambda", "reg_alpha"]})
    print(f"[OPTUNA] {MINUTES:.0f} min budget | trial 0 = current D1 parameters", flush=True)
    study.optimize(objective, timeout=MINUTES * 60, gc_after_trial=True)
    df = study.trials_dataframe().sort_values("value")
    df.to_csv(OUTD / "study_trials_sorted.csv", index=False)
    print("[TOP 5]\n" + df.head(5).to_string(index=False), flush=True)
    for rank, t in enumerate(study.trials_dataframe().sort_values("value").head(3).itertuples(), 1):
        params = study.trials[t.number].params
        (OUTD / f"top{rank}_trial{t.number}.json").write_text(json.dumps(params, indent=1))
    print("[OPTUNA DONE]", OUTD, flush=True)


if __name__ == "__main__":
    main()
