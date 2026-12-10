"""Optuna tuning of the direct-model MLP (--direct-model nn): only the NN hyperparameters change.

Objective (lower = better): 0.4 * F2 + 0.6 * F3, each = RMSLE change when D13 (Optuna #13 LightGBM) is swapped for
the trial MLP at the D slot of the 0.40911 configuration. Each fold early-stops on itself (own epochs; optimistic for
every trial alike); final candidates are re-run with the cross protocol via modeling.py --direct-model nn.
Fixed: features, 20 origins, closure rows dropped from training, closure days unscored. Priority below normal.
Trial 0 = the default NN (NN_PARAMS). Study in sqlite (resumable).

Run from the project root:  py -u src/optuna_nn.py [minutes, default 90]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

import modeling as M
from analyze_direct import OUT
from make_submission_dropd_groups import blend
from optuna_d1 import WEIGHT, setup  # sets process priority below normal on import

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 90
D13 = M.PROJECT_ROOT / "results/direct_model/d1_optuna_t13_20261208_162952"
OUTD = OUT / "optuna_nn"
WIDTHS = [64, 128, 256, 512]


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    data = setup(D13)
    log = OUTD / "trials.csv"

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        w1 = trial.suggest_categorical("width1", WIDTHS)
        cfg = {"hidden": tuple(max(32, w1 // 2 ** k) for k in range(n_layers)),
               "lr": trial.suggest_float("lr", 2e-4, 3e-3, log=True),
               "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
               "batch": trial.suggest_categorical("batch", [512, 1024, 2048, 4096]),
               "patience": 3}
        t0 = time.time()
        res = {}
        for tag, d in data.items():
            print(f"[TRIAL {trial.number}] {tag} {cfg}", flush=True)
            pred, best = M.fit_nn_fixed_or_early(d["xt"], d["yt"], d["xv"], d["yv"], None, nn=cfg)
            N = np.clip(pd.Series(pred, index=d["vkey"]).reindex(d["rkey"]).to_numpy(), 0, None)
            pb = blend(d["c"], d["r714"], N, d["keep"], d["no"], d["zm"])
            e = (np.clip(pb, 0, None) - d["y"])[d["sc"]]
            alone = float(np.sqrt(np.mean((N - d["y"])[d["sc"]] ** 2)))
            res[tag] = {"swap": float(np.sqrt(np.mean(e ** 2))) - d["b0"], "alone": alone - d["d1_alone"], "epochs": best}
            for k, v in res[tag].items():
                trial.set_user_attr(f"{tag}_{k}", v)
        obj = sum(WEIGHT[t] * res[t]["swap"] for t in res)
        mins = (time.time() - t0) / 60
        print(f"[TRIAL {trial.number} DONE] obj {obj * 1e6:+.0f} | F2 swap {res['F2']['swap'] * 1e6:+.0f} "
              f"(ep {res['F2']['epochs']}) | F3 swap {res['F3']['swap'] * 1e6:+.0f} (ep {res['F3']['epochs']}) | "
              f"alone vs D13 F2 {res['F2']['alone'] * 1e6:+.0f} F3 {res['F3']['alone'] * 1e6:+.0f} | {mins:.1f} min | "
              + json.dumps({k: v for k, v in cfg.items()}), flush=True)
        row = {"trial": trial.number, "obj": obj, **{f"{t}_{k}": v for t in res for k, v in res[t].items()},
               **{k: str(v) for k, v in cfg.items()}, "minutes": mins}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        return obj

    study = optuna.create_study(direction="minimize", study_name="nn", load_if_exists=True,
                                storage=f"sqlite:///{(OUTD / 'study.db').as_posix()}",
                                sampler=optuna.samplers.TPESampler(seed=42))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if len(study.trials) == 0:
        study.enqueue_trial({"n_layers": 3, "width1": 256, "lr": 1e-3, "alpha": 1e-5, "batch": 1024})
    print(f"[OPTUNA NN] {MINUTES:.0f} min budget | trial 0 = default NN (256-128-64)", flush=True)
    study.optimize(objective, timeout=MINUTES * 60, gc_after_trial=True)
    df = study.trials_dataframe().sort_values("value")
    df.to_csv(OUTD / "study_trials_sorted.csv", index=False)
    print("[TOP 5]\n" + df.head(5).to_string(index=False), flush=True)
    for rank, t in enumerate(df.head(3).itertuples(), 1):
        (OUTD / f"top{rank}_trial{t.number}.json").write_text(json.dumps(study.trials[t.number].params, indent=1))
    print("[OPTUNA DONE]", OUTD, flush=True)


if __name__ == "__main__":
    main()
