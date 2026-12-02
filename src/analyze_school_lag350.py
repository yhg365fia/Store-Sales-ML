"""School-only LightGBM (stage 1: 25 features, stage 2: +sales_lag_350) swapped into the Best-Public blend.

Best Public (0.41381): C+11 x0.35 + rolling dropclos 7/14 45% + 7/28 20% (excl 4 families), Zero28.
Swap = SCHOOL AND OFFICE SUPPLIES rows replaced 100% by the school model (Zero28 kept). No training.
Iterations: F2/F3 cross-fixed (other fold's early-stopping iter), F1 fixed from Fold2,
BT1/2/3 early stopping on the scored window (uses BT answers, same as the stage-1 run of 11/23).

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_school_lag350.py [--variant recent7|yoy7] [--periods F2 F3]
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.argv += ["--family", "SCHOOL AND OFFICE SUPPLIES"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_g2_tweedie_ratio as A  # noqa: E402

R = A.ROOT / "results"
last = lambda pat: sorted(R.glob(pat))[-1]
S1 = {"F2": R / "per_family_lgbm_fixediter_fold23/20261123_191310_211089/fold2",
      "F3": R / "per_family_lgbm_fixediter_fold23/20261123_191310_211089/fold3",
      "F1": R / "per_family_lgbm_fold1_fixediter/20261124_190805/fold1",
      "BT1": R / "per_family_lgbm_backtest/20261123_205317_853754/backtest1",
      "BT2": R / "per_family_lgbm_backtest/20261123_205317_853754/backtest2",
      "BT3": last("per_family_lgbm_only_school_backtest/*") / "backtest3"}
opt = lambda k: sys.argv[sys.argv.index(k) + 1:] if k in sys.argv else []
V = (opt("--variant") or ["lag350"])[0]  # lag350 | recent7 | yoy7
PERIODS = opt("--periods")
PERIODS = PERIODS[:next((i for i, p in enumerate(PERIODS) if p.startswith("--")), len(PERIODS))] or \
    ["F2", "F3", "BT1", "BT3", "BT2", "F1"]
# stage-2/3 run dirs (resolved lazily: Fold2/3-only variants have no backtest runs)
S2 = {"F2": (f"per_family_lgbm_{V}_only_school_fixediter_fold23/*", "fold2"),
      "F3": (f"per_family_lgbm_{V}_only_school_fixediter_fold23/*", "fold3"),
      "F1": (f"per_family_lgbm_{V}_only_school_fixediter_backtest/*", "fold1"),
      "BT1": (f"per_family_lgbm_{V}_only_school_backtest/*", "backtest1"),
      "BT2": (f"per_family_lgbm_{V}_only_school_backtest/*", "backtest2"),
      "BT3": (f"per_family_lgbm_{V}_only_school_backtest/*", "backtest3")}


def main():
    rows = []
    for tag in PERIODS:
        y, fin, zm = A.cache[f"{tag}_y"], A.cache[f"{tag}_fin"], A.cache[f"{tag}_zm"]
        ref, _, r14, r28 = A.load(tag)
        g = ref.family.eq(A.FAM).to_numpy()
        roll = 0.45 * r14[A.col].to_numpy() + 0.20 * r28[A.col].to_numpy()
        keep = ref.family.isin(A.EXCL).to_numpy()
        p = np.where(zm, 0.0, np.where(keep, fin, 0.35 * fin + roll))
        sr = lambda v: float(np.expm1(np.clip(v[g], 0, None)).sum() / np.expm1(y[g]).sum())
        row = {"period": tag, "rows": int(g.sum()), "all_best": A.rmsle(p, y), "school_best": A.rmsle(p[g], y[g]),
               "sum_ratio_best": sr(p)}
        for name, path in [("s1", S1[tag]), ("s2", last(S2[tag][0]) / S2[tag][1])]:
            d = pd.read_csv(f"{path}_paired_predictions.csv", parse_dates=["date"])
            fp = ref[A.KEYS].merge(d[A.KEYS + [A.col]], on=A.KEYS, how="left")[A.col].to_numpy()
            assert not np.isnan(fp[g]).any(), f"{tag} {name} missing school rows"
            q = p.copy()
            q[g] = np.where(zm[g], 0.0, fp[g])
            row.update({f"school_{name}": A.rmsle(q[g], y[g]), f"d_all_{name}": A.rmsle(q, y) - row["all_best"],
                        f"sum_ratio_{name}": sr(q)})
        row["d_all_s2_vs_s1"] = row["d_all_s2"] - row["d_all_s1"]
        rows.append(row)
        print(f"[{tag}] done", flush=True)
    t = pd.DataFrame(rows)
    out = R / "best_public_error_rank" / (f"school_{V}_" +datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    t.to_csv(out / "swap.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t.round(6).to_string(index=False))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
