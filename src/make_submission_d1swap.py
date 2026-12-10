"""0.40963 configuration with the D slot model swapped (test file). Everything else as the 0.40963 file:
non-excluded families 0.40*C+11' + 0.45*R7_14 + 0.15*D, 4 excluded families 0.85*C+11' + 0.15*D,
C+11' = C+11 with A2 w2.0 at the Trial17 slot 100%, Zero28 last. D = D1 (948 it.) -> the cached test prediction given.

Run from the project root:  py -u src/make_submission_d1swap.py <cache .npy> <label>
  e.g. results/test_pred_cache/direct_d1_optuna13_iter752.npy D1optuna13
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dropclos_models import weights
from experiment import forecast_promotion_mask, zero_mask
from make_submission_direct import CACHE, ROOT, SUB
from make_submission_dropd_groups import A2_TEST, EXCL, blend
from make_submission_t17slot import BEST


def main():
    new_path, label = Path(sys.argv[1]), sys.argv[2]
    test_raw = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    order = np.load(CACHE / "test_prepare_order.npy")
    T = np.load(CACHE / "comp_t17_iter7418.npy")[order]
    X = np.load(CACHE / "comp_t17_a2w20_iter7418.npy")[order]
    B = np.log1p(pd.read_csv(BEST).sales.to_numpy())
    r714 = np.load(CACHE / "roll_7_14_dropclos_iter6183.npy")
    r728 = np.load(CACHE / "roll_7_28_dropclos_iter3654.npy")
    te = test_raw.sort_values(["store_nbr", "family", "date"], kind="mergesort")
    load = lambda p: pd.Series(np.clip(np.load(p), 0, None), index=te.id.to_numpy()).reindex(test_raw.id).to_numpy()  # noqa: E731
    d_old, d_new = load(CACHE / "direct_d1_iter948.npy"), load(new_path)
    hist = pd.read_csv(ROOT / "data" / "train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])
    zm = np.asarray(zero_mask(hist, test_raw, test_raw.date.min(), 28)[0] & ~forecast_promotion_mask(test_raw)[0], bool)
    keep = test_raw.family.isin(EXCL).to_numpy()
    c = np.where(keep, B, (B - 0.45 * r714 - 0.20 * r728) / 0.35) + weights(test_raw)["trial17"] * (X - T)
    no = np.zeros(len(c), bool)
    base = pd.read_csv(A2_TEST)
    s0 = np.expm1(np.clip(blend(c, r714, d_old, keep, no, zm), 0, None))
    assert np.abs(s0 - base.sales.to_numpy()).max() < 1e-6, "0.40963 file not reproduced"
    print("[CHECK] 0.40963 file reproduced", flush=True)
    s1 = np.expm1(np.clip(blend(c, r714, d_new, keep, no, zm), 0, None))
    out = SUB / f"submission_best040963_{label}_zero28_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame({"id": test_raw.id, "sales": s1}).to_csv(out, index=False)
    dm = d_new - d_old
    diff = np.log1p(s1) - np.log1p(base.sales.to_numpy())
    f = test_raw.assign(diff=diff)
    print(f"[test] {out.name}\n  D model new - old (log): mean {dm.mean():+.4f} | mean |diff| {np.abs(dm).mean():.4f} | "
          f"corr {np.corrcoef(d_new, d_old)[0, 1]:.4f}")
    print(f"  file vs 0.40963: mean log diff {diff.mean():+.5f} | mean |diff| {np.abs(diff).mean():.4f} | range "
          f"{diff.min():+.3f} ~ {diff.max():+.3f} | sales sum ratio {s1.sum() / base.sales.sum():.5f} | Zero28 rows {int(zm.sum())}")
    by_date = f.groupby(f.date.dt.strftime("%m-%d"))["diff"].mean()
    print("  by date: " + " ".join(f"{k} {v:+.4f}" for k, v in by_date.items()))
    fam = f.groupby("family")["diff"].mean().sort_values()
    print("  families lowest: " + ", ".join(f"{k} {v:+.4f}" for k, v in fam.head(3).items())
          + " | highest: " + ", ".join(f"{k} {v:+.4f}" for k, v in fam.tail(3)[::-1].items()))


if __name__ == "__main__":
    main()
