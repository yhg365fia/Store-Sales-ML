"""Two D1 test files built from the 0.41339 file + cached test predictions (no training), Zero28 last.

0.41339 (log, non-zeroed rows): B = C+11 on the 4 excluded families, else 0.35*C+11 + 0.45*R714 + 0.20*R728
(R = closure-removed rolling test caches, the ones used by make_submission_c11_rolling2.py --drop-closures).
C+11 is solved back from B, then:
  joint : non-excluded 0.40*C+11 + 0.45*R714 + 0.00*R728 + 0.15*D1 ; excluded families 0.85*C+11 + 0.15*D1
  r728slot85 : R728 -> 0.15*R728 + 0.85*D1 (non-excluded families only; excluded families unchanged)

Run from the project root:  py -u src/make_submission_direct_slots.py
"""
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import forecast_promotion_mask, zero_mask
from make_submission_direct import BEST, CACHE, ROOT, SUB

EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]


def main():
    test_raw = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    best = pd.read_csv(BEST)
    assert best.id.equals(test_raw.id)
    B = np.log1p(best.sales.to_numpy())
    r714 = np.load(CACHE / "roll_7_14_dropclos_iter6183.npy")
    r728 = np.load(CACHE / "roll_7_28_dropclos_iter3654.npy")
    D = np.clip(np.load(CACHE / "direct_d1_iter948.npy"), 0, None)
    # D1 cache is in direct_block order (store, family, date); map to test.csv order
    te = test_raw.sort_values(["store_nbr", "family", "date"], kind="mergesort")
    d1 = pd.Series(D, index=te.id.to_numpy()).reindex(test_raw.id).to_numpy()
    hist = pd.read_csv(ROOT / "data" / "train.csv", usecols=["date", "store_nbr", "family", "sales"],
                       parse_dates=["date"])
    zero, _ = zero_mask(hist, test_raw, test_raw.date.min(), 28)
    promo, _ = forecast_promotion_mask(test_raw)
    zm = np.asarray(zero & ~promo, bool)
    keep = test_raw.family.isin(EXCL).to_numpy()
    c11 = np.where(keep, B, (B - 0.45 * r714 - 0.20 * r728) / 0.35)
    # sanity: the D1 30% file must be reproduced from this mapping
    f30 = sorted(SUB.glob("submission_best041339_directd1_30pct_zero28_*.csv"))[-1]
    rep30 = np.where(zm, 0.0, np.expm1(0.7 * B + 0.3 * d1))
    print(f"[CHECK] Zero28 rows {int(zm.sum())}, best zeros {int((best.sales == 0).sum())} | rows with B=0 outside "
          f"Zero28 {int(((B == 0) & ~zm).sum())} | D1 30% file reproduced max|diff| "
          f"{np.abs(rep30 - pd.read_csv(f30).sales.to_numpy()).max():.2e} | back-solved C+11 < 0: {int((c11 < 0).sum())}",
          flush=True)
    variants = {
        "d1-15_r714-45_r728-0": np.where(keep, 0.85 * c11 + 0.15 * d1, 0.40 * c11 + 0.45 * r714 + 0.15 * d1),
        "r728slot_d1-85": np.where(keep, c11, 0.35 * c11 + 0.45 * r714 + 0.20 * (0.15 * r728 + 0.85 * d1)),
    }
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = ROOT / "results" / "per_group_logs" / "direct_model"
    for name, p in variants.items():
        sales = np.where(zm, 0.0, np.expm1(np.clip(p, 0, None)))
        out = SUB / f"submission_best041339_{name}_zero28_{ts}.csv"
        pd.DataFrame({"id": test_raw.id, "sales": sales}).to_csv(out, index=False)
        f = test_raw[["date", "store_nbr"]].copy()
        f["diff"] = np.log1p(sales) - B
        by_date = f.groupby(f.date.dt.strftime("%m-%d"))["diff"].mean()
        by_store = f.groupby("store_nbr")["diff"].mean()
        pd.concat({"by_date": by_date}).to_csv(log / f"test_diff_by_date_{out.stem}.csv")
        by_store.to_csv(log / f"test_diff_by_store_{out.stem}.csv")
        print(f"\n[{name}] {out.name}\n  mean log diff {f['diff'].mean():+.4f} | mean |diff| {f['diff'].abs().mean():.4f} | "
              f"range {f['diff'].min():+.3f} ~ {f['diff'].max():+.3f} | sales sum ratio {sales.sum() / best.sales.sum():.4f}")
        print("  by date: " + " ".join(f"{k} {v:+.4f}" for k, v in by_date.items()))
        s = by_store.sort_values()
        print("  stores lowest: " + ", ".join(f"{k} {v:+.4f}" for k, v in s.head(4).items())
              + " | highest: " + ", ".join(f"{k} {v:+.4f}" for k, v in s.tail(4)[::-1].items()))


if __name__ == "__main__":
    main()
