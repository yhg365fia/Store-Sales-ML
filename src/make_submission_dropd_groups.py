"""0.40963 configuration (0.40992 + A2 w2.0 Trial17 slot 100%) with D1 removed in groups where the D models were
worse vs Trial17 in 3+ of 4 other windows: stores 48, 47, 44, 1, 28 and family AUTOMOTIVE (store 25 left out: closure store).
In those rows D1 15% -> 0 and C+11 / rolling 7·14 keep their ratio (0.40/0.85, 0.45/0.85; excluded families: C+11 100%).
Other rows unchanged, Zero28 last.
Validation: same rule on F2, F3, BT1, BT3, BT2 (F1 has no full blend), delta vs the 0.40963 config. Closure days
unscored; also without the 6 closure stores. Test: file + difference vs the 0.40963 file. No submission.

Run from the project root:  py -u src/make_submission_dropd_groups.py [stores, default 48,47,44,1,28] [none = keep AUTOMOTIVE]
"""
from datetime import datetime

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, MIX5, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import D1, WIN, ZP, aligned
from experiment import forecast_promotion_mask, zero_mask
from make_submission_direct import CACHE, ROOT, SUB

import sys
STORES, FAMS = [48, 47, 44, 1, 28], ["AUTOMOTIVE"]  # overridden by the command-line arguments
A2_TEST = SUB / "submission_best040992_A2w2.0_t17slot100_zero28_20261207_170852.csv"


def rmsle(p, y, m):
    return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))


def blend(c, r714, d1, keep, tgt, zm):
    d = np.where(tgt, 0.0, 0.15)
    cw = np.where(tgt, 0.40 / 0.85, 0.40)
    rw = np.where(tgt, 0.45 / 0.85, 0.45)
    p = np.where(keep, (1 - d) * c + d * d1, cw * c + rw * r714 + d * d1)
    return np.where(zm, 0.0, p)


def validate():
    base = baseline()
    rows = []
    for tag in MIX5:
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        dd = aligned(D1 / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
        D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
        f = ZP / f"w20_{'f23' if tag in ('F2', 'F3') else 'bt'}_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv"
        v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
        c = fin + weights(ref)["trial17"] * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                             - np.clip(v["baseline_pred_log_unclipped"], 0, None))
        y = np.log1p(ref.sales.to_numpy())
        sc = ~dd["closed"].astype(bool)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
        tgt = (ref.store_nbr.isin(STORES) | ref.family.isin(FAMS)).to_numpy()
        no = np.zeros_like(tgt)
        p0, p1 = blend(c, r714, D, keep, no, zm), blend(c, r714, D, keep, tgt, zm)
        row = {"window": tag, "base_0.40963cfg": rmsle(p0, y, sc), "delta": rmsle(p1, y, sc) - rmsle(p0, y, sc),
               "delta_excl6": rmsle(p1, y, s6) - rmsle(p0, y, s6)}
        se0, se1 = (np.clip(p0, 0, None) - y) ** 2, (np.clip(p1, 0, None) - y) ** 2
        for g in [f"store {s}" for s in STORES] + FAMS:
            m = sc & (ref.store_nbr.eq(int(g.split()[1])) if g.startswith("store") else ref.family.eq(g)).to_numpy()
            row[g] = (se1[m] - se0[m]).sum() / sc.sum() * 1e6
        rows.append(row)
    r = pd.DataFrame(rows)
    print("[validation] delta vs 0.40963 config (RMSLE), group columns = contribution x1e-6", flush=True)
    print(r.assign(delta=r.delta * 1e6, delta_excl6=r.delta_excl6 * 1e6).round(1).to_string(index=False))
    return r


def test_file():
    test_raw = pd.read_csv(ROOT / "data" / "test.csv", parse_dates=["date"])
    order = np.load(CACHE / "test_prepare_order.npy")
    T = np.load(CACHE / "comp_t17_iter7418.npy")[order]
    X = np.load(CACHE / "comp_t17_a2w20_iter7418.npy")[order]
    from make_submission_t17slot import BEST
    B = np.log1p(pd.read_csv(BEST).sales.to_numpy())
    r714 = np.load(CACHE / "roll_7_14_dropclos_iter6183.npy")
    r728 = np.load(CACHE / "roll_7_28_dropclos_iter3654.npy")
    te = test_raw.sort_values(["store_nbr", "family", "date"], kind="mergesort")
    d1 = pd.Series(np.clip(np.load(CACHE / "direct_d1_iter948.npy"), 0, None), index=te.id.to_numpy()).reindex(test_raw.id).to_numpy()
    hist = pd.read_csv(ROOT / "data" / "train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])
    zero, _ = zero_mask(hist, test_raw, test_raw.date.min(), 28)
    promo, _ = forecast_promotion_mask(test_raw)
    zm = np.asarray(zero & ~promo, bool)
    keep = test_raw.family.isin(EXCL).to_numpy()
    c = np.where(keep, B, (B - 0.45 * r714 - 0.20 * r728) / 0.35) + weights(test_raw)["trial17"] * (X - T)
    tgt = (test_raw.store_nbr.isin(STORES) | test_raw.family.isin(FAMS)).to_numpy()
    base = pd.read_csv(A2_TEST)
    s0 = np.expm1(np.clip(blend(c, r714, d1, keep, np.zeros_like(tgt), zm), 0, None))
    assert np.abs(s0 - base.sales.to_numpy()).max() < 1e-6, "0.40963 file not reproduced"
    print("[CHECK] 0.40963 file reproduced", flush=True)
    s1 = np.expm1(np.clip(blend(c, r714, d1, keep, tgt, zm), 0, None))
    out = SUB / f"submission_best040963_noD1-s{"-".join(map(str, STORES))}{"-AUTO" if FAMS else ""}_zero28_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame({"id": test_raw.id, "sales": s1}).to_csv(out, index=False)
    diff = np.log1p(s1) - np.log1p(base.sales.to_numpy())
    f = test_raw.assign(diff=diff)
    print(f"[test] {out.name}\n  changed rows {int((np.abs(diff) > 1e-12).sum()):,} / {len(diff):,} (target rows "
          f"{int(tgt.sum()):,}) | mean log diff {diff.mean():+.5f} | target mean {diff[tgt].mean():+.4f}, mean |diff| "
          f"{np.abs(diff[tgt]).mean():.4f} | sales sum ratio {s1.sum() / base.sales.sum():.5f}")
    g = pd.concat([f[f.store_nbr.isin(STORES)].groupby("store_nbr")["diff"].mean(),
                   f[f.family.isin(FAMS)].groupby("family")["diff"].mean()])
    print("  by group mean log diff: " + ", ".join(f"{k} {v:+.4f}" for k, v in g.items()))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        STORES = [int(x) for x in sys.argv[1].split(",")]
    if len(sys.argv) > 2 and sys.argv[2] == "none":
        FAMS = []
    validate()
    test_file()
