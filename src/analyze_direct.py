"""Direct multi-horizon models (D1/D2/D3) vs Trial17 and inside the current best (Public 0.41339), no training.

Comparison 1: each D alone vs Trial17 alone (cached fixed-iteration predictions), per window.
Comparison 2: 0.41339 configuration = C+11 (stores 18·25 closure-removed components) + closure-removed rolling
  7·14 45% / 7·28 20% (4 families excluded); D mixed in at share a (0~100%, 5% steps) before Zero28:
  final = Zero28( (1 - a) * base + a * D ). Windows F2·F3·BT1·BT3·BT2 (5-window mean). BT2 uses C+11 as saved.
Closure days (store 18·25 2016, closure_mask) are not scored anywhere. Also RMSLE per horizon h.
Δ = experiment - reference (negative = better).

Run from the project root:  py -u src/analyze_direct.py d1=<run dir> [d2=<run dir> d3=<run dir>]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_dropclos_models import KEYS, LOGS
from analyze_dropclos_s1825_rolling import BASE, EXCL, ROLL, build_acc, rolling

ROOT = Path(__file__).resolve().parent.parent
ROLL["BT3"] = ("past_sales_backtest/past_rolling_{}_dropclos_bt3_20261130_165553", "backtest3")
WIN = {"F2": "fold2", "F3": "fold3", "BT1": "backtest1", "BT3": "backtest3", "BT2": "backtest2", "F1": "fold1"}
MIX5 = ["F2", "F3", "BT1", "BT3", "BT2"]
CLOSED6 = [18, 24, 25, 12, 14, 30]  # stores with a >=23-day closure (dropped from D training) -> also scored without them
OUT = LOGS / "direct_model"


def baseline():
    """window -> (ref frame, pre-Zero28 0.41339 log prediction, Zero28 mask)."""
    acc = build_acc()
    cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
    bt3 = pd.read_csv(LOGS.parent / ROLL["BT3"][0].format("7_14") / "backtest3_paired_predictions.csv",
                      parse_dates=["date"])
    assert np.allclose(np.log1p(bt3.sales), cache["BT3_y"])
    acc["BT3"] = {"ref": bt3, "fin": cache["BT3_fin"], "zm": cache["BT3_zm"]}  # 18·25 rows all closed -> unscored
    out = {}
    for tag in MIX5:
        a = acc[tag]
        ref = a["ref"]
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        mix = (1 - BASE[0] - BASE[1]) * a["fin"] + BASE[0] * r714 + BASE[1] * r728
        out[tag] = (ref, np.where(keep, a["fin"], mix), np.asarray(a["zm"], bool))
    return out


def rmsle(p, y):
    return float(np.sqrt(np.mean((np.clip(p, 0, None) - y) ** 2)))


def main():
    runs = dict(arg.split("=", 1) for arg in sys.argv[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    base = baseline()
    comp1, grid, hrows = [], [], []
    for name, run in runs.items():
        for tag, fold in WIN.items():
            f = Path(run) / f"{fold}_paired_predictions.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f, parse_dates=["date"])
            sc = ~d.closed.to_numpy(bool)
            y = np.log1p(d.sales.to_numpy())
            t17, dp = d.baseline_pred_log_unclipped.to_numpy(), d.experiment_pred_log_unclipped.to_numpy()
            s6 = sc & ~d.store_nbr.isin(CLOSED6).to_numpy()
            comp1.append({"model": name, "window": tag, "trial17": rmsle(t17[sc], y[sc]), "direct": rmsle(dp[sc], y[sc]),
                          "scored_rows": int(sc.sum()), "trial17_excl6": rmsle(t17[s6], y[s6]),
                          "direct_excl6": rmsle(dp[s6], y[s6])})
            for h, g in d[sc].groupby("h"):
                yh = np.log1p(g.sales.to_numpy())
                hrows.append({"model": name, "window": tag, "h": h,
                              "trial17": rmsle(g.baseline_pred_log_unclipped.to_numpy(), yh),
                              "direct": rmsle(g.experiment_pred_log_unclipped.to_numpy(), yh)})
            if tag not in base:
                continue
            ref, b, zm = base[tag]
            key = pd.MultiIndex.from_arrays([ref.date.dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
            dk = d.assign(date=d.date.dt.strftime("%Y-%m-%d")).set_index(KEYS)
            dd = np.clip(dk.experiment_pred_log_unclipped.reindex(key).to_numpy(), 0, None)
            hh = dk.h.reindex(key).to_numpy()
            msc = ~dk.closed.reindex(key).to_numpy(bool)
            yb = np.log1p(ref.sales.to_numpy())
            assert np.isfinite(dd).all() and np.allclose(yb, np.log1p(dk.sales.reindex(key).to_numpy()))
            m6 = msc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
            r0 = rmsle(np.where(zm, 0.0, b)[msc], yb[msc])
            r06 = rmsle(np.where(zm, 0.0, b)[m6], yb[m6])
            for a in np.round(np.arange(0, 1.0001, 0.05), 2):
                p = np.where(zm, 0.0, (1 - a) * b + a * dd)
                grid.append({"model": name, "window": tag, "share": a, "rmsle": rmsle(p[msc], yb[msc]),
                             "delta": rmsle(p[msc], yb[msc]) - r0, "best_public_rmsle": r0,
                             "delta_excl6": rmsle(p[m6], yb[m6]) - r06})
                if a in (0.0, 0.1, 0.2, 0.3, 0.5):
                    for h in range(1, 17):
                        m = msc & (hh == h)
                        hrows.append({"model": name, "window": tag, "h": h, f"best_public_mix{int(a * 100)}":
                                      rmsle(p[m], yb[m])})
    c1 = pd.DataFrame(comp1)
    c1["delta"] = c1.direct - c1.trial17
    c1["delta_excl6"] = c1.direct_excl6 - c1.trial17_excl6
    c1.to_csv(OUT / "comparison1_standalone.csv", index=False)
    print("\n[Comparison 1] direct alone vs Trial17 alone (closure days unscored)")
    print(c1.round(6).to_string(index=False))
    g = pd.DataFrame(grid)
    g.to_csv(OUT / "comparison2_mix_grid.csv", index=False)
    piv = g.pivot_table(index=["model", "share"], columns="window", values="delta")[MIX5]
    piv["mean5"] = piv.mean(axis=1)
    piv.to_csv(OUT / "comparison2_mix_pivot.csv")
    print("\n[Comparison 2] delta vs 0.41339 configuration by D share (Zero28 last)")
    print(piv.round(6).to_string())
    p6 = g.pivot_table(index=["model", "share"], columns="window", values="delta_excl6")[MIX5]
    p6["mean5"] = p6.mean(axis=1)
    p6.to_csv(OUT / "comparison2_mix_pivot_excl6.csv")
    print("\n[Comparison 2, closure-6 stores unscored]")
    print(p6.round(6).to_string())
    for name in runs:
        x = piv.loc[name]
        print(f"[{name}] best 5-window mean share {x.mean5.idxmin():.2f} delta {x.mean5.min():+.6f} | "
              + " ".join(f"{w} {x[w].idxmin():.2f}" for w in MIX5))
    h = pd.DataFrame(hrows).groupby(["model", "window", "h"], as_index=False).first()
    h.to_csv(OUT / "horizon_rmsle.csv", index=False)
    hm = h.groupby(["model", "h"])[["trial17", "direct"]].mean()
    hm["delta"] = hm.direct - hm.trial17
    print("\n[Per h] mean RMSLE over windows (direct alone vs Trial17 alone)")
    print(hm.round(6).to_string())
    print("[saved]", OUT)


if __name__ == "__main__":
    main()
