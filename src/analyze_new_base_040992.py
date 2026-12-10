"""New baseline = Public 0.40992 configuration; one change at a time on saved predictions (no training).

Baseline (log, per window): non-excluded families 0.40*C+11 + 0.45*R7_14 + 0.15*D1, the 4 excluded families
0.85*C+11 + 0.15*D1, Zero28 last (C+11 with stores 18·25 closure-removed components, as in 0.41339).
Changes (one at a time):
  1. A/B Trial17 variants (zero_period_t17 runs, same iterations as Trial17):
     slot  : C+11 Trial17 component += a * (variant - its own Trial17 baseline), a = 0..1   (w_trial17 weight)
     whole : final = (1-a)*base + a*variant, a = 0.05..0.40
  2. D1 share d (0..0.40), rolling 7·14 fixed 45%, C+11 takes the rest.
  3. Zero14 instead of Zero28 (same rule: all of the last N days zero, series with forecast promotion kept).
Scoring: closure days unscored; also without the 6 closure stores.

Run from the project root:  py -u src/analyze_new_base_040992.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, MIX5, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from experiment import forecast_promotion_mask, zero_mask

ROOT = Path(__file__).resolve().parent.parent
D1 = ROOT / "results/direct_model/d1_20261206_203229"
ZP = ROOT / "results/zero_period_t17"
WIN = {"F2": "fold2", "F3": "fold3", "BT1": "backtest1", "BT3": "backtest3", "BT2": "backtest2"}
VARS = {"A2 w2.0": "w20", "A1 2015": "start2015", "A1 2016": "start2016", "A2 w1.5": "w15",
        "B1 preopen": "preopen", "B2 prelaunch": "prelaunch"}
KEYS = ["date", "store_nbr", "family"]


def rmsle(p, y, m):
    return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))


def aligned(path, rkey, cols):
    d = pd.read_csv(path)
    d = d.set_index(pd.MultiIndex.from_arrays([pd.to_datetime(d.date).dt.strftime("%Y-%m-%d"), d.store_nbr, d.family]))
    return {c: d[c].reindex(rkey).to_numpy() for c in cols}


def main():
    hist = pd.read_csv(ROOT / "data/train.csv", usecols=KEYS + ["sales"], parse_dates=["date"])
    base = baseline()
    rows = []
    for tag in MIX5:
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        w = weights(ref)["trial17"]
        dd = aligned(D1 / f"{WIN[tag]}_paired_predictions.csv", rkey,
                     ["experiment_pred_log_unclipped", "closed", "onpromotion", "sales"])
        D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
        y = np.log1p(ref.sales.to_numpy())
        assert np.allclose(np.log1p(dd["sales"]), y)
        sc = ~dd["closed"].astype(bool)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
        # Zero-N masks recomputed with the experiment.py rule; Zero28 must match the saved one
        vf = ref[KEYS].assign(date=pd.to_datetime(ref.date), onpromotion=dd["onpromotion"])
        start = vf.date.min()
        promo, _ = forecast_promotion_mask(vf)
        z = {n: np.asarray(zero_mask(hist, vf, start, n)[0] & ~promo) for n in (14, 28)}
        assert (z[28] == zm).all(), f"{tag}: Zero28 recompute differs ({int((z[28] != zm).sum())} rows)"

        def final(c11, d=0.15, zmask=zm):
            p = np.where(keep, (1 - d) * c11 + d * D, (0.55 - d) * c11 + 0.45 * r714 + d * D)
            return np.where(zmask, 0.0, p)

        p0 = final(fin)
        b_all, b_6 = rmsle(p0, y, sc), rmsle(p0, y, s6)

        def add(group, setting, share, p):
            rows.append({"group": group, "setting": setting, "share": share, "window": tag,
                         "delta": rmsle(p, y, sc) - b_all, "delta_excl6": rmsle(p, y, s6) - b_6, "base": b_all})

        for name, run in VARS.items():
            f = ZP / f"{run}_{'f23' if tag in ('F2', 'F3') else 'bt'}_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv"
            if not f.exists():
                continue
            v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
            X, T = np.clip(v["experiment_pred_log_unclipped"], 0, None), np.clip(v["baseline_pred_log_unclipped"], 0, None)
            for a in np.round(np.arange(0.05, 1.0001, 0.05), 2):
                add("T17 slot", name, a, final(fin + a * w * (X - T)))
            for a in np.round(np.arange(0.05, 0.4001, 0.05), 2):
                add("whole", name, a, np.where(zm, 0.0, (1 - a) * final(fin, zmask=np.zeros_like(zm)) + a * X))
        for d in np.round(np.arange(0.0, 0.4001, 0.05), 2):
            add("D1 share", "D1 (7·14 45%)", d, final(fin, d=d))
        add("Zero-N", "Zero14", 0, final(fin, zmask=z[14]))
        print(f"[{tag}] base 0.40992 config RMSLE {b_all:.6f} | Zero28 rows {int(zm.sum())}, Zero14 rows "
              f"{int(z[14].sum())}", flush=True)
    g = pd.DataFrame(rows)
    out = OUT / "new_base_040992"
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "grid.csv", index=False)
    summ = []
    for (grp, st), x in g.groupby(["group", "setting"], sort=False):
        pv = x.pivot(index="share", columns="window", values="delta")
        p6 = x.pivot(index="share", columns="window", values="delta_excl6")
        cols = [c for c in MIX5 if c in pv]
        mean = pv[cols].mean(axis=1)
        for label, a in [("best mean", mean.idxmin()), ("best F3", pv["F3"].idxmin())]:
            summ.append({"group": grp, "setting": st, "pick": label, "share": a, "F3": pv.loc[a, "F3"],
                         "F2": pv.loc[a, "F2"], "mean": mean[a], "mean_excl6": p6.loc[a, cols].mean(),
                         "F3_excl6": p6.loc[a, "F3"], "windows": len(cols),
                         "improved": int((pv.loc[a, cols] < 0).sum())})
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    print((s.set_index(["group", "setting", "pick"])[["share", "F3", "F2", "mean", "mean_excl6", "F3_excl6"]]
           .assign(**{c: lambda t, c=c: t[c] * 1e6 for c in ["F3", "F2", "mean", "mean_excl6", "F3_excl6"]})
           .round(1)).to_string())
    print(s[["setting", "pick", "windows", "improved"]].to_string(index=False))
    print("[saved]", out)


if __name__ == "__main__":
    main()
