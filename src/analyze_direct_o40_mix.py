"""40-origin D models re-mixed (F2·F3 only, no training).

(1) On the 0.40992 configuration: D slot = model M at share d (0~40%), rolling 7·14 share s (0~60%), C+11 the rest
    (rolling 7·28 0%; 4 excluded families: (1-d)*C+11 + d*M), Zero28 last. Delta vs 0.40992 (D1-20 15% / 7·14 45%).
(2) On the 0.41339 configuration: whole mix (1-a)*best + a*M, a 5~40%, Zero28 last. Delta vs 0.41339.
Models: D1-20 (reference), D1/D2/D3-40, Davg40 (log mean of the three 40-origin models).
Closure days unscored; also without the 6 closure stores.

Run from the project root:  py -u src/analyze_direct_o40_mix.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, OUT, baseline
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import aligned

ROOT = Path(__file__).resolve().parent.parent
DM = ROOT / "results/direct_model"
RUNS = {"D1-20": DM / "d1_20261206_203229", "D1-40": DM / "d1_o40_f23_20261207_163200",
        "D2-40": DM / "d2_o40_f23_20261207_163200", "D3-40": DM / "d3_o40_f23_20261207_163200"}
WIN = {"F2": "fold2", "F3": "fold3"}


def rmsle(p, y, m):
    return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))


def main():
    base = baseline()
    rows = []
    for tag, fold in WIN.items():
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        y = np.log1p(ref.sales.to_numpy())
        M, sc = {}, None
        for name, run in RUNS.items():
            a = aligned(run / f"{fold}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
            M[name] = np.clip(a["experiment_pred_log_unclipped"], 0, None)
            sc = ~a["closed"].astype(bool)
        M["Davg40"] = np.mean([np.asarray(M[k]) for k in ["D1-40", "D2-40", "D3-40"]], axis=0)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()

        def mix(D, d, s):
            return np.where(zm, 0.0, np.where(keep, (1 - d) * fin + d * D, (1 - d - s) * fin + s * r714 + d * D))

        p0 = mix(M["D1-20"], 0.15, 0.45)
        b0, b06 = rmsle(p0, y, sc), rmsle(p0, y, s6)
        q0 = np.where(zm, 0.0, b)
        c0, c06 = rmsle(q0, y, sc), rmsle(q0, y, s6)
        for name, D in M.items():
            for d in np.round(np.arange(0.0, 0.4001, 0.05), 2):
                for s in np.round(np.arange(0.0, 0.6001, 0.05), 2):
                    p = mix(D, d, s)
                    rows.append({"base": "0.40992", "model": name, "d": d, "r7_14": s, "window": tag,
                                 "delta": rmsle(p, y, sc) - b0, "delta_excl6": rmsle(p, y, s6) - b06})
            for a in np.round(np.arange(0.05, 0.4001, 0.05), 2):
                p = np.where(zm, 0.0, (1 - a) * b + a * D)
                rows.append({"base": "0.41339", "model": name, "d": a, "r7_14": np.nan, "window": tag,
                             "delta": rmsle(p, y, sc) - c0, "delta_excl6": rmsle(p, y, s6) - c06})
    g = pd.DataFrame(rows)
    out = OUT / "o40"
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "o40_mix_grid.csv", index=False)
    pv = g.pivot_table(index=["base", "model", "d", "r7_14"], columns="window", values=["delta", "delta_excl6"],
                       dropna=False).dropna(how="all")
    t = pd.DataFrame({"F3": pv[("delta", "F3")], "F2": pv[("delta", "F2")],
                      "F3_excl6": pv[("delta_excl6", "F3")], "F2_excl6": pv[("delta_excl6", "F2")]})
    t["mean2"] = (t.F2 + t.F3) / 2
    t["mean2_excl6"] = (t.F2_excl6 + t.F3_excl6) / 2
    t.to_csv(out / "o40_mix_pivot.csv")
    res = []
    for (bs, m), x in t.groupby(level=[0, 1], sort=False):
        both = x[(x.F2 < 0) & (x.F3 < 0)]
        for label, idx in [("best F3", x.F3.idxmin()), ("best mean2", x.mean2.idxmin()),
                           ("best F3 with F2<0", both.F3.idxmin() if len(both) else None)]:
            if idx is None:
                continue
            res.append({"base": bs, "model": m, "pick": label, "d": idx[2], "r7_14": idx[3], **x.loc[idx].to_dict()})
    r = pd.DataFrame(res)
    r.to_csv(out / "o40_mix_best.csv", index=False)
    pd.set_option("display.width", 250)
    show = r.copy()
    for c in ["F3", "F2", "F3_excl6", "F2_excl6", "mean2", "mean2_excl6"]:
        show[c] = (show[c] * 1e6).round(0)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
