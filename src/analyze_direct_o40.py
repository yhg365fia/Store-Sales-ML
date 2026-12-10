"""40-origin direct models (F2·F3): (1) standalone vs the 20-origin run, (2) D1 slot of the 0.40992 configuration
replaced by the new model (C+11 40% + rolling 7·14 45% + D 15%; 4 excluded families C+11 85% + D 15%; Zero28 last).
Closure days unscored; also without the 6 closure stores. No training.

Run from the project root:  py -u src/analyze_direct_o40.py d1=<o40 dir> [d2=<dir> d3=<dir>]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, OUT, baseline
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import D1, aligned

ROOT = Path(__file__).resolve().parent.parent
O20 = {m: ROOT / f"results/direct_model/{m}_20261206_203229" for m in ["d1", "d2", "d3"]}
WIN = {"F2": "fold2", "F3": "fold3"}


def rmsle(p, y, m):
    return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    base = baseline()
    rows = []
    for tag, fold in WIN.items():
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        y = np.log1p(ref.sales.to_numpy())
        ref1 = aligned(D1 / f"{fold}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
        sc = ~ref1["closed"].astype(bool)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()

        def final(D):
            D = np.clip(D, 0, None)
            return np.where(zm, 0.0, np.where(keep, 0.85 * fin + 0.15 * D, 0.40 * fin + 0.45 * r714 + 0.15 * D))

        p0 = final(ref1["experiment_pred_log_unclipped"])
        for m, run in runs.items():
            new = aligned(Path(run) / f"{fold}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped"])
            old = aligned(O20[m] / f"{fold}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped"])
            n, o = new["experiment_pred_log_unclipped"], old["experiment_pred_log_unclipped"]
            p1 = final(n)
            rows.append({"model": m, "window": tag,
                         "o40_alone": rmsle(n, y, sc), "o20_alone": rmsle(o, y, sc),
                         "d_alone": rmsle(n, y, sc) - rmsle(o, y, sc),
                         "d_alone_excl6": rmsle(n, y, s6) - rmsle(o, y, s6),
                         "d_in_040992": rmsle(p1, y, sc) - rmsle(p0, y, sc),
                         "d_in_040992_excl6": rmsle(p1, y, s6) - rmsle(p0, y, s6)})
    r = pd.DataFrame(rows)
    out = OUT / "o40"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "o40_vs_o20.csv", index=False)
    print(r.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
