"""D1 feature sets (--direct-extra): standalone vs D1 and the D slot of the 0.40963 configuration swapped.

0.40963 config: non-excluded families 0.40*C+11' + 0.45*R7_14 + 0.15*D, 4 excluded families 0.85*C+11' + 0.15*D,
C+11' = C+11 with A2 w2.0 at the Trial17 slot 100%, Zero28 last. D = D1 (20 origins) -> D1 + feature set.
Closure days unscored; also without the 6 closure stores. Saved predictions only.

Run from the project root:  py -u src/analyze_d1_extra.py p1=<run dir> [p2=<dir> ...] [base=<D run dir>] [mix=0.1,0.2,...]
(base: D model of the reference config, e.g. the Optuna #13 run -> the 0.40911 config; default D1 -> 0.40963)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import D1, WIN, ZP, aligned
from make_submission_dropd_groups import blend


def rmsle(p, y, m):
    return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:])
    dref = Path(runs.pop("base")) if "base" in runs else D1  # D slot model of the reference config (default D1)
    ws = [float(w) for w in runs.pop("mix").split(",")] if "mix" in runs else [1.0]  # D slot = (1-w)*base + w*new
    gs = [float(g) for g in runs.pop("gmix").split(",")] if "gmix" in runs else []  # whole config = (1-g)*cfg + g*new
    base = baseline()
    rows = []
    for tag in ["F2", "F3", "BT1", "BT3", "BT2"]:
        avail = {k: Path(v) / f"{WIN[tag]}_paired_predictions.csv" for k, v in runs.items()}
        avail = {k: f for k, f in avail.items() if f.exists()}
        if not avail:
            continue
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        dd = aligned(dref / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
        D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
        f = ZP / f"w20_{'f23' if tag in ('F2', 'F3') else 'bt'}_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv"
        v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
        c = fin + weights(ref)["trial17"] * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                             - np.clip(v["baseline_pred_log_unclipped"], 0, None))
        y = np.log1p(ref.sales.to_numpy())
        sc = ~dd["closed"].astype(bool)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
        no = np.zeros(len(y), bool)
        p0 = blend(c, r714, D, keep, no, zm)
        for k, path in avail.items():
            N0 = np.clip(aligned(path, rkey, ["experiment_pred_log_unclipped"])["experiment_pred_log_unclipped"], 0, None)
            for w in ws:
              N = (1 - w) * D + w * N0
              p1 = blend(c, r714, N, keep, no, zm)
              rows.append({"set": k, "window": tag, "w": w, "alone": rmsle(N, y, sc), "alone_d1": rmsle(D, y, sc),
                           "d_alone": rmsle(N, y, sc) - rmsle(D, y, sc), "d_alone_excl6": rmsle(N, y, s6) - rmsle(D, y, s6),
                           "d_in_040963": rmsle(p1, y, sc) - rmsle(p0, y, sc),
                           "d_in_040963_excl6": rmsle(p1, y, s6) - rmsle(p0, y, s6),
                           "corr_vs_d1": float(np.corrcoef(N[sc] - y[sc], D[sc] - y[sc])[0, 1])})
            for g in gs:  # new model mixed into the whole 0.409xx configuration (log space), Zero28 rows stay 0
              p1 = np.where(zm, p0, (1 - g) * p0 + g * N0)
              rows.append({"set": k + "_global", "window": tag, "w": g, "alone": rmsle(N0, y, sc), "alone_d1": rmsle(D, y, sc),
                           "d_alone": rmsle(N0, y, sc) - rmsle(D, y, sc), "d_alone_excl6": rmsle(N0, y, s6) - rmsle(D, y, s6),
                           "d_in_040963": rmsle(p1, y, sc) - rmsle(p0, y, sc),
                           "d_in_040963_excl6": rmsle(p1, y, s6) - rmsle(p0, y, s6),
                           "corr_vs_d1": float(np.corrcoef(N0[sc] - y[sc], D[sc] - y[sc])[0, 1])})
    r = pd.DataFrame(rows)
    out = OUT / "d1_extra"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / f"d1_extra_{'_'.join(runs)}{'_mix' if ws != [1.0] or gs else ''}.csv", index=False)
    show = r.copy()
    for col in ["d_alone", "d_alone_excl6", "d_in_040963", "d_in_040963_excl6"]:
        show[col] = (show[col] * 1e6).round(0)
    print(show.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
