"""A new model mixed into each slot of the 0.40911 configuration: slot -> (1-a)*slot + a*new, F2/F3.
Slots: t17 (Trial17 slot inside C+11', currently A2 w2.0), c11 (whole C+11'), r714 (rolling 7·14), d (D13),
global (whole configuration). 0.40911: non-excluded families 0.40*C+11' + 0.45*R7_14 + 0.15*D, 4 excluded families
0.85*C+11' + 0.15*D, C+11' = C+11 + w_trial17 * (A2 - Trial17), Zero28 last. Saved predictions only.
Run from the project root:  PYTHONPATH=src py src/analyze_t17_slot.py <run dir> [tag] [a list] [slot list]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import WIN, ZP, aligned
from make_submission_dropd_groups import blend

D13 = Path("results/direct_model/d1_optuna_t13_20261208_162952")
run, tag_out = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "t17nn")
AS = [float(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.1, 0.2, 0.3, 0.5, 1.0]
SLOTS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["t17"]
rm = lambda p, y, m: float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))  # noqa: E731
base, rows = baseline(), []
for tag in ["F2", "F3"]:
    ref, b, zm = base[tag]
    rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
    r714, r728 = rolling(tag, ref)
    keep = ref.family.isin(EXCL).to_numpy()
    fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
    dd = aligned(D13 / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
    D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
    v = aligned(ZP / "w20_f23_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv", rkey,
                ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
    t17, a2 = np.clip(v["baseline_pred_log_unclipped"], 0, None), np.clip(v["experiment_pred_log_unclipped"], 0, None)
    n = aligned(run / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped"])
    N = np.clip(n["experiment_pred_log_unclipped"], 0, None)
    wt = weights(ref)["trial17"]
    y = np.log1p(ref.sales.to_numpy())
    sc = ~dd["closed"].astype(bool)
    s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
    no = np.zeros(len(y), bool)
    c = fin + wt * (a2 - t17)
    p0 = blend(c, r714, D, keep, no, zm)
    mixf = lambda x, a: (1 - a) * x + a * N  # noqa: E731
    for slot in SLOTS:
        for a in AS:
            if slot == "t17":
                p1 = blend(fin + wt * (mixf(a2, a) - t17), r714, D, keep, no, zm)
            elif slot == "c11":
                p1 = blend(mixf(c, a), r714, D, keep, no, zm)
            elif slot == "r714":
                p1 = blend(c, mixf(r714, a), D, keep, no, zm)
            elif slot == "d":
                p1 = blend(c, r714, mixf(D, a), keep, no, zm)
            else:  # global
                p1 = np.where(zm, p0, mixf(p0, a))
            rows.append({"slot": slot, "window": tag, "a": a, "alone": rm(N, y, sc),
                         "d_cfg": rm(p1, y, sc) - rm(p0, y, sc), "d_cfg_excl6": rm(p1, y, s6) - rm(p0, y, s6)})
r = pd.DataFrame(rows).sort_values(["slot", "a", "window"])
r.to_csv(OUT / "d1_extra" / f"t17slot_{tag_out}.csv", index=False)
show = r.copy()
show[["d_cfg", "d_cfg_excl6"]] = (show[["d_cfg", "d_cfg_excl6"]] * 1e6).round(0)
print(show.round(6).to_string(index=False))
