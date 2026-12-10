"""Per-family contribution of swapping D13 -> a new D model (100%) at the D slot of the 0.40911 config, F2/F3.
contrib = sum over family rows (SE_new - SE_D13) / scored rows (x1e-6); alone = same with the D models alone.
Run from the project root:  PYTHONPATH=src py src/analyze_nn_families.py <run dir> [out tag]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import WIN, ZP, aligned
from make_submission_dropd_groups import blend

D13 = Path("results/direct_model/d1_optuna_t13_20261208_162952")
run, tag_out = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "nn")
base = baseline()
res, keep_rows = [], {}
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
    c = fin + weights(ref)["trial17"] * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                         - np.clip(v["baseline_pred_log_unclipped"], 0, None))
    y = np.log1p(ref.sales.to_numpy())
    sc = ~dd["closed"].astype(bool)
    no = np.zeros(len(y), bool)
    N = np.clip(aligned(run / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped"])["experiment_pred_log_unclipped"], 0, None)
    p0, p1 = blend(c, r714, D, keep, no, zm), blend(c, r714, N, keep, no, zm)
    keep_rows[tag] = (p0, p1, y, sc, ref.family.to_numpy())
    f = pd.DataFrame({"family": ref.family.to_numpy(), "sc": sc,
                      "cfg": (np.clip(p1, 0, None) - y) ** 2 - (np.clip(p0, 0, None) - y) ** 2,
                      "alone": (N - y) ** 2 - (D - y) ** 2,
                      "bias_nn": N - y, "bias_d13": D - y})
    f = f[f.sc]
    g = f.groupby("family").agg(cfg=("cfg", "sum"), alone=("alone", "sum"), bias_nn=("bias_nn", "mean"),
                                bias_d13=("bias_d13", "mean"))
    g[["cfg", "alone"]] = g[["cfg", "alone"]] / len(f) * 1e6
    res.append(g.add_prefix(f"{tag}_"))
r = pd.concat(res, axis=1)
r["both_better_cfg"] = (r.F2_cfg < 0) & (r.F3_cfg < 0)
r["both_better_alone"] = (r.F2_alone < 0) & (r.F3_alone < 0)
r = r.sort_values("F3_cfg")
out = OUT / "d1_extra" / f"families_{tag_out}.csv"
r.to_csv(out)
print(r.round(4).to_string())
print("[SAVED]", out)

# Exact RMSLE change when only the rows of a family set are swapped (rest stays D13), per split group
import glob, json
rm = lambda p, y, m: float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))
sets = {f"fam:{f}": [f] for f in r.index[r.both_better_cfg]}
sets["fam:both_better_all"] = list(r.index[r.both_better_cfg])
for sp in ["vol4", "sales7", "group6", "group4"]:
    d = sorted(glob.glob(f"results/direct_model/d13_{sp}_f23_*"))[-1]
    for k, v in json.load(open(d + "/config.json"))["groups"].items():
        sets[f"{sp}:{k}"] = v
rows = []
for name, fams in sets.items():
    row = {"set": name, "n_fam": len(fams)}
    for tag, (p0, p1, y, sc, fam) in keep_rows.items():
        m = np.isin(fam, fams)
        row[f"{tag}_rmsle_x1e6"] = round((rm(np.where(m, p1, p0), y, sc) - rm(p0, y, sc)) * 1e6)
    rows.append(row)
sub = pd.DataFrame(rows)
sub.to_csv(OUT / "d1_extra" / f"subset_swaps_{tag_out}.csv", index=False)
print(sub.to_string(index=False))
