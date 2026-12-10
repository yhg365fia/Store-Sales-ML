"""Per store / family: where does each piece help or hurt inside the full 0.40963 configuration? (saved predictions)

Contribution = sum over a group's rows of (SE_with - SE_without) / scored rows, x1e-6 (negative = the piece helps).
  D1 / D2 / D3 (20 origins): config with that model at the D slot 15%  vs  D slot 0% (C+11 0.40/0.85, 7·14 0.45/0.85).
  A2 2.0     : 0.40963 config  vs  the same with the original Trial17 (= 0.40992 config).
  A2 1.5 / A1 2015 / A1 2016 : 0.40992 config with the variant at the Trial17 slot 100%  vs  0.40992 config.
  rolling 7·14 : 0.40963 config  vs  7·14 0% (C+11 0.40/0.55, D1 0.15/0.55).
  Zero28     : 0.40963 config  vs  no Zero28.
Windows F2, F3, BT1, BT3, BT2 (A1 2016: F2·F3 only; F1 has no full blend). Closure days unscored.
Classes by F2·F3 signs; consistency = BT windows (of 3) with the same sign as F3.

Run from the project root:  py -u src/analyze_full_config_groups.py
"""
import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, MIX5, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_group_d_a import cls
from analyze_new_base_040992 import D1, WIN, ZP, aligned

DM = D1.parent
DRUNS = {"D1": D1, "D2": DM / "d2_20261206_203229", "D3": DM / "d3_20261206_203229"}
AVARS = {"A2 2.0": "w20", "A2 1.5": "w15", "A1 2015": "start2015", "A1 2016": "start2016"}


def mix(c, r714, D, keep, zm, d=0.15, s=0.45, zero=True):
    cw = 1 - d - s
    p = np.where(keep, (1 - d) * c + d * D, cw * c + s * r714 + d * D)
    return np.where(zm, 0.0, p) if zero else p


def main():
    base = baseline()
    rows = []
    for tag in MIX5:
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        wt = weights(ref)["trial17"]
        y = np.log1p(ref.sales.to_numpy())
        Ds, sc = {}, None
        for k, run in DRUNS.items():
            dd = aligned(run / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed"])
            Ds[k] = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
            if k == "D1":
                sc = ~dd["closed"].astype(bool)
        cs = {}
        for k, run in AVARS.items():
            f = ZP / f"{run}_{'f23' if tag in ('F2', 'F3') else 'bt'}_20261206_155501" / f"{WIN[tag]}_paired_predictions.csv"
            if f.exists():
                v = aligned(f, rkey, ["baseline_pred_log_unclipped", "experiment_pred_log_unclipped"])
                cs[k] = fin + wt * (np.clip(v["experiment_pred_log_unclipped"], 0, None)
                                    - np.clip(v["baseline_pred_log_unclipped"], 0, None))
        cA = cs["A2 2.0"]
        D = Ds["D1"]
        cmp = {k: (mix(cA, r714, Dk, keep, zm), mix(cA, r714, Dk, keep, zm, d=0.0, s=0.45 / 0.85))
               for k, Dk in Ds.items()}
        # D slot 0%: non-excluded C+11 0.40/0.85 & 7·14 0.45/0.85 (mix gives cw = 1 - 0 - s), excluded C+11 100%
        cmp["A2 2.0"] = (mix(cA, r714, D, keep, zm), mix(fin, r714, D, keep, zm))
        for k in ["A2 1.5", "A1 2015", "A1 2016"]:
            if k in cs:
                cmp[k] = (mix(cs[k], r714, D, keep, zm), mix(fin, r714, D, keep, zm))
        p_noroll = np.where(zm, 0.0, np.where(keep, 0.85 * cA + 0.15 * D, (0.40 * cA + 0.15 * D) / 0.55))
        cmp["rolling 7·14"] = (mix(cA, r714, D, keep, zm), p_noroll)
        cmp["Zero28"] = (mix(cA, r714, D, keep, zm), mix(cA, r714, D, keep, zm, zero=False))
        for name, (pw, po) in cmp.items():
            dse = ((np.clip(pw, 0, None) - y) ** 2 - (np.clip(po, 0, None) - y) ** 2) / sc.sum() * 1e6
            d = ref[["store_nbr", "family"]].assign(dse=np.where(sc, dse, 0.0))
            rows.append({"piece": name, "type": "total", "group": "all", "window": tag, "v": d.dse.sum()})
            for col in ["store_nbr", "family"]:
                for k, val in d.groupby(col).dse.sum().items():
                    rows.append({"piece": name, "type": col, "group": k, "window": tag, "v": val})
        print(f"[{tag}] done", flush=True)
    r = pd.DataFrame(rows).pivot_table(index=["piece", "type", "group"], columns="window", values="v").reset_index()
    r["class"] = cls(r.F2, r.F3)
    bts = [w for w in ["BT1", "BT3", "BT2"] if w in r]
    r["n_same_bt"] = sum((np.sign(r[w]) == np.sign(r.F3)).astype(int) for w in bts)
    r.loc[r[bts].isna().all(axis=1), "n_same_bt"] = np.nan
    r["all_worse"] = (r[MIX5] > 0).all(axis=1)
    r["closed6"] = r.type.eq("store_nbr") & r.group.isin(CLOSED6)
    out = OUT / "d1_full_config"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "pieces_contrib_full_config.csv", index=False)
    summ = []
    for p, x in r.groupby("piece", sort=False):
        t = x[x.type == "total"].iloc[0]
        row = {"piece": p, **{w: round(t[w]) if pd.notna(t[w]) else None for w in MIX5}}
        for typ, lab in [("store_nbr", "S"), ("family", "F")]:
            z = x[x.type == typ]
            for c in ["both better", "both worse", "F3 only", "F2 only"]:
                zz = z[z["class"] == c]
                row[f"{lab}:{c}"] = f"{len(zz)} ({zz.n_same_bt.mean():.1f})" if len(zz) else "0"
            w = z[z.all_worse]
            row[f"{lab}:all5 worse"] = ", ".join(f"{g}{'★' if s else ''}" for g, s in zip(w.group, w.closed6)) or "-"
        summ.append(row)
    s = pd.DataFrame(summ)
    s.to_csv(out / "pieces_summary.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 50)
    print(s.to_string(index=False))
    for p, x in r[r.type != "total"].groupby("piece", sort=False):
        z = x[x["class"] == "both worse"].assign(sz=lambda t: t.F2 + t.F3).sort_values("sz", ascending=False).head(5)
        f3 = x[x["class"] == "F2 only"].sort_values("F3", ascending=False).head(5)
        print(f"\n[{p}] both worse top: " + "; ".join(f"{g}{'★' if c else ''} {a:+.0f}/{b:+.0f} ({n:.0f}/3)" for g, c, a, b, n in
                                               z[["group", "closed6", "F2", "F3", "n_same_bt"]].fillna(-1).itertuples(index=False)))
        print(f"[{p}] F3 worst (F2 only): " + "; ".join(f"{g}{'★' if c else ''} {a:+.0f}/{b:+.0f} ({n:.0f}/3)" for g, c, a, b, n in
                                                   f3[["group", "closed6", "F2", "F3", "n_same_bt"]].fillna(-1).itertuples(index=False)))


if __name__ == "__main__":
    main()
