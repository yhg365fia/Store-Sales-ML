"""Where does the D1 blend gain come from? Slot ablation + joint share search on the 0.41339 configuration (no training).

0.41339 configuration (per window, log space): C+11 = sum_m w_m * comp_m (Trial17, store CV, family721 uplift, Tweedie;
80:20 + Tweedie C+11; stores 18·25 closure-removed components), then rolling 7·14 45% / 7·28 20% on all families but
4 excluded, Zero28 last.
Ablation (D at share a, 0~100%):
  whole        final = (1-a)*best + a*D                       (mixed after everything, before Zero28)
  c11          C+11  -> (1-a)*C+11 + a*D                      (rolling shares kept)
  slot_<m>     comp_m -> (1-a)*comp_m + a*D inside C+11       (only where w_m > 0)
  roll_7_14 / roll_7_28   rolling model -> (1-a)*roll + a*D   (only the 61 non-excluded families)
  whole_noZ28  whole, but neither the reference nor the blend uses Zero28
Joint search: d (D, all rows) x s1 (rolling 7·14) x s2 (rolling 7·28), C+11 gets the rest; 4 families: (1-d)*C+11 + d*D.
Scoring: closure days unscored; also without the 6 closure stores. Windows F2·F3·BT1·BT3·BT2.

Run from the project root:  py -u src/analyze_direct_ablation.py results/direct_model/d1_20261206_203229
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, MIX5, OUT, baseline
from analyze_dropclos_models import weights
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_g2_tweedie_ratio import load

WIN = {"F2": "fold2", "F3": "fold3", "BT1": "backtest1", "BT3": "backtest3", "BT2": "backtest2"}
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def rmsle(p, y, m):
    return float(np.sqrt(np.mean((np.clip(p[m], 0, None) - y[m]) ** 2)))


def main():
    run = Path(sys.argv[1])
    out = OUT / sys.argv[2] if len(sys.argv) > 2 else OUT  # optional subfolder (e.g. davg)
    base = baseline()
    rows, joint, eff = [], [], []
    for tag in MIX5:
        ref, b, zm = base[tag]
        cref, comp, _, _ = load(tag)
        ckey = pd.MultiIndex.from_arrays([pd.to_datetime(cref.date).dt.strftime("%Y-%m-%d"), cref.store_nbr, cref.family])
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        comp = {k: pd.Series(np.asarray(v, float), index=ckey).reindex(rkey).to_numpy() for k, v in comp.items()}
        assert all(np.isfinite(v).all() for v in comp.values()), tag
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        w = weights(ref)
        cl = {k: (np.clip(v, 0, None) if k != "tweedie" else v) for k, v in comp.items()}
        o = ~ref.store_nbr.isin([18, 25]).to_numpy()
        print(f"[{tag}] C+11 rebuild from components max|diff| (stores other than 18·25) "
              f"{np.abs(sum(w[k] * cl[k] for k in w) - fin)[o].max():.1e}", flush=True)
        d = pd.read_csv(run / f"{WIN[tag]}_paired_predictions.csv")
        key = rkey
        d = d.set_index(["date", "store_nbr", "family"])
        D = np.clip(d.experiment_pred_log_unclipped.reindex(key).to_numpy(), 0, None)
        sc = ~d.closed.reindex(key).to_numpy(bool)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
        y = np.log1p(ref.sales.to_numpy())
        assert np.isfinite(D).all()

        def compose(c11, a714=r714, a728=r728):
            return np.where(keep, c11, (1 - BASE[0] - BASE[1]) * c11 + BASE[0] * a714 + BASE[1] * a728)

        assert np.allclose(compose(fin), b)
        z = lambda p: np.where(zm, 0.0, p)  # noqa: E731
        ref_z, ref_n = z(b), b
        variants = {
            "whole": lambda a: z((1 - a) * b + a * D),
            "c11": lambda a: z(compose((1 - a) * fin + a * D)),
            "roll_7_14": lambda a: z(compose(fin, (1 - a) * r714 + a * D)),
            "roll_7_28": lambda a: z(compose(fin, a728=(1 - a) * r728 + a * D)),
            "whole_noZ28": lambda a: (1 - a) * b + a * D,
        }
        for m in ["trial17", "store_cv", "family_uplift", "tweedie"]:
            variants[f"slot_{m}"] = (lambda m: lambda a: z(compose(fin + a * w[m] * (D - cl[m]))))(m)
        for name, f in variants.items():
            r0 = ref_n if name == "whole_noZ28" else ref_z
            b_all, b_6 = rmsle(r0, y, sc), rmsle(r0, y, s6)
            for a in GRID:
                p = f(a)
                rows.append({"variant": name, "window": tag, "share": a, "delta": rmsle(p, y, sc) - b_all,
                             "delta_excl6": rmsle(p, y, s6) - b_6, "ref_rmsle": b_all})
            # effective D weight in the final blend at share 1 (mean over rows not zeroed)
            p1, p0 = f(1.0), (ref_n if name == "whole_noZ28" else ref_z)
            nz = ~zm & (np.abs(D - b) > 1e-9)
            eff.append({"variant": name, "window": tag,
                        "effective_D_weight_at_100pct": float(np.median(((p1 - p0)[nz]) / (D - b)[nz]))})
        print(f"[{tag}] Zero28 on reference: RMSLE {rmsle(ref_z, y, sc):.6f} | without Zero28 {rmsle(ref_n, y, sc):.6f}",
              flush=True)
        # joint search
        b_all, b_6 = rmsle(ref_z, y, sc), rmsle(ref_z, y, s6)
        for dd in np.round(np.arange(0, 0.6001, 0.05), 2):
            for s1 in np.round(np.arange(0, 0.6001, 0.05), 2):
                for s2 in np.round(np.arange(0, 0.4001, 0.05), 2):
                    if dd + s1 + s2 > 1.0001:
                        continue
                    p = z(np.where(keep, (1 - dd) * fin + dd * D,
                                   (1 - dd - s1 - s2) * fin + s1 * r714 + s2 * r728 + dd * D))
                    joint.append({"window": tag, "d": dd, "r7_14": s1, "r7_28": s2,
                                  "delta": rmsle(p, y, sc) - b_all, "delta_excl6": rmsle(p, y, s6) - b_6})
    out.mkdir(parents=True, exist_ok=True)
    g = pd.DataFrame(rows)
    g.to_csv(out / "ablation_grid.csv", index=False)
    pd.DataFrame(eff).to_csv(out / "ablation_effective_weight.csv", index=False)
    pd.set_option("display.width", 250)
    summ = []
    for name, x in g.groupby("variant", sort=False):
        pv = x.pivot(index="share", columns="window", values="delta")[MIX5]
        p6 = x.pivot(index="share", columns="window", values="delta_excl6")[MIX5]
        best = pv.mean(axis=1).idxmin()
        for label, a in [("best", best), ("30%", 0.30)]:
            summ.append({"variant": name, "at": label, "share": a, **pv.loc[a].to_dict(),
                         "mean5": pv.loc[a].mean(), "mean5_excl6": p6.loc[a].mean(),
                         "windows_improved": int((pv.loc[a] < 0).sum())})
    s = pd.DataFrame(summ)
    s.to_csv(out / "ablation_summary.csv", index=False)
    print("\n[ABLATION] delta vs 0.41339 configuration (closure days unscored)")
    print(s.round(6).to_string(index=False))
    e = pd.DataFrame(eff).groupby("variant", sort=False).effective_D_weight_at_100pct.median()
    print("\n[effective D weight in final blend at share 100% (median over rows)]\n" + e.round(3).to_string())
    j = pd.DataFrame(joint)
    j.to_csv(out / "joint_grid.csv", index=False)
    jp = j.pivot_table(index=["d", "r7_14", "r7_28"], columns="window", values="delta")[MIX5]
    j6 = j.pivot_table(index=["d", "r7_14", "r7_28"], columns="window", values="delta_excl6")[MIX5]
    jp["mean5"] = jp.mean(axis=1)
    jp["mean5_excl6"] = j6.mean(axis=1)
    jp["windows_improved"] = (jp[MIX5] < 0).sum(axis=1)
    jp.to_csv(out / "joint_pivot.csv")
    print("\n[JOINT] top 12 by 5-window mean (D share d, rolling 7·14 s1, 7·28 s2; C+11 the rest)")
    print(jp.sort_values("mean5").head(12).round(6).to_string())
    print("\n[JOINT] reference points")
    print(jp.loc[[(0.0, 0.45, 0.2), (0.3, 0.45, 0.2), (0.35, 0.45, 0.2)]].round(6).to_string())
    print("[saved]", out)


if __name__ == "__main__":
    main()
