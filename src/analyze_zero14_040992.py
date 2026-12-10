"""Zero14 instead of Zero28 on the 0.40992 configuration (no training): per-window delta and why.

Rows newly zeroed by Zero14 (last 14 days all zero, no forecast promotion) but not by Zero28:
count, actual sales distribution, squared-error gain/loss, and the stores/families where they concentrate.
Closure days unscored; also without the 6 closure stores. F1 has no closure-removed rolling -> not scored.

Run from the project root:  py -u src/analyze_zero14_040992.py
"""
import numpy as np
import pandas as pd

from analyze_direct import CLOSED6, MIX5, OUT, baseline
from analyze_dropclos_s1825_rolling import BASE, EXCL, rolling
from analyze_new_base_040992 import D1, KEYS, ROOT, WIN, aligned
from experiment import forecast_promotion_mask, zero_mask


def main():
    hist = pd.read_csv(ROOT / "data/train.csv", usecols=KEYS + ["sales"], parse_dates=["date"])
    base = baseline()
    summ, parts = [], []
    for tag in MIX5:
        ref, b, zm = base[tag]
        rkey = pd.MultiIndex.from_arrays([pd.to_datetime(ref.date).dt.strftime("%Y-%m-%d"), ref.store_nbr, ref.family])
        r714, r728 = rolling(tag, ref)
        keep = ref.family.isin(EXCL).to_numpy()
        fin = np.where(keep, b, (b - BASE[0] * r714 - BASE[1] * r728) / (1 - BASE[0] - BASE[1]))
        dd = aligned(D1 / f"{WIN[tag]}_paired_predictions.csv", rkey, ["experiment_pred_log_unclipped", "closed", "onpromotion"])
        D = np.clip(dd["experiment_pred_log_unclipped"], 0, None)
        p = np.clip(np.where(keep, 0.85 * fin + 0.15 * D, 0.40 * fin + 0.45 * r714 + 0.15 * D), 0, None)
        y = np.log1p(ref.sales.to_numpy())
        sc = ~dd["closed"].astype(bool)
        s6 = sc & ~ref.store_nbr.isin(CLOSED6).to_numpy()
        vf = ref[KEYS].assign(date=pd.to_datetime(ref.date), onpromotion=dd["onpromotion"])
        promo, _ = forecast_promotion_mask(vf)
        z14 = np.asarray(zero_mask(hist, vf, vf.date.min(), 14)[0] & ~promo)
        assert (zm & ~z14).sum() == 0, "Zero28 rows must be a subset of Zero14 rows"
        new = z14 & ~zm
        p28, p14 = np.where(zm, 0, p), np.where(z14, 0, p)
        r = lambda q, m: float(np.sqrt(np.mean((q[m] - y[m]) ** 2)))  # noqa: E731
        dse = (p14 - y) ** 2 - (p28 - y) ** 2  # per-row squared-error change (only new rows nonzero)
        m = new & sc
        n = int(sc.sum())
        sales = ref.sales.to_numpy()
        summ.append({"window": tag, "delta": r(p14, sc) - r(p28, sc), "delta_excl6": r(p14, s6) - r(p28, s6),
                     "zero28_rows": int(zm.sum()), "new_zero_rows": int(m.sum()),
                     "new_series": int(ref.loc[m, ["store_nbr", "family"]].drop_duplicates().shape[0]),
                     "actual_zero_share": float((sales[m] == 0).mean()),
                     "actual_nonzero_median": float(np.median(sales[m][sales[m] > 0])) if (sales[m] > 0).any() else np.nan,
                     "actual_nonzero_max": float(sales[m].max()),
                     "pred_sales_mean_before": float(np.expm1(p28[m]).mean()),
                     "gain_mse": float(-dse[m & (dse < 0)].sum() / n), "loss_mse": float(dse[m & (dse > 0)].sum() / n),
                     "net_mse": float(dse[m].sum() / n)})
        f = ref.loc[m, ["store_nbr", "family"]].assign(window=tag, dse=dse[m] / n, sales=sales[m])
        parts.append(f)
        print(f"[{tag}] Zero14 delta {summ[-1]['delta']:+.6f} | new zero rows {int(m.sum())} | actual 0 "
              f"{summ[-1]['actual_zero_share']:.1%}", flush=True)
    s = pd.DataFrame(summ)
    out = OUT / "new_base_040992"
    s.to_csv(out / "zero14_summary.csv", index=False)
    a = pd.concat(parts)
    a.to_csv(out / "zero14_new_rows.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(6).to_string(index=False))
    for col in ["store_nbr", "family"]:
        g = a.groupby(["window", col]).agg(net=("dse", "sum"), rows=("dse", "size"), nonzero=("sales", lambda v: int((v > 0).sum())))
        g["net"] *= 1e6
        g.to_csv(out / f"zero14_by_{col}.csv")
        print(f"\n[{col}] largest loss (net dMSE x1e6) per window")
        print(g.sort_values("net", ascending=False).groupby(level=0).head(3).round(1).to_string())
        print(f"[{col}] largest gain")
        print(g.sort_values("net").groupby(level=0).head(3).round(1).to_string())


if __name__ == "__main__":
    main()
