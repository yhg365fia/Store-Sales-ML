"""Per-period effect of replacing the Trial17 component (100%) by family721 / Tweedie on one family, no training.

For each period (F1 approx, F2, F3, BT1, BT2, BT3): all-store daily total of actual, best-Public baseline,
family721 100% swap, Tweedie 100% swap (dashed), plus a lower panel with (swap - baseline) per day.

Run from the project root:  .venv/Scripts/python.exe -u src/plot_swap_by_period.py --family "GROCERY II"
"""
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_g2_tweedie_ratio import EXCL, FAM, KEYS, ROOT, SLUG, cache, col, load, weights  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
PERIODS = ["F2", "F3", "F1", "BT1", "BT2", "BT3"]
LINES = {"base": ("기준선 (최고 Public)", "#d62728", "-"), "family721": ("family721 100%", "#2ca02c", "-"),
         "tweedie": ("Tweedie 100%", "#9467bd", "--")}
out = ROOT / "results" / "best_public_error_rank" / (f"{SLUG}_swap_by_period_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)
train = pd.read_csv(ROOT / "data/train.csv", usecols=KEYS + ["sales"], parse_dates=["date"])
train = train[train.family == FAM]

fig = plt.figure(figsize=(19, 12))
gs = fig.add_gridspec(4, 3, height_ratios=[3, 1.2, 3, 1.2], hspace=0.55, wspace=0.22)
rows = []
for idx, tag in enumerate(PERIODS):
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    ref, comp, r14, r28 = load(tag)
    w = weights(ref)
    cl = {k: (np.clip(v, 0, None) if k != "tweedie" else v) for k, v in comp.items()}
    assert np.abs(sum(w[k] * cl[k] for k in w) - fin).max() < 1e-9
    g = ref.family.eq(FAM).to_numpy()
    roll = 0.45 * r14[col].to_numpy() + 0.20 * r28[col].to_numpy()
    keep = ref.family.isin(EXCL).to_numpy()
    alts = {"base": None, "family721": np.clip(comp["family_uplift"], 0, None), "tweedie": cl["tweedie"]}
    df = ref.loc[g, ["date", "sales"]].copy()
    stat = {}
    for k, alt in alts.items():
        c11 = fin if alt is None else fin + np.where(g, w["trial17"] * (alt - cl["trial17"]), 0.0)
        p = np.clip(np.where(zm, 0.0, np.where(keep, c11, 0.35 * c11 + roll)), 0, None)
        df[k] = np.expm1(p[g])
        stat[k] = (float(np.sqrt(np.mean((p[g] - y[g]) ** 2))), float(df[k].sum() / df.sales.sum()))
        rows.append({"period": tag, "line": k, "rmsle_family": stat[k][0], "sum_ratio": stat[k][1]})
    d = df.groupby("date")[["sales", *LINES]].sum()
    start = d.index.min()
    h = train[(train.date < start) & (train.date >= start - pd.Timedelta(days=28))].groupby("date").sales.sum()
    r0, c0 = divmod(idx, 3)
    ax = fig.add_subplot(gs[r0 * 2, c0])
    ax.plot(h.index, h.values, color="gray", lw=1, label="실제(직전 28일)")
    ax.plot(d.index, d.sales, color="black", lw=2.2, marker=".", label="실제")
    for k, (lab, c, ls) in LINES.items():
        ax.plot(d.index, d[k], color=c, ls=ls, lw=1.6, label=lab)
    ax.axvline(start, color="gray", ls="--", lw=0.7)
    name = f"{tag} (근사)" if tag == "F1" else tag
    ax.set_title(f"{name} {start:%Y-%m-%d}~  예측합/실제합 기준 {stat['base'][1]:.2f} → "
                 f"f721 {stat['family721'][1]:.2f} / Tw {stat['tweedie'][1]:.2f}\n"
                 f"품목 RMSLE 기준 {stat['base'][0]:.3f} → f721 {stat['family721'][0]:.3f} / Tw {stat['tweedie'][0]:.3f}",
                 fontsize=9)
    ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.tick_params(axis="y", labelsize=8)
    bx = fig.add_subplot(gs[r0 * 2 + 1, c0], sharex=ax)
    xs = d.index
    bx.bar(xs - pd.Timedelta(hours=5), d.family721 - d.base, width=0.4, color=LINES["family721"][1], label="f721 - 기준선")
    bx.bar(xs + pd.Timedelta(hours=5), d.tweedie - d.base, width=0.4, color=LINES["tweedie"][1], alpha=0.6,
           label="Tw - 기준선")
    bx.axhline(0, color="gray", lw=0.6)
    bx.set_ylabel("교체-기준선", fontsize=8)
    bx.tick_params(axis="x", labelsize=7, rotation=30)
    bx.tick_params(axis="y", labelsize=7)
    if idx == 0:
        hl, ll = ax.get_legend_handles_labels()
        hb, lb = bx.get_legend_handles_labels()
fig.legend(hl + hb, ll + lb, loc="upper center", ncol=7, fontsize=9, bbox_to_anchor=(0.5, 0.965))
fig.suptitle(f"{FAM} 전 매장 합: Trial17 성분 100% 교체(family721 / Tweedie) 시 구간별 예측 변화", fontsize=14, y=0.995)
fig.savefig(out / f"{SLUG}_swap_by_period.png", dpi=110, bbox_inches="tight")
plt.close(fig)
pd.DataFrame(rows).to_csv(out / "stats.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).pivot(index="period", columns="line", values=["rmsle_family", "sum_ratio"]).round(3))
print(f"saved -> {out}")
