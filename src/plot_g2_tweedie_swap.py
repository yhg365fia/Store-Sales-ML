"""GROCERY II actual vs predicted: best-Public blend with Trial17->Tweedie swap 0% / 50% / 100%, Fold1·2·3.

Uses load()/weights from analyze_g2_tweedie_ratio.py (C+11 rebuilt and checked). No training.
F1 is an approximation (earlier rolling F1 runs, no drop-closure run).

Run from the project root:  .venv/Scripts/python.exe -u src/plot_g2_tweedie_swap.py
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
from analyze_g2_tweedie_ratio import EXCL, FAM, KEYS, SLUG, ROOT, cache, col, load, weights  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
RATIOS = {0.0: ("기준선 (교체 0%)", "#d62728"), 0.5: ("Tweedie 교체 50%", "#ff7f0e"), 1.0: ("Tweedie 교체 100%", "#9467bd")}
STORES = [int(x) for x in sys.argv[sys.argv.index("--stores") + 1].split(",")] if "--stores" in sys.argv else [19, 5, 26, 50, 14]
TAGS = ["F1", "F2", "F3"]
out = ROOT / "results" / "best_public_error_rank" / (f"{SLUG}_swap_plots_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)

data = {}
for tag in TAGS:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    ref, comp, r14, r28 = load(tag)
    w = weights(ref)
    cl = {k: (np.clip(v, 0, None) if k != "tweedie" else v) for k, v in comp.items()}
    assert np.abs(sum(w[k] * cl[k] for k in w) - fin).max() < 1e-9
    g = ref.family.eq(FAM).to_numpy()
    roll = 0.45 * r14[col].to_numpy() + 0.20 * r28[col].to_numpy()
    keep = ref.family.isin(EXCL).to_numpy()
    shift = np.where(g, w["trial17"] * (cl["tweedie"] - cl["trial17"]), 0.0)
    df = ref.loc[g, KEYS + ["sales"]].copy()
    for a in RATIOS:
        c11 = fin + a * shift
        p = np.where(zm, 0.0, np.where(keep, c11, 0.35 * c11 + roll))
        df[a] = np.expm1(np.clip(p[g], 0, None))
    data[tag] = df

train = pd.read_csv(ROOT / "data/train.csv", usecols=KEYS + ["sales"], parse_dates=["date"])
train = train[train.family == FAM]


def draw(ax, sub, hist, title):
    ax.plot(hist.index, hist.values, color="gray", lw=1, label="실제(직전 28일)")
    ax.plot(sub.index, sub.sales, color="black", lw=2.2, marker=".", label="실제")
    for a, (lab, c) in RATIOS.items():
        ax.plot(sub.index, sub[a], color=c, lw=1.6, marker=".", ms=3, label=lab)
    ax.axvline(sub.index.min(), color="gray", ls="--", lw=0.7)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=8)


def hist_of(start, store=None):
    h = train[(train.date < start) & (train.date >= start - pd.Timedelta(days=28))]
    if store is not None:
        h = h[h.store_nbr == store]
    return h.groupby("date").sales.sum()


def label(tag):
    return f"{tag} (근사)" if tag == "F1" else tag


def ratios_txt(sub):
    if sub.sales.sum() == 0:
        return "실제합 0"
    return " / ".join(f"{sub[a].sum() / sub.sales.sum():.2f}" for a in RATIOS)


# figure 1: all-store total
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for j, tag in enumerate(TAGS):
    sub = data[tag].groupby("date")[["sales", *RATIOS]].sum()
    draw(axes[j], sub, hist_of(sub.index.min()), f"{label(tag)} {FAM} 전 매장 합\n예측합/실제합 0%/50%/100%: {ratios_txt(sub)}")
axes[0].set_ylabel("일별 판매량 합")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.02))
fig.suptitle(f"{FAM} 전 매장 합: 최고 Public 구성의 Trial17→Tweedie 교체 비율별 예측 (F1은 근사)", fontsize=13, y=1.09)
fig.tight_layout()
fig.savefig(out / f"{SLUG}_swap_total.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# figure 2: stores
fig, axes = plt.subplots(len(STORES), 3, figsize=(18, 3.5 * len(STORES)))
for i, s in enumerate(STORES):
    for j, tag in enumerate(TAGS):
        sub = data[tag][data[tag].store_nbr == s].set_index("date")[["sales", *RATIOS]]
        draw(axes[i, j], sub, hist_of(sub.index.min(), s),
             f"{label(tag)} 매장 {s}  예측합/실제합 0%/50%/100%: {ratios_txt(sub)}")
        if j == 0:
            axes[i, j].set_ylabel("판매량")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 1.005))
fig.suptitle(f"{FAM} 대표 매장: Trial17→Tweedie 교체 비율별 예측 (F1은 근사)", fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(out / f"{SLUG}_swap_stores.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print(f"saved -> {out}")
