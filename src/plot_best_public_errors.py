"""Plots for the best-Public blend (0.41381) error on Fold2·3, no training.

1) overview: error share by actual sales level, daily RMSLE, top store x family mean residual
2) actual vs predicted (sales) for the largest-error store x family series, with 28 prior days of actuals

Run from the project root:  .venv/Scripts/python.exe -u src/plot_best_public_errors.py
"""
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "per_group_logs"
ROLL = {0.45: "past_rolling_7_14_dropclos", 0.20: "past_rolling_7_28_dropclos"}
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
BINS = [-0.5, 0.5, 10, 100, 1000, np.inf]
LABELS = ["0", "1~10", "10~100", "100~1000", "1000+"]
SERIES = {"F2": [(45, "SCHOOL AND OFFICE SUPPLIES"), (19, "GROCERY II"), (5, "GROCERY II"), (26, "GROCERY II")],
          "F3": [(50, "SCHOOL AND OFFICE SUPPLIES"), (47, "SCHOOL AND OFFICE SUPPLIES"), (19, "GROCERY II"),
                 (14, "GROCERY II")]}
C = {"F2": "#3b6fb6", "F3": "#d9822b"}

dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
out = ROOT / "results" / "best_public_error_rank" / ("plots_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)

data = {}
for fold, tag in [("fold2", "F2"), ("fold3", "F3")]:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    ref, roll = None, 0.0
    for w, n in ROLL.items():
        d = pd.read_csv(ROOT / dirs[n] / f"{fold}_paired_predictions.csv", parse_dates=["date"])
        ref = d if ref is None else ref
        roll = roll + w * d.experiment_pred_log_unclipped.to_numpy()
    assert np.allclose(np.log1p(ref.sales.to_numpy()), y), "row order differs"
    best = np.where(ref.family.isin(EXCL).to_numpy(), fin, (1 - sum(ROLL)) * fin + roll)
    p = np.clip(np.where(zm, 0.0, best), 0, None)
    df = ref[["date", "store_nbr", "family", "sales"]].copy()
    df["pred"], df["res"] = np.expm1(p), p - y
    df["sq"] = df.res ** 2
    df["level"] = pd.cut(df.sales, BINS, labels=LABELS)
    data[tag] = df
    print(f"[{tag}] RMSLE {np.sqrt(df.sq.mean()):.6f}", flush=True)

# ---------- figure 1: overview ----------
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.35, wspace=0.55)
ax = fig.add_subplot(gs[0, 0])
x = np.arange(len(LABELS))
for i, tag in enumerate(["F2", "F3"]):
    df = data[tag]
    sh = df.groupby("level", observed=False).sq.sum() / df.sq.sum() * 100
    under = df[df.res < 0].groupby("level", observed=False).sq.sum() / df.sq.sum() * 100
    xs = x + (i - 0.5) * 0.38
    ax.bar(xs, sh.values, 0.36, color=C[tag], alpha=0.35, label=f"{tag} 전체")
    ax.bar(xs, under.values, 0.36, color=C[tag], label=f"{tag} 중 과소예측")
    for xx, v in zip(xs, sh.values):
        ax.text(xx, v + 0.6, f"{v:.0f}", ha="center", fontsize=9)
ax.set_xticks(x, LABELS)
ax.set_xlabel("실제 판매량 구간")
ax.set_ylabel("오차 제곱합 비중 (%)")
ax.set_title("판매량 구간별 오차 기여도 (진한 부분 = 과소예측)")
ax.legend(fontsize=9, ncol=2)

ax = fig.add_subplot(gs[0, 1])
for tag in ["F2", "F3"]:
    df = data[tag]
    g = df.groupby("date")
    r = np.sqrt(g.sq.mean())
    ax.plot(range(1, 17), r.values, marker="o", color=C[tag],
            label=f"{tag} ({r.index.min():%m/%d}~{r.index.max():%m/%d})")
    ax2 = ax.twinx() if tag == "F2" else ax2
    ax2.bar(np.arange(1, 17) + (-0.2 if tag == "F2" else 0.2), g.res.mean().values, 0.38, color=C[tag], alpha=0.25)
ax2.axhline(0, color="gray", lw=0.6)
ax2.set_ylabel("평균잔차 (막대, <0 과소)")
ax2.set_ylim(-0.25, 0.25)
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.set_xticks(range(1, 17))
ax.set_xlabel("예측 구간 일차 (1~16)")
ax.set_ylabel("일별 RMSLE (선)")
ax.set_title("일별 RMSLE와 평균잔차")
ax.legend(fontsize=9, loc="upper left")

for i, tag in enumerate(["F2", "F3"]):
    ax = fig.add_subplot(gs[1, i])
    df = data[tag]
    g = df.groupby(["store_nbr", "family"]).agg(sq=("sq", "sum"), res=("res", "mean"))
    g["share"] = g.sq / df.sq.sum() * 100
    top = g.sort_values("share", ascending=False).head(15).iloc[::-1]
    labels = [f"{s} × {f}" for s, f in top.index]
    colors = ["#c0392b" if v < 0 else "#2e86c1" for v in top.res]
    ax.barh(labels, top.res, color=colors)
    for yy, (v, sh) in enumerate(zip(top.res, top.share)):
        ax.text(v + (0.05 if v >= 0 else -0.05), yy, f"{sh:.1f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlim(-2.6, 1.6)
    ax.set_xlabel("평균잔차 log (빨강 = 과소예측, 파랑 = 과대예측), 숫자 = 기여도")
    ax.set_title(f"{tag} 오차 기여도 상위 15 매장×품목")
    ax.tick_params(axis="y", labelsize=8)
fig.suptitle("최고 Public(0.41381) 구성 Fold2·3 오차 개요", fontsize=14)
fig.savefig(out / "best_public_error_overview.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# ---------- figure 2: actual vs predicted ----------
train = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])
fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=False)
for r_i, tag in enumerate(["F2", "F3"]):
    df = data[tag]
    start = df.date.min()
    for c_i, (s, f) in enumerate(SERIES[tag]):
        ax = axes[r_i, c_i]
        v = df[(df.store_nbr == s) & (df.family == f)].sort_values("date")
        h = train[(train.store_nbr == s) & (train.family == f) & (train.date < start)
                  & (train.date >= start - pd.Timedelta(days=28))]
        ax.plot(h.date, h.sales, color="gray", lw=1, label="실제(직전 28일)")
        ax.plot(v.date, v.sales, color="black", marker=".", label="실제(검증)")
        ax.plot(v.date, v.pred, color=C[tag], marker=".", label="예측")
        ax.axvline(start, color="gray", ls="--", lw=0.7)
        rm = np.sqrt(v.sq.mean())
        ax.set_title(f"{tag} 매장 {s} × {f}\nRMSLE {rm:.2f}, 평균잔차 {v.res.mean():+.2f}", fontsize=10)
        ax.tick_params(axis="x", labelsize=7, rotation=45)
        ax.tick_params(axis="y", labelsize=8)
        if c_i == 0:
            ax.set_ylabel("판매량")
axes[0, 0].legend(fontsize=8)
fig.suptitle("오차 상위 매장×품목: 실제 vs 예측 (점선 = 검증 시작)", fontsize=14)
fig.tight_layout()
fig.savefig(out / "best_public_top_series.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print(f"saved -> {out}")
