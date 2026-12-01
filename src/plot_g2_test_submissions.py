"""GROCERY II test-period (2017-08-16~31) predictions of submission files vs recent actual history. No training.

Lines: Public 0.41381 (45/20 dropclos), 0.41514 (10/10 dropclos), 0.41623 (Trial17-slot rolling),
plus 0.41381 with GROCERY II Trial17 -> Tweedie swap 50% / 100% (dashed):
  log' = log(file) + 0.35 * a * w_t17 * (tweedie - T17), w_t17 = 0.9 (non-CV store) / 0.18 (CV store),
  rows predicted 0 (Zero28) stay 0. T17 / Tweedie test predictions as in make_submission_c11_rolling2.py.

Run from the project root:  .venv/Scripts/python.exe -u src/plot_g2_test_submissions.py
"""
import json
import sys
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
SUB = ROOT / "submissions"
FAM = sys.argv[sys.argv.index("--family") + 1] if "--family" in sys.argv else "GROCERY II"
SLUG = "g2" if FAM == "GROCERY II" else FAM.split()[0].lower()
FILES = {"0.41381 (45/20, 최고)": ("submission_store80_family20_c11_rolling_7-14_45_7-28_20_excl4fam_dropclos_zero28_20261130_195023.csv", "#d62728"),
         "0.41514 (10/10)": ("submission_store80_family20_c11_rolling_7-14_10_7-28_10_excl4fam_dropclos_zero28_20261130_191246.csv", "#1f77b4"),
         "0.41623 (T17 자리)": ("submission_store80_family20_c11_rolling_7-14_10_7-28_10_excl4fam_t17slot_zero28_20261127_173100.csv", "#2ca02c")}
SWAPS = {0.5: "#ff7f0e", 1.0: "#9467bd"}
T17 = SUB / "submission_base23_lag364_lag28_optuna_trial17_fulltrain_iter7418_20261029_182655_492521.csv"
CFG = ROOT / "results/trial17_cv_family721_oilraw_results/20261119_164707_823423/config.json"
STORES = [int(x) for x in sys.argv[sys.argv.index("--stores") + 1].split(",")] if "--stores" in sys.argv else [19, 5, 26, 50, 14]
HIST_START = pd.Timestamp("2017-07-01")
out = ROOT / "results" / "best_public_error_rank" / (f"{SLUG}_test_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)

test = pd.read_csv(ROOT / "data/test.csv", parse_dates=["date"])
g = test.family.eq(FAM).to_numpy()
df = test.loc[g, ["date", "store_nbr"]].copy()
for name, (f, _) in FILES.items():
    s = pd.read_csv(SUB / f)
    assert s.id.equals(test.id)
    df[name] = s.sales.to_numpy()[g]
T = np.log1p(pd.read_csv(T17).sales.to_numpy())
tw = np.load(ROOT / "results/test_pred_cache/tweedie_iter3338.npy")  # test.csv order (checked in Exp 61)
assert len(tw) == len(test)
sys.path.insert(0, str(ROOT / "src"))
from analyze_dropclos_models import weights  # noqa: E402
w_t17 = weights(test)["trial17"]
print("Trial17 weight in C+11 on these rows:", sorted(set(np.round(w_t17[g], 3))))
best_name = next(iter(FILES))
base_log = np.log1p(df[best_name].to_numpy())
pos = df[best_name].to_numpy() > 0
for a in SWAPS:
    lg = base_log + 0.35 * a * (w_t17 * (tw - T))[g]
    df[f"교체 {int(a * 100)}%"] = np.where(pos, np.expm1(np.clip(lg, 0, None)), 0.0)
print(f"{FAM} test rows {g.sum()}, zero rows in best file {int((~pos).sum())}")
LINES = list(FILES) + [f"교체 {int(a * 100)}%" for a in SWAPS]
COLORS = {**{k: c for k, (_, c) in FILES.items()}, **{f"교체 {int(a * 100)}%": c for a, c in SWAPS.items()}}

train = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])
train = train[(train.family == FAM) & (train.date >= HIST_START)]

rows = []


def panel(ax, hist, pred, title):
    ax.plot(hist.index, hist.values, color="black", lw=1.6, marker=".", ms=3, label="실제 (학습 마지막 구간)")
    for k in LINES:
        ax.plot(pred.index, pred[k], color=COLORS[k], lw=1.8 if k == best_name else 1.2,
                ls="--" if k.startswith("교체") else "-", label=f"{k} 예측" if not k.startswith("교체") else f"0.41381 + Tweedie {k}")
    ax.axvline(pd.Timestamp("2017-08-16"), color="gray", ls="--", lw=0.7)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=8)


def record(target, hist, pred):
    r = {"대상": target, "직전14일 평균": hist[-14:].mean(), "직전28일 평균": hist[-28:].mean()}
    for k in LINES:
        r[k] = pred[k].mean()
    rows.append(r)


fig, axes = plt.subplots(2, 3, figsize=(18, 9))
axes = axes.ravel()
hist = train.groupby("date").sales.sum()
pred = df.groupby("date")[LINES].sum()
panel(axes[0], hist, pred, f"{FAM} 전 매장 합")
record("전 매장 합", hist, pred)
for i, s in enumerate(STORES, start=1):
    h = train[train.store_nbr == s].set_index("date").sales
    p = df[df.store_nbr == s].set_index("date")[LINES]
    panel(axes[i], h, p, f"매장 {s}")
    record(f"매장 {s}", h, p)
axes[0].set_ylabel("판매량")
axes[3].set_ylabel("판매량")
hl, ll = axes[0].get_legend_handles_labels()
fig.legend(hl, ll, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.04))
fig.suptitle(f"{FAM} 제출 파일 테스트 예측 (2017-08-16~31)과 직전 실제 판매 (점선 세로선 = 테스트 시작)",
             fontsize=13, y=1.08)
fig.tight_layout()
fig.savefig(out / f"{SLUG}_test_predictions.png", dpi=110, bbox_inches="tight")
plt.close(fig)

t = pd.DataFrame(rows).set_index("대상")
ratio = t[LINES].div(t["직전14일 평균"], axis=0)
t.round(1).to_csv(out / "level_means.csv", encoding="utf-8-sig")
ratio.round(3).to_csv(out / "level_ratio_vs_last14.csv", encoding="utf-8-sig")
t[LINES].div(t["직전28일 평균"], axis=0).round(3).to_csv(out / "level_ratio_vs_last28.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(t.round(1).to_string())
print(ratio.round(2).to_string())
print(t[LINES].div(t["직전28일 평균"], axis=0).round(2).to_string())
print(f"saved -> {out}")
