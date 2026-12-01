"""GROCERY II / SCHOOL AND OFFICE SUPPLIES: actual vs predicted per model, Fold1·2·3, no training.

Models (log space, Zero28 applied to best / C+11-based / 80:20; single models raw):
  best      Public 0.41381 blend: 0.35*C+11 + 0.45*rolling7_14 + 0.20*rolling7_28 (excl 4 families), Zero28
            F2·F3 rolling = drop-closure runs; F1 has no drop-closure run -> earlier rolling F1 runs (approximation)
  s8020     80:20 (+Zero28). F2·F3 rebuilt from cross-fixed components; F1 = saved baseline_sales (ridge_cv_fold1_selected)
  t17       Trial17 alone
  tweedie   Tweedie alone
  roll7_14 / roll7_28   rolling models alone (F2·F3 drop-closure, F1 earlier run)

Run from the project root:  .venv/Scripts/python.exe -u src/plot_grocery2_school_models.py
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
from analyze_dropclos_models import BASE_DIRS, weights  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "results" / "per_group_logs"
KEYS = ["date", "store_nbr", "family"]
EXCL = ["GROCERY I", "HOME CARE", "MAGAZINES", "PRODUCE"]
FAMS = {"GROCERY II": [19, 5, 26, 50], "SCHOOL AND OFFICE SUPPLIES": [45, 50, 47]}
MODELS = {"best": ("최고 Public", "#d62728", 2.2), "s8020": ("80:20", "#1f77b4", 1.3),
          "t17": ("Trial17", "#2ca02c", 1.1), "tweedie": ("Tweedie", "#9467bd", 1.1),
          "roll7_14": ("rolling 7·14", "#ff7f0e", 1.1), "roll7_28": ("rolling 7·28", "#8c564b", 1.1),
          "cv": ("매장 CV", "#17becf", 1.1), "fam721": ("family721", "#e377c2", 1.1),
          "perfam": ("품목별 LGBM", "#bcbd22", 1.1)}
# extra single models: F2·F3 cross-fixed runs; F1 = saved 80:20 components (CV / uplift) and fixed-iter per-family run
PERFAM = {"F1": "results/per_family_lgbm_fold1_fixediter/20261124_190805/fold1_paired_predictions.csv",
          "F2": "results/per_family_lgbm_fixediter_fold23/20261123_191310_211089/fold2_paired_predictions.csv",
          "F3": "results/per_family_lgbm_fixediter_fold23/20261123_191310_211089/fold3_paired_predictions.csv"}
F1_ROLL = {"roll7_14": "results/past_sales_backtest/past_rolling_7_14_f1bt3_20261127_151009",
           "roll7_28": "results/past_sales_backtest/past_rolling_7_28_f1bt3_20261127_153426"}
F1_TW = "results/tweedie_backtest/f1_bt3_20261125_154639"
F1_8020 = "results/ridge_cv_fold1_selected/20261120_165234_245585/predictions.csv"

dirs = dict(l.split() for l in (LOGS / "dropclosure_dirs.txt").read_text().splitlines() if len(l.split()) == 2
            and l.split()[1] != "DONE")
cache = np.load(LOGS / "c11_rolling_eval_cache.npz")
out = ROOT / "results" / "best_public_error_rank" / ("g2_school_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)
rd = lambda p: pd.read_csv(ROOT / p, parse_dates=["date"])

folds = {}
for tag in ["F1", "F2", "F3"]:
    y, fin, zm = cache[f"{tag}_y"], cache[f"{tag}_fin"], cache[f"{tag}_zm"]
    if tag == "F1":
        r14, r28 = (rd(Path(F1_ROLL[k]) / "fold1_paired_predictions.csv") for k in ["roll7_14", "roll7_28"])
        ref = r14
        tw = rd(Path(F1_TW) / "fold1_paired_predictions.csv")
        assert tw[KEYS].equals(ref[KEYS])
        old = ref[KEYS].merge(rd(F1_8020)[KEYS + ["baseline_sales", "cv", "family_uplift"]], on=KEYS, how="left")
        assert old.baseline_sales.notna().all() and old.cv.notna().all() and old.family_uplift.notna().all()
        s8020 = np.log1p(old.baseline_sales.to_numpy())
        cvp, f721 = np.log1p(old.cv.to_numpy()), np.log1p(old.family_uplift.to_numpy())
        t17 = ref.baseline_pred_log_unclipped.to_numpy()
        twp = tw.experiment_pred_log_unclipped.to_numpy()
    else:
        fold = {"F2": "fold2", "F3": "fold3"}[tag]
        r14, r28 = (rd(Path(dirs[n]) / f"{fold}_paired_predictions.csv")
                    for n in ["past_rolling_7_14_dropclos", "past_rolling_7_28_dropclos"])
        comp, ref = {}, None
        for model, nd in BASE_DIRS.items():
            d = pd.read_csv(nd / f"{fold}_paired_predictions.csv", parse_dates=["date"])
            comp[model] = d.experiment_pred_log_unclipped.to_numpy()
            if ref is None:
                ref = d
                comp["trial17"] = d.baseline_pred_log_unclipped.to_numpy()
        w = weights(ref)
        s8020 = sum(w[k] * np.clip(comp[k], 0, None) for k in ["store_cv", "family_uplift"]) \
            + (w["trial17"] + w["tweedie"]) * np.clip(comp["trial17"], 0, None)
        t17, twp = comp["trial17"], comp["tweedie"]
        cvp, f721 = comp["store_cv"], comp["family_uplift"]
    pf = rd(PERFAM[tag])
    assert pf[KEYS].equals(ref[KEYS])
    assert np.allclose(np.log1p(ref.sales.to_numpy()), y), f"{tag} row order differs"
    assert r14[KEYS].equals(ref[KEYS]) and r28[KEYS].equals(ref[KEYS])
    p14, p28 = r14.experiment_pred_log_unclipped.to_numpy(), r28.experiment_pred_log_unclipped.to_numpy()
    best = np.where(ref.family.isin(EXCL).to_numpy(), fin, 0.35 * fin + 0.45 * p14 + 0.20 * p28)
    P = {"best": np.where(zm, 0, best), "s8020": np.where(zm, 0, s8020), "t17": t17, "tweedie": twp,
         "roll7_14": p14, "roll7_28": p28, "cv": cvp, "fam721": f721,
         "perfam": pf.experiment_pred_log_unclipped.to_numpy()}
    df = ref[KEYS + ["sales"]].copy()
    for k, v in P.items():
        df[k] = np.expm1(np.clip(v, 0, None))
    df["_y"] = y
    folds[tag] = df
    tot = {k: np.sqrt(np.mean((np.clip(v, 0, None) - y) ** 2)) for k, v in P.items()}
    print(f"[{tag}] overall RMSLE " + " | ".join(f"{k} {v:.6f}" for k, v in tot.items()), flush=True)

rows = []
for tag, df in folds.items():
    for fam in FAMS:
        s = df[df.family == fam]
        for k in MODELS:
            lp = np.log1p(s[k].to_numpy())
            rows.append({"fold": tag, "family": fam, "model": k,
                         "rmsle": float(np.sqrt(np.mean((lp - s._y) ** 2))), "mean_res": float(np.mean(lp - s._y)),
                         "sum_pred_over_actual": float(s[k].sum() / s.sales.sum())})
tab = pd.DataFrame(rows)
tab.to_csv(out / "family_model_scores.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(tab.pivot_table(index=["family", "model"], columns="fold", values=["rmsle", "sum_pred_over_actual"]).round(3))

train = pd.read_csv(ROOT / "data/train.csv", usecols=KEYS + ["sales"], parse_dates=["date"])


def draw(ax, sub, hist, title):
    ax.plot(hist.index, hist.values, color="gray", lw=1, label="실제(직전 28일)")
    ax.plot(sub.index, sub.sales, color="black", lw=2.2, marker=".", label="실제")
    for k, (lab, col, lw) in MODELS.items():
        ax.plot(sub.index, sub[k], color=col, lw=lw, label=lab, alpha=0.95 if k == "best" else 0.8)
    ax.axvline(sub.index.min(), color="gray", ls="--", lw=0.7)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=8)


def history(start, fam, store=None):
    h = train[(train.family == fam) & (train.date < start) & (train.date >= start - pd.Timedelta(days=28))]
    if store is not None:
        h = h[h.store_nbr == store]
    return h.groupby("date").sales.sum()


# figure 1: family totals (all stores)
fig, axes = plt.subplots(2, 3, figsize=(18, 9))
for i, fam in enumerate(FAMS):
    for j, tag in enumerate(folds):
        df = folds[tag]
        sub = df[df.family == fam].groupby("date")[["sales", *MODELS]].sum()
        ratio = sub.best.sum() / sub.sales.sum()
        draw(axes[i, j], sub, history(sub.index.min(), fam),
             f"{tag} {fam} 전 매장 합\n최고 Public 예측합/실제합 {ratio:.2f}")
        if j == 0:
            axes[i, j].set_ylabel("일별 판매량 합")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("GROCERY II·SCHOOL AND OFFICE SUPPLIES 전 매장 합: 실제 vs 모델별 예측 (Fold1·2·3)", fontsize=14, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(out / "g2_school_family_total.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# figures 2·3: representative stores
for fam, stores in FAMS.items():
    fig, axes = plt.subplots(len(stores), 3, figsize=(18, 3.6 * len(stores)))
    for i, s in enumerate(stores):
        for j, tag in enumerate(folds):
            df = folds[tag]
            sub = df[(df.family == fam) & (df.store_nbr == s)].set_index("date")[["sales", *MODELS]]
            lp = np.log1p(sub.best.to_numpy())
            yl = np.log1p(sub.sales.to_numpy())
            draw(axes[i, j], sub, history(sub.index.min(), fam, s),
                 f"{tag} 매장 {s}  (최고 Public RMSLE {np.sqrt(np.mean((lp - yl) ** 2)):.2f}, "
                 f"평균잔차 {np.mean(lp - yl):+.2f})")
            if j == 0:
                axes[i, j].set_ylabel("판매량")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, 1.0 - 0.02 * 4 / len(stores)))
    fig.suptitle(f"{fam} 대표 매장: 실제 vs 모델별 예측 (Fold1·2·3)", fontsize=14, y=1.0 + 0.01 * 4 / len(stores))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    name = "g2_stores" if fam == "GROCERY II" else "school_stores"
    fig.savefig(out / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
print(f"saved -> {out}")
