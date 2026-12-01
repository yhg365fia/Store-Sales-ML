"""SCHOOL AND OFFICE SUPPLIES back-to-school season timing by year (2013~2017), data only, no model.

- Overlay of all-store daily sales by calendar date (Jun 1 ~ Sep 30; 2017 ends Aug 15),
  with Fold2 / Fold3 / test windows shaded.
- Onset = first day the 7-day mean reaches 3x / 5x the June mean (June mean floor 1).
- Cumulative share dates (10% / 50% of Jul 1 ~ Sep 30 total; complete years only).
- Cross-correlation of log1p daily totals: 2017 vs 2016 and 2016 vs 2015 (window Jul 1 ~ Aug 15 of the later year,
  earlier year shifted by k days, k = -30..30; positive k = later year runs k days EARLIER).
- Same onset rule per store (45, 50, 47, 38) and per state.

Run from the project root:  .venv/Scripts/python.exe -u src/analyze_school_season_timing.py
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
FAM = "SCHOOL AND OFFICE SUPPLIES"
YEARS = [2014, 2015, 2016, 2017]  # 2013: no sales; 2014: sales start in Sep
STORES = [45, 50, 47, 38]
out = ROOT / "results" / "best_public_error_rank" / ("school_season_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
out.mkdir(parents=True)

tr = pd.read_csv(ROOT / "data/train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"])
tr = tr[tr.family == FAM]
stores = pd.read_csv(ROOT / "data/stores.csv")
tr = tr.merge(stores[["store_nbr", "state", "city"]], on="store_nbr")


def onset(s, year, mult):
    """s: daily series indexed by date. First date (Jul 1 ~ Sep 30) the 7-day mean >= mult x June mean."""
    base = max(s[f"{year}-06-01":f"{year}-06-30"].mean(), 1.0)
    r = s.rolling(7, min_periods=7).mean()[f"{year}-07-01":f"{year}-09-30"]
    hit = r[r >= mult * base]
    return (hit.index[0] if len(hit) else pd.NaT), base


def md(ts):
    return "-" if pd.isna(ts) else f"{ts:%m-%d}"


total = tr.groupby("date").sales.sum()
rows = []
for y in YEARS:
    s = total[f"{y}-05-01":f"{y}-09-30"]
    o3, base = onset(s, y, 3)
    o5, _ = onset(s, y, 5)
    win = total[f"{y}-07-01":f"{y}-09-30"]
    complete = y < 2017 and win.sum() > 0
    cum = win.cumsum() / win.sum()
    c10 = cum[cum >= 0.1].index[0] if complete else pd.NaT
    c50 = cum[cum >= 0.5].index[0] if complete else pd.NaT
    peak = win.idxmax()
    rows.append({"연도": y, "6월 일평균": round(base, 1), "3배 도달": md(o3), "5배 도달": md(o5),
                 "누적 10%": md(c10), "누적 50%": md(c50), "최대일(7/1~9/30)": md(peak) + (" (8/15까지)" if not complete else ""),
                 "최대값": int(win.max()), "7/15~8/15 합": int(total[f"{y}-07-15":f"{y}-08-15"].sum())})
season = pd.DataFrame(rows)
season.to_csv(out / "season_onset_by_year.csv", index=False, encoding="utf-8-sig")
print(season.to_string(index=False))


def xcorr(later, earlier):
    a = np.log1p(total[f"{later}-07-01":f"{later}-08-15"])
    res = {}
    for k in range(-30, 31):
        # later-year day d compared with earlier-year day (d - 1 year + k): positive k = later year earlier by k
        idx = a.index - pd.DateOffset(years=later - earlier) + pd.Timedelta(days=k)
        b = np.log1p(total.reindex(idx).to_numpy())
        res[k] = float(np.corrcoef(a.to_numpy(), b)[0, 1])
    return pd.Series(res)


xc = pd.DataFrame({f"{a} vs {b}": xcorr(a, b) for a, b in [(2017, 2016), (2016, 2015)]})
xc.index.name = "k (일, +면 뒤 연도가 k일 이르다)"
xc.to_csv(out / "xcorr.csv", encoding="utf-8-sig")
best = xc.idxmax()
print("best shift:", best.to_dict(), "corr at best:", xc.max().round(3).to_dict(), "corr at 0:", xc.loc[0].round(3).to_dict())

grp_rows = []
for kind, key, values in [("매장", "store_nbr", STORES), ("주", "state", sorted(tr.state.unique()))]:
    for v in values:
        s_all = tr[tr[key] == v].groupby("date").sales.sum()
        r = {"구분": kind, "대상": v, "매장 수": tr[tr[key] == v].store_nbr.nunique()}
        for y in [2015, 2016, 2017]:
            o, base = onset(s_all[f"{y}-05-01":f"{y}-09-30"], y, 3)
            r[f"{y} 3배"] = md(o)
            r[f"{y} 6월평균"] = round(base, 1)
        grp_rows.append(r)
grp = pd.DataFrame(grp_rows)
grp.to_csv(out / "onset_by_store_state.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(grp.to_string(index=False))

# ---------- figure ----------
fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [1.3, 1]})
cols = {2013: "#bbbbbb", 2014: "#8c8c8c", 2015: "#1f77b4", 2016: "#2ca02c", 2017: "#d62728"}
for ax, logy in zip(axes, [False, True]):
    for y in YEARS:
        s = total[f"{y}-06-01":f"{y}-09-30"]
        x = pd.to_datetime("2017-" + s.index.strftime("%m-%d"))
        ax.plot(x, s.values, color=cols[y], lw=2.2 if y >= 2016 else 1.2, label=str(y))
    for (a, b, lab, c) in [("2017-07-15", "2017-07-30", "Fold2", "#cfe2f3"), ("2017-07-31", "2017-08-15", "Fold3", "#fde9c9"),
                           ("2017-08-16", "2017-08-31", "테스트", "#e6d5f0")]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(hours=23), color=c, alpha=0.7, zorder=0)
        ax.text(pd.Timestamp(a) + pd.Timedelta(days=1), 0.97, lab, transform=ax.get_xaxis_transform(), fontsize=9, va="top")
    ax.set_xlim(pd.Timestamp("2017-06-01"), pd.Timestamp("2017-09-30"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m-%d"))
    ax.set_ylabel("전 매장 일별 판매 합" + (" (로그 축)" if logy else ""))
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
axes[0].legend(title="연도", fontsize=9)
axes[0].set_title(f"{FAM} 연도별 일별 판매 (같은 월·일로 겹침, 2017은 8/15까지)")
axes[1].set_title("같은 그림, 로그 축 (시작 시점 비교용)")
fig.tight_layout()
fig.savefig(out / "school_season_overlay.png", dpi=110, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
for c in xc.columns:
    ax.plot(xc.index, xc[c], label=f"{c} (최대 k={best[c]})")
ax.axvline(0, color="gray", lw=0.7)
ax.set_xlabel("k (일): 양수면 뒤 연도가 k일 이르게 진행")
ax.set_ylabel("상관계수 (log1p, 뒤 연도 7/1~8/15)")
ax.set_title("연도 간 교차상관 (시차별)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out / "school_xcorr.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print(f"saved -> {out}")
