"""
plots.py — 圖表：示範與跟做的角度比較圖、各動作分數長條圖、進步趨勢圖
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from calibration import Knobs, active_features

# 中文字型（Windows / macOS / Linux 依序嘗試）
FONTS = ["Microsoft JhengHei", "PingFang TC", "Heiti TC", "Noto Sans CJK TC",
         "Noto Sans TC", "Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["font.sans-serif"] = FONTS
plt.rcParams["axes.unicode_minus"] = False

DEMO_C, USER_C = "#7F77DD", "#F0997B"      # 示範＝靛紫、你＝珊瑚橘（全站一致）


SPAN_COLORS, SPAN_ALPHA = list(plt.cm.Pastel1.colors), 0.5


def apply_theme(theme):
    """配合介面主題設定圖表配色；stage＝深色舞台風，light＝亮色。"""
    global DEMO_C, USER_C, SPAN_COLORS, SPAN_ALPHA
    if theme == "stage":
        DEMO_C, USER_C = "#7F77DD", "#F0997B"
        SPAN_COLORS, SPAN_ALPHA = ["#534AB7", "#993C1D", "#0F6E56", "#854F0B", "#993556", "#185FA5"], 0.35
        plt.rcParams.update({
            "figure.facecolor": "#1E1C3F", "axes.facecolor": "#1E1C3F", "savefig.facecolor": "#1E1C3F",
            "axes.edgecolor": "#3C3489", "axes.labelcolor": "#CECBF6", "text.color": "#EEEDFE",
            "xtick.color": "#AFA9EC", "ytick.color": "#AFA9EC", "grid.color": "#3C3489",
            "legend.facecolor": "#24224A", "legend.edgecolor": "#3C3489",
            "axes.prop_cycle": plt.cycler(color=["#7F77DD", "#F0997B", "#5DCAA5", "#EF9F27", "#ED93B1", "#85B7EB"]),
        })
    else:
        DEMO_C, USER_C = "#534AB7", "#D85A30"
        SPAN_COLORS, SPAN_ALPHA = list(plt.cm.Pastel1.colors), 0.5
        plt.rcParams.update(matplotlib.rcParamsDefault)
        plt.rcParams["font.sans-serif"] = FONTS
        plt.rcParams["axes.unicode_minus"] = False


def angle_comparison(res, max_joints=3, path=None):
    """每個動作一列子圖：取示範中活動最大的關節，畫出 DTW 對齊後的示範 vs 使用者角度曲線。"""
    det = res["details"]
    moves = res["moves"]
    n = len(det)
    fig, axes = plt.subplots(n, max_joints, figsize=(4.2 * max_joints, 2.6 * n), squeeze=False)
    for r, (k, d) in enumerate(det.items()):
        demo, user, p = d["demo"], d["user"], d["path"]
        ii = [a for a, _ in p]; jj = [b for _, b in p]
        feat_cols = [c for c in d["cols"] if c not in C.FINGER_FEATURES]      # 手指曲線太抖，不畫
        rom = {c: np.nanpercentile(demo[c], 95) - np.nanpercentile(demo[c], 5) for c in feat_cols}
        ranked = sorted(feat_cols, key=lambda c: -(rom[c] / Knobs(d.get("calib")).min_rom(c)))
        top = active_features(rom, Knobs(d.get("calib")))[:max_joints] or ranked[:1]   # 只畫示範中真的有在動的特徵
        name = d.get("name") or moves.loc[moves["動作編號"] == k, "動作名稱"].iloc[0]
        score = d["score"] if "score" in d else moves.loc[moves["動作編號"] == k, "相似度分數"].iloc[0]
        set_tag = f"第{d['set']}組 " if d.get("set") else ""
        for c_i in range(max_joints):
            ax = axes[r][c_i]
            if c_i >= len(top):
                ax.axis("off"); continue
            j = top[c_i]
            x = np.arange(len(p))
            ax.plot(x, demo[j].to_numpy()[ii], color=DEMO_C, lw=2, label="示範")
            ax.plot(x, user[j].to_numpy()[jj], color=USER_C, lw=2, ls="--", label="使用者")
            for x_m in d.get("unit_marks", []):
                ax.axvline(x_m, color="#adb5bd", ls=":", lw=1)
            labs = d.get("unit_labels", [])
            if labs:
                edges = [0] + list(d.get("unit_marks", [])) + [len(p) - 1]
                for u, lab in enumerate(labs[:len(edges) - 1]):
                    ax.text((edges[u] + edges[u + 1]) / 2, 0.02, lab.replace("第 ", "").replace(" 個八拍", "八"),
                            transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color="#868e96")
            ax.set_title(f"{set_tag}動作{k}「{name}」{score}分－{j}", fontsize=10)
            ax.set_ylabel("軀幹長" if C.is_ratio(j) else "角度(度)")
            ax.grid(alpha=0.3)
            if r == 0 and c_i == 0:
                ax.legend(fontsize=8)
    axes[-1][0].set_xlabel("對齊後時間步（DTW）")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def full_timeline(res, std, path=None):
    """使用者整支影片的肩、膝角度與系統找到的動作區段。"""
    f = res["user_features"]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for c in ["左肩", "右肩", "左膝", "右膝"]:
        if c in f:
            ax.plot(f["time"], f[c], lw=1.4, label=c)
    colors = SPAN_COLORS
    multi = "組別" in res["moves"]
    for i, r in res["moves"].iterrows():
        c = colors[(int(r["動作編號"]) - 1) % len(colors)] if multi else colors[i % len(colors)]
        ax.axvspan(r["使用者開始秒"], r["使用者結束秒"], color=c, alpha=SPAN_ALPHA)
        lab = f"{r['組別']}-{r['動作編號']}" if multi else f"動作{r['動作編號']}"
        ax.text((r["使用者開始秒"] + r["使用者結束秒"]) / 2, 1.01, lab,
                ha="center", va="bottom", fontsize=8 if multi else 9, transform=ax.get_xaxis_transform())
    ax.set_xlabel("時間(秒)"); ax.set_ylabel("角度(度)")
    ax.set_title("練習影片關節角度與自動分段結果" + ("（標籤＝組-動作）" if multi else ""), pad=16)
    ax.legend(ncol=4, fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def segmentation_plot(seg_df, info, path=None):
    """示範影片自動分段結果：上圖關節角度＋分段，下圖「離開立正程度」（<1 為靜止）。"""
    f, t = info["features"], info["time"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    for c in ["左肩", "右肩", "左肘", "右肘", "左膝", "右膝"]:
        if c in f and f[c].notna().any():
            ax.plot(t, f[c], lw=1.3, label=c)
    colors = SPAN_COLORS
    for i, r in seg_df.iterrows():
        for a in (ax, ax2):
            a.axvspan(r["開始秒"], r["結束秒"], color=colors[i % len(colors)], alpha=SPAN_ALPHA)
        ax.text((r["開始秒"] + r["結束秒"]) / 2, 1.01, f"動作{r['動作編號']}",
                ha="center", va="bottom", fontsize=9, transform=ax.get_xaxis_transform())
    ax.set_ylabel("角度(度)"); ax.grid(alpha=0.3)
    ax.legend(ncol=6, fontsize=8, loc="lower right")
    ax.set_title("示範影片自動分段結果（色塊＝偵測到的動作）", pad=16)
    ax2.plot(t, np.minimum(info["score"], 4), color="#495057", lw=1.2)
    ax2.axhline(1.0, ls=":", color="#e03131", lw=1)
    ax2.set_ylabel("離開立正程度"); ax2.set_xlabel("時間(秒)"); ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 4.2)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def move_scores_bar(res, path=None):
    m = res["moves"]
    if "組別" in m:
        return _set_scores_bar(res, path)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    s = m["相似度分數"].fillna(0)
    import config as C
    colors = ["#97C459" if v >= C.GRADE_GOOD else "#EF9F27" if v >= C.GRADE_OK else "#F09595" for v in s]
    ax.bar([f"{a}\n{b}" for a, b in zip(m["動作編號"], m["動作名稱"])], s, color=colors)
    for i, v in enumerate(s):
        ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_ylim(0, 105); ax.set_ylabel("相似度分數")
    ax.set_title(f"各動作分數（總分 {res['總分']}）")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def _set_scores_bar(res, path=None):
    """重複組數：每個動作一群長條，每組一根，看得出哪一組哪個動作掉分。"""
    m = res["moves"]
    sets = sorted(m["組別"].unique())
    moves = list(dict.fromkeys(zip(m["動作編號"], m["動作名稱"])))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(moves) + 2), 3.4))
    w = 0.8 / len(sets)
    cmap = plt.cm.Purples(np.linspace(0.45, 0.85, len(sets)))
    for si, g in enumerate(sets):
        sub = m[m["組別"] == g].set_index("動作編號")["相似度分數"]
        vals = [float(sub.get(k)) if k in sub.index and sub.get(k) is not None else 0 for k, _ in moves]
        xs = np.arange(len(moves)) + (si - (len(sets) - 1) / 2) * w
        import config as C
        cols = [USER_C if 0 < v < C.GRADE_GOOD else cmap[si] for v in vals]
        ax.bar(xs, vals, width=w * 0.95, color=cols, label=f"第{g}組")
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(moves))); ax.set_xticklabels([f"{k}\n{n}" for k, n in moves])
    ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("相似度分數")
    ax.set_title(f"各組各動作分數（總分 {res['總分']}，{len(sets)} 組平均）")
    ax.legend(fontsize=8, ncol=len(sets), loc="upper center", frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def trend(hist_df, path=None):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    if hist_df is None or hist_df.empty:
        ax.text(0.5, 0.5, "尚無紀錄", ha="center", va="center"); ax.axis("off")
        return fig
    x = np.arange(1, len(hist_df) + 1)
    ax.plot(x, hist_df["總分"], marker="o", lw=2.2, color=DEMO_C, label="總分")
    move_cols = [c for c in hist_df.columns if c.startswith("動作") and c.endswith("分數")]
    for c in move_cols:
        ax.plot(x, hist_df[c], marker=".", lw=1, alpha=0.6, label=c.replace("分數", ""))
    ax.set_xticks(x)
    ax.set_xticklabels([str(t)[5:16] for t in hist_df["時間"]], rotation=30, fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("分數"); ax.set_title("練習進步趨勢")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
