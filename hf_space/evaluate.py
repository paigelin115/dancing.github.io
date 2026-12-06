"""
evaluate.py — 批次驗收（第 4 週）

輸入：
  --manifest  驗收清單（templates/驗收清單.csv 格式）：影片編號, 影片檔, landmarks檔, 組別, 故意做錯動作[, 鏡像]
              鏡像（選填欄）：填 1／是 → 這支影片先鏡像翻轉再分析
              組別：correct / wrong_arm / wrong_knee / wrong_order
              故意做錯動作：做錯的動作編號；順序錯誤填被調換的兩個，如 3,4；正確版留空
  --ratings   （選用）人評分數表：影片編號, 評分者, 分數(1-5)
  --labels    （選用）人工標記表：影片編號, 標記者, 動作編號, 開始秒, 結束秒, 是否做錯, 錯誤說明
              給了會計算「自動分段 vs 人工標記」的時間誤差；加 --use-manual-segments 則改用人工分段評分

輸出（--out 資料夾）：
  分數比較表.csv、錯誤命中表.csv、驗收結果.md、分數分布圖.png

驗收標準（提案第 6 頁）：
  1. 正確版分數皆高於錯誤版（min(正確) > max(錯誤)）
  2. 系統標出的錯誤位置至少命中 8 / 9 次
"""
import argparse
import os

import numpy as np
import pandas as pd

import plots  # noqa: F401  (設定中文字型)
import matplotlib.pyplot as plt
from analyze import run_one

COND_ZH = {"correct": "正確", "wrong_arm": "手臂抬不夠高", "wrong_knee": "膝蓋彎曲不足", "wrong_order": "動作順序錯誤"}


def _parse_moves(s):
    if pd.isna(s) or str(s).strip() == "":
        return []
    return [int(x) for x in str(s).replace("，", ",").split(",") if x.strip()]


def _spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else np.nan


def manual_segments(labels, vid):
    sub = labels[labels["影片編號"] == vid]
    if sub.empty:
        return None
    g = sub.groupby("動作編號").agg(開始秒=("開始秒", "mean"), 結束秒=("結束秒", "mean")).reset_index()
    g["動作名稱"] = ""
    return g[["動作編號", "動作名稱", "開始秒", "結束秒"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standard", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ratings")
    ap.add_argument("--labels")
    ap.add_argument("--use-manual-segments", action="store_true")
    ap.add_argument("--out", default="results/eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    man = pd.read_csv(a.manifest, encoding="utf-8-sig").fillna("")
    labels = None
    if a.labels:
        labels = pd.read_csv(a.labels, encoding="utf-8-sig")
        labels = labels.dropna(subset=["開始秒", "結束秒"])   # 還沒填的列略過

    score_rows, hit_rows, seg_err = [], [], []
    for _, m in man.iterrows():
        vid = str(m["影片編號"])
        video = str(m.get("影片檔", "")).strip() or None
        lmk = str(m.get("landmarks檔", "")).strip() or None
        if not video and not lmk:
            print(f"略過 {vid}：沒有影片檔也沒有 landmarks 檔"); continue
        segs = manual_segments(labels, vid) if (labels is not None and a.use_manual_segments) else None
        mirror = str(m.get("鏡像", "")).strip().lower() in ("1", "是", "y", "yes", "true", "v")
        res = run_one(a.standard, video, lmk, user=f"驗收_{vid}", user_segments=segs,
                      save_history=False, out_dir=os.path.join(a.out, "reports"), make_plots=True, mirror=mirror)
        cond = m["組別"]
        row = {"影片編號": vid, "組別": cond, "組別說明": COND_ZH.get(cond, cond), "總分": res["總分"],
               "動作平均": res["動作平均"], "順序分": res["順序分"], "節奏分": res.get("節奏分")}
        for k, v in res["moves"].groupby("動作編號")["相似度分數"].mean().items():
            row[f"動作{k}"] = round(float(v), 1) if pd.notna(v) else None
        score_rows.append(row)

        truth = _parse_moves(m["故意做錯動作"])
        if cond != "correct":
            sys_moves = res["系統判定錯誤動作"]
            if cond == "wrong_order":
                hit = res["系統判定錯誤類型"] == "順序" and bool(set(truth) & set(sys_moves))
            else:
                hit = res["最需改善動作"] in truth
            wi = res["moves"].loc[res["moves"]["動作編號"] == res["最需改善動作"], "主要問題"]
            worst_issue = wi.iloc[0] if len(wi) else "（無法評分）"
            hit_rows.append({"影片編號": vid, "組別說明": COND_ZH.get(cond, cond),
                             "故意做錯動作": ",".join(map(str, truth)),
                             "系統判定錯誤類型": res["系統判定錯誤類型"],
                             "系統判定錯誤動作": ",".join(map(str, sys_moves)),
                             "最低分動作的主要問題": worst_issue, "命中": "✓" if hit else "✗"})
        if labels is not None and not a.use_manual_segments:
            ms = manual_segments(labels, vid)
            if ms is not None:
                for _, r in res["moves"].iterrows():
                    t = ms[ms["動作編號"] == r["動作編號"]]
                    if len(t):
                        seg_err.append(abs(t["開始秒"].iloc[0] - r["使用者開始秒"]))
                        seg_err.append(abs(t["結束秒"].iloc[0] - r["使用者結束秒"]))
        print(f"{vid:<16} {COND_ZH.get(cond, cond):<8} 總分 {res['總分']:5.1f}  "
              f"判定：{res['系統判定錯誤類型']} {res['系統判定錯誤動作']}")

    scores = pd.DataFrame(score_rows)
    hits = pd.DataFrame(hit_rows)

    if a.ratings:
        rat = pd.read_csv(a.ratings, encoding="utf-8-sig").dropna(subset=["分數(1-5)"])
        mean_r = rat.groupby("影片編號")["分數(1-5)"].mean().rename("人評平均")
        scores = scores.merge(mean_r, left_on="影片編號", right_index=True, how="left")
        piv = rat.pivot_table(index="影片編號", columns="評分者", values="分數(1-5)")
        inter = _spearman(piv.iloc[:, 0], piv.iloc[:, 1]) if piv.shape[1] >= 2 else np.nan
    scores.to_csv(os.path.join(a.out, "分數比較表.csv"), index=False, encoding="utf-8-sig")
    hits.to_csv(os.path.join(a.out, "錯誤命中表.csv"), index=False, encoding="utf-8-sig")

    # ---- 驗收判定 ----
    corr = scores[scores["組別"] == "correct"]["總分"]
    wrong = scores[scores["組別"] != "correct"]["總分"]
    c1 = len(corr) > 0 and len(wrong) > 0 and corr.min() > wrong.max()
    n_hit = int((hits["命中"] == "✓").sum()) if len(hits) else 0
    need = int(np.ceil(len(hits) * 8 / 9)) if len(hits) else 0
    c2 = len(hits) > 0 and n_hit >= need

    lines = ["# 驗收結果", "",
             f"標準動作：{a.standard}　影片數：{len(scores)}", "",
             "| 驗收項目 | 標準 | 結果 | 通過 |", "|---|---|---|---|",
             f"| 正確版分數皆高於錯誤版 | min(正確) > max(錯誤) | 正確最低 {corr.min():.1f}／錯誤最高 {wrong.max():.1f} | {'✅' if c1 else '❌'} |",
             f"| 錯誤位置命中 | ≥ {need}/{len(hits)} | {n_hit}/{len(hits)} | {'✅' if c2 else '❌'} |"]
    if a.ratings:
        rho = _spearman(scores["總分"], scores["人評平均"])
        lines.append(f"| 系統總分與人評相關（Spearman ρ） | 參考，建議 ≥ 0.6 | {rho:.2f} | {'✅' if rho >= 0.6 else '⚠️'} |")
        lines.append(f"| 兩位評分者一致性（Spearman ρ） | 參考 | {inter:.2f} | |")
    if seg_err:
        lines.append(f"| 自動分段 vs 人工標記 平均誤差 | 參考，建議 ≤ 1 秒 | {np.mean(seg_err):.2f} 秒 | {'✅' if np.mean(seg_err) <= 1 else '⚠️'} |")
    lines += ["", "## 各組平均分數", "",
              scores.groupby("組別說明")["總分"].agg(["count", "mean", "min", "max"]).round(1).to_markdown(), "",
              "## 錯誤命中表", "", hits.to_markdown(index=False) if len(hits) else "（無錯誤版影片）"]
    md = "\n".join(lines)
    with open(os.path.join(a.out, "驗收結果.md"), "w", encoding="utf-8") as f:
        f.write(md)

    # ---- 分數分布圖 ----
    fig, ax = plt.subplots(figsize=(7, 3.6))
    groups = [g for g in COND_ZH if g in set(scores["組別"])]
    for i, g in enumerate(groups):
        v = scores[scores["組別"] == g]["總分"].to_numpy()
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=50,
                   color="#2f9e44" if g == "correct" else "#e03131")
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color="k", lw=1.5)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([COND_ZH[g] for g in groups])
    if c1:
        ax.axhline((corr.min() + wrong.max()) / 2, ls=":", color="gray", label="可分開的門檻")
        ax.legend(fontsize=8)
    ax.set_ylabel("系統總分"); ax.set_title("正確版 vs 錯誤版 分數分布"); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "分數分布圖.png"), dpi=130)

    print("\n" + md)


if __name__ == "__main__":
    main()
