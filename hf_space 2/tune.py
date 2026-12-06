"""
tune.py — 用「人評分數」決定評分權重（取代憑感覺設的 W_ANGLE / W_ROM / W_WORST / W_RHYTHM）

容許值 tol 是從標準影片自己估的（calibration.py）；但「角度、幅度、最差動作、節奏各佔多少」
沒有標準答案，要看「人覺得好的影片，系統是不是也給高分」——所以用組員打的 1–5 分來定。

做法：
  1. 每支驗收影片只分析一次，取出各動作的「角度分、幅度分、節奏分」。
  2. 在一組候選權重裡搜尋，每組權重重新算每支影片的總分。
  3. 挑權重的順序：先要求「正確版全部高於錯誤版」，再看總分與人評的 Spearman 相關，最後看正確／錯誤版的分數差距。
  4. 結果寫進 tuned.json（config.py 啟動時會自動載入）和 tune_報告.md；刪掉 tuned.json 就回到預設值。

用法：
  python tune.py --standard 健康操 --manifest 驗收清單.csv --ratings 人評分數.csv
  （manifest／ratings 格式與 evaluate.py 相同）

提醒：權重是用「這批影片」調的，影片太少（< 10 支）或只有一個人拍，會過度配合這批資料。
      所以報告裡會同時列出「預設權重」的結果，讓你們比較差多少。
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

import config as C
from analyze import run_one
from evaluate import _spearman

ROOT = os.path.dirname(os.path.abspath(__file__))

GRID = {
    "W_ANGLE": [0.4, 0.5, 0.6, 0.7, 0.8],
    "W_WORST": [0.0, 0.25, 0.5, 0.75],
    "W_RHYTHM": [0.0, 0.1, 0.2],
}


def total_score(comp, wa, ww, wr):
    """comp：一支影片的各動作成分（DataFrame：角度分、幅度分、節奏分）＋順序分／是否依序。"""
    m = comp["moves"]
    ms = (wa * m["角度分"] + (1 - wa) * m["幅度分"]).dropna()
    mean, mn = (float(ms.mean()), float(ms.min())) if len(ms) else (0.0, 0.0)
    part = (1 - ww) * mean + ww * mn
    base = part if comp["sequence"] else C.W_MOVES * part + C.W_ORDER * comp["order"]
    return (1 - wr) * base + wr * float(m["節奏分"].mean())


def evaluate_weights(comps, truth, human, wa, ww, wr):
    s = pd.Series({v: total_score(c, wa, ww, wr) for v, c in comps.items()})
    corr = s[[v for v in s.index if truth[v] == "correct"]]
    wrong = s[[v for v in s.index if truth[v] != "correct"]]
    sep = bool(len(corr) and len(wrong) and corr.min() > wrong.max())
    margin = float(corr.min() - wrong.max()) if len(corr) and len(wrong) else float("nan")
    rho = _spearman(s.loc[human.index], human) if human is not None and len(human) > 2 else float("nan")
    return dict(W_ANGLE=wa, W_ROM=round(1 - wa, 2), W_WORST=ww, W_RHYTHM=wr, 分得開=sep, 相關=rho, 差距=margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standard", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tune"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    man = pd.read_csv(a.manifest, encoding="utf-8-sig").fillna("")
    rat = pd.read_csv(a.ratings, encoding="utf-8-sig").dropna(subset=["分數(1-5)"])
    human = rat.groupby("影片編號")["分數(1-5)"].mean()

    comps, truth = {}, {}
    for _, m in man.iterrows():
        vid = str(m["影片編號"])
        video = str(m.get("影片檔", "")).strip() or None
        lmk = str(m.get("landmarks檔", "")).strip() or None
        if not video and not lmk:
            continue
        res = run_one(a.standard, video, lmk, user=f"調權重_{vid}", save_history=False,
                      out_dir=os.path.join(a.out, "reports"), make_plots=False)
        comps[vid] = dict(moves=res["moves"][["角度分", "幅度分", "節奏分"]].astype(float),
                          order=res["順序分"], sequence=res["依序對齊"])
        truth[vid] = m["組別"]
    if len(comps) < 6:
        raise SystemExit("影片太少（< 6 支），調出來的權重沒有意義，請先把驗收影片拍完")
    human = human[[v for v in human.index if v in comps]]

    rows = [evaluate_weights(comps, truth, human, wa, ww, wr)
            for wa, ww, wr in itertools.product(GRID["W_ANGLE"], GRID["W_WORST"], GRID["W_RHYTHM"])]
    df = pd.DataFrame(rows)
    df["相關"] = df["相關"].fillna(-1)
    df["_相關(0.1一級)"] = df["相關"].round(1)           # 差 0.05 以內的相關當作一樣，免得為了小數點後的差異犧牲分數差距
    order = ["分得開", "_相關(0.1一級)", "差距"]
    best = df.sort_values(order, ascending=False).iloc[0]
    default = evaluate_weights(comps, truth, human, C.W_ANGLE, C.W_WORST, C.W_RHYTHM)

    tuned = {k: float(best[k]) for k in ("W_ANGLE", "W_WORST", "W_RHYTHM")}
    tuned["W_ROM"] = round(1 - tuned["W_ANGLE"], 2)
    tuned["ROM_POWER"] = C.ROM_POWER
    tuned["依據"] = f"{len(comps)} 支影片、{rat['評分者'].nunique() if '評分者' in rat else '?'} 位評分者"
    with open(os.path.join(ROOT, "tuned.json"), "w", encoding="utf-8") as f:
        json.dump(tuned, f, ensure_ascii=False, indent=2)
    df.drop(columns="_相關(0.1一級)").sort_values(["分得開", "相關", "差距"], ascending=False).to_csv(
        os.path.join(a.out, "權重搜尋結果.csv"), index=False, encoding="utf-8-sig")

    def fmt(r):
        return (f"W_ANGLE={r['W_ANGLE']}　W_ROM={r['W_ROM']}　W_WORST={r['W_WORST']}　W_RHYTHM={r['W_RHYTHM']}"
                f"　正確版全高於錯誤版：{'是' if r['分得開'] else '否'}　與人評相關 ρ={r['相關']:.2f}　分數差距={r['差距']:.1f}")

    md = ["# 評分權重調整報告", "", f"影片 {len(comps)} 支。候選權重 {len(df)} 組。", "",
          "## 預設權重", fmt(default), "", "## 挑出的權重（已寫入 tuned.json）", fmt(best), "",
          "> 提醒：權重是用這批影片調的。影片少或只有一個人拍時，請把「預設」與「挑出的」兩個結果一起看，差不多就不用換。"]
    with open(os.path.join(a.out, "tune_報告.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))
    print(f"\n已寫入 {os.path.join(ROOT, 'tuned.json')}；要回到預設值，刪掉這個檔案即可。")


if __name__ == "__main__":
    main()
