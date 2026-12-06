"""
history.py — 每次分析結果存進 results/history.csv，供個人歷史紀錄與進步趨勢使用；
每次的完整分析（摘要、逐動作表、圖）另存在 results/history_detail/<紀錄ID>/，可以回頭打開。
"""
import os
from datetime import datetime

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
HIST_PATH = os.path.join(ROOT, "results", "history.csv")
DETAIL_DIR = os.path.join(ROOT, "results", "history_detail")


def _new_id():
    rid = datetime.now().strftime("%Y%m%d_%H%M%S")
    n, base = 1, rid
    while os.path.exists(os.path.join(DETAIL_DIR, rid)):      # 同一秒內多筆
        n += 1; rid = f"{base}_{n}"
    return rid


def append(res, user, video_name="", segment="", summary_md=None, figs=None, html=None, video=None, course=None, joints=None):
    """存一筆練習紀錄，回傳紀錄 ID。
    segment：這次練習的片段（例如「動作3–6」，整支就留空）。
    summary_md / figs / html / video：完整分析的摘要文字、圖（{檔名: matplotlib Figure}）、結果卡片 HTML、
    「示範 vs 你」動畫檔，存起來讓「練習紀錄」可以回頭看。"""
    rid = _new_id()
    row = {"紀錄ID": rid, "時間": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "使用者": user,
           "健康操": res["standard"], "片段": segment or "整支", "影片": video_name, "總分": res["總分"],
           "動作平均": res["動作平均"], "順序分": res["順序分"], "節奏分": res.get("節奏分"),
           "最需改善動作": "動作順序" if res["順序錯誤動作"] else res["最需改善動作名稱"]}
    for _, r in res["moves"].iterrows():
        row[f"動作{r['動作編號']}分數"] = r["相似度分數"]
    if res.get("組數", 1) > 1:
        row["組數"] = res["組數"]
        for _, r in res["sets"].iterrows():
            row[f"第{r['組別']}組總分"] = r["總分"]
    os.makedirs(os.path.dirname(HIST_PATH), exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(HIST_PATH):
        old = pd.read_csv(HIST_PATH, encoding="utf-8-sig")
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(HIST_PATH, index=False, encoding="utf-8-sig")

    d = os.path.join(DETAIL_DIR, rid)
    os.makedirs(d, exist_ok=True)
    if summary_md:
        with open(os.path.join(d, "summary.md"), "w", encoding="utf-8") as f:
            f.write(summary_md)
    if html:
        with open(os.path.join(d, "result.html"), "w", encoding="utf-8") as f:
            f.write(html)
    if video and os.path.exists(video):
        import shutil
        shutil.copy(video, os.path.join(d, "compare.mp4"))
    res["moves"].to_csv(os.path.join(d, "moves.csv"), index=False, encoding="utf-8-sig")
    if joints is not None and len(joints):
        joints.to_csv(os.path.join(d, "joints.csv"), index=False, encoding="utf-8-sig")
    if course:                                   # 課堂分析需要的逐幀資料（之後可以換關節重新看）
        import pickle
        with open(os.path.join(d, "course.pkl"), "wb") as f:
            pickle.dump({k: v for k, v in course.items() if not k.startswith("_")}, f)
    for name, fig in (figs or {}).items():
        fig.savefig(os.path.join(d, f"{name}.png"), dpi=110, bbox_inches="tight")
    return rid


def load_detail(rec_id):
    """回傳 dict：html（結果卡片）、video（示範 vs 你 動畫路徑或 None）、summary（markdown 文字）、
    moves（DataFrame）、images（圖檔路徑 list）；沒有詳細紀錄回傳 None。"""
    d = os.path.join(DETAIL_DIR, str(rec_id))
    if not rec_id or not os.path.isdir(d):
        return None
    out = {"html": "", "video": None, "summary": "", "moves": pd.DataFrame(), "images": []}
    p = os.path.join(d, "result.html")
    if os.path.exists(p):
        out["html"] = open(p, encoding="utf-8").read()
    p = os.path.join(d, "compare.mp4")
    if os.path.exists(p):
        out["video"] = p
    p = os.path.join(d, "summary.md")
    if os.path.exists(p):
        out["summary"] = open(p, encoding="utf-8").read()
    p = os.path.join(d, "moves.csv")
    if os.path.exists(p):
        out["moves"] = pd.read_csv(p, encoding="utf-8-sig")
    p = os.path.join(d, "course.pkl")
    out["course"] = None
    if os.path.exists(p):
        import pickle
        try:
            with open(p, "rb") as f:
                out["course"] = pickle.load(f)
        except Exception:  # noqa: BLE001
            out["course"] = None
    out["images"] = [os.path.join(d, f) for f in ("bar.png", "angle.png", "timeline.png")
                     if os.path.exists(os.path.join(d, f))]
    return out


def choices(df):
    """給下拉選單用：[(「時間｜使用者｜健康操｜片段｜總分」, 紀錄ID), ...]，新的在前。沒有紀錄ID的舊資料不列。"""
    if df is None or df.empty or "紀錄ID" not in df.columns:
        return []
    out = []
    for _, r in df[::-1].iterrows():
        if pd.isna(r["紀錄ID"]):
            continue
        seg = r["片段"] if "片段" in df.columns and not pd.isna(r.get("片段")) else "整支"
        out.append((f"{str(r['時間'])[5:16]}｜{r['使用者']}｜{r['健康操']}｜{seg}｜{r['總分']} 分", str(r["紀錄ID"])))
    return out


def load(user=None, standard=None):
    if not os.path.exists(HIST_PATH):
        return pd.DataFrame()
    df = pd.read_csv(HIST_PATH, encoding="utf-8-sig")
    if user:
        df = df[df["使用者"] == user]
    if standard:
        df = df[df["健康操"] == standard]
    return df.reset_index(drop=True)


def users():
    df = load()
    return sorted(df["使用者"].dropna().unique().tolist()) if not df.empty else []


def delete(rid):
    """刪除一筆練習紀錄（清單那一列＋存起來的完整分析）。"""
    import shutil
    if os.path.exists(HIST_PATH):
        df = pd.read_csv(HIST_PATH, encoding="utf-8-sig")
        if "紀錄ID" in df.columns:
            df = df[df["紀錄ID"].astype(str) != str(rid)]
            df.to_csv(HIST_PATH, index=False, encoding="utf-8-sig")
    d = os.path.abspath(os.path.join(DETAIL_DIR, str(rid)))
    if os.path.dirname(d) == os.path.abspath(DETAIL_DIR) and os.path.isdir(d):
        shutil.rmtree(d)
