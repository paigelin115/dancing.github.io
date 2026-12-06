"""
segmentation.py — 示範影片自動分段（不用再手動找每個動作的開始／結束秒數）

兩種模式（config.SEG_MODE，介面上可選）：

【體操模式 rhythm（預設）】跟著音樂連續做、動作之間不停，每個動作都是同樣幾個八拍
  1. 以影片開頭的立正姿勢為基準，找出整套動作的開始與結束
  2. 平均切成 n 段（每段 = 同樣幾個八拍）
  3. 影片有音樂（且裝了 librosa）→ 偵測拍點，切點對齊「第 1 拍 + 每個動作 N×8 拍」（最準）
  4. 沒有音樂：有填 BPM 與八拍數 → 段長 = 八拍數×8×60/BPM 秒；都沒填 → 等長切並反推 BPM 供核對

【停頓模式 rest】動作之間會回到立正停 1 秒
原理（對應拍攝 SOP：「影片開頭先立正 1–2 秒」、「動作之間回到立正停 1 秒」）：
  1. 以影片開頭 REST_REF_SEC 秒的姿勢當作「立正姿勢」基準
  2. 每一幀和立正姿勢比較：所有關節角度都在 REST_ANGLE_TOL 度內、下蹲深度在 REST_DROP_TOL 內 → 視為「靜止」
  3. 靜止超過 REST_MIN_SEC 秒的區間當作分隔點，切出一段段「活動」
  4. 比對每段的「動作樣貌」（肩/肘/髖/膝的活動範圍與偏離立正程度、下蹲幅度）：
       - 細切：特別長的一段如果前後半樣貌明顯不同（兩個動作中間沒停）→ 在差異最大處切開
       - 合併：相鄰兩段樣貌相近（同一動作做 2 次，中間手剛好放下）→ 合併
       - 有給動作數量 n 時，會持續合併／強制切開直到剛好 n 段
  5. 每段前後各留 SEG_PAD_SEC 秒

自動分段只是幫你填好初稿，建立標準前請看一下分段圖，必要時微調秒數。

指令列：
  python segmentation.py --video data/videos/demo.mp4 --n-moves 4 --eights 4 --bpm 120 --out templates/示範動作分段表_auto.csv
  python segmentation.py --video data/videos/demo.mp4 --n-moves 4 --mode rest
  python segmentation.py --landmarks results/landmarks/demo.csv --n-moves 4
"""
import argparse

import numpy as np
import pandas as pd

import config as C
from features import video_features

SEG_COLUMNS = ["動作編號", "動作名稱", "開始秒", "結束秒"]


def _runs(mask):
    """布林陣列 → [(start, end_inclusive), ...] 連續 True 區間。"""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1)); start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def rest_reference(feat, angle_cols):
    """影片開頭 REST_REF_SEC 秒的各關節角度中位數 = 立正姿勢。"""
    fps = feat.attrs.get("fps", C.ANALYSIS_FPS)
    n_ref = max(3, int(round(C.REST_REF_SEC * fps)))
    return np.nanmedian(feat.iloc[:n_ref][angle_cols].to_numpy(float), axis=0)


def _profile_fn(feat, angle_cols, ang_ref):
    """回傳函式 prof(s, e)：一段動作的「樣貌」向量，用來判斷相鄰兩段是不是同一個動作。
    以關節種類（肩/肘/髖/膝，左右取較大者，所以左右交替的動作也算同一種）記錄
    活動範圍與平均偏離立正的程度，再加上下蹲幅度。"""
    A = np.abs(feat[angle_cols].to_numpy(float) - ang_ref)
    d = np.nan_to_num(feat["下蹲深度"].to_numpy(float)) if feat["下蹲深度"].notna().any() else np.zeros(len(feat))
    kinds = ["肩", "肘", "髖", "膝"]
    idx = {k: [i for i, c in enumerate(angle_cols) if k in c] for k in kinds}

    def prof(s, e):
        sub = A[s:e + 1]
        v = []
        for k in kinds:
            if not idx[k]:
                v += [0.0, 0.0]; continue
            x = sub[:, idx[k]]
            rng = np.nanpercentile(x, 95, axis=0) - np.nanpercentile(x, 5, axis=0)
            v += [np.nanmax(rng) / 180.0, np.nanmax(np.nanmean(x, axis=0)) / 180.0]
        ds = d[s:e + 1]
        v.append((np.percentile(ds, 95) - np.percentile(ds, 5)) * C.DROP_SCALE)
        return np.nan_to_num(np.array(v))
    return prof


def rest_deviation(feat):
    """每一幀與「立正姿勢」的差距：回傳 (最大關節角度差(度), 下蹲深度差, 使用的角度欄位)。"""
    fps = feat.attrs.get("fps", C.ANALYSIS_FPS)
    n_ref = max(3, int(round(C.REST_REF_SEC * fps)))
    ref = feat.iloc[:n_ref]
    angle_cols = [c for c in C.MAIN_ANGLES if feat[c].notna().any()]
    if not angle_cols:
        raise ValueError("影片中偵測不到任何關節角度，無法自動分段（請確認全身入鏡）")
    A = feat[angle_cols].to_numpy(float)
    A_ref = rest_reference(feat, angle_cols)
    ang_dev = np.nanmax(np.abs(A - A_ref), axis=1)
    if feat["下蹲深度"].notna().any():
        d = feat["下蹲深度"].to_numpy(float)
        drop_dev = np.abs(d - np.nanmedian(ref["下蹲深度"].to_numpy(float)))
    else:
        drop_dev = np.zeros(len(feat))
    ang_dev = np.nan_to_num(ang_dev, nan=0.0)
    drop_dev = np.nan_to_num(drop_dev, nan=0.0)
    return ang_dev, drop_dev, angle_cols


def _beat_grid(beats, t, start, end, n_moves, notes, bpm=None, eights=None):
    """依音樂拍點切：第 1 拍＝最接近動作開始的拍點，之後每 (八拍數×8) 拍切一刀。
    回傳各切點的時間（n_moves+1 個），無法使用時回傳 None 並在 notes 說明原因。"""
    from beats import fix_octave
    t_s, t_e = t[start], t[end]
    motion_move = (t_e - t_s) / n_moves
    bt = np.asarray(beats, float)
    # 只有使用者自己填了 BPM 才做倍速修正；否則用動作長度去「修正」會把八拍數填錯的問題蓋掉
    if bpm:
        bt, msg = fix_octave(bt, 60.0 / bpm)
        if msg:
            notes.append(f"音樂拍點：{msg}")
    ibi = float(np.median(np.diff(bt)))
    n_beats = int(round(eights * 8)) if eights else max(8, int(round(motion_move / ibi / 8)) * 8)
    b0 = int(np.argmin(np.abs(bt - t_s)))
    if abs(bt[b0] - t_s) > ibi:
        notes.append("音樂拍點和動作開始對不上（差超過一拍），改用等長切")
        return None
    times = []
    for k in range(n_moves + 1):
        i = b0 + k * n_beats
        times.append(bt[i] if i < len(bt) else bt[-1] + (i - len(bt) + 1) * ibi)
    grid_total, motion_total = times[-1] - times[0], t_e - t_s
    if abs(grid_total - motion_total) > C.BEAT_GRID_TOL * motion_total:
        r = grid_total / motion_total
        hint = ("剛好約 2 倍：可能八拍數填太多，或拍子被偵測成一半速度（可填 BPM 修正）" if 1.7 < r < 2.3 else
                "剛好約一半：可能八拍數填太少，或拍子被偵測成兩倍速度（可填 BPM 修正）" if 0.43 < r < 0.59 else
                "請確認每個動作的八拍數")
        notes.append(f"依音樂拍點推算整套動作 {grid_total:.1f} 秒，但偵測到的動作是 {motion_total:.1f} 秒，"
                     f"差太多（{hint}），改用等長切")
        return None
    notes.append(f"依音樂拍點切：BPM ≈ {60 / ibi:.0f}，第 1 拍在 {times[0]:.1f} 秒，"
                 f"每個動作 {n_beats} 拍（{n_beats // 8} 個八拍）")
    return times


def _rhythm_segments(segs, n_moves, fps, t, score, notes, bpm=None, eights=None, beats=None, start_sec=None):
    """體操模式：跟著音樂做，每個動作都是同樣幾個八拍 → 長度相同。
    有音樂拍點 → 切點對齊「第 1 拍 + 每個動作 N×8 拍」（_beat_grid，不受結尾多做動作影響）；
    沒有拍點、有 BPM 與八拍數 → 段長 = 八拍數×8×60/BPM；
    都沒有 → 整套動作（第一段活動開始 → 最後一段活動結束）平均切成 n 段。
    （試過在切點附近找「動作變化最大處」微調，但體操動作一直重複，變化點不明確，
      實測反而比等長切更不準，所以不做微調。）"""
    m = len(score)
    start, end = segs[0][0], segs[-1][1]
    # 「離開立正 > 門檻」會比真正開始動晚一點 → 往回找到動作剛開始的那一幀；結束點同理往後找
    while start > 0 and score[start - 1] > C.RHYTHM_ONSET_LEVEL and score[start - 1] < score[start]:
        start -= 1
    while end < m - 1 and score[end + 1] > C.RHYTHM_ONSET_LEVEL and score[end + 1] < score[end]:
        end += 1
    if start_sec is not None:                       # 使用者自己填了起點秒 → 不用偵測
        start = int(np.clip(np.searchsorted(t, start_sec), 0, m - 1))
        notes.append(f"起點用你填的 {t[start]:.1f} 秒")
        if end <= start:
            end = m - 1
    detected_len = (end - start + 1) / fps
    if segs[0][0] == 0 and start_sec is None:
        notes.append("影片一開始就在動，系統沒有立正姿勢可當基準，開始點可能不準；建議影片開頭先立正 1–2 秒")
    if beats is not None and len(beats) >= 8:
        times = _beat_grid(beats, t, start, end, n_moves, notes, bpm, eights)
        if times is not None:
            cuts = [int(np.clip(np.searchsorted(t, x), 0, m - 1)) for x in times]
            cuts[-1] = max(cuts[-1], cuts[-2] + 2)
            return [(cuts[i], max(cuts[i], cuts[i + 1] - 1)) for i in range(n_moves)]
    if bpm and eights:
        L = eights * 8 * 60.0 / bpm * fps
        exp_end = start + n_moves * L - 1
        diff = (exp_end - end) / fps
        beat = 60.0 / bpm
        notes.append(f"體操模式（BPM {bpm:g}、每個動作 {eights:g} 個八拍）：每段 {L / fps:.1f} 秒，"
                     f"從 {t[start]:.1f} 秒開始")
        if abs(diff) > 2 * beat:
            notes.append(f"依 BPM 推算應在 {t[start] + n_moves * L / fps:.1f} 秒結束，但偵測到動作在 "
                         f"{t[end]:.1f} 秒結束（差 {abs(diff):.1f} 秒），請確認 BPM、八拍數或開頭有沒有多餘動作")
        if exp_end > m - 1:
            L = (m - start) / n_moves
            notes.append("依 BPM 推算超過影片長度，改用影片結尾平均切")
    else:
        L = (end - start + 1) / n_moves
        seg_sec = L / fps
        msg = f"體操模式：{t[start]:.1f}–{t[end]:.1f} 秒（{detected_len:.1f} 秒）平均切成 {n_moves} 段，每段 {seg_sec:.1f} 秒"
        if eights:
            msg += f"；若每個動作 {eights:g} 個八拍，相當於 BPM ≈ {eights * 8 * 60 / seg_sec:.0f}，可和歌曲速度核對"
        notes.append(msg)
    cuts = [int(round(start + k * L)) for k in range(n_moves + 1)]
    return [(cuts[i], max(cuts[i], cuts[i + 1] - 1)) for i in range(n_moves)]


def auto_segment(lm_df, n_moves=None, names=None, mode=None, bpm=None, eights_per_move=None, beats=None,
                 start_sec=None, demo_sets=1):
    """landmarks → (分段表 DataFrame, info dict)。
    n_moves：預期動作數量（建議提供，可自動合併／拆分）；names：動作名稱清單（選用）。
    mode："rhythm"＝體操連續動作、依八拍等長切（需要 n_moves）；
          "rest"＝動作之間會回到立正停頓；None＝用 config.SEG_MODE。
    bpm、eights_per_move：（體操模式選填）歌曲速度與每個動作幾個八拍。
    beats：（體操模式選填）音樂拍點時間陣列（beats.detect_beats 的結果），有的話切點對齊拍點。
    start_sec：（體操模式選填）第一個動作從第幾秒開始；填了就不偵測起點（搭配 BPM 可完全依拍子算出分段）。
    demo_sets：示範影片裡把整組動作做了幾組；>1 時會切出全部再只取第一組當標準。
    info 內含畫圖用的資料與提示訊息。"""
    demo_sets = max(1, int(demo_sets or 1))
    if demo_sets > 1 and n_moves:
        all_names = (list(names) * demo_sets) if names else None
        seg_all, info = auto_segment(lm_df, n_moves * demo_sets, all_names, mode, bpm, eights_per_move,
                                     beats, start_sec, 1)
        info["notes"].append(f"示範影片有 {demo_sets} 組，已切出全部 {n_moves * demo_sets} 段，"
                             f"只取第 1 組（前 {n_moves} 段）當標準")
        info["all_segments"] = seg_all
        info["active"] = info["active"][:n_moves]
        return seg_all.iloc[:n_moves].reset_index(drop=True), info
    mode = mode or C.SEG_MODE
    if mode == "rhythm" and not n_moves:
        raise ValueError("體操模式需要指定動作數量")
    feat, _ = video_features(lm_df)
    fps = feat.attrs.get("fps", C.ANALYSIS_FPS)
    t = feat["time"].to_numpy(float)
    ang_dev, drop_dev, angle_cols = rest_deviation(feat)
    # 以門檻正規化成單一「離開立正程度」分數：<1 代表接近立正
    score = np.maximum(ang_dev / C.REST_ANGLE_TOL, drop_dev / C.REST_DROP_TOL)
    still = score < 1.0
    notes = []

    # 太短的靜止（例如動作中手剛好經過下方）不算分隔
    min_rest = int(round(C.REST_MIN_SEC * fps))
    for s, e in _runs(still):
        if e - s + 1 < min_rest:
            still[s:e + 1] = False
    segs = _runs(~still)
    # 太短的活動視為晃動雜訊
    min_move = int(round(C.MOVE_MIN_SEC * fps))
    segs = [(s, e) for s, e in segs if e - s + 1 >= min_move]
    if not segs:
        raise ValueError("整支影片都接近立正姿勢，找不到動作。請確認影片開頭是立正、動作幅度夠大")
    n_raw = len(segs)
    prof = _profile_fn(feat, angle_cols, ang_ref=rest_reference(feat, angle_cols))

    def dist(a, b):
        return float(np.linalg.norm(prof(*a) - prof(*b)))

    if mode == "rhythm":
        segs = _rhythm_segments(segs, n_moves, fps, t, score, notes, bpm, eights_per_move, beats, start_sec)
        return _finish(segs, t, feat, names, score, still, notes, n_raw)

    # (1) 細切：一段活動裡如果前後半的「動作樣貌」明顯不同（兩個動作之間沒停頓），
    #     就在差異最大的時間點切開，遞迴處理
    #     只處理明顯比一般段落長的（中位數的 SPLIT_LEN_RATIO 倍以上），避免把單一動作的過程切碎
    split_len = max(2 * min_move, C.SPLIT_LEN_RATIO * np.median([e - s + 1 for s, e in segs]))

    def split(s, e, out):
        if e - s + 1 >= split_len:
            cands = range(s + min_move - 1, e - min_move + 1)
            d = [dist((s, c), (c + 1, e)) for c in cands]
            j = int(np.argmax(d))
            if d[j] >= C.SPLIT_DIST:
                c = cands[j]
                notes.append(f"{t[c]:.1f} 秒附近動作改變但沒有停頓，已自動切開，請確認")
                split(s, c, out); split(c + 1, e, out)
                return
        out.append((s, e))

    pieces = []
    for s, e in segs:
        split(s, e, pieces)
    segs = pieces

    # (2) 合併：相鄰兩段樣貌相近（同一個動作重複做，中間手剛好放下）→ 合併
    #     成本 = 樣貌差距 + MERGE_GAP_WEIGHT × 間隔秒數（停頓越久越不像同一個動作）
    def merge_costs():
        return [dist(segs[i], segs[i + 1]) + C.MERGE_GAP_WEIGHT * (segs[i + 1][0] - segs[i][1]) / fps
                for i in range(len(segs) - 1)]

    n_before = len(segs)
    while len(segs) > 1:
        costs = merge_costs()
        i = int(np.argmin(costs))
        too_many = n_moves and len(segs) > n_moves
        if not too_many and (n_moves or costs[i] >= C.SAME_MOVE_DIST):
            break
        segs[i:i + 2] = [(segs[i][0], segs[i + 1][1])]
    if len(segs) < n_before:
        notes.append(f"把同一動作的重複次數合併：{n_before} 段 → {len(segs)} 段")

    # (3) 還是太少段 → 把最長段在動作樣貌變化最大處硬切
    while n_moves and len(segs) < n_moves:
        i = int(np.argmax([e - s for s, e in segs]))
        s, e = segs[i]
        if e - s + 1 < 2 * min_move:
            notes.append(f"只找到 {len(segs)} 段，無法拆成 {n_moves} 段，請手動調整")
            break
        cands = range(s + min_move - 1, e - min_move + 1)
        c = cands[int(np.argmax([dist((s, c), (c + 1, e)) for c in cands]))]
        segs[i:i + 1] = [(s, c), (c + 1, e)]
        notes.append(f"段數不足，在 {t[c]:.1f} 秒處強制切開，請確認")
    if n_moves and len(segs) != n_moves:
        notes.append(f"預期 {n_moves} 個動作，實際分出 {len(segs)} 段")
    return _finish(segs, t, feat, names, score, still, notes, n_raw)


def _finish(segs, t, feat, names, score, still, notes, n_raw):
    """幀區間 → 分段表（秒），加上每段主要活動關節。"""
    # 前後留一點邊界，但不跨過相鄰段的中點
    pad = C.SEG_PAD_SEC
    rows = []
    for k, (s, e) in enumerate(segs):
        a, b = t[s] - pad, t[e] + pad
        if k > 0:
            a = max(a, (t[segs[k - 1][1]] + t[s]) / 2)
        if k < len(segs) - 1:
            b = min(b, (t[e] + t[segs[k + 1][0]]) / 2)
        a, b = max(a, t[0]), min(b, t[-1])
        name = names[k] if names and k < len(names) and str(names[k]).strip() else f"動作{k + 1}"
        rows.append([k + 1, name, round(float(a), 1), round(float(b), 1)])
    seg_df = pd.DataFrame(rows, columns=SEG_COLUMNS)

    # 每段的主要活動關節（給使用者確認切得對不對）
    active = []
    for _, r in seg_df.iterrows():
        m = (feat["time"] >= r["開始秒"]) & (feat["time"] <= r["結束秒"])
        sub = feat[m]
        act = []
        for c in C.FEATURE_NAMES:
            v = sub[c].to_numpy(float)
            if not np.isfinite(v).any():
                continue
            rng = np.nanpercentile(v, 95) - np.nanpercentile(v, 5)
            if rng >= (C.DROP_MIN_DEMO_RANGE if c == "下蹲深度" else C.ROM_MIN_DEMO_RANGE):
                act.append(c)
        active.append(act)

    info = {"time": t, "score": score, "still": still, "features": feat,
            "active": active, "notes": notes, "n_raw": n_raw}
    return seg_df, info


def auto_phrases(lm_df, beats=None):
    """全自動模式（使用者不用懂拍子、不用知道動作結構）：
    整支示範影片從開始動到停下來，切成一段一段（每段約 2 個八拍）。
    有音樂拍點 → 每段＝AUTO_PHRASE_EIGHTS 個八拍，切點對齊拍點，動作名稱＝「第 1–2 個八拍」；
    沒有音樂   → 每段約 AUTO_PHRASE_SEC 秒，名稱＝「第 1 段」。
    分析時整支影片一起對齊（standard 的 align="global"），不怕舞蹈裡有重複的動作。
    回傳 (分段表, info, 每段八拍數或 None)。"""
    seg1, _ = auto_segment(lm_df, 1, mode="rhythm")     # 只是為了找出「開始動 → 停下來」的範圍
    span = float(seg1["結束秒"].iloc[0] - seg1["開始秒"].iloc[0])
    notes = []
    eights = None
    bt = None
    if beats is not None and len(beats) >= 16:
        bt = np.asarray(beats, float)
        ibi = float(np.median(np.diff(bt)))
        bpm = 60.0 / ibi
        lo, hi = C.AUTO_BPM_RANGE
        if bpm > hi:
            bt = bt[::2]
            notes.append(f"音樂拍子偵測成 {bpm:.0f} BPM（太快，應是兩倍速），已改用 {bpm / 2:.0f} BPM")
        elif bpm < lo:
            bt = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2]))
            notes.append(f"音樂拍子偵測成 {bpm:.0f} BPM（太慢，應是半速），已改用 {bpm * 2:.0f} BPM")
        ibi = float(np.median(np.diff(bt)))
        eights = C.AUTO_PHRASE_EIGHTS
        n = max(1, int(round(span / (eights * 8 * ibi))))
    else:
        n = max(1, int(round(span / C.AUTO_PHRASE_SEC)))
    if eights:
        names = [f"第 {k * eights + 1}–{(k + 1) * eights} 個八拍" for k in range(n)]
    else:
        names = [f"第 {k + 1} 段" for k in range(n)]
    seg, info = auto_segment(lm_df, n, names, mode="rhythm", eights_per_move=eights, beats=bt)
    if eights and not any(x.startswith("依音樂拍點切") for x in info["notes"]):
        # 拍點和動作對不上 → 已經改用等長切，段名改成「第 N 段」比較誠實
        eights = None
        seg["動作名稱"] = [f"第 {k + 1} 段" for k in range(n)]
    info["notes"] = notes + [x for x in info["notes"] if not x.startswith("體操模式")] + [
        f"全自動：整支動作 {span:.0f} 秒，切成 {n} 段" +
        (f"（每段 {eights} 個八拍）" if eights else f"（每段約 {span / n:.1f} 秒）") +
        "，練習影片會整首一起對齊，不需要知道拍子或動作結構"]
    return seg, info, eights


def describe(seg_df, info):
    """分段結果 → 給人看的文字。"""
    lines = []
    for (_, r), act in zip(seg_df.iterrows(), info["active"]):
        lines.append(f"- 動作 {r['動作編號']}「{r['動作名稱']}」{r['開始秒']}–{r['結束秒']} 秒"
                     f"（{r['結束秒'] - r['開始秒']:.1f} 秒），主要活動：{'、'.join(act) or '（幾乎靜止）'}")
    for n in info["notes"]:
        info_only = n.startswith(("全自動", "把同一動作", "體操模式", "依音樂拍點切", "起點用你填的", "示範影片有")) \
            and "請確認" not in n.split("，")[0]
        lines.append(f"- {'ℹ️' if info_only else '⚠️'} {n}")
    return "\n".join(lines)


if __name__ == "__main__":
    from pose_extract import extract_landmarks, load_landmarks
    ap = argparse.ArgumentParser(description="示範影片自動分段")
    ap.add_argument("--video"); ap.add_argument("--landmarks")
    ap.add_argument("--n-moves", type=int, help="動作數量（體操模式必填）")
    ap.add_argument("--mode", choices=["rhythm", "rest"], help="rhythm＝體操連續動作（預設）；rest＝動作間回立正停頓")
    ap.add_argument("--eights", type=float, help="（體操模式選填）每個動作幾個八拍")
    ap.add_argument("--bpm", type=float, help="（體操模式選填）歌曲 BPM")
    ap.add_argument("--no-audio", action="store_true", help="不使用影片音樂偵測拍點")
    ap.add_argument("--start", type=float, help="（體操模式選填）第一個動作從第幾秒開始")
    ap.add_argument("--demo-sets", type=int, default=1, help="示範影片裡做了幾組（只取第一組）")
    ap.add_argument("--mirror", action="store_true", help="示範影片鏡像翻轉")
    ap.add_argument("--out", help="輸出分段表 CSV")
    ap.add_argument("--plot", help="輸出分段圖 PNG")
    a = ap.parse_args()
    lm = load_landmarks(a.landmarks) if a.landmarks else extract_landmarks(a.video)
    if a.mirror:
        from pose_extract import mirror_landmarks
        lm = mirror_landmarks(lm)
    beats = None
    if a.video and not a.no_audio:
        from beats import detect_beats
        res, err = detect_beats(a.video)
        beats = res["beats"] if res else None
        print(f"音樂拍點：{'BPM ≈ %.0f' % res['bpm'] if res else '未使用（' + err + '）'}")
    seg, info = auto_segment(lm, a.n_moves, mode=a.mode, bpm=a.bpm, eights_per_move=a.eights, beats=beats,
                             start_sec=a.start, demo_sets=a.demo_sets)
    print(describe(seg, info))
    if a.out:
        seg.to_csv(a.out, index=False, encoding="utf-8-sig")
        print(f"已存分段表：{a.out}")
    if a.plot:
        import plots
        plots.segmentation_plot(info.get("all_segments", seg), info, path=a.plot)
        print(f"已存分段圖：{a.plot}")
