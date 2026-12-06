"""
matching.py — DTW（動態時間校正）比對

為什麼用 DTW：使用者做得比示範快或慢時，逐幀直接相減會錯位；
DTW 會自動把「同一個動作階段」對齊再比較。

  dtw()              ：兩段序列整段對齊（示範動作 vs 使用者對應片段）
  subsequence_dtw()  ：在使用者整支影片裡，找出最像某個示範動作的片段（自動分段）
  locate_moves()     ：對每個示範動作做 subsequence_dtw，得到使用者影片中各動作的起訖時間 → 也能判斷順序
"""
import numpy as np

import config as C


def feature_matrix(feat_df, cols):
    M = []
    for c in cols:
        v = feat_df[c].to_numpy(float)
        v = v * C.RATIO_SCALE.get(c, C.RATIO_SCALE_DEFAULT) if C.is_ratio(c) else v / 180.0
        M.append(v * C.FINE_SCALE if c in C.FINE_JOINTS else v)
    M = np.stack(M, axis=1) if M else np.zeros((len(feat_df), 0))
    return np.nan_to_num(M, nan=0.0)


def _cost_matrix(X, Y):
    return np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1))


def _accumulate(c, free_start):
    n, m = c.shape
    pen = float(C.DTW_STEP_PENALTY)
    D = np.full((n, m), np.inf)
    B = np.zeros((n, m), dtype=np.int8)  # 0=斜, 1=上(i-1), 2=左(j-1)
    D[0, 0] = c[0, 0]
    if free_start:
        D[0, :] = c[0, :]
    else:
        for j in range(1, m):
            D[0, j] = D[0, j - 1] + c[0, j]; B[0, j] = 2
    for i in range(1, n):
        D[i, 0] = D[i - 1, 0] + c[i, 0]; B[i, 0] = 1
        Di1 = D[i - 1]; ci = c[i]; Di = D[i]; Bi = B[i]
        for j in range(1, m):
            a, b, l = Di1[j - 1], Di1[j] + pen, Di[j - 1] + pen     # 斜著走不罰；停住等待要罰
            if a <= b and a <= l:
                Di[j] = a + ci[j]
            elif b <= l:
                Di[j] = b + ci[j]; Bi[j] = 1
            else:
                Di[j] = l + ci[j]; Bi[j] = 2
    return D, B


def _backtrack(B, i, j, stop_at_row0):
    path = [(i, j)]
    while i > 0 or (j > 0 and not stop_at_row0):
        if i == 0 and stop_at_row0:
            break
        s = B[i, j]
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        elif s == 0:
            i -= 1; j -= 1
        elif s == 1:
            i -= 1
        else:
            j -= 1
        path.append((i, j))
    return path[::-1]


def dtw(X, Y):
    """整段 DTW。回傳 (平均每步距離, path[(i,j),...])。"""
    c = _cost_matrix(X, Y)
    D, B = _accumulate(c, free_start=False)
    path = _backtrack(B, len(X) - 1, len(Y) - 1, stop_at_row0=False)
    return D[-1, -1] / len(path), path


def subsequence_dtw(X, Y, blocked=None):
    """在長序列 Y 中找最像 X 的片段。blocked：Y 中不可使用的幀（布林陣列）。
    回傳 (平均每步距離, 起點 j, 終點 j, path)。"""
    c = _cost_matrix(X, Y)
    if blocked is not None and blocked.any():
        c[:, blocked] += 10.0
    D, B = _accumulate(c, free_start=True)
    # 以「路徑長度」正規化後找最佳終點
    n = len(X)
    best = (np.inf, None, None)
    # 為了效率：先用 D[-1]/估計長度 粗選前幾個候選，再精算路徑
    cand = np.argsort(D[-1] / n)[:15]
    for j_end in cand:
        if not np.isfinite(D[-1, j_end]):
            continue
        path = _backtrack(B, n - 1, j_end, stop_at_row0=True)
        score = D[-1, j_end] / len(path)
        if score < best[0]:
            best = (score, j_end, path)
    score, j_end, path = best
    return score, path[0][1], j_end, path


def locate_moves(templates, Y):
    """templates: {move_id: X矩陣}；Y：使用者整支影片特徵矩陣。
    回傳 {move_id: dict(start, end, cost, path)}，重疊太多時重新搜尋較差者。"""
    m = len(Y)
    found = {k: dict(zip(("cost", "start", "end", "path"), subsequence_dtw(X, Y)))
             for k, X in templates.items()}
    accepted = {}
    blocked = np.zeros(m, dtype=bool)
    for _ in range(len(templates) * 2):
        pending = [k for k in templates if k not in accepted]
        if not pending:
            break
        k = min(pending, key=lambda q: found[q]["cost"])
        r = found[k]
        seg = np.zeros(m, dtype=bool); seg[r["start"]:r["end"] + 1] = True
        overlap = (seg & blocked).sum() / max(seg.sum(), 1)
        if overlap > C.SEGMENT_OVERLAP_MAX:
            found[k] = dict(zip(("cost", "start", "end", "path"),
                                subsequence_dtw(templates[k], Y, blocked)))
            found[k]["research"] = True
            r = found[k]
            seg = np.zeros(m, dtype=bool); seg[r["start"]:r["end"] + 1] = True
        accepted[k] = r
        blocked |= seg
    return accepted


def order_score(expected, detected):
    """順序分數 = 出現在正確位置的動作比例（0~1），以及順序錯誤（位置不對）的動作清單。"""
    wrong = [k for i, k in enumerate(expected) if i >= len(detected) or detected[i] != k]
    return 1.0 - len(wrong) / max(len(expected), 1), wrong
