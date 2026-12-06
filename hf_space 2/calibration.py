"""
calibration.py — 「容許值 tol」：評分、建議、分段的所有門檻都從它推出來

tol = 同一個人把同一個動作重複做，這個特徵自然會差多少（含骨架偵測的抖動）。
  - 角度型特徵：單位是度；比例型特徵：單位是軀幹長。
  - 建立標準時由 estimate() 從「標準影片自己」估出來，存在 standard.json 的 calib 欄位；
    估不出來（影片太短、沒有重複動作）就用 config.DEFAULT_TOL 的預設值。

估法（每個特徵各自估）：
  1. 骨架抖動 σ：看相鄰三幀的二階差分（直線運動的二階差分為 0，剩下的就是抖動），用 MAD 估標準差，
     tol 至少是 NOISE_K × σ。
  2. 重複動作的自然差異：把標準裡的動作兩兩做 DTW，找出「樣子幾乎一樣」的配對（例如國民健康操
     第 1 組和第 2 組的同一個八拍），對齊後算同一特徵的平均差異，取中位數。
  3. tol = max(1, 2)，再限制在預設值的 TOL_MIN_RATIO～TOL_MAX_RATIO 倍之間；
     沒有重複動作可參考時，只准 tol 往上調（示範影片的抖動不能代表真人的自然差異）。
"""
import numpy as np

import config as C


def default_tol(name):
    return C.DEFAULT_TOL.get(name, C.DEFAULT_TOL_ANGLE)


class Knobs:
    """某支標準影片的各項門檻（由 tol 推出）。calib=None → 全部用預設。"""

    def __init__(self, calib=None):
        self.calib = calib or {}
        self._tol = dict(self.calib.get("tol", {}))

    def tol(self, n):
        return float(self._tol.get(n, default_tol(n)))

    def tau(self, n):         # 特徵分的衰減尺度
        return C.TAU_K * self.tol(n)

    def min_rom(self, n):     # 示範活動範圍至少多大才算「有在用這個特徵」
        return C.ACTIVE_K * self.tol(n)

    def fb_diff(self, n):     # 平均差多大才提出建議
        return C.FB_K * self.tol(n)

    def shortfall(self, n):   # 八拍定位：差多少才指出
        return C.SHORT_K * self.tol(n)

    def static_diff(self, n): # 沒在動的特徵（維持姿勢）差多少也要提出
        return C.STATIC_K * self.tol(n)

    def is_active(self, n, rom):
        return rom >= self.min_rom(n)

    @staticmethod
    def digits(n):
        return 2 if C.is_ratio(n) else 1

    @staticmethod
    def unit(n):
        return "個軀幹長" if C.is_ratio(n) else "°"


DEFAULT = Knobs()


def active_features(rom, knobs=None):
    """rom: {特徵: 活動範圍} → 有在動的特徵（依「活動範圍 ÷ 最小活動範圍」由大到小）。"""
    k = knobs or DEFAULT
    act = [n for n, r in rom.items() if k.is_active(n, r)]
    act.sort(key=lambda n: -(rom[n] / k.min_rom(n)))
    return act


# ---------------------------------------------------------------- 估計
def noise_sigma(x):
    """二階差分的 MAD → 白噪音標準差。x：一維序列（可有 NaN）。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return None
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    mad = np.median(np.abs(d2 - np.median(d2)))
    return float(1.4826 * mad / np.sqrt(6.0))


def _repeat_pairs(parts, cols):
    """找出「樣子幾乎一樣」的動作配對。parts: {id: DataFrame}。回傳 [(id_a, id_b, path)]。"""
    from matching import dtw, feature_matrix
    ids = [k for k in parts if len(parts[k]) >= 8]
    if len(ids) < 3:
        return []
    X = {k: feature_matrix(parts[k], cols) for k in ids}
    dist, paths = {}, {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if not (0.6 <= len(X[a]) / len(X[b]) <= 1.67):       # 長度差太多不當作重複
                continue
            d, p = dtw(X[a], X[b])
            dist[(a, b)], paths[(a, b)] = d, p
    if len(dist) < 3:
        return []
    med = float(np.median(list(dist.values())))
    pairs = []
    for a in ids:                                                  # 每個動作只跟「最像它的那個」配對
        cand = [(d, k) for k, d in dist.items() if a in k]
        if not cand:
            continue
        d, key = min(cand)
        if d <= 0.5 * med and key not in [(x, y) for x, y, _ in pairs]:
            pairs.append((key[0], key[1], paths[key]))
    return pairs


def estimate(feat, moves_parts, cols=None):
    """feat：整支標準影片的特徵；moves_parts：{動作id: 該動作的特徵 DataFrame}。
    回傳 calib dict：{"tol": {特徵: tol}, "source": {特徵: 來源}, "repeat_pairs": 幾組重複, "version": 1}"""
    cols = cols or [n for n in C.FEATURE_NAMES if n in feat.columns and feat[n].notna().any()]
    sig = {n: noise_sigma(feat[n].to_numpy(float)) for n in cols}
    pairs = _repeat_pairs(moves_parts, cols)

    rep = {}
    for n in cols:
        diffs = []
        for a, b, path in pairs:
            xa, xb = moves_parts[a][n].to_numpy(float), moves_parts[b][n].to_numpy(float)
            ii = np.array([p[0] for p in path]); jj = np.array([p[1] for p in path])
            rom = max(np.nanpercentile(xa, 95) - np.nanpercentile(xa, 5),
                      np.nanpercentile(xb, 95) - np.nanpercentile(xb, 5)) if np.isfinite(xa).any() and np.isfinite(xb).any() else 0
            if rom < C.ACTIVE_K * default_tol(n):                  # 這個動作沒在用這個特徵，不拿來估
                continue
            diffs.append(float(np.nanmean(np.abs(xa[ii] - xb[jj]))))
        if len(diffs) >= 2:
            rep[n] = float(np.median(diffs))

    tol, source = {}, {}
    for n in cols:
        d0 = default_tol(n)
        cand, src = [], []
        if sig.get(n) is not None:
            cand.append(C.NOISE_K * sig[n]); src.append("骨架抖動")
        if n in rep:
            cand.append(rep[n]); src.append("重複動作差異")
        if not cand:
            tol[n], source[n] = d0, "預設值"
            continue
        v = max(cand)
        src_n = src[int(np.argmax(cand))]
        lo = C.TOL_MIN_RATIO * d0 if n in rep else d0       # 沒有重複動作可參考 → 只准往上調
        hi = C.TOL_MAX_RATIO * d0
        if v < lo:
            v, src_n = lo, ("預設值（沒找到重複動作可參考）" if n not in rep else f"{src_n}（偏小，取下限）")
        elif v > hi:
            v, src_n = hi, f"{src_n}（偏大，取上限）"
        tol[n], source[n] = round(float(v), 4), src_n
    return {"version": 1, "tol": tol, "source": source, "repeat_pairs": len(pairs)}


def describe(calib):
    """給人看的文字（影片庫、README、報告用）。"""
    if not calib:
        return "（這支是舊版建立的標準，沒有校準資訊，使用預設容許值）"
    tol, src = calib.get("tol", {}), calib.get("source", {})
    angles = [n for n in tol if not C.is_ratio(n)]
    ratios = [n for n in tol if C.is_ratio(n)]
    lines = [f"容許值（從這支標準影片自己估的；找到 {calib.get('repeat_pairs', 0)} 組重複動作）"]
    if angles:
        vals = [tol[n] for n in angles]
        lines.append(f"- 角度類：{min(vals):.1f}°～{max(vals):.1f}°（預設 {C.DEFAULT_TOL_ANGLE:g}°）")
    for n in ratios:
        lines.append(f"- {n}：{tol[n]:.2f} 個軀幹長（預設 {default_tol(n):.2f}，{src.get(n, '')}）")
    return "\n".join(lines)
