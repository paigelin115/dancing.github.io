"""
features.py — landmarks → 動作特徵（12 個關節角度 + 軀幹側傾 + 下蹲深度／手腕位置／腳距／雙腕間距 + 左右手指彎曲 + 手勢）
有 3D 世界座標時關節角度用 3D 算（正面拍時朝鏡頭方向的彎曲不會被壓扁）

步驟：
  1. visibility < VISIBILITY_MIN 的 landmark 設為缺值（該幀該關節不納入計算）
  2. 修正畫面長寬比（MediaPipe x 以寬、y 以高正規化，算角度前要換回同一尺度）
  3. 計算肩、肘、髖、膝、手腕、腳踝 12 個 2D 關節角度（角度本身不受人物位置、遠近影響 → 等同座標正規化）
  4. 計算下蹲深度（以軀幹長正規化的骨盆下降量）
  5. 中位數平滑、降採樣到 ANALYSIS_FPS
"""
import numpy as np
import pandas as pd

import config as C


def _xy(df, i, aspect):
    x = df[f"x{i}"].to_numpy(float) * aspect
    y = df[f"y{i}"].to_numpy(float)
    v = df[f"v{i}"].to_numpy(float)
    bad = ~(v >= C.VISIBILITY_MIN)
    x = x.copy(); y = y.copy()
    x[bad] = np.nan; y[bad] = np.nan
    return np.stack([x, y], axis=1)


def joint_angle(a, b, c):
    """以 b 為頂點的夾角（度），a/b/c 形狀 (N, 2)。"""
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _virtual_hips(P, use3d=False):
    """看不到髖部時的替代點：從肩膀沿「垂直於兩肩連線、往下」的方向延伸。
    肩關節角度（髖-肩-肘）就變成「手臂和軀幹方向的夾角」，只拍上半身也能算手臂抬多高。
    3D 時直接往世界座標的「下方」（y 軸）延伸 0.5 公尺。"""
    L, R = P[C.L_SHOULDER], P[C.R_SHOULDER]
    if use3d:
        down = np.array([0.0, 0.5, 0.0])
        return {C.L_HIP: L + down, C.R_HIP: R + down}
    d = L - R
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)          # 兩肩連線轉 90°
    n = np.where(n[:, 1:2] < 0, -n, n)                  # 一律朝畫面下方（影像 y 向下）
    return {C.L_HIP: L + 2 * n, C.R_HIP: R + 2 * n}


def has_3d(lm_df):
    """骨架資料有沒有 3D 世界座標（新版擷取才有），而且設定要用 3D。"""
    return bool(C.ANGLE_3D and "wx11" in lm_df and lm_df["wx11"].notna().any())


def _xyz(df, i):
    """3D 世界座標（公尺）；visibility 太低的點設為缺值。"""
    P = df[[f"wx{i}", f"wy{i}", f"wz{i}"]].to_numpy(float).copy()
    P[~(df[f"v{i}"].to_numpy(float) >= C.VISIBILITY_MIN)] = np.nan
    return P


# 只拍上半身時要留空的特徵：腿、髖，以及要用髖才量得到軀幹長的（手腕高度／外展、雙腕間距）
LOWER_BODY_FEATURES = (
    {"左髖", "右髖", "左膝", "右膝", "左踝", "右踝", "下蹲深度", "軀幹側傾", "髖線傾斜", "腳距", "雙腕間距",
     "左腕高度", "右腕高度", "左腕外展", "右腕外展"}
    | {n for n in C.SEGMENT_ANGLES if any(k in n for k in ("大腿", "小腿", "腳掌"))}
)


def compute_features(lm_df, mode=None):
    """回傳 DataFrame：time + FEATURE_NAMES（缺值為 NaN），以及原始 fps。
    mode："3d"＝用 3D 世界座標算關節角度；"2d"＝用影像座標；None＝有 3D 就用 3D。"""
    # 長寬比逐幀取（示範由好幾個剪好的片段接成時，每段解析度可能不同）
    if "width" in lm_df and "height" in lm_df:
        aspect = lm_df["width"].to_numpy(float) / lm_df["height"].to_numpy(float)
    else:
        aspect = 16 / 9
    P = {i: _xy(lm_df, i, aspect) for i in set(sum(C.FEATURE_LANDMARKS.values(), []))}

    out = pd.DataFrame({"time": lm_df["time"].to_numpy(float)})
    use3d = (mode == "3d") if mode else has_3d(lm_df)
    P2 = P
    if use3d:
        P = {i: _xyz(lm_df, i) for i in P}
    vhip = _virtual_hips(P, use3d)
    upper_only = detection_quality(lm_df).get("只有上半身", False)      # 只拍上半身：髖、腿都不可靠 → 整支影片一律不用
    for name, (a, b, c) in C.ANGLE_DEFS.items():
        pa = P[a]
        if name in ("左肩", "右肩"):            # 只拍上半身（手勢舞）時看不到髖 → 用「軀幹往下的方向」代替
            pa = vhip[a] if upper_only else np.where(np.isnan(pa), vhip[a], pa)
        out[name] = joint_angle(pa, P[b], P[c])

    sh_mid = (P2[C.L_SHOULDER] + P2[C.R_SHOULDER]) / 2      # 下蹲深度：骨盆在畫面上往下多少，用影像座標
    hip_mid = (P2[C.L_HIP] + P2[C.R_HIP]) / 2
    torso = np.linalg.norm(sh_mid - hip_mid, axis=1)
    torso_ref = np.nanmedian(torso) if np.isfinite(torso).any() else np.nan
    if not np.isfinite(torso_ref) or torso_ref <= 0:
        torso_ref = np.nan                           # 整支影片都量不到軀幹 → 比例型特徵全部缺值
    hip_y = hip_mid[:, 1]
    if np.isfinite(hip_y).any():
        stand_y = np.nanpercentile(hip_y, 10)      # 影像 y 向下，站最直時骨盆最高（y 最小）
        out["下蹲深度"] = (hip_y - stand_y) / torso_ref
    else:
        out["下蹲深度"] = np.nan

    # 軀幹側傾：骨盆中點 → 肩中點 的連線偏離垂直線幾度（影像 y 向下，所以用 -dy；正＝往被拍攝者的左邊傾）
    v = sh_mid - hip_mid
    out["軀幹側傾"] = np.degrees(np.arctan2(v[:, 0], -v[:, 1]))

    # 肢段傾角：這一段骨頭和「垂直往下」的夾角（0°＝垂下、90°＝水平、180°＝往上），不受身體傾斜影響
    for name, (a, b) in C.SEGMENT_ANGLES.items():
        v = P2[b] - P2[a]
        norm = np.linalg.norm(v, axis=1)
        out[name] = np.degrees(np.arccos(np.clip(v[:, 1] / np.where(norm > 1e-9, norm, np.nan), -1, 1)))
    # 線傾斜：被拍攝者右側→左側 的連線偏離水平幾度（正＝左邊比較低）；背對鏡頭時左右會反，折回 ±90° 內
    for name, (l, r) in C.LINE_TILTS.items():
        v = P2[l] - P2[r]
        ang = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        out[name] = np.where(ang > 90, ang - 180, np.where(ang < -90, ang + 180, ang))

    # 手腕位置（相對同側肩膀，以軀幹長為單位）；只拍上半身時看不到髖 → 軀幹長量不到 → 這幾個特徵留空、不評分
    #   高度：肩膀 y - 手腕 y（手舉高＝正）；外展：手腕離開身體中線的水平距離（被拍攝者的左手＝畫面右邊）
    for side, sh, wr, sign in (("左", C.L_SHOULDER, C.L_WRIST, 1.0), ("右", C.R_SHOULDER, C.R_WRIST, -1.0)):
        out[f"{side}腕高度"] = (P2[sh][:, 1] - P2[wr][:, 1]) / torso_ref
        out[f"{side}腕外展"] = sign * (P2[wr][:, 0] - P2[sh][:, 0]) / torso_ref
    out["腳距"] = np.abs(P2[C.L_ANKLE][:, 0] - P2[C.R_ANKLE][:, 0]) / torso_ref
    out["雙腕間距"] = np.linalg.norm(P2[C.L_WRIST] - P2[C.R_WRIST], axis=1) / torso_ref

    # 手指：骨架擷取時由 MediaPipe Hands 算好（fingerL/fingerR 欄位）；舊的骨架 CSV 沒有就留空
    for name, col in (("左手指", "fingerL"), ("右手指", "fingerR")):
        out[name] = lm_df[col].to_numpy(float) if col in lm_df else np.nan

    # 手勢：每幀一個文字標籤（雙手愛心優先，其次左右手各自的手勢）
    if "gestL" in lm_df:
        import gestures as G
        gl, gr, g2 = (lm_df.get(c, pd.Series([""] * len(lm_df))).tolist() for c in ("gestL", "gestR", "gest2"))
        s = lambda v: v if isinstance(v, str) else ""
        out["手勢"] = [G.label_of(s(a), s(b), s(c)) for a, b, c in zip(gl, gr, g2)]
    if upper_only:       # 髖在畫面邊緣時 MediaPipe 仍會「猜」位置，部分幀可見度剛好過門檻 → 會混進雜訊。整支一律留空，不評分
        for n in out.columns:
            if n != "time" and n in LOWER_BODY_FEATURES:
                out[n] = np.nan
    out.attrs["angle_mode"] = "3d" if use3d else "2d"

    fps = lm_df.attrs.get("fps") or (1.0 / np.median(np.diff(out["time"])) if len(out) > 1 else 30.0)
    out.attrs["fps"] = fps
    return out


def smooth(feat_df, window=C.SMOOTH_WINDOW):
    out = feat_df.copy()
    if "手勢" in feat_df:
        import gestures as G
        out["手勢"] = G.smooth_labels(feat_df["手勢"].tolist(), window)
    for n in C.FEATURE_NAMES:
        out[n] = feat_df[n].rolling(window, center=True, min_periods=1).median()
    out.attrs.update(feat_df.attrs)
    return out


def resample(feat_df, fps_target=C.ANALYSIS_FPS):
    """依時間降採樣到 fps_target，缺值以線性內插補齊（另回傳缺值遮罩）。"""
    t = feat_df["time"].to_numpy(float)
    if len(t) == 0:
        raise ValueError("影片沒有任何影格")
    # 取樣點固定落在「整個影片時間軸」的 1/fps 倍數上（不是從這段的第一幀算起）：
    # 同一支影片不管有沒有被裁掉開頭，取樣到的時間點都一樣，相同動作才會得到相同的特徵、相同的分數
    half = 0.5 * float(np.median(np.diff(t))) if len(t) > 1 else 0.0      # 邊界差半個影格以內，算同一個取樣點
    k0 = int(np.ceil((t[0] - half) * fps_target - 1e-9))
    t_new = np.arange(k0, int(np.floor((t[-1] + half) * fps_target + 1e-9)) + 1) / fps_target
    if len(t_new) == 0:
        t_new = np.array([t[0]])
    out = pd.DataFrame({"time": t_new})
    missing = pd.DataFrame({"time": t_new})
    for n in C.FEATURE_NAMES:
        y = feat_df[n].to_numpy(float)
        ok = np.isfinite(y)
        miss_new = np.interp(t_new, t, (~ok).astype(float)) > 0.5
        if ok.sum() >= 2:
            out[n] = np.interp(t_new, t[ok], y[ok])
        else:
            out[n] = np.nan
        missing[n] = miss_new
    if "手勢" in feat_df:                         # 手勢是文字：取最接近的那一幀
        j = np.clip(np.searchsorted(t, t_new), 0, len(t) - 1)
        out["手勢"] = [feat_df["手勢"].iloc[k] for k in j]
    out.attrs["fps"] = fps_target
    out.attrs["angle_mode"] = feat_df.attrs.get("angle_mode", "2d")
    return out, missing


def video_features(lm_df, mode=None):
    """landmarks → (特徵, 缺值遮罩)，皆為 ANALYSIS_FPS。mode 見 compute_features。"""
    f = smooth(compute_features(lm_df, mode))
    return resample(f)


def detection_quality(lm_df):
    """回傳偵測率與主要關節平均 visibility，供報告提醒拍攝品質。"""
    det = float(lm_df["detected"].mean()) if len(lm_df) else 0.0
    if det == 0:
        return {"偵測率": det, "平均visibility": 0.0, "只有上半身": False}
    lower = [C.L_HIP, C.R_HIP, C.L_KNEE, C.R_KNEE, C.L_ANKLE, C.R_ANKLE]
    upper = [i for i in C.QUALITY_LANDMARKS if i not in lower]
    v_low = float(np.nanmean(lm_df[[f"v{i}" for i in lower]].to_numpy(float)))
    upper_only = not (v_low >= C.VISIBILITY_MIN)        # 下半身大多看不到 → 手勢舞這類只拍上半身
    idxs = upper if upper_only else C.QUALITY_LANDMARKS
    vis = float(np.nanmean(lm_df[[f"v{i}" for i in idxs]].to_numpy(float)))
    return {"偵測率": det, "平均visibility": vis, "只有上半身": upper_only}
