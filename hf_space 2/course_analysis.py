"""
course_analysis.py — 課堂 W1–W6、Case 7 的分析內容，套用在「示範 vs 你」的同一個關節上。

沿用課堂的部分（方法與公式照課堂教材，程式為了接上本系統重寫過）：
  W1  影片資訊            read_video_info：寬、高、fps、總幀數、長度
  W3  關鍵點長表 CSV      keypoints_long：frame_index, timestamp_sec, person_id, landmark_id, landmark_name,
                          x, y, z, score, visibility, model, frame_width, frame_height, x_px, y_px
  W4  角度時間序列＋狀態   angle_table：每幀一個角度，可見度不足的幀 status 記為 low_visibility（不捏造 0 度）
  W6  動作特徵            feature_stats：Mean、Std(ddof=0)、Min、Max、ROM、CV；角速度 = 相鄰角度差 ÷ 實際秒數差
                          （有正負號；缺失或跳號的相鄰配對不計算）
  W5  RTMPose 比較        rtm_compare：課堂用 YOLOX 找人＋RTMPose-s 估 17 個關鍵點（COCO 編號、score）；
                          這裡把它和 MediaPipe 的同一個人逐部位、逐角度對照（score vs visibility、位置差、角度差）
  Case7 小波時頻圖        morlet_cwt／frequency_grid：複數 Morlet（omega0=6，Torrence & Compo 1998），
                          取係數絕對值；邊界影響區用灰色遮住

本系統自己加的：把「示範」和「你」的同一個關節放在同一張圖／同一張表比較，並用對齊後的角度差（MAE）補充。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

import config as C

# W5：COCO 17 點 → MediaPipe 33 點的對應編號
COCO_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
              "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
              "right_knee", "left_ankle", "right_ankle"]
COCO_CN = ["鼻子", "左眼", "右眼", "左耳", "右耳", "左肩", "右肩", "左肘", "右肘", "左腕", "右腕", "左髖", "右髖",
           "左膝", "右膝", "左踝", "右踝"]
COCO_TO_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO_ANGLES = {"左肘": (5, 7, 9), "右肘": (6, 8, 10), "左肩": (11, 5, 7), "右肩": (12, 6, 8),
               "左髖": (5, 11, 13), "右髖": (6, 12, 14), "左膝": (11, 13, 15), "右膝": (12, 14, 16)}

MP_NAMES = ["nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
            "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
            "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
            "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel",
            "left_foot_index", "right_foot_index"]
MIN_FRAMES = 32                      # Case7：至少 32 幀才畫時頻圖
DEMO_COLOR, USER_COLOR = "#534AB7", "#D85A30"


def _font():
    for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC", "Heiti TC", "Arial Unicode MS"):
        try:
            from matplotlib import font_manager as fm
            fm.findfont(f, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [f] + plt.rcParams["font.sans-serif"]
            break
        except Exception:  # noqa: BLE001
            continue
    plt.rcParams["axes.unicode_minus"] = False


_font()


# ---------------- W1 ----------------
def read_video_info(lm, label):
    """W1：寬、高、fps、總幀數、長度（從骨架資料的時間軸推出，和影片一致）。"""
    t = lm["time"].to_numpy(float)
    fps = 1.0 / np.median(np.diff(t)) if len(t) > 1 else float("nan")
    return {"影片": label, "寬(px)": int(lm["width"].iloc[0]) if "width" in lm else "", "高(px)": int(lm["height"].iloc[0]) if "height" in lm else "",
            "fps": round(float(fps), 2), "總幀數": int(len(lm)), "長度(秒)": round(float(t[-1] - t[0] + 1 / fps), 2) if len(t) > 1 else 0.0,
            "偵測率": f"{float(lm['detected'].mean()):.0%}" if "detected" in lm else ""}


# ---------------- W3 ----------------
def keypoints_long(lm, person_id=0, model="MediaPipe"):
    """W3：每列＝某一幀的某一個關鍵點（15 欄，格式同課堂）。"""
    n = len(lm)
    rows = []
    w = lm["width"].to_numpy(float) if "width" in lm else np.full(n, np.nan)
    h = lm["height"].to_numpy(float) if "height" in lm else np.full(n, np.nan)
    for i, name in enumerate(MP_NAMES):
        x, y = lm[f"x{i}"].to_numpy(float), lm[f"y{i}"].to_numpy(float)
        v = lm[f"v{i}"].to_numpy(float)
        rows.append(pd.DataFrame({
            "frame_index": np.arange(n), "timestamp_sec": lm["time"].to_numpy(float), "person_id": person_id,
            "landmark_id": i, "landmark_name": name, "x": x, "y": y, "z": lm[f"z{i}"].to_numpy(float),
            "score": v, "visibility": v, "model": model, "frame_width": w, "frame_height": h,
            "x_px": x * w, "y_px": y * h}))
    out = pd.concat(rows, ignore_index=True).sort_values(["frame_index", "landmark_id"]).reset_index(drop=True)
    return out[out["x"].notna()]


# ---------------- W4 ----------------
def angle_table(feat, joint, person_id=0, model="MediaPipe", t0=None):
    """W4：逐幀角度＋狀態。角度算不出來（可見度不足）→ 角度留空、status=low_visibility。"""
    a = feat[joint].to_numpy(float)
    t = feat["time"].to_numpy(float)
    t0 = t[0] if t0 is None else t0
    return pd.DataFrame({"frame_index": np.arange(len(t)), "timestamp_sec": np.round(t - t0, 4), "person_id": person_id,
                         "model": model, f"{joint}_angle_deg": np.where(np.isfinite(a), a, np.nan),
                         "status": np.where(np.isfinite(a), "ok", "low_visibility")})


# ---------------- W6 ----------------
def angular_velocity(t, a):
    """相鄰兩幀都有效才算：(目前角度 − 前一角度) ÷ 實際秒數差，有正負號。回傳 (時間, 角速度)，其餘為 NaN。"""
    v = np.full(len(a), np.nan)
    dt = np.diff(t)
    ok = np.isfinite(a[1:]) & np.isfinite(a[:-1]) & (dt > 0)
    v[1:][ok] = (a[1:][ok] - a[:-1][ok]) / dt[ok]
    return v


def feature_stats(t, a):
    """W6：Mean、Std(ddof=0)、Min、Max、ROM、CV、平均／最大絕對角速度。"""
    valid = a[np.isfinite(a)]
    if len(valid) == 0:
        return {}
    mean = float(np.mean(valid))
    v = angular_velocity(t, a)
    vv = np.abs(v[np.isfinite(v)])
    return {"有效幀數": int(len(valid)), "Mean(deg)": mean, "Std(deg)": float(np.std(valid, ddof=0)),
            "Min(deg)": float(np.min(valid)), "Max(deg)": float(np.max(valid)),
            "ROM(deg)": float(np.max(valid) - np.min(valid)),
            "CV(%)": float(np.std(valid, ddof=0) / abs(mean) * 100) if abs(mean) > 1e-9 else float("nan"),
            "平均|角速度|(deg/s)": float(np.mean(vv)) if len(vv) else float("nan"),
            "最大|角速度|(deg/s)": float(np.max(vv)) if len(vv) else float("nan")}


# ---------------- Case 7 ----------------
def longest_run(a):
    """最長的連續有效區段 (起, 迄)，至少 MIN_FRAMES 幀，否則回傳 None。"""
    ok = np.isfinite(a)
    best, start = (0, 0), None
    for i, f in enumerate(np.r_[ok, False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best if best[1] - best[0] >= MIN_FRAMES else None


def frequency_grid(size, dt):
    low = max(0.5, 2 / ((size - 1) * dt))
    high = min(6.0, 0.25 / dt)
    if low >= high:
        raise ValueError("區段太短，畫不出時頻圖")
    return np.linspace(low, high, 65)


def morlet_cwt(angles, dt, frequencies):
    signal = np.asarray(angles, dtype=float)
    signal = signal - np.mean(signal)
    omega0 = 6.0
    fourier_factor = 4 * np.pi / (omega0 + np.sqrt(2 + omega0 ** 2))
    scale = 1 / (frequencies * fourier_factor * dt)
    rows = []
    for s in scale:
        radius = int(np.ceil(5 * s))
        u = np.arange(-radius, radius + 1) / s
        kernel = np.pi ** (-0.25) * np.exp(1j * omega0 * u - 0.5 * u ** 2) / np.sqrt(s)
        conv = np.convolve(signal, kernel, mode="full")
        rows.append(conv[radius:radius + len(signal)])
    dist = np.minimum(np.arange(len(signal)), np.arange(len(signal))[::-1])
    return np.asarray(rows), dist[None, :] < np.sqrt(2) * scale[:, None]


def wavelet_of(t, a):
    """取最長連續有效區段做小波；回傳 dict 或 None（資料不足）。"""
    run = longest_run(a)
    if run is None:
        return None
    s, e = run
    tt, aa = t[s:e], a[s:e]
    dt = float(np.median(np.diff(tt)))
    if not np.allclose(np.diff(tt), dt, rtol=0.05, atol=1e-6):
        return None
    freqs = frequency_grid(len(aa), dt)
    coef, edge = morlet_cwt(aa, dt, freqs)
    mag = np.abs(coef)
    mask = np.ma.array(mag, mask=edge)
    prof = np.ma.mean(mask, axis=1)                    # 每個頻率的平均強度 → 主要頻率
    dom = float(freqs[int(np.argmax(prof.filled(0)))]) if np.ma.count(prof) else float("nan")
    return {"t": tt - t[0], "freqs": freqs, "mag": mag, "edge": edge, "dominant_hz": dom, "segment": (float(tt[0] - t[0]), float(tt[-1] - t[0]))}


# ---------------- 圖 ----------------
def plot_angles(joint, demo, user):
    """W4：示範與你的角度時間序列（兩條線疊在一起；時間從各自這段的開頭算起）。"""
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    for lab, (t, a), col, ls in (("示範", demo, DEMO_COLOR, "-"), ("你", user, USER_COLOR, "--")):
        ax.plot(t - t[0], a, label=lab, color=col, ls=ls, lw=1.8)
    ax.set(title=f"{joint}角度時間序列", xlabel="時間 (秒)", ylabel="角度 (度)")
    ax.grid(alpha=0.25); ax.legend()
    return fig


def plot_features(joint, demo, user):
    """W6：上圖角度（虛線＝平均），下圖有正負號的角速度。"""
    fig, (top, bot) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    for lab, (t, a), col in (("示範", demo, DEMO_COLOR), ("你", user, USER_COLOR)):
        tr = t - t[0]
        top.plot(tr, a, color=col, label=lab, lw=1.6)
        if np.isfinite(a).any():
            top.axhline(np.nanmean(a), color=col, ls="--", lw=1, alpha=0.7)
        bot.plot(tr, angular_velocity(t, a), color=col, lw=1.2, label=lab)
    bot.axhline(0, color="gray", lw=0.8)
    top.set(title=f"{joint}角度（虛線＝平均）", ylabel="角度 (度)"); top.grid(alpha=0.25); top.legend()
    bot.set(title="角速度（正＝角度變大，負＝角度變小）", xlabel="時間 (秒)", ylabel="度/秒"); bot.grid(alpha=0.25)
    return fig


def plot_wavelet(joint, w_demo, w_user):
    """Case7：示範（上）與你（下）的小波時頻圖，共用頻率軸與色階；灰色＝邊界影響區。"""
    layers = [(n, w) for n, w in (("示範", w_demo), ("你", w_user)) if w is not None]
    if not layers:
        return None
    vmax = max(float(np.ma.array(w["mag"], mask=w["edge"]).max()) for _, w in layers) or 1.0
    fig, axes = plt.subplots(len(layers), 1, figsize=(9, 3.3 * len(layers) + 0.4), layout="constrained",
                             sharey=True, squeeze=False)
    cmap = plt.get_cmap("magma").with_extremes(bad="#d9d9d9")
    mesh = None
    for ax, (name, w) in zip(axes[:, 0], layers):
        mesh = ax.pcolormesh(w["t"], w["freqs"], np.ma.array(w["mag"], mask=w["edge"]), cmap=cmap, shading="auto", vmin=0, vmax=vmax)
        ax.set(title=f"{name}：{joint}角度的小波時頻圖", ylabel="頻率 (Hz)", xlabel="時間 (秒)")
    fig.colorbar(mesh, ax=list(axes[:, 0]), label="係數強度")
    return fig


# ---------------- W5 ----------------
def rtm_arrays(rtm_long, n_frames=None):
    """W5 長表 → (x_px[T,17], y_px[T,17], score[T,17], 時間[T])。"""
    d = rtm_long
    T = int(d["frame_index"].max()) + 1 if n_frames is None else n_frames
    X, Y, S = (np.full((T, 17), np.nan) for _ in range(3))
    tt = np.full(T, np.nan)
    f = d["frame_index"].to_numpy(int)
    k = d["landmark_id"].to_numpy(int)
    ok = f < T
    X[f[ok], k[ok]] = d["x_px"].to_numpy(float)[ok]
    Y[f[ok], k[ok]] = d["y_px"].to_numpy(float)[ok]
    S[f[ok], k[ok]] = d["score"].to_numpy(float)[ok]
    tt[f[ok]] = d["timestamp_sec"].to_numpy(float)[ok]
    return X, Y, S, tt


def _ang(a, b, c):
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def rtm_compare(rtm_long, lm, t0=None, t1=None, vis_min=0.5):
    """W5：同一個人，RTMPose（課堂）和 MediaPipe（本系統）逐部位、逐角度對照。只比 t0–t1 這段（分析用到的範圍）。
    回傳 dict(parts=DataFrame, angles=DataFrame, series={關節: (時間, RTM角度, MP角度)})；資料不足回傳 None。"""
    if rtm_long is None or len(rtm_long) == 0 or lm is None:
        return None
    Xf, Yf, Sf, _ = rtm_arrays(rtm_long)
    fr = lm["frame"].to_numpy(int) if "frame" in lm else np.arange(len(lm))
    fr = np.clip(fr, 0, len(Xf) - 1)
    X, Y, S = Xf[fr], Yf[fr], Sf[fr]                     # 對到同一幀（分析時可能裁掉了開頭結尾）
    n = len(lm)
    t = lm["time"].to_numpy(float)[:n]
    sel = np.ones(n, bool)
    if t0 is not None:
        sel &= t >= t0 - 1e-6
    if t1 is not None:
        sel &= t <= t1 + 1e-6
    if sel.sum() < 5:
        return None
    w = lm["width"].to_numpy(float)[:n, None]
    h = lm["height"].to_numpy(float)[:n, None]
    mx = np.stack([lm[f"x{i}"].to_numpy(float)[:n] for i in COCO_TO_MP], axis=1) * w
    my = np.stack([lm[f"y{i}"].to_numpy(float)[:n] for i in COCO_TO_MP], axis=1) * h
    mv = np.stack([lm[f"v{i}"].to_numpy(float)[:n] for i in COCO_TO_MP], axis=1)
    X, Y, S = X[:n], Y[:n], S[:n]
    P_r, P_m = np.stack([X, Y], -1), np.stack([mx, my], -1)
    torso = np.nanmedian(np.linalg.norm((P_r[:, 5] + P_r[:, 6]) / 2 - (P_r[:, 11] + P_r[:, 12]) / 2, axis=1)[sel])
    rows = []
    for k in range(17):
        both = sel & (S[:, k] >= vis_min) & (mv[:, k] >= vis_min) & np.isfinite(P_r[:, k, 0]) & np.isfinite(P_m[:, k, 0])
        d = np.linalg.norm(P_r[both, k] - P_m[both, k], axis=1)
        rows.append({"部位": COCO_CN[k], "RTMPose 平均 score": np.nanmean(S[sel, k]),
                     "MediaPipe 平均 visibility": np.nanmean(mv[sel, k]),
                     "兩者都看得到的幀數": int(both.sum()),
                     "平均位置差(px)": float(np.mean(d)) if len(d) else np.nan,
                     "位置差(% 軀幹長)": float(np.mean(d) / torso * 100) if len(d) and torso > 0 else np.nan})
    parts = pd.DataFrame(rows).round(2)
    arows, series = [], {}
    for name, (a, b, c) in COCO_ANGLES.items():
        okr = (S[:, [a, b, c]] >= vis_min).all(1) & np.isfinite(P_r[:, [a, b, c], 0]).all(1)
        okm = (mv[:, [a, b, c]] >= vis_min).all(1) & np.isfinite(P_m[:, [a, b, c], 0]).all(1)
        ar = np.where(okr, _ang(P_r[:, a], P_r[:, b], P_r[:, c]), np.nan)
        am = np.where(okm, _ang(P_m[:, a], P_m[:, b], P_m[:, c]), np.nan)
        both = sel & np.isfinite(ar) & np.isfinite(am)
        if both.sum() >= 3:
            diff = ar[both] - am[both]
            corr = float(np.corrcoef(ar[both], am[both])[0, 1]) if both.sum() > 3 and np.std(ar[both]) > 0 and np.std(am[both]) > 0 else np.nan
            arows.append({"關節": name, "比較幀數": int(both.sum()), "平均角度差 MAE(°)": float(np.mean(np.abs(diff))),
                          "平均偏差 RTM−MP(°)": float(np.mean(diff)), "相關係數": corr})
        else:
            arows.append({"關節": name, "比較幀數": int(both.sum()), "平均角度差 MAE(°)": np.nan,
                          "平均偏差 RTM−MP(°)": np.nan, "相關係數": np.nan})
        series[name] = (t[sel], ar[sel], am[sel])
    return {"parts": parts, "angles": pd.DataFrame(arows).round(2), "series": series}


def plot_rtm(cmp_, joint=None, label="你的影片"):
    """W5 圖：上＝每個部位 RTMPose score 與 MediaPipe visibility；下＝選的關節兩種模型算出的角度曲線。"""
    parts = cmp_["parts"]
    has_ang = joint in cmp_["series"]
    fig, axes = plt.subplots(2 if has_ang else 1, 1, figsize=(9, 7 if has_ang else 3.8), layout="constrained", squeeze=False)
    ax = axes[0, 0]
    x = np.arange(len(parts))
    ax.bar(x - 0.2, parts["RTMPose 平均 score"], 0.4, label="RTMPose score", color="#1D9E75")
    ax.bar(x + 0.2, parts["MediaPipe 平均 visibility"], 0.4, label="MediaPipe visibility", color=USER_COLOR)
    ax.set_xticks(x, parts["部位"], rotation=45)
    ax.set(title=f"{label}：每個部位的信心分數", ylim=(0, 1.05)); ax.legend(ncol=2); ax.grid(alpha=0.25, axis="y")
    if has_ang:
        t, ar, am = cmp_["series"][joint]
        ax2 = axes[1, 0]
        ax2.plot(t - t[0], am, color=USER_COLOR, label="MediaPipe", lw=1.6)
        ax2.plot(t - t[0], ar, color="#1D9E75", ls="--", label="RTMPose", lw=1.6)
        ax2.set(title=f"{joint}：兩個模型算出的角度", xlabel="時間 (秒)", ylabel="角度 (度)"); ax2.grid(alpha=0.25); ax2.legend()
    return fig


# ---------------- 全部關節總表、關鍵點品質 ----------------
def all_joint_table(data):
    """W6 套用在全部關節：示範 vs 你的 ROM、Std、平均角速度，以及對齊後角度差 MAE。"""
    df, uf = data["demo_feat"], data["user_feat"]
    td, tu = df["time"].to_numpy(float), uf["time"].to_numpy(float)
    rows = []
    for j in C.ANGLE_NAMES + C.EXTRA_ANGLE_FEATURES:
        sd, su = feature_stats(td, df[j].to_numpy(float)), feature_stats(tu, uf[j].to_numpy(float))
        if not sd and not su:
            continue
        g = lambda d, k: d.get(k, np.nan) if d else np.nan
        rows.append({"關節": j, "ROM 示範": g(sd, "ROM(deg)"), "ROM 你": g(su, "ROM(deg)"),
                     "Std 示範": g(sd, "Std(deg)"), "Std 你": g(su, "Std(deg)"),
                     "平均角速度 示範": g(sd, "平均|角速度|(deg/s)"), "平均角速度 你": g(su, "平均|角速度|(deg/s)"),
                     "對齊後 MAE(°)": data.get("mae", {}).get(j, np.nan)})
    return pd.DataFrame(rows).round(1)


KEY_JOINTS = [(0, "鼻子"), (11, "左肩"), (12, "右肩"), (13, "左肘"), (14, "右肘"), (15, "左腕"), (16, "右腕"),
              (23, "左髖"), (24, "右髖"), (25, "左膝"), (26, "右膝"), (27, "左踝"), (28, "右踝")]


def keypoint_quality(lm_d, lm_u, t_d=None, t_u=None):
    """W2／W3：每個主要關節點的偵測品質（平均 visibility、visibility≥0.5 的幀比例）。"""
    def part(lm, rng):
        if lm is None:
            return {}
        t = lm["time"].to_numpy(float)
        m = np.ones(len(lm), bool)
        if rng:
            m = (t >= rng[0] - 1e-6) & (t <= rng[1] + 1e-6)
        return {i: lm[f"v{i}"].to_numpy(float)[m] for i, _ in KEY_JOINTS}
    d, u = part(lm_d, t_d), part(lm_u, t_u)
    rows = []
    for i, n in KEY_JOINTS:
        r = {"關節點": f"{n}（{i}）"}
        for lab, src in (("示範", d), ("你", u)):
            v = src.get(i)
            r[f"{lab} 平均 visibility"] = float(np.nanmean(v)) if v is not None and len(v) else np.nan
            r[f"{lab} 看得清楚的比例"] = float(np.mean(v >= 0.5)) if v is not None and len(v) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    for c in out.columns[1:]:
        out[c] = out[c].round(2)
    return out


# ---------------- 33 個關鍵點、手指與手勢 ----------------
MP_CN = ["鼻子", "左眼內角", "左眼", "左眼外角", "右眼內角", "右眼", "右眼外角", "左耳", "右耳", "嘴角（左）", "嘴角（右）",
         "左肩", "右肩", "左肘", "右肘", "左腕", "右腕", "左小指根", "右小指根", "左食指根", "右食指根", "左拇指", "右拇指",
         "左髖", "右髖", "左膝", "右膝", "左踝", "右踝", "左腳跟", "右腳跟", "左腳尖", "右腳尖"]


def _region(i):
    return "臉" if i <= 10 else "手臂" if i <= 14 else "手掌" if i <= 22 else "軀幹與腿" if i <= 28 else "腳掌"


REGION_COLORS = {"臉": "#8E8E93", "手臂": "#534AB7", "手掌": "#D85A30", "軀幹與腿": "#1D9E75", "腳掌": "#BA7517"}


def _path_of(data):
    """把你的動作對齊到示範（DTW，用全部角度特徵）；結果存回 data，不用重算。"""
    if "_path" in data:
        return data["_path"]
    import matching
    df, uf = data["demo_feat"], data["user_feat"]
    cols = [c for c in C.FEATURE_NAMES if c in df and c in uf and np.isfinite(df[c].to_numpy(float)).any()
            and np.isfinite(uf[c].to_numpy(float)).any()]
    X, Y = matching.feature_matrix(df, cols), matching.feature_matrix(uf, cols)
    if len(X) < 3 or len(Y) < 3 or not cols:
        data["_path"] = None
        return None
    _, path = matching.dtw(X, Y)
    data["_path"] = (df["time"].to_numpy(float), uf["time"].to_numpy(float), np.array(path))
    return data["_path"]


def _rows_at(lm, times):
    t = lm["time"].to_numpy(float)
    k = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    k = np.where(np.abs(t[k - 1] - times) <= np.abs(t[k] - times), k - 1, k)
    return k


def _norm_pose(lm, rows):
    """取出指定幀的 33 點，轉成「以髖中點為原點、以軀幹長為單位」的座標。回傳 (N,33,2)、(N,33) 可見度。"""
    asp = float(lm["width"].iloc[0]) / float(lm["height"].iloc[0]) if "width" in lm and float(lm["height"].iloc[0]) else 1.0
    xs = np.stack([lm[f"x{i}"].to_numpy(float)[rows] * asp for i in range(33)], axis=1)
    ys = np.stack([lm[f"y{i}"].to_numpy(float)[rows] for i in range(33)], axis=1)
    vs = np.stack([lm[f"v{i}"].to_numpy(float)[rows] for i in range(33)], axis=1)
    P = np.stack([xs, ys], axis=2)
    ok = lambda ids: np.all(vs[:, ids] >= 0.5, axis=1)
    hip = np.where(ok([23, 24])[:, None], (P[:, 23] + P[:, 24]) / 2, np.nan)
    sho = np.where(ok([11, 12])[:, None], (P[:, 11] + P[:, 12]) / 2, np.nan)
    torso = np.linalg.norm(sho - hip, axis=1)
    sw = np.linalg.norm(P[:, 11] - P[:, 12], axis=1)
    torso = np.where(np.isfinite(torso), torso, np.where(ok([11, 12]), 1.3 * sw, np.nan))   # 只拍上半身：用肩寬估
    cen = np.where(np.isfinite(hip), hip, sho)
    Q = (P - cen[:, None, :]) / torso[:, None, None]
    Q[vs < 0.5] = np.nan
    return Q, vs


def pose33_compare(data):
    """33 個關鍵點，逐點比「對齊後的位置差異」（單位：軀幹長）與看得清楚的比例。"""
    dl, ul = data.get("demo_lm"), data.get("user_lm_cmp", data.get("user_lm"))
    p = _path_of(data)
    if dl is None or ul is None or p is None:
        return None
    td, tu, path = p
    rd, ru = _rows_at(dl, td[path[:, 0]]), _rows_at(ul, tu[path[:, 1]])
    Qd, vd = _norm_pose(dl, rd)
    Qu, vu = _norm_pose(ul, ru)
    diff = np.linalg.norm(Qd - Qu, axis=2)                  # (N,33)
    rows = []
    for i in range(33):
        d = diff[:, i]
        m = float(np.nanmean(d)) if np.isfinite(d).any() else np.nan
        rows.append({"編號": i, "關鍵點": MP_CN[i], "部位": _region(i),
                     "示範 看得清楚": float(np.mean(vd[:, i] >= 0.5)), "你 看得清楚": float(np.mean(vu[:, i] >= 0.5)),
                     "位置差異（軀幹長）": m,
                     "評語": "—" if not np.isfinite(m) else "很接近" if m <= 0.12 else "有一點差" if m <= 0.25 else "差很多"})
    tab = pd.DataFrame(rows)
    mean_pose = np.nanmean(Qd, axis=0) if np.isfinite(Qd).any() else np.full((33, 2), np.nan)
    return {"table": tab, "mean_pose": mean_pose}


def plot_pose33(cmp_):
    import pose_extract as PE
    tab, mp = cmp_["table"], cmp_["mean_pose"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.25]})
    v = tab["位置差異（軀幹長）"].to_numpy(float)
    vmax = max(0.3, np.nanmax(v)) if np.isfinite(v).any() else 0.3
    for a, b in PE.CONNECTIONS:
        if np.all(np.isfinite(mp[[a, b]])):
            a1.plot(mp[[a, b], 0], -mp[[a, b], 1], color="#cccccc", lw=1.5, zorder=1)
    ok = np.isfinite(mp[:, 0]) & np.isfinite(v)
    sc = a1.scatter(mp[ok, 0], -mp[ok, 1], c=v[ok], cmap="YlOrRd", vmin=0, vmax=vmax, s=70, edgecolor="#444", zorder=2)
    a1.set_aspect("equal"); a1.axis("off")
    a1.set_title("哪裡和示範差最多（越紅差越多）", fontproperties=_font())
    fig.colorbar(sc, ax=a1, fraction=0.04, label="位置差異（軀幹長）")
    order = np.argsort(np.where(np.isfinite(v), v, -1))
    a2.barh([f"{tab['關鍵點'][i]}" for i in order], [0 if not np.isfinite(v[i]) else v[i] for i in order],
            color=[REGION_COLORS[tab["部位"][i]] for i in order])
    for lab in a2.get_yticklabels():
        lab.set_fontproperties(_font()); lab.set_fontsize(8)
    a2.set_xlabel("對齊後位置差異（軀幹長）", fontproperties=_font())
    a2.set_title("33 個關鍵點逐點比較", fontproperties=_font())
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=c, label=k) for k, c in REGION_COLORS.items()], prop=_font(), loc="lower right")
    fig.tight_layout()
    return fig


GEST_COLORS = {"": "#3a3a52", "其他": "#8E8E93", "握拳": "#D85A30", "張開": "#1D9E75", "讚": "#534AB7", "比耶": "#BA7517",
               "比一": "#378ADD", "OK": "#D4537E", "比心": "#E24B4A", "雙手愛心": "#E24B4A"}


def _labels(lm, col, rng):
    if lm is None or col not in lm:
        return np.array([], dtype=object), np.array([])
    t = lm["time"].to_numpy(float)
    m = np.ones(len(t), bool) if not rng else (t >= rng[0] - 1e-6) & (t <= rng[1] + 1e-6)
    lab = lm[col].fillna("").astype(str).replace("nan", "").to_numpy(object)
    return lab[m], t[m]


def hands_summary(data):
    """手指與手勢：偵測概況、手勢占比、對齊後手勢吻合率、手指彎曲曲線。回傳 dict 或 None。"""
    dl, ul = data.get("demo_lm"), data.get("user_lm_cmp", data.get("user_lm"))
    if dl is None or ul is None:
        return None
    r = data.get("ranges", {})
    rows, gest_rows = [], []
    for hand, fcol, gcol in (("左手", "fingerL", "gestL"), ("右手", "fingerR", "gestR")):
        row = {"手": hand}
        for lab, lm, rng in (("示範", dl, r.get("demo")), ("你", ul, r.get("user"))):
            f, _ = _labels(lm, fcol, rng)
            fv = pd.to_numeric(pd.Series(f), errors="coerce").to_numpy(float) if len(f) else np.array([])
            row[f"{lab} 偵測到手指的比例"] = float(np.mean(np.isfinite(fv))) if len(fv) else np.nan
            row[f"{lab} 平均手指彎曲角(°)"] = float(np.nanmean(fv)) if np.isfinite(fv).any() else np.nan
        rows.append(row)
        gd, _ = _labels(dl, gcol, r.get("demo"))
        gu, _ = _labels(ul, gcol, r.get("user"))
        names = [g for g in dict.fromkeys(list(gd) + list(gu)) if g]
        for g in names:
            gest_rows.append({"手": hand, "手勢": g, "示範 出現比例": float(np.mean(gd == g)) if len(gd) else np.nan,
                              "你 出現比例": float(np.mean(gu == g)) if len(gu) else np.nan})
    det = pd.DataFrame(rows)
    gtab = pd.DataFrame(gest_rows)
    match_rows = []
    p = _path_of(data)
    if p is not None:
        td, tu, path = p
        for hand, gcol in (("左手", "gestL"), ("右手", "gestR")):
            if gcol in dl and gcol in ul:
                gd = dl[gcol].fillna("").astype(str).replace("nan", "").to_numpy(object)[_rows_at(dl, td[path[:, 0]])]
                gu = ul[gcol].fillna("").astype(str).replace("nan", "").to_numpy(object)[_rows_at(ul, tu[path[:, 1]])]
                has = (gd != "") & (gd != "其他")
                if has.sum() >= 3:
                    seen = gu != ""
                    match_rows.append({"手": hand, "示範有明確手勢的時間": int(has.sum()),
                                       "你做出一樣手勢的比例": float(np.mean(gu[has] == gd[has])),
                                       "你的手有被偵測到的比例": float(np.mean(seen[has]))})
    mtab = pd.DataFrame(match_rows)
    anyhand = det.filter(like="偵測到手指").to_numpy(float)
    lines = ["### 手指與手勢"]
    if not np.isfinite(anyhand).any() or np.nanmax(anyhand) == 0:
        lines.append("兩支影片都**沒有偵測到手**。手要夠大、手掌面向鏡頭、光線足夠；也請確認 `models/hand_landmarker.task` 在資料夾裡，"
                     "`config.py` 的 `DETECT_HANDS` 是 True。")
    else:
        for _, x in det.iterrows():
            lines.append(f"- **{x['手']}**：示範有 {x['示範 偵測到手指的比例']:.0%} 的畫面偵測到手指、你有 {x['你 偵測到手指的比例']:.0%}"
                         + ("（比例太低，手指分數參考價值有限）" if min(x['示範 偵測到手指的比例'], x['你 偵測到手指的比例']) < 0.3 else ""))
        for _, x in mtab.iterrows():
            lines.append(f"- **{x['手']}手勢吻合**：示範有明確手勢的片刻裡，你做出一樣手勢的比例是 {x['你做出一樣手勢的比例']:.0%}")
        if mtab.empty:
            lines.append("- 示範這段沒有明確的手勢（讚、比耶、比一、OK、比心、張開、握拳），所以沒有手勢吻合率；手指彎曲仍有比較。")
    return {"text": "\n".join(lines), "det": det.round(2), "gest": gtab.round(2), "match": mtab.round(2)}


def plot_hands(data):
    dl, ul = data.get("demo_lm"), data.get("user_lm_cmp", data.get("user_lm"))
    r = data.get("ranges", {})
    fig, axes = plt.subplots(2, 2, figsize=(11, 5), gridspec_kw={"height_ratios": [1, 1.4]})
    for c, (hand, fcol, gcol) in enumerate((("左手", "fingerL", "gestL"), ("右手", "fingerR", "gestR"))):
        ax = axes[0][c]
        for k, (lab, lm, rng) in enumerate((("示範", dl, r.get("demo")), ("你", ul, r.get("user")))):
            g, t = _labels(lm, gcol, rng)
            if len(g):
                x = (t - t[0]) / max(t[-1] - t[0], 1e-6)
                lo = 0
                for i in range(1, len(g) + 1):
                    if i == len(g) or g[i] != g[lo]:
                        ax.barh(1 - k, x[min(i, len(g) - 1)] - x[lo], left=x[lo], height=0.8, color=GEST_COLORS.get(g[lo], "#8E8E93"))
                        lo = i
        ax.set_yticks([1, 0]); ax.set_yticklabels(["示範", "你"], fontproperties=_font())
        ax.set_xlim(0, 1); ax.set_title(f"{hand}手勢（顏色＝手勢，灰白＝沒偵測到）", fontproperties=_font())
        ax.set_xticks([])
        ax = axes[1][c]
        for lab, lm, rng, col in (("示範", dl, r.get("demo"), DEMO_COLOR), ("你", ul, r.get("user"), USER_COLOR)):
            f, t = _labels(lm, fcol, rng)
            fv = pd.to_numeric(pd.Series(f), errors="coerce").to_numpy(float) if len(f) else np.array([])
            if len(fv) and np.isfinite(fv).any():
                ax.plot((t - t[0]) / max(t[-1] - t[0], 1e-6), fv, color=col, lw=1.3, label=lab)
        ax.set_ylim(60, 190); ax.set_xlabel("動作進行（0＝開始，1＝結束）", fontproperties=_font())
        ax.set_ylabel("手指彎曲角(°)\n（伸直≈180）", fontproperties=_font())
        ax.legend(prop=_font(), loc="lower right")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=k or "沒偵測到") for k, c in GEST_COLORS.items() if k != "雙手愛心"], prop=_font(),
               loc="upper center", ncol=9, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


# ---------------- 整合 ----------------
def build(data, joint):
    """data 見 app.make_course_data。回傳 dict：info(DataFrame)、stats(DataFrame)、figs、text、files（dict 名稱→DataFrame）。"""
    df, uf = data["demo_feat"], data["user_feat"]
    td, ad = df["time"].to_numpy(float), df[joint].to_numpy(float)
    tu, au = uf["time"].to_numpy(float), uf[joint].to_numpy(float)
    if not np.isfinite(ad).any() and not np.isfinite(au).any():
        return {"text": f"「{joint}」在兩支影片裡都沒有可用的角度（關節被遮住或可見度不足），請換一個關節。"}
    sd, su = feature_stats(td, ad), feature_stats(tu, au)
    keys = [k for k in (sd or su)]
    stats = pd.DataFrame([{"項目": k, "示範": sd.get(k, np.nan), "你": su.get(k, np.nan),
                           "你−示範": (su.get(k, np.nan) - sd.get(k, np.nan)) if k != "有效幀數" else np.nan} for k in keys]).round(2)
    wd, wu = wavelet_of(td, ad), wavelet_of(tu, au)
    figs = {"angles": plot_angles(joint, (td, ad), (tu, au)), "features": plot_features(joint, (td, ad), (tu, au)),
            "wavelet": plot_wavelet(joint, wd, wu)}
    lines = [f"### {joint}：分析重點"]
    if sd and su:
        lines.append(f"- **幅度（ROM）**：示範 {sd['ROM(deg)']:.0f}°，你 {su['ROM(deg)']:.0f}°"
                     + ("（你的動作幅度比示範小）" if su["ROM(deg)"] < 0.8 * sd["ROM(deg)"] else
                        "（你的動作幅度比示範大）" if su["ROM(deg)"] > 1.2 * sd["ROM(deg)"] else "（幅度相近）"))
        lines.append(f"- **穩定度**：Std 示範 {sd['Std(deg)']:.1f}° / 你 {su['Std(deg)']:.1f}°；CV 示範 {sd['CV(%)']:.0f}% / 你 {su['CV(%)']:.0f}%。"
                     "Std 是絕對波動，CV 是相對平均的波動比例，兩者都不是好壞的直接評分，要在動作、拍攝角度相近時才適合比。")
        lines.append(f"- **速度**：平均 |角速度| 示範 {sd['平均|角速度|(deg/s)']:.0f}°/s、你 {su['平均|角速度|(deg/s)']:.0f}°/s；"
                     "角速度過大可能來自關鍵點抖動，請和角度曲線一起看。")
    if wd and wu:
        lines.append(f"- **小波時頻圖**：主要頻率示範約 {wd['dominant_hz']:.1f} Hz、你約 {wu['dominant_hz']:.1f} Hz"
                     + ("（節奏相近）" if abs(wd['dominant_hz'] - wu['dominant_hz']) <= 0.3 else "（你的動作節奏和示範不同）")
                     + "。顏色越亮代表該頻率在那個時間越明顯；灰色是邊界影響區。")
    else:
        lines.append(f"- **小波時頻圖**：需要連續至少 {MIN_FRAMES} 幀的有效角度，" + ("示範" if wd is None else "你的影片") + "這段資料不足，所以沒有畫。")
    mae = data.get("mae", {}).get(joint)
    if mae is not None:
        lines.append(f"- **對齊後平均角度差（MAE）**：{mae:.1f}°（把你的動作對齊到示範後，同一時刻角度差的絕對值平均）。")
    lines.append(f"- 資料限制：角度是 2D/3D 骨架估計值，會受遮擋、拍攝角度和關鍵點抖動影響；可見度不足的幀不計算，不補 0。")
    info = pd.DataFrame([data["demo_info"], data["user_info"]])
    ranges = data.get("ranges", {})
    w3 = keypoint_quality(data.get("demo_lm"), data.get("user_lm"), ranges.get("demo"), ranges.get("user"))
    joints_all = all_joint_table(data)
    w5, w5_fig, w5_text = None, None, ""
    if data.get("user_rtm") is not None and data.get("user_lm") is not None:
        w5 = rtm_compare(data["user_rtm"], data["user_lm"], *(ranges.get("user") or (None, None)))
    if w5 is None:
        w5_text = ("這次沒有 RTMPose 資料。要有 W5 比較，需要安裝 `rtmlib`、`onnxruntime`，並且 `models/` 裡有 "
                   "`yolox_tiny.onnx` 和 `rtmpose_s.onnx`（課堂 W5 附的檔）。裝好後重新分析（換一個影片檔名或清掉 results/app 的快取）就會出現。")
    else:
        w5_fig = plot_rtm(w5, joint)
        mae_all = w5["angles"]["平均角度差 MAE(°)"].dropna()
        w5_text = (f"RTMPose 和 MediaPipe 對你同一個人的 8 個主要角度，平均差 {mae_all.mean():.1f}°" if len(mae_all) else
                   "兩個模型沒有足夠的共同幀可以比角度。") + \
                  "。差越小，代表這個角度不太受所選模型影響；差很大的關節，要小心分數可能受模型誤差影響。" + \
                  "（RTMPose 的 score 和 MediaPipe 的 visibility 都是信心分數，但算法不同，不能直接比大小。）"
    p33 = pose33_compare(data)
    hs = hands_summary(data)
    figs["p33"] = plot_pose33(p33) if p33 else None
    figs["hands"] = plot_hands(data) if hs else None
    return {"info": info, "stats": stats, "figs": {**figs, "rtm": w5_fig}, "text": "\n".join(lines), "p33": p33, "hands": hs,
            "w3": w3, "joints_all": joints_all, "w5": w5, "w5_text": w5_text,
            "files": {"feature_summary.csv": stats, "all_joints_summary.csv": joints_all, "keypoint_quality.csv": w3,
                      **({"rtmpose_parts.csv": w5["parts"], "rtmpose_angles.csv": w5["angles"]} if w5 else {}),
                      "angles_demo.csv": angle_table(df, joint, t0=td[0]), "angles_user.csv": angle_table(uf, joint, t0=tu[0])}}
