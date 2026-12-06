"""
gestures.py — 手勢辨識（手勢舞用）

用 MediaPipe Hands 的 21 個手部關節點，先判斷每根手指是伸直還是彎曲，再對照規則認出手勢：

  單手：讚、比耶、比一、OK、比心（韓式手指愛心）、張開、握拳、其他
  雙手：雙手愛心（兩手的大拇指指尖相碰、食指指尖相碰）

手部 21 點編號（MediaPipe 定義）：
  0 手腕；大拇指 1-4；食指 5-8；中指 9-12；無名指 13-16；小指 17-20（每根手指依序 根部→指尖）

規則都只用「角度」和「以手掌大小正規化的距離」，所以跟手離鏡頭多遠、手多大無關。
有 3D 座標（MediaPipe 的 hand world landmarks）時用 3D 判斷手指伸直，比較不受手掌朝向影響。
"""
import numpy as np

GESTURES = ["讚", "比耶", "比一", "OK", "比心", "張開", "握拳", "其他"]
TWO_HAND = "雙手愛心"
NONE = ""                       # 沒偵測到手

FINGERS = {"食指": (5, 6, 7, 8), "中指": (9, 10, 11, 12), "無名指": (13, 14, 15, 16), "小指": (17, 18, 19, 20)}
EXT_ANGLE = 150.0               # 手指中間關節角度大於此值 → 伸直
THUMB_EXT_ANGLE = 140.0


def _ang(a, b, c):
    ba, bc = a - b, c - b
    cos = ba @ bc / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def finger_states(P):
    """P：21×2 或 21×3 陣列 → {手指: True(伸直)/False(彎曲)}。"""
    out = {}
    wrist = P[0]
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        straight = _ang(P[mcp], P[pip], P[tip]) > EXT_ANGLE
        far = np.linalg.norm(P[tip] - wrist) > np.linalg.norm(P[pip] - wrist)
        out[name] = bool(straight and far)
    # 大拇指：指節打直，而且指尖離小指根部比指節遠（往外張開）
    t_straight = _ang(P[2], P[3], P[4]) > THUMB_EXT_ANGLE
    t_out = np.linalg.norm(P[4] - P[17]) > np.linalg.norm(P[3] - P[17]) * 1.05
    out["大拇指"] = bool(t_straight and t_out)
    return out


def classify(img_pts, world_pts=None):
    """一隻手 → 手勢名稱。img_pts：21 個 (x, y)（已修正長寬比的影像座標，y 向下）；
    world_pts：21 個 (x, y, z)（選用，有的話用來判斷手指伸直）。"""
    if img_pts is None:
        return NONE
    P2 = np.asarray(img_pts, float)[:, :2]
    P3 = np.asarray(world_pts, float) if world_pts is not None else P2
    s = finger_states(P3)
    size = np.linalg.norm(P2[9] - P2[0]) + 1e-9          # 手掌大小：手腕到中指根部
    d = lambda i, j: np.linalg.norm(P2[i] - P2[j]) / size
    idx, mid, ring, pinky, thumb = s["食指"], s["中指"], s["無名指"], s["小指"], s["大拇指"]
    others_curled = not (mid or ring or pinky)
    if d(4, 8) < 0.35 and mid and ring and pinky:
        return "OK"
    # 比心：大拇指和食指交叉、指尖靠在一起，食指往外伸（指尖比食指根部離手腕更遠；握拳時食指是往掌心捲）
    if d(4, 8) < 0.35 and others_curled and d(8, 0) > 1.15 * d(5, 0):
        return "比心"
    if thumb and not idx and others_curled and P2[4][1] < P2[0][1] - 0.3 * size and P2[4][1] < P2[6][1]:
        return "讚"
    if idx and mid and not ring and not pinky:
        return "比耶"
    if idx and not mid and not ring and not pinky:
        return "比一"
    if idx and mid and ring and pinky and thumb:
        return "張開"
    if not idx and others_curled and not thumb:
        return "握拳"
    return "其他"


def two_hand(left_img, right_img):
    """兩隻手（影像座標）→ 雙手手勢；沒有就回傳空字串。"""
    if left_img is None or right_img is None:
        return NONE
    L, R = np.asarray(left_img, float)[:, :2], np.asarray(right_img, float)[:, :2]
    size = (np.linalg.norm(L[9] - L[0]) + np.linalg.norm(R[9] - R[0])) / 2 + 1e-9
    if np.linalg.norm(L[4] - R[4]) / size < 0.45 and np.linalg.norm(L[8] - R[8]) / size < 0.45:
        return TWO_HAND
    return NONE


def label_of(single_l, single_r, both):
    """一幀的手勢文字（給回饋用）：雙手愛心優先，其次左右手各自的手勢。"""
    if both:
        return both
    parts = [g for g in (single_l, single_r) if g and g != "其他"]
    return "＋".join(dict.fromkeys(parts)) if parts else NONE


def dominant(labels, min_ratio=0.3):
    """一段時間內最常出現的手勢（出現比例要超過 min_ratio，否則回傳空字串）。"""
    labs = [x for x in labels if isinstance(x, str) and x]
    if not labs:
        return NONE
    vals, cnt = np.unique(labs, return_counts=True)
    k = int(np.argmax(cnt))
    return str(vals[k]) if cnt[k] >= min_ratio * len(labels) else NONE


def smooth_labels(labels, window=5):
    """多數決平滑，去掉一兩幀的誤判。"""
    labels = list(labels)
    out = []
    h = window // 2
    for i in range(len(labels)):
        seg = [x for x in labels[max(0, i - h): i + h + 1] if isinstance(x, str)]
        if not seg:
            out.append(NONE)
            continue
        vals, cnt = np.unique(seg, return_counts=True)
        out.append(str(vals[int(np.argmax(cnt))]))
    return out
