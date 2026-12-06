"""
person_extract.py — 「抓對那一個人」的骨架擷取

為什麼要這樣做：
  直接把整個畫面丟給 MediaPipe，畫面裡有好幾個人時它會漏人、或在人與人之間跳來跳去（實測 4 個小朋友
  並排跳健康操，只抓到 3 個人）。所以改成兩段式（沿用課堂 W5 的概念：先找人、再估姿態）：

    1) YOLOX（W5 課堂附的人物偵測器）每隔一小段時間找出畫面上每個人的框
    2) 把框依位置串成「每個人一條軌跡」，再依畫面由左到右編號（第 1 位＝最左邊）
    3) 只把「你選的那一個人」的框裁出來，交給 MediaPipe Pose 估 33 個關節，再換算回整個畫面的座標

  只抓一個人：後續所有分析都只用這個人的骨架。沒有勾「不只一個人」時，自動挑畫面裡最大、最久的那一位。

需要：rtmlib、onnxruntime（pip install rtmlib onnxruntime）、models/yolox_tiny.onnx（課堂 W5 附的檔）。
缺任何一個時，呼叫端會退回原本的 MediaPipe 整張畫面偵測（比較不準）。
"""
import os
import shutil
import tempfile

import cv2
import numpy as np
import pandas as pd

import pose_extract as PE

HERE = os.path.dirname(os.path.abspath(__file__))
YOLOX_PATH = os.path.join(HERE, "models", "yolox_tiny.onnx")
RTM_PATH = os.path.join(HERE, "models", "rtmpose_s.onnx")      # 課堂 W5 附的 RTMPose-s（17 點），拿來和 MediaPipe 比較
DET_STEP_SEC = 0.25            # 每隔幾秒做一次人物偵測（中間的框用內插）
MIN_TRACK_COVERAGE = 0.25      # 軌跡要在這個比例的偵測次數裡出現過，才算「真的有這個人」（過濾路人、誤判）
CROP_PAD = (0.25, 0.15)        # 框往左右、上下各多留多少比例再裁（手腳伸出去才不會被切掉）
MAX_GAP_STEPS = 12             # 一個人連續幾次偵測不到，就當作離開畫面（之後再出現算新的人）
DET_MAX_SIDE = 960             # 偵測前先縮小，加快速度


class Unavailable(RuntimeError):
    """缺套件或模型，沒辦法用這個方法。"""


ONNX_BASE_URL = os.environ.get(
    "ONNX_BASE_URL", "https://github.com/paigelin115/dancing.github.io/releases/download/models")


def _ensure_onnx():
    """models/ 裡沒有 ONNX 模型時，從 GitHub Release 下載（雲端版不把大檔放進程式碼儲存庫）。"""
    import urllib.request
    for path in (YOLOX_PATH, RTM_PATH):
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            tmp = path + ".part"
            urllib.request.urlretrieve(f"{ONNX_BASE_URL}/{os.path.basename(path)}", tmp)
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001
            print("ONNX 模型下載失敗：", path, e)


def available():
    _ensure_onnx()
    try:
        import onnxruntime  # noqa: F401
        import rtmlib  # noqa: F401
    except Exception:
        return False
    return os.path.exists(YOLOX_PATH)


def _load_detector():
    if not available():
        raise Unavailable("缺少 rtmlib／onnxruntime 或 models/yolox_tiny.onnx")
    from rtmlib import YOLOX
    return YOLOX(YOLOX_PATH, model_input_size=(416, 416), backend="onnxruntime", device="cpu")


def _load_rtm():
    """W5 的 RTMPose-s；沒有模型檔或套件就回傳 None（只是少了 W5 比較，不影響分析）。"""
    if not available() or not os.path.exists(RTM_PATH):
        return None
    try:
        from rtmlib import RTMPose
        return RTMPose(RTM_PATH, model_input_size=(192, 256), to_openpose=False, backend="onnxruntime", device="cpu")
    except Exception as e:  # noqa: BLE001
        print("RTMPose 載入失敗（略過 W5 比較）：", e)
        return None


def rtm_path(out_csv):
    base = out_csv[:-len("_landmarks.csv")] if out_csv.endswith("_landmarks.csv") else os.path.splitext(out_csv)[0]
    return base + "_rtmpose.csv"


W5_COLUMNS = ["frame_index", "timestamp_sec", "person_id", "landmark_id", "landmark_name", "x", "y", "z", "score",
              "visibility", "model", "frame_width", "frame_height", "x_px", "y_px"]
COCO_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
              "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
              "right_knee", "left_ankle", "right_ankle"]


def _rtm_long(kps, scs, fps, w, h, person_id=0):
    """RTMPose 結果 → W5 課堂格式的長表（每列＝某一幀的某一個關鍵點）。"""
    n = len(kps)
    K, S = np.asarray(kps, float).reshape(n, 17, 2), np.asarray(scs, float).reshape(n, 17)
    fi, ki = np.meshgrid(np.arange(n), np.arange(17), indexing="ij")
    fi, ki = fi.ravel(), ki.ravel()
    x_px, y_px = K[fi, ki, 0], K[fi, ki, 1]
    return pd.DataFrame({"frame_index": fi, "timestamp_sec": fi / fps, "person_id": person_id, "landmark_id": ki,
                         "landmark_name": [COCO_NAMES[i] for i in ki], "x": x_px / w, "y": y_px / h, "z": np.nan,
                         "score": S[fi, ki], "visibility": np.nan, "model": "RTMPose-s", "frame_width": w,
                         "frame_height": h, "x_px": x_px, "y_px": y_px})


def _detect(det, frame):
    h, w = frame.shape[:2]
    s = min(1.0, DET_MAX_SIDE / max(h, w))
    small = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame
    b = np.asarray(det(small), float).reshape(-1, 4)
    return b / s if len(b) else b


# ------------------------------------------------------------------ 第一段：找人、串軌跡
def scan_people(video_path, progress=None):
    """掃過整支影片，回傳 dict：
    {"fps","n_frames","w","h","tracks":[{"boxes":{幀:(x0,y0,x1,y1)},"cx":中位數x,"area":中位數面積,"cover":出現比例}, ...]}
    tracks 已依畫面由左到右排序，並且只留下真的有這個人的軌跡。"""
    det = _load_detector()
    cap, tmps = PE.open_video(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, int(round(fps * DET_STEP_SEC)))
        tracks, n_steps, idx = [], 0, 0
        while True:
            if idx % step:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            boxes = _detect(det, frame)
            _associate(tracks, boxes, idx, n_steps, h)
            n_steps += 1
            idx += 1
            if progress and n_total and n_steps % 5 == 0:
                progress(min(idx / n_total, 1.0))
    finally:
        cap.release()
        for f in tmps:
            if os.path.exists(f):
                os.remove(f)
    if idx == 0:
        raise IOError("讀不到影片畫面：請轉成 H.264 的 .mp4 再上傳")
    tracks = _clean_tracks(tracks, step, w, n_steps)
    out = []
    for tr in tracks:
        if len(tr["boxes"]) < max(2, MIN_TRACK_COVERAGE * n_steps):
            continue
        bs = np.array(list(tr["boxes"].values()), float)
        out.append({"boxes": tr["boxes"], "cx": float(np.median((bs[:, 0] + bs[:, 2]) / 2)),
                    "area": float(np.median((bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1]))),
                    "cover": len(tr["boxes"]) / max(n_steps, 1)})
    out.sort(key=lambda t: t["cx"])
    return {"fps": fps, "n_frames": idx, "w": w, "h": h, "step": step, "tracks": out}


MERGE_GAP_STEPS = 40          # 軌跡斷掉後，最多隔幾次偵測（約 10 秒）還會接回同一個人


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def _same_person(A, B, step):
    """兩條軌跡在同一段時間裡位置幾乎重疊 → 其實是同一個人。"""
    fa = np.array(sorted(A["boxes"]))
    ds = []
    for f in sorted(B["boxes"]):
        k = fa[int(np.argmin(np.abs(fa - f)))]
        if abs(k - f) > 2 * step or f < fa[0] - 2 * step or f > fa[-1] + 2 * step:
            continue
        a, b = A["boxes"][k], B["boxes"][f]
        h = max(a[3] - a[1], b[3] - b[1], 1.0)
        ds.append(np.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) / h)
    return len(ds) >= 3 and float(np.median(ds)) <= 0.3


def _clean_tracks(tracks, step, w, n_steps):
    """整理軌跡，避免「明明只有 4 個人卻數出 5 個」：
    ① 同一個人中途被偵測漏掉、斷成兩段 → 接回去；② 兩條軌跡幾乎疊在一起（重複偵測）→ 只留長的；
    ③ 比其他人小很多的（背景路人）、或一直被畫面邊緣切掉的（只露出半個人）→ 不算。"""
    tracks = [t for t in tracks if t["boxes"]]
    # ⓪ 同一個人被當成兩條軌跡同時存在（例如人張開手、跳起來時，偵測框忽大忽小）→ 併成一條
    tracks.sort(key=lambda t: -len(t["boxes"]))
    merged = []
    for t in tracks:
        for k in merged:
            if _same_person(k, t, step):
                fa = np.array(sorted(k["boxes"]))
                for f, b in t["boxes"].items():
                    if f not in k["boxes"] and np.min(np.abs(fa - f)) > step:
                        k["boxes"][f] = b
                break
        else:
            merged.append(t)
    tracks = merged
    # ① 接回斷掉的軌跡
    changed = True
    while changed:
        changed = False
        tracks.sort(key=lambda t: min(t["boxes"]))
        for i, A in enumerate(tracks):
            ea = max(A["boxes"])
            la = A["boxes"][ea]
            ha = max(la[3] - la[1], 1.0)
            for j, B in enumerate(tracks):
                sb = min(B["boxes"])
                if i == j or sb <= ea:
                    continue
                gap = (sb - ea) / step
                if gap > MERGE_GAP_STEPS:
                    continue
                fb = B["boxes"][sb]
                d = np.hypot((fb[0] + fb[2]) / 2 - (la[0] + la[2]) / 2, (fb[1] + fb[3]) / 2 - (la[1] + la[3]) / 2) / ha
                size = abs(np.log(max(fb[3] - fb[1], 1.0) / ha))
                if d <= min(0.9 + 0.15 * gap, 2.5) and size <= 0.6:
                    A["boxes"].update(B["boxes"])
                    A["last"] = B["last"]
                    tracks.pop(j)
                    changed = True
                    break
            if changed:
                break
    # ② 重複的軌跡
    tracks.sort(key=lambda t: -len(t["boxes"]))
    keep = []
    for t in tracks:
        dup = False
        for k in keep:
            shared = set(t["boxes"]) & set(k["boxes"])
            if len(shared) >= 3 and np.mean([_iou(t["boxes"][f], k["boxes"][f]) for f in shared]) > 0.5:
                dup = True
                break
        if not dup:
            keep.append(t)
    tracks = keep
    # ③ 背景小人、被邊緣切掉的
    def area(t):
        bs = np.array(list(t["boxes"].values()), float)
        return float(np.median((bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])))
    main = [area(t) for t in tracks if len(t["boxes"]) >= 0.5 * n_steps] or [area(t) for t in tracks] or [0]
    ref = float(np.median(main))
    out = []
    for t in tracks:
        cover = len(t["boxes"]) / max(n_steps, 1)
        bs = np.array(list(t["boxes"].values()), float)
        edge = np.mean((bs[:, 0] <= 3) | (bs[:, 2] >= w - 3))
        if area(t) < 0.25 * ref or (edge > 0.7 and cover < 0.7):
            continue
        out.append(t)
    return out


def _associate(tracks, boxes, idx, n_steps, frame_h):
    """把這一次偵測到的框接到最近的軌跡上（位置近、大小像）；接不上的開新軌跡。"""
    cand = []
    for ti, tr in enumerate(tracks):
        if n_steps - tr["last_step"] > MAX_GAP_STEPS:
            continue
        lb = tr["last"]
        lc, lh = ((lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2), max(lb[3] - lb[1], 1.0)
        for di, b in enumerate(boxes):
            c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            d = np.hypot(c[0] - lc[0], c[1] - lc[1]) / lh          # 以人的身高為單位的移動距離
            size = abs(np.log(max(b[3] - b[1], 1.0) / lh))
            if d <= 0.9 and size <= 0.7:
                cand.append((d + size, ti, di))
    cand.sort()
    used_t, used_d = set(), set()
    for _, ti, di in cand:
        if ti in used_t or di in used_d:
            continue
        used_t.add(ti); used_d.add(di)
        tracks[ti]["boxes"][idx] = tuple(boxes[di])
        tracks[ti]["last"], tracks[ti]["last_step"] = tuple(boxes[di]), n_steps
    for di, b in enumerate(boxes):
        if di not in used_d:
            tracks.append({"boxes": {idx: tuple(b)}, "last": tuple(b), "last_step": n_steps})


def choose_track(scan, who=None):
    """who：0 起算、由左數來第幾位；None＝自動挑畫面裡最大、出現最久的那一位。回傳 (軌跡, 人數)。"""
    tr = scan["tracks"]
    if not tr:
        raise ValueError("影片裡沒有偵測到人，請確認人有入鏡、全身清楚")
    if who is None:
        k = int(np.argmax([t["area"] * t["cover"] for t in tr]))
    else:
        if who >= len(tr):
            raise ValueError(f"你選的是左邊數來第 {who + 1} 位，但影片裡只偵測到 {len(tr)} 個人"
                             "（過去 4 秒內人要在畫面裡才算）。請改填 1–" + str(len(tr)))
        k = int(who)
    return tr[k], len(tr), k


def _dense_boxes(track, n_frames, w, h):
    """把偵測次數上的框，內插成每一幀都有框，並稍微平滑（避免裁切視窗抖動）。"""
    fr = np.array(sorted(track["boxes"]))
    bs = np.array([track["boxes"][f] for f in fr], float)
    if len(fr) >= 3:                                         # 3 點平滑
        k = np.array([0.25, 0.5, 0.25])
        pad = np.vstack([bs[:1], bs, bs[-1:]])
        bs = np.stack([np.convolve(pad[:, j], k, mode="valid") for j in range(4)], axis=1)
    allf = np.arange(n_frames)
    dense = np.stack([np.interp(allf, fr, bs[:, j]) for j in range(4)], axis=1)
    return dense


def _crop_window(box, w, h):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    x0, x1 = x0 - bw * CROP_PAD[0], x1 + bw * CROP_PAD[0]
    y0, y1 = y0 - bh * CROP_PAD[1], y1 + bh * CROP_PAD[1]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
    return x0, y0, max(x1, x0 + 8), max(y1, y0 + 8)


# ------------------------------------------------------------------ 第二段：只對這個人估姿態
class _ImagePose:
    """MediaPipe PoseLandmarker（逐張模式：裁切視窗每幀都在動，不能用影片追蹤模式）。"""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        PE.ensure_model()
        with open(PE.MODEL_PATH, "rb") as f:
            data = f.read()
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=data), running_mode=vision.RunningMode.IMAGE,
            num_poses=1, min_pose_detection_confidence=0.4, min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4)
        self.mp, self.lm = mp, vision.PoseLandmarker.create_from_options(opts)

    def __call__(self, rgb):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self.lm.detect(img)
        if not r.pose_landmarks:
            return None
        lms = r.pose_landmarks[0]
        worlds = getattr(r, "pose_world_landmarks", None) or []
        world = [(p.x, p.y, p.z) for p in worlds[0]] if worlds else None
        return {"lm": [(p.x, p.y, p.z, getattr(p, "visibility", 1.0) or 0.0) for p in lms], "world": world}

    def close(self):
        self.lm.close()


class _ImageHands:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        PE.ensure_model(PE.HAND_MODEL_PATH, PE.HAND_MODEL_URL)
        with open(PE.HAND_MODEL_PATH, "rb") as f:
            data = f.read()
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=data), running_mode=vision.RunningMode.IMAGE,
            num_hands=2, min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp, self.lm = mp, vision.HandLandmarker.create_from_options(opts)

    def __call__(self, rgb):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self.lm.detect(img)
        worlds = getattr(r, "hand_world_landmarks", None) or []
        return [{"lm": [(p.x, p.y) for p in h],
                 "world": [(p.x, p.y, p.z) for p in worlds[k]] if k < len(worlds) else None}
                for k, h in enumerate(r.hand_landmarks or [])]

    def close(self):
        self.lm.close()


def _make_hands():
    import config as C
    if not C.DETECT_HANDS:
        return None
    try:
        return _ImageHands()
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 手指偵測無法啟用（{e}），這次只分析身體關節")
        return None


def _content_bottom(cap, n_frames, h):
    """影片實際有畫面的最下面一列（y 座標）。下方如果有純黑邊（手機直式影片、轉檔補的黑邊，上面可能還壓著字幕），要扣掉，
    不然「人碰到畫面下緣」會被黑邊騙過去。黑邊＝整列平均亮度幾乎是 0。取樣幾幀來判斷。"""
    try:
        rows = []
        for k in range(8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n_frames * (k + 0.5) / 8))
            ok, fr = cap.read()
            if ok:
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                rows.append(np.stack([g.mean(axis=1), g.std(axis=1)]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not rows:
            return float(h)
        mean = np.mean(rows, axis=0)[0]
        lit = np.where(mean >= 8)[0]                          # 還有畫面（不是純黑）的列
        last = int(lit.max()) + 1 if len(lit) else h
        return float(last) if last >= h * 2 / 3 else float(h)   # 黑邊最多佔下方 1/3，再多就不是黑邊了
    except Exception:  # noqa: BLE001
        return float(h)


BOTTOM_CUT = 0.97          # 人的框下緣超過畫面高度的 97% → 腰以下被畫面切掉（半身特寫）
LOWER_IDS = range(23, 33)  # 髖、膝、踝、腳跟、腳尖


def _hide_lower_body(person):
    """MediaPipe 遇到半身特寫時，會把看不到的髖、膝、腳「猜」在畫面裡、可見度還很高。
    框碰到畫面下緣就代表那些地方根本沒拍到，所以把它們的可見度設成 0（後面的特徵和評分就不會用到）。"""
    lm = [(x, y, z, 0.0) if i in LOWER_IDS else (x, y, z, v) for i, (x, y, z, v) in enumerate(person["lm"])]
    return dict(person, lm=lm)


def _retry_pose(pose, crop, win, frame_bgr, w, h, single):
    """裁切後偵測不到人時的補救：(1) 下方補一塊黑邊再試（模型比較肯給出半身的結果）；
    (2) 畫面裡只有一個人時，直接用整張畫面試。回傳整張畫面座標的 person 或 None。"""
    ch, cw = crop.shape[:2]
    pad = np.zeros((int(ch * 0.6), cw, 3), np.uint8)
    p = pose(np.vstack([crop, pad]))
    if p is not None:
        k = (ch + pad.shape[0]) / ch                       # 補邊後的高度 ÷ 原高度：把 y 換算回「裁切視窗」的 0–1
        p = dict(p, lm=[(x, y * k, z, v) for x, y, z, v in p["lm"]])
        return _to_full(p, win, w, h)
    if single:
        return pose(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return None


def _to_full(person, win, w, h):
    """裁切視窗內的 0–1 座標 → 整個畫面的 0–1 座標。"""
    x0, y0, x1, y1 = win
    cw, ch = x1 - x0, y1 - y0
    person = dict(person)
    person["lm"] = [((x * cw + x0) / w, (y * ch + y0) / h, z, v) for x, y, z, v in person["lm"]]
    return person


def _hand_full(hand, win, w, h):
    x0, y0, x1, y1 = win
    cw, ch = x1 - x0, y1 - y0
    return {"lm": [((x * cw + x0) / w, (y * ch + y0) / h) for x, y in hand["lm"]], "world": hand.get("world")}


def extract_person(video_path, who=None, out_csv=None, overlay_path=None, progress=None, scan=None):
    """抓出影片裡「那一個人」的骨架。who＝由左數來第幾位（0 起算）；None＝自動挑主角。
    回傳 (DataFrame, 資訊 dict{"人數","第幾位","偵測率"})。DataFrame 格式與 pose_extract.extract_landmarks 相同。"""
    prog = progress or (lambda p: None)
    if scan is None:
        scan = scan_people(video_path, lambda p: prog(0.3 * p))
    track, n_people, k = choose_track(scan, who)
    fps, n_frames, w, h = scan["fps"], scan["n_frames"], scan["w"], scan["h"]
    boxes = _dense_boxes(track, n_frames, w, h)
    others = [t for i, t in enumerate(scan["tracks"]) if i != k]
    other_dense = [_dense_boxes(t, n_frames, w, h) for t in others]

    pose, hands, rtm = _ImagePose(), _make_hands(), _load_rtm()
    rtm_k, rtm_s = [], []
    cap, tmps = PE.open_video(video_path)
    content_bottom = _content_bottom(cap, n_frames, h)      # 扣掉下方的黑邊（手機直式影片常有）
    aspect = w / h if h else 16 / 9
    scale = min(1.0, 960 / max(w, h))
    ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    writer, need_h264, tmp_out = None, False, None
    if overlay_path:
        os.makedirs(os.path.dirname(overlay_path) or ".", exist_ok=True)
        fd, tmp_out = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"avc1"), fps, (ow, oh))
        if not writer.isOpened():
            writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
            need_h264 = True
    rows, idx = [], 0
    try:
        while idx < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            win = _crop_window(boxes[idx], w, h)
            crop = cv2.cvtColor(frame[win[1]:win[3], win[0]:win[2]], cv2.COLOR_BGR2RGB)
            person = pose(crop)
            hl_hr = None
            if person is not None:
                person = _to_full(person, win, w, h)
            else:                                           # 補救：半身特寫時裁切後常常整幀偵測不到
                person = _retry_pose(pose, crop, win, frame, w, h, n_people == 1)
            if person is not None:
                if boxes[idx][3] >= content_bottom * BOTTOM_CUT:         # 人的框碰到畫面下緣 → 下半身被切掉了
                    person = _hide_lower_body(person)
                if hands is not None:
                    hs = [_hand_full(x, win, w, h) for x in hands(crop)]
                    hl_hr = PE.assign_hands(hs, [person])[0]
            rows.append(PE._row(idx, idx / fps, w, h, person, hl_hr, aspect))
            if rtm is not None:
                try:
                    kp, sc = rtm(frame, bboxes=[boxes[idx]])
                    rtm_k.append(np.asarray(kp)[0]); rtm_s.append(np.asarray(sc)[0])
                except Exception:  # noqa: BLE001
                    rtm_k.append(np.full((17, 2), np.nan)); rtm_s.append(np.full(17, np.nan))
            if writer is not None:
                vis = frame
                for ob in other_dense:                                  # 其他人：灰色細框，讓你看得出沒選他們
                    b = ob[idx].astype(int)
                    cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (150, 150, 150), 2)
                b = boxes[idx].astype(int)
                cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 200, 255), 3)
                if person is not None:
                    PE.draw_skeleton(vis, person["lm"], color=(0, 255, 0))
                    if hl_hr:
                        for hd in hl_hr:
                            if hd is not None:
                                PE.draw_hand(vis, hd)
                cv2.putText(vis, f"#{k + 1}/{n_people}", (b[0], max(b[1] - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 200, 255), 3)
                writer.write(cv2.resize(vis, (ow, oh)) if scale < 1 else vis)
            idx += 1
            if idx % 15 == 0:
                prog(0.3 + 0.7 * idx / n_frames)
    finally:
        pose.close()
        if hands is not None:
            hands.close()
        cap.release()
        if writer is not None:
            writer.release()
        for f in tmps:
            if os.path.exists(f):
                os.remove(f)
    if tmp_out:
        if need_h264:
            PE.to_h264(tmp_out)
        shutil.move(tmp_out, overlay_path)
    df = pd.DataFrame(rows, columns=PE.landmark_columns())
    df.attrs["fps"] = fps
    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        df.to_csv(out_csv, index=False)
    det = float(df["detected"].mean()) if len(df) else 0.0
    info = {"人數": n_people, "第幾位": k + 1, "偵測率": det}
    if rtm is not None and rtm_k and out_csv:
        _rtm_long(rtm_k, rtm_s, fps, w, h).to_csv(rtm_path(out_csv), index=False)
        info["rtm_csv"] = rtm_path(out_csv)
    print(f"{os.path.basename(video_path)}: 偵測到 {n_people} 個人，抓第 {k + 1} 位，{len(df)} 幀，偵測率 {det:.1%}")
    return df, info


def people_preview(video_path, scan=None):
    """（備用）在影片中間一格畫面上，把每個人的框標上號碼。回傳 RGB 影像。"""
    scan = scan or scan_people(video_path)
    cap, tmps = PE.open_video(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, scan["n_frames"] // 2)
    ok, fr = cap.read()
    cap.release()
    for f in tmps:
        if os.path.exists(f):
            os.remove(f)
    if not ok:
        return None
    mid = scan["n_frames"] // 2
    for i, t in enumerate(scan["tracks"]):
        key = min(t["boxes"], key=lambda f: abs(f - mid))
        b = np.array(t["boxes"][key]).astype(int)
        cv2.rectangle(fr, (b[0], b[1]), (b[2], b[3]), (0, 200, 255), 3)
        cv2.putText(fr, str(i + 1), (b[0], max(b[1] - 10, 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 200, 255), 4)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
