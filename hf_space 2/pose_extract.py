"""
pose_extract.py — 影片讀取 → MediaPipe Pose 骨架擷取 → landmarks CSV（＋骨架疊圖影片）

支援兩種 MediaPipe：
  1) 舊版 mp.solutions.pose（mediapipe <= 0.10.21，課堂範例多半是這個）
  2) 新版 Tasks API PoseLandmarker（mediapipe >= 0.10.30 已移除 solutions）
     第一次執行會自動下載模型檔到 models/ 資料夾。

指令列用法：
  python pose_extract.py data/videos/demo.mp4 --out standards/demo_landmarks.csv --overlay results/demo_skeleton.mp4
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import urllib.request

import cv2
import numpy as np
import pandas as pd

N_LANDMARKS = 33
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pose_landmarker_full.task")
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
HAND_MODEL_PATH = os.path.join(os.path.dirname(MODEL_PATH), "hand_landmarker.task")

# 手部 21 點：每根手指的 (根部, 中間關節, 指尖)，算中間關節的夾角（伸直≈180°）
FINGER_JOINTS = [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

# 畫骨架用的連線（MediaPipe Pose 主要身體連線）
CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
               (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (0, 11), (0, 12),
               # 其餘的點：臉（眼、耳、嘴）、手掌（小指、食指、拇指）、腳跟
               (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (3, 7), (6, 8), (9, 10),
               (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
               (27, 29), (29, 31), (28, 30), (30, 32)]


def landmark_columns():
    """骨架 CSV 欄位：每個關節點的影像座標 x,y,z,visibility、3D 世界座標 wx,wy,wz（公尺，以骨盆為原點），
    以及左右手的手指彎曲角度、手勢、雙手手勢。"""
    cols = ["frame", "time", "width", "height", "detected"]
    for i in range(N_LANDMARKS):
        cols += [f"x{i}", f"y{i}", f"z{i}", f"v{i}"]
    for i in range(N_LANDMARKS):
        cols += [f"wx{i}", f"wy{i}", f"wz{i}"]
    return cols + ["fingerL", "fingerR", "gestL", "gestR", "gest2"]


class _LegacyPose:
    """舊版 mp.solutions.pose：只支援單人。回傳 [ {lm: 33×(x,y,z,v), world: 33×(x,y,z)} ]。"""
    multi = False

    def __init__(self, num_poses=1):
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                           smooth_landmarks=True, min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5)

    def __call__(self, frame_rgb, ts_ms):
        res = self.pose.process(frame_rgb)
        if not res.pose_landmarks:
            return []
        world = None
        if getattr(res, "pose_world_landmarks", None):
            world = [(p.x, p.y, p.z) for p in res.pose_world_landmarks.landmark]
        return [{"lm": [(p.x, p.y, p.z, p.visibility) for p in res.pose_landmarks.landmark], "world": world}]

    def close(self):
        self.pose.close()


def ensure_model(path=MODEL_PATH, url=MODEL_URL):
    """新版 MediaPipe 需要的模型檔；沒有就下載到 models/。
    Demo 現場可能沒網路 → 交件前先跑 python pose_extract.py --download-model，並把 models/ 放進 ZIP。"""
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"下載模型到 {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as e:
        if os.path.exists(path):
            os.remove(path)
        raise RuntimeError(f"模型下載失敗（{e}）。請連上網路後執行 python pose_extract.py --download-model，"
                           f"或手動下載 {url} 放到 {path}") from e
    return path


class _TasksPose:
    """新版 Tasks API PoseLandmarker：可同時偵測多人（num_poses）。"""
    multi = True

    def __init__(self, num_poses=1):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        ensure_model()
        # 用「讀進記憶體」的方式給模型：Windows 上路徑有中文時，MediaPipe 直接讀檔會失敗
        with open(MODEL_PATH, "rb") as f:
            model_bytes = f.read()
        opts = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO, num_poses=num_poses,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp = mp
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.last_ts = -1

    def __call__(self, frame_rgb, ts_ms):
        ts_ms = max(int(ts_ms), self.last_ts + 1)   # Tasks API 要求時間戳嚴格遞增
        self.last_ts = ts_ms
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        res = self.landmarker.detect_for_video(img, ts_ms)
        out = []
        worlds = getattr(res, "pose_world_landmarks", None) or []
        for k, lms in enumerate(res.pose_landmarks or []):
            world = [(p.x, p.y, p.z) for p in worlds[k]] if k < len(worlds) else None
            out.append({"lm": [(p.x, p.y, p.z, getattr(p, "visibility", 1.0) or 0.0) for p in lms],
                        "world": world})
        return out

    def close(self):
        self.landmarker.close()


def make_pose_estimator(num_poses=1):
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        if num_poses > 1:
            print("⚠️ 舊版 MediaPipe（mp.solutions）只能偵測一個人；多人模式請改用 mediapipe 0.10.30 以上")
        return _LegacyPose()
    return _TasksPose(num_poses)


class _LegacyHands:
    def __init__(self, num_hands=2):
        import mediapipe as mp
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=num_hands, model_complexity=1,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def __call__(self, frame_rgb, ts_ms):
        res = self.hands.process(frame_rgb)
        worlds = getattr(res, "multi_hand_world_landmarks", None) or []
        out = []
        for k, h in enumerate(res.multi_hand_landmarks or []):
            out.append({"lm": [(p.x, p.y) for p in h.landmark],
                        "world": [(p.x, p.y, p.z) for p in worlds[k].landmark] if k < len(worlds) else None})
        return out

    def close(self):
        self.hands.close()


class _TasksHands:
    def __init__(self, num_hands=2):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)
        with open(HAND_MODEL_PATH, "rb") as f:
            model_bytes = f.read()
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO, num_hands=num_hands,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.mp = mp
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.last_ts = -1

    def __call__(self, frame_rgb, ts_ms):
        ts_ms = max(int(ts_ms), self.last_ts + 1)
        self.last_ts = ts_ms
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        res = self.landmarker.detect_for_video(img, ts_ms)
        worlds = getattr(res, "hand_world_landmarks", None) or []
        return [{"lm": [(p.x, p.y) for p in h],
                 "world": [(p.x, p.y, p.z) for p in worlds[k]] if k < len(worlds) else None}
                for k, h in enumerate(res.hand_landmarks or [])]

    def close(self):
        self.landmarker.close()


def make_hand_estimator(num_hands=2):
    """手指偵測器；模型下載失敗或關閉 DETECT_HANDS 時回傳 None（照常分析，只是沒有手指分數與手勢）。"""
    import config as C
    if not C.DETECT_HANDS:
        return None
    try:
        import mediapipe as mp
        return _LegacyHands(num_hands) if hasattr(mp, "solutions") else _TasksHands(num_hands)
    except Exception as e:
        print(f"⚠️ 手指偵測無法啟用（{e}），這次只分析身體關節")
        return None


def finger_curl(hand_img, aspect, hand_world=None):
    """一隻手 → 5 根手指中間關節夾角的平均（度）。伸直≈180°，握拳會變小。
    有 3D 世界座標就用 3D 算（不受手掌朝向、透視影響），否則用影像座標（x 先乘上長寬比）。"""
    if hand_world is not None:
        P = np.asarray(hand_world, float)
    else:
        P = np.array([(x * aspect, y) for x, y in hand_img], float)
    angs = []
    for a, b, c in FINGER_JOINTS:
        ba, bc = P[a] - P[b], P[c] - P[b]
        cos = ba @ bc / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
        angs.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return float(np.mean(angs))


def assign_hands(hands, persons):
    """偵測到的手 → 每個人的 (左手, 右手)。看手腕離哪個人的左手腕（15）／右手腕（16）最近。
    （MediaPipe 自己判斷的左右手會受鏡像影響，用身體骨架對比較穩）回傳 list，長度＝人數。"""
    out = [[None, None] for _ in persons]
    if not hands or not persons:
        return out
    best = {}
    for h in hands:
        w = np.array(h["lm"][0][:2])
        cands = []
        for pi, per in enumerate(persons):
            for side, li in ((0, 15), (1, 16)):
                cands.append((np.linalg.norm(w - np.array(per["lm"][li][:2])), pi, side))
        d, pi, side = min(cands)
        if (pi, side) not in best or d < best[(pi, side)][0]:
            best[(pi, side)] = (d, h)
    for (pi, side), (_, h) in best.items():
        out[pi][side] = h
    return out


def hand_features(hl, hr, aspect):
    """左右手 → [手指彎曲(左), 手指彎曲(右), 手勢(左), 手勢(右), 雙手手勢]。"""
    import gestures as G
    img = lambda h: None if h is None else [(x * aspect, y) for x, y in h["lm"]]
    curl = lambda h: np.nan if h is None else finger_curl(h["lm"], aspect, h.get("world"))
    gest = lambda h: G.NONE if h is None else G.classify(img(h), h.get("world"))
    return [curl(hl), curl(hr), gest(hl), gest(hr), G.two_hand(img(hl), img(hr))]


def draw_hand(frame_bgr, hand):
    h, w = frame_bgr.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y in hand["lm"]]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (255, 200, 0), 2)
    for p in pts:
        cv2.circle(frame_bgr, p, 3, (255, 255, 255), -1)


PERSON_COLORS = [(0, 255, 0), (255, 160, 0), (0, 200, 255), (255, 0, 255), (0, 255, 255), (180, 120, 255)]


def _center(lms):
    """一個人的位置（肩膀和骨盆中點；看不到時用所有可見點的平均）。"""
    pts = [lms[i][:2] for i in (11, 12, 23, 24) if lms[i][3] >= 0.5]
    if not pts:
        pts = [p[:2] for p in lms if p[3] >= 0.5] or [p[:2] for p in lms]
    return np.mean(np.array(pts, float), axis=0)


def _size(lms):
    xy = np.array([p[:2] for p in lms if p[3] >= 0.5] or [p[:2] for p in lms], float)
    return float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1]))


class PersonTracker:
    """多人模式：把每一幀偵測到的人，依位置接到上一幀最近的人身上，讓同一個人一路保持同一個編號。"""

    def __init__(self, max_people, max_jump=0.2):
        self.max_people, self.max_jump = max_people, max_jump
        self.tracks = []           # 每個人：{"center": 最後位置, "rows": {幀: (人, 手)}}

    def update(self, idx, persons):
        dets = [(_center(p["lm"]), p) for p in persons]
        pairs = sorted(((np.linalg.norm(c - tr["center"]), ti, di)
                        for ti, tr in enumerate(self.tracks) for di, (c, _) in enumerate(dets)), key=lambda x: x[0])
        used_t, used_d, ids = set(), set(), {}
        for d, ti, di in pairs:
            if d > self.max_jump or ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di); ids[di] = ti
        for di, (c, p) in enumerate(dets):
            if di not in ids and len(self.tracks) < self.max_people * 2:
                self.tracks.append({"center": c, "rows": {}})
                ids[di] = len(self.tracks) - 1
        for di, ti in ids.items():
            self.tracks[ti]["center"] = dets[di][0]
            self.tracks[ti]["rows"][idx] = di
        return ids                  # 偵測序號 → 人的編號


def draw_skeleton(frame_bgr, lms, vis_min=0.5, color=(0, 255, 0), label=None):
    h, w = frame_bgr.shape[:2]
    pts = {}
    for i, (x, y, _z, v) in enumerate(lms):
        if v >= vis_min:
            pts[i] = (int(x * w), int(y * h))
    for a, b in CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame_bgr, pts[a], pts[b], color, 3)
    for i, p in pts.items():                     # 33 個點全部畫出來（臉、手掌、腳跟、腳尖也是）
        if i not in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
            cv2.circle(frame_bgr, p, 3, (0, 255, 255), -1)
    for i in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if i in pts:
            cv2.circle(frame_bgr, pts[i], 6, (0, 0, 255), -1)
    if label is not None and 0 in pts:
        cv2.putText(frame_bgr, str(label), (pts[0][0] - 10, pts[0][1] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    return frame_bgr


def _readable(path):
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


def open_video(video_path):
    """開啟影片，讀不到時自動補救，回傳 (VideoCapture, 用完要刪的暫存檔清單)：
    1. 路徑有中文 → 複製到英文暫存路徑再讀（Windows 上 OpenCV 讀中文路徑常失敗）
    2. 還是讀不到（例如 iPhone 的 HEVC .mov、某些 .avi/.mkv）→ 用 imageio-ffmpeg 轉成 H.264 .mp4 再讀"""
    tmps = []
    path = video_path
    if not _readable(path) and not path.isascii():
        fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(path)[1] or ".mp4")
        os.close(fd)
        shutil.copyfile(path, tmp)
        tmps.append(tmp); path = tmp
    if not _readable(path):
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            fd, tmp = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            tmps.append(tmp)
            subprocess.run([exe, "-y", "-loglevel", "error", "-i", path, "-an", "-c:v", "libx264",
                            "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], capture_output=True)
            if _readable(tmp):
                path = tmp
        except Exception:
            pass
    cap = cv2.VideoCapture(path)
    if not cap.isOpened() or not _readable(path):
        cap.release()
        for f in tmps:
            if os.path.exists(f):
                os.remove(f)
        raise IOError(f"無法讀取影片 {os.path.basename(video_path)}：檔案可能損壞或格式不支援，"
                      "請用手機或剪輯軟體匯出成 .mp4 再上傳")
    return cap, tmps


def _row(idx, t, w, h, person, hands_lr, aspect):
    row = [idx, t, w, h, 0 if person is None else 1]
    if person is None:
        row += [np.nan] * (N_LANDMARKS * 7)
    else:
        for p in person["lm"][:N_LANDMARKS]:
            row += list(p)
        world = person.get("world")
        if world:
            for p in world[:N_LANDMARKS]:
                row += list(p)
        else:
            row += [np.nan] * (N_LANDMARKS * 3)
    hl, hr = hands_lr if hands_lr else (None, None)
    return row + hand_features(hl, hr, aspect)


def extract_landmarks(video_path, out_csv=None, overlay_path=None, progress=None, multi=False):
    """讀影片每一幀做骨架估計，回傳 DataFrame（每幀一列）。偵測不到人的幀 detected=0。
    multi=True：畫面裡有好幾個人時每個人分開追蹤，回傳 DataFrame 的 list（由畫面左到右排序），
                out_csv 會存成 <名稱>_p1.csv、_p2.csv…
    路徑有中文時（Windows 上 OpenCV 可能讀寫失敗），會改用暫存的英文路徑讀寫。"""
    import config as C
    cap, tmp_in = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer, need_h264, tmp_out = None, False, None
    if overlay_path:
        os.makedirs(os.path.dirname(overlay_path) or ".", exist_ok=True)
        fd, tmp_out = tempfile.mkstemp(suffix=".mp4")      # 先寫到暫存（英文路徑），完成後再搬過去
        os.close(fd)
        # 先試 H.264（瀏覽器/Gradio 可直接播放），不支援時退回 mp4v，結束後再轉檔
        writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
        if not writer.isOpened():
            writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            need_h264 = True

    n_people = C.MAX_PEOPLE if multi else 1
    est = make_pose_estimator(n_people)
    est_h = make_hand_estimator(2 * n_people)
    tracker = PersonTracker(n_people) if multi else None
    aspect = w / h if h else 16 / 9
    rows, frames_meta, idx = [], [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            persons = est(rgb, t * 1000)
            if not multi and len(persons) > 1:          # 單人模式：畫面有好幾個人時取最大（最靠近鏡頭）的
                persons = [max(persons, key=lambda p: _size(p["lm"]))]
            hands = est_h(rgb, t * 1000) if (est_h is not None and persons) else []
            hand_lr = assign_hands(hands, persons)
            if multi:
                ids = tracker.update(idx, persons)
                frames_meta.append({ids[di]: (persons[di], hand_lr[di]) for di in ids})
            else:
                rows.append(_row(idx, t, w, h, persons[0] if persons else None, hand_lr[0] if persons else None,
                                 aspect))
            if writer is not None:
                for di, per in enumerate(persons):
                    pid = ids.get(di) if multi else None
                    color = PERSON_COLORS[pid % len(PERSON_COLORS)] if pid is not None else (0, 255, 0)
                    draw_skeleton(frame, per["lm"], color=color, label=None if pid is None else pid + 1)
                    for hand in hand_lr[di]:
                        if hand is not None:
                            draw_hand(frame, hand)
                writer.write(frame)
            idx += 1
            if progress and n_total and idx % 15 == 0:
                progress(idx / n_total)
    finally:
        est.close()
        if est_h is not None:
            est_h.close()
        cap.release()
        if writer is not None:
            writer.release()
        for f in tmp_in:
            if os.path.exists(f):
                os.remove(f)

    if idx == 0:
        if tmp_out and os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise IOError("讀不到影片畫面：可能是格式不支援（例如 iPhone 的 HEVC／.mov），"
                      "請轉成 H.264 的 .mp4 再上傳")
    if tmp_out:
        if need_h264:
            to_h264(tmp_out)
        shutil.move(tmp_out, overlay_path)

    if not multi:
        df = pd.DataFrame(rows, columns=landmark_columns())
        df.attrs["fps"] = fps
        if out_csv:
            os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
            df.to_csv(out_csv, index=False)
        det = df["detected"].mean() if len(df) else 0
        print(f"{os.path.basename(video_path)}: {len(df)} 幀, fps={fps:.1f}, 偵測率 {det:.1%}")
        return df

    # 多人：出現時間太短的（路人、誤判）不算；依畫面上的平均位置由左到右排序
    people = []
    for ti, tr in enumerate(tracker.tracks):
        if len(tr["rows"]) < C.MIN_PERSON_COVERAGE * idx:
            continue
        rws, xs = [], []
        for f in range(idx):
            got = frames_meta[f].get(ti)
            rws.append(_row(f, f / fps, w, h, got[0] if got else None, got[1] if got else None, aspect))
            if got:
                xs.append(_center(got[0]["lm"])[0])
        df = pd.DataFrame(rws, columns=landmark_columns())
        df.attrs["fps"] = fps
        people.append((float(np.median(xs)), df))
    people = [df for _, df in sorted(people, key=lambda x: x[0])]
    for k, df in enumerate(people):
        if out_csv:
            os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
            df.to_csv(person_csv(out_csv, k), index=False)
    print(f"{os.path.basename(video_path)}: {idx} 幀，偵測到 {len(people)} 個人")
    return people


def person_csv(out_csv, k):
    """多人模式第 k 個人（0 起算）的骨架 CSV 路徑。"""
    base, ext = os.path.splitext(out_csv)
    return f"{base}_p{k + 1}{ext or '.csv'}"


def to_h264(path):
    """OpenCV 在很多電腦上只能寫 mp4v，瀏覽器播不出來 → 用 imageio-ffmpeg 轉成 H.264（失敗就維持原檔）。"""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False
    tmp = path + ".h264.mp4"
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], capture_output=True)
    if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, path)
        return True
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


# MediaPipe Pose 左右成對的 landmark（鏡像時要互換）
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
                (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def mirror_landmarks(df):
    """鏡像翻轉骨架：x → 1-x（3D 世界座標 wx → -wx），並把左右成對的關節、左右手互換。
    用在「左右跟示範相反」的影片：前鏡頭自拍（畫面是鏡像）、面對面跟著老師做（老師舉右手、你舉左手）。
    翻轉後「左肩」仍代表畫面中同一側的手，才能和示範的同一隻手比較。"""
    out = df.copy()
    flip = {"x": lambda v: 1.0 - v, "wx": lambda v: -v}
    for c, fn in flip.items():
        for i in range(N_LANDMARKS):
            if f"{c}{i}" in out:
                out[f"{c}{i}"] = fn(df[f"{c}{i}"])
    src = out.copy()
    for a, b in MIRROR_PAIRS:
        for c in ("x", "y", "z", "v", "wx", "wy", "wz"):
            ca, cb = f"{c}{a}", f"{c}{b}"
            if ca in out and cb in out:
                out[ca], out[cb] = src[cb].copy(), src[ca].copy()
    for l, r in (("fingerL", "fingerR"), ("gestL", "gestR")):
        if l in out and r in out:
            out[l], out[r] = df[r].copy(), df[l].copy()
    out.attrs.update(df.attrs)
    out.attrs["mirrored"] = True
    return out


def load_landmarks(csv_path):
    df = pd.read_csv(csv_path)
    if len(df) > 1:
        df.attrs["fps"] = 1.0 / np.median(np.diff(df["time"].values))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="影片 → MediaPipe 骨架 landmarks CSV")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--out", help="輸出 landmarks CSV 路徑")
    ap.add_argument("--overlay", help="（選用）輸出疊上骨架的影片路徑 .mp4")
    ap.add_argument("--download-model", action="store_true",
                    help="只下載新版 MediaPipe 模型到 models/（交件前先跑，Demo 現場就不用網路）")
    a = ap.parse_args()
    if a.download_model:
        print(f"身體骨架模型已就緒：{ensure_model()}")
        print(f"手指模型已就緒：{ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)}")
    elif a.video and a.out:
        extract_landmarks(a.video, a.out, a.overlay)
    else:
        ap.error("請提供影片與 --out，或使用 --download-model")
