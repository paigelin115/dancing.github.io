"""
beats.py — 從示範影片的音樂偵測拍子（BPM 與每一拍的時間點）

用途：體操模式分段時，把切點對齊到音樂的拍點（第 1 拍 + 每個動作 N 個八拍），
      比「整套動作平均切」更準，也不用自己查 BPM。

需要的套件（requirements.txt 已列）：
  imageio-ffmpeg：自帶 ffmpeg，用來從影片抽出音軌（Windows 不用另外裝 ffmpeg）
  librosa：偵測拍子
沒裝、影片沒有聲音、或偵測失敗時，detect_beats() 回傳 None，分段會自動退回等長切。

指令列測試：python beats.py data/videos/demo.mp4
"""
import os
import subprocess
import sys
import tempfile

import numpy as np


def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"     # 退而求其次：系統上有裝 ffmpeg 也可以


def extract_audio(video_path, sr=22050):
    """影片 → (單聲道音訊 numpy 陣列, 取樣率)；沒有音軌或失敗回傳 (None, 原因)。"""
    try:
        import librosa
    except ImportError:
        return None, "沒有安裝 librosa（pip install librosa imageio-ffmpeg）"
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        cmd = [_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", video_path, "-vn", "-ac", "1",
               "-ar", str(sr), "-f", "wav", wav]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or os.path.getsize(wav) < 1000:
            msg = (r.stderr or "").strip().splitlines()
            return None, "影片沒有音軌" if not msg or "does not contain any stream" in r.stderr \
                or "Output file" in r.stderr else f"抽取音軌失敗：{msg[-1]}"
        y, sr = librosa.load(wav, sr=sr, mono=True)
        return (y, sr), None
    except FileNotFoundError:
        return None, "找不到 ffmpeg（pip install imageio-ffmpeg）"
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass


def detect_beats(video_path):
    """回傳 dict(bpm=..., beats=秒數陣列) 或 None；第二個回傳值是失敗原因（成功為 None）。"""
    audio, err = extract_audio(video_path)
    if audio is None:
        return None, err
    import librosa
    y, sr = audio
    if len(y) < sr * 5 or float(np.sqrt(np.mean(y ** 2))) < 1e-3:
        return None, "音訊太短或幾乎無聲"
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr)
    beats = librosa.frames_to_time(frames, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    if len(beats) < 16 or not np.isfinite(bpm) or bpm <= 0:
        return None, "偵測不到穩定的拍子"
    return {"bpm": bpm, "beats": np.asarray(beats, float)}, None


def fix_octave(beats, expected_ibi):
    """拍子偵測常把速度抓成兩倍或一半：依預期的拍距（由動作長度推算）把拍點加密或減半。"""
    ibi = float(np.median(np.diff(beats)))
    r = ibi / expected_ibi
    if r > 1.5:      # 抓成一半速度 → 每兩拍中間補一拍
        mids = (beats[:-1] + beats[1:]) / 2
        return np.sort(np.concatenate([beats, mids])), "偵測到的速度是實際的一半，已自動加倍"
    if r < 0.67:     # 抓成兩倍速度 → 每兩拍取一拍
        return beats[::2], "偵測到的速度是實際的兩倍，已自動減半"
    return beats, None


if __name__ == "__main__":
    res, err = detect_beats(sys.argv[1])
    if res is None:
        print("無法偵測拍子：", err)
    else:
        print(f"BPM ≈ {res['bpm']:.1f}，共 {len(res['beats'])} 拍，前 8 拍：{np.round(res['beats'][:8], 2)}")
