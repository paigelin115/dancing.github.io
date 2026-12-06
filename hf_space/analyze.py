"""
analyze.py — 指令列版本（不用開 Gradio 也能跑；第 1~4 週開發測試主要用這個）

建立標準動作 — 自動分段（不用填秒數）：
  體操（連續動作、每個動作同樣幾個八拍，預設）：
  python analyze.py build --video data/videos/demo.mp4 --auto-segments --n-moves 4 --eights 4 --name 健康操A
    （影片有音樂會自動偵測拍點、切點對齊拍子；沒音樂時可加 --bpm 120，段長依拍子計算）
  動作之間會回到立正停頓：
  python analyze.py build --video data/videos/demo.mp4 --auto-segments --seg-mode rest --n-moves 4 --name 健康操A
  → 分段結果存在 standards/健康操A/segments.csv 與 segments_auto.png，請看圖確認

建立標準動作 — 手動分段表：
  python analyze.py build --video data/videos/demo.mp4 --segments templates/示範動作分段表.csv --name 健康操A

重複組數（例如國民健康操：一組 4 個八拍、做 4 組）：標準只建一組，加 --sets 4
  python analyze.py build --video data/videos/demo.mp4 --auto-segments --n-moves 1 --eights 4 --sets 4 --name 國民健康操
  （示範影片如果做了 4 組，加 --demo-sets 4，只取第一組當標準）

分析一支跟做影片（跟做影片本來就會用 DTW 自動找出各動作；有設組數會自動找出每一組）：
  python analyze.py run --standard 健康操A --video data/videos/correct_01.mp4 --user 若瑀
  前鏡頭自拍、面對面跟老師做（左右相反）時加 --mirror

骨架擷取結果會快取在 results/landmarks/，同一支影片第二次跑會直接讀 CSV，不用重新跑 MediaPipe。
"""
import argparse
import os

import pandas as pd

import config as C
from calibration import Knobs, active_features
import history
import plots
from pose_extract import extract_landmarks, load_landmarks
from scoring import STANDARD_DIR, build_standard, load_standard, analyze, save_result, summary_text
from segmentation import auto_segment, describe

ROOT = os.path.dirname(os.path.abspath(__file__))
LM_CACHE = os.path.join(ROOT, "results", "landmarks")


def get_landmarks(video=None, landmarks=None, overlay=False, progress=None):
    if landmarks:
        return load_landmarks(landmarks)
    if not video:
        raise ValueError("請提供 --video 或 --landmarks")
    stem = os.path.splitext(os.path.basename(video))[0]
    cache = os.path.join(LM_CACHE, f"{stem}.csv")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(video):
        return load_landmarks(cache)
    ov = os.path.join(ROOT, "results", "skeleton", f"{stem}_skeleton.mp4") if overlay else None
    return extract_landmarks(video, cache, ov, progress=progress)


def run_one(standard_name, video=None, landmarks=None, user="未命名", user_segments=None,
            save_history=True, out_dir=None, make_plots=True, mirror=False):
    std = load_standard(standard_name)
    lm = get_landmarks(video, landmarks)
    res = analyze(std, lm, user_segments, mirror=mirror)
    stem = os.path.splitext(os.path.basename(video or landmarks))[0]
    out_dir = out_dir or os.path.join(ROOT, "results", "reports")
    save_result(res, out_dir, stem)
    if make_plots:
        plots.angle_comparison(res, path=os.path.join(out_dir, f"{stem}_角度比較圖.png"))
        plots.full_timeline(res, std, path=os.path.join(out_dir, f"{stem}_時間軸.png"))
        plots.move_scores_bar(res, path=os.path.join(out_dir, f"{stem}_動作分數.png"))
        import matplotlib.pyplot as plt
        plt.close("all")
    if save_history:
        history.append(res, user, os.path.basename(video or landmarks))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="由示範影片建立標準動作")
    b.add_argument("--video"); b.add_argument("--landmarks")
    g = b.add_mutually_exclusive_group(required=True)
    g.add_argument("--segments", help="示範動作分段表 CSV（手動）")
    g.add_argument("--auto-segments", action="store_true", help="自動偵測分段（不用填秒數）")
    b.add_argument("--n-moves", type=int, help="自動分段時的動作數量（體操模式必填，例如 4）")
    b.add_argument("--seg-mode", choices=["rhythm", "rest"],
                   help="rhythm＝體操連續動作依八拍等長切（預設）；rest＝動作間回立正停頓")
    b.add_argument("--eights", type=float, help="每個動作幾個八拍（建議填）：分段推算 BPM，分析時能指出錯在第幾個八拍")
    b.add_argument("--bpm", type=float, help="（體操模式選填）歌曲 BPM，填了段長直接依拍子計算")
    b.add_argument("--no-audio", action="store_true", help="不要用影片裡的音樂偵測拍點")
    b.add_argument("--start", type=float, help="（體操模式選填）第一個動作從第幾秒開始，填了就不偵測起點")
    b.add_argument("--demo-sets", type=int, default=1, help="示範影片裡把整組做了幾組（只取第一組當標準）")
    b.add_argument("--sets", type=int, default=1, help="練習影片要把這一組重複做幾組（例如國民健康操 4 組）")
    b.add_argument("--mirror", action="store_true", help="示範影片左右相反時鏡像翻轉")
    b.add_argument("--names", help="自動分段時的動作名稱，用逗號分隔，例如 側平舉,半蹲,彎肘,交替上舉")
    b.add_argument("--name", required=True, help="標準動作名稱，例如 健康操A")
    b.add_argument("--overlay", action="store_true", help="同時輸出骨架疊圖影片")
    r = sub.add_parser("run", help="分析跟做影片")
    r.add_argument("--standard", required=True)
    r.add_argument("--video"); r.add_argument("--landmarks")
    r.add_argument("--user", default="未命名")
    r.add_argument("--segments", help="（選用）人工標記的使用者動作分段，沒給就自動分段")
    r.add_argument("--no-history", action="store_true")
    r.add_argument("--mirror", action="store_true", help="練習影片左右跟示範相反（前鏡頭自拍、面對面跟做）時鏡像翻轉")
    a = ap.parse_args()

    if a.cmd == "build":
        lm = get_landmarks(a.video, a.landmarks, overlay=a.overlay)
        if a.mirror:
            from pose_extract import mirror_landmarks
            lm = mirror_landmarks(lm)
            print("示範影片已鏡像翻轉")
        if a.auto_segments:
            names = [s.strip() for s in a.names.replace("，", ",").split(",")] if a.names else None
            n = a.n_moves or (len(names) if names else None)
            beats = None
            if a.video and not a.no_audio and (a.seg_mode or C.SEG_MODE) == "rhythm":
                from beats import detect_beats
                br, err = detect_beats(a.video)
                beats = br["beats"] if br else None
                print(f"音樂拍點：{'偵測到 BPM ≈ %.0f，切點會對齊拍點' % br['bpm'] if br else '未使用（' + err + '）'}")
            segments, info = auto_segment(lm, n, names, mode=a.seg_mode, bpm=a.bpm,
                                          eights_per_move=a.eights, beats=beats,
                                          start_sec=a.start, demo_sets=a.demo_sets)
            print("自動分段結果：")
            print(describe(segments, info))
            d = os.path.join(STANDARD_DIR, a.name)
            os.makedirs(d, exist_ok=True)
            plots.segmentation_plot(info.get("all_segments", segments), info,
                                    path=os.path.join(d, "segments_auto.png"))
            print(f"分段圖：standards/{a.name}/segments_auto.png（不對的話可改 segments.csv 後用 --segments 重建）")
        else:
            segments = a.segments
        std = build_standard(lm, segments, a.name, eights=a.eights, bpm=a.bpm, sets=a.sets)
        print(f"已建立標準動作「{a.name}」：一組 {len(std['moves'])} 個動作"
              f"{f'，練習時重複 {a.sets} 組' if a.sets > 1 else ''}，存於 standards/{a.name}/")
        for mv in std["moves"]:
            act = active_features(mv["rom"], Knobs(std.get("calib")))
            print(f"  動作{mv['id']} {mv['name']} {mv['start']}~{mv['end']}s  主要活動關節：{act}")
    else:
        res = run_one(a.standard, a.video, a.landmarks, a.user, a.segments, not a.no_history, mirror=a.mirror)
        print(summary_text(res))
