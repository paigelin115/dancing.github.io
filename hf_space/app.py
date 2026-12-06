"""
app.py — 舞蹈動作辨識與練習回饋系統（Gradio 介面）
示範影片可以是任何跟著音樂做的動作（舞蹈、國民健康操、體操…），系統建立標準後，分析練習影片並給回饋。

執行：python app.py   → 瀏覽器開 http://127.0.0.1:7860

四個分頁：
  ① 上傳示範影片：上傳整支示範 → 一次跳完／分段（自己填時間）→ 多人時填第幾位 → 名稱（選填）→ 存入影片庫
  ② 上傳練習影片：選示範影片 → 上傳自己的影片（多人填第幾位、練習名稱選填）→ 開始分析
  ③ 練習紀錄：進步趨勢，每一次的分析都能點開回頭看
  ④ 影片庫：用過的示範影片，預覽、改用、刪除
"""
import json
import numpy as np
import os
import re
import shutil

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

import config as C
import history
import plots
from pose_extract import extract_landmarks, load_landmarks, mirror_landmarks, person_csv
from calibration import Knobs, active_features, describe as describe_calib
from scoring import (active_range, analyze_auto, STANDARD_DIR, build_standard, list_standards, load_standard, standard_info, library_table,
                     delete_standard, select_moves, analyze, save_result, summary_text)
from segmentation import auto_segment
import ui_render
import course_analysis as CA
import person_extract as PX

plots.apply_theme(C.UI_THEME)

ROOT = os.path.dirname(os.path.abspath(__file__))
LM_VERSION = "v6"           # 骨架快取版本：v6 半身特寫補救與下半身遮蔽；v4 起改成先找人再只抓那一個人（YOLOX＋MediaPipe），舊快取不再沿用
OUT = os.path.join(ROOT, "results", "app")


def _remove_synthetic_leftovers():
    """舊版會自動產生「合成」假資料（範例・合成健康操、合成測試）。已經不用了，啟動時把殘留的清掉，
    不然每一頁的示範影片選單都還會看到它。只動這兩個名字，其他資料不碰。"""
    for name in ("範例・合成健康操", "合成測試"):
        d = os.path.join(STANDARD_DIR, name)
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
    for sub in ("example", "synthetic"):
        shutil.rmtree(os.path.join(ROOT, "data", sub), ignore_errors=True)


_remove_synthetic_leftovers()
BUILD_CACHE = os.path.join(OUT, "build_cache")
SEG_HEADERS = ["動作編號", "動作名稱", "開始秒", "結束秒"]
DEFAULT_SEG = pd.DataFrame([[1, "動作一", 0, 7.5], [2, "動作二", 7.5, 15]], columns=SEG_HEADERS)


def _path(v):
    """Gradio 不同版本回傳的影片可能是字串或 dict。"""
    if v is None:
        return None
    if isinstance(v, dict):
        return v.get("path") or v.get("name") or v.get("video")
    return v


def _paths(v):
    """單一或多個上傳檔 → 路徑清單（依檔名排序，01_、02_… 開頭就會照順序）。"""
    if v is None:
        return []
    items = v if isinstance(v, (list, tuple)) else [v]
    out = [_path(x) for x in items]
    return sorted([p for p in out if p], key=lambda p: os.path.basename(p))


def _stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def _demo_video(name):
    if not name:
        return None
    for f in ("demo.mp4", "demo_skeleton.mp4"):          # 舊版建立的標準可能只有骨架影片
        p = os.path.join(STANDARD_DIR, name, f)
        if os.path.exists(p):
            if f == "demo.mp4" and os.path.getsize(p) > 50e6:      # 舊版留下的原檔大小副本：補縮小一次（之後就快了）
                tmp = p + ".small.mp4"
                ok, _ = _save_small_copy(p, tmp, copy_on_fail=False)
                if ok and os.path.getsize(tmp) < os.path.getsize(p):
                    os.replace(tmp, p)
                elif os.path.exists(tmp):
                    os.remove(tmp)
            return p
    return None


def _preview_copy(path):
    """上傳的影片先做一份瀏覽器好播放的預覽（480p、H.264、時間資訊在檔頭），這樣長度、拖曳時間軸才正常。
    失敗就直接用原檔。"""
    import hashlib
    try:
        st = os.stat(path)
        key = hashlib.md5(f"{path}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:12]
        d = os.path.join(OUT, "preview")
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, key + ".mp4")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return dst
        ok, _ = _save_small_copy(path, dst, copy_on_fail=False)
        return dst if ok else path
    except Exception:  # noqa: BLE001
        return path


def _extract(video, out_csv, skel, progress, scale=0.9):
    """骨架擷取，把常見錯誤翻成看得懂的話。"""
    try:
        lm = extract_landmarks(video, out_csv, skel, progress=lambda p: progress(p * scale, desc="骨架擷取中…"))
    except (IOError, RuntimeError) as e:
        raise gr.Error(str(e))
    det = float(lm["detected"].mean()) if len(lm) else 0.0
    if det == 0:
        raise gr.Error("影片裡偵測不到人。請確認單人、全身入鏡、光線充足後再試一次")
    return lm


def _extract_multi(video, out_csv, skel, progress, scale=0.55):
    """多人模式骨架擷取：回傳每個人的骨架（由畫面左到右）。"""
    try:
        people = extract_landmarks(video, out_csv, skel, multi=True,
                                   progress=lambda p: progress(p * scale, desc="骨架擷取中（多人）…"))
    except (IOError, RuntimeError) as e:
        raise gr.Error(str(e))
    if not people:
        raise gr.Error("影片裡偵測不到人。請確認全身入鏡、光線充足後再試一次")
    return people


def _joint_text(rom, calib=None, top=3):
    """這個動作主要在動哪些關節／特徵（依活動範圍排序）。"""
    return "、".join(active_features(rom, Knobs(calib))[:top]) or "（幾乎靜止）"


# ---------------- ① 建立標準動作 ----------------
def _who(multi, who):
    """「第幾位」（1 起算，使用者填的）→ 程式內部的 0 起算；沒勾多人＝None。"""
    if not multi:
        return None
    try:
        return max(int(who) - 1, 0)
    except (TypeError, ValueError):
        return 0


def _num(v):
    try:
        v = float(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def _lm_for(video, who, progress, scale=0.9):
    """骨架擷取，一律只抓「一個人」：who＝由左數來第幾位（0 起算），None＝自動挑畫面裡最大、最久的那一位。
    先用 YOLOX（課堂 W5）找出每個人，再只把那個人裁出來交給 MediaPipe；沒裝 rtmlib／onnxruntime 時退回舊方法。
    同一支影片＋同一位只跑一次。回傳 (骨架, 骨架影片路徑)。"""
    stem = _stem(video)
    os.makedirs(OUT, exist_ok=True)
    tag = "auto" if who is None else f"p{int(who) + 1}"
    key = f"{stem}_{os.path.getsize(video)}_{LM_VERSION}_{tag}"
    skel = os.path.join(OUT, f"{key}_skeleton.mp4")
    lm_csv = os.path.join(OUT, f"{key}_landmarks.csv")
    if os.path.exists(lm_csv):
        progress(0.3, desc="使用上次的骨架結果…")
        lm = load_landmarks(lm_csv)
        if os.path.exists(PX.rtm_path(lm_csv)):
            lm.attrs["rtm_csv"] = PX.rtm_path(lm_csv)
        try:
            with open(lm_csv + ".who", encoding="utf-8") as f:
                lm.attrs["who_info"] = tuple(int(x) for x in f.read().split(","))
        except Exception:  # noqa: BLE001
            pass
        return lm, skel
    if PX.available():
        progress(0, desc="找出畫面裡的人，並只抓你指定的那一位…（影片越長越久）")
        try:
            lm, info = PX.extract_person(video, who, lm_csv, skel,
                                         progress=lambda p: progress(p * scale, desc="抓人物骨架中…"))
        except ValueError as e:
            raise gr.Error(str(e))
        except (IOError, RuntimeError) as e:
            raise gr.Error(str(e))
        if info["偵測率"] == 0:
            raise gr.Error("影片裡偵測不到人。請確認人有入鏡、全身清楚、光線充足後再試一次")
        progress(scale, desc=f"偵測到 {info['人數']} 個人，分析的是左邊數來第 {info['第幾位']} 位")
        if info.get("rtm_csv"):
            lm.attrs["rtm_csv"] = info["rtm_csv"]
        lm.attrs["who_info"] = (int(info["人數"]), int(info["第幾位"]))
        try:
            with open(lm_csv + ".who", "w", encoding="utf-8") as f:
                f.write(f"{info['人數']},{info['第幾位']}")
        except Exception:  # noqa: BLE001
            pass
        return lm, skel
    print("⚠️ 沒有安裝 rtmlib／onnxruntime，退回舊的人物偵測方式（畫面有多人時比較不準）。"
          "請執行：pip install rtmlib onnxruntime")
    if who is not None:
        people, skel = _people_for(video, progress)
        return people[min(int(who), len(people) - 1)], skel
    progress(0, desc="骨架擷取中…（影片越長越久，1 分鐘的影片約 1–2 分鐘）")
    return _extract(video, lm_csv, skel, progress, scale), skel


CHUNK_SEC = 5.0                      # 「一次跳完」時，系統內部每約 5 秒給一次回饋（使用者不需要設定）
CUT_MODES = ["一次跳完（整支當一段）", "分段（我自己決定在哪幾秒切開）"]


def _to_sec(tok):
    tok = tok.strip()
    m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", tok)
    if m:
        return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return float(tok)


def _fmt_t(x):
    x = int(round(x))
    return f"{x // 60}:{x % 60:02d}"


def _parse_ranges(text):
    """每行一段，例如「0:00~0:15」或「8~16」（秒也可以）。回傳 [(開始秒, 結束秒), ...]。"""
    out = []
    for ln in str(text or "").replace("，", "\n").replace(",", "\n").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = re.split(r"\s*(?:~|～|—|–|-|到|至)\s*", ln)
        if len(parts) != 2:
            raise gr.Error(f"看不懂這一行：「{ln}」。請寫成 0:00~0:15（開始~結束），一行一段")
        try:
            a, b = _to_sec(parts[0]), _to_sec(parts[1])
        except ValueError:
            raise gr.Error(f"看不懂這一行的時間：「{ln}」。請寫成 0:00~0:15，或直接寫秒數 0~15")
        if b <= a:
            raise gr.Error(f"「{ln}」的結束時間要比開始時間晚")
        out.append((a, b))
    return out


def _make_segments(lm, mode, ranges_text):
    """示範影片怎麼切：一次跳完＝整段（內部每約 5 秒給一次回饋）；分段＝使用者自己填的時間範圍。"""
    t_end = float(lm["time"].iloc[-1])
    if str(mode).startswith("一次"):
        t0, t1 = active_range(lm)
        if t1 - t0 < 1.0:
            raise gr.Error("示範影片裡找不到足夠的動作，請確認人有入鏡、有在動")
        n = max(1, int(round((t1 - t0) / CHUNK_SEC)))
        edges = np.linspace(t0, t1, n + 1)
        rows = [(f"{_fmt_t(edges[i])}–{_fmt_t(edges[i + 1])}", edges[i], edges[i + 1]) for i in range(n)]
    else:
        rg = _parse_ranges(ranges_text)
        if not rg:
            raise gr.Error("你選了「分段」：請填每一段的時間，一行一段，例如\n0:00~0:15\n0:15~0:30")
        for a_, b_ in rg:
            if a_ >= t_end:
                raise gr.Error(f"{_fmt_t(a_)} 超過影片長度（{_fmt_t(t_end)}）")
        rows = [(f"第 {i + 1} 段（{_fmt_t(a_)}–{_fmt_t(min(b_, t_end))}）", a_, min(b_, t_end)) for i, (a_, b_) in enumerate(rg)]
    return pd.DataFrame([[i + 1, nm, round(float(a_), 2), round(float(b_), 2)] for i, (nm, a_, b_) in enumerate(rows)],
                        columns=SEG_HEADERS)


def _save_small_copy(src, dst, height=480, copy_on_fail=True, crf=28):
    """示範影片只用來預覽，縮成 480p、把時間資訊放在檔案開頭存起來（原檔常常上百 MB，瀏覽器會讀不到長度）。
    回傳 (成功, 失敗原因)；失敗就直接複製原檔。"""
    why = ""
    try:
        import subprocess
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        vf = f"scale=-2:'min(ih,{height})',format=yuv420p"
        tries = [["-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)],
                 ["-vf", vf, "-c:v", "mpeg4", "-q:v", "3" if crf < 24 else "6"],
                 ["-c", "copy"]]
        for opts in tries:
            r = subprocess.run([exe, "-y", "-v", "error", "-i", src, "-an", *opts, "-movflags", "+faststart", dst],
                               capture_output=True, timeout=900)
            if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0:
                return True, ""
            why = (r.stderr or b"").decode("utf-8", "ignore").strip()[-200:]
    except ImportError:
        why = "沒有安裝 imageio-ffmpeg"
    except Exception as e:  # noqa: BLE001
        why = str(e)
    print("縮小影片失敗：", why)
    if copy_on_fail:
        shutil.copy(src, dst)
    return False, why


TIP_WHOLE = ('<div class="mc-tip">請上傳和示範<b>同一整段</b>的練習影片（從頭跳到尾）。'
             '開頭、結尾多出來的空白或站著不動沒關係，系統會自己對齊。</div>')
TIP_PART = ('<div class="mc-tip">請只上傳你要練習的<b>那幾段</b>：照上面填的時間範圍，一段接一段跳，'
            '不用多跳其他的。</div>')


def on_demo_upload(video):
    vids = _paths(video)
    return _preview_copy(vids[0]) if vids else None


def _file_md5(p):
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_same_demo(video):
    """影片庫裡有沒有同一支影片（內容一模一樣，或就是某支標準自己存的預覽檔）。回傳名稱或 None。"""
    try:
        md, sz = _file_md5(video), os.path.getsize(video)
    except OSError:
        return None
    for n in list_standards():
        d = os.path.join(STANDARD_DIR, n)
        try:
            with open(os.path.join(d, "standard.json"), encoding="utf-8") as f:
                if json.load(f).get("source_md5") == md:
                    return n
        except Exception:  # noqa: BLE001
            pass
        dm = os.path.join(d, "demo.mp4")
        if os.path.exists(dm) and os.path.getsize(dm) == sz and _file_md5(dm) == md:
            return n
    return None


def do_build(video, multi, who, name, mirror=False, progress=gr.Progress()):
    """上傳整支示範影片 → 擷取骨架（單人，或多人時只取指定那一位）→ 依選的切法切好 → 存進影片庫。"""
    videos = _paths(video)
    if not videos:
        raise gr.Error("請先上傳示範影片")
    video = videos[0]
    name = (name or "").strip()
    same = _find_same_demo(video)                  # 同一支影片之前存過 → 更新那一筆，不重複存
    replace_old = None
    if not name:                                   # 名稱選填：沒填就用檔名，重複就加編號
        if same:
            name = same
        else:
            base, name, k = _stem(video), _stem(video), 2
            while name in list_standards():
                name, k = f"{base} {k}", k + 1
    elif re.search(r'[\\/:*?"<>|]', name) or name in (".", ".."):
        raise gr.Error("名稱不能包含 \\ / : * ? \" < > | 這些符號")
    elif name in list_standards() and name != same:
        raise gr.Error(f"影片庫裡已經有另一支叫「{name}」的影片，請換個名稱（或留空讓系統自己取）")
    if same and name != same:                      # 同一支影片但換了名稱 → 改名（舊的那筆會被取代）
        replace_old = same
    overwrite = name in list_standards()
    who_i = _who(multi, who)
    from_preview = False
    if same and overwrite:
        d0 = os.path.join(STANDARD_DIR, same)
        dm = os.path.join(d0, "demo.mp4")
        try:
            from_preview = os.path.exists(dm) and os.path.getsize(dm) == os.path.getsize(video) and _file_md5(dm) == _file_md5(video)
            with open(os.path.join(d0, "standard.json"), encoding="utf-8") as f:
                sd0 = json.load(f)
            if (from_preview and name == same and sd0.get("lm_version") == LM_VERSION
                    and sd0.get("who") == (-1 if who_i is None else int(who_i)) and bool(sd0.get("mirrored")) == bool(mirror)):
                return (f"✅ 示範影片「{name}」的設定沒有變（人、左右相反都一樣），直接用現有的，不用重新抓。"
                        "下一步：到「② 上傳練習影片」。", *_refresh_lib(select=name), gr.update(selected="input"))
        except Exception:  # noqa: BLE001
            pass
    lm, demo_skel = _lm_for(video, who_i, progress, 0.8)
    rtm_src = lm.attrs.get("rtm_csv")
    progress(0.85, desc="整理示範動作…")
    seg = _make_segments(lm, CUT_MODES[0], "")      # 存的是整支；要分段是在「② 上傳練習影片」依時間重新切
    try:
        std = build_standard(lm, seg, name, sets=1, mirror=bool(mirror), align="global")
    except ValueError as e:
        raise gr.Error(str(e))
    d = os.path.join(STANDARD_DIR, name)
    try:                                           # 記下來源影片的指紋與骨架版本（之後判斷重複、提醒舊版）
        sj = os.path.join(d, "standard.json")
        with open(sj, encoding="utf-8") as f:
            sd = json.load(f)
        sd["source_md5"], sd["lm_version"] = _file_md5(video), LM_VERSION
        sd["who"] = -1 if who_i is None else int(who_i)
        with open(sj, "w", encoding="utf-8") as f:
            json.dump(sd, f, ensure_ascii=False, indent=2)
    except Exception as e:  # noqa: BLE001
        print("記錄來源影片失敗：", e)
    if rtm_src and os.path.exists(rtm_src):
        shutil.copy(rtm_src, os.path.join(d, "demo_rtmpose.csv"))
    old_demo = os.path.join(d, "demo.mp4")
    if overwrite and os.path.exists(old_demo) and os.path.getsize(old_demo) == os.path.getsize(video) \
            and _file_md5(old_demo) == _file_md5(video):
        ok, why = True, ""                          # 上傳的就是已存的預覽檔 → 不用再壓縮一次（避免越壓越糊）
    else:
        ok, why = _save_small_copy(video, old_demo, height=720, crf=18)     # 示範影片要拿來重新抓骨架時畫質才不會掉太多
    tp = os.path.join(d, "thumb.jpg")
    if os.path.exists(tp):
        os.remove(tp)                               # 縮圖下次進影片庫會重新產生
    if demo_skel and os.path.exists(demo_skel):            # 示範的「抓人確認」影片（縮小存）
        _save_small_copy(demo_skel, os.path.join(d, "demo_skeleton.mp4"), height=360)
    if replace_old and replace_old != name:
        try:
            delete_standard(replace_old)
        except Exception as e:  # noqa: BLE001
            print("刪除舊名稱失敗：", e)
    lines = [f"✅ 示範影片「{name}」的動作抓好了。下一步：到「② 上傳練習影片」。"]
    if same:
        lines.append("\n♻️ 這支影片之前存過，已用新設定更新同一筆，影片庫不會多出重複的影片。")
    if from_preview:
        lines.append("\n⚠️ 這次是從影片庫存的縮小預覽檔重新抓的，精準度比原影片略低；有原檔的話，建議直接上傳原檔。")
    wi = lm.attrs.get("who_info")
    if wi:
        lines.append(f"\n👤 系統在畫面裡數到 **{wi[0]} 個人**，分析的是**左邊數來第 {wi[1]} 位**。"
                     "如果人數或位置不對，請回上面改號碼再按一次；到「② → 分析完 → 抓人確認」可以看標出來的影片。")
    if not ok:
        lines.append(f"\n⚠️ 沒辦法把預覽影片縮小（{why or '原因不明'}），已直接複製原檔，②裡的影片時間軸可能顯示不正常。"
                     "請安裝 imageio-ffmpeg（頁面最上方有「一鍵安裝」）後重新上傳。")
    return ("\n".join(lines), *_refresh_lib(select=name), gr.update(selected="input"))


def _refresh_lib(select=None):
    """更新所有「影片庫下拉選單」與清單。select：同時把「步驟 1」選成這支（剛存好的影片）。"""
    names = list_standards()
    a = gr.update(choices=names, value=select) if select else gr.update(choices=names)
    return (a, gr.update(choices=names), gr.update(choices=names), library_table())


# ---------------- ② 練習分析 ----------------
def _trim_and_check(lm, trim, std, check=True):
    """依「從你影片的第幾秒到第幾秒」裁掉開頭／結尾多餘的部分，並檢查長度跟選的示範片段差多少。"""
    t0, t1 = (_num(trim[0]), _num(trim[1])) if trim else (None, None)
    if t0 is None and t1 is None:                  # 沒有手動裁切 → 自動去掉開頭／結尾站著不動的部分，避免對不齊
        try:
            t0, t1 = active_range(lm)
        except Exception:  # noqa: BLE001
            t0 = t1 = None
        if t0 is not None and (t0 - float(lm["time"].iloc[0])) + (float(lm["time"].iloc[-1]) - t1) < 0.5:
            t0 = t1 = None
    if t0 is not None or t1 is not None:
        t = lm["time"]
        pad = 3 * float(t.diff().median()) if len(t) > 3 else 0.0       # 多留 3 幀：平滑（中位數）在邊界才會和示範算得一樣
        keep = (t >= (t0 - pad if t0 is not None else -1e9)) & (t <= (t1 + pad if t1 is not None else 1e9))
        if keep.sum() < 10:
            raise gr.Error("你填的「開始／結束秒」把影片裁得太短了，請確認秒數")
        lm = lm[keep].reset_index(drop=True)
    dur = float(lm["time"].iloc[-1] - lm["time"].iloc[0]) if len(lm) > 1 else 0.0
    mv = std["moves"]
    want = (mv[-1]["end"] - mv[0]["start"]) * int(std.get("sets") or 1)
    lo, hi = C.SYNC_LEN_RATIO
    note = None
    if check and want > 0 and dur > 0 and not (lo <= dur / want <= hi):
        note = (f"你的影片長 {dur:.0f} 秒，但你選的示範片段約 {want:.0f} 秒（相差 {dur / want:.1f} 倍）。"
                "請確認選的片段跟你跳的一樣；影片開頭或結尾有多的部分可以用「進階」裁掉。")
    return lm, note


def _custom_std(std_name, ranges_text):
    """「分段」：用使用者填的時間範圍，從示範影片的骨架重新切出標準（只用這次分析，不改影片庫裡存的）。"""
    p = os.path.join(STANDARD_DIR, std_name, "demo_landmarks.csv")
    if not os.path.exists(p):
        raise gr.Error("這支示範影片沒有存骨架資料，沒辦法重新分段，請到「① 上傳示範影片」重新上傳")
    demo_lm = load_landmarks(p)
    seg = _make_segments(demo_lm, CUT_MODES[1], ranges_text)
    try:
        std = build_standard(demo_lm, seg, std_name, save=False, align="global")
    except ValueError as ex:
        raise gr.Error(str(ex))
    return std, f"分段：{len(seg)} 段"


def _demo_skel(std_name):
    p = os.path.join(STANDARD_DIR, std_name, "demo_skeleton.mp4")
    return p if os.path.exists(p) else None


def _joint_detail(res):
    jt = res.get("joints")
    if jt is None or not len(jt):
        return pd.DataFrame()
    return jt.copy()


def make_course_data(std_name, std, lm, res, mirror=False):
    """把這次分析的「示範那一段」和「你的那一段」的逐幀特徵整理好，給「詳細分析」用（也會存進練習紀錄）。"""
    try:
        mv = std["moves"]
        d0, d1 = mv[0]["start"], mv[-1]["end"]
        df = std["features"]
        demo_feat = df[(df["time"] >= d0 - 1e-6) & (df["time"] <= d1 + 1e-6)].reset_index(drop=True)
        mr = res["moves"]
        u0, u1 = float(mr["使用者開始秒"].min()), float(mr["使用者結束秒"].max())
        uf = res["user_features"]
        user_feat = uf[(uf["time"] >= u0 - 1e-6) & (uf["time"] <= u1 + 1e-6)].reset_index(drop=True)
        mae = {}
        if "joints" in res and len(res["joints"]):
            jt = res["joints"]
            for n_, g in jt.groupby("關節"):
                v = pd.to_numeric(g["平均差"], errors="coerce").dropna()
                if len(v) and g["單位"].iloc[0] == "度":
                    mae[n_] = float(v.mean())
        demo_csv = os.path.join(STANDARD_DIR, std_name, "demo_landmarks.csv")
        demo_lm = load_landmarks(demo_csv) if os.path.exists(demo_csv) else None
        drtm = os.path.join(STANDARD_DIR, std_name, "demo_rtmpose.csv")
        urtm = lm.attrs.get("rtm_csv")
        return {"demo_feat": demo_feat, "user_feat": user_feat, "mae": mae, "user_lm": lm, "demo_lm": demo_lm,
                "user_lm_cmp": mirror_landmarks(lm) if mirror else lm,
                "ranges": {"demo": (d0, d1), "user": (u0, u1)},
                "user_rtm": pd.read_csv(urtm) if urtm and os.path.exists(urtm) else None,
                "demo_rtm": pd.read_csv(drtm) if os.path.exists(drtm) else None,
                "demo_info": CA.read_video_info(demo_lm, f"示範：{std_name}") if demo_lm is not None else {},
                "user_info": CA.read_video_info(lm, "你的影片"), "name": std_name}
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("詳細分析資料整理失敗：", e)
        return None


COURSE_EMPTY_TEXT = "分析完成後，這裡會顯示詳細的分析結果。"
COURSE_JOINTS = C.ANGLE_NAMES + C.EXTRA_ANGLE_FEATURES        # 可以選來看的角度（12 個關節角度＋11 個姿態角度）


def course_view(joint, data):
    """「詳細分析」：依選的關節重新計算並畫圖。回傳 18 個東西，順序同 build_course_panel 的 outputs。"""
    E = pd.DataFrame()
    empty = (COURSE_EMPTY_TEXT, E, E, None, E, None, E, None, "", None, E, E, None, "", None, E, E, E)
    if not data:
        return empty
    joint = joint or "右肘"
    out = CA.build(data, joint)
    if "figs" not in out:
        return (out.get("text", ""),) + empty[1:]
    f = out["figs"]
    w5 = out.get("w5") or {}
    p33 = out.get("p33") or {}
    hs = out.get("hands") or {}
    return (out["text"], out["info"], p33.get("table", E), f["angles"], out["stats"], f["features"], out["joints_all"],
            f["wavelet"], out["w5_text"], f.get("rtm"), w5.get("parts", E), w5.get("angles", E),
            f.get("p33"), hs.get("text", ""), f.get("hands"), hs.get("det", E), hs.get("gest", E), hs.get("match", E))


def build_course_panel():
    """畫出「詳細分析」的所有區塊（結果頁和練習紀錄頁共用）。回傳 (關節下拉選單, outputs 清單)。"""
    joint = gr.Dropdown(choices=COURSE_JOINTS, value="右肘", label="要看哪一個關節／角度（選了，下面「角度」相關的區塊會跟著換）",
                        interactive=True)
    c_text = gr.Markdown(COURSE_EMPTY_TEXT)
    with gr.Accordion("影片資訊（寬、高、fps、幀數、長度、偵測率）", open=False):
        c_info = gr.Dataframe(interactive=False, show_label=False)
    with gr.Accordion("手指與手勢（偵測概況、手勢時間軸、手指彎曲曲線）", open=True):
        c_htext = gr.Markdown()
        c_hfig = gr.Plot(show_label=False)
        c_hdet = gr.Dataframe(interactive=False, label="手指偵測概況")
        c_hgest = gr.Dataframe(interactive=False, label="各手勢出現的比例")
        c_hmatch = gr.Dataframe(interactive=False, label="對齊後的手勢吻合率")
    with gr.Accordion("33 個關鍵點（哪個點和示範差最多）", open=True):
        gr.Markdown("把你的動作對齊示範後，逐點比較位置（以髖為原點、軀幹長為單位）。臉、手掌、腳跟、腳尖也都算進來。")
        c_p33fig = gr.Plot(show_label=False)
        c_w3 = gr.Dataframe(interactive=False, show_label=False)
    with gr.Accordion("角度時間序列（示範 vs 你）", open=True):
        c_f1 = gr.Plot(show_label=False)
    with gr.Accordion("動作特徵（Mean、Std、Min、Max、ROM、CV、角速度）", open=True):
        c_stats = gr.Dataframe(interactive=False, show_label=False)
        c_f2 = gr.Plot(show_label=False)
        gr.Markdown("**全部角度一次看**（ROM＝活動範圍；Std＝波動；角速度＝動作快慢；MAE＝對齊後和示範的平均角度差）")
        c_all = gr.Dataframe(interactive=False, show_label=False)
    with gr.Accordion("動作節奏（小波時頻圖）", open=False):
        c_f3 = gr.Plot(show_label=False)
    with gr.Accordion("兩種姿態模型對照（RTMPose 與 MediaPipe）", open=False):
        c_w5text = gr.Markdown()
        c_w5fig = gr.Plot(show_label=False)
        c_w5parts = gr.Dataframe(interactive=False, label="每個部位")
        c_w5ang = gr.Dataframe(interactive=False, label="八個主要角度")
    return joint, [c_text, c_info, c_w3, c_f1, c_stats, c_f2, c_all, c_f3, c_w5text, c_w5fig, c_w5parts, c_w5ang,
                   c_p33fig, c_htext, c_hfig, c_hdet, c_hgest, c_hmatch]


def _run_analysis(std_name, lm, mirror, user, save_hist, stem, skel, progress, sel=None, trim=None):
    """分析一支練習影片的骨架資料，回傳介面要顯示的所有東西。
    sel：(一次跳完／分段, 分段時間文字)。"""
    mode, ranges = (sel if sel else (CUT_MODES[0], ""))
    rtm_csv = lm.attrs.get("rtm_csv")
    if str(mode).startswith("一次"):
        std, seg_note = load_standard(std_name), ""
    else:
        std, seg_note = _custom_std(std_name, ranges)
    lm, len_note = _trim_and_check(lm, trim, std, check=False)
    if rtm_csv:
        lm.attrs["rtm_csv"] = rtm_csv
    progress(0.6, desc="找出你跳的是示範的哪一段，並比對動作…")
    try:
        res, std, info = analyze_auto(std, lm, mirror=bool(mirror))
    except ValueError as e:
        raise gr.Error(f"分析失敗：{e}")
    part = f"示範第 {info['起']}–{info['迄']} 秒" if info else ""
    if seg_note:
        part = f"{seg_note}　{part}".strip()
    p_moves, p_joints = save_result(res, OUT, stem)
    files_out = [p_moves, p_joints]
    for suffix in ("八拍明細", "各組結果"):
        p = os.path.join(OUT, f"{stem}_{suffix}.csv")
        if os.path.exists(p):
            files_out.append(p)
    progress(0.7, desc="產生「示範 vs 你」動畫…")
    cmp_path = None
    demo_lm_csv = os.path.join(STANDARD_DIR, std_name, "demo_landmarks.csv")
    if os.path.exists(demo_lm_csv):
        try:
            u = mirror_landmarks(lm) if mirror else lm
            cmp_path = ui_render.render_compare_video(
                std, res, load_landmarks(demo_lm_csv), u, os.path.join(OUT, f"{stem}_示範vs你.mp4"),
                progress=lambda p: progress(0.7 + 0.25 * p, desc="產生「示範 vs 你」動畫…"))
        except Exception as e:          # 動畫失敗不影響分析結果
            print("示範 vs 你 動畫產生失敗：", e)
    course = make_course_data(std_name, std, lm, res, bool(mirror))
    plt.close("all")
    f_bar = plots.move_scores_bar(res)
    f_ang = plots.angle_comparison(res)
    f_tl = plots.full_timeline(res, std)
    html = ui_render.result_html(res)
    summ = summary_text(res)
    if part:
        summ = f"**練習片段：{part}**\n\n" + summ
    try:
        if standard_info(std_name).get("lm_version") != LM_VERSION:
            summ = ("⚠️ **這支示範影片是舊版程式抓的骨架**（抓人方式和現在不同，可能抓到不同的人）。同一支影片分數可能不到 100；"
                    "請到「① 上傳示範影片」選這支舊影片、名稱不用改、按「下一步」重新抓一次。\n\n") + summ
    except Exception:  # noqa: BLE001
        pass
    if save_hist:                      # 分析一完成就存：結果頁、圖、動畫、詳細分析資料都留著，之後在「③ 練習紀錄」回頭看
        import datetime as _dt
        history.append(res, (user or "").strip() or _dt.datetime.now().strftime("練習 %m-%d %H:%M"), stem, segment=part,
                       summary_md=summ, figs={"bar": f_bar, "angle": f_ang, "timeline": f_tl}, html=html, video=cmp_path,
                       course=course, joints=_joint_detail(res))
    cols = ["動作編號", "動作名稱", "相似度分數", "角度分", "幅度分", "節奏分",
            "速度比(使用者/示範)", "主要問題", "改善建議"]
    if "手勢" in res["moves"] and res["moves"]["手勢"].astype(str).str.len().gt(0).any():
        cols.insert(6, "手勢")
    table = res["moves"][(["組別"] if "組別" in res["moves"] else []) + cols]
    outs = (html, cmp_path, f_bar, f_ang, f_tl, summ, table, _joint_detail(res),
            skel if skel and os.path.exists(skel) else None, _demo_skel(std_name), files_out,
            gr.update(choices=history.users()), course)
    return outs, res


def _people_for(video, progress):
    """多人影片：每個人各一份骨架（由畫面左到右），同一支影片只跑一次。回傳 (people, skel_path)。"""
    stem = _stem(video)
    os.makedirs(OUT, exist_ok=True)
    key = f"{stem}_{os.path.getsize(video)}_{LM_VERSION}_multi"
    skel = os.path.join(OUT, f"{key}_skeleton.mp4")
    lm_csv = os.path.join(OUT, f"{key}_landmarks.csv")
    if os.path.exists(person_csv(lm_csv, 0)):
        progress(0.3, desc="使用上次的骨架結果…")
        people, k = [], 0
        while os.path.exists(person_csv(lm_csv, k)):
            people.append(load_landmarks(person_csv(lm_csv, k))); k += 1
    else:
        progress(0, desc="找出畫面裡的每個人…（影片越長越久）")
        people = _extract_multi(video, lm_csv, skel, progress)
    return people, skel


def _people_preview(video, people):
    """在影片中間的一格畫面上，把每個人標上號碼，讓使用者看自己是第幾位。回傳 RGB 影像（numpy）。"""
    import cv2
    from pose_extract import open_video
    cap, tmp = open_video(video)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 3, 0))
        ok, frame = cap.read()
    finally:
        cap.release()
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    if not ok:
        return None
    h, w = frame.shape[:2]
    fi = max(n // 3, 0)
    for k, lm in enumerate(people):
        row = lm.iloc[min(fi, len(lm) - 1)]
        if not row.get("detected", 1):
            ok_rows = lm[lm["detected"] > 0]
            if not len(ok_rows):
                continue
            row = ok_rows.iloc[len(ok_rows) // 2]
        cx = float((row["x23"] + row["x24"]) / 2 * w); cy = float((row["y11"] + row["y23"]) / 2 * h)
        r = max(int(min(w, h) * 0.05), 18)
        cv2.circle(frame, (int(cx), int(cy)), r, (83, 74, 183), -1)
        cv2.circle(frame, (int(cx), int(cy)), r, (255, 255, 255), 3)
        cv2.putText(frame, str(k + 1), (int(cx) - r // 2, int(cy) + r // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    r / 22.0, (255, 255, 255), 3, cv2.LINE_AA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def do_detect_people(video, progress=gr.Progress()):
    """「偵測畫面裡的人」：標上號碼讓使用者選自己。"""
    vids = _paths(video)
    if not vids:
        raise gr.Error("請先上傳你的影片")
    people, _ = _people_for(vids[0], progress)
    img = _people_preview(vids[0], people)
    n = len(people)
    txt = (f"偵測到 **{n} 個人**。看圖上的號碼，把要分析的那一位（左邊數來第幾位）填在上面的欄位。" if n > 1
           else "只偵測到 1 個人，填 1 就可以了。")
    return img, txt


def _analyze_one(std_name, video, mirror, user, save_hist, progress, who=None, sel=None, trim=None):
    """分析一支練習影片 → [(標籤, 介面輸出, 分析結果)]。who：由左數來第幾位（0 起算），None＝自動挑主角。"""
    stem = _stem(video)
    sub = lambda p, desc=None: progress(0.55 * p, desc=desc)
    lm, skel = _lm_for(video, who, sub, scale=1.0)
    label = "" if who is None else f"第{int(who) + 1}位"
    sub2 = lambda p, desc=None: progress(0.55 + 0.45 * p, desc=desc)
    outs, res = _run_analysis(std_name, lm, mirror, user, save_hist, f"{stem}_{label}" if label else stem, skel, sub2,
                              sel, trim)
    return [(f"{stem}・{label}" if label else stem, outs, res)]


def _batch_html(rows):
    """多支影片的總表：每支一列，點下拉選單可以看各支的詳細結果。"""
    best = max(r[1] for r in rows)
    out = ['<div class="mc-batch"><div class="mc-batch-title">這次分析了 '
           f'{len(rows)} 筆（每支影片、每個人各一筆），平均 {sum(r[1] for r in rows) / len(rows):.1f} 分・最高 {best:.1f} 分'
           '（用下面的選單切換要看哪一筆）</div><table><tr><th>#</th><th>影片</th><th>總分</th><th>最需要改善</th></tr>']
    for i, (name, score, worst) in enumerate(rows, 1):
        t, cls = ui_render.grade(score)
        out.append(f'<tr><td>{i}</td><td>{ui_render._e(name)}</td>'
                   f'<td><span class="mc-pill mc-{cls}">{score:.1f}・{t}</span></td><td>{ui_render._e(worst)}</td></tr>')
    out.append("</table></div>")
    return "".join(out)


def do_analyze(std_name, user, video, save_hist, mirror, who=None, mode=None, ranges="",
               t_from=None, t_to=None, progress=gr.Progress()):
    """可以一次上傳好幾支練習影片（例如練了 15 遍）：逐支分析、每支都存進練習紀錄。"""
    videos = _paths(video)
    if not std_name:
        raise gr.Error("請先在「② 上傳練習影片」選擇示範影片")
    if not videos:
        raise gr.Error("請先上傳你的影片")
    mode = mode or CUT_MODES[0]
    if not str(mode).startswith("一次"):
        if not _parse_ranges(ranges):
            raise gr.Error("你選了「分段」：請先填每一段的時間，一行一段，例如 0:00~0:15")
    sel = (mode, ranges)
    n = len(videos)
    store, rows, labels = {}, [], []
    for i, v in enumerate(videos):
        sub = (lambda p, desc=None, i=i: progress((i + p) / n, desc=f"第 {i + 1}/{n} 支：{desc or ''}")) \
            if n > 1 else progress
        for name, outs, res in _analyze_one(std_name, v, mirror, user, save_hist, sub, who, sel, (t_from, t_to)):
            label = f"{len(labels) + 1}. {name}"
            store[label] = outs
            labels.append(label)
            if res["總分"] >= C.GRADE_GOOD:
                worst = "整體良好"
            else:
                tag = res.get("系統判定錯誤類型") or ""
                worst = f"{res.get('最需改善動作名稱') or ''}・{tag}".strip("・") or "—"
            rows.append((name, res["總分"], worst))
    first = store[labels[0]]
    many = len(labels) > 1
    batch = (gr.update(value=_batch_html(rows), visible=many),
             gr.update(choices=labels, value=labels[0], visible=many), store)
    return first + batch + ("✅ 分析完成，結果在下面。若有存紀錄，可到「③ 練習紀錄」回頭看。",)


def do_analyze_safe(*args, progress=gr.Progress()):
    """分析失敗時，把原因直接寫在按鈕下方（不只是會消失的彈出訊息）。"""
    try:
        return do_analyze(*args, progress=progress)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        msg = getattr(e, "message", None) or str(e)
        return (*(gr.update() for _ in range(16)), f"❌ **分析沒有成功：** {msg}")


def do_build_safe(*args, progress=gr.Progress()):
    """建立示範影片失敗時，把原因寫在按鈕下方（不只是會消失的彈出訊息）。"""
    try:
        return do_build(*args, progress=progress)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        msg = getattr(e, "message", None) or str(e)
        return (f"❌ **沒有成功：** {msg}", *(gr.update() for _ in range(5)))


def show_batch_item(label, store):
    if not store or label not in store:
        return tuple(gr.update() for _ in range(13))
    return store[label]


# ---------------- ② 練習紀錄 ----------------
def _cards(items):
    """一排統計卡片。items: [(標題, 數字或文字, 小字), ...]"""
    h = "".join(f'<div class="mc-set"><div class="mc-set-name">{t}</div><div class="mc-set-score">{v}</div>'
                f'<div class="mc-set-tag">{sub}</div></div>' for t, v, sub in items)
    return f'<div class="mc-wrap"><div class="mc-sets">{h}</div></div>'


def _grade(x):
    return "🟢" if x >= 85 else "🟡" if x >= 70 else "🔴"


def do_history(user, std_name):
    h = history.load(user or None, std_name or None)
    plt.close("all")
    fig = plots.trend(h)
    if h.empty:
        return (pd.DataFrame(), fig, '<div class="mc-tip">還沒有練習紀錄。到「② 上傳練習影片」完成一次分析，結果就會出現在這裡。</div>',
                gr.update(choices=[], value=None), gr.update(visible=False), [])
    sc = pd.to_numeric(h["總分"], errors="coerce")
    best = f"{sc.max():.1f}"
    diff = sc.iloc[-1] - sc.iloc[0] if len(h) >= 2 else None
    cards = [("練習次數", f"{len(h)} 次", f"{h['使用者'].nunique()} 個練習名稱" if "使用者" in h else ""),
             ("最近一次", f"{sc.iloc[-1]:.1f}", str(h["時間"].iloc[-1])[:16]),
             ("最高分", best, ""),
             ("平均", f"{sc.mean():.1f}", "")]
    if diff is not None:
        cards.append(("比第一次", f"{'▲' if diff >= 0 else '▼'} {abs(diff):.1f}", "進步" if diff >= 0 else "退步"))
    d = sc.diff()
    raw = h
    h = h.assign(比上次=[("" if pd.isna(x) else f"{'▲' if x >= 0 else '▼'} {abs(x):.1f}") for x in d],
                 等級=[_grade(x) for x in sc])
    h = h.rename(columns={"使用者": "練習名稱", "健康操": "示範影片"})
    cols = [c for c in ["時間", "練習名稱", "示範影片", "片段", "等級", "總分", "比上次", "最需改善動作"] if c in h.columns]
    show = h[cols][::-1].reset_index(drop=True)                       # 新的在最上面
    ids = [str(x) for x in h["紀錄ID"][::-1]] if "紀錄ID" in h.columns else []
    return show, fig, _cards(cards), gr.update(choices=history.choices(raw), value=None), gr.update(visible=False), ids


def _rec_select(evt: gr.SelectData, ids):
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if ids and 0 <= int(idx) < len(ids) and ids[int(idx)] != "nan":
        return gr.update(value=ids[int(idx)])
    return gr.update()


def do_del_rec(rid, sure, user, std_name):
    if not rid:
        raise gr.Error("請先點一列打開要刪除的練習")
    if not sure:
        raise gr.Error("請先勾選「我確定要刪除這一筆」")
    history.delete(rid)
    return (*do_history(user, std_name), gr.update(value=False))


def do_show(rec_id):
    """打開某一次練習：結果卡片、示範 vs 你動畫、摘要、逐動作表、圖、詳細分析資料。"""
    if not rec_id:
        return "", None, "", pd.DataFrame(), [], None
    d = history.load_detail(rec_id)
    if not d:
        return "", None, "（這是舊版留下的紀錄，沒有保存完整分析；新的練習都會保存）", pd.DataFrame(), [], None
    return d["html"], d["video"], d["summary"] or "（沒有摘要）", d["moves"], d["images"], d.get("course")


def refresh_users():
    return gr.update(choices=history.users())


# ---------------- ③ 影片庫 / 步驟 2 選片段 ----------------
SEG_SHOW = ["動作", "名稱", "開始(秒)", "結束(秒)", "主要活動"]


def _eights_text(info):
    e = sorted({round(m.get("eights") or 0) for m in info["moves"]})
    return "、".join(str(x) for x in e if x) + " 個八拍" if any(e) else "八拍數未設定"


def _imread_rgb(p):
    import cv2
    try:
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)      # 中文路徑也讀得到（cv2.imread 在 Windows 讀不到）
        if im is not None:
            return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001
        pass
    return None


def _imwrite(p, bgr):
    """cv2.imwrite 在 Windows 遇到中文路徑會默默失敗，所以改用 imencode 再寫檔。"""
    import cv2
    try:
        ok, buf = cv2.imencode(os.path.splitext(p)[1] or ".jpg", bgr)
        if ok:
            buf.tofile(p)
    except Exception:  # noqa: BLE001
        pass


def _thumb(name):
    """影片庫縮圖（回傳圖片資料，不回傳路徑）：從示範影片抓一張畫面，存在該影片的資料夾當快取。"""
    import cv2
    p = os.path.join(STANDARD_DIR, name, "thumb.jpg")
    if os.path.exists(p):
        im = _imread_rgb(p)
        if im is not None:
            return im
    v = _demo_video(name)
    try:
        if v:
            from pose_extract import open_video
            cap, tmps = open_video(v)               # 中文路徑在 Windows 會自動走英文暫存路徑
            try:
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 5, 0))
                ok, fr = cap.read()
            finally:
                cap.release()
                for f in tmps:
                    if os.path.exists(f):
                        os.remove(f)
            if ok:
                h, w = fr.shape[:2]
                s = min(1.0, 360 / h)
                fr = cv2.resize(fr, (int(w * s), int(h * s)))
                _imwrite(p, fr)
                return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    except Exception:  # noqa: BLE001
        pass
    return np.full((270, 480, 3), 70, np.uint8)


def _lib_gal_data():
    names = list_standards()
    items = []
    for n in names:
        try:
            dur = standard_info(n).get("duration", "")
        except Exception:  # noqa: BLE001
            dur = ""
        items.append((_thumb(n), f"{n}　{_fmt_t(float(dur)) if dur not in ('', None) else ''}"))
    while items and len(items) < 4:            # 只有一兩支時，補空位，不然縮圖會撐滿整個畫面
        items.append((np.full((270, 480, 3), 30, np.uint8), " "))
    return items, names


def _lib_gal_refresh():
    items, names = _lib_gal_data()
    return gr.update(value=items), names


def _lib_gal_select(evt: gr.SelectData, names):
    i = evt.index if isinstance(evt.index, int) else evt.index[0]
    return gr.update(value=names[int(i)]) if names and 0 <= int(i) < len(names) else gr.update()


def _lib_pick(name):
    if not name:
        return None, "", "👆 點一下上面的影片，這裡會顯示預覽與動作清單。"
    try:
        info = standard_info(name)
    except Exception as e:  # noqa: BLE001
        gr.Warning(f"讀不到「{name}」的資料（資料夾可能被刪過或損壞）：{e}")
        return None, "", "⚠️ 這支影片的資料讀不到，可以到「④ 影片庫」刪掉它再重新上傳。"
    h = history.load(None, name)
    used = len(h)
    last = f"{pd.to_numeric(h['總分'], errors='coerce').iloc[-1]:.1f}" if used else "—"
    dur = info.get("duration", "")
    cards = _cards([("長度", _fmt_t(float(dur)) if dur not in ("", None) else "?", f"{dur} 秒"),
                    ("動作數", f"{len(info['moves'])} 段", f"BPM {round(info['bpm'])}" if info.get("bpm") else ""),
                    ("練習過", f"{used} 次", f"最近 {last} 分" if used else "還沒練習過"),
                    ("建立", str(info.get("created", "?"))[:10], "左右相反" if info.get("mirrored") else "")])
    lines = [f"### {name}"]
    for mv in info["moves"]:
        rng = f"{_fmt_t(mv['start'])}–{_fmt_t(mv['end'])}"
        who = f"**{mv['name']}**" + ("" if str(mv['name']).replace(" ", "").startswith(rng[:3]) else f"（{rng}）")
        lines.append(f"- {who}　主要在動：{_joint_text(mv['rom'], info.get('calib'))}")
    lines.append("\n" + describe_calib(info.get("calib")))
    v = _demo_video(name)
    if v and os.path.getsize(v) == 0:
        v = None
    return v, cards, "\n".join(lines)


def do_delete(name, sure, current):
    if not name:
        gr.Warning("請先選一支要刪除的影片")
        return ("", gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
    if not sure:
        gr.Warning("請先勾選「我確定要刪除」")
        return ("", gr.update(), gr.update(), gr.update(), gr.update(), gr.update())
    delete_standard(name)
    names = list_standards()
    cur = gr.update(choices=names, value=None) if current == name else gr.update(choices=names)
    return (f"已刪除「{name}」（練習紀錄不受影響）", cur, gr.update(choices=names),
            gr.update(choices=names, value=None), library_table(), gr.update(value=False))


def _lib_select(evt: gr.SelectData):
    row = getattr(evt, "row_value", None)
    if row:
        return row[0]
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    t = library_table()
    return t.iloc[int(idx)]["名稱"] if 0 <= int(idx) < len(t) else None


def _use_std(name):
    if not name:
        gr.Warning("請先在清單點選一支影片")
        return gr.update(), gr.update()
    return gr.update(selected="input"), gr.update(value=name)


def _moves_df(info):
    return pd.DataFrame([(m["id"], m["name"], m["start"], m["end"], _joint_text(m["rom"], info.get("calib")))
                         for m in info["moves"]], columns=SEG_SHOW)


def _std_changed(name):
    if not name:
        return None, "還沒有選示範影片，請先到「① 上傳示範影片」。", ""
    info = standard_info(name)
    dur = info.get("duration")
    dur_txt = f"{_fmt_t(dur)}（{float(dur):.0f} 秒）" if dur else "?"
    return (_demo_video(name), f"**{name}**　示範長度 {dur_txt}　（分段時間請照上面影片的 分:秒 填）", "")


def check_ready(std_name, video):
    """按「開始分析」前先檢查，缺什麼直接說（顯示在按鈕下方）。"""
    if not list_standards():
        raise gr.Error("影片庫還是空的：請先到「① 上傳示範影片」上傳一支示範影片")
    if not std_name:
        raise gr.Error("請先在「② 上傳練習影片」選擇示範影片")
    if not _paths(video):
        raise gr.Error("請先上傳你的影片")


def confirm_user(name):
    name = (name or "").strip()
    if not name:
        raise gr.Error("請先輸入名字")
    users = history.users()
    return (f'<div class="mc-ok">✓ 已設定為「{ui_render._e(name)}」，之後的練習都會記在這個名字底下</div>',
            gr.update(choices=sorted(set(users) | {name}), value=name))


THEME = gr.themes.Base(
    primary_hue="violet", secondary_hue="orange", neutral_hue="slate", radius_size="lg",
    text_size="lg", spacing_size="lg",
    font=[gr.themes.Font("Noto Sans TC"), gr.themes.Font("Microsoft JhengHei"), gr.themes.Font("PingFang TC"),
          "sans-serif"],
).set(
    body_background_fill="#F6F5FB", block_background_fill="#FFFFFF", block_border_color="#E4E1F7",
    button_primary_background_fill="#534AB7", button_primary_background_fill_hover="#3C3489",
    button_primary_text_color="#FFFFFF",
    body_background_fill_dark="#14132B", background_fill_primary_dark="#1E1C3F",
    background_fill_secondary_dark="#24224A", block_background_fill_dark="#1E1C3F",
    block_border_color_dark="#2E2B5C", border_color_primary_dark="#3C3489",
    block_label_background_fill_dark="#2A2850", block_label_text_color_dark="#CECBF6",
    block_title_text_color_dark="#CECBF6", body_text_color_dark="#EEEDFE",
    body_text_color_subdued_dark="#AFA9EC", input_background_fill_dark="#24224A",
    input_border_color_dark="#3C3489", button_primary_background_fill_dark="#D85A30",
    button_primary_background_fill_hover_dark="#993C1D", button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill_dark="#2A2850", button_secondary_text_color_dark="#EEEDFE",
    checkbox_background_color_selected_dark="#D85A30", color_accent_soft_dark="#2A2850",
)

CSS = """
.gradio-container {max-width: 1500px !important; width: 96% !important; margin: 0 auto !important;}
.gradio-container > main, .gradio-container .main, .gradio-container .app {width: 100% !important; max-width: 100% !important;}
footer {display: none !important;}
.mc-header {display:flex; align-items:center; gap:14px; padding:6px 2px 2px;}
.mc-logo {width:44px; height:44px; border-radius:50%; background:#D85A30; display:flex; align-items:center;
          justify-content:center; color:#fff; font-size:22px; flex:none;}
.mc-brand {font-size:22px; font-weight:700; letter-spacing:.5px;}
.mc-sub {font-size:13px; opacity:.75; margin-top:2px;}
.mc-step {font-weight:700; font-size:15px; margin:4px 0 -4px;}
.mc-step b {display:inline-flex; width:24px; height:24px; border-radius:50%; background:#534AB7; color:#fff;
            align-items:center; justify-content:center; margin-right:8px; font-size:13px;}
.dark .mc-step b {background:#D85A30;}
.mc-tip {font-size:13px; line-height:1.7; padding:10px 12px; border-radius:10px; background:#EEEDFE; color:#3C3489;}
.dark .mc-tip {background:#2A2850; color:#CECBF6;}
.mc-wrap {display:flex; flex-direction:column; gap:12px; color:#EEEDFE;}
.mc-hero {display:grid; grid-template-columns:150px minmax(0,1fr) 110px; gap:18px; align-items:center;
          background:#24224A; border-radius:16px; padding:16px;}
.mc-ring {width:140px; height:140px;}
.mc-body {width:100px; height:150px;}
.mc-pill {display:inline-block; border-radius:20px; padding:3px 12px; font-size:13px; margin-bottom:8px;}
.mc-label {color:#AFA9EC; font-size:13px;}
.mc-title {font-size:20px; font-weight:700; color:#fff; margin:2px 0 6px;}
.mc-detail {color:#CECBF6; line-height:1.7; font-size:14px;}
.mc-good {background:#3B6D11; color:#EAF3DE;} .mc-warn {background:#854F0B; color:#FAEEDA;}
.mc-bad {background:#A32D2D; color:#FCEBEB;} .mc-na {background:#444441; color:#F1EFE8;}
.mc-sets {display:grid; grid-template-columns:repeat(auto-fit, minmax(110px,1fr)); gap:8px;}
.mc-set {background:#24224A; border-radius:12px; padding:10px 12px; border:1px solid transparent;}
.mc-set-bad, .mc-set-warn {background:#3A2A2A; border-color:#D85A30;}
.mc-set-name, .mc-set-tag {color:#AFA9EC; font-size:12px;}
.mc-set-score {font-size:22px; font-weight:700; color:#FFFFFF;}
.mc-set-warn .mc-set-score, .mc-set-bad .mc-set-score {color:#F0997B;}
.mc-bar {height:5px; border-radius:3px; background:#3C3489; margin:4px 0;}
.mc-bar-fill {height:5px; border-radius:3px;} .mc-fill-good {background:#97C459;}
.mc-fill-warn {background:#EF9F27;} .mc-fill-bad {background:#F09595;} .mc-fill-na {background:#888780;}
.mc-moves {display:grid; grid-template-columns:repeat(auto-fit, minmax(220px,1fr)); gap:8px;}
.mc-move {background:#24224A; border-radius:12px; padding:10px 12px; display:flex; gap:12px; align-items:center;}
.mc-badge {width:42px; height:42px; border-radius:50%; display:flex; align-items:center; justify-content:center;
           font-weight:700; flex:none;}
.mc-move-name {font-weight:700; color:#fff;} .mc-move-note {font-size:13px; color:#AFA9EC;}
.mc-note-warn, .mc-note-bad {color:#F5C4B3;}
.mc-alert {background:#24224A; border-radius:12px; padding:8px 12px; color:#FAC775; font-size:13px;}
.mc-alert summary {cursor:pointer;}
.mc-batch {background:#24224A; border-radius:14px; padding:12px 14px; color:#EEEDFE; font-size:14px;}
.mc-batch-title {font-weight:700; margin-bottom:8px;}
.mc-batch table {width:100%; border-collapse:collapse;} .mc-batch th {color:#AFA9EC; font-weight:500; text-align:left;}
.mc-batch table, .mc-batch tr {background:transparent !important; border:none !important;}
.mc-batch td, .mc-batch th {padding:5px 6px; background:transparent !important; border:none !important;
                            border-bottom:1px solid #3C3489 !important;}
.mc-batch .mc-pill {margin:0;}
.mc-ok {color:#97C459; font-size:13px; padding:2px 4px;}
.mc-empty {border:1.5px dashed #534AB7; border-radius:16px; padding:48px 20px; text-align:center;}
.mc-empty-icon {font-size:36px; color:#D85A30;} .mc-empty-title {font-size:18px; font-weight:700; margin:6px 0;}
.mc-empty-text {opacity:.75; font-size:14px;}
.gradio-container .thumbnail-item .caption-label {white-space: normal !important; max-width: 100% !important; line-height: 1.3;}
/* ---- 大字版 ---- */
.gradio-container {font-size:18px !important;}
.gradio-container label span, .gradio-container .block-info, .gradio-container input, .gradio-container textarea,
.gradio-container select, .gradio-container li {font-size:18px !important;}
.gradio-container button {font-size:18px !important;}
.gradio-container button[role=tab] {font-size:20px !important; padding:12px 18px !important; font-weight:700;}
.gradio-container table td, .gradio-container table th {font-size:16px !important;}
.gradio-container button.lg {min-height:60px; font-size:21px !important;}
.mc-brand {font-size:28px;} .mc-sub {font-size:16px;}
.mc-step {font-size:22px; margin:14px 0 2px;} .mc-step b {width:32px; height:32px; font-size:17px;}
.mc-tip {font-size:16px; line-height:1.8; padding:12px 14px;}
.mc-title {font-size:24px;} .mc-detail {font-size:17px;} .mc-label {font-size:15px;}
.mc-pill {font-size:16px;} .mc-set-score {font-size:26px;} .mc-set-name, .mc-set-tag {font-size:14px;}
.mc-move-name {font-size:18px;} .mc-move-note {font-size:15px;} .mc-alert {font-size:16px;}
.mc-batch {font-size:16px;} .mc-ok {font-size:16px;}
@media (max-width: 760px) {.mc-hero {grid-template-columns:1fr;} .mc-body {display:none;}}
"""

FORCE_DARK = """() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'dark') { u.searchParams.set('__theme', 'dark'); window.location.href = u.href; }
}"""

HEADER = f"""<div class="mc-header"><div class="mc-logo">♪</div><div>
<div class="mc-brand">{C.APP_NAME}</div>
<div class="mc-sub">選一支示範影片、選要練的片段、上傳你的影片，系統告訴你哪裡跳得不一樣</div>
</div></div>"""


def _missing_pkgs():
    """缺哪些選用套件（沒裝也能跑，但抓人比較不準、示範影片縮不小）。回傳 pip 套件名稱清單。"""
    import importlib
    miss = []
    for mod, pipname in (("imageio_ffmpeg", "imageio-ffmpeg"), ("onnxruntime", "onnxruntime"), ("rtmlib", "rtmlib")):
        try:
            importlib.import_module(mod)
        except Exception:  # noqa: BLE001
            miss.append(pipname)
    return miss


def do_install():
    import subprocess
    import sys
    miss = _missing_pkgs()
    if not miss:
        return "✅ 套件都已經裝好了。", gr.update(visible=False)
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", *miss], capture_output=True, text=True, timeout=1800)
    except Exception as e:  # noqa: BLE001
        return f"❌ 安裝失敗：{e}", gr.update()
    if r.returncode == 0:
        return ("✅ 安裝完成。**請把程式關掉（終端機按 Ctrl+C）再重新執行 `python app.py`**，才會生效。", gr.update(visible=False))
    return ("❌ 安裝失敗，請在終端機自己執行：`pip install " + " ".join(miss) + "`\n\n```\n" + (r.stderr or "")[-600:] + "\n```",
            gr.update())


def _step(n, text):
    return gr.HTML(f'<div class="mc-step"><b>{n}</b>{text}</div>')


with gr.Blocks(title=C.APP_NAME, theme=THEME, css=CSS, fill_width=True,
               js=FORCE_DARK if C.UI_THEME == "stage" else None) as demo:
    gr.HTML(HEADER)
    _miss = _missing_pkgs()
    with gr.Group(visible=bool(_miss)) as grp_install:
        gr.Markdown("⚠️ **還缺幾個套件**（" + "、".join(_miss) + "）：缺 `onnxruntime`／`rtmlib` 時，畫面有多人會抓不準；"
                    "缺 `imageio-ffmpeg` 時，示範影片縮不小、時間軸會顯示不正常。按下面的按鈕自動安裝。")
        btn_install = gr.Button("一鍵安裝缺少的套件", variant="primary", size="sm")
        msg_install = gr.Markdown()
    btn_install.click(do_install, None, [msg_install, btn_install], show_progress="full", show_progress_on=[msg_install])
    _names = list_standards()
    VIDEO_TYPES = ["video", ".mp4", ".mov", ".MOV", ".avi", ".mkv", ".webm", ".m4v"]

    def who_picker(file_comp, title):
        """「影片裡不只一個人」：勾選後填「左邊數來第幾位」。示範影片和你的影片共用這組欄位。"""
        multi = gr.Checkbox(value=False, label=f"{title}畫面裡不只一個人")
        who = gr.Number(label="要分析的是左邊數來第幾位", value=1, precision=0, minimum=1, interactive=True, visible=False)
        multi.change(lambda v: gr.update(visible=v), multi, who)
        return multi, who

    with gr.Tabs(selected="demo") as tabs:
        # ================= ① 上傳示範影片 =================
        with gr.Tab("① 上傳示範影片", id="demo") as tab_d:
            with gr.Group():
                _step("▶", "之前用過的示範影片？選來載入（設定要再填一次）")
                with gr.Row():
                    old_b = gr.Dropdown(choices=_names, show_label=False, container=False, scale=5,
                                        info=None, interactive=True, allow_custom_value=False)
                    btn_old = gr.Button("用這支舊影片", variant="secondary", scale=2)
            with gr.Group() as g_demo:
                _step(1, "或：上傳新的示範影片")
                vid_b = gr.File(label="上傳示範影片（整支）", file_count="multiple", type="filepath", height=170,
                                file_types=VIDEO_TYPES)
                prev_b = gr.Video(label="預覽", interactive=False, height=300)
                multi_b, who_b = who_picker(vid_b, "示範影片")
                mirror_b = gr.Checkbox(value=False, label="示範影片左右相反（前鏡頭自拍／面對面跟做）")
                name_b = gr.Textbox(label="這支示範影片的名稱（選填）", placeholder="沒填就用檔名")
                btn_b = gr.Button("完成，開始抓示範影片的動作", variant="primary", size="lg")
                out_b = gr.Markdown("按「完成，下一步」後，處理進度和結果會顯示在這裡。")

        # ================= ② 上傳練習影片 =================
        with gr.Tab("② 上傳練習影片", id="input") as tab_in:
            with gr.Group() as g_prac:
                _step("▶", "示範影片")
                std_a = gr.Dropdown(choices=_names, visible=False, value=None)     # 不能在這裡換；要換回「① 上傳示範影片」
                std_title = gr.Markdown("還沒有選示範影片，請先到「① 上傳示範影片」。")
                btn_to_lib = gr.Button("← 要換示範影片，回到 ①", variant="secondary", size="sm")
                demo_v = gr.Video(show_label=False, interactive=False, height=280)
                _step("▶", "你要練示範的哪裡？")
                mode_a = gr.Radio(CUT_MODES, value=CUT_MODES[0], show_label=False)
                ranges_a = gr.Textbox(label="每一段的時間（一行一段；看上面的影片時間決定）", lines=4, visible=False,
                                      placeholder="0:00~0:15\n0:15~0:30\n0:30~0:45\n（也可以直接寫秒數：0~15）")

            with g_prac:
                _step("▶", "上傳你的影片")
                tip_a = gr.HTML(TIP_WHOLE)
                vid_a = gr.File(label="你跳的影片（一次分析一支）", file_count="single", file_types=VIDEO_TYPES,
                                type="filepath", height=130)
                prev_a = gr.Video(label="你的影片預覽", interactive=False, height=280)
                multi_a, who_a = who_picker(vid_a, "你的影片")
                user_a = gr.Textbox(label="練習名稱（選填，之後比較好辨認）", placeholder="例如：第一次練習、週五晚上")

                btn_a = gr.Button("開始分析", variant="primary", size="lg")
                msg_a = gr.Markdown("按「開始分析」後，進度會顯示在這裡。分析完會自動存進「③ 練習紀錄」。")
                save_a = gr.State(True)
                with gr.Accordion("進階設定（通常不用動）", open=False):
                    mirror_a = gr.Checkbox(value=False, label="前鏡頭自拍／面對面跟做（左右相反）")
                    gr.Markdown("**影片前後有多餘的部分？** 填你的影片從第幾秒開始、到第幾秒結束才是正式在跳（空白＝系統自動去掉開頭結尾站著不動的部分）。")
                    with gr.Row():
                        t_from = gr.Number(label="你的影片：從第幾秒開始", value=None)
                        t_to = gr.Number(label="到第幾秒結束", value=None)

                gr.HTML('<div class="mc-tip">拍攝小提醒：正面、全身入鏡、鏡頭固定，開頭站好不動 1 秒。</div>')
                batch_store = gr.State({})
                course_st = gr.State(None)
                batch_html = gr.HTML(visible=False)
                batch_pick = gr.Dropdown(label="查看哪一支的詳細結果", visible=False, interactive=True)
                res_html = gr.HTML(ui_render.empty_result_html())
                with gr.Tabs():
                    with gr.Tab("示範 vs 你"):
                        cmp_v = gr.Video(show_label=False, interactive=False, height=420)
                        gr.Markdown("左邊是示範、右邊是你；你還沒開始動的時候，示範也會停在對應的地方等你。")
                        summ = gr.Markdown()
                    with gr.Tab("各動作評分"):
                        tbl = gr.Dataframe(label="每個動作的分數、問題與建議", wrap=True, interactive=False)
                        bar = gr.Plot(label="各動作分數", show_label=True)
                        tl = gr.Plot(label="整段時間軸（哪一段偏差大）", show_label=True)
                    with gr.Tab("關節比較"):
                        gr.Markdown("每個動作裡，各個關節和示範差多少（平均差超過容許值才會提出建議）。")
                        ang = gr.Plot(label="角度比較圖", show_label=True)
                        jt_tbl = gr.Dataframe(label="關節明細", wrap=True, interactive=False)
                    with gr.Tab("詳細分析"):
                        joint_c, course_outputs = build_course_panel()
                    with gr.Tab("抓人確認"):
                        gr.Markdown("確認系統抓對人：黃框＝分析的那一位，灰框＝畫面裡其他人（沒有分析）。")
                        with gr.Row():
                            demo_skel_v = gr.Video(label="示範影片", interactive=False, height=360)
                            skel_v = gr.Video(label="你的影片", interactive=False, height=360)
                    with gr.Tab("下載 CSV"):
                        files = gr.File(show_label=False, file_count="multiple")

        # ================= ② 練習紀錄 =================
        with gr.Tab("③ 練習紀錄", id="history") as tab_h:
            gr.HTML('<div class="mc-tip">每次分析完都會自動存在這裡。上面看進步趨勢，<b>點下面表格的任何一列</b>就能打開那一次的完整結果。</div>')
            with gr.Row():
                user_h = gr.Dropdown(choices=history.users(), value=None, label="只看這個練習名稱（可不選）", allow_custom_value=True)
                std_h = gr.Dropdown(choices=_names, value=None, label="只看這支示範影片（可不選）")
                btn_h = gr.Button("重新整理", scale=0)
            msg_h = gr.HTML()
            trend_p = gr.Plot(label="進步趨勢", show_label=False)
            rec_ids = gr.State([])
            tbl_h = gr.Dataframe(label="練習紀錄（新的在最上面，點一列打開）", interactive=False, wrap=True)
            with gr.Group(visible=False) as det_g:
                _step("▶", "這一次的完整結果")
                rec_pick = gr.Dropdown(label="目前打開的練習（也可以用這裡切換）", choices=[], interactive=True)
                det_html = gr.HTML()
                course_h = gr.State(None)
                with gr.Tabs():
                    with gr.Tab("示範 vs 你"):
                        det_video = gr.Video(show_label=False, interactive=False, height=360)
                        det_sum = gr.Markdown()
                    with gr.Tab("各動作評分"):
                        det_tbl = gr.Dataframe(label="各動作分數與建議", wrap=True, interactive=False)
                        det_img = gr.Gallery(label="圖表", columns=3, height=280)
                    with gr.Tab("詳細分析"):
                        joint_h, course_h_outputs = build_course_panel()
                with gr.Row():
                    sure_h = gr.Checkbox(label="我確定要刪除這一筆", value=False)
                    btn_del_h = gr.Button("刪除這一筆練習", variant="stop")


        # ================= ③ 影片庫 =================
        with gr.Tab("④ 影片庫", id="library") as tab_l:
            _step("▶", "影片庫")
            gr.HTML('<div class="mc-tip">存過的示範影片都在這裡。<b>點一張縮圖</b>看預覽和每一段，再按「用這支去練習」就會到「② 上傳練習影片」。要新增示範影片請到「① 上傳示範影片」。</div>')
            lib_names = gr.State([])
            lib_gal = gr.Gallery(show_label=False, columns=4, height=420, object_fit="cover", allow_preview=False)
            lib_pick = gr.Dropdown(choices=_names, label="目前選的影片", interactive=True)
            with gr.Row():
                with gr.Column(scale=5):
                    lib_v = gr.Video(show_label=False, interactive=False, height=300)
                with gr.Column(scale=6):
                    lib_stats = gr.HTML()
                    with gr.Row():
                        btn_use = gr.Button("用這支去練習", variant="primary")
            lib_info = gr.Markdown("👆 點一下上面的影片，這裡會顯示預覽與動作清單。")
            with gr.Row():
                sure_l = gr.Checkbox(label="我確定要刪除這支影片", value=False)
                btn_del = gr.Button("刪除這支", variant="stop")
            del_msg = gr.Markdown()
            with gr.Accordion("完整清單表格", open=False):
                lib_tbl = gr.Dataframe(value=library_table(), interactive=False, show_label=False)

    # ---------------- 事件：② 上傳練習影片 ----------------
    analysis_outputs = [res_html, cmp_v, bar, ang, tl, summ, tbl, jt_tbl, skel_v, demo_skel_v, files, user_h, course_st]
    batch_outputs = [batch_html, batch_pick, batch_store]
    std_a.change(lambda n: _std_changed(n)[:2], std_a, [demo_v, std_title])
    mode_a.change(lambda m: gr.update(visible=not str(m).startswith("一次")), mode_a, ranges_a)
    mode_a.change(lambda m: TIP_WHOLE if str(m).startswith("一次") else TIP_PART, mode_a, tip_a)
    btn_to_lib.click(lambda: gr.update(selected="demo"), None, tabs)

    def _go(std, user, vids, save, mirror, multi, who, mode, ranges, tf, tt, progress=gr.Progress()):
        return do_analyze_safe(std, user, vids, save, mirror, _who(multi, who), mode, ranges, tf, tt, progress=progress)

    btn_a.click(check_ready, [std_a, vid_a], None, show_progress="hidden").success(
        _go, [std_a, user_a, vid_a, save_a, mirror_a, multi_a, who_a, mode_a, ranges_a, t_from, t_to],
        analysis_outputs + batch_outputs + [msg_a], show_progress="full", show_progress_on=[msg_a]).then(
        course_view, [joint_c, course_st], course_outputs, show_progress="hidden")
    batch_pick.change(show_batch_item, [batch_pick, batch_store], analysis_outputs).then(
        course_view, [joint_c, course_st], course_outputs, show_progress="hidden")
    joint_c.change(course_view, [joint_c, course_st], course_outputs, show_progress="hidden")

    # ---------------- 事件：① 上傳示範影片 ----------------
    def _apply_old(name):
        """選舊影片＝把它的影片放進上面的上傳區，其他設定（切法、人數、鏡像、名稱）照樣要填。"""
        # 用 gr.Warning（有叉叉可以關掉的提示）而不是 raise gr.Error：raise 的話，這個按鈕連到的每個元件都會變成「錯誤」、什麼都按不了
        if not name:
            gr.Warning("請先在左邊選一支舊的示範影片")
            return gr.update(), gr.update(), gr.update()
        v = os.path.join(STANDARD_DIR, name, "demo.mp4")
        if not os.path.exists(v) or os.path.getsize(v) == 0:
            gr.Warning(f"「{name}」沒有存影片檔（或檔案是空的），沒辦法直接套用，請重新上傳")
            return gr.update(), gr.update(), gr.update()
        return [v], v, name
    btn_old.click(_apply_old, old_b, [vid_b, prev_b, name_b])
    tab_d.select(lambda: gr.update(choices=list_standards()), None, old_b)
    vid_b.change(on_demo_upload, vid_b, prev_b)
    vid_a.change(on_demo_upload, vid_a, prev_a)
    btn_b.click(lambda: "⏳ 正在抓示範影片的動作…（影片越長越久，1 分鐘的影片約 1–2 分鐘，請不要關掉頁面）", None, out_b).then(
        do_build_safe, [vid_b, multi_b, who_b, name_b, mirror_b],
        [out_b, std_a, std_h, lib_pick, lib_tbl, tabs], show_progress="full", show_progress_on=[out_b])

    # ---------------- 事件：② 紀錄 ----------------
    hist_in = [user_h, std_h]
    hist_out = [tbl_h, trend_p, msg_h, rec_pick, det_g, rec_ids]
    btn_h.click(do_history, hist_in, hist_out)
    tbl_h.select(_rec_select, rec_ids, rec_pick)
    btn_del_h.click(do_del_rec, [rec_pick, sure_h, user_h, std_h], hist_out + [sure_h])
    user_h.change(do_history, hist_in, hist_out)
    std_h.change(do_history, hist_in, hist_out)
    # 進到這一頁時，兩個「只看…」都清成不篩選（Gradio 的下拉選單會自動選第一個選項，結果新的紀錄被篩掉看不到）
    tab_h.select(lambda: (gr.update(choices=history.users(), value=None), gr.update(choices=list_standards(), value=None)),
                 None, [user_h, std_h]).then(do_history, hist_in, hist_out)
    rec_pick.change(lambda v: gr.update(visible=bool(v)), rec_pick, det_g)
    rec_pick.change(do_show, rec_pick, [det_html, det_video, det_sum, det_tbl, det_img, course_h]).then(
        course_view, [joint_h, course_h], course_h_outputs, show_progress="hidden")
    joint_h.change(course_view, [joint_h, course_h], course_h_outputs, show_progress="hidden")

    # ---------------- 事件：③ 影片庫清單 ----------------
    def _lib_refresh():
        n = list_standards()
        return library_table(), gr.update(choices=n), gr.update(choices=n)
    tab_l.select(_lib_refresh, None, [lib_tbl, lib_pick, std_a]).then(_lib_gal_refresh, None, [lib_gal, lib_names])
    lib_tbl.select(_lib_select, None, lib_pick)
    lib_gal.select(_lib_gal_select, lib_names, lib_pick)
    lib_pick.change(_lib_pick, lib_pick, [lib_v, lib_stats, lib_info])
    btn_use.click(_use_std, lib_pick, [tabs, std_a])
    btn_del.click(do_delete, [lib_pick, sure_l, std_a], [del_msg, std_a, std_h, lib_pick, lib_tbl, sure_l]).then(
        _lib_gal_refresh, None, [lib_gal, lib_names])

if __name__ == "__main__":
    # 放在網路上（Railway／Hugging Face）時：對外開放、不自動開瀏覽器，也不把整個專案資料夾開放給網址存取
    hosted = bool(os.environ.get("PORT") or os.environ.get("SPACE_ID"))
    if hosted:
        demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), inbrowser=False)
    else:
        demo.launch(inbrowser=True, allowed_paths=[ROOT])
