"""
scoring.py — 建立標準動作、比對使用者動作、計算相似度分數、產生改善建議

主要函式：
  build_standard(demo_lm_df, segments_df, name, sets=1) → 標準動作資料（存成 CSV / JSON）
  analyze(standard, user_lm_df, user_segments=None, mirror=False) → 分析結果 dict（含逐動作 DataFrame）

重複組數：標準動作只建「一組」，sets = 練習影片要重複做幾組（例如國民健康操一組 4 個八拍、做 4 組）。
  分析時先把整組示範接起來重複 sets 次，用 DTW 在練習影片中找出每一組的範圍，
  每組內再沿用原本的流程（找動作、順序、評分、節奏、八拍），各組各自算分。
"""
import json
import os

import numpy as np
import pandas as pd

import config as C
from calibration import Knobs, estimate as estimate_calibration
from features import video_features, detection_quality, has_3d
import gestures as G
from pose_extract import mirror_landmarks
from matching import feature_matrix, dtw, locate_moves, order_score, subsequence_dtw

STANDARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "standards")
TIME_EPS = 1e-6      # 時間比較的容許誤差（CSV 讀進來的浮點數差一點點，會讓邊界那一幀被算進去或漏掉）


def _in_range(t, a, b):
    """t（Series 或陣列）落在 [a, b] 內；邊界容許 TIME_EPS 的浮點誤差。"""
    t = np.asarray(t, float)
    return (t >= a - TIME_EPS) & (t <= b + TIME_EPS)


# ====================================================================
# 標準動作
# ====================================================================
def read_segments(path_or_df):
    """示範動作分段表：欄位 動作編號, 動作名稱, 開始秒, 結束秒"""
    df = pd.read_csv(path_or_df, encoding="utf-8-sig") if isinstance(path_or_df, str) else path_or_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    need = ["動作編號", "動作名稱", "開始秒", "結束秒"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"分段表缺少欄位：{miss}（需要 {need}）")
    df = df.dropna(subset=["開始秒", "結束秒"])
    df["動作編號"] = df["動作編號"].astype(int)
    df["開始秒"] = df["開始秒"].astype(float)
    df["結束秒"] = df["結束秒"].astype(float)
    return df.sort_values("開始秒").reset_index(drop=True)


def build_standard(demo_lm_df, segments, name, save=True, eights=None, bpm=None, sets=1, mirror=False,
                   align="moves"):
    """eights：每個動作幾個八拍（之後可指出錯在第幾個八拍）；bpm：歌曲速度（記錄用）；
    sets：練習影片要把這一組重複做幾組；mirror：示範影片左右相反時先鏡像翻轉。"""
    if mirror:
        demo_lm_df = mirror_landmarks(demo_lm_df)
    seg = read_segments(segments)
    angle_mode = "3d" if has_3d(demo_lm_df) else "2d"
    feat, missing = video_features(demo_lm_df, angle_mode)
    moves, parts = [], {}
    for _, r in seg.iterrows():
        m = _in_range(feat["time"], r["開始秒"], r["結束秒"])
        sub = feat[m]
        parts[int(r["動作編號"])] = sub.reset_index(drop=True)
        if len(sub) < 5:
            raise ValueError(f"動作 {r['動作編號']} 片段太短，請檢查分段秒數")
        rom = {}
        for n in C.FEATURE_NAMES:
            v = sub[n].to_numpy(float)
            rom[n] = float(np.nanpercentile(v, 95) - np.nanpercentile(v, 5)) if np.isfinite(v).any() else 0.0
        moves.append({"id": int(r["動作編號"]), "name": str(r["動作名稱"]),
                      "start": float(r["開始秒"]), "end": float(r["結束秒"]), "rom": rom,
                      "eights": float(eights) if eights else None,
                      "eight_offset": int(round(len(moves) * eights)) if (eights and align == "global") else 0})
    std = {"name": name, "moves": moves, "order": [mv["id"] for mv in moves],
           "quality": detection_quality(demo_lm_df), "bpm": float(bpm) if bpm else None,
           "sets": max(1, int(sets or 1)), "mirrored": bool(mirror), "align": align,
           "angle_mode": angle_mode,
           "calib": estimate_calibration(feat, parts),     # 容許值：從這支標準影片自己估（不是固定數字）
           "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
           "duration": round(float(demo_lm_df["time"].iloc[-1] - demo_lm_df["time"].iloc[0]), 1) if len(demo_lm_df) else 0.0}
    if save:
        d = os.path.join(STANDARD_DIR, name)
        os.makedirs(d, exist_ok=True)
        feat.to_csv(os.path.join(d, "standard_features.csv"), index=False, encoding="utf-8-sig")
        seg.to_csv(os.path.join(d, "segments.csv"), index=False, encoding="utf-8-sig")
        with open(os.path.join(d, "standard.json"), "w", encoding="utf-8") as f:
            json.dump(std, f, ensure_ascii=False, indent=2)
        demo_lm_df.to_csv(os.path.join(d, "demo_landmarks.csv"), index=False)
    std["features"] = feat
    return std


def list_standards():
    if not os.path.isdir(STANDARD_DIR):
        return []
    return sorted(d for d in os.listdir(STANDARD_DIR)
                  if os.path.exists(os.path.join(STANDARD_DIR, d, "standard.json")))


def load_standard(name):
    d = os.path.join(STANDARD_DIR, name)
    with open(os.path.join(d, "standard.json"), encoding="utf-8") as f:
        std = json.load(f)
    feat = pd.read_csv(os.path.join(d, "standard_features.csv"), encoding="utf-8-sig")
    for n in C.FEATURE_NAMES:          # 舊版建立的標準沒有手腕、腳踝、手指 → 補空欄，照樣能分析（只比有的關節）
        if n not in feat:
            feat[n] = np.nan
    for mv in std["moves"]:
        for n in C.FEATURE_NAMES:
            mv["rom"].setdefault(n, 0.0)
    std.setdefault("angle_mode", "2d")
    std.setdefault("calib", None)
    std["features"] = feat
    return std


# ====================================================================
# 影片庫：列表、刪除、選要練習的片段
# ====================================================================
def standard_info(name):
    """只讀 standard.json（不讀特徵 CSV）：影片庫列表、介面預設值用。"""
    with open(os.path.join(STANDARD_DIR, name, "standard.json"), encoding="utf-8") as f:
        std = json.load(f)
    std.setdefault("bpm", None); std.setdefault("sets", 1); std.setdefault("align", "moves")
    std.setdefault("calib", None); std.setdefault("mirrored", False)
    return std


def library_table():
    """影片庫清單（DataFrame）。"""
    rows = []
    for n in list_standards():
        try:
            i = standard_info(n)
        except Exception:  # noqa: BLE001
            continue
        rows.append({"名稱": n, "動作數": len(i["moves"]),
                     "BPM": "" if not i["bpm"] else round(i["bpm"]),
                     "長度(秒)": i.get("duration", ""), "鏡像": "是" if i.get("mirrored") else "",
                     "建立時間": i.get("created", "")})
    return pd.DataFrame(rows, columns=["名稱", "動作數", "BPM", "長度(秒)", "鏡像", "建立時間"])


def delete_standard(name):
    """刪除影片庫裡的一支標準影片（整個資料夾）。練習紀錄不受影響。"""
    import shutil
    d = os.path.abspath(os.path.join(STANDARD_DIR, name))
    if os.path.dirname(d) != os.path.abspath(STANDARD_DIR) or not os.path.exists(os.path.join(d, "standard.json")):
        raise ValueError(f"找不到標準影片「{name}」")
    shutil.rmtree(d)


def select_moves(std, first=None, last=None, start_sec=None, end_sec=None):
    """只留下要練習的動作。給 first/last（動作編號，含頭尾）；或給 start_sec/end_sec
    （示範影片上的秒數，與範圍重疊至少一半的動作都算）。回傳新的 std（不改原本的）。
    只練其中一段時，「重複組數」不再適用（sets 改成 1）。"""
    moves = std["moves"]
    if start_sec is not None or end_sec is not None:
        a = float(start_sec or 0.0)
        b = float(end_sec) if end_sec not in (None, "") else float("inf")
        if b <= a:
            raise ValueError("結束秒必須大於開始秒")
        keep = [m for m in moves
                if (min(m["end"], b) - max(m["start"], a)) >= 0.5 * (m["end"] - m["start"])]
    else:
        ids = [m["id"] for m in moves]
        lo = ids[0] if first is None else int(first)
        hi = ids[-1] if last is None else int(last)
        if hi < lo:
            raise ValueError("「到第幾個動作」不能比「從第幾個動作」小")
        keep = [m for m in moves if lo <= m["id"] <= hi]
    if not keep:
        raise ValueError("選的範圍裡沒有任何動作，請重新選擇")
    out = dict(std)
    out["moves"] = keep
    out["order"] = [m["id"] for m in keep]
    if len(keep) < len(moves):
        out["sets"] = 1
    return out


# ====================================================================
# 比對與評分
# ====================================================================
def _joint_kind(name):
    for k in ("手指", "肩", "肘", "髖", "膝", "腕", "踝"):
        if k in name:
            return k
    return name


def _advice(name, signed, rom_ratio, demo_rom):
    """把數字翻成人看得懂的建議。signed = 使用者 - 示範（度）。"""
    side = name[0] if name[0] in "左右" else ""
    kind = _joint_kind(name)
    d = abs(signed)
    low_rom = rom_ratio is not None and rom_ratio < C.FEEDBACK_ROM_RATIO
    pct = f"{rom_ratio:.0%}" if rom_ratio is not None else ""
    if name == "下蹲深度":
        return f"下蹲深度只有示範的 {pct}，膝蓋要再彎一些、身體往下蹲深一點", "膝蓋彎曲不足"
    if name.endswith("腕高度"):
        if signed < 0 or low_rom:
            return f"{side}手舉得不夠高（手腕比示範低約 {d:.1f} 個軀幹長），請再舉高", "手位不到位"
        return f"{side}手舉得比示範高（高約 {d:.1f} 個軀幹長），注意與示範同高", "手位不到位"
    if name.endswith("腕外展"):
        if signed < 0 or low_rom:
            return f"{side}手向外打開不夠（少約 {d:.1f} 個軀幹長），請再往旁邊伸展", "手位不到位"
        return f"{side}手打得比示範開（多約 {d:.1f} 個軀幹長），請收一點", "手位不到位"
    if name == "雙腕間距":
        if signed < 0:
            return f"雙手靠得太近（比示範近約 {d:.1f} 個軀幹長），請再打開", "手位不到位"
        return f"雙手分得太開（比示範開約 {d:.1f} 個軀幹長），請再靠攏", "手位不到位"
    if name == "腳距":
        if signed < 0:
            return f"雙腳張開不夠（比示範窄約 {d:.1f} 個軀幹長），請再跨開一點", "腳步開合不足"
        return f"雙腳張得比示範寬（多約 {d:.1f} 個軀幹長），請收一些", "腳步開合不足"
    if name == "軀幹側傾":
        way = "左" if signed > 0 else "右"
        return f"身體比示範多往{way}側傾約 {d:.0f}°，請保持與示範相同的身體重心", "身體側傾"
    if name in C.LINE_TILTS:
        way = "左" if signed > 0 else "右"
        return f"{name}和示範差約 {d:.0f}°（{way}側比示範低），請保持與示範相同的姿勢", "身體側傾"
    if name in C.SEGMENT_ANGLES:
        part = name[1:-2]
        arm = part in ("上臂", "前臂")
        if part == "手掌":
            return (f"{side}手掌方向和示範差約 {d:.0f}°（{'比示範更朝下' if signed < 0 else '比示範更朝上'}），請照示範調整手腕", "手腕角度不符")
        if part == "腳掌":
            return (f"{side}腳掌方向和示範差約 {d:.0f}°（{'腳尖比示範壓得更低' if signed < 0 else '腳尖比示範翹得更高'}），請照示範繃腳或勾腳", "腳踝角度不符")
        if signed < 0:
            return (f"{side}{part}抬得不夠（和垂直線的夾角平均少 {d:.0f}°），請照示範再抬高／再打開",
                    "手臂抬不夠高" if arm else "抬腿幅度不足")
        return (f"{side}{part}抬得比示範多（夾角平均多 {d:.0f}°），注意與示範同高即可",
                "手臂角度不符" if arm else "腿部角度不符")
    if kind == "肩":
        if signed < 0 or low_rom:
            return (f"{side}手臂抬得不夠高（肩關節平均少 {d:.0f}°，幅度為示範的 {pct}），請把手臂再舉高",
                    "手臂抬不夠高")
        return f"{side}手臂抬得太高（平均多 {d:.0f}°），注意與示範同高即可", "手臂角度不符"
    if kind == "肘":
        if signed < 0:
            return f"{side}手肘彎得太多（平均少 {d:.0f}°），手臂請再伸直一點", "手肘角度不符"
        return f"{side}手肘彎曲不足（平均多 {d:.0f}°），請依示範彎曲手肘", "手肘角度不符"
    if kind == "髖":
        if signed > 0 or low_rom:
            return f"{side}側身體前彎或抬腿幅度不足（髖關節平均差 {d:.0f}°）", "髖部幅度不足"
        return f"{side}側髖部彎得太多（平均少 {d:.0f}°），身體請保持直立", "髖部角度不符"
    if kind == "膝":
        if signed > 0 or low_rom:
            return f"{side}膝蓋彎曲不足（平均少彎 {d:.0f}°，幅度為示範的 {pct}），請再蹲低一點", "膝蓋彎曲不足"
        return f"{side}膝蓋彎太多（平均多彎 {d:.0f}°）", "膝蓋角度不符"
    if kind == "腕":
        if signed < 0:
            return f"{side}手腕彎太多（平均多彎 {d:.0f}°），手腕請和前臂保持一直線", "手腕角度不符"
        return f"{side}手腕彎曲不足（平均少 {d:.0f}°），請照示範壓腕或勾手", "手腕角度不符"
    if kind == "踝":
        if signed < 0:
            return f"{side}腳踝勾得太多（平均差 {d:.0f}°），注意照示範繃腳尖", "腳踝角度不符"
        return f"{side}腳尖繃太直或腳踝彎曲不足（平均差 {d:.0f}°），注意照示範勾腳", "腳踝角度不符"
    if kind == "手指":
        if signed < 0:
            return f"{side}手指彎太多（平均差 {d:.0f}°），請把手指伸直、張開", "手指姿勢不符"
        return f"{side}手指伸太直（平均差 {d:.0f}°），請照示範彎曲或握拳", "手指姿勢不符"
    return f"{name} 與示範差 {d:.0f}°", "其他"


def _merge_sides(items):
    """左右兩側同一種問題 → 合併成「雙側」一句。items: [(關節名, (建議, 標籤)), ...]"""
    out, used = [], set()
    for i, (n, (txt, tag)) in enumerate(items):
        if i in used:
            continue
        if n[0] in "左右":
            other = ("右" if n[0] == "左" else "左") + n[1:]
            for j in range(i + 1, len(items)):
                if j not in used and items[j][0] == other and items[j][1][1] == tag:
                    used.add(j)
                    txt = txt.replace(n[0], "雙側", 1)
                    break
        out.append((txt, tag))
    return out


# ====================================================================
# 八拍：節奏與錯誤位置
# ====================================================================
def _units(eights, offset=0):
    """一個動作要切成幾個小單位來定位：≥2 個八拍 → 每個八拍一單位；1 個八拍 → 前四拍／後四拍。
    offset：全自動模式時這段前面已經有幾個八拍（標成整首的第幾個八拍，而不是段內的第幾個）。"""
    if not eights:
        return None
    n = int(round(eights))
    if n >= 2:
        return [f"第 {offset + u + 1} 個八拍" for u in range(n)]
    return ["前四拍", "後四拍"]


def _unit_bounds(n_demo, n_units):
    return [int(round(u * n_demo / n_units)) for u in range(n_units + 1)]


# 各關節「做到位」的方向：肩要舉高（看最大值）、肘膝髖要彎（看最小值）、下蹲深度要深（看最大值）
def _extreme_dir(name):
    return +1 if ("肩" in name or "傾角" in name or C.is_ratio(name)) else -1


def _unit_extremes(Xd, Yu, path, n, labels):
    """回傳每個單位：示範極值、使用者極值、不足量（>0 代表沒做到位）。"""
    ii = np.array([p[0] for p in path]); jj = np.array([p[1] for p in path])
    b = _unit_bounds(len(Xd), len(labels))
    d_all, u_all = Xd[n].to_numpy(float), Yu[n].to_numpy(float)
    sgn = _extreme_dir(n)
    out = []
    for u, lab in enumerate(labels):
        m = (ii >= b[u]) & (ii < b[u + 1])
        if m.sum() < 2:
            continue
        dv, uv = d_all[ii[m]], u_all[jj[m]]
        if not (np.isfinite(dv).any() and np.isfinite(uv).any()):
            continue
        de = np.nanmax(dv) if sgn > 0 else np.nanmin(dv)
        ue = np.nanmax(uv) if sgn > 0 else np.nanmin(uv)
        out.append(dict(單位=lab, 示範=float(de), 使用者=float(ue), 不足=float(sgn * (de - ue))))
    return out


def _locate_text(n, ext, K=None):
    """把最不到位的那個八拍翻成一句話。"""
    K = K or Knobs()
    if not ext:
        return ""
    w = max(ext, key=lambda r: r["不足"])
    if w["不足"] < K.shortfall(n):
        return ""
    if n == "下蹲深度":
        pct = w["使用者"] / w["示範"] if w["示範"] > 0 else 0
        return f"，最明顯在{w['單位']}（只蹲到示範的 {pct:.0%}）"
    if C.is_ratio(n):
        return f"，最明顯在{w['單位']}（{n}最大只到 {w['使用者']:.2f}，示範 {w['示範']:.2f}，單位：軀幹長）"
    word = "最高只舉到" if _extreme_dir(n) > 0 else "最多只彎到"
    return f"，最明顯在{w['單位']}（{n}{word} {w['使用者']:.0f}°，示範 {w['示範']:.0f}°）"


_KIND_TAG = {"手指": "手指姿勢不符", "肩": "手臂抬不夠高", "肘": "手肘角度不符", "髖": "髖部幅度不足",
             "膝": "膝蓋彎曲不足", "腕": "手腕角度不符", "踝": "腳踝角度不符"}


def _tag_of(n):
    if n.endswith("手掌傾角"):
        return "手腕角度不符"
    if n.endswith("腳掌傾角"):
        return "腳踝角度不符"
    if n.endswith("傾角"):
        return "手臂抬不夠高" if ("臂" in n) else "抬腿幅度不足"
    if n in ("腳距",):
        return "腳步開合不足"
    if n in ("雙腕間距",) or n.endswith(("腕高度", "腕外展")):
        return "手位不到位"
    if n in C.SIGNED_FEATURES:
        return "身體側傾"
    return next((v for k, v in _KIND_TAG.items() if k in n), "其他")


def _eight_only_issue(ext_by_joint, already, K=None):
    """整個動作平均看起來沒問題，但某一個八拍明顯沒做到位（例如只有第 3 個八拍手沒舉高）→ 單獨提出。"""
    K = K or Knobs()
    best = None
    for n, ext in ext_by_joint.items():
        if n in already or not ext:
            continue
        w = max(ext, key=lambda r: r["不足"])
        score = w["不足"] / K.shortfall(n)
        if score >= 1 and (best is None or score > best[0]):
            best = (score, n, w)
    if best is None:
        return None
    _, n, w = best
    if n == "下蹲深度":
        pct = w["使用者"] / w["示範"] if w["示範"] > 0 else 0
        return n, (f"{w['單位']}蹲得不夠深（只蹲到示範的 {pct:.0%}），其他八拍正常", "膝蓋彎曲不足")
    tag = _tag_of(n)
    if n[0] in "左右":                                   # 另一側同一個八拍也沒到位 → 寫「雙肩／雙膝」
        other = ("右" if n[0] == "左" else "左") + n[1:]
        if any(r["單位"] == w["單位"] and r["不足"] >= K.shortfall(other) for r in ext_by_joint.get(other, [])):
            n = "雙" + n[1:]
    base = ("左" + n[1:]) if (n.startswith("雙") and n != "雙腕間距") else n     # 「雙肩」→「左肩」才查得到屬性
    if C.is_ratio(base):
        return n, (f"{w['單位']}{n}沒做到位（最大只到 {w['使用者']:.2f}，示範 {w['示範']:.2f}，單位：軀幹長），其他八拍正常", tag)
    word = "最高只舉到" if _extreme_dir(base) > 0 else "最多只彎到"
    return n, (f"{w['單位']}{n}沒做到位（{word} {w['使用者']:.0f}°，示範 {w['示範']:.0f}°），其他八拍正常", tag)


def _rhythm(n_demo, n_user, path, labels):
    """速度比 = 使用者花的時間 / 示範花的時間（>1 拖拍、<1 搶拍）；另外算每個八拍的速度比。"""
    tempo = n_user / max(n_demo, 1)
    score = 100 * np.exp(-abs(np.log(tempo)) / C.RHYTHM_TAU)
    units = []
    if labels:
        ii = np.array([p[0] for p in path]); jj = np.array([p[1] for p in path])
        b = _unit_bounds(n_demo, len(labels))
        for u, lab in enumerate(labels):
            m = (ii >= b[u]) & (ii < b[u + 1])
            if m.sum() < 2:
                continue
            du = b[u + 1] - b[u]
            uu = jj[m].max() - jj[m].min() + 1
            units.append(dict(單位=lab, 速度比=uu / max(du, 1)))
    return tempo, score, units


def _rhythm_advice(tempo, units):
    if abs(tempo - 1) >= C.RHYTHM_FEEDBACK:
        word = "慢" if tempo > 1 else "快"
        hint = "拖拍，請跟上音樂" if tempo > 1 else "搶拍，請放慢跟著音樂"
        return (f"整個動作比示範{word} {abs(tempo - 1):.0%}（{hint}）", "節奏不符")
    if units:
        w = max(units, key=lambda r: abs(np.log(r["速度比"])))
        if abs(w["速度比"] - 1) >= C.RHYTHM_UNIT_FEEDBACK:
            word = "拖拍（慢" if w["速度比"] > 1 else "搶拍（快"
            return (f"{w['單位']}{word} {abs(w['速度比'] - 1):.0%}），其他八拍正常", "節奏不符")
    return None


def _gesture_check(demo_part, user_part, path):
    """這段示範有明確手勢（例如比讚）時，沿 DTW 對齊路徑比對每一刻的手勢是否相同。
    回傳 (示範手勢, 你最常做的手勢, 吻合率)；示範這段沒有手勢、或練習影片沒有手勢資料時回傳 None。"""
    if "手勢" not in demo_part or "手勢" not in user_part:
        return None
    dl = [x if isinstance(x, str) else "" for x in demo_part["手勢"].tolist()]
    ul = [x if isinstance(x, str) else "" for x in user_part["手勢"].tolist()]
    dg = G.dominant(dl, C.GESTURE_MIN_RATIO)
    if not dg or not any(ul):                    # 練習影片完全沒偵測到手 → 不扣分（多半是手太小）
        return None
    pairs = [(i, j) for i, j in path if i < len(dl) and j < len(ul) and dl[i] == dg]
    if not pairs:
        return None
    match = sum(ul[j] == dg for _, j in pairs) / len(pairs)
    ug = G.dominant([ul[j] for _, j in pairs], 0.2)
    return dg, ug, float(match)


def _score_move(Xd, Yu, cols, path, demo_rom, user_missing_seg, K=None):
    """單一動作評分。Xd：示範片段特徵 DataFrame，Yu：使用者片段特徵 DataFrame，K：這支標準的門檻（Knobs）。
    每個特徵的分數 = 100 × exp(-平均差 / (TAU_K × tol))；建議門檻、「有在動」門檻也都是 tol 的倍數。"""
    K = K or Knobs()
    ii = np.array([p[0] for p in path]); jj = np.array([p[1] for p in path])
    rows = {}
    w_sum = s_sum = 0.0
    rom_scores = []
    issues = []
    for n in cols:
        if user_missing_seg[n].mean() > C.MAX_MISSING_RATIO:
            rows[n] = dict(平均差=np.nan, 帶號差=np.nan, 幅度比=np.nan, 備註="可見度不足未評分")
            continue
        d_series = Xd[n].to_numpy(float)[ii]
        u_series = Yu[n].to_numpy(float)[jj]
        u_all = Yu[n].to_numpy(float)
        u_rom = float(np.nanpercentile(u_all, 95) - np.nanpercentile(u_all, 5))
        fine = n in C.FINE_JOINTS
        active = K.is_active(n, demo_rom[n])
        # 細部關節（手腕、腳踝、手指）的活動範圍容易被偵測雜訊放大 → 不算幅度分，只比角度
        ratio = (u_rom / demo_rom[n]) if active and demo_rom[n] > 0 and not fine else None
        if ratio is not None:
            rom_scores.append(100 * min(1.0, ratio) ** C.ROM_POWER)
        diff = u_series - d_series
        mad, sgn = float(np.nanmean(np.abs(diff))), float(np.nanmean(diff))
        js = 100 * np.exp(-mad / K.tau(n))
        w = (C.ACTIVE_JOINT_WEIGHT if active else 1.0) * (C.FINE_JOINT_WEIGHT if fine else 1.0)
        w_sum += w; s_sum += w * js
        rows[n] = dict(平均差=mad, 帶號差=sgn, 幅度比=ratio, 備註="主要活動" if active else "")
        sev = 0.0                                          # 嚴重程度以「幾倍 tol」計，不同單位的特徵才能互相比較
        # 有在動的特徵差超過門檻；或整段維持某個姿勢（例如握拳、手腕下壓）卻差很多 → 都提出
        if (active and mad >= K.fb_diff(n)) or abs(sgn) >= K.static_diff(n):
            sev = max(sev, abs(sgn) / K.tol(n))
        if ratio is not None and ratio < C.FEEDBACK_ROM_RATIO:
            sev = max(sev, (1 - ratio) * demo_rom[n] / K.tol(n))
        if sev > 0:
            issues.append((sev, n, sgn, ratio))
    angle_score = s_sum / w_sum if w_sum else np.nan
    rom_score = float(np.mean(rom_scores)) if rom_scores else 100.0
    if np.isnan(angle_score):
        move_score = np.nan
    else:
        move_score = C.W_ANGLE * angle_score + C.W_ROM * rom_score
    issues.sort(reverse=True)
    return move_score, angle_score, rom_score, rows, issues


def _analyze_core(std, feat_u, miss_u, quality=None, user_segments=None):
    """分析一段影片（整支，或重複組數時的其中一組）。quality=None 時不加拍攝品質警告。"""
    feat_d = std["features"]

    K = Knobs(std.get("calib"))
    cols = [n for n in C.FEATURE_NAMES
            if feat_d[n].notna().any() and feat_u[n].notna().any()]
    Yall = feature_matrix(feat_u, cols)

    tmpl, demo_parts = {}, {}
    for mv in std["moves"]:
        m = _in_range(feat_d["time"], mv["start"], mv["end"])
        demo_parts[mv["id"]] = feat_d[m].reset_index(drop=True)
        tmpl[mv["id"]] = feature_matrix(demo_parts[mv["id"]], cols)

    warnings = []
    located = {}
    if user_segments is not None:
        seg = read_segments(user_segments)
        t_u = feat_u["time"].to_numpy(float)
        for _, r in seg.iterrows():
            k = int(r["動作編號"])
            if k not in tmpl:
                warnings.append(f"人工分段裡的動作 {k} 不在標準動作中，已略過")
                continue
            m = np.where(_in_range(t_u, r["開始秒"], r["結束秒"]))[0]
            if len(m) < 3:
                warnings.append(f"動作 {k} 的人工分段 {r['開始秒']}–{r['結束秒']} 秒超出影片範圍或太短"
                                f"（影片 {t_u[0]:.1f}–{t_u[-1]:.1f} 秒），此動作改用自動分段")
                continue
            s, e = int(m[0]), int(m[-1])
            cost, path = dtw(tmpl[k], Yall[s:e + 1])
            located[k] = dict(cost=cost, start=s, end=e, path=[(i, j + s) for i, j in path])
    missing_moves = [k for k in tmpl if k not in located]
    if missing_moves and std.get("align") == "global" and not located:
        located.update(_locate_global(std, tmpl, Yall))
    elif missing_moves:
        located.update(locate_moves({k: tmpl[k] for k in missing_moves}, Yall))

    expected = std["order"]
    detected = sorted(located, key=lambda k: located[k]["start"])
    o_score, wrong_order = order_score(expected, detected)

    t = feat_u["time"].to_numpy()
    move_rows, joint_rows, eight_rows, details = [], [], [], {}
    for mv in std["moves"]:
        k = mv["id"]
        loc = located[k]
        s, e = loc["start"], loc["end"]
        Yu = feat_u.iloc[s:e + 1].reset_index(drop=True)
        mu = miss_u.iloc[s:e + 1].reset_index(drop=True)
        path = [(i, j - s) for i, j in loc["path"]]
        rom_k = {n: float(np.nanpercentile(demo_parts[k][n], 95) - np.nanpercentile(demo_parts[k][n], 5))
                 if demo_parts[k][n].notna().any() else 0.0 for n in cols}      # 用這次實際切出的示範片段算，不依賴舊標準存的值
        ms, a_s, r_s, jrows, issues = _score_move(demo_parts[k], Yu, cols, path, rom_k, mu, K)
        gest = _gesture_check(demo_parts[k], Yu, path)
        if gest and not np.isnan(ms):           # 這段示範有手勢 → 手勢吻合率算進動作分
            ms = (1 - C.W_GESTURE) * ms + C.W_GESTURE * 100 * gest[2]
        labels = _units(mv.get("eights"), mv.get("eight_offset", 0))
        # 每個主要活動關節逐個八拍比較（存成八拍明細，並找出最不到位的八拍）
        ext_by_joint = {}
        if labels:
            for n, r in jrows.items():
                if r["備註"] != "主要活動" or n in C.SIGNED_FEATURES:      # 有正負號的角度不比最高／最低
                    continue
                ext = _unit_extremes(demo_parts[k], Yu, path, n, labels)
                ext_by_joint[n] = ext
                dg = K.digits(n)
                for x in ext:
                    eight_rows.append({"動作編號": k, "動作名稱": mv["name"], "八拍": x["單位"], "關節": n,
                                       "示範極值": round(x["示範"], dg),
                                       "使用者極值": round(x["使用者"], dg),
                                       "不足量": round(x["不足"], dg)})
        items = [(n, _advice(n, sg, ra, rom_k[n])) for _, n, sg, ra in issues[:4]]
        if items and items[0][0] in ext_by_joint:       # 最嚴重的問題補上「錯在第幾個八拍」
            n0, (txt0, tag0) = items[0]
            items[0] = (n0, (txt0 + _locate_text(n0, ext_by_joint[n0], K), tag0))
        if len(items) < 2:                              # 只有某一個八拍沒做到位的情況
            extra = _eight_only_issue(ext_by_joint, {n for n, _ in items}, K)
            if extra:
                items.append(extra)
        advice = _merge_sides(items)[:2]
        if gest and gest[2] < C.GESTURE_MATCH_MIN:
            dg, ug, ratio = gest
            did = f"做成「{ug}」" if ug else "沒做出這個手勢（或手沒有被偵測到）"
            advice.insert(0, (f"手勢不對：示範是「{dg}」，你{did}（吻合 {ratio:.0%}）", "手勢不符"))
        if k in wrong_order:
            advice.insert(0, ("此動作的順序與示範不同，請依示範順序進行", "動作順序錯誤"))
        tempo, rhythm_score, unit_tempo = _rhythm(len(demo_parts[k]), e - s + 1, path, labels)
        ra = _rhythm_advice(tempo, unit_tempo)
        if ra:
            advice.append(ra)
        if np.isnan(ms):
            advice = [("關節可見度不足，無法評分（請確認全身入鏡、沒有被擋住）", "無法評分")]
            warnings.append(f"動作 {k}「{mv['name']}」關節可見度不足，無法評分")
        move_rows.append({
            "動作編號": k, "動作名稱": mv["name"],
            "使用者開始秒": round(float(t[s]), 2), "使用者結束秒": round(float(t[e]), 2),
            "相似度分數": None if np.isnan(ms) else round(float(ms), 1),
            "角度分": None if np.isnan(a_s) else round(float(a_s), 1),
            "幅度分": round(float(r_s), 1),
            "節奏分": round(float(rhythm_score), 1),
            "速度比(使用者/示範)": round(float(tempo), 2),
            "DTW距離": round(float(loc["cost"]), 4),
            "手勢": f"{gest[0]}（吻合 {gest[2]:.0%}）" if gest else "",
            "主要問題": advice[0][1] if advice else "",
            "改善建議": "；".join(a[0] for a in advice) if advice else "動作與示範相近，保持！",
        })
        for n, r in jrows.items():
            joint_rows.append({"動作編號": k, "動作名稱": mv["name"], "關節": n,
                               "單位": "軀幹長" if C.is_ratio(n) else "度",
                               "容許值": round(K.tol(n), 3),
                               "平均差": None if pd.isna(r["平均差"]) else round(r["平均差"], 3 if C.is_ratio(n) else 1),
                               "使用者-示範": None if pd.isna(r["帶號差"]) else round(r["帶號差"], 3 if C.is_ratio(n) else 1),
                               "幅度比(使用者/示範)": None if r["幅度比"] is None or pd.isna(r["幅度比"]) else round(r["幅度比"], 2),
                               "備註": r["備註"]})
        unit_marks = []
        if labels:
            b = _unit_bounds(len(demo_parts[k]), len(labels))
            ii = [p[0] for p in path]
            unit_marks = [next((x for x, i in enumerate(ii) if i >= bb), len(ii) - 1) for bb in b[1:-1]]
        details[k] = {"demo": demo_parts[k], "user": Yu, "path": path, "cols": cols,
                      "unit_marks": unit_marks, "unit_labels": labels or [],
                      "name": mv["name"], "score": None if np.isnan(ms) else round(float(ms), 1),
                      "calib": std.get("calib")}

    moves_df = pd.DataFrame(move_rows)
    joints_df = pd.DataFrame(joint_rows)
    eights_df = pd.DataFrame(eight_rows)
    valid = moves_df["相似度分數"].dropna()
    moves_mean = float(valid.mean()) if len(valid) else 0.0
    moves_min = float(valid.min()) if len(valid) else 0.0
    moves_part = (1 - C.W_WORST) * moves_mean + C.W_WORST * moves_min
    rhythm_mean = float(moves_df["節奏分"].mean())
    # 整首連續對齊（align="global"）時動作一定照順序出現，順序分會白送 → 不算進總分
    w_order = 0.0 if std.get("align") == "global" else C.W_ORDER
    total = (C.W_MOVES * moves_part + w_order * 100 * o_score + C.W_RHYTHM * rhythm_mean) \
        / (C.W_MOVES + w_order + C.W_RHYTHM)

    # 最需改善：只在「有評分」的動作裡找最低分（無法評分的動作另外警告，不當成做錯）
    scored = moves_df.dropna(subset=["相似度分數"])
    worst = scored.loc[scored["相似度分數"].idxmin()] if len(scored) else None
    if wrong_order:
        err_type, err_moves = "順序", wrong_order
    else:
        err_type, err_moves = (worst["主要問題"] or "分數最低", [int(worst["動作編號"])]) if worst is not None else ("", [])

    if quality is not None:
        warnings += _quality_warnings(quality)

    return {
        "standard": std["name"], "總分": round(total, 1), "動作平均": round(moves_mean, 1), "最低動作分": round(moves_min, 1),
        "順序分": round(100 * o_score, 1), "節奏分": round(rhythm_mean, 1),
        "偵測到的順序": detected, "標準順序": expected,
        "順序錯誤動作": wrong_order, "最需改善動作": int(worst["動作編號"]) if worst is not None else None,
        "最需改善動作名稱": str(worst["動作名稱"]) if worst is not None else "",
        "系統判定錯誤類型": err_type, "系統判定錯誤動作": err_moves,
        "品質": quality, "警告": warnings, "組數": 1,
        "moves": moves_df, "joints": joints_df, "eights": eights_df, "details": details,
        "user_features": feat_u,
    }


def _locate_global(std, tmpl, Y):
    """全自動模式：示範整支（所有段依序接起來）對齊整支練習影片，每段的位置從同一條對齊路徑切出來。
    舞蹈常有重複動作，各段分開找容易找到別的地方；整支一起對齊就一定照順序。"""
    ids = std["order"]
    X = np.concatenate([tmpl[k] for k in ids])
    _, _, _, path = subsequence_dtw(X, Y)
    out, off = {}, 0
    for k in ids:
        n = len(tmpl[k])
        sub = [(i - off, j) for i, j in path if off <= i < off + n]
        if not sub:                              # 理論上不會發生；保險起見退回各段分開找
            return locate_moves(tmpl, Y)
        js = [j for _, j in sub]
        d = [float(np.linalg.norm(tmpl[k][i] - Y[j])) for i, j in sub]
        out[k] = dict(cost=float(np.mean(d)), start=min(js), end=max(js), path=sub)
        off += n
    return out


def _quality_warnings(quality):
    w = []
    if quality["偵測率"] < 0.9:
        w.append(f"只有 {quality['偵測率']:.0%} 的影格偵測到人，請確認全身入鏡、光線充足")
    if quality.get("只有上半身"):
        w.append("影片只拍到上半身：腿部與髖（髖、膝、腳踝、下蹲深度、軀幹側傾）不評分，只比較手臂、手腕、手指，加上肩線與頭部傾斜")
    if quality["平均visibility"] < 0.6:
        w.append("關節可見度偏低，可能有被遮擋或超出畫面")
    return w


def _analyze_raw(std, user_lm_df, user_segments=None, mirror=False):
    """user_segments：（選用）人工標記的使用者動作起訖時間表，格式同示範分段表；沒給就用 DTW 自動找。
    mirror：練習影片左右跟示範相反（前鏡頭自拍、面對面跟老師做）時設 True，先鏡像翻轉。
    標準動作的 sets > 1 時，自動找出每一組、各自算分（人工分段時不分組）。"""
    if mirror:
        user_lm_df = mirror_landmarks(user_lm_df)
    mode = std.get("angle_mode", "2d")
    mode_note = None
    if mode == "3d" and not has_3d(user_lm_df):
        mode, mode_note = "2d", "練習影片的骨架是舊格式（沒有 3D 座標），這次改用 2D 角度比對；重新上傳影片分析就會用 3D"
    feat_u, miss_u = video_features(user_lm_df, mode)
    quality = detection_quality(user_lm_df)
    n_sets = int(std.get("sets") or 1)
    if n_sets <= 1 or user_segments is not None:
        res = _analyze_core(std, feat_u, miss_u, quality, user_segments)
        if mode_note:
            res["警告"].append(mode_note)
        if n_sets > 1:
            res["警告"].insert(0, "使用人工分段時不分組，整支影片當成一組分析")
        res["鏡像"] = bool(mirror)
        return res
    windows, spans, notes = locate_sets(std, feat_u, n_sets)
    parts = []
    for a, b in windows:
        fu = feat_u.iloc[a:b + 1].reset_index(drop=True)
        mu = miss_u.iloc[a:b + 1].reset_index(drop=True)
        fu.attrs.update(feat_u.attrs)
        parts.append(_analyze_core(std, fu, mu, None))
    res = _combine_sets(std, parts, spans, feat_u, quality, notes)
    if mode_note:
        res["警告"].append(mode_note)
    res["鏡像"] = bool(mirror)
    return res


def locate_sets(std, feat_u, n_sets):
    """把整組示範（所有動作接起來）重複 n_sets 次，用 subsequence DTW 對齊整支練習影片，
    回傳 (分析用範圍：前後多留 SET_MARGIN_SEC 讓組內找動作有餘裕, 各組實際範圍, 說明)。"""
    feat_d = std["features"]
    cols = [n for n in C.FEATURE_NAMES if feat_d[n].notna().any() and feat_u[n].notna().any()]
    parts = []
    for mv in std["moves"]:
        m = _in_range(feat_d["time"], mv["start"], mv["end"])
        parts.append(feature_matrix(feat_d[m], cols))
    X_set = np.concatenate(parts)
    Ls = len(X_set)
    Y = feature_matrix(feat_u, cols)
    if len(Y) < 0.5 * Ls * n_sets:
        raise ValueError(f"練習影片太短：示範一組約 {Ls / C.ANALYSIS_FPS:.0f} 秒，"
                         f"{n_sets} 組至少要 {0.5 * Ls * n_sets / C.ANALYSIS_FPS:.0f} 秒以上")
    _, _, _, path = subsequence_dtw(np.tile(X_set, (n_sets, 1)), Y)
    ii = np.array([p[0] for p in path]); jj = np.array([p[1] for p in path])
    margin = int(C.SET_MARGIN_SEC * C.ANALYSIS_FPS)
    t = feat_u["time"].to_numpy()
    spans = []
    for r in range(n_sets):
        sel = jj[(ii >= r * Ls) & (ii < (r + 1) * Ls)]
        spans.append((int(sel.min()), int(sel.max())))
    lens = np.array([b - a + 1 for a, b in spans])
    med = float(np.median(lens))
    notes = []
    if np.any(np.abs(lens - med) > C.SET_LEN_TOL * med):
        # 整組 DTW 假設每組順序都一樣；某組順序做錯或停頓時，各組範圍會被拉長／壓扁。
        # 跟著音樂做時每組長度應該差不多 → 改成「第一組開始到最後一組結束」平均分成 n 組
        a0, b0 = spans[0][0], spans[-1][1]
        L = (b0 - a0 + 1) / n_sets
        spans = [(int(round(a0 + r * L)), int(round(a0 + (r + 1) * L)) - 1) for r in range(n_sets)]
        notes.append("對齊出來的各組長度差很多（" + "、".join(f"{x / C.ANALYSIS_FPS:.1f}" for x in lens)
                     + " 秒），可能某組順序做錯或中間有停頓，已改用平均分配各組範圍，請看時間軸圖確認")
    windows = [(max(0, a - margin), min(len(Y) - 1, b + margin)) for a, b in spans]
    notes.append("各組範圍：" + "、".join(f"第 {r + 1} 組 {t[a]:.1f}–{t[b]:.1f} 秒"
                                     for r, (a, b) in enumerate(spans)))
    return windows, spans, notes


def _combine_sets(std, parts, spans, feat_u, quality, notes):
    """把各組的結果合併：表格加「組別」欄，總分＝各組總分平均。"""
    def cat(key):
        dfs = []
        for r, p in enumerate(parts):
            df = p[key].copy()
            if len(df):
                df.insert(0, "組別", r + 1)
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    moves_df, joints_df, eights_df = cat("moves"), cat("joints"), cat("eights")
    t = feat_u["time"].to_numpy()
    set_rows = []
    for r, (p, (a, b)) in enumerate(zip(parts, spans)):
        set_rows.append({"組別": r + 1, "開始秒": round(float(t[a]), 1), "結束秒": round(float(t[b]), 1),
                         "總分": p["總分"], "動作平均": p["動作平均"], "最低動作分": p["最低動作分"],
                         "順序分": p["順序分"], "節奏分": p["節奏分"],
                         "最需改善": f"動作{p['最需改善動作']}「{p['最需改善動作名稱']}」" if p["最需改善動作"] else ""})
    sets_df = pd.DataFrame(set_rows)

    valid = moves_df["相似度分數"].dropna()
    scored = moves_df.dropna(subset=["相似度分數"])
    worst = scored.loc[scored["相似度分數"].idxmin()] if len(scored) else None
    wrong_sets = [r + 1 for r, p in enumerate(parts) if p["順序錯誤動作"]]
    wrong_moves = sorted({k for p in parts for k in p["順序錯誤動作"]})
    if wrong_moves:
        err_type, err_moves = "順序", wrong_moves
    elif worst is not None:
        err_type, err_moves = worst["主要問題"] or "分數最低", [int(worst["動作編號"])]
    else:
        err_type, err_moves = "", []

    # 角度比較圖：每個動作畫「分數最低的那一組」
    details = {}
    for mv in std["moves"]:
        k = mv["id"]
        cand = [(p["details"][k].get("score") if p["details"][k].get("score") is not None else 1e9, r)
                for r, p in enumerate(parts) if k in p["details"]]
        if cand:
            _, r = min(cand)
            d = dict(parts[r]["details"][k]); d["set"] = r + 1
            details[k] = d

    warnings = _quality_warnings(quality)
    warnings += [f"第 {r + 1} 組：{w}" for r, p in enumerate(parts) for w in p["警告"]]
    warnings += [n for n in notes if not n.startswith("各組範圍")]
    return {
        "standard": std["name"], "組數": len(parts),
        "總分": round(float(np.mean([p["總分"] for p in parts])), 1),
        "動作平均": round(float(valid.mean()), 1) if len(valid) else 0.0,
        "最低動作分": round(float(valid.min()), 1) if len(valid) else 0.0,
        "順序分": round(float(np.mean([p["順序分"] for p in parts])), 1),
        "節奏分": round(float(np.mean([p["節奏分"] for p in parts])), 1),
        "偵測到的順序": [p["偵測到的順序"] for p in parts], "標準順序": std["order"],
        "順序錯誤動作": wrong_moves, "順序錯誤組別": wrong_sets,
        "最需改善動作": int(worst["動作編號"]) if worst is not None else None,
        "最需改善動作名稱": str(worst["動作名稱"]) if worst is not None else "",
        "最需改善組別": int(worst["組別"]) if worst is not None else None,
        "系統判定錯誤類型": err_type, "系統判定錯誤動作": err_moves,
        "品質": quality, "警告": warnings, "分組說明": [n for n in notes if n.startswith("各組範圍")],
        "moves": moves_df, "joints": joints_df, "eights": eights_df, "sets": sets_df,
        "details": details, "user_features": feat_u,
    }


def summary_text(res):
    if res.get("組數", 1) > 1:
        return _summary_sets(res)
    return _summary_single(res)


def _summary_sets(res):
    lines = [f"## 總分：{res['總分']} / 100（{res['組數']} 組平均）",
             "- 各組總分：" + "、".join(f"第 {r['組別']} 組 {r['總分']}" for _, r in res["sets"].iterrows()),
             f"- 全部動作平均：{res['動作平均']}　最低動作分：{res['最低動作分']}　順序分：{res['順序分']}"
             f"　節奏分：{res['節奏分']}",
             f"- 偵測率 {res['品質']['偵測率']:.0%}，平均可見度 {res['品質']['平均visibility']:.2f}"
             + ("，已鏡像翻轉" if res.get("鏡像") else "")]
    lines += [f"- {n}" for n in res.get("分組說明", [])]
    for w in res["警告"]:
        lines.append(f"- ⚠️ {w}")
    if res["順序錯誤組別"]:
        lines.append(f"\n**最需要改善：動作順序（第 {'、'.join(map(str, res['順序錯誤組別']))} 組的順序不對）**\n")
    elif res["最需改善動作"] is None:
        lines.append("\n**所有動作都無法評分，請檢查影片是否全身入鏡**\n")
    else:
        lines.append(f"\n**最需要改善：第 {res['最需改善組別']} 組的動作 {res['最需改善動作']}"
                     f"「{res['最需改善動作名稱']}」**\n")
    for g, sub in res["moves"].groupby("組別"):
        tot = res["sets"].loc[res["sets"]["組別"] == g, "總分"].iloc[0]
        lines.append(f"\n**第 {g} 組（{tot} 分）**\n")
        for _, r in sub.iterrows():
            sc = "無法評分" if pd.isna(r["相似度分數"]) else f"{r['相似度分數']} 分"
            lines.append(f"- 動作 {r['動作編號']}「{r['動作名稱']}」{sc}：{r['改善建議']}")
    return "\n".join(lines)


def _summary_single(res):
    lines = [f"## 總分：{res['總分']} / 100" + ("（已鏡像翻轉）" if res.get("鏡像") else ""),
             f"- 各動作平均：{res['動作平均']}　最低動作分：{res['最低動作分']}　順序分：{res['順序分']}"
             f"　節奏分：{res.get('節奏分', '—')}",
             f"- 偵測率 {res['品質']['偵測率']:.0%}，平均可見度 {res['品質']['平均visibility']:.2f}"]
    for w in res["警告"]:
        lines.append(f"- ⚠️ {w}")
    if res["順序錯誤動作"]:
        lines.append(f"- ❗ 動作順序與示範不同：你的順序 {res['偵測到的順序']}，示範順序 {res['標準順序']}")
    if res["順序錯誤動作"]:
        lines.append(f"\n**最需要改善：動作順序（動作 {'、'.join(map(str, res['順序錯誤動作']))} 的位置不對）**\n")
    elif res["最需改善動作"] is None:
        lines.append("\n**所有動作都無法評分，請檢查影片是否全身入鏡**\n")
    elif res["moves"]["相似度分數"].min() >= C.GOOD_MOVE_SCORE:
        lines.append(f"\n**所有動作都做得很好！相對最弱的是動作 {res['最需改善動作']}「{res['最需改善動作名稱']}」**\n")
    else:
        lines.append(f"\n**最需要改善：動作 {res['最需改善動作']}「{res['最需改善動作名稱']}」**\n")
    slow = res["moves"]["速度比(使用者/示範)"] if "速度比(使用者/示範)" in res["moves"] else None
    if slow is not None and len(slow):
        avg = float(slow.mean())
        if abs(avg - 1) >= C.RHYTHM_FEEDBACK:
            lines.insert(3, f"- ⏱ 節奏：整體比示範{'慢' if avg > 1 else '快'} {abs(avg - 1):.0%}"
                            f"（{'拖拍' if avg > 1 else '搶拍'}），請跟著音樂做")
    for _, r in res["moves"].iterrows():
        sc = "無法評分" if pd.isna(r["相似度分數"]) else f"{r['相似度分數']} 分"
        lines.append(f"- 動作 {r['動作編號']}「{r['動作名稱']}」{sc}：{r['改善建議']}")
    return "\n".join(lines)


def save_result(res, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    p_moves = os.path.join(out_dir, f"{prefix}_逐動作結果.csv")
    p_joints = os.path.join(out_dir, f"{prefix}_關節明細.csv")
    res["moves"].to_csv(p_moves, index=False, encoding="utf-8-sig")
    res["joints"].to_csv(p_joints, index=False, encoding="utf-8-sig")
    if len(res.get("eights", [])):
        res["eights"].to_csv(os.path.join(out_dir, f"{prefix}_八拍明細.csv"), index=False, encoding="utf-8-sig")
    if "sets" in res and len(res["sets"]):
        res["sets"].to_csv(os.path.join(out_dir, f"{prefix}_各組結果.csv"), index=False, encoding="utf-8-sig")
    summ = {k: v for k, v in res.items()
            if k not in ("moves", "joints", "eights", "sets", "details", "user_features")}
    with open(os.path.join(out_dir, f"{prefix}_摘要.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=2, default=str)
    return p_moves, p_joints


def _sync_report(res):
    """檢查「你的影片有沒有跟示範對上」：看每個動作被對齊後的速度比。
    速度比差太多（< 0.6 或 > 1.7）代表系統把你的一小段硬拉成示範的一大段（或相反），通常是跳錯段落、
    影片開頭／結尾有多餘的動作、或根本沒跳到那一段 —— 這種動作的分數僅供參考，並在畫面上提醒。"""
    col = "速度比(使用者/示範)"
    mv = res["moves"]
    if col not in mv or not len(mv):
        res["同步"] = {"信心": "未知", "整體速度比": None, "異常動作": []}
        return res
    r = pd.to_numeric(mv[col], errors="coerce")
    lo, hi = C.SYNC_RATIO_OK
    bad = mv.loc[(r < lo) | (r > hi), "動作編號"].tolist()
    med = float(np.nanmedian(r))
    frac = len(bad) / len(mv)
    mlo, mhi = C.SYNC_MEDIAN_OK
    if not bad and mlo <= med <= mhi:
        conf = "高"
    elif frac <= 0.25 and 0.6 <= med <= 1.7:
        conf = "中"
    else:
        conf = "低"
    res["同步"] = {"信心": conf, "整體速度比": round(med, 2), "異常動作": [int(x) for x in bad]}
    if conf != "高":
        word = "比示範慢" if med > 1 else "比示範快"
        msg = f"同步信心「{conf}」：整體速度{word} {abs(med - 1):.0%}。"
        if bad:
            msg += f"動作 {'、'.join(str(int(x)) for x in bad[:6])} 的對齊不太自然，可能沒跳到示範的那一段，這幾個動作的分數僅供參考。"
        msg += "可以在「進階」裡設定從你影片的第幾秒開始分析，或確認選的片段和你跳的一樣。"
        res["警告"].insert(0, msg)
    return res


def analyze(std, user_lm_df, user_segments=None, mirror=False):
    return _sync_report(_analyze_raw(std, user_lm_df, user_segments, mirror))


# ====================================================================
# 自動判斷「你跳的是示範的哪一段」
# ====================================================================
def _rom_of(feat_d, s, e):
    sub = feat_d[_in_range(feat_d["time"], s, e)]
    rom = {}
    for n in C.FEATURE_NAMES:
        v = sub[n].to_numpy(float) if n in sub else np.array([])
        rom[n] = float(np.nanpercentile(v, 95) - np.nanpercentile(v, 5)) if np.isfinite(v).any() else 0.0
    return rom


def _active_span(X, t, margin=0.4):
    """去掉影片開頭／結尾站著不動的部分，回傳要保留的幀範圍 (i0, i1)。"""
    if len(X) < 12:
        return 0, len(X) - 1
    v = np.r_[0.0, np.linalg.norm(np.diff(X, axis=0), axis=1)]
    k = max(3, len(v) // 40)
    v = np.convolve(v, np.ones(k) / k, mode="same")
    hi = np.percentile(v, 90)
    if hi <= 1e-9:
        return 0, len(X) - 1
    act = np.where(v > 0.2 * hi)[0]
    if not len(act):
        return 0, len(X) - 1
    dt = float(np.median(np.diff(t))) or 0.04
    pad = int(round(margin / dt))
    return max(int(act[0]) - pad, 0), min(int(act[-1]) + pad, len(X) - 1)


def fit_clip(std, user_lm_df, mirror=False):
    """你的影片可能只是示範的其中一段（甚至只有幾秒）：用 subsequence DTW 在「整支示範」裡找出最像的區間，
    再只用那個區間當標準（動作照示範原本的分法切開）。回傳 (新的標準, 說明 dict)。"""
    if mirror:
        user_lm_df = mirror_landmarks(user_lm_df)
    mode = std.get("angle_mode", "2d")
    if mode == "3d" and not has_3d(user_lm_df):
        mode = "2d"
    feat_u, _ = video_features(user_lm_df, mode)
    feat_d = std["features"]
    cols = [n for n in C.FEATURE_NAMES if feat_d[n].notna().any() and feat_u[n].notna().any()]
    if not cols:
        raise ValueError("示範與你的影片找不到共同可比較的關節，請確認兩支影片都拍到全身")
    X = feature_matrix(feat_u, cols)
    Y = feature_matrix(feat_d, cols)
    tu = feat_u["time"].to_numpy(float)
    td = feat_d["time"].to_numpy(float)
    i0, i1 = _active_span(X, tu)
    X, tu = X[i0:i1 + 1], tu[i0:i1 + 1]
    # 降到約 10 幀/秒再對齊（速度夠快，精度也足夠決定是哪一段）
    su = max(1, int(round(len(tu) / max(tu[-1] - tu[0], 1e-6) / 10)))
    sd = max(1, int(round(len(td) / max(td[-1] - td[0], 1e-6) / 10)))
    iu, idd = np.arange(0, len(X), su), np.arange(0, len(Y), sd)
    if len(iu) < 4:
        raise ValueError("你的影片太短，找不到可以比對的動作")
    cost, j0, j1, _ = subsequence_dtw(X[iu], Y[idd])
    a, b = float(td[idd[j0]]), float(td[min(idd[j1] + sd - 1, len(td) - 1)])
    # 粗略找到位置後，在附近用原本的幀率再對齊一次，把起訖點修到幾乎沒有誤差
    lo = max(int(np.searchsorted(td, a - 0.6)), 0)
    hi = min(int(np.searchsorted(td, b + 0.6)), len(td) - 1)
    if (hi - lo + 1) * len(X) <= 2_500_000 and hi - lo >= 4:
        cost2, f0, f1, _ = subsequence_dtw(X, Y[lo:hi + 1])
        if np.isfinite(cost2):
            cost, a, b = cost2, float(td[lo + f0]), float(td[lo + f1])
    if b - a < 0.8:
        b = min(a + 0.8, float(td[-1]))
    moves = []
    for mv in std["moves"]:
        s, e = max(mv["start"], a), min(mv["end"], b)
        full = mv["end"] - mv["start"]
        if e - s >= max(0.8, 0.25 * full):
            cut = (e - s) < full - 0.2
            moves.append(dict(mv, start=float(s), end=float(e), eights=None if cut else mv.get("eights"),
                              eight_offset=0, rom=_rom_of(feat_d, s, e),
                              name=mv["name"] + ("（片段）" if cut else "")))
    if not moves:                                    # 這一段不在原本切好的動作範圍內 → 整段當成一個動作
        moves = [dict(id=1, name=f"示範 {a:.1f}–{b:.1f} 秒", start=a, end=b, eights=None, eight_offset=0,
                      rom=_rom_of(feat_d, a, b))]
    out = dict(std)
    out.update(moves=moves, order=[m["id"] for m in moves], sets=1, align="global" if len(moves) > 1 else std.get("align", "moves"))
    # 「下蹲深度」是相對「這支影片裡站最直的時候」算的（取最高 10% 的骨盆位置當 0）。片段很短時，你的影片和示範
    # 各自的 0 點不一樣，會誤判成蹲得不夠深 → 示範也改成「只看這個區間」重新定 0 點，兩邊就一致了。
    if "下蹲深度" in feat_d and feat_d["下蹲深度"].notna().any():
        win = _in_range(feat_d["time"], a, b)
        base = np.nanpercentile(feat_d.loc[win, "下蹲深度"].to_numpy(float), 10) if win.any() else 0.0
        if np.isfinite(base):
            f2 = feat_d.copy()
            f2["下蹲深度"] = f2["下蹲深度"] - base
            f2.attrs.update(feat_d.attrs)
            out["features"] = f2
    info = {"起": round(a, 1), "迄": round(b, 1), "動作": [m["id"] for m in moves], "距離": round(float(cost), 3),
            "使用者起": round(float(tu[0]), 1), "使用者迄": round(float(tu[-1]), 1)}
    return out, info


def analyze_clip(std, user_lm_df, mirror=False):
    """自動判斷你跳的是示範的哪一段，只拿那一段來評分。回傳 (結果, 說明 dict)。"""
    sub, info = fit_clip(std, user_lm_df, mirror)
    res = analyze(sub, user_lm_df, mirror=mirror)
    res["警告"].insert(0, f"系統判斷你跳的是示範第 {info['起']}–{info['迄']} 秒（動作 {'、'.join(str(i) for i in info['動作'])}），只拿這一段來比。")
    return res, info


def analyze_auto(std, user_lm_df, mirror=False):
    """不用先選片段：你跳整套 → 照原本的整套比；你跳的只是其中一段 → 自動找出是哪一段再比。
    回傳 (結果, 實際用來比的標準, 說明 dict 或 None＝整套)。"""
    um = mirror_landmarks(user_lm_df) if mirror else user_lm_df
    mode = std.get("angle_mode", "2d")
    if mode == "3d" and not has_3d(um):
        mode = "2d"
    feat_u, _ = video_features(um, mode)
    cols = [n for n in C.FEATURE_NAMES if std["features"][n].notna().any() and feat_u[n].notna().any()]
    tu = feat_u["time"].to_numpy(float)
    i0, i1 = _active_span(feature_matrix(feat_u, cols), tu)
    dur = float(tu[i1] - tu[i0])
    mv = std["moves"]
    full = (mv[-1]["end"] - mv[0]["start"]) * int(std.get("sets") or 1)
    if dur >= 0.8 * full:
        return analyze(std, user_lm_df, mirror=mirror), std, None
    sub, info = fit_clip(std, user_lm_df, mirror)
    res = analyze(sub, user_lm_df, mirror=mirror)
    res["警告"].insert(0, f"系統判斷你跳的是示範第 {info['起']}–{info['迄']} 秒（動作 {'、'.join(str(i) for i in info['動作'])}），"
                          "只拿這一段來比。如果判斷不對，可到「進階」自己指定片段。")
    return res, sub, info


def active_range(lm_df, mirror=False, margin=0.5):
    """影片裡「真的在動」的起訖秒數（去掉開頭／結尾站著不動的部分，前後各留 margin 秒）。"""
    um = mirror_landmarks(lm_df) if mirror else lm_df
    mode = "3d" if has_3d(um) else "2d"
    feat, _ = video_features(um, mode)
    cols = [n for n in C.FEATURE_NAMES if feat[n].notna().any()]
    X = feature_matrix(feat, cols)
    t = feat["time"].to_numpy(float)
    i0, i1 = _active_span(X, t, margin=margin)
    return float(t[i0]), float(t[i1])
