"""
ui_render.py — 介面用的視覺元件（給 app.py 用）

  result_html(res)          ：分析結果卡片（分數環、等級、最需改善、人體關節圖、各組分數條、動作卡）
  empty_result_html()       ：還沒分析時的提示
  render_compare_video(...) ：「示範 vs 你」並排骨架動畫影片（依分析找到的動作範圍對齊時間，
                               問題關節標紅，下方標出組別、動作、第幾個八拍）

顏色與字型集中在這裡和 app.py 的 CSS；改配色只要改 PALETTE。
"""
import html
import os
import tempfile

import numpy as np
import pandas as pd

import config as C

PALETTE = {
    "bg": "#14132B", "panel": "#1E1C3F", "panel2": "#2A2850", "line": "#3C3489",
    "text": "#EEEDFE", "muted": "#AFA9EC", "demo": "#7F77DD", "user": "#F0997B",
    "good": "#97C459", "warn": "#EF9F27", "bad": "#F09595", "accent": "#D85A30", "na": "#5F5E5A",
}

TAG_KIND = {"手臂抬不夠高": "肩", "手臂角度不符": "肩", "手肘角度不符": "肘", "髖部幅度不足": "髖",
            "髖部角度不符": "髖", "膝蓋彎曲不足": "膝", "膝蓋角度不符": "膝",
            "手腕角度不符": "腕", "手指姿勢不符": "腕", "手勢不符": "腕", "腳踝角度不符": "踝",
            "手位不到位": "腕", "腳步開合不足": "踝", "身體側傾": "髖"}   # 手指標在手腕的位置


def grade(score):
    """分數 → (文字, css 類別)。良好／留意／待改善，不只靠顏色傳達。"""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "無法評分", "na"
    if score >= C.GRADE_GOOD:
        return "良好", "good"
    if score >= C.GRADE_OK:
        return "留意", "warn"
    return "待改善", "bad"


def _e(s):
    return html.escape(str(s))


# ====================================================================
# 結果卡片
# ====================================================================
def _ring(score):
    pct = 0 if score is None else max(0.0, min(1.0, score / 100))
    c = 2 * np.pi * 48
    return f"""<svg viewBox="0 0 120 120" class="mc-ring" role="img" aria-label="總分 {score}">
  <circle cx="60" cy="60" r="48" fill="none" stroke="{PALETTE['line']}" stroke-width="10"/>
  <circle cx="60" cy="60" r="48" fill="none" stroke="{PALETTE['user']}" stroke-width="10" stroke-linecap="round"
          stroke-dasharray="{pct * c:.1f} {c:.1f}" transform="rotate(-90 60 60)"/>
  <text x="60" y="64" text-anchor="middle" font-size="34" font-weight="600" fill="#fff">{score:.0f}</text>
  <text x="60" y="84" text-anchor="middle" font-size="11" fill="{PALETTE['muted']}">總分 / 100</text>
</svg>"""


def joint_status(res):
    """每個關節的狀態：有問題的動作（分數未達良好）裡，主要問題對應的關節標成該動作的等級。"""
    st = {k: "good" for k in ("左肩", "右肩", "左肘", "右肘", "左髖", "右髖", "左膝", "右膝",
                              "左腕", "右腕", "左踝", "右踝")}
    order = {"good": 0, "warn": 1, "bad": 2, "na": 0}
    # 沒有評分的關節（例如只拍上半身時的腿）畫成灰色
    scored = set()
    for d in res.get("details", {}).values():
        scored |= set(d.get("cols", []))
    if scored:
        for j in st:
            names = [j] + (["左手指" if j == "左腕" else "右手指"] if j in ("左腕", "右腕") else [])
            if not any(c.startswith(n) for n in names for c in scored):
                st[j] = "na"
    for _, r in res["moves"].iterrows():
        kind = TAG_KIND.get(str(r.get("主要問題", "")))
        if not kind:
            continue
        _, cls = grade(r["相似度分數"])
        if cls in ("good", "na"):
            cls = "warn"
        for side in "左右":
            j = side + kind
            if st[j] != "na" and order[cls] > order[st[j]]:
                st[j] = cls
    return st


def _body_map(status):
    """人體關節圖（面對鏡頭：被拍者的左邊在畫面右側）。"""
    col = {"good": PALETTE["good"], "warn": PALETTE["warn"], "bad": PALETTE["bad"], "na": PALETTE["na"]}
    P = {"左肩": (64, 38), "右肩": (36, 38), "左肘": (74, 62), "右肘": (26, 62),
         "左髖": (58, 80), "右髖": (42, 80), "左膝": (60, 110), "右膝": (40, 110),
         "左腕": (80, 84), "右腕": (20, 84), "左踝": (60, 140), "右踝": (40, 140)}
    bones = [((50, 26), (50, 80)), ((36, 38), (64, 38)), ((36, 38), (26, 62)), ((26, 62), (20, 84)),
             ((64, 38), (74, 62)), ((74, 62), (80, 84)), ((42, 80), (58, 80)), ((42, 80), (40, 110)),
             ((40, 110), (40, 142)), ((58, 80), (60, 110)), ((60, 110), (60, 142))]
    s = [f'<svg viewBox="0 0 100 150" class="mc-body" role="img" aria-label="人體關節圖">',
         f'<circle cx="50" cy="15" r="10" fill="none" stroke="{PALETTE["muted"]}" stroke-width="3"/>']
    for (a, b) in bones:
        s.append(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{PALETTE["muted"]}" '
                 f'stroke-width="3" stroke-linecap="round"/>')
    for j, (x, y) in P.items():
        c = col[status[j]]
        if status[j] in ("warn", "bad"):
            s.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{c}" opacity="0.3"/>')
        s.append(f'<circle cx="{x}" cy="{y}" r="{5 if status[j] in ("warn", "bad") else 4}" fill="{c}">'
                 f'<title>{j}{"（未評分）" if status[j] == "na" else ""}</title></circle>')
    s.append("</svg>")
    return "".join(s)


def _headline(res):
    """最需改善：一句標題＋一句說明。"""
    m = res["moves"]
    if res.get("順序錯誤組別"):
        return (f"第 {'、'.join(map(str, res['順序錯誤組別']))} 組的動作順序不對", "請照示範的順序做。")
    if res.get("順序錯誤動作") and res.get("組數", 1) == 1:
        return ("動作順序和示範不同", f"你的順序 {res['偵測到的順序']}，示範是 {res['標準順序']}。")
    if res["最需改善動作"] is None:
        return ("無法評分", "請確認影片全身入鏡、光線充足。")
    sel = m["動作編號"] == res["最需改善動作"]
    if res.get("組數", 1) > 1 and res.get("最需改善組別"):
        sel &= m["組別"] == res["最需改善組別"]
    row = m[sel].iloc[0]
    where = f"第 {res['最需改善組別']} 組的" if res.get("組數", 1) > 1 else ""
    name = row["動作名稱"]
    if row["相似度分數"] is not None and row["相似度分數"] >= C.GRADE_GOOD:
        return ("每個動作都做得很好", f"相對最弱的是{where}「{name}」，保持下去。")
    tag = row["主要問題"] or "和示範有差距"
    advice = str(row["改善建議"]).split("；")[0]
    return (f"{where}「{name}」{tag}", advice)


def result_html(res):
    total = res["總分"]
    g_txt, g_cls = grade(total)
    n_sets = res.get("組數", 1)
    title, detail = _headline(res)
    sub = f"{n_sets} 組平均" if n_sets > 1 else ("已鏡像翻轉" if res.get("鏡像") else "")
    out = ['<div class="mc-wrap">',
           '<div class="mc-hero">', _ring(total),
           '<div class="mc-hero-text">',
           f'<span class="mc-pill mc-{g_cls}">{g_txt}{"・" + _e(sub) if sub else ""}</span>',
           '<div class="mc-label">最需要改善</div>',
           f'<div class="mc-title">{_e(title)}</div>',
           f'<div class="mc-detail">{_e(detail)}</div>',
           '</div>', _body_map(joint_status(res)), '</div>']
    # 各組分數條
    if n_sets > 1:
        out.append('<div class="mc-sets">')
        for _, r in res["sets"].iterrows():
            t, cls = grade(r["總分"])
            out.append(f'<div class="mc-set mc-set-{cls}"><div class="mc-set-name">第 {r["組別"]} 組</div>'
                       f'<div class="mc-set-score">{r["總分"]:.0f}</div>'
                       f'<div class="mc-bar"><div class="mc-bar-fill mc-fill-{cls}" style="width:{r["總分"]:.0f}%"></div></div>'
                       f'<div class="mc-set-tag">{t}</div></div>')
        out.append('</div>')
    # 動作卡：每個動作取各組平均分數，說明取最差那一組
    out.append('<div class="mc-moves">')
    m = res["moves"]
    for k, sub_df in m.groupby("動作編號", sort=False):
        sc = sub_df["相似度分數"].dropna()
        avg = float(sc.mean()) if len(sc) else None
        t, cls = grade(avg)
        worst = sub_df.loc[sub_df["相似度分數"].fillna(1e9).idxmin()]
        w_sc = worst["相似度分數"]
        w_txt, w_cls = grade(w_sc)
        multi = n_sets > 1
        if w_cls == "good" and not worst["主要問題"]:
            # 每一組都良好
            note_cls, note = "good", ("每組都穩定" if multi else "和示範相近，保持")
            tag = "良好"
        elif multi:
            # 平均可能還不錯，但某一組掉分 → 直接點出那一組的分數，不寫「良好」
            note_cls, tag = (w_cls if w_cls != "good" else "warn"), (w_txt if w_cls != "good" else "留意")
            w_lab = "無法評分" if w_sc is None or pd.isna(w_sc) else f"{w_sc:.0f} 分"
            note = f"第 {worst['組別']} 組 {w_lab}：{worst['主要問題'] or '和示範有差距'}"
        else:
            note_cls, tag = cls, t
            note = worst["主要問題"] or "和示範有差距"
        score_txt = "—" if avg is None else f"{avg:.0f}"
        avg_lab = f"平均 {score_txt}・" if multi and note_cls != "good" else ""
        out.append(f'<div class="mc-move"><div class="mc-badge mc-{cls}">{score_txt}</div>'
                   f'<div><div class="mc-move-name">{"" if str(worst["動作名稱"]).startswith("第 ") else f"動作 {k}　"}'
                   f'{_e(worst["動作名稱"])}</div>'
                   f'<div class="mc-move-note mc-note-{note_cls}">{tag}・{avg_lab}{_e(note)}</div></div></div>')
    out.append('</div>')
    if res.get("警告"):
        items = "".join(f"<li>{_e(w)}</li>" for w in res["警告"][:4])
        out.append(f'<details class="mc-alert"><summary>提醒（{len(res["警告"])}）</summary><ul>{items}</ul></details>')
    out.append('</div>')
    return "".join(out)


def empty_result_html(msg="選好標準動作、上傳練習影片，按「開始分析」後結果會顯示在這裡"):
    return (f'<div class="mc-empty"><div class="mc-empty-icon">♪</div>'
            f'<div class="mc-empty-title">準備好就開始</div><div class="mc-empty-text">{_e(msg)}</div></div>')


# ====================================================================
# 「示範 vs 你」並排骨架動畫影片
# ====================================================================
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (15, 19), (16, 20), (27, 31), (28, 32)]
KIND_LMS = {"肩": (11, 12), "肘": (13, 14), "髖": (23, 24), "膝": (25, 26), "腕": (15, 16), "踝": (27, 28)}


def _font(size):
    from PIL import ImageFont
    for f in ("msjh.ttc", "msjhbd.ttc", "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msyh.ttc",
              "/System/Library/Fonts/PingFang.ttc", "NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(f, size), True
        except OSError:
            continue
    return ImageFont.load_default(), False


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _pose_at(lm, t, times):
    i = int(np.clip(np.searchsorted(times, t), 0, len(lm) - 1))
    row = lm.iloc[i]
    if not row.get("detected", 1):
        return None
    w, h = float(row.get("width", 16)), float(row.get("height", 9))
    pts = {}
    for k in range(33):
        x, y, v = row.get(f"x{k}"), row.get(f"y{k}"), row.get(f"v{k}")
        if pd.notna(x) and pd.notna(y) and (pd.isna(v) or v >= C.VISIBILITY_MIN):
            pts[k] = (float(x) * w, float(y) * h)
    return pts


def _torso(lm):
    w = lm["width"].iloc[0] if "width" in lm else 16
    h = lm["height"].iloc[0] if "height" in lm else 9
    sh = ((lm["x11"] + lm["x12"]) / 2 * w, (lm["y11"] + lm["y12"]) / 2 * h)
    hp = ((lm["x23"] + lm["x24"]) / 2 * w, (lm["y23"] + lm["y24"]) / 2 * h)
    vis = lambda i: (lm[f"v{i}"] >= C.VISIBILITY_MIN) if f"v{i}" in lm else True
    d = np.hypot(sh[0] - hp[0], sh[1] - hp[1]).where(vis(23) & vis(24))
    if np.isfinite(d).any():
        return float(np.nanmedian(d))
    # 看不到髖（只拍上半身）→ 用肩寬估軀幹長（軀幹 ≈ 肩寬 × 1.5）
    sw = np.hypot((lm["x11"] - lm["x12"]) * w, (lm["y11"] - lm["y12"]) * h)
    return float(np.nanmedian(sw)) * 1.5 if np.isfinite(sw).any() else 100.0


def _draw_figure(draw, pts, cx, cy, scale, color, bad_lms=()):
    if not pts:
        return
    if 23 in pts and 24 in pts:
        hx, hy = (pts[23][0] + pts[24][0]) / 2, (pts[23][1] + pts[24][1]) / 2
    elif 11 in pts and 12 in pts:           # 只拍上半身：以肩膀中點為準，往上移讓上半身置中
        hx, hy = (pts[11][0] + pts[12][0]) / 2, (pts[11][1] + pts[12][1]) / 2
        cy = cy - 40
    else:
        return
    P = {k: (cx + (x - hx) * scale, cy + (y - hy) * scale) for k, (x, y) in pts.items()}
    for a, b in BONES:
        if a in P and b in P:
            draw.line([P[a], P[b]], fill=color, width=7)
    if 0 in P:
        r = 16
        draw.ellipse([P[0][0] - r, P[0][1] - r, P[0][0] + r, P[0][1] + r], outline=color, width=5)
    for k in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
        if k in P:
            bad = k in bad_lms
            r = 11 if bad else 6
            if bad:
                draw.ellipse([P[k][0] - 20, P[k][1] - 20, P[k][0] + 20, P[k][1] + 20], fill=(120, 40, 40))
            draw.ellipse([P[k][0] - r, P[k][1] - r, P[k][0] + r, P[k][1] + r],
                         fill=_hex(PALETTE["bad"]) if bad else color)


def _time_warp(res, k):
    """把「你的時間」對應到「示範的時間」（用分析時的 DTW 路徑，單調遞增）。沒有路徑就回傳 None（改用線性對應）。"""
    d = (res.get("details") or {}).get(k)
    if not d or not d.get("path"):
        return None
    try:
        dt = d["demo"]["time"].to_numpy(float)
        ut = d["user"]["time"].to_numpy(float)
        by_u = {}
        for i, j in d["path"]:
            by_u.setdefault(int(j), []).append(dt[int(i)])
        js = sorted(by_u)
        xs = np.array([ut[j] for j in js])
        ys = np.maximum.accumulate(np.array([np.mean(by_u[j]) for j in js]))
        return (xs, ys) if len(xs) >= 2 else None
    except (KeyError, IndexError):
        return None


def render_compare_video(std, res, demo_lm, user_lm, out_path, fps=12, progress=None):
    """依分析找到的每個動作範圍，把示範的對應片段線性對齊到你的時間軸，畫成左右並排的骨架動畫。"""
    import cv2
    from PIL import Image, ImageDraw
    from pose_extract import to_h264
    W, H = 960, 540
    bg, panel = _hex(PALETTE["bg"]), _hex(PALETTE["panel"])
    f_lab, has_cjk = _font(22)
    f_info, _ = _font(24)
    moves = {mv["id"]: mv for mv in std["moves"]}
    rows = res["moves"].sort_values("使用者開始秒").to_dict("records")
    if not rows:
        return None
    d_times = demo_lm["time"].to_numpy(float)
    u_times = user_lm["time"].to_numpy(float)
    s_demo = 115.0 / max(_torso(demo_lm), 1e-6)
    s_user = 115.0 / max(_torso(user_lm), 1e-6)
    frames = []
    for r in rows:
        mv = moves.get(int(r["動作編號"]))
        if mv is None:
            continue
        u0, u1 = float(r["使用者開始秒"]), float(r["使用者結束秒"])
        d0, d1 = float(mv["start"]), float(mv["end"])
        kind = TAG_KIND.get(str(r.get("主要問題", "")))
        flag = kind and r["相似度分數"] is not None and r["相似度分數"] < C.GRADE_GOOD
        bad = KIND_LMS.get(kind, ()) if flag else ()
        eights = int(round(mv.get("eights") or 0))
        warp = _time_warp(res, int(r["動作編號"]))      # 依 DTW 對齊路徑：你停在原地等待時，示範也停在對應的那一格
        for t in np.arange(u0, u1, 1.0 / fps):
            frac = (t - u0) / max(u1 - u0, 1e-6)
            td_ = float(np.interp(t, warp[0], warp[1])) if warp else d0 + frac * (d1 - d0)
            frames.append((t, td_, r, mv, bad, eights, frac))
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n = len(frames)
    for i, (tu, td, r, mv, bad, eights, frac) in enumerate(frames):
        img = Image.new("RGB", (W, H), bg)
        dr = ImageDraw.Draw(img)
        for x0 in (16, W // 2 + 8):
            dr.rounded_rectangle([x0, 16, x0 + W // 2 - 24, H - 70], radius=18, fill=panel)
        _draw_figure(dr, _pose_at(demo_lm, td, d_times), W // 4 + 4, H * 0.50, s_demo, _hex(PALETTE["demo"]))
        _draw_figure(dr, _pose_at(user_lm, tu, u_times), 3 * W // 4 - 4, H * 0.50, s_user,
                     _hex(PALETTE["user"]), bad)
        for x0, txt, col in ((34, "示範" if has_cjk else "Demo", PALETTE["line"]),
                             (W // 2 + 26, "你" if has_cjk else "You", PALETTE["accent"])):
            tw = dr.textlength(txt, font=f_lab)
            dr.rounded_rectangle([x0, 30, x0 + tw + 28, 64], radius=17, fill=_hex(col))
            dr.text((x0 + 14, 33), txt, font=f_lab, fill=(255, 255, 255))
        unit = ""
        if eights >= 2:
            u_no = min(int(frac * eights) + 1, eights) + int(mv.get("eight_offset", 0))
            unit = f"・第 {u_no} 個八拍" if has_cjk else f" | 8-count {u_no}"
        grp = (f"第 {r['組別']} 組・" if has_cjk else f"Set {r['組別']} | ") if "組別" in r else ""
        info = (f"{grp}第 {r['動作編號']} 段{unit}" if has_cjk and std.get("align") == "global"
                else f"{grp}動作 {r['動作編號']}「{mv['name']}」{unit}" if has_cjk
                else f"{grp}Move {r['動作編號']}{unit}")
        dr.text((24, H - 54), info, font=f_info, fill=_hex(PALETTE["text"]))
        if bad:
            warn = r["主要問題"] if has_cjk else "check red joints"
            tw = dr.textlength(warn, font=f_info)
            dr.text((W - 24 - tw, H - 54), warn, font=f_info, fill=_hex(PALETTE["bad"]))
        bar_w = (W - 48) * (i + 1) / n
        dr.rounded_rectangle([24, H - 16, W - 24, H - 10], radius=3, fill=_hex(PALETTE["line"]))
        dr.rounded_rectangle([24, H - 16, 24 + bar_w, H - 10], radius=3, fill=_hex(PALETTE["user"]))
        vw.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        if progress and i % 30 == 0:
            progress(i / n)
    vw.release()
    to_h264(tmp)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    import shutil
    shutil.move(tmp, out_path)
    return out_path
