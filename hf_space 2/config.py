"""
config.py — 全系統共用設定（關節定義、門檻、評分權重）
第 4 週「調整評分權重」主要就是改這個檔案。
"""

# ---------- MediaPipe Pose 33 個 landmark 中會用到的索引 ----------
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_EAR, R_EAR = 7, 8
L_HEEL, R_HEEL, L_FOOT, R_FOOT = 29, 30, 31, 32
L_INDEX, R_INDEX = 19, 20          # 手部（食指根部附近）
L_FOOT, R_FOOT = 31, 32            # 腳尖
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# ---------- 關節角度定義：角度 = 以中間點為頂點的夾角 (a, 頂點, c) ----------
# 「左/右」是指「被拍攝者本人」的左/右（MediaPipe 的定義），不是畫面左右。
ANGLE_DEFS = {
    "左肩": (L_HIP, L_SHOULDER, L_ELBOW),      # 手臂抬起程度：手放下≈0~20°，高舉≈160~180°
    "右肩": (R_HIP, R_SHOULDER, R_ELBOW),
    "左肘": (L_SHOULDER, L_ELBOW, L_WRIST),    # 手肘伸直≈180°
    "右肘": (R_SHOULDER, R_ELBOW, R_WRIST),
    "左髖": (L_SHOULDER, L_HIP, L_KNEE),       # 身體直立≈180°，前彎/抬腿會變小
    "右髖": (R_SHOULDER, R_HIP, R_KNEE),
    "左膝": (L_HIP, L_KNEE, L_ANKLE),          # 腿伸直≈180°，彎曲會變小
    "右膝": (R_HIP, R_KNEE, R_ANKLE),
    "左腕": (L_ELBOW, L_WRIST, L_INDEX),       # 手腕：和前臂成一直線≈180°，壓腕／勾手會變小
    "右腕": (R_ELBOW, R_WRIST, R_INDEX),
    "左踝": (L_KNEE, L_ANKLE, L_FOOT),         # 腳踝：小腿和腳背的夾角，繃腳變大、勾腳變小
    "右踝": (R_KNEE, R_ANKLE, R_FOOT),
}
ANGLE_NAMES = list(ANGLE_DEFS.keys())
MAIN_ANGLES = ANGLE_NAMES[:8]       # 肩肘髖膝：自動分段判斷「立正」、拍攝品質只看這幾個（手腕腳踝比較會抖）

# 額外特徵：下蹲深度（正面拍攝時膝蓋彎曲角度會被「透視壓縮」，用骨盆下降量補強）
# 值 = (站立基準骨盆高度 - 當下骨盆高度) / 軀幹長，單位：軀幹長
# 手指：MediaPipe Hands 抓 21 個手部關節點，算 5 根手指的彎曲角度平均（伸直≈180°，握拳會變小）
# 軀幹側傾（度）：肩膀中點相對骨盆中點偏離垂直線的角度（正＝往被拍攝者的左邊傾），抓身體有沒有跟著側彎
# 比例型特徵（單位＝軀幹長＝肩中點到髖中點的距離，所以不受人高矮、離鏡頭遠近影響）：
#   下蹲深度、左右腕高度（手腕比同側肩膀高多少）、左右腕外展（手腕離開身體中線多遠）、
#   腳距（兩腳踝水平距離）、雙腕間距（兩手腕距離：拍手、合掌、打開）
# 為什麼加：肩角度只知道「手抬多高」，分不出「往前舉」還是「往旁邊舉」；跳舞有很多手位、腳步、側彎
# 為了讓分析更精準，再加 11 個姿態角度（全部由 MediaPipe 的同一批關節點算出，不用多跑模型）：
#   肢段傾角：上臂／前臂／大腿／小腿各自「和垂直線的夾角」（0°＝垂直往下，90°＝水平，180°＝往上），
#             不管身體有沒有傾斜，都是和重力方向比；和關節角度（相對身體）互補
#   線傾斜：  肩線、髖線、頭（雙耳連線）有沒有歪（正＝被拍攝者的左邊比較低）
SEGMENT_ANGLES = {"左上臂傾角": (L_SHOULDER, L_ELBOW), "右上臂傾角": (R_SHOULDER, R_ELBOW),
                  "左前臂傾角": (L_ELBOW, L_WRIST), "右前臂傾角": (R_ELBOW, R_WRIST),
                  "左大腿傾角": (L_HIP, L_KNEE), "右大腿傾角": (R_HIP, R_KNEE),
                  "左小腿傾角": (L_KNEE, L_ANKLE), "右小腿傾角": (R_KNEE, R_ANKLE),
                  # 手掌（手腕→食指根）、腳掌（腳跟→腳尖）：用到臉以外的末端關節點；90°＝水平，小於 90°＝指尖／腳尖朝下
                  "左手掌傾角": (L_WRIST, L_INDEX), "右手掌傾角": (R_WRIST, R_INDEX),
                  "左腳掌傾角": (L_HEEL, L_FOOT), "右腳掌傾角": (R_HEEL, R_FOOT)}
LINE_TILTS = {"肩線傾斜": (L_SHOULDER, R_SHOULDER), "髖線傾斜": (L_HIP, R_HIP), "頭部側傾": (L_EAR, R_EAR)}
SIGNED_FEATURES = ["軀幹側傾"] + list(LINE_TILTS)       # 有正負號的角度（不比最高／最低）
EXTRA_ANGLE_FEATURES = ["軀幹側傾"] + list(LINE_TILTS) + list(SEGMENT_ANGLES)
RATIO_FEATURES = ["下蹲深度", "左腕高度", "右腕高度", "左腕外展", "右腕外展", "腳距", "雙腕間距"]
FINGER_FEATURES = ["左手指", "右手指"]
EXTRA_FEATURES = EXTRA_ANGLE_FEATURES + RATIO_FEATURES + FINGER_FEATURES
FEATURE_NAMES = ANGLE_NAMES + EXTRA_FEATURES


def is_ratio(name):
    return name in RATIO_FEATURES

# 每個關節要用到哪些 landmark（用來判斷 visibility）
FEATURE_LANDMARKS = {name: list(idx) for name, idx in ANGLE_DEFS.items()}
FEATURE_LANDMARKS["軀幹側傾"] = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
for _n, _ids in {**SEGMENT_ANGLES, **LINE_TILTS}.items():
    FEATURE_LANDMARKS[_n] = list(_ids)
FEATURE_LANDMARKS["下蹲深度"] = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["左腕高度"] = [L_SHOULDER, L_WRIST, R_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["右腕高度"] = [R_SHOULDER, R_WRIST, L_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["左腕外展"] = [L_SHOULDER, L_WRIST, R_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["右腕外展"] = [R_SHOULDER, R_WRIST, L_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["腳距"] = [L_ANKLE, R_ANKLE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["雙腕間距"] = [L_WRIST, R_WRIST, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
FEATURE_LANDMARKS["左手指"] = [L_WRIST]
FEATURE_LANDMARKS["右手指"] = [R_WRIST]
QUALITY_LANDMARKS = sorted({i for n in MAIN_ANGLES for i in ANGLE_DEFS[n]})

# 細部關節（手腕、腳踝、手指）：鏡頭遠時比較不準，DTW 對齊與評分時權重降低，避免雜訊蓋過大動作
FINE_JOINTS = {"左腕", "右腕", "左踝", "右踝", "左手指", "右手指",
               "左手掌傾角", "右手掌傾角", "左腳掌傾角", "右腳掌傾角"}
FINE_SCALE = 0.5            # DTW 對齊時細部關節特徵乘上這個係數
FINE_JOINT_WEIGHT = 0.5     # 角度分加權時細部關節的權重倍率
# （細部關節的「主要活動」「提出建議」門檻改由容許值 tol 推出，見下面「評分」區塊的 DEFAULT_TOL）
DETECT_HANDS = True         # 是否偵測手指與手勢（MediaPipe Hands，骨架擷取會慢一些；False＝不偵測）

# ---------- 3D 角度 ----------
# MediaPipe 除了影像座標，還會估計每個關節的 3D 位置（世界座標，公尺）。
# 用 3D 算角度，正面拍時「膝蓋往前彎」「手往前伸」這類朝鏡頭方向的動作才不會被壓扁。
# 舊的骨架資料（沒有 3D 座標）自動改用 2D。
ANGLE_3D = True

# ---------- 手勢（手勢舞） ----------
W_GESTURE = 0.2             # 示範這段有明確手勢時，動作分 = 0.8 × 原本 + 0.2 × 手勢吻合率
GESTURE_MIN_RATIO = 0.3     # 一段裡某個手勢出現超過 30% 的時間，才算「這段有手勢」
GESTURE_MATCH_MIN = 0.6     # 手勢吻合率低於 60% → 提出「手勢不對」的建議

# ---------- 多人 ----------
MAX_PEOPLE = 6              # 多人模式最多同時追蹤幾個人
MIN_PERSON_COVERAGE = 0.3   # 出現時間少於影片 30% 的人（路人、誤判）不分析

# ---------- 前處理 ----------
VISIBILITY_MIN = 0.5        # visibility 低於此值的 landmark 視為不可信，該幀該關節不納入計算
MAX_MISSING_RATIO = 0.4     # 某關節在某動作中缺值比例超過此值 → 該關節此動作不評分
SMOOTH_WINDOW = 5           # 角度時間序列的中位數平滑視窗（幀，以原始 fps 計）
ANALYSIS_FPS = 10           # 比對前降採樣到 10 fps，DTW 才不會太慢

# ---------- DTW 比對 ----------
# 特徵縮放：角度除以 180、下蹲深度乘上此係數，讓兩種特徵大小相近
DROP_SCALE = 1.5
RATIO_SCALE = {"下蹲深度": DROP_SCALE}   # 比例型特徵進 DTW 時的縮放（角度是 /180）
RATIO_SCALE_DEFAULT = 0.5
# --- 同步（對齊）---
DTW_STEP_PENALTY = 0.012     # DTW 每走一步「一邊停住等另一邊」就罰這麼多（特徵尺度），避免為了湊低分把影片亂扭
SYNC_RATIO_OK = (0.6, 1.7)   # 單一動作的速度比超出這個範圍 → 判定「可能沒對上」
SYNC_MEDIAN_OK = (0.75, 1.35)   # 整體速度比的正常範圍
SYNC_LEN_RATIO = (0.45, 2.2)    # 你的影片長度／示範選到的片段長度 超出這個範圍 → 先提醒
SEGMENT_OVERLAP_MAX = 0.5   # 兩個動作在使用者影片中重疊超過 50% 時，重新搜尋較差的那個
SET_LEN_TOL = 0.25          # 重複組數：對齊出的各組長度和中位數差超過 25% → 改用平均分配各組範圍
SET_MARGIN_SEC = 1.0        # 重複組數：每一組的範圍前後多留幾秒，讓組內找動作有餘裕

# ---------- 示範影片自動分段（segmentation.py） ----------
# 分段方式："rhythm"＝體操連續動作（跟著音樂做，每個動作同樣幾個八拍 → 整套動作等長切）
#           "rest"  ＝動作之間會回到立正停頓（依停頓切）
SEG_MODE = "rhythm"
BEAT_GRID_TOL = 0.15        # 依音樂拍點推算的總長和偵測到的動作總長差超過 15% → 不用拍點，改等長切
RHYTHM_ONSET_LEVEL = 0.25   # 體操模式：從偵測到的動作往前／後延伸，直到「離開立正程度」低於此值（＝真正開始/結束動）
REST_REF_SEC = 1.0          # 以影片開頭幾秒的姿勢當「立正」基準（SOP：開頭先立正 1–2 秒）
REST_ANGLE_TOL = 20.0       # 所有關節角度與立正相差都在此度數內 → 算靜止
REST_DROP_TOL = 0.06        # 下蹲深度與立正相差在此值內（單位：軀幹長）→ 算靜止
REST_MIN_SEC = 0.5          # 靜止至少這麼久才當作「動作之間的停頓」
MOVE_MIN_SEC = 1.5          # 活動區間短於此秒數視為晃動，不算一個動作
SAME_MOVE_DIST = 0.45       # 兩段「動作樣貌」差距小於此值 → 視為同一個動作（重複次數）
SPLIT_DIST = 0.5            # 一段裡前後半樣貌差距超過此值 → 判定為兩個沒停頓的動作，切開
SPLIT_LEN_RATIO = 1.6       # 只有長度超過一般段落（中位數）這麼多倍的才考慮切開
MERGE_GAP_WEIGHT = 0.2     # 段數太多要合併時：樣貌差距 + 此權重 × 間隔秒數，最小的先合併
AUTO_PHRASE_EIGHTS = 2      # 全自動模式：每段幾個八拍（有音樂拍點時）
AUTO_PHRASE_SEC = 8.0       # 全自動模式：沒有音樂時每段大約幾秒（≈ 120 BPM 的 2 個八拍）
AUTO_BPM_RANGE = (70, 160)  # 全自動模式：偵測到的 BPM 超出範圍時視為倍速／半速錯誤並修正
SEG_PAD_SEC = 0.1          # 每段前後多留的秒數（太大會把立正幀算進示範幅度）

# ---------- 評分：全部由「容許值 tol」推出來 ----------
# tol = 同一個人把同一個動作重複做，這個特徵「自然會差多少」（含骨架偵測本身的抖動）。
#   角度型單位是度，比例型單位是軀幹長。
# 容許值不再是亂設的固定數字：建立標準時，系統會從標準影片「自己」估出每個特徵的 tol
#   （骨架抖動 ＋ 影片裡重複出現的動作之間的差異），存進該標準；
#   估不出來（影片太短、沒有重複動作）才退回下面的預設值。（calibration.py）
DEFAULT_TOL_ANGLE = 5.0                       # 預設：關節角度自然差 5°
DEFAULT_TOL = {                               # 預設：其他特徵
    "左腕": 10.0, "右腕": 10.0, "左踝": 10.0, "右踝": 10.0,      # 細部關節：偵測比較抖，容許較大
    "左手指": 10.0, "右手指": 10.0,
    "軀幹側傾": 4.0, "肩線傾斜": 4.0, "髖線傾斜": 4.0, "頭部側傾": 5.0,
    "左手掌傾角": 12.0, "右手掌傾角": 12.0, "左腳掌傾角": 12.0, "右腳掌傾角": 12.0,
    "下蹲深度": 0.03,
    "左腕高度": 0.10, "右腕高度": 0.10,
    "左腕外展": 0.10, "右腕外展": 0.10,
    "腳距": 0.12, "雙腕間距": 0.12,
}
TOL_MIN_RATIO, TOL_MAX_RATIO = 0.8, 2.0      # 估出來的 tol 只能在預設值的 0.8～2 倍之間（避免資料太怪時估出離譜的值）
# 注意：示範影片本身的骨架抖動只能說明「偵測誤差」，不能代表「真人重複做同一動作會差多少」；
#   所以沒有找到重複動作時，tol 只會被抖動「往上調」，不會往下調到預設值以下。
NOISE_K = 2.5                                 # tol 至少是骨架抖動標準差的 2.5 倍

# 其餘門檻都是 tol 的倍數（所以只要 tol 對，全部跟著對）：
TAU_K = 6.0      # 特徵分 = 100 × exp(-平均差 / (TAU_K × tol))：自然差異 ≈ 85 分，3 倍自然差異 ≈ 61 分，6 倍 ≈ 37 分
ACTIVE_K = 3.0   # 示範中活動範圍 ≥ 3 × tol，才算「這個動作有用到這個特徵」（才算幅度分、才給建議）
FB_K = 3.0       # 平均差 ≥ 3 × tol 才提出改善建議（比自然差異大很多才說你做錯）
STATIC_K = 6.0   # 示範中沒在動的特徵（維持某個姿勢），平均差 ≥ 6 × tol 也提出建議
SHORT_K = 3.0    # 八拍定位：某個八拍的最高／最低值與示範差 ≥ 3 × tol 才指出

# 以下是舊版的固定數字（預設 tol 推出來的值），只剩「自動分段」還在用；評分已全部改用 tol
ANGLE_TAU = TAU_K * DEFAULT_TOL_ANGLE
ROM_MIN_DEMO_RANGE = ACTIVE_K * DEFAULT_TOL_ANGLE
DROP_MIN_DEMO_RANGE = ACTIVE_K * DEFAULT_TOL["下蹲深度"]
# 動作幅度分數：使用者活動範圍 / 示範活動範圍 = ratio，ratio>=1 給滿分，
#   低於 1 時依 (ratio ** ROM_POWER) 扣分
ROM_POWER = 1.5

# 單一動作分數 = W_ANGLE * 角度分 + W_ROM * 幅度分
W_ANGLE = 0.6
W_ROM = 0.4
# 動作部分 = (1-W_WORST) * 各動作平均 + W_WORST * 最低分動作
#   （只平均的話，一個動作做錯會被其他做對的動作稀釋，分不出正確/錯誤版）
W_WORST = 0.5
# 總分 = W_MOVES * 動作部分 + W_ORDER * 順序分
#   順序分 = 出現在正確位置的動作比例 × 100
W_MOVES = 0.85
W_ORDER = 0.15
# 節奏分權重：預設 0（只顯示、不算進總分）。
#   跟做影片沒放音樂時，每個人速度本來就不同，算進總分不公平；
#   跟做影片也跟著音樂做時，可改成 0.1~0.2，總分會依權重比例重新正規化成 100 分制
W_RHYTHM = 0.0

# ---------- 節奏（跟拍）與八拍定位 ----------
# 節奏分 = 100 * exp(-|ln(速度比)| / RHYTHM_TAU)，速度比 = 使用者花的時間 / 示範花的時間
#   慢或快 5% → 82 分，10% → 68 分，20% → 48 分
RHYTHM_TAU = 0.25
RHYTHM_FEEDBACK = 0.15      # 整個動作快／慢超過 15% → 提出節奏建議
RHYTHM_UNIT_FEEDBACK = 0.30 # 單一八拍快／慢超過 30% → 指出是哪個八拍拖拍／搶拍
# （某個八拍沒做到位的門檻＝SHORT_K × 各特徵的 tol，見「評分」區塊）

# 主要活動關節加權：示範中活動範圍越大的關節，在該動作中權重越高
ACTIVE_JOINT_WEIGHT = 3.0

# 改善建議門檻
# （提出建議的差距門檻＝FB_K × tol）
FEEDBACK_ROM_RATIO = 0.75   # 幅度不到示範的 75% 才提出建議
GOOD_MOVE_SCORE = 80        # 動作分數 >= 80 視為做得好

# ---------- 介面 ----------
UI_THEME = "stage"          # "stage"＝深色舞台風（預設）；"light"＝亮色（教室投影太暗時改這個）
APP_NAME = "舞蹈動作辨識與練習回饋"
GRADE_GOOD = 85             # 分數 ≥ 85 標「良好」（綠）
GRADE_OK = 70               # 分數 ≥ 70 標「留意」（琥珀），以下標「待改善」（紅）

# 判定「需要改善」的動作：分數最低者；若有順序錯誤，另外標示


# ====================================================================
# 載入 tune.py 用人評分數調出來的權重（沒有 tuned.json 就用上面的預設值）
# ====================================================================
def _load_tuned():
    import json, os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned.json")
    if not os.path.exists(p):
        return
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:  # noqa: BLE001
        return
    g = globals()
    for k in ("W_ANGLE", "W_ROM", "W_WORST", "ROM_POWER", "W_RHYTHM"):
        if k in d and isinstance(d[k], (int, float)):
            g[k] = float(d[k])


_load_tuned()
