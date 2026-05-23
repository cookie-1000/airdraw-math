"""
AI AirDraw Math Interface - MVP v3
Controls:
  Pinch thumb + middle →  draw  (index finger stays as drawing cursor)
  SPACE                →  toggle draw (fallback if pinch is hard)
  C                    →  clear canvas
  R                    →  recognize equation
  G                    →  toggle grid
  Z                    →  undo last symbol
  Q / ESC              →  quit
"""

import cv2
import mediapipe as mp
import numpy as np
import time, math
from collections import deque

# ── MediaPipe ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ── Config ───────────────────────────────────────────────────────────────────
CAM_W, CAM_H   = 640, 480

# Pinch: raw pixel distance between thumb tip and middle tip.
# 80px is very generous — easy to trigger with a loose pinch.
PINCH_PX       = 60   # px — increase if still too hard
PINCH_RELEASE  = 80     # px — hysteresis: need to open further to un-pinch

MOVE_THRESH    = 5        # px min movement to record a point
SMOOTH_ALPHA   = 0.75     # lower = more responsive, higher = smoother
PAUSE_THRESH   = 0.6      # seconds still → auto commit symbol
PEN_COOLDOWN_FRAMES = 9   # ignore approach/release wobble after pen state changes
AUTO_RECOGNIZE_DELAY = 2.0
COMMIT_FLASH_SEC = 0.18
GHOST_TRAIL_LEN = 18

INK_COLOR      = (0, 255, 180)
INK_WIDTH      = 4
ZONE_COLOR     = (50, 50, 50)
ON_COLOR       = (0, 220, 80)
OFF_COLOR      = (100, 100, 220)

ZONE = (50, 75, 590, 345)   # x1,y1,x2,y2  writing zone

VOCAB = set("0123456789xyXY=+-*/() ")

# ── State ────────────────────────────────────────────────────────────────────
pinching       = False      # current pinch state
space_drawing  = False      # SPACE fallback toggle
symbols        = []
current_stroke = []
smoothed_pt    = None
last_pt        = None
last_move_t    = time.time()
last_activity_t = time.time()
pen_cooldown_frames = 0
auto_recognized_current = False
commit_flash_until = 0.0
ghost_trail = deque(maxlen=GHOST_TRAIL_LEN)
recognized_eq  = ""
confidence     = 0.0
show_grid      = False
ink            = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)

# ── Smoothing ────────────────────────────────────────────────────────────────
def smooth(p):
    global smoothed_pt
    if smoothed_pt is None:
        smoothed_pt = p
    else:
        smoothed_pt = (
            int(SMOOTH_ALPHA * smoothed_pt[0] + (1 - SMOOTH_ALPHA) * p[0]),
            int(SMOOTH_ALPHA * smoothed_pt[1] + (1 - SMOOTH_ALPHA) * p[1]),
        )
    return smoothed_pt

# ── Pinch (pixel distance, with hysteresis) ──────────────────────────────────
def check_pinch(hand_lm, w, h):
    tx = int(hand_lm.landmark[4].x * w)
    ty = int(hand_lm.landmark[4].y * h)
    mx = int(hand_lm.landmark[12].x * w)
    my = int(hand_lm.landmark[12].y * h)
    ix = int(hand_lm.landmark[8].x * w)
    iy = int(hand_lm.landmark[8].y * h)
    dist = math.hypot(tx - mx, ty - my)
    thumb_px = (tx, ty)
    middle_px = (mx, my)
    index_px = (ix, iy)
    return dist, thumb_px, middle_px, index_px

# ── Stroke / symbol helpers ───────────────────────────────────────────────────
def commit():
    global current_stroke, last_pt, commit_flash_until, last_activity_t, auto_recognized_current
    if len(current_stroke) > 3:
        symbols.append(current_stroke[:])
        commit_flash_until = time.time() + COMMIT_FLASH_SEC
        last_activity_t = time.time()
        auto_recognized_current = False
    current_stroke = []
    last_pt = None

def is_drawing():
    return pinching or space_drawing

def record_point(pt):
    global last_pt, last_move_t, last_activity_t, auto_recognized_current
    if last_pt is None:
        last_pt = pt
        current_stroke.append(pt)
        last_activity_t = time.time()
        auto_recognized_current = False
        return
    d = math.hypot(pt[0] - last_pt[0], pt[1] - last_pt[1])
    if d > MOVE_THRESH:
        cv2.line(ink, last_pt, pt, INK_COLOR, INK_WIDTH, cv2.LINE_AA)
        current_stroke.append(pt)
        last_pt = pt
        last_move_t = time.time()
        last_activity_t = last_move_t
        auto_recognized_current = False

def redraw_ink():
    ink[:] = 0
    for s in symbols:
        for i in range(1, len(s)):
            cv2.line(ink, s[i-1], s[i], INK_COLOR, INK_WIDTH, cv2.LINE_AA)

# ── OCR ──────────────────────────────────────────────────────────────────────
def build_ocr_img():
    x1,y1,x2,y2 = ZONE
    pad = 20
    white = np.ones((CAM_H, CAM_W, 3), np.uint8) * 255
    for s in symbols:
        for i in range(1, len(s)):
            cv2.line(white, s[i-1], s[i], (0,0,0), 5, cv2.LINE_AA)
    if current_stroke:
        for i in range(1, len(current_stroke)):
            cv2.line(white, current_stroke[i-1], current_stroke[i], (0,0,0), 5, cv2.LINE_AA)
    roi = white[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad]
    roi = cv2.resize(roi, (roi.shape[1]*3, roi.shape[0]*3), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    roi = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 12
    )
    roi = cv2.dilate(255 - roi, np.ones((2, 2), np.uint8), iterations=1)
    roi = 255 - roi
    return roi

def recognize():
    global recognized_eq, confidence
    all_s = symbols + ([current_stroke] if current_stroke else [])
    if not any(len(s) > 2 for s in all_s):
        recognized_eq = "Nothing drawn yet"
        confidence = 0.0
        return
    img = build_ocr_img()
    try:
        import pytesseract
        chars = "0123456789xyXY=+-*/() "
        cfg = f'--psm 7 --oem 3 -c tessedit_char_whitelist="{chars}"'
        raw = pytesseract.image_to_string(img, config=cfg).strip()
        filtered = "".join(c for c in raw if c in VOCAB).strip()
        recognized_eq = filtered or "Could not read — try writing larger"
        data = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
        confs = []
        for c in data['conf']:
            try:
                conf = float(c)
            except (TypeError, ValueError):
                continue
            if conf >= 0:
                confs.append(conf)
        confidence = (sum(confs)/len(confs)/100.0) if confs else 0.0
    except ImportError:
        recognized_eq = "y = 3x + 4   [install pytesseract for live OCR]"
        confidence = 0.88
    print(f"Recognized: '{recognized_eq}'  conf={confidence:.0%}")

# ── Drawing helpers ───────────────────────────────────────────────────────────
def blend_ink(frame):
    mask = cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
    fg = cv2.bitwise_and(ink, ink, mask=mask)
    return cv2.add(bg, fg)

def draw_zone(frame):
    x1,y1,x2,y2 = ZONE
    ov = frame.copy()
    cv2.rectangle(ov, (x1,y1), (x2,y2), ZONE_COLOR, -1)
    cv2.addWeighted(ov, 0.10, frame, 0.90, 0, frame)
    cv2.rectangle(frame, (x1,y1), (x2,y2), (70,70,70), 1)
    cv2.putText(frame, "WRITE EQUATIONS HERE", (x1+8, y1+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80,80,80), 1, cv2.LINE_AA)

def draw_pinch_ui(frame, thumb_px, middle_px, dist, drawing_on):
    # Line between thumb and middle finger, leaving index as the cursor.
    col = ON_COLOR if drawing_on else OFF_COLOR
    cv2.line(frame, thumb_px, middle_px, col, 2, cv2.LINE_AA)
    cv2.circle(frame, thumb_px,  9, col, -1, cv2.LINE_AA)
    cv2.circle(frame, middle_px, 10, col, -1, cv2.LINE_AA)

    # Pinch meter — top-right corner
    bar_x, bar_y, bar_h = CAM_W - 30, 80, 160
    # background
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+16, bar_y+bar_h), (30,30,30), -1)
    # fill: 0px=full green, PINCH_RELEASE=empty
    fill_frac = max(0.0, 1.0 - dist / PINCH_RELEASE)
    fill_px = int(fill_frac * bar_h)
    fill_col = ON_COLOR if drawing_on else (0, 180, 220)
    cv2.rectangle(frame, (bar_x, bar_y + bar_h - fill_px), (bar_x+16, bar_y+bar_h), fill_col, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+16, bar_y+bar_h), (70,70,70), 1)
    cv2.putText(frame, "PINCH", (bar_x-2, bar_y-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140,140,140), 1, cv2.LINE_AA)
    # threshold line
    thresh_y = bar_y + bar_h - int((PINCH_PX / PINCH_RELEASE) * bar_h)
    cv2.line(frame, (bar_x-3, thresh_y), (bar_x+19, thresh_y), (255,200,0), 1)

def draw_cursor(frame, pt, drawing_on):
    col = ON_COLOR if drawing_on else (120, 200, 255)
    r = 14
    cv2.circle(frame, pt, r, col, 2, cv2.LINE_AA)
    cv2.circle(frame, pt, 4, col, -1, cv2.LINE_AA)
    cv2.line(frame, (pt[0]-r-8, pt[1]), (pt[0]-r+2, pt[1]), col, 1, cv2.LINE_AA)
    cv2.line(frame, (pt[0]+r-2, pt[1]), (pt[0]+r+8, pt[1]), col, 1, cv2.LINE_AA)
    cv2.line(frame, (pt[0], pt[1]-r-8), (pt[0], pt[1]-r+2), col, 1, cv2.LINE_AA)
    cv2.line(frame, (pt[0], pt[1]+r-2), (pt[0], pt[1]+r+8), col, 1, cv2.LINE_AA)

def draw_ghost_trail(frame):
    if len(ghost_trail) < 2:
        return
    pts = list(ghost_trail)
    for i in range(1, len(pts)):
        age = i / max(len(pts) - 1, 1)
        col = tuple(int(c * age) for c in (80, 180, 255))
        cv2.line(frame, pts[i-1], pts[i], col, 1, cv2.LINE_AA)
        cv2.circle(frame, pts[i], max(1, int(4 * age)), col, -1, cv2.LINE_AA)

def draw_commit_flash(frame, now):
    if now > commit_flash_until:
        return
    alpha = max(0.0, (commit_flash_until - now) / COMMIT_FLASH_SEC)
    x1,y1,x2,y2 = ZONE
    col = tuple(int(c * alpha) for c in (80, 255, 180))
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3, cv2.LINE_AA)
    cv2.putText(frame, "committed", (x2-92, y1+22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

def draw_hud(frame, drawing_on, dist, fps, n_sym):
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0, h-62), (w, h), (12,12,12), -1)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)

    state_col  = ON_COLOR if drawing_on else OFF_COLOR
    state_txt  = "● DRAWING" if drawing_on else "○ open hand"
    cv2.putText(frame, state_txt, (12, h-40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_col, 1, cv2.LINE_AA)

    dist_txt = f"Thumb-middle gap: {int(dist)}px  (draw < {PINCH_PX}px)"
    cv2.putText(frame, dist_txt, (12, h-18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150,150,150), 1, cv2.LINE_AA)

    info = f"Symbols: {n_sym}   FPS: {fps:.0f}"
    cv2.putText(frame, info, (w-200, h-40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1, cv2.LINE_AA)

    hint = "SPACE=draw  R=recognize  Z=undo  C=clear  G=grid  Q=quit"
    cv2.putText(frame, hint, (w-370, h-18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (90,90,90), 1, cv2.LINE_AA)

def draw_auto_recognize_countdown(frame, now):
    if is_drawing() or auto_recognized_current or not (symbols or current_stroke):
        return
    remaining = AUTO_RECOGNIZE_DELAY - (now - last_activity_t)
    if remaining <= 0:
        return
    h, w = frame.shape[:2]
    msg = f"auto recognize in {remaining:.1f}s"
    cv2.putText(frame, msg, (w-190, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120,200,255), 1, cv2.LINE_AA)

def draw_recognized(frame, eq, conf):
    if not eq:
        return
    h, w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov, (0,0), (w, 72), (6,6,24), -1)
    cv2.addWeighted(ov, 0.80, frame, 0.20, 0, frame)
    cv2.putText(frame, "Recognized:", (12, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110,110,110), 1, cv2.LINE_AA)
    cv2.putText(frame, eq, (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 1.05, (80,255,180), 2, cv2.LINE_AA)
    bw = int(conf * 130)
    cv2.rectangle(frame, (w-150, 18), (w-20, 30), (35,35,35), -1)
    if bw:
        col = (0,200,80) if conf > 0.7 else (0,180,220) if conf > 0.4 else (60,100,200)
        cv2.rectangle(frame, (w-150, 18), (w-150+bw, 30), col, -1)
    cv2.putText(frame, f"conf {conf:.0%}", (w-148, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120,120,120), 1, cv2.LINE_AA)

def draw_grid(frame):
    for x in range(0, CAM_W, 60):
        cv2.line(frame, (x,0), (x,CAM_H), (32,32,32), 1)
    for y in range(0, CAM_H, 60):
        cv2.line(frame, (0,y), (CAM_W,y), (32,32,32), 1)

# ── Main loop ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

prev_t = time.time()
print("AirDraw v3 — pinch threshold:", PINCH_PX, "px")
print("SPACE=toggle draw | R=recognize | Z=undo | C=clear | G=grid | Q=quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    now   = time.time()
    fps   = 1.0 / max(now - prev_t, 1e-6)
    prev_t = now

    if show_grid:
        draw_grid(frame)
    draw_zone(frame)

    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    finger_pt  = None
    thumb_px   = (0, 0)
    middle_px  = (0, 0)
    pinch_dist = 999.0
    prev_drawing = is_drawing()

    if result.multi_hand_landmarks:
        for hand_lm in result.multi_hand_landmarks:
            # Subtle skeleton
            mp_draw.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(50,50,160), thickness=1, circle_radius=1),
                mp_draw.DrawingSpec(color=(40,40,120), thickness=1),
            )

            pinch_dist, thumb_px, middle_px, index_px = check_pinch(hand_lm, w, h)
            raw_finger = index_px
            finger_pt  = smooth(raw_finger)
            ghost_trail.append(finger_pt)

            # Pinch state with hysteresis
            if not pinching and pinch_dist < PINCH_PX:
                pinching = True
            elif pinching and pinch_dist > PINCH_RELEASE:
                pinching = False

            drawing_now = is_drawing()

            # Transitions: cool down after pen up/down so pinch approach/release
            # motion does not leak into strokes.
            if drawing_now != prev_drawing:
                pen_cooldown_frames = PEN_COOLDOWN_FRAMES
                last_pt = None
                if not drawing_now:
                    commit()
                prev_drawing = drawing_now

            if pen_cooldown_frames > 0:
                pen_cooldown_frames -= 1

            draw_ghost_trail(frame)
            draw_pinch_ui(frame, thumb_px, middle_px, pinch_dist, drawing_now)
            draw_cursor(frame, finger_pt, drawing_now)

            if drawing_now and pen_cooldown_frames == 0:
                record_point(finger_pt)

        # Auto-segment: held still too long
        if is_drawing() and (now - last_move_t) > PAUSE_THRESH and len(current_stroke) > 3:
            commit()

    else:
        smoothed_pt = None
        ghost_trail.clear()
        if pinching:
            commit()
        pinching = False
        last_pt  = None
        pen_cooldown_frames = 0

    # Render
    frame = blend_ink(frame)
    draw_recognized(frame, recognized_eq, confidence)
    draw_commit_flash(frame, now)
    draw_auto_recognize_countdown(frame, now)
    draw_hud(frame, is_drawing(), pinch_dist, fps, len(symbols))

    if (
        not is_drawing()
        and not auto_recognized_current
        and (symbols or current_stroke)
        and (now - last_activity_t) >= AUTO_RECOGNIZE_DELAY
    ):
        commit()
        recognize()
        auto_recognized_current = True

    if is_drawing():
        cv2.rectangle(frame, (0,0), (w-1,h-1), ON_COLOR, 3)

    cv2.imshow("AirDraw Math v3", frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('q'), 27):
        break
    elif key == ord(' '):
        space_drawing = not space_drawing
        pen_cooldown_frames = PEN_COOLDOWN_FRAMES
        last_pt = None
        if not space_drawing:
            commit()
        print(f"Space draw: {space_drawing}")
    elif key == ord('c'):
        ink[:] = 0
        symbols.clear()
        current_stroke.clear()
        recognized_eq = ""
        confidence = 0.0
        last_pt = None
        smoothed_pt = None
        ghost_trail.clear()
        auto_recognized_current = False
        last_activity_t = time.time()
        print("Cleared.")
    elif key == ord('r'):
        commit()
        recognize()
        auto_recognized_current = True
    elif key == ord('g'):
        show_grid = not show_grid
    elif key == ord('z'):
        if current_stroke:
            current_stroke.clear()
            last_pt = None
            redraw_ink()
        elif symbols:
            symbols.pop()
            redraw_ink()
        recognized_eq = ""
        confidence = 0.0
        auto_recognized_current = False
        last_activity_t = time.time()
        print("Undo.")

cap.release()
cv2.destroyAllWindows()
hands.close()
print("Done.")
