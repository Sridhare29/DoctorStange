"""
Magic Circle Hand Tracker  -  Doctor Strange style
---------------------------------------------------
Tracks up to 4 hands with the webcam and conjures a glowing, multi-layer
magic circle on each one: rings spin in opposite directions, the circle
"opens" with a spin-up when a hand appears, and sparks fly off it.

Everything is generated in code - NO image file needed.

Install (Windows):
          python -m venv .venv
          .venv\\Scripts\\python -m pip install opencv-contrib-python==4.11.0.86 mediapipe==0.10.21 numpy==1.26.4
Run:      .venv\\Scripts\\python magic_circle.py

Keys:     q / ESC = quit     o = palm-open filter on/off
"""

import math
import random
import time

import cv2
import mediapipe as mp
import numpy as np

# ---------------- settings ----------------
CAM_INDEX = 0
MAX_HANDS = 2               # how many hands to track (raise to 4 for several people)
MODEL_COMPLEXITY = 0        # 0 = fast (same as the version that worked), 1 = more accurate
DETECT_CONF = 0.6           # same detection/tracking confidence as the working version
ONLY_WHEN_PALM_OPEN = False # True = circle only when fingers are open (press 'o' to toggle)

COLOR = "orange"            # orange, red, yellow, green, cyan, blue, purple, pink
HUE_SHIFT = {"orange": -5, "red": -10, "yellow": 8, "green": 48,
             "cyan": 75, "blue": 100, "purple": 125, "pink": 150}

SIZE_SCALE = 1.6            # bigger = larger circle relative to your hand
PALM_SHIFT = 0.2            # move circle from palm towards the fingers (0 = palm centre)
SMOOTHING = 0.45            # 0..1, higher = smoother but laggier
BRIGHTNESS = 0.9            # circle brightness
GLOW = 0.35                 # glow strength (0 = off)
SPARKS = True               # flying embers
LAYER_SPEEDS = (35, -55, 90)  # deg/sec: outer rune ring, middle geometry, inner star
APPEAR_SPEED = 4.0          # how fast the circle opens (higher = faster)
FADE_SPEED = 3.0            # how fast it fades when the hand disappears
CIRCLE_RES = 900            # resolution of generated circle (higher = sharper, slower start)

mp_hands = mp.solutions.hands


# ---------------- circle generation ----------------
def shift_bgr(color):
    """Apply the COLOR hue shift to a single BGR colour."""
    px = np.uint8([[color]])
    hsv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)
    hsv[0, 0, 0] = (int(hsv[0, 0, 0]) + HUE_SHIFT.get(COLOR, 0)) % 180
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def build_layers(size):
    """Create 3 separate layers (outer ring, middle geometry, inner star)."""
    ss = 2
    n = size * ss
    c = n // 2
    big_r = int(n * 0.47)
    rng = random.Random(7)
    core, mid, deep = (60, 150, 255), (15, 90, 255), (0, 50, 215)
    t = max(1, int(n / 600))

    def pt(r, a):
        return (int(c + r * math.cos(a)), int(c + r * math.sin(a)))

    def circle(img, rr, col, th):
        cv2.circle(img, (c, c), int(big_r * rr), col, th, cv2.LINE_AA)

    def star(img, sides, k, rr, off, col):
        pts = [pt(big_r * rr, off + 2 * math.pi * i / sides) for i in range(sides)]
        for i in range(sides):
            cv2.line(img, pts[i], pts[(i + k) % sides], col, t, cv2.LINE_AA)

    def poly(img, sides, rr, off, col):
        pts = np.array([pt(big_r * rr, off + 2 * math.pi * i / sides) for i in range(sides)], np.int32)
        cv2.polylines(img, [pts], True, col, t, cv2.LINE_AA)

    # --- layer 1: outer ring with runes and ticks
    ring = np.zeros((n, n, 3), np.uint8)
    for rr, col, th in [(1.00, mid, t * 2), (0.975, core, t), (0.80, mid, t * 2), (0.785, core, t)]:
        circle(ring, rr, col, th)
    for i in range(180):
        a = i * 2 * math.pi / 180
        r1 = big_r * (0.955 if i % 5 else 0.93)
        cv2.line(ring, pt(r1, a), pt(big_r * 0.975, a), mid, t, cv2.LINE_AA)
    glyphs = 96
    for g in range(glyphs):
        a0 = g * 2 * math.pi / glyphs
        a1 = a0 + 2 * math.pi / glyphs * 0.8
        rr = rng.uniform(0.82, 0.93)
        pts = []
        for _ in range(rng.randint(4, 7)):
            rr = min(0.95, max(0.81, rr + rng.uniform(-0.06, 0.06)))
            pts.append(pt(big_r * rr, rng.uniform(a0, a1)))
        cv2.polylines(ring, [np.array(pts, np.int32)], False, core if g % 3 else mid, t, cv2.LINE_AA)
        am = (a0 + a1) / 2
        cv2.line(ring, pt(big_r * 0.815, am), pt(big_r * 0.945, am), mid, 1, cv2.LINE_AA)

    # --- layer 2: middle geometry
    midl = np.zeros((n, n, 3), np.uint8)
    for rr in (0.70, 0.62, 0.50):
        circle(midl, rr, mid, t)
    star(midl, 9, 4, 0.78, 0.0, core)
    star(midl, 7, 3, 0.68, 0.3, mid)
    star(midl, 8, 3, 0.60, 0.1, core)
    star(midl, 12, 5, 0.50, 0.2, mid)
    for sides, rr, off in [(4, 0.72, math.pi / 4), (4, 0.72, 0), (3, 0.66, -math.pi / 2), (3, 0.66, math.pi / 2)]:
        poly(midl, sides, rr, off, deep)

    # --- layer 3: inner star + core
    inner = np.zeros((n, n, 3), np.uint8)
    for rr in (0.40, 0.30, 0.20, 0.10):
        circle(inner, rr, core, t)
    star(inner, 6, 2, 0.42, 0.0, mid)
    star(inner, 5, 2, 0.34, 0.4, core)
    star(inner, 10, 3, 0.26, 0.1, mid)
    cv2.circle(inner, (c, c), int(big_r * 0.04), core, -1, cv2.LINE_AA)

    layers = []
    for img in (ring, midl, inner):
        g1 = cv2.GaussianBlur(img, (0, 0), n / 150)
        g2 = cv2.GaussianBlur(img, (0, 0), n / 60)
        out = cv2.add(img, cv2.convertScaleAbs(g1, alpha=0.55))
        out = cv2.add(out, cv2.convertScaleAbs(g2, alpha=0.35))
        out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)

        shift = HUE_SHIFT.get(COLOR, 0)
        if shift:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int16) + shift) % 180
            out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        if BRIGHTNESS != 1.0:
            out = cv2.convertScaleAbs(out, alpha=BRIGHTNESS)
        layers.append(np.ascontiguousarray(out))
    return layers


def add_layer(canvas, img, center, diameter, angle, gain):
    """Scale + rotate `img` and add it onto `canvas` (black = transparent)."""
    d = int(diameter)
    if d < 20:
        return
    interp = cv2.INTER_AREA if d < img.shape[0] else cv2.INTER_CUBIC
    src = cv2.resize(img, (d, d), interpolation=interp)
    m = cv2.getRotationMatrix2D((d / 2, d / 2), angle, 1.0)
    patch = cv2.warpAffine(src, m, (d, d), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if gain < 0.999:
        patch = cv2.convertScaleAbs(patch, alpha=max(gain, 0))

    h, w = canvas.shape[:2]
    x0 = int(center[0] - d / 2)
    y0 = int(center[1] - d / 2)
    lx0, ly0 = max(x0, 0), max(y0, 0)
    lx1, ly1 = min(x0 + d, w), min(y0 + d, h)
    if lx1 <= lx0 or ly1 <= ly0:
        return
    px0, py0 = lx0 - x0, ly0 - y0
    px1, py1 = px0 + (lx1 - lx0), py0 + (ly1 - ly0)
    canvas[ly0:ly1, lx0:lx1] = cv2.add(canvas[ly0:ly1, lx0:lx1], patch[py0:py1, px0:px1])


# ---------------- hand helpers ----------------
def palm_info(lm, w, h):
    """Palm centre (px) shifted slightly towards the fingers, and a size estimate."""
    ids = (0, 5, 9, 13, 17)
    cx = sum(lm[i].x for i in ids) / len(ids) * w
    cy = sum(lm[i].y for i in ids) / len(ids) * h
    wx, wy = lm[0].x * w, lm[0].y * h
    mx, my = lm[9].x * w, lm[9].y * h
    cx += (mx - wx) * PALM_SHIFT
    cy += (my - wy) * PALM_SHIFT
    length = math.hypot(mx - wx, my - wy)
    width = math.hypot((lm[5].x - lm[17].x) * w, (lm[5].y - lm[17].y) * h)
    return (cx, cy), max(length, width * 1.2)


def is_palm_open(lm):
    """True if at least 3 fingers are extended (tip farther from wrist than middle joint)."""
    def dist(a, b):
        return math.hypot(lm[a].x - lm[b].x, lm[a].y - lm[b].y)

    fingers = [(8, 6), (12, 10), (16, 14), (20, 18)]
    return sum(1 for tip, pip in fingers if dist(tip, 0) > dist(pip, 0)) >= 3


class Track:
    def __init__(self, x, y, r):
        self.x, self.y, self.r = x, y, r
        self.appear = 0.0
        self.angles = [random.uniform(0, 360) for _ in range(3)]
        self.active = True


class Spark:
    __slots__ = ("x", "y", "vx", "vy", "life", "max", "size")

    def __init__(self, x, y, vx, vy, life, size):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.life = self.max = life
        self.size = size


def main():
    layers = build_layers(CIRCLE_RES)
    spark_cols = [shift_bgr((120, 210, 255)), shift_bgr((50, 150, 255))]

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Could not open camera. Try CAM_INDEX = 1.")
        return

    tracks, sparks = [], []
    need_open = ONLY_WHEN_PALM_OPEN
    last = time.time()

    with mp_hands.Hands(
        max_num_hands=MAX_HANDS,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=DETECT_CONF,
        min_tracking_confidence=DETECT_CONF,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not received.")
                break
            frame = cv2.flip(frame, 1)  # mirror view
            h, w = frame.shape[:2]
            now = time.time()
            dt = min(now - last, 0.1)
            last = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            hand_list = result.multi_hand_landmarks or []

            # ---- match detections to tracks
            for tr in tracks:
                tr.active = False
            for hl in hand_list:
                lm = hl.landmark
                if need_open and not is_palm_open(lm):
                    continue
                (cx, cy), size = palm_info(lm, w, h)
                r = size * SIZE_SCALE

                best, bd = None, 1e9
                for tr in tracks:
                    if tr.active:
                        continue
                    d = math.hypot(tr.x - cx, tr.y - cy)
                    if d < bd:
                        best, bd = tr, d
                if best is not None and bd < max(w, h) * 0.35:
                    best.x += (cx - best.x) * (1 - SMOOTHING)
                    best.y += (cy - best.y) * (1 - SMOOTHING)
                    best.r += (r - best.r) * (1 - SMOOTHING)
                    best.active = True
                else:
                    tracks.append(Track(cx, cy, r))

            # ---- animate + draw
            layer = np.zeros_like(frame)
            pulse_t = now * 4
            for tr in tracks[:]:
                if tr.active:
                    tr.appear = min(1.0, tr.appear + dt * APPEAR_SPEED)
                else:
                    tr.appear -= dt * FADE_SPEED
                    if tr.appear <= 0:
                        tracks.remove(tr)
                        continue
                ease = 1 - (1 - tr.appear) ** 3
                spin_boost = 1 + 5 * (1 - ease)
                radius = tr.r * ease * (1 + 0.03 * math.sin(pulse_t + tr.x * 0.01))
                for i in range(3):
                    tr.angles[i] += LAYER_SPEEDS[i] * spin_boost * dt
                    add_layer(layer, layers[i], (tr.x, tr.y), 2 * radius, tr.angles[i], ease)

                if SPARKS and tr.active and tr.appear > 0.5:
                    for _ in range(random.randint(2, 5)):
                        a = random.uniform(0, 2 * math.pi)
                        sr = radius * random.uniform(0.85, 1.0)
                        sp = random.uniform(30, 160)
                        tang = random.uniform(-60, 60)
                        sparks.append(Spark(
                            tr.x + sr * math.cos(a), tr.y + sr * math.sin(a),
                            sp * math.cos(a) - tang * math.sin(a),
                            sp * math.sin(a) + tang * math.cos(a) - 20,
                            random.uniform(0.4, 1.3), random.choice((1, 1, 2, 3))))

            # sparks
            alive = []
            for s in sparks:
                s.life -= dt
                if s.life <= 0:
                    continue
                s.x += s.vx * dt
                s.y += s.vy * dt
                s.vx *= 0.97
                s.vy *= 0.97
                k = s.life / s.max
                col = spark_cols[0] if k > 0.5 else spark_cols[1]
                col = tuple(int(v * min(1.0, k * 1.5)) for v in col)
                cv2.circle(layer, (int(s.x), int(s.y)), s.size, col, -1, cv2.LINE_AA)
                alive.append(s)
            sparks = alive[-800:]

            # ---- composite: additive blend + cheap glow
            out = cv2.add(frame, layer)
            if GLOW > 0:
                small = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
                glow = cv2.GaussianBlur(small, (0, 0), 5)
                glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
                out = cv2.add(out, cv2.convertScaleAbs(glow, alpha=GLOW * 1.5))

            cv2.imshow("Magic Circle", out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("o"):
                need_open = not need_open

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()