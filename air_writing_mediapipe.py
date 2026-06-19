"""
╔══════════════════════════════════════════════════════════════╗
║     AIR WRITING ON TRANSPARENT SCREEN — VERSION 2           ║
║     Method: MediaPipe Hand Landmark Tracking                 ║
║     Author: Air Writing CV Project                          ║
╚══════════════════════════════════════════════════════════════╝

How it works differently from V1:
  - Uses MediaPipe to detect 21 hand landmarks in real time
  - Tracks the INDEX FINGER TIP (landmark #8) as the drawing point
  - Uses PINCH GESTURE (index + thumb close) to START drawing
  - Raising ALL 5 fingers = ERASE mode (rubber)
  - No pen required — just your bare hand!

Gestures:
  ✌️  Index finger extended + others folded → DRAW MODE
  🤏  Pinch (index + thumb close) → PAUSE / new stroke
  ✋  All fingers open → ERASE circle at current position
  
Controls:
  C       → Clear canvas
  Z       → Undo last stroke
  S       → Save drawing
  1-6     → Change drawing color
  +/-     → Brush size
  Q/ESC   → Quit
"""

import cv2
import numpy as np
import time
import os
import math
from collections import deque
from datetime import datetime

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[ERROR] MediaPipe not installed. Run: pip install mediapipe")
    exit(1)


# ══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════

class Config:
    CAMERA_ID       = 0
    FRAME_WIDTH     = 1280
    FRAME_HEIGHT    = 720
    FPS_TARGET      = 30

    # MediaPipe
    MAX_HANDS               = 1       # Track 1 hand (increase for multi-hand)
    DETECTION_CONFIDENCE    = 0.75
    TRACKING_CONFIDENCE     = 0.75

    # Drawing
    SMOOTHING_ALPHA         = 0.6
    SMOOTHING_WINDOW        = 6
    CANVAS_ALPHA            = 0.80
    DEFAULT_BRUSH_SIZE      = 6
    ERASER_SIZE             = 40

    # Gesture thresholds
    PINCH_THRESHOLD         = 0.07    # Normalized distance (0–1)
    DRAW_THRESHOLD          = 0.06    # Index straight enough to draw
    FIST_THRESHOLD          = 0.12    # All fingers curled = fist (clear?)
    MIN_MOVEMENT            = 5       # pixels

    SAVE_DIR = "air_writing_saves"


# ══════════════════════════════════════════════════════════════
#  MediaPipe Hand Landmark IDs
# ══════════════════════════════════════════════════════════════
# Full landmark map:
#
#   WRIST=0
#   THUMB: 1(CMC) 2(MCP) 3(IP) 4(TIP)
#   INDEX: 5(MCP) 6(PIP) 7(DIP) 8(TIP) ← drawing point
#   MIDDLE:9(MCP)10(PIP)11(DIP)12(TIP)
#   RING: 13(MCP)14(PIP)15(DIP)16(TIP)
#   PINKY:17(MCP)18(PIP)19(DIP)20(TIP)

LM = {
    "WRIST":       0,
    "THUMB_TIP":   4,
    "INDEX_MCP":   5,
    "INDEX_PIP":   6,
    "INDEX_DIP":   7,
    "INDEX_TIP":   8,
    "MIDDLE_MCP":  9,
    "MIDDLE_TIP":  12,
    "RING_TIP":    16,
    "PINKY_TIP":   20,
    "PINKY_MCP":   17,
}


# ══════════════════════════════════════════════════════════════
#  COLOR PALETTE
# ══════════════════════════════════════════════════════════════

COLORS = {
    "1": {"name": "Red",     "bgr": (0,   0,   255)},
    "2": {"name": "Green",   "bgr": (0,   220, 50 )},
    "3": {"name": "Blue",    "bgr": (255, 100, 0  )},
    "4": {"name": "Yellow",  "bgr": (0,   255, 255)},
    "5": {"name": "White",   "bgr": (255, 255, 255)},
    "6": {"name": "Magenta", "bgr": (255, 0,   200)},
}
COLOR_KEYS = list(COLORS.keys())


# ══════════════════════════════════════════════════════════════
#  GESTURE RECOGNIZER
# ══════════════════════════════════════════════════════════════

class GestureRecognizer:
    """
    Analyzes MediaPipe landmarks and classifies the hand gesture.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @staticmethod
    def _landmark_dist(lms, a_id, b_id, img_w, img_h):
        a = lms.landmark[a_id]
        b = lms.landmark[b_id]
        return math.hypot((a.x - b.x), (a.y - b.y))   # normalized 0–1

    @staticmethod
    def _finger_extended(lms, tip_id, pip_id):
        """Returns True if finger tip is higher (less y) than PIP joint."""
        return lms.landmark[tip_id].y < lms.landmark[pip_id].y

    def recognize(self, hand_landmarks, img_w, img_h):
        """
        Returns:
            mode  : "draw" | "pinch" | "erase" | "idle"
            tip   : (x, y) pixel coordinate of index tip
        """
        lms = hand_landmarks

        # Pixel coords of index tip
        idx_tip = lms.landmark[LM["INDEX_TIP"]]
        tip_px  = (int(idx_tip.x * img_w), int(idx_tip.y * img_h))

        # ── Finger extension checks ──
        index_up  = self._finger_extended(lms, LM["INDEX_TIP"],  LM["INDEX_PIP"])
        middle_up = self._finger_extended(lms, LM["MIDDLE_TIP"], 10)
        ring_up   = self._finger_extended(lms, LM["RING_TIP"],   14)
        pinky_up  = self._finger_extended(lms, LM["PINKY_TIP"],  18)

        # ── Pinch distance ──
        pinch_dist = self._landmark_dist(lms, LM["INDEX_TIP"], LM["THUMB_TIP"], img_w, img_h)

        # ── Gesture classification ──

        # All fingers up → erase mode
        if index_up and middle_up and ring_up and pinky_up:
            return "erase", tip_px

        # Pinch → pause / end stroke
        if pinch_dist < self.cfg.PINCH_THRESHOLD:
            return "pinch", tip_px

        # Only index extended → draw
        if index_up and not middle_up and not ring_up and not pinky_up:
            return "draw", tip_px

        return "idle", tip_px


# ══════════════════════════════════════════════════════════════
#  POINT SMOOTHER
# ══════════════════════════════════════════════════════════════

class PointSmoother:
    def __init__(self, alpha=0.6, window=6):
        self.alpha   = alpha
        self.window  = window
        self.history = deque(maxlen=window)
        self.prev    = None

    def smooth(self, x, y):
        self.history.append((x, y))
        ax = int(np.mean([p[0] for p in self.history]))
        ay = int(np.mean([p[1] for p in self.history]))
        if self.prev is None:
            self.prev = (ax, ay)
        else:
            self.prev = (
                int(self.alpha * self.prev[0] + (1 - self.alpha) * ax),
                int(self.alpha * self.prev[1] + (1 - self.alpha) * ay),
            )
        return self.prev

    def reset(self):
        self.history.clear()
        self.prev = None


# ══════════════════════════════════════════════════════════════
#  STROKE & CANVAS (same logic as V1)
# ══════════════════════════════════════════════════════════════

class Stroke:
    def __init__(self, color, brush_size):
        self.points     = []
        self.color      = color
        self.brush_size = brush_size

    def add_point(self, pt):
        self.points.append(pt)

    def is_drawable(self):
        return len(self.points) >= 2


class CanvasManager:
    def __init__(self, w, h, alpha=0.80, eraser_size=40):
        self.w, self.h     = w, h
        self.alpha         = alpha
        self.eraser_size   = eraser_size
        self.strokes       = []
        self._canvas       = np.zeros((h, w, 3), dtype=np.uint8)
        self._dirty        = False

    def start_stroke(self, color, brush):
        s = Stroke(color, brush)
        return s

    def commit_stroke(self, stroke):
        if stroke and stroke.is_drawable():
            self.strokes.append(stroke)
            self._dirty = True

    def draw_segment(self, p1, p2, color, size):
        cv2.line(self._canvas, p1, p2, color, size, cv2.LINE_AA)

    def erase_at(self, pt):
        cv2.circle(self._canvas, pt, self.eraser_size, (0, 0, 0), -1)
        # Also remove strokes that overlap (simple bbox check)
        self._dirty = True

    def undo(self):
        if self.strokes:
            self.strokes.pop()
            self._redraw()

    def clear(self):
        self.strokes.clear()
        self._canvas[:] = 0
        self._dirty = False

    def _redraw(self):
        self._canvas[:] = 0
        for s in self.strokes:
            pts = s.points
            for i in range(1, len(pts)):
                cv2.line(self._canvas, pts[i-1], pts[i], s.color, s.brush_size, cv2.LINE_AA)

    def blend_onto(self, frame):
        mask = cv2.cvtColor(self._canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg   = cv2.bitwise_and(frame, frame, mask=mask_inv)
        fg_f = cv2.bitwise_and(frame, frame, mask=mask)
        fg_d = cv2.bitwise_and(self._canvas, self._canvas, mask=mask)
        blended = cv2.addWeighted(fg_f, 1 - self.alpha, fg_d, self.alpha, 0)
        return cv2.add(bg, blended)

    def save(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"air_writing_mp_{ts}.png")
        cv2.imwrite(path, self._canvas)
        return path


# ══════════════════════════════════════════════════════════════
#  HUD OVERLAY
# ══════════════════════════════════════════════════════════════

class HUD:
    FONT  = cv2.FONT_HERSHEY_SIMPLEX
    FSMAL = 0.50
    FMED  = 0.60
    T     = 1

    GESTURE_COLORS = {
        "draw":  (0, 255, 100),
        "erase": (0, 100, 255),
        "pinch": (0, 200, 255),
        "idle":  (150, 150, 150),
    }

    @staticmethod
    def draw(frame, color_name, color_bgr, brush_size, fps, gesture, tip, status=""):
        h, w = frame.shape[:2]
        font = HUD.FONT

        # Panel
        cv2.rectangle(frame, (0, 0), (290, 130), (15, 15, 15), -1)
        cv2.rectangle(frame, (0, 0), (290, 130), (50, 50, 50), 1)

        # Color swatch
        cv2.rectangle(frame, (10, 10), (38, 38), color_bgr, -1)
        cv2.rectangle(frame, (10, 10), (38, 38), (200, 200, 200), 1)
        cv2.putText(frame, f"Color: {color_name}", (48, 28), font, HUD.FMED, (220,220,220), HUD.T)
        cv2.putText(frame, f"Brush: {brush_size}px  [+/-]",  (10, 55), font, HUD.FSMAL, (180,180,180), HUD.T)
        cv2.putText(frame, f"FPS: {fps:.1f}",                (10, 76), font, HUD.FSMAL, (80, 210, 80), HUD.T)

        # Gesture status
        g_col = HUD.GESTURE_COLORS.get(gesture, (150,150,150))
        cv2.putText(frame, f"Gesture: {gesture.upper()}", (10, 98), font, HUD.FMED, g_col, HUD.T)

        # Gesture guide
        guide = "Draw: index up | Erase: all fingers | Pinch: pause"
        cv2.putText(frame, guide, (10, 120), font, 0.40, (120,120,120), HUD.T)

        # Bottom controls
        cv2.putText(frame, "[C] Clear  [Z] Undo  [S] Save  [1-6] Color  [Q] Quit",
                    (10, h - 10), font, 0.44, (140,140,140), HUD.T)

        # Tip indicator
        if tip:
            tip_col = (0, 0, 0) if gesture == "erase" else color_bgr
            cv2.circle(frame, tip, 12, tip_col, 2)
            cv2.circle(frame, tip, 4, tip_col, -1)
            if gesture == "erase":
                cv2.circle(frame, tip, 40, (0, 80, 180), 2)
                cv2.putText(frame, "ERASE", (tip[0]+15, tip[1]-10), font, 0.5, (0,100,255), HUD.T)
            elif gesture == "draw":
                cv2.putText(frame, "DRAW", (tip[0]+15, tip[1]-10), font, 0.5, color_bgr, HUD.T)

        # Status
        if status:
            tw = cv2.getTextSize(status, font, 0.65, 2)[0][0]
            cv2.putText(frame, status, (w - tw - 15, 35), font, 0.65, (0, 255, 180), 2)


# ══════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════

class AirWritingAppMP:
    def __init__(self):
        self.cfg        = Config()
        self.smoother   = PointSmoother(self.cfg.SMOOTHING_ALPHA, self.cfg.SMOOTHING_WINDOW)
        self.recognizer = GestureRecognizer(self.cfg)
        self.canvas     = None

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_draw  = mp.solutions.drawing_utils
        self.mp_style = mp.solutions.drawing_styles
        self.hands    = self.mp_hands.Hands(
            max_num_hands           = self.cfg.MAX_HANDS,
            min_detection_confidence= self.cfg.DETECTION_CONFIDENCE,
            min_tracking_confidence = self.cfg.TRACKING_CONFIDENCE,
        )

        # State
        self.active_stroke    = None
        self.color_key        = "1"
        self.brush_size       = self.cfg.DEFAULT_BRUSH_SIZE
        self.prev_tip         = None
        self.status_msg       = ""
        self.status_timer     = 0
        self.fps              = 0
        self._fps_t           = time.time()
        self._fps_n           = 0

    def _color(self):
        return COLORS[self.color_key]["bgr"]

    def _color_name(self):
        return COLORS[self.color_key]["name"]

    def _status(self, msg, frames=90):
        self.status_msg   = msg
        self.status_timer = frames

    def _tick(self):
        if self.status_timer > 0:
            self.status_timer -= 1
        else:
            self.status_msg = ""
        self._fps_n += 1
        dt = time.time() - self._fps_t
        if dt >= 0.5:
            self.fps    = self._fps_n / dt
            self._fps_n = 0
            self._fps_t = time.time()

    def _handle_key(self, key):
        if key in (ord('q'), 27):
            return False
        elif key == ord('c'):
            self.canvas.clear()
            self.active_stroke = None
            self._status("Canvas Cleared")
        elif key == ord('z'):
            self.active_stroke = None
            self.canvas.undo()
            self._status("Undo")
        elif key == ord('s'):
            path = self.canvas.save(self.cfg.SAVE_DIR)
            self._status(f"Saved: {os.path.basename(path)}")
        elif key == ord('+') or key == ord('='):
            self.brush_size = min(self.brush_size + 1, 20)
            self._status(f"Brush: {self.brush_size}px")
        elif key == ord('-'):
            self.brush_size = max(self.brush_size - 1, 1)
            self._status(f"Brush: {self.brush_size}px")
        elif key < 256 and chr(key) in COLOR_KEYS:
            self.color_key = chr(key)
            self._status(f"Color: {self._color_name()}")
        return True

    def run(self):
        cap = cv2.VideoCapture(self.cfg.CAMERA_ID)
        if not cap.isOpened():
            print(f"[ERROR] Camera {self.cfg.CAMERA_ID} not found.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.cfg.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS,          self.cfg.FPS_TARGET)

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.canvas = CanvasManager(w, h, self.cfg.CANVAS_ALPHA, self.cfg.ERASER_SIZE)

        print("=" * 55)
        print("   AIR WRITING — MEDIAPIPE HAND TRACKING MODE")
        print("=" * 55)
        print("   ☝️  Index finger up     → DRAW")
        print("   ✋  All fingers open    → ERASE")
        print("   🤏  Pinch index+thumb   → PAUSE stroke")
        print("=" * 55)

        cv2.namedWindow("Air Writing — MediaPipe", cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ── MediaPipe Inference ──────────────────────────────
            rgb.flags.writeable = False
            results = self.hands.process(rgb)
            rgb.flags.writeable = True

            gesture = "idle"
            smooth_tip = None

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]   # First hand

                # Draw skeleton
                self.mp_draw.draw_landmarks(
                    frame, hand_lms, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_style.get_default_hand_landmarks_style(),
                    self.mp_style.get_default_hand_connections_style()
                )

                # Classify gesture + get tip
                gesture, tip = self.recognizer.recognize(hand_lms, w, h)
                sx, sy = self.smoother.smooth(tip[0], tip[1])
                smooth_tip = (sx, sy)

                # ── Act on gesture ───────────────────────────────
                if gesture == "draw":
                    if self.active_stroke is None:
                        self.active_stroke = self.canvas.start_stroke(self._color(), self.brush_size)
                        self.smoother.reset()

                    moved = True
                    if self.prev_tip:
                        d = abs(sx - self.prev_tip[0]) + abs(sy - self.prev_tip[1])
                        moved = d > self.cfg.MIN_MOVEMENT

                    if moved:
                        self.active_stroke.add_point(smooth_tip)
                        if len(self.active_stroke.points) >= 2:
                            self.canvas.draw_segment(
                                self.active_stroke.points[-2],
                                self.active_stroke.points[-1],
                                self._color(), self.brush_size
                            )

                elif gesture == "erase":
                    # Commit any active stroke first
                    if self.active_stroke:
                        self.canvas.commit_stroke(self.active_stroke)
                        self.active_stroke = None
                    self.canvas.erase_at(smooth_tip)

                elif gesture in ("pinch", "idle"):
                    if self.active_stroke:
                        self.canvas.commit_stroke(self.active_stroke)
                        self.active_stroke = None
                    self.smoother.reset()

                self.prev_tip = smooth_tip

            else:
                # No hand detected
                if self.active_stroke:
                    self.canvas.commit_stroke(self.active_stroke)
                    self.active_stroke = None
                self.smoother.reset()
                self.prev_tip = None

            # ── Compose output ───────────────────────────────────
            output = self.canvas.blend_onto(frame)
            self._tick()

            HUD.draw(output, self._color_name(), self._color(),
                     self.brush_size, self.fps, gesture, smooth_tip, self.status_msg)

            cv2.imshow("Air Writing — MediaPipe", output)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                if not self._handle_key(key):
                    break

        cap.release()
        self.hands.close()
        cv2.destroyAllWindows()
        print("[INFO] App closed.")


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = AirWritingAppMP()
    app.run()
