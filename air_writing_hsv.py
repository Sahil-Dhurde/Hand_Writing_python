import cv2
import numpy as np
import time
import os
import threading
from collections import deque
from datetime import datetime


# ╔══════════════════════════════════════════════════════════════╗
# ║      AIR WRITING ON TRANSPARENT SCREEN — TIP DETECTION      ║
# ║      Improved: Detects pen tip using contour extreme point  ║
# ╚══════════════════════════════════════════════════════════════╝

# Controls:
#   C       → Clear canvas
#   Z       → Undo last stroke
#   S       → Save drawing as PNG
#   1-6     → Change drawing color
#   T       → Open HSV tuner window
#   P       → Cycle pen color preset
#   D       → Toggle detection debug overlay
#   +/-     → Increase/decrease brush size
#   Q/ESC   → Quit


# ══════════════════════════════════════════════════════════════
# PEN COLOR PRESETS
# ══════════════════════════════════════════════════════════════

PEN_PRESETS = {
    "Blue": [
        (np.array([90, 80, 40]), np.array([135, 255, 255])),
    ],
    "Red": [
        (np.array([0, 100, 50]), np.array([10, 255, 255])),
        (np.array([165, 100, 50]), np.array([180, 255, 255])),
    ],
    "Green": [
        (np.array([35, 60, 40]), np.array([90, 255, 255])),
    ],
    "Yellow": [
        (np.array([18, 80, 80]), np.array([38, 255, 255])),
    ],
    "Orange": [
        (np.array([8, 100, 80]), np.array([22, 255, 255])),
    ],
}
PRESET_NAMES = list(PEN_PRESETS.keys())


# ══════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════

class Config:
    CAMERA_ID = 0
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    FPS_TARGET = 30

    DEFAULT_PRESET = "Blue"

    MIN_CONTOUR_AREA = 120
    MAX_CONTOUR_AREA = 25000
    MIN_CIRCULARITY = 0.05
    MIN_CONVEXITY = 0.35
    MIN_EXTENT = 0.20

    SMOOTHING_FACTOR = 0.45
    SMOOTHING_WINDOW = 6

    DEFAULT_BRUSH_SIZE = 5
    MAX_BRUSH_SIZE = 20
    MIN_BRUSH_SIZE = 1
    CANVAS_ALPHA = 0.78

    MOVEMENT_THRESHOLD = 4
    PAUSE_FRAMES = 4

    ROI_PAD = 120
    ROI_MISS_LIMIT = 8

    SAVE_DIR = "air_writing_saves"


# ══════════════════════════════════════════════════════════════
# COLOR PALETTE
# ══════════════════════════════════════════════════════════════

COLORS = {
    "1": {"name": "Red",    "bgr": (0, 0, 255)},
    "2": {"name": "Green",  "bgr": (0, 255, 0)},
    "3": {"name": "Blue",   "bgr": (255, 100, 0)},
    "4": {"name": "Yellow", "bgr": (0, 255, 255)},
    "5": {"name": "White",  "bgr": (255, 255, 255)},
    "6": {"name": "Cyan",   "bgr": (255, 255, 0)},
}
COLOR_KEYS = list(COLORS.keys())


# ══════════════════════════════════════════════════════════════
# THREADED CAMERA CAPTURE
# ══════════════════════════════════════════════════════════════

class ThreadedCapture:
    def __init__(self, camera_id, width, height, fps):
        self._cap = cv2.VideoCapture(camera_id)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._stop = threading.Event()

        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            with self._lock:
                self._ok = ok
                self._frame = frame

    def read(self):
        with self._lock:
            return self._ok, (self._frame.copy() if self._frame is not None else None)

    def resolution(self):
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        )

    def is_opened(self):
        return self._cap.isOpened()

    def release(self):
        self._stop.set()
        self._cap.release()


# ══════════════════════════════════════════════════════════════
# STROKE
# ══════════════════════════════════════════════════════════════

class Stroke:
    def __init__(self, color, brush_size):
        self.points = []
        self.color = color
        self.brush_size = brush_size

    def add_point(self, p):
        self.points.append(p)

    def is_drawable(self):
        return len(self.points) >= 2


# ══════════════════════════════════════════════════════════════
# POINT SMOOTHER
# ══════════════════════════════════════════════════════════════

class PointSmoother:
    def __init__(self, alpha=0.45, window=6):
        self.alpha = alpha
        self.window = window
        self.history = deque(maxlen=window)
        self.prev_x = None
        self.prev_y = None

    def smooth(self, x, y):
        self.history.append((x, y))

        avg_x = int(np.mean([p[0] for p in self.history]))
        avg_y = int(np.mean([p[1] for p in self.history]))

        if self.prev_x is None:
            self.prev_x, self.prev_y = avg_x, avg_y
        else:
            self.prev_x = int(self.alpha * self.prev_x + (1 - self.alpha) * avg_x)
            self.prev_y = int(self.alpha * self.prev_y + (1 - self.alpha) * avg_y)

        return self.prev_x, self.prev_y

    def reset(self):
        self.history.clear()
        self.prev_x = None
        self.prev_y = None


# ══════════════════════════════════════════════════════════════
# HSV TUNER
# ══════════════════════════════════════════════════════════════

class HSVTuner:
    WIN = "HSV Tuner (T to close)"

    def __init__(self):
        self.active = False
        self._lower = None
        self._upper = None

    def open(self, lower, upper):
        self.active = True
        self._lower = lower.copy()
        self._upper = upper.copy()
        cv2.namedWindow(self.WIN)
        cv2.createTrackbar("H Low",  self.WIN, int(lower[0]), 180, lambda x: None)
        cv2.createTrackbar("H High", self.WIN, int(upper[0]), 180, lambda x: None)
        cv2.createTrackbar("S Low",  self.WIN, int(lower[1]), 255, lambda x: None)
        cv2.createTrackbar("S High", self.WIN, int(upper[1]), 255, lambda x: None)
        cv2.createTrackbar("V Low",  self.WIN, int(lower[2]), 255, lambda x: None)
        cv2.createTrackbar("V High", self.WIN, int(upper[2]), 255, lambda x: None)

    def read(self):
        if not self.active:
            return self._lower, self._upper
        return (
            np.array([
                cv2.getTrackbarPos("H Low", self.WIN),
                cv2.getTrackbarPos("S Low", self.WIN),
                cv2.getTrackbarPos("V Low", self.WIN)
            ]),
            np.array([
                cv2.getTrackbarPos("H High", self.WIN),
                cv2.getTrackbarPos("S High", self.WIN),
                cv2.getTrackbarPos("V High", self.WIN)
            ]),
        )

    def close(self):
        if self.active:
            cv2.destroyWindow(self.WIN)
            self.active = False

    def is_ready(self):
        return self._lower is not None


# ══════════════════════════════════════════════════════════════
# PEN DETECTOR
# Detects pen blob and returns estimated tip point
# ══════════════════════════════════════════════════════════════

class PenDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        self._roi_cx = None
        self._roi_cy = None
        self._roi_misses = 0
        self._ranges = []

    def set_ranges(self, ranges):
        self._ranges = ranges
        self._roi_cx = None
        self._roi_cy = None
        self._roi_misses = 0

    def detect(self, frame_bgr):
        if not self._ranges:
            h, w = frame_bgr.shape[:2]
            return None, np.zeros((h, w), dtype=np.uint8), None

        h, w = frame_bgr.shape[:2]
        pad = self.cfg.ROI_PAD

        if self._roi_cx is not None and self._roi_misses < self.cfg.ROI_MISS_LIMIT:
            x1 = max(0, self._roi_cx - pad)
            y1 = max(0, self._roi_cy - pad)
            x2 = min(w, self._roi_cx + pad)
            y2 = min(h, self._roi_cy + pad)

            roi = frame_bgr[y1:y2, x1:x2]
            tip_roi, mask_roi, cnt_roi = self._run(roi)

            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = mask_roi

            if tip_roi is not None:
                tip = (tip_roi[0] + x1, tip_roi[1] + y1)
                full_cnt = None
                if cnt_roi is not None:
                    full_cnt = cnt_roi + np.array([[[x1, y1]]], dtype=np.int32)
                self._roi_cx, self._roi_cy = tip
                self._roi_misses = 0
                return tip, full_mask, full_cnt

            self._roi_misses += 1
            return None, full_mask, None

        tip, mask, cnt = self._run(frame_bgr)
        if tip is not None:
            self._roi_cx, self._roi_cy = tip
            self._roi_misses = 0
        else:
            self._roi_cx = None
            self._roi_cy = None
            self._roi_misses = 0
        return tip, mask, cnt

    def _tip_from_contour(self, cnt):
        pts = cnt.reshape(-1, 2)

        leftmost = tuple(pts[pts[:, 0].argmin()])
        rightmost = tuple(pts[pts[:, 0].argmax()])
        topmost = tuple(pts[pts[:, 1].argmin()])
        bottommost = tuple(pts[pts[:, 1].argmax()])

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        center = np.array([cx, cy])

        candidates = [leftmost, rightmost, topmost, bottommost]

        best_tip = None
        best_dist = -1
        for p in candidates:
            d = np.linalg.norm(np.array(p) - center)
            if d > best_dist:
                best_dist = d
                best_tip = p

        return (int(best_tip[0]), int(best_tip[1]))

    def _run(self, frame_bgr):
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in self._ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k_open, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._k_close, iterations=2)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, mask, None

        cfg = self.cfg
        best_area = 0
        best_cnt = None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (cfg.MIN_CONTOUR_AREA <= area <= cfg.MAX_CONTOUR_AREA):
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue

            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < cfg.MIN_CIRCULARITY:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            convexity = area / hull_area if hull_area > 0 else 0
            if convexity < cfg.MIN_CONVEXITY:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            rect_area = w * h
            extent = area / rect_area if rect_area > 0 else 0
            if extent < cfg.MIN_EXTENT:
                continue

            if area > best_area:
                best_area = area
                best_cnt = cnt

        if best_cnt is None:
            return None, mask, None

        tip = self._tip_from_contour(best_cnt)
        return tip, mask, best_cnt


# ══════════════════════════════════════════════════════════════
# CANVAS MANAGER
# ══════════════════════════════════════════════════════════════

class CanvasManager:
    def __init__(self, width, height, alpha=0.75):
        self.width = width
        self.height = height
        self.alpha = alpha
        self.strokes = []
        self._canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self._out = np.zeros((height, width, 3), dtype=np.uint8)
        self._gray = np.zeros((height, width), dtype=np.uint8)
        self._dirty = True

    def add_stroke(self, stroke):
        if stroke.is_drawable():
            self.strokes.append(stroke)
            self._dirty = True

    def undo(self):
        if self.strokes:
            self.strokes.pop()
            self._dirty = True

    def clear(self):
        self.strokes.clear()
        self._canvas[:] = 0
        self._dirty = False

    def _redraw(self):
        self._canvas[:] = 0
        for stroke in self.strokes:
            pts = stroke.points
            for i in range(1, len(pts)):
                cv2.line(
                    self._canvas,
                    pts[i - 1],
                    pts[i],
                    stroke.color,
                    stroke.brush_size,
                    lineType=cv2.LINE_AA
                )
        self._dirty = False

    def draw_active_stroke(self, stroke):
        pts = stroke.points
        if len(pts) >= 2:
            cv2.line(
                self._canvas,
                pts[-2],
                pts[-1],
                stroke.color,
                stroke.brush_size,
                lineType=cv2.LINE_AA
            )

    def blend_onto(self, frame):
        if self._dirty:
            self._redraw()
        canvas = self._canvas
        cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY, dst=self._gray)
        _, mask = cv2.threshold(self._gray, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        frame_roi = cv2.bitwise_and(frame, frame, mask=mask)
        canvas_roi = cv2.bitwise_and(canvas, canvas, mask=mask)
        blended = cv2.addWeighted(frame_roi, 1 - self.alpha, canvas_roi, self.alpha, 0)
        cv2.add(bg, blended, dst=self._out)
        return self._out

    def save(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"air_writing_{ts}.png")
        if self._dirty:
            self._redraw()
        cv2.imwrite(path, self._canvas)
        return path


# ══════════════════════════════════════════════════════════════
# HUD
# ══════════════════════════════════════════════════════════════

class HUD:
    F = cv2.FONT_HERSHEY_SIMPLEX
    FS = 0.52
    TH = 1

    @staticmethod
    def draw(frame, color_name, color_bgr, brush_size, fps,
             tuner_active, preset_name, debug_on, tip, status_msg=""):
        h, w = frame.shape[:2]
        F, FS, TH = HUD.F, HUD.FS, HUD.TH

        cv2.rectangle(frame, (0, 0), (330, 130), (20, 20, 20), -1)
        cv2.rectangle(frame, (0, 0), (330, 130), (60, 60, 60), 1)

        cv2.rectangle(frame, (10, 10), (35, 35), color_bgr, -1)
        cv2.rectangle(frame, (10, 10), (35, 35), (200, 200, 200), 1)

        cv2.putText(frame, f"Ink: {color_name} (1-6)", (42, 26), F, FS, (220, 220, 220), TH)
        cv2.putText(frame, f"Brush: {brush_size}px (+/-)", (10, 48), F, FS, (180, 180, 180), TH)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 68), F, FS, (100, 220, 100), TH)
        cv2.putText(frame, f"Pen preset: {preset_name} (P)", (10, 88), F, FS, (255, 200, 80), TH)
        cv2.putText(frame, f"HSV Tuner: {'ON' if tuner_active else 'OFF'} (T)", (10, 108), F, FS, (100, 180, 255), TH)
        cv2.putText(frame, f"Debug: {'ON' if debug_on else 'OFF'} (D)", (180, 108), F, FS, (180, 255, 180), TH)

        cv2.putText(frame, "[C]Clear [Z]Undo [S]Save [Q]Quit",
                    (10, h - 12), F, 0.45, (160, 160, 160), TH)

        if tip:
            cv2.circle(frame, tip, 12, color_bgr, 2)
            cv2.circle(frame, tip, 3, color_bgr, -1)
            cv2.putText(frame, "TIP", (tip[0] + 14, tip[1] - 12), F, 0.45, color_bgr, TH)

        if status_msg:
            tw = cv2.getTextSize(status_msg, F, 0.65, 2)[0][0]
            cv2.putText(frame, status_msg, (w - tw - 15, 35), F, 0.65, (0, 255, 180), 2)


# ══════════════════════════════════════════════════════════════
# DEBUG OVERLAY
# ══════════════════════════════════════════════════════════════

def draw_debug(frame, mask, tip, contour=None):
    tint = frame.copy()
    tint_layer = np.zeros_like(frame)
    tint_layer[:, :, 1] = mask
    cv2.addWeighted(frame, 0.6, tint_layer, 0.4, 0, dst=tint)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(tint, contours, -1, (0, 255, 0), 1)

    if contour is not None:
        cv2.drawContours(tint, [contour], -1, (0, 255, 255), 2)

    if tip:
        cx, cy = tip
        cv2.line(tint, (cx - 20, cy), (cx + 20, cy), (0, 255, 0), 1)
        cv2.line(tint, (cx, cy - 20), (cx, cy + 20), (0, 255, 0), 1)
        cv2.circle(tint, tip, 15, (0, 255, 0), 1)

    cv2.putText(
        tint,
        "DEBUG MODE (D to toggle)",
        (10, frame.shape[0] - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )
    return tint


# ══════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════

class AirWritingApp:
    def __init__(self):
        self.cfg = Config()
        self.detector = PenDetector(self.cfg)
        self.smoother = PointSmoother(self.cfg.SMOOTHING_FACTOR, self.cfg.SMOOTHING_WINDOW)
        self.tuner = HSVTuner()
        self.canvas = None

        self.active_stroke = None
        self.pause_counter = 0
        self.current_color_key = "1"
        self.brush_size = self.cfg.DEFAULT_BRUSH_SIZE
        self.prev_tip = None
        self.status_msg = ""
        self.status_timer = 0
        self.debug_mode = False

        self._preset_idx = PRESET_NAMES.index(self.cfg.DEFAULT_PRESET)
        self._apply_preset()

        self._fps_times = deque(maxlen=30)
        self.fps = 0.0

    def _apply_preset(self):
        name = PRESET_NAMES[self._preset_idx]
        ranges = PEN_PRESETS[name]
        self.detector.set_ranges(ranges)

        lower, upper = ranges[0]
        self.tuner._lower = lower.copy()
        self.tuner._upper = upper.copy()

        if self.tuner.active:
            self.tuner.close()
            self.tuner.open(lower, upper)

    def _cycle_preset(self):
        self._preset_idx = (self._preset_idx + 1) % len(PRESET_NAMES)
        self._apply_preset()
        self._set_status(f"Pen preset: {PRESET_NAMES[self._preset_idx]}")

    def _preset_name(self):
        return PRESET_NAMES[self._preset_idx]

    def _current_color(self):
        return COLORS[self.current_color_key]["bgr"]

    def _current_color_name(self):
        return COLORS[self.current_color_key]["name"]

    def _set_status(self, msg, dur=90):
        self.status_msg = msg
        self.status_timer = dur

    def _tick_status(self):
        if self.status_timer > 0:
            self.status_timer -= 1
        else:
            self.status_msg = ""

    def _update_fps(self):
        now = time.perf_counter()
        self._fps_times.append(now)
        if len(self._fps_times) >= 2:
            self.fps = (len(self._fps_times) - 1) / (self._fps_times[-1] - self._fps_times[0])

    def _start_stroke(self):
        self.active_stroke = Stroke(self._current_color(), self.brush_size)
        self.smoother.reset()

    def _end_stroke(self):
        if self.active_stroke and self.active_stroke.is_drawable():
            self.canvas.add_stroke(self.active_stroke)
        self.active_stroke = None
        self.prev_tip = None

    def _handle_key(self, key):
        if key in (ord('q'), 27):
            return False

        elif key == ord('c'):
            self.canvas.clear()
            self._end_stroke()
            self._set_status("Canvas Cleared")

        elif key == ord('z'):
            self._end_stroke()
            self.canvas.undo()
            self._set_status("Undo")

        elif key == ord('s'):
            path = self.canvas.save(self.cfg.SAVE_DIR)
            self._set_status(f"Saved: {os.path.basename(path)}")

        elif key == ord('t'):
            if self.tuner.active:
                self.tuner.close()
                self._set_status("HSV Tuner Closed")
            else:
                lower, upper = (
                    (self.tuner._lower, self.tuner._upper)
                    if self.tuner.is_ready()
                    else PEN_PRESETS[self._preset_name()][0]
                )
                self.tuner.open(lower, upper)
                self._set_status("HSV Tuner Opened")

        elif key == ord('p'):
            self._cycle_preset()

        elif key == ord('d'):
            self.debug_mode = not self.debug_mode
            self._set_status(f"Debug {'ON' if self.debug_mode else 'OFF'}")

        elif key in (ord('+'), ord('=')):
            self.brush_size = min(self.brush_size + 1, self.cfg.MAX_BRUSH_SIZE)
            self._set_status(f"Brush: {self.brush_size}px")

        elif key == ord('-'):
            self.brush_size = max(self.brush_size - 1, self.cfg.MIN_BRUSH_SIZE)
            self._set_status(f"Brush: {self.brush_size}px")

        elif key < 256 and chr(key) in COLOR_KEYS:
            self.current_color_key = chr(key)
            self._set_status(f"Ink color: {self._current_color_name()}")

        return True

    def run(self):
        cap = ThreadedCapture(
            self.cfg.CAMERA_ID,
            self.cfg.FRAME_WIDTH,
            self.cfg.FRAME_HEIGHT,
            self.cfg.FPS_TARGET,
        )

        if not cap.is_opened():
            print(f"[ERROR] Cannot open camera {self.cfg.CAMERA_ID}. Try changing CAMERA_ID in Config.")
            return

        frame = None
        for _ in range(40):
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        else:
            print("[ERROR] Camera produced no frames.")
            cap.release()
            return

        w, h = cap.resolution()
        self.canvas = CanvasManager(w, h, self.cfg.CANVAS_ALPHA)

        print("=" * 60)
        print("   AIR WRITING — PEN TIP DETECTION")
        print("=" * 60)
        print(f"   Camera     : {self.cfg.CAMERA_ID} ({w}x{h})")
        print(f"   Pen preset : {self._preset_name()} (P to cycle)")
        print("   Tip detect : Uses contour extreme point as pen tip")
        print("   HSV tuner  : Press T and adjust sliders")
        print("   Debug mode : Press D")
        print("=" * 60)

        cv2.namedWindow("Air Writing Tip Detection", cv2.WINDOW_NORMAL)

        mh, mw = 90, 160
        mask_thumb = np.zeros((mh, mw), dtype=np.uint8)
        smooth_tip = None
        best_contour = None

        if self.tuner.active and self.tuner.is_ready():
            lower, upper = self.tuner.read()
            self.detector.set_ranges([(lower, upper)])

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            cv2.flip(frame, 1, dst=frame)

            if self.tuner.active:
                lower, upper = self.tuner.read()
                self.detector.set_ranges([(lower, upper)])

            tip, mask, best_contour = self.detector.detect(frame)

            if tip:
                sx, sy = self.smoother.smooth(tip[0], tip[1])
                smooth_tip = (sx, sy)

                moved = True
                if self.prev_tip:
                    moved = (
                        abs(sx - self.prev_tip[0]) + abs(sy - self.prev_tip[1])
                    ) > self.cfg.MOVEMENT_THRESHOLD

                if moved:
                    self.pause_counter = 0
                    if self.active_stroke is None:
                        self._start_stroke()
                    self.active_stroke.add_point(smooth_tip)
                    self.canvas.draw_active_stroke(self.active_stroke)
                else:
                    self.pause_counter += 1
                    if self.pause_counter >= self.cfg.PAUSE_FRAMES:
                        self._end_stroke()

                self.prev_tip = smooth_tip
            else:
                self._end_stroke()
                self.smoother.reset()
                smooth_tip = None

            output = self.canvas.blend_onto(frame)

            if self.debug_mode:
                output = draw_debug(output, mask, smooth_tip, best_contour)

            cv2.resize(mask, (mw, mh), dst=mask_thumb)
            mask_bgr = cv2.cvtColor(mask_thumb, cv2.COLOR_GRAY2BGR)
            ox = output.shape[1] - mw - 10
            output[10:10 + mh, ox:ox + mw] = mask_bgr
            cv2.rectangle(output, (ox, 10), (ox + mw, 10 + mh), (80, 80, 80), 1)
            cv2.putText(output, "HSV mask", (ox, 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

            self._update_fps()
            self._tick_status()

            HUD.draw(
                output,
                self._current_color_name(),
                self._current_color(),
                self.brush_size,
                self.fps,
                self.tuner.active,
                self._preset_name(),
                self.debug_mode,
                smooth_tip,
                self.status_msg,
            )

            cv2.imshow("Air Writing Tip Detection", output)

            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                if not self._handle_key(key):
                    break

        cap.release()
        self.tuner.close()
        cv2.destroyAllWindows()
        print("[INFO] Closed.")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = AirWritingApp()
    app.run()