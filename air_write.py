import cv2
import numpy as np
from collections import deque

# ─── HSV range for blue Butterflow pen ────────────────────────────────────────
# Covers dark navy, royal blue, and bright blue pen ink/body
LOWER_BLUE1 = np.array([90,  60,  40])   # main blue range
UPPER_BLUE1 = np.array([135, 255, 255])

# ─── Drawing settings ──────────────────────────────────────────────────────────
DRAW_COLOR   = (0, 0, 255)   # Red in BGR
STROKE_WIDTH = 8
MIN_AREA     = 200
MAX_AREA     = 50000
MAX_JUMP     = 120           # increased — allows faster hand movement
SMOOTH_ALPHA = 0.5           # smoothing factor (0=very smooth, 1=raw)

# ─── Smoothing buffer ──────────────────────────────────────────────────────────
point_buffer = deque(maxlen=5)   # last 5 points for smoothing

def nothing(x): pass

def open_tuner():
    cv2.namedWindow("HSV Tuner", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("HSV Tuner", 400, 250)
    cv2.createTrackbar("H Low",  "HSV Tuner", 90,  179, nothing)
    cv2.createTrackbar("S Low",  "HSV Tuner", 60,  255, nothing)
    cv2.createTrackbar("V Low",  "HSV Tuner", 40,  255, nothing)
    cv2.createTrackbar("H High", "HSV Tuner", 135, 179, nothing)
    cv2.createTrackbar("S High", "HSV Tuner", 255, 255, nothing)
    cv2.createTrackbar("V High", "HSV Tuner", 255, 255, nothing)

def get_tuner_values():
    hl = cv2.getTrackbarPos("H Low",  "HSV Tuner")
    sl = cv2.getTrackbarPos("S Low",  "HSV Tuner")
    vl = cv2.getTrackbarPos("V Low",  "HSV Tuner")
    hh = cv2.getTrackbarPos("H High", "HSV Tuner")
    sh = cv2.getTrackbarPos("S High", "HSV Tuner")
    vh = cv2.getTrackbarPos("V High", "HSV Tuner")
    return np.array([hl, sl, vl]), np.array([hh, sh, vh])

def preprocess_frame(frame):
    """Reduce noise before color detection."""
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    return blurred

def find_pen_tip(frame, lower, upper):
    """
    Detect pen tip using HSV masking + contour analysis.
    Returns smoothed (cx, cy) or None, plus the mask.
    """
    blurred = preprocess_frame(frame)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)

    # Morphological ops: remove noise, fill gaps
    k_open  = np.ones((3, 3), np.uint8)
    k_close = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open,  iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=3)
    mask = cv2.dilate(mask, np.ones((5,5), np.uint8), iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, mask

    # Pick the largest contour in valid area range
    valid = [c for c in contours if MIN_AREA < cv2.contourArea(c) < MAX_AREA]
    if not valid:
        return None, mask

    best = max(valid, key=cv2.contourArea)

    # Use centroid — more stable than topmost point
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None, mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # Try to find tip: topmost point of contour (pen tip usually at top)
    topmost = tuple(best[best[:, :, 1].argmin()][0])
    
    # Use topmost if it's close to centroid (pen held vertically)
    # Otherwise use centroid (pen held at angle)
    dist_to_top = np.hypot(cx - topmost[0], cy - topmost[1])
    if dist_to_top < 80:
        tip = topmost
    else:
        tip = (cx, cy)

    return tip, mask

def smooth_point(new_pt, buffer):
    """Apply exponential moving average smoothing."""
    if new_pt is None:
        return None
    buffer.append(new_pt)
    if len(buffer) == 0:
        return new_pt
    # Weighted average: recent points have more weight
    weights = np.exp(np.linspace(-1, 0, len(buffer)))
    weights /= weights.sum()
    xs = np.array([p[0] for p in buffer])
    ys = np.array([p[1] for p in buffer])
    sx = int(np.dot(weights, xs))
    sy = int(np.dot(weights, ys))
    return (sx, sy)

def draw_stroke(canvas, p1, p2, color, width):
    """Draw a smooth line between two points if jump is reasonable."""
    if p1 is None or p2 is None:
        return
    dist = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist < MAX_JUMP:
        cv2.line(canvas, p1, p2, color, width, cv2.LINE_AA)

def overlay_canvas(frame, canvas):
    """Blend drawing canvas over live camera frame."""
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(frame,  frame,  mask=mask_inv)
    fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    return cv2.add(bg, fg)

def main():
    global point_buffer

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check camera connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)  # request high FPS for smoother tracking
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize buffer lag

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read from webcam.")
        return

    h, w = frame.shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    prev_point   = None
    tuner_open   = False
    show_debug   = False
    draw_enabled = True
    lower        = LOWER_BLUE1.copy()
    upper        = UPPER_BLUE1.copy()

    draw_color = list(DRAW_COLOR)   # mutable so user can cycle colors
    color_idx  = 0
    color_list = [
        (0, 0, 255),    # Red
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 165, 255),  # Orange
        (128, 0, 128),  # Purple
    ]

    print("=" * 55)
    print("  Blue Pen AR Tracker v2 — Controls:")
    print("  Q / ESC  → Quit")
    print("  C        → Clear canvas")
    print("  T        → Open HSV Tuner (fine-tune detection)")
    print("  D        → Toggle debug mask")
    print("  SPACE    → Pause/resume drawing (lift pen virtually)")
    print("  R        → Cycle stroke color")
    print("=" * 55)

    frame_count = 0
    no_detect_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror for natural feel
        frame_count += 1

        if tuner_open:
            lower, upper = get_tuner_values()

        tip, mask = find_pen_tip(frame, lower, upper)
        smoothed_tip = smooth_point(tip, point_buffer)

        if smoothed_tip is not None:
            no_detect_frames = 0
            if draw_enabled:
                draw_stroke(canvas, prev_point, smoothed_tip, tuple(draw_color), STROKE_WIDTH)
            prev_point = smoothed_tip
        else:
            no_detect_frames += 1
            # After 10 consecutive missed frames, break the stroke
            # so next detection starts fresh (no long jump line)
            if no_detect_frames > 10:
                prev_point = None
                point_buffer.clear()

        result = overlay_canvas(frame, canvas)

        # Draw crosshair at detected tip
        if smoothed_tip is not None:
            cv2.circle(result, smoothed_tip, 14, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(result, smoothed_tip,  4, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.line(result,
                     (smoothed_tip[0]-18, smoothed_tip[1]),
                     (smoothed_tip[0]+18, smoothed_tip[1]),
                     (0, 255, 255), 1, cv2.LINE_AA)
            cv2.line(result,
                     (smoothed_tip[0], smoothed_tip[1]-18),
                     (smoothed_tip[0], smoothed_tip[1]+18),
                     (0, 255, 255), 1, cv2.LINE_AA)

        # Status bar
        status = "TRACKING" if smoothed_tip else "NO PEN DETECTED"
        color_name = ["Red","Green","Blue","Orange","Purple"][color_idx]
        pause_str  = "" if draw_enabled else "  [PAUSED]"
        cv2.rectangle(result, (0, 0), (w, 38), (0, 0, 0), -1)
        cv2.putText(result, f"{status}  |  Color: {color_name}{pause_str}",
                    (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
        cv2.rectangle(result, (0, h-28), (w, h), (0,0,0), -1)
        cv2.putText(result, "C=Clear  T=Tuner  D=Debug  SPACE=Pause  R=Color  Q=Quit",
                    (8, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1, cv2.LINE_AA)

        cv2.imshow("Blue Pen AR Tracker", result)

        if show_debug:
            cv2.imshow("Mask Debug", mask)
        else:
            try: cv2.destroyWindow("Mask Debug")
            except: pass

        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord('c'):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            prev_point = None
            point_buffer.clear()
            print("Canvas cleared.")
        elif key == ord('t'):
            tuner_open = not tuner_open
            if tuner_open:
                open_tuner()
                print("HSV Tuner opened — adjust sliders until your pen glows white in the mask.")
            else:
                try: cv2.destroyWindow("HSV Tuner")
                except: pass
        elif key == ord('d'):
            show_debug = not show_debug
        elif key == ord(' '):
            draw_enabled = not draw_enabled
            prev_point = None   # break stroke on pause
            point_buffer.clear()
            print("Drawing", "RESUMED" if draw_enabled else "PAUSED")
        elif key == ord('r'):
            color_idx = (color_idx + 1) % len(color_list)
            draw_color = list(color_list[color_idx])
            print(f"Color changed to: {['Red','Green','Blue','Orange','Purple'][color_idx]}") 

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()