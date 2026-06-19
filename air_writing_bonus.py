"""
╔══════════════════════════════════════════════════════════════╗
║     AIR WRITING — BONUS TOOLS                               ║
║     1. Handwriting Recognition (Tesseract OCR + PIL)        ║
║     2. Standalone HSV Color Range Tuner                     ║
╚══════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════
#  PART 1: HANDWRITING RECOGNITION MODULE
#  Usage: from air_writing_bonus import HandwritingRecognizer
#         recognizer = HandwritingRecognizer()
#         text = recognizer.recognize(canvas_image)
# ══════════════════════════════════════════════════════════════

import cv2
import numpy as np
import os

# Optional imports — gracefully handle if not installed
try:
    from PIL import Image, ImageOps
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import pytesseract
    # On Windows, set path to Tesseract:
    # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


class HandwritingRecognizer:
    """
    Performs OCR on the air-written canvas to extract text.

    Pipeline:
      Raw canvas (BGR)
        → Grayscale
        → Invert (white bg, black text — Tesseract prefers this)
        → Denoise
        → Thresholding (Otsu or adaptive)
        → Dilation (connect nearby strokes)
        → Padding (prevents edge clipping)
        → Tesseract OCR
    """

    def __init__(self, tesseract_path=None, lang="eng"):
        if not TESSERACT_AVAILABLE:
            raise ImportError(
                "pytesseract not installed. Run: pip install pytesseract\n"
                "Also install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki"
            )
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path

        self.lang = lang

        # Tesseract config — treat input as single block of text
        self.tess_config = (
            "--psm 6 "          # Uniform block of text
            "--oem 3 "          # Default OCR engine
            "-c tessedit_char_whitelist="
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "
            "!@#$%&*()-_+=:;,.?'"
        )

    def preprocess(self, canvas_bgr):
        """
        Prepare canvas for Tesseract.
        Returns preprocessed grayscale image.
        """
        # 1. Convert to grayscale
        gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)

        # 2. Invert — strokes are usually colored on black background
        #    Tesseract prefers dark text on light background
        inverted = cv2.bitwise_not(gray)

        # 3. Denoise
        denoised = cv2.fastNlMeansDenoising(inverted, h=10, templateWindowSize=7, searchWindowSize=21)

        # 4. Binarize with Otsu's thresholding
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5. Dilate slightly to connect nearby stroke components
        kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        dilated = cv2.dilate(binary, kernel, iterations=1)

        # 6. Add white padding
        padded = cv2.copyMakeBorder(dilated, 20, 20, 20, 20,
                                    cv2.BORDER_CONSTANT, value=255)

        # 7. Upscale for better OCR (Tesseract works better at ~300 DPI)
        h, w = padded.shape
        if w < 800:
            scale   = 800 / w
            padded  = cv2.resize(padded, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC)

        return padded

    def recognize(self, canvas_bgr, show_preview=False):
        """
        Args:
            canvas_bgr    : the drawing canvas (numpy array BGR)
            show_preview  : if True, shows preprocessed image for debugging
        Returns:
            str: recognized text (may be empty or inaccurate for cursive)
        """
        preprocessed = self.preprocess(canvas_bgr)

        if show_preview:
            cv2.imshow("OCR Preprocessed Image", preprocessed)
            cv2.waitKey(0)
            cv2.destroyWindow("OCR Preprocessed Image")

        # Convert to PIL Image for pytesseract
        pil_img = Image.fromarray(preprocessed)

        text = pytesseract.image_to_string(pil_img, lang=self.lang, config=self.tess_config)
        return text.strip()

    def recognize_with_boxes(self, canvas_bgr):
        """
        Returns both recognized text AND bounding boxes of detected characters.
        Useful for visual feedback.
        """
        preprocessed = self.preprocess(canvas_bgr)
        pil_img = Image.fromarray(preprocessed)
        data = pytesseract.image_to_data(pil_img, lang=self.lang,
                                         config=self.tess_config,
                                         output_type=pytesseract.Output.DICT)
        results = []
        for i in range(len(data["text"])):
            conf = int(data["conf"][i])
            text = data["text"][i].strip()
            if conf > 50 and text:
                x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                results.append({"text": text, "confidence": conf, "box": (x, y, w, h)})
        return results


# ══════════════════════════════════════════════════════════════
#  PART 2: STANDALONE HSV TUNER
#  Run this script directly to find HSV values for your pen.
#  Keep the colored object in view and adjust sliders until
#  ONLY the object appears white in the mask.
# ══════════════════════════════════════════════════════════════

class HSVTunerApp:
    """
    Interactive HSV range finder.
    Instructions:
      1. Run this script
      2. Point your colored pen/cap at the camera
      3. Adjust sliders until ONLY the pen tip appears white in the mask
      4. Note down the H/S/V Low and High values
      5. Enter those values in Config.HSV_LOWER and Config.HSV_UPPER
    """

    WIN_ORIGINAL = "Original Feed — HSV Tuner"
    WIN_MASK     = "Binary Mask — Tune until pen is WHITE"
    WIN_RESULT   = "Detected Region"
    WIN_CONTROLS = "HSV Controls"

    def __init__(self, camera_id=0):
        self.camera_id = camera_id

    def run(self):
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"[ERROR] Camera {self.camera_id} not found.")
            return

        # Create control window with trackbars
        cv2.namedWindow(self.WIN_CONTROLS)
        cv2.resizeWindow(self.WIN_CONTROLS, 400, 300)

        # Default starting values (blue pen range)
        defaults = {"H_Low": 100, "H_High": 130,
                    "S_Low": 120, "S_High": 255,
                    "V_Low": 70,  "V_High": 255}

        for name, val in defaults.items():
            max_val = 180 if "H" in name else 255
            cv2.createTrackbar(name, self.WIN_CONTROLS, val, max_val, lambda x: None)

        print("\n" + "="*50)
        print("  HSV TUNER — Find your pen's color range")
        print("="*50)
        print("  1. Hold your pen cap or colored marker to camera")
        print("  2. Adjust sliders until ONLY pen is WHITE in mask")
        print("  3. Write down the Low/High H, S, V values")
        print("  4. Use those in Config.HSV_LOWER and HSV_UPPER")
        print("  Press Q to quit and print final values.\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)

            # Read current trackbar positions
            h_lo = cv2.getTrackbarPos("H_Low",  self.WIN_CONTROLS)
            h_hi = cv2.getTrackbarPos("H_High", self.WIN_CONTROLS)
            s_lo = cv2.getTrackbarPos("S_Low",  self.WIN_CONTROLS)
            s_hi = cv2.getTrackbarPos("S_High", self.WIN_CONTROLS)
            v_lo = cv2.getTrackbarPos("V_Low",  self.WIN_CONTROLS)
            v_hi = cv2.getTrackbarPos("V_High", self.WIN_CONTROLS)

            lower = np.array([h_lo, s_lo, v_lo])
            upper = np.array([h_hi, s_hi, v_hi])

            # Process
            hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
            mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

            # Result overlay
            result = cv2.bitwise_and(frame, frame, mask=mask_clean)

            # Draw current values on frame
            info = f"H:[{h_lo}-{h_hi}] S:[{s_lo}-{s_hi}] V:[{v_lo}-{v_hi}]"
            cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.putText(frame, "Adjust until ONLY your pen is white in mask",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180,180,180), 1)

            # Find and draw contour
            contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest)
                if area > 200:
                    x,y,w,h = cv2.boundingRect(largest)
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
                    cv2.putText(frame, f"Area: {int(area)}", (x, y-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            cv2.imshow(self.WIN_ORIGINAL, frame)
            cv2.imshow(self.WIN_MASK,    mask_clean)
            cv2.imshow(self.WIN_RESULT,  result)

            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

        cap.release()
        cv2.destroyAllWindows()

        # Print final values for copy-pasting
        h_lo = cv2.getTrackbarPos("H_Low",  self.WIN_CONTROLS) if False else h_lo
        print("\n" + "="*50)
        print("  COPY THESE INTO YOUR Config:")
        print("="*50)
        print(f"  HSV_LOWER = np.array([{h_lo}, {s_lo}, {v_lo}])")
        print(f"  HSV_UPPER = np.array([{h_hi}, {s_hi}, {v_hi}])")
        print("="*50 + "\n")


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "tuner":
        print("[MODE] HSV Tuner")
        HSVTunerApp(camera_id=0).run()
    else:
        print("[MODE] OCR Test")
        print("Usage:")
        print("  python air_writing_bonus.py tuner     # HSV tuner")
        print("  Import HandwritingRecognizer in your app for OCR")
        print()
        print("  Example:")
        print("    from air_writing_bonus import HandwritingRecognizer")
        print("    r = HandwritingRecognizer()")
        print("    text = r.recognize(canvas_image)")
        print("    print('Recognized:', text)")
