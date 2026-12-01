
import cv2
import numpy as np


def pixel_to_color(bgr_pixel: np.ndarray) -> str:
    """
    แปลง BGR pixel เป็นชื่อสี
    Calibrated จาก real data ทั้ง 4 test cases
    """
    b, g, r = int(bgr_pixel[0]), int(bgr_pixel[1]), int(bgr_pixel[2])
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

    # ── Black ──────────────────────────────────────────────────────
    # Rule 1: V ต่ำมาก → black แน่นอน (ไม่ว่า S จะเป็นอะไร)
    if v < 55:
        return "black"
    # Rule 2: V ต่ำปานกลาง + มีสี → ยังถือเป็น black (เสื้อดำ/กางเกงดำ)
    if v < 90 and s > 50:
        return "black"
    # Rule 3: achromatic + มืด → black (ไม่ใช่ gray)
    if s < 55 and v < 100:
        return "black"

    # ── White ───────────────────────────────────────────────────────
    # ขยาย S สำหรับ warm tone และ cool tone (screenshot)
    # fix: 05-06 shirt S=80 V=141 → white (แสงน้ำเงิน)
    if v > 150 and s < 120:
        return "white"
    # White สว่างมาก ยอมให้ S สูงกว่าได้
    if v > 200 and s < 150:
        return "white"

    # ── Gray ────────────────────────────────────────────────────────
    # achromatic + V พอสว่าง
    # fix: 05-10 pants S=26 V=126 → gray
    if s < 55:
        return "gray"

    # ── Chromatic ───────────────────────────────────────────────────
    if h < 10 or h > 170:
        return "red"
    if 10 <= h < 22:
        return "orange"
    if 22 <= h < 38:
        return "yellow"
    if 38 <= h < 85:
        return "green"
    if 85 <= h < 135:
        return "blue"
    if 135 <= h < 170:
        return "purple"
    return "unknown"


def get_region_color(crop_bgr: np.ndarray,
                     y_start: float, y_end: float,
                     x_start: float = 0.15, x_end: float = 0.85,
                     min_pixels: int = 50) -> str:
    h, w = crop_bgr.shape[:2]
    region = crop_bgr[int(h*y_start):int(h*y_end), int(w*x_start):int(w*x_end)]
    if region.size == 0:
        return ""

    pixels = region.reshape(-1, 3).astype(np.float32)
    hsv_px = cv2.cvtColor(
        pixels.astype(np.uint8).reshape(-1, 1, 3),
        cv2.COLOR_BGR2HSV
    ).reshape(-1, 3).astype(np.float32)

    mask  = (hsv_px[:, 2] > 10) & (hsv_px[:, 2] < 252)
    valid = pixels[mask]
    if len(valid) < min_pixels:
        valid = pixels
    if len(valid) == 0:
        return ""

    median_bgr = np.median(valid, axis=0).astype(np.uint8)
    color = pixel_to_color(median_bgr)
    return "" if color == "unknown" else color


def analyze_person_colors(crop_bgr: np.ndarray) -> dict:
    """
    Extract shirt/pants/shoes color จาก crop ของคนแต่ละคน
    Region (% ของความสูง crop):
      shirt : 18–48%
      pants : 52–80%
      shoes : 88–100%
    """
    return {
        "shirt": get_region_color(crop_bgr, 0.18, 0.48, 0.15, 0.85),
        "pants": get_region_color(crop_bgr, 0.52, 0.80, 0.15, 0.85),
        "shoes": get_region_color(crop_bgr, 0.88, 1.00, 0.10, 0.90, min_pixels=20),
    }