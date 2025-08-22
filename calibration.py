import cv2
import numpy as np
from utils import to_gray, auto_canny, largest_square_quad, draw_quad

def detect_calibration_square(img_bgr, canny_sigma=0.33):
    """
    Detect the 100x100 mm calibration square (rotated allowed).
    Returns: (px_per_mm, quad_points [tl,tr,br,bl], debug_overlay)
    """
    dbg = img_bgr.copy()
    gray = to_gray(img_bgr)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    edges = auto_canny(gray, sigma=canny_sigma)

    # Close small gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the largest *near-square* quadrilateral (more tolerant aspect)
    quad, quad_cnt, area = _largest_squareish_quad(contours, min_area=8_000, aspect_tol=0.8)

    if quad is None:
        return None, None, dbg

    # Instead of averaging side segments, use the minAreaRect box size (robust to skew/rotation)
    rect = cv2.minAreaRect(quad_cnt)
    (w, h) = rect[1]
    side_px = max(w, h)  # the 100mm side
    if side_px <= 0:
        return None, None, dbg

    px_per_mm = float(side_px) / 100.0

    draw_quad(dbg, quad, color=(0,255,0), thickness=3)
    return px_per_mm, quad, dbg

def _largest_squareish_quad(contours, min_area=8000, aspect_tol=0.8):
    """
    More forgiving 'square' detector: accepts 0.8..1.25 aspect ratio and rotated shapes.
    Returns ordered quad (tl,tr,br,bl), the original contour, and area.
    """
    best = None
    best_cnt = None
    best_area = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        rect = cv2.minAreaRect(cnt)
        (w, h) = rect[1]
        if w < 1 or h < 1:
            continue
        aspect = max(w, h) / (min(w, h) + 1e-6)
        if aspect < aspect_tol or aspect > (1.0 / aspect_tol):
            # Accept 0.8..1.25 roughly
            continue

        if area > best_area:
            best = approx
            best_cnt = cnt
            best_area = area

    if best is None:
        return None, None, 0.0

    # Order points [tl,tr,br,bl]
    pts = best.reshape(-1,2).astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    return quad, best_cnt, best_area
