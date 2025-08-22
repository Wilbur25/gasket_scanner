import cv2
import numpy as np
from utils import to_gray, auto_canny, contour_circularity

class Feature:
    def __init__(self, kind, data, layer, props=None):
        self.kind = kind
        self.data = data
        self.layer = layer
        self.props = props or {}

def _approx_contour(cnt, px_per_mm, epsilon_mm=0.25, min_vertices=8):
    if cnt is None or len(cnt) < 5:
        return cnt
    epsilon_px = max(1.0, epsilon_mm * px_per_mm)
    peri = cv2.arcLength(cnt, True)
    epsilon_px = min(epsilon_px, 0.10 * peri)
    approx = cv2.approxPolyDP(cnt, epsilon_px, True)
    if len(approx) < min_vertices:
        approx = cv2.approxPolyDP(cnt, max(1.0, 0.5 * epsilon_px), True)
    return approx

def _find_contours(img, mode, method):
    """Compatibility wrapper for OpenCV 4/5 differences."""
    out = cv2.findContours(img, mode, method)
    if len(out) == 2:
        contours, hierarchy = out
    else:
        _, contours, hierarchy = out
    return contours, hierarchy

def detect_features(img_bgr, px_per_mm, exclude_contour=None, epsilon_mm_outline=0.35, epsilon_mm_feature=0.25):
    """Return (outlines, holes, slots, others, overlay_bgr). Never returns None."""
    try:
        dbg = img_bgr.copy()
        gray = to_gray(img_bgr)
        gray = cv2.GaussianBlur(gray, (5,5), 0)

        edges = auto_canny(gray)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Mask out calibration square if provided
        if exclude_contour is not None and len(exclude_contour) > 0:
            mask = np.zeros(edges.shape, dtype=np.uint8)
            cv2.drawContours(mask, [exclude_contour], -1, 255, thickness=cv2.FILLED)
            edges = cv2.bitwise_and(edges, edges, mask=cv2.bitwise_not(mask))

        contours, hierarchy = _find_contours(edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None or len(contours) == 0:
            return [], [], [], [], dbg
        hierarchy = hierarchy[0]

        # Pick largest external contour as gasket outline
        external_idxs = [i for i, h in enumerate(hierarchy) if h[3] == -1]
        areas = [(i, abs(cv2.contourArea(contours[i]))) for i in external_idxs]
        areas.sort(key=lambda x: x[1], reverse=True)
        main_outline_idx = areas[0][0] if areas else None

        outlines, holes, slots, others = [], [], [], []

        for i, cnt in enumerate(contours):
            area = abs(cv2.contourArea(cnt))
            if area < 300:
                continue

            circ = contour_circularity(cnt)
            rect = cv2.minAreaRect(cnt)
            (rw, rh) = rect[1] if rect else (0, 0)
            aspect = (max(rw, rh) / (min(rw, rh) + 1e-6)) if rw and rh else 1.0

            if i == main_outline_idx:
                approx = _approx_contour(cnt, px_per_mm, epsilon_mm=epsilon_mm_outline, min_vertices=32)
                if approx is None or len(approx) < 3:
                    approx = cnt
                cv2.drawContours(dbg, [approx], -1, (0, 255, 0), 2)
                outlines.append(Feature('outline', approx, 'OUTLINE'))
                continue

            if circ > 0.82:
                ((cx, cy), r) = cv2.minEnclosingCircle(cnt)
                cv2.circle(dbg, (int(cx), int(cy)), int(r), (0, 255, 255), 2)
                holes.append(Feature('hole', (float(cx), float(cy), float(r)), 'HOLES'))
                continue

            if aspect > 2.0 and circ < 0.65:
                approx = _approx_contour(cnt, px_per_mm, epsilon_mm=epsilon_mm_feature, min_vertices=12)
                if approx is None or len(approx) < 3:
                    approx = cnt
                cv2.drawContours(dbg, [approx], -1, (255, 0, 255), 2)
                slots.append(Feature('slot', approx, 'SLOTS'))
                continue

            approx = _approx_contour(cnt, px_per_mm, epsilon_mm=epsilon_mm_feature, min_vertices=10)
            if approx is None or len(approx) < 3:
                approx = cnt
            cv2.drawContours(dbg, [approx], -1, (200, 200, 200), 1)
            others.append(Feature('unknown', approx, 'OTHER'))

        return outlines, holes, slots, others, dbg

    except Exception as e:
        # As a fail-safe, return empties + original image so the app doesn't crash.
        # Streamlit will still show the original image and you can see the error in the console.
        import traceback
        print("detect_features error:", e)
        traceback.print_exc()
        return [], [], [], [], img_bgr