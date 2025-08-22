import cv2
import numpy as np

def to_gray(img_bgr):
    if len(img_bgr.shape) == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

def auto_canny(gray, sigma=0.33):
    v = np.median(gray)
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    edges = cv2.Canny(gray, lower, upper)
    return edges

def largest_square_quad(contours, min_area=5_000):
    best = None
    best_cnt = None
    best_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(-1,2)
            pts = order_quad(pts)
            w1 = np.linalg.norm(pts[1]-pts[0])
            w2 = np.linalg.norm(pts[2]-pts[3])
            h1 = np.linalg.norm(pts[3]-pts[0])
            h2 = np.linalg.norm(pts[2]-pts[1])
            w = (w1 + w2) / 2.0
            h = (h1 + h2) / 2.0
            aspect = w / (h + 1e-6)
            if 0.9 <= aspect <= 1.1:
                if area > best_area:
                    best = approx
                    best_cnt = cnt
                    best_area = area
    return best, best_cnt, best_area

def order_quad(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def draw_quad(img, quad, color=(0,255,0), thickness=2):
    q = quad.reshape(-1,2).astype(int)
    cv2.polylines(img, [q], isClosed=True, color=color, thickness=thickness)
    for p in q:
        cv2.circle(img, tuple(p), 5, (0,0,255), -1)

def contour_circularity(cnt):
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    if peri == 0:
        return 0
    return 4.0 * np.pi * area / (peri * peri)
