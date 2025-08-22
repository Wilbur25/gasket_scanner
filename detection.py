import cv2
import numpy as np

from utils import to_gray, auto_canny, contour_circularity

class Feature:
    def __init__(self, kind, data, layer, props=None):
        self.kind = kind  # 'outline', 'hole', 'slot', 'unknown'
        self.data = data  # for 'hole': (cx,cy,r); others: Nx1x2 contour
        self.layer = layer
        self.props = props or {}

# ---------- geometry helpers ----------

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

def _chaikin(points, iters=1):
    P = points.astype(np.float64)
    for _ in range(max(0, int(iters))):
        Q = []
        n = len(P)
        closed = np.allclose(P[0], P[-1])
        rng = range(n-1) if not closed else range(n)
        for i in rng:
            p0 = P[i]
            p1 = P[(i+1) % n]
            Q.append(0.75*p0 + 0.25*p1)
            Q.append(0.25*p0 + 0.75*p1)
        P = np.array(Q)
        if closed and not np.allclose(P[0], P[-1]):
            P = np.vstack([P, P[0]])
    return P

def _contour_to_points(cnt):
    return cnt.reshape(-1,2).astype(np.float64)

def _points_to_contour(pts):
    return pts.reshape(-1,1,2).astype(np.int32)

def _smooth_and_simplify(cnt, px_per_mm, smooth_iters=2, tol_mm=0.35, min_vertices=16):
    if cnt is None or len(cnt) == 0:
        return cnt
    pts = _contour_to_points(cnt)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    if smooth_iters > 0:
        pts = _chaikin(pts, iters=smooth_iters)
    sm = _points_to_contour(pts)
    ap = _approx_contour(sm, px_per_mm, epsilon_mm=tol_mm, min_vertices=min_vertices)
    return ap

def _find_contours(img, mode, method):
    out = cv2.findContours(img, mode, method)
    return out if len(out) == 2 else (out[1], out[2])

def _inside_polygon(pt, poly):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0

# ---------- main detection ----------

def detect_features(
    img_bgr,
    px_per_mm,
    exclude_contour=None,
    epsilon_mm_outline=0.35,
    epsilon_mm_feature=0.25,
    smooth_iters_outline=3,
    smooth_iters_feature=2,
    circle_circularity=0.86,
    min_area_px=200,
    min_hole_mm=2.0,
    max_hole_mm=80.0
):
    """
    Returns (outlines, holes, slots, others, overlay_bgr)
    - Ensures a single continuous outer outline by bridging tiny gaps.
    - Classifies 'holes' using hierarchy (children of main outline) + circularity + size.
    - Uses smoothing + mm-tolerance for clean polylines that your DXF exporter fits into lines/arcs.
    """
    try:
        overlay = img_bgr.copy()
        gray = to_gray(img_bgr)

        # --- denoise & normalize contrast ---
        gray = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)

        # --- edge detection ---
        edges = auto_canny(gray)

        # --- bridge hairline gaps so outline becomes continuous ---
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_k, iterations=1)

        # optional light dilation if outline is still broken
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        edges = cv2.dilate(edges, dil_k, iterations=1)

        # mask out calibration square if present
        if exclude_contour is not None and len(exclude_contour) > 0:
            mask = np.zeros(edges.shape, dtype=np.uint8)
            cv2.drawContours(mask, [exclude_contour], -1, 255, thickness=cv2.FILLED)
            edges = cv2.bitwise_and(edges, edges, mask=cv2.bitwise_not(mask))

        # --- contours with hierarchy so we can pick children (holes) ---
        contours, hierarchy = _find_contours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None or len(contours) == 0:
            return [], [], [], [], overlay
        hierarchy = hierarchy[0]

        # choose largest external contour as main outline
        external_idxs = [i for i,h in enumerate(hierarchy) if h[3] == -1]  # parent == -1
        if not external_idxs:
            return [], [], [], [], overlay
        areas = [(i, abs(cv2.contourArea(contours[i]))) for i in external_idxs]
        areas.sort(key=lambda x: x[1], reverse=True)
        main_idx = areas[0][0]
        main_cnt = contours[main_idx]

        # smooth & simplify outline
        main_sm = _smooth_and_simplify(
            main_cnt, px_per_mm,
            smooth_iters=smooth_iters_outline,
            tol_mm=epsilon_mm_outline,
            min_vertices=24
        )
        if main_sm is None or len(main_sm) < 3:
            main_sm = main_cnt

        cv2.drawContours(overlay, [main_sm], -1, (255, 0, 255), 2)  # purple
        outlines = [Feature('outline', main_sm, 'OUTLINE')]

        # --- collect children of main outline as candidates for holes/slots/other ---
        holes = []
        slots = []
        others = []

        # convert hole size bounds to pixels
        min_hole_px = max(2.0, min_hole_mm * px_per_mm)
        max_hole_px = max_hole_mm * px_per_mm

        # walk all contours whose parent chain leads to main_idx
        for i, cnt in enumerate(contours):
            if i == main_idx:
                continue
            area = abs(cv2.contourArea(cnt))
            if area < min_area_px:
                continue

            # only consider contours inside the main outline
            m = cv2.moments(cnt)
            if m["m00"] == 0:
                continue
            cx = m["m10"] / m["m00"]; cy = m["m01"] / m["m00"]
            if not _inside_polygon((cx, cy), main_sm):
                continue

            # classify by circularity + size
            circ = contour_circularity(cnt)  # 4πA/P^2
            ((ex_cx, ex_cy), ex_r) = cv2.minEnclosingCircle(cnt)

            if circ >= circle_circularity and (min_hole_px <= ex_r <= max_hole_px):
                # true hole
                cv2.circle(overlay, (int(ex_cx), int(ex_cy)), int(ex_r), (0, 255, 0), 2)
                holes.append(Feature('hole', (float(ex_cx), float(ex_cy), float(ex_r)), 'HOLES',
                                     {'circularity': float(circ)}))
                continue

            # elongated → slot
            rect = cv2.minAreaRect(cnt)
            (rw, rh) = rect[1] if rect else (0, 0)
            aspect = (max(rw, rh) / (min(rw, rh) + 1e-6)) if rw and rh else 1.0
            if aspect > 2.0 and circ < 0.80:
                sm = _smooth_and_simplify(
                    cnt, px_per_mm,
                    smooth_iters=smooth_iters_feature,
                    tol_mm=epsilon_mm_feature,
                    min_vertices=12
                )
                if sm is None or len(sm) < 3: sm = cnt
                cv2.drawContours(overlay, [sm], -1, (255, 0, 255), 2)
                slots.append(Feature('slot', sm, 'SLOTS', {'aspect': float(aspect)}))
                continue

            # everything else -> other
            sm = _smooth_and_simplify(
                cnt, px_per_mm,
                smooth_iters=smooth_iters_feature,
                tol_mm=epsilon_mm_feature,
                min_vertices=10
            )
            if sm is None or len(sm) < 3: sm = cnt
            cv2.drawContours(overlay, [sm], -1, (200, 200, 200), 1)
            others.append(Feature('unknown', sm, 'OTHER', {'circularity': float(circ)}))

        return outlines, holes, slots, others, overlay

    except Exception as ex:
        import traceback
        print("detect_features error:", ex)
        traceback.print_exc()
        return [], [], [], [], img_bgr
