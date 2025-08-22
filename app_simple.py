#!/usr/bin/env python3
# app_simple.py — Automotive Gasket Scanner (smoothed geometry, clean UI)
# - Clean presets (Flatbed-friendly)
# - Auto/Manual edge modes (Canny, Otsu, Adaptive) with fallbacks
# - Outline-only toggle
# - Smoothing (resample + Chaikin) before RDP approximation
# - True CIRCLE export for round holes
# - Fixed Streamlit deprecations & markdown strings

from __future__ import annotations
import json, math, os, time
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
import cv2
import streamlit as st
from PIL import Image
import ezdxf

CAL_FILE = "calibration.json"
DEFAULT_PX_PER_MM = 10.0  # fallback if no calibration.json

# ---------------------------- Params & Presets -----------------------------

@dataclass
class PreprocParams:
    preset: str = "Generic (photo)"
    blur_ksize: int = 3
    clahe_clip: float = 2.0
    canny_low: int = 50
    canny_high: int = 150
    morph_open: int = 1
    morph_close: int = 2
    canny_auto: bool = True
    force_otsu: bool = False
    otsu_fallback: bool = True
    binarize_mode: str = "auto"  # one of: auto, canny, otsu, adaptive

PRESET_MAP = {
    "Generic (photo)": PreprocParams("Generic (photo)", 3, 2.0, 40, 120, 1, 2, True, False, True, "auto"),
    "Flatbed 300 dpi": PreprocParams("Flatbed 300 dpi", 3, 1.5, 30, 90, 1, 2, True, False, True, "auto"),
    "Flatbed 600 dpi": PreprocParams("Flatbed 600 dpi", 3, 1.2, 25, 75, 1, 2, True, False, True, "auto"),
    "High-contrast":   PreprocParams("High-contrast",   1, 1.0, 20, 60,  0, 1, True, False, True, "auto"),
}

@dataclass
class SegParams:
    approx_eps_mm: float = 0.25     # RDP epsilon (higher = smoother)
    angle_merge_deg: float = 10.0   # collinear merge angle threshold
    gap_merge_mm: float = 0.30      # merge gap threshold
    circle_tol: float = 0.08        # lower = stricter circle
    min_hole_diam_mm: float = 1.0
    min_contour_area_mm2: float = 2.0

@dataclass
class Detected:
    outline: Optional[np.ndarray]
    holes: List[np.ndarray]
    slots: List[np.ndarray]
    others: List[np.ndarray]

# ---------------------------- Calibration ----------------------------------

def load_px_per_mm() -> float:
    if os.path.exists(CAL_FILE):
        try:
            with open(CAL_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            v = float(data.get("px_per_mm", DEFAULT_PX_PER_MM))
            if v > 0:
                return v
        except Exception:
            pass
    return DEFAULT_PX_PER_MM

def save_px_per_mm(px: float) -> None:
    try:
        with open(CAL_FILE, "w", encoding="utf-8") as f:
            json.dump({"px_per_mm": float(px)}, f, indent=2)
    except Exception:
        pass

# ---------------------------- Image I/O ------------------------------------

def read_image(file) -> np.ndarray:
    if isinstance(file, (str, os.PathLike)):
        img = cv2.imdecode(np.fromfile(file, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to read image.")
    return img

def to_display(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

# ---------------------------- Preprocess -----------------------------------

def preprocess(img_bgr: np.ndarray, p: PreprocParams) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if p.blur_ksize > 1:
        k = int(p.blur_ksize // 2 * 2 + 1)
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    clahe = cv2.createCLAHE(clipLimit=max(0.5, p.clahe_clip), tileGridSize=(8, 8))
    g = clahe.apply(gray)

    def canny_auto(img):
        v = float(np.median(img))
        sigma = 0.33
        low = int(max(5, (1.0 - sigma) * v))
        high = int(min(255, (1.0 + sigma) * v))
        if high <= low:
            high = low + 30
        return cv2.Canny(img, low, high)

    def otsu_mask(img):
        _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(th) > 127:
            th = cv2.bitwise_not(th)  # ensure foreground white on black
        return th

    def adaptive_mask(img):
        th = cv2.adaptiveThreshold(
            img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 5
        )
        if np.mean(th) > 127:
            th = cv2.bitwise_not(th)
        return th

    # Primary mode selection
    if p.force_otsu:
        edges = otsu_mask(g)
    else:
        if p.binarize_mode == "canny":
            edges = canny_auto(g) if p.canny_auto else cv2.Canny(g, p.canny_low, p.canny_high)
        elif p.binarize_mode == "otsu":
            edges = otsu_mask(g)
        elif p.binarize_mode == "adaptive":
            edges = adaptive_mask(g)
        else:
            edges = canny_auto(g) if p.canny_auto else cv2.Canny(g, p.canny_low, p.canny_high)
            # Cascade fallbacks if edges are too sparse
            if float(np.count_nonzero(edges)) / max(1, edges.size) < 0.001:
                edges = otsu_mask(g)
                if float(np.count_nonzero(edges)) / max(1, edges.size) < 0.001:
                    edges = adaptive_mask(g)

    # Morphology cleanup
    kernel = np.ones((3, 3), np.uint8)
    if p.morph_open > 0:
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel, iterations=int(p.morph_open))
    if p.morph_close > 0:
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=int(p.morph_close))

    return g, edges

# ---------------------------- Contours & Classify --------------------------

def find_contours(edges: np.ndarray, outline_only: bool = False) -> Tuple[List[np.ndarray], np.ndarray]:
    mode = cv2.RETR_EXTERNAL if outline_only else cv2.RETR_CCOMP
    cnts, hier = cv2.findContours(edges, mode, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        hier = np.zeros((0, 4), dtype=np.int32)
    else:
        hier = hier[0]
    return cnts, hier

def contour_circularity(cnt: np.ndarray) -> float:
    area = max(cv2.contourArea(cnt), 1e-6)
    per  = max(cv2.arcLength(cnt, True), 1e-6)
    return abs(1.0 - (4 * math.pi * area) / (per * per))  # 0 = perfect circle

def contour_bbox_ratio(cnt: np.ndarray) -> float:
    x, y, w, h = cv2.boundingRect(cnt)
    return 999.0 if h == 0 else max(w, h) / max(1.0, min(w, h))

def select_outline(cnts: List[np.ndarray]) -> Optional[int]:
    if not cnts: return None
    areas = [cv2.contourArea(c) for c in cnts]
    return int(np.argmax(areas))

def classify_children(cnts: List[np.ndarray], hier: np.ndarray, parent_idx: int) -> Tuple[List[int], List[int]]:
    child_idxs, nested_idxs = [], []
    for i, h in enumerate(hier):
        if int(h[3]) == parent_idx:
            child_idxs.append(i)
        elif parent_idx != -1 and int(h[3]) != -1:
            nested_idxs.append(i)
    return child_idxs, nested_idxs

def classify_detected(cnts: List[np.ndarray], hier: np.ndarray, px_per_mm: float, seg: SegParams) -> Detected:
    if len(cnts) == 0:
        return Detected(None, [], [], [])

    outline_idx = select_outline(cnts)
    outline = cnts[outline_idx] if outline_idx is not None else None
    child_idxs, _ = classify_children(cnts, hier, outline_idx if outline_idx is not None else -1)

    holes, slots, others = [], [], []
    min_area_px = seg.min_contour_area_mm2 * (px_per_mm ** 2)
    min_hole_diam_px = seg.min_hole_diam_mm * px_per_mm

    for i, c in enumerate(cnts):
        if i == outline_idx:
            continue
        if cv2.contourArea(c) < min_area_px:
            continue
        if i in child_idxs:
            # holes or slots
            if contour_circularity(c) < seg.circle_tol:
                (x, y), r = cv2.minEnclosingCircle(c)
                if 2 * r >= min_hole_diam_px:
                    holes.append(c)
            else:
                if contour_bbox_ratio(c) >= 2.0:
                    slots.append(c)
                else:
                    others.append(c)
        else:
            others.append(c)

    return Detected(outline, holes, slots, others)

# ---------------------------- Geometry fitting -----------------------------

def resample_by_arclen(points: np.ndarray, step_px: float) -> np.ndarray:
    if len(points) < 2:
        return points
    d = np.sqrt(((np.diff(points, axis=0)) ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = s[-1]
    if total < step_px:
        return points
    new_s = np.arange(0.0, total, step_px)
    new_pts = []
    j = 0
    for ss in new_s:
        while j < len(s) - 1 and s[j + 1] < ss:
            j += 1
        t = 0.0 if s[j + 1] == s[j] else (ss - s[j]) / (s[j + 1] - s[j])
        p = points[j] * (1 - t) + points[j + 1] * t
        new_pts.append(p)
    new_pts.append(points[-1])
    return np.array(new_pts)

def chaikin(points: np.ndarray, iters: int = 1) -> np.ndarray:
    if len(points) < 3 or iters <= 0:
        return points
    pts = points.copy()
    for _ in range(iters):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p, q = pts[i], pts[i + 1]
            Q = 0.75 * p + 0.25 * q
            R = 0.25 * p + 0.75 * q
            new_pts.extend([Q, R])
        new_pts.append(pts[-1])
        pts = np.array(new_pts)
    return pts

def approx_poly_mm(cnt: np.ndarray, px_per_mm: float, eps_mm: float) -> np.ndarray:
    eps_px = max(1.0, eps_mm * px_per_mm)
    pts = cnt.reshape(-1, 2)
    # regularize the contour to kill pixel-level jitter
    pts = resample_by_arclen(pts, step_px=max(1.0, 0.15 * px_per_mm))  # ~0.15 mm steps
    pts = chaikin(pts, iters=1)
    approx = cv2.approxPolyDP(pts.astype(np.float32), eps_px, True)
    return approx.reshape(-1, 2)

def merge_collinear(points: np.ndarray, angle_tol_deg: float, gap_mm: float, px_per_mm: float) -> np.ndarray:
    if len(points) <= 3:
        return points
    pts = points.copy()

    def seg_angle(p0, p1):
        v = p1 - p0
        return math.degrees(math.atan2(v[1], v[0]))

    changed = True
    gap_px = gap_mm * px_per_mm
    while changed:
        changed = False
        new_pts = [pts[0]]
        i = 1
        while i < len(pts) - 1:
            a0 = seg_angle(pts[i - 1], pts[i])
            a1 = seg_angle(pts[i], pts[i + 1])
            da = abs((a1 - a0 + 180) % 360 - 180)
            d_gap = np.linalg.norm(pts[i] - pts[i - 1])
            if da <= angle_tol_deg and d_gap <= gap_px:
                changed = True
                i += 1
                continue
            new_pts.append(pts[i])
            i += 1
        new_pts.append(pts[-1])
        pts = np.array(new_pts)
    return pts

def fit_circle(cnt: np.ndarray) -> Tuple[Tuple[float, float], float]:
    (x, y), r = cv2.minEnclosingCircle(cnt)
    return (x, y), r

# ---------------------------- DXF Export -----------------------------------

def to_mm(xy: np.ndarray, px_per_mm: float) -> np.ndarray:
    return xy / px_per_mm

def add_polyline(msp, pts_mm: np.ndarray, layer: str, closed: bool = True):
    if len(pts_mm) < 2:
        return
    if closed and (np.linalg.norm(pts_mm[0] - pts_mm[-1]) > 1e-6):
        pts = np.vstack([pts_mm, pts_mm[0]])
    else:
        pts = pts_mm
    msp.add_lwpolyline([(float(x), float(y)) for x, y in pts],
                       dxfattribs={"layer": layer, "closed": closed})

def add_circle(msp, center_mm: Tuple[float, float], r_mm: float, layer: str):
    msp.add_circle((float(center_mm[0]), float(center_mm[1])), float(r_mm),
                   dxfattribs={"layer": layer})

def export_dxf(filename: str, px_per_mm: float, detected: Detected, seg: SegParams):
    doc = ezdxf.new("R2013")
    for layer in ["OUTLINE", "HOLES", "SLOTS", "OTHER"]:
        if layer not in doc.layers:
            doc.layers.add(name=layer)
    msp = doc.modelspace()

    if detected.outline is not None:
        poly = approx_poly_mm(detected.outline, px_per_mm, seg.approx_eps_mm)
        poly = merge_collinear(poly, seg.angle_merge_deg, seg.gap_merge_mm, px_per_mm)
        add_polyline(msp, to_mm(poly, px_per_mm), "OUTLINE", closed=True)

    for c in detected.holes:
        circ_err = contour_circularity(c)
        if circ_err < seg.circle_tol:
            (cx, cy), r = fit_circle(c)
            add_circle(msp, (cx / px_per_mm, cy / px_per_mm), r / px_per_mm, "HOLES")
        else:
            poly = approx_poly_mm(c, px_per_mm, seg.approx_eps_mm)
            poly = merge_collinear(poly, seg.angle_merge_deg, seg.gap_merge_mm, px_per_mm)
            add_polyline(msp, to_mm(poly, px_per_mm), "HOLES", closed=True)

    for c in detected.slots:
        poly = approx_poly_mm(c, px_per_mm, seg.approx_eps_mm)
        poly = merge_collinear(poly, seg.angle_merge_deg, seg.gap_merge_mm, px_per_mm)
        add_polyline(msp, to_mm(poly, px_per_mm), "SLOTS", closed=True)

    for c in detected.others:
        poly = approx_poly_mm(c, px_per_mm, seg.approx_eps_mm)
        poly = merge_collinear(poly, seg.angle_merge_deg, seg.gap_merge_mm, px_per_mm)
        add_polyline(msp, to_mm(poly, px_per_mm), "OTHER", closed=True)

    doc.saveas(filename)

# ---------------------------- Visualization --------------------------------

def overlay_contours(img_bgr: np.ndarray, det: Detected) -> np.ndarray:
    out = img_bgr.copy()
    def draw(cnts, color, thick):
        for c in cnts:
            cv2.drawContours(out, [c], -1, color, thick)
    if det.outline is not None:
        cv2.drawContours(out, [det.outline], -1, (0, 255, 0), 3)     # green
    draw(det.holes, (255, 0, 0), 2)       # blue
    draw(det.slots, (0, 165, 255), 2)     # orange
    draw(det.others, (200, 200, 200), 1)  # grey
    return out

# ---------------------------- UI -------------------------------------------

def sidebar(px_per_mm_loaded: float) -> Tuple[PreprocParams, SegParams, float, bool]:
    st.sidebar.markdown("### Scanner Preset")
    preset_name = st.sidebar.selectbox("Preset", list(PRESET_MAP.keys()), index=2)  # default to Flatbed 600 dpi
    p = PRESET_MAP[preset_name]

    st.sidebar.markdown("### Calibration")
    px_per_mm = st.sidebar.number_input(
        "Pixels per millimeter (px/mm)",
        value=float(px_per_mm_loaded), min_value=0.1, max_value=1000.0, step=0.1, format="%.2f"
    )
    if st.sidebar.button("Save Calibration"):
        save_px_per_mm(px_per_mm)
        st.sidebar.success("Saved calibration.json")

    outline_only = st.sidebar.checkbox(
        "Outline-only mode", value=False,
        help="Detect and export only the largest external contour (no holes)."
    )

    with st.sidebar.expander("Advanced", expanded=False):
        st.markdown("**Preprocess**")
        blur = st.slider("Blur ksize", 1, 11, value=p.blur_ksize, step=2)
        clahe = st.slider("CLAHE clip", 0.5, 4.0, value=p.clahe_clip, step=0.1)
        bin_mode = st.selectbox("Edge/Binarize method", ["auto", "canny", "otsu", "adaptive"],
                                index=["auto","canny","otsu","adaptive"].index(p.binarize_mode))
        c_auto = st.checkbox("Auto-tune Canny thresholds", value=p.canny_auto)
        force_otsu = st.checkbox("Force threshold (Otsu)", value=p.force_otsu)
        c_lo = st.slider("Canny low", 1, 200, value=p.canny_low)
        c_hi = st.slider("Canny high", 20, 300, value=p.canny_high)
        m_open = st.slider("Morph open iters", 0, 5, value=p.morph_open)
        m_close = st.slider("Morph close iters", 0, 5, value=p.morph_close)

        p = PreprocParams(
            preset=preset_name, blur_ksize=blur, clahe_clip=clahe,
            canny_low=c_lo, canny_high=c_hi, morph_open=m_open, morph_close=m_close,
            canny_auto=c_auto, force_otsu=force_otsu, otsu_fallback=True, binarize_mode=bin_mode
        )

        st.markdown("---\n**Segmentation / Fitting**")
        eps = st.slider("Approx epsilon (mm)", 0.02, 0.60, value=0.25, step=0.01)
        ang = st.slider("Merge angle (deg)", 1.0, 20.0, value=10.0, step=0.5)
        gap = st.slider("Merge gap (mm)", 0.00, 1.00, value=0.30, step=0.01)
        circ = st.slider("Circle tolerance", 0.02, 0.40, value=0.08, step=0.01)
        min_d = st.slider("Min hole Ø (mm)", 0.5, 5.0, value=1.0, step=0.1)
        min_a = st.slider("Min area (mm²)", 0.1, 10.0, value=2.0, step=0.1)

        seg = SegParams(
            approx_eps_mm=eps, angle_merge_deg=ang, gap_merge_mm=gap,
            circle_tol=circ, min_hole_diam_mm=min_d, min_contour_area_mm2=min_a
        )

    return p, seg, px_per_mm, outline_only

def main():
    st.set_page_config(page_title="Part Scanner", layout="wide")
    st.title("Part to .DXF Scanner")
    st.caption("Calibration ✓  •  Otsu/Adaptive fallbacks ✓  •  Outline-only mode ✓  •  Clean DXF ✓")

    px_per_mm_loaded = load_px_per_mm()

    left, right = st.columns([1, 1])
    with left:
        file = st.file_uploader("Upload scan/photo (PNG/JPG/TIF)",
                                type=["png", "jpg", "jpeg", "tif", "tiff"],
                                accept_multiple_files=False)
        p, seg, px_per_mm, outline_only = sidebar(px_per_mm_loaded)
        process = st.button("Process", type="primary", use_container_width=True, disabled=file is None)
    with right:
        st.markdown("**Legend:** 🟩 Outline  |  🔵 Holes  |  🟠 Slots  |  ⚪ Others")

    if file is None:
        st.info("Upload an image to begin. Try the Flatbed 600 dpi preset for scans.")
        return

    with st.status("Processing…", expanded=False) as status:
        status.update(label="Loading image…")
        img = read_image(file)
        status.update(label="Preprocessing & edges…")
        gray, edges = preprocess(img, p)
        status.update(label="Finding contours…")
        cnts, hier = find_contours(edges, outline_only=outline_only)
        status.update(label="Classifying geometry…")
        det = classify_detected(cnts, hier, px_per_mm, seg) if not outline_only else Detected(
            outline=cnts[select_outline(cnts)] if cnts else None, holes=[], slots=[], others=[]
        )
        status.update(label="Done", state="complete")

    vis1 = np.dstack([gray, gray, gray])
    vis2 = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    vis3 = overlay_contours(img, det)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(to_display(vis1), caption="Contrast-Equalized Grayscale", use_container_width=True)
    with c2:
        st.image(to_display(vis2), caption="Edges/Binary", use_container_width=True)
    with c3:
        st.image(to_display(vis3), caption="Detected (Outline / Holes / Slots / Others)", use_container_width=True)

    # Metrics
    n_holes, n_slots, n_oth = len(det.holes), len(det.slots), len(det.others)
    area_outline = cv2.contourArea(det.outline) if det.outline is not None else 0.0
    mm2_outline = area_outline / (px_per_mm ** 2) if px_per_mm > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Holes", n_holes)
    m2.metric("Slots", n_slots)
    m3.metric("Other", n_oth)
    m4.metric("Outline area (mm²)", f"{mm2_outline:.1f}")

    # Export
    ts = time.strftime("%Y%m%d_%H%M%S")
    dxf_name = f"gasket_{ts}.dxf"
    if st.button("Export DXF", type="secondary", use_container_width=True):
        with st.spinner("Building DXF…"):
            export_dxf(dxf_name, px_per_mm, det, seg)
        with open(dxf_name, "rb") as f:
            st.download_button("Download DXF", f, file_name=dxf_name, mime="application/dxf")
        st.success(f"DXF created: {dxf_name}")

if __name__ == "__main__":
    main()
