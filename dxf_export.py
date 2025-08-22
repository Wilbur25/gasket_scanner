import ezdxf
import numpy as np
import math

# ---------- basic helpers ----------

def _to_mm(cnt_px, px_per_mm):
    return (cnt_px.reshape(-1, 2) / px_per_mm).astype(np.float64)

def _ensure_closed(pts):
    if len(pts) < 2:
        return pts
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    return pts

def _arc_angles_deg(center, p_start, p_end):
    sx, sy = p_start - center
    ex, ey = p_end - center
    a0 = math.degrees(math.atan2(sy, sx))
    a1 = math.degrees(math.atan2(ey, ex))
    # Normalize to 0..360
    if a0 < 0: a0 += 360
    if a1 < 0: a1 += 360
    return a0, a1

def _circle_fit_kasa(pts):
    """Algebraic circle fit (Kåsa). Returns (cx, cy, r)."""
    x = pts[:, 0]; y = pts[:, 1]
    A = np.c_[2*x, 2*y, np.ones_like(x)]
    b = x*x + y*y
    try:
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c0 = c
    r = math.sqrt(max(c0 + cx*cx + cy*cy, 0.0))
    return np.array([cx, cy]), float(r)

def _max_radial_error(pts, c, r):
    rr = np.linalg.norm(pts - c, axis=1)
    return float(np.max(np.abs(rr - r)))

def _fit_line(pts):
    """Return line unit direction u and a point p0 on line (through first point)."""
    if len(pts) < 2:
        return None
    p0 = pts[0]
    cov = np.cov((pts - pts.mean(0)).T)
    w, v = np.linalg.eigh(cov)
    u = v[:, np.argmax(w)]
    if np.linalg.norm(u) == 0:
        return None
    u = u / np.linalg.norm(u)
    return p0, u

def _max_line_error(pts, p0, u):
    v = pts - p0
    # perpendicular distance magnitude using cross product norm in 2D
    perp = np.abs(v[:,0]*u[1] - v[:,1]*u[0])
    return float(np.max(perp))

# ---------- segmentation (greedy) ----------

def _segment_arc_or_line(pts, arc_tol, line_tol, min_arc_angle_deg=10.0, min_len_mm=0.8):
    """
    Greedy segmentation of a closed contour into ARCs and LINEs.
    Returns list of dicts: {"type": "arc"/"line", "data": ...}
    """
    segs = []
    n = len(pts)
    if n < 3:
        return segs

    i = 0
    pts = pts.copy()

    while i < n-1:
        # try ARC (expand j while within arc_tol)
        best_arc = None
        j = i + 3  # need at least 3 points
        while j < n:
            test = pts[i:j+1]
            cf = _circle_fit_kasa(test)
            if cf is None:
                break
            c, r = cf
            err = _max_radial_error(test, c, r)
            if err <= arc_tol:
                # candidate arc – also require minimum angular span
                a0, a1 = _arc_angles_deg(c, test[0], test[-1])
                # compute central angle CCW
                ang = (a1 - a0) % 360.0
                if ang < min_arc_angle_deg and (360.0 - ang) < min_arc_angle_deg:
                    j += 1
                    continue
                best_arc = (j, c, r, a0, a1, ang)
                j += 1
            else:
                break

        if best_arc:
            j, c, r, a0, a1, ang = best_arc
            segs.append({"type": "arc", "center": c, "r": r, "a0": a0, "a1": a1})
            i = j
            continue

        # try LINE (expand j while within line_tol)
        best_line = None
        j = i + 2
        while j < n:
            test = pts[i:j+1]
            lf = _fit_line(test)
            if lf is None:
                break
            p0, u = lf
            err = _max_line_error(test, p0, u)
            if err <= line_tol:
                # also require min physical length
                length = np.linalg.norm(test[-1] - test[0])
                if length >= min_len_mm:
                    best_line = (j, test[0], test[-1])
                j += 1
            else:
                break

        if best_line:
            j, p_start, p_end = best_line
            segs.append({"type": "line", "p0": p_start, "p1": p_end})
            i = j
            continue

        # fallback: short poly jump
        segs.append({"type": "line", "p0": pts[i], "p1": pts[i+1]})
        i += 1

    return segs

# ---------- export ----------

def _export_segments(msp, pts_mm, layer, arc_tol_mm, line_tol_mm):
    pts_mm = _ensure_closed(pts_mm)
    segs = _segment_arc_or_line(pts_mm, arc_tol=arc_tol_mm, line_tol=line_tol_mm)

    # If segmentation failed badly, just polyline it
    if len(segs) < 2:
        msp.add_lwpolyline([(float(x), float(y)) for x,y in pts_mm], dxfattribs={"layer": layer, "closed": True})
        return

    for s in segs:
        if s["type"] == "arc":
            c = s["center"]; r = s["r"]; a0 = s["a0"]; a1 = s["a1"]
            # DXF ARC draws CCW from start angle to end angle
            msp.add_arc((float(c[0]), float(c[1])), float(r), float(a0), float(a1),
                        dxfattribs={"layer": layer})
        elif s["type"] == "line":
            p0 = s["p0"]; p1 = s["p1"]
            msp.add_line((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])),
                         dxfattribs={"layer": layer})
        else:
            # safety fallback
            msp.add_lwpolyline([(float(x), float(y)) for x,y in pts_mm], dxfattribs={"layer": layer, "closed": True})
            return

def export_dxf(path, outlines, holes, slots, px_per_mm,
               arc_tol_mm=0.25, line_tol_mm=0.15):
    """
    Export with CAD-ready primitives:
      - OUTLINE / SLOTS / OTHER: decomposed into ARCs + LINEs (with fallbacks)
      - HOLES: true CIRCLEs when available, else segmented
    Tolerances are in millimeters.
    """
    doc = ezdxf.new("R2013")
    for name, color in [("OUTLINE", 1), ("HOLES", 3), ("SLOTS", 5), ("OTHER", 8)]:
        if name not in doc.layers:
            doc.layers.add(name, color=color)
    msp = doc.modelspace()

    # OUTLINES
    for f in outlines:
        pts_mm = _to_mm(f.data, px_per_mm)
        _export_segments(msp, pts_mm, "OUTLINE", arc_tol_mm, line_tol_mm)

    # HOLES (prefer circles)
    for f in holes:
        if isinstance(f.data, tuple) and len(f.data) == 3:
            cx, cy, r = f.data
            msp.add_circle((cx/px_per_mm, cy/px_per_mm), r/px_per_mm, dxfattribs={"layer": "HOLES"})
        else:
            pts_mm = _to_mm(f.data, px_per_mm)
            _export_segments(msp, pts_mm, "HOLES", arc_tol_mm, line_tol_mm)

    # SLOTS
    for f in slots:
        pts_mm = _to_mm(f.data, px_per_mm)
        _export_segments(msp, pts_mm, "SLOTS", arc_tol_mm, line_tol_mm)

    doc.saveas(path)
    return path
