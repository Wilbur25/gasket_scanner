import ezdxf
import numpy as np

def _poly_from_contour(cnt_mm):
    pts = cnt_mm.reshape(-1, 2)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])
    return [(float(x), float(y)) for x, y in pts]

def export_dxf(path, outlines, holes, slots, px_per_mm):
    doc = ezdxf.new('R2013')
    for name, color in [("OUTLINE", 1), ("HOLES", 3), ("SLOTS", 5), ("OTHER", 8)]:
        if name not in doc.layers:
            doc.layers.add(name, color=color)

    msp = doc.modelspace()

    # OUTLINES
    for f in outlines:
        cnt_px = f.data
        cnt_mm = (cnt_px.reshape(-1,2) / px_per_mm).astype(np.float64)
        msp.add_lwpolyline(_poly_from_contour(cnt_mm), dxfattribs={'layer': 'OUTLINE', 'closed': True})

    # HOLES
    for f in holes:
        if isinstance(f.data, tuple) and len(f.data) == 3:
            cx, cy, r = f.data
            msp.add_circle((cx/px_per_mm, cy/px_per_mm), r/px_per_mm, dxfattribs={'layer': 'HOLES'})
        else:
            cnt_px = f.data
            cnt_mm = (cnt_px.reshape(-1,2) / px_per_mm).astype(np.float64)
            msp.add_lwpolyline(_poly_from_contour(cnt_mm), dxfattribs={'layer': 'HOLES', 'closed': True})

    # SLOTS
    for f in slots:
        cnt_px = f.data
        cnt_mm = (cnt_px.reshape(-1,2) / px_per_mm).astype(np.float64)
        msp.add_lwpolyline(_poly_from_contour(cnt_mm), dxfattribs={'layer': 'SLOTS', 'closed': True})

    doc.saveas(path)
    return path
