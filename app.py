import os, json, traceback
import cv2
import numpy as np
import streamlit as st

# --- quick heartbeat so the page never shows blank ---
st.set_page_config(page_title="Automotive Gasket Scanner", layout="wide")
st.write("✅ app.py started")

# --- local imports with error boxes instead of silent crashes ---
def errbox(prefix, e):
    st.error(f"{prefix}: {e}")
    st.code("".join(traceback.format_exc()), language="text")

try:
    from calibration import detect_calibration_square
    from detection import detect_features
    from dxf_export import export_dxf
except Exception as e:
    errbox("Module import failed", e)
    st.stop()

# ---------- Persistent calibration ----------
CFG_PATH = "calibration.json"

def load_saved_pxmm() -> float:
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, "r") as f:
                data = json.load(f)
            return float(data.get("px_per_mm", 0.0))
        except Exception:
            return 0.0
    return 0.0

def save_pxmm(px_per_mm: float) -> bool:
    try:
        with open(CFG_PATH, "w") as f:
            json.dump({"px_per_mm": float(px_per_mm)}, f, indent=2)
        return True
    except Exception:
        return False

# ---------- UI ----------
st.title("Automotive Gasket Scanner (Calibrated)")
st.caption("Scan → Calibrate (or load saved) → Detect → Export DXF")

with st.sidebar:
    st.header("Settings")

    saved_pxmm = load_saved_pxmm()
    st.write(f"Saved px/mm (from disk): **{saved_pxmm:.3f}**" if saved_pxmm else "No saved px/mm yet.")

    manual_ppmm = st.number_input(
        "Manual pixels per mm (fallback / for part-only scans)",
        min_value=0.0,
        value=float(saved_pxmm) if saved_pxmm else 0.0,
        step=0.01,
        help="Use this when scanning parts without the calibration square. "
             "px/mm = DPI / 25.4 (e.g., 600 DPI → 23.62)"
    )
    canny_sigma = st.slider("Auto Canny sigma", 0.10, 0.50, 0.33, 0.01)

    st.markdown("---")
    st.subheader("Geometry tuning")
    epsilon_outline = st.slider("Outline tolerance (mm)", 0.05, 1.00, 0.35, 0.05,
                                help="Smaller = tighter fit; larger = fewer nodes")
    epsilon_feature = st.slider("Feature tolerance (mm)", 0.05, 1.00, 0.25, 0.05,
                                help="Used for slots/other cutouts")
    smooth_outline = st.slider("Outline smoothing (iterations)", 0, 6, 3, 1,
                               help="Chaikin smoothing passes on the outline")
    smooth_feature = st.slider("Feature smoothing (iterations)", 0, 6, 2, 1,
                               help="Chaikin smoothing passes on holes/slots/cutouts")
    circle_snap = st.slider("Circle snap circularity", 0.70, 0.98, 0.86, 0.01,
                            help="Higher = must be more round to convert to a true DXF circle")

    st.markdown("---")
    st.subheader("CAD export fitting")
    arc_tol = st.slider("Arc fitting tolerance (mm)", 0.05, 1.00, 0.25, 0.05,
                        help="Max radial error allowed when replacing segments with DXF arcs")
    line_tol = st.slider("Line fitting tolerance (mm)", 0.05, 1.00, 0.15, 0.05,
                         help="Max perpendicular error allowed for DXF lines")

    st.markdown("---")
    st.write("💡 For a given DPI, px/mm = DPI / 25.4. Example: 600 DPI → 23.62 px/mm")

uploaded = st.file_uploader(
    "Upload a scanned image (JPEG/PNG/TIFF). Include the 100×100 mm square if you want automatic calibration.",
    type=["jpg","jpeg","png","tif","tiff"]
)

if not uploaded:
    st.info("Upload a scan to begin. Print the calibration target from `assets/calibration_target.svg` at 100% scale.")
    st.stop()

# ---------- Load image (with guard) ----------
try:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    assert img is not None, "cv2.imdecode returned None"
except Exception as e:
    errbox("Image decode failed", e)
    st.stop()

# ---------- Calibration (guarded, never blank) ----------
st.subheader("1) Calibration")
col1, col2 = st.columns(2)
with col1:
    st.write("Original")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

px_per_mm = None
calib_quad = None
dbg_cal = None

try:
    with st.spinner("Detecting calibration square (you can still use manual px/mm if not found)..."):
        px_per_mm_auto, calib_quad, dbg_cal = detect_calibration_square(img, canny_sigma=canny_sigma)
    with col2:
        st.write("Calibration overlay")
        if dbg_cal is not None:
            st.image(cv2.cvtColor(dbg_cal, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

    if px_per_mm_auto and px_per_mm_auto > 0:
        px_per_mm = px_per_mm_auto
        st.success(f"Calibration OK → **{px_per_mm:.3f} px/mm** (≈ {px_per_mm*25.4:.1f} px/in)")
    elif manual_ppmm > 0:
        px_per_mm = manual_ppmm
        st.warning("Auto-calibration not detected. Using manual px/mm value.")
    else:
        st.error("Calibration failed. Either include the 100×100 mm square in the scan or enter a manual px/mm value.")
        st.stop()
except Exception as e:
    errbox("Calibration crashed", e)
    if manual_ppmm > 0:
        px_per_mm = manual_ppmm
        st.warning("Falling back to manual px/mm.")
    else:
        st.stop()

# Save current px/mm
colA, colB = st.columns(2)
with colA:
    if st.button("💾 Save this px/mm as default"):
        st.success(f"Saved px/mm to {CFG_PATH}") if save_pxmm(px_per_mm) else st.error("Failed to save calibration.")
with colB:
    st.write("Tip: For part-only scans, just enter your saved px/mm next time—no square needed.")

# ---------- Feature detection (guarded) ----------
st.subheader("2) Feature Detection")
exclude = None
try:
    if calib_quad is not None:
        exclude = calib_quad.reshape(-1,1,2).astype(np.int32)
except Exception as e:
    errbox("Failed to build calibration mask", e)

try:
    result = detect_features(
        img,
        px_per_mm,
        exclude_contour=exclude,
        epsilon_mm_outline=epsilon_outline,
        epsilon_mm_feature=epsilon_feature,
        smooth_iters_outline=smooth_outline,
        smooth_iters_feature=smooth_feature,
        circle_circularity=circle_snap
    )
    assert result and len(result) == 5, "detect_features returned unexpected result"
    outlines, holes, slots, others, overlay = result
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Outlines", len(outlines))
    with c2: st.metric("Holes", len(holes))
    with c3: st.metric("Slots", len(slots))
    with c4: st.metric("Other", len(others))
except Exception as e:
    errbox("Detection crashed", e)
    st.stop()

# ---------- DXF Export (guarded) ----------
st.subheader("3) Export")
export_name = st.text_input("DXF filename", value="gasket_export.dxf")

if st.button("Export DXF"):
    try:
        path = export_dxf(
            export_name,
            outlines, holes, slots,
            px_per_mm,
            arc_tol_mm=arc_tol,
            line_tol_mm=line_tol
        )
        with open(path, "rb") as f:
            st.download_button("Download DXF", data=f, file_name=export_name, mime="application/dxf")
        st.success(f"DXF exported: {export_name}")
    except Exception as e:
        errbox("Export failed", e)
