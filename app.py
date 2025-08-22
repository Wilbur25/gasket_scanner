import os
import json
import cv2
import numpy as np
import streamlit as st

from calibration import detect_calibration_square
from detection import detect_features
from dxf_export import export_dxf

# ---- Persistent calibration storage ----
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

# ---- Streamlit UI ----
st.set_page_config(page_title="Automotive Gasket Scanner", layout="wide")
st.title("Automotive Gasket Scanner (Calibrated)")
st.caption("Scan → Calibrate (or load saved) → Detect → Export DXF")

with st.sidebar:
    st.header("Settings")

    saved_pxmm = load_saved_pxmm()
    if saved_pxmm > 0:
        st.write(f"Saved px/mm (from disk): **{saved_pxmm:.3f}**")
    else:
        st.write("No saved px/mm yet.")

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
    epsilon_feature = st.slider("Feature tolerance (mm)", 0.05, 1.00, 0.25, 0.05)

    st.markdown("---")
    st.write("💡 For a given DPI, px/mm = DPI / 25.4. Example: 600 DPI → 23.62 px/mm")

uploaded = st.file_uploader(
    "Upload a scanned image (JPEG/PNG/TIFF). Include the 100×100 mm square if you want automatic calibration.",
    type=["jpg","jpeg","png","tif","tiff"]
)

if not uploaded:
    st.info("Upload a scan to begin. Print the calibration target from `assets/calibration_target.svg` at 100% scale.")
    st.stop()

# ---- Load image ----
file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
if img is None:
    st.error("Could not read image. Please try a different file.")
    st.stop()

# ---- Calibration step ----
st.subheader("1) Calibration")
col1, col2 = st.columns(2)
with col1:
    st.write("Original")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

with st.spinner("Detecting calibration square (you can still use manual px/mm if not found)..."):
    px_per_mm_auto, calib_quad, dbg_cal = detect_calibration_square(img, canny_sigma=canny_sigma)

with col2:
    st.write("Calibration overlay")
    if dbg_cal is not None:
        st.image(cv2.cvtColor(dbg_cal, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

# Decide px/mm using auto first, then manual fallback/saved value
px_per_mm = px_per_mm_auto
if px_per_mm is None or px_per_mm <= 0.0:
    if manual_ppmm > 0:
        st.warning("Auto-calibration not detected. Using manual px/mm value.")
        px_per_mm = manual_ppmm

if px_per_mm is None or px_per_mm <= 0.0:
    st.error("Calibration failed. Either include the 100×100 mm square in the scan or enter a manual px/mm value.")
    st.stop()

st.success(f"Calibration OK → **{px_per_mm:.3f} px/mm** (≈ {px_per_mm*25.4:.1f} px/in)")

# Save current px/mm
colA, colB = st.columns(2)
with colA:
    if st.button("💾 Save this px/mm as default"):
        if save_pxmm(px_per_mm):
            st.success(f"Saved px/mm to {CFG_PATH}")
        else:
            st.error("Failed to save calibration. Check write permissions.")
with colB:
    st.write("Tip: For part-only scans, just enter your saved px/mm next time—no square needed.")

# ---- Feature detection ----
st.subheader("2) Feature Detection")
exclude = None
if calib_quad is not None:
    # Build a contour for the quad to exclude it (prevents exporting the calibration grid/labels)
    exclude = calib_quad.reshape(-1,1,2).astype(np.int32)

result = detect_features(
    img,
    px_per_mm,
    exclude_contour=exclude,
    epsilon_mm_outline=epsilon_outline,
    epsilon_mm_feature=epsilon_feature
)

# Robust guard in case anything unexpected is returned
if not result or len(result) != 5:
    st.error("Feature detection returned an unexpected result. Try adjusting tolerances or re-uploading.")
    st.stop()

outlines, holes, slots, others, overlay = result

st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

st.write("**Detected features**")
c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("Outlines", len(outlines))
with c2: st.metric("Holes", len(holes))
with c3: st.metric("Slots", len(slots))
with c4: st.metric("Other", len(others))

# ---- DXF Export ----
st.subheader("3) Export")
e
