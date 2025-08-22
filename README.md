# Automotive Gasket Scanner (Calibrated)

This is a minimal, working scaffold for a scanner-to-DXF pipeline targeted at automotive gaskets.
It includes:

- **Calibration** from a printed 100 mm × 100 mm square (calibration target included as SVG).
- **Automatic scale**: computes pixels-per-millimeter (px/mm).
- **Feature detection**: outer gasket outline, circular holes, elongated slots (basic heuristic to start).
- **DXF export** with layers: OUTLINE, HOLES, SLOTS, REFERENCE.
- **Streamlit UI** for interactive preview and export.

> Print the calibration target at **100% scale (no scaling)**. Place it in the scan area along with your gasket.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Workflow

1. Print `assets/calibration_target.svg` at 100% (A4/Letter OK as long as the square is 100 mm × 100 mm).
2. Scan your gasket with the printed target in the same image (flatbed scanner recommended).
3. In the app:
   - Upload the scan
   - Run **Calibrate**. If detection fails, set manual DPI (px/mm) under Settings.
   - Inspect detected features (outline, holes, slots).
   - Export as DXF.

## Notes

- The current slot detection is heuristic (elongated + rounded ends inference). You can tighten it using Shapely moments or fit two circles + a rectangle.
- The outline vs. cutouts uses contour hierarchy. If your scan has noisy edges, increase blur or Canny thresholds.
- Any geometry is stored in mm using the calibration scale.
- DXF export uses polylines for outlines/slots and true circles for holes.

## Roadmap

- Robust fiducial detection (e.g., ArUco or dedicated corner markers).
- Bolt circle pattern recognition.
- Curve smoothing and tolerance controls per manufacturing method.
- JSON sidecar export with metadata (material thickness, cutter kerf, etc.).
