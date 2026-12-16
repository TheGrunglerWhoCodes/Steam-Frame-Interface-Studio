# Steam Frame Interface Studio

A **100% in-browser, privacy-first** custom facial interface & magnetic spacer CAD generator for the **Valve Steam Frame**.

Everything runs locally inside your browser using **Pyodide + `manifold-3d` WebAssembly + WebGL2** — **your 3D face scans never leave your device.**

## Features
- **1-Piece TPU** — single seamless watertight STL contoured directly to your 3D face scan.
- **Custom 2-Piece** — rigid carrier (FDM or hollowed MJF PA12) + custom silicone cushion with a 2-part ASA mold and optional fit-check STL.
- **Custom Spacer** — slim magnetic spacer for Valve's unmodified stock facial interface.
- **Multi-Scan Fusion & Alignment** — supports up to 20 `.ply` / `.obj` / `.stl` / `.glb` / `.gltf` scans, automatic RGB + 3D eye-socket pupil detection, and Android / Photogrammetry Known-IPD scale calibration `(beta)`.
- **Real-Time 3D Collision Audit & Auto-Fix** — checks face-to-lens clearance (including Valve's nasal eye-tracking modules), AMVR Prescription Insert V1 clearance, proximity sensor window, and optional Ambilight Pro / Tundra Tracker brow hardware.

## Hosting on GitHub Pages
1. Open **Settings → Pages** in this repository.
2. Under **Build and deployment → Source**, choose **GitHub Actions**.
3. Push to `main` (or trigger **Deploy Steam Frame Interface Studio to GitHub Pages** manually under the **Actions** tab).

## Local Development / Static Preview
```bash
python3 generator/build_gh_pages.py --out-dir _site
python3 -m http.server -d _site 8765 --bind 127.0.0.1
# Open http://127.0.0.1:8765
```

## Reference CAD Attribution
Steam Frame reference meshes in `generator/assets/valve_cad/` (headset preview, optics barrels, eye-tracking modules, proximity window, and facial interface mounting geometry) are derived from Valve's official published Steam Frame CAD release (Valve Corporation).
