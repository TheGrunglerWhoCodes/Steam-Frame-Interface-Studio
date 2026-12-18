# Steam Frame Interface Studio

A **100% in-browser** custom printable facial interface generator for the **Valve Steam Frame**.

https://thegrunglerwhocodes.github.io/Steam-Frame-Interface-Studio/

Everything runs locally inside your browser using **Pyodide + manifold-3d WebAssembly + WebGL2** - **your 3D face scans never leave your device.**

## Features
- **1-Piece TPU** - single seamless watertight STL contoured directly to your 3D face scan, with optional integrated flexible light-blocker flaps and dual-blocker 3D preview.
- **Custom 2-Piece** - rigid carrier (FDM) + custom silicone cushion with a 2-part ASA mold and optional fit-check STL.
- **Custom Spacer** - slim magnetic spacer for Valve's unmodified stock facial interface to attach tundra tracker or other accessories to.
- **Multi-Scan Fusion & Alignment** - supports up to 25 `.ply` / `.obj` / `.stl` / `.glb` / `.gltf` scans on desktop (up to 10 on mobile), automatic sweet-spot tilt balancing, dedicated landmark & IPD verification, and Android / Photogrammetry Known-IPD scale calibration `(beta)`.
- **Real-Time 3D Collision Audit & Auto-Fix** - checks face-to-lens clearance (including Valve's nasal eye-tracking modules), AMVR Prescription Insert V1 clearance, proximity sensor window, hairline/temple-hair guard, and optional Tundra Tracker / Ambilight Pro brow hardware (coming soon).


## Local Development / Static Preview
```bash
python3 generator/build_gh_pages.py --out-dir _site
python3 -m http.server -d _site 8765 --bind 127.0.0.1
# Open http://127.0.0.1:8765
```

## Reference CAD Attribution
Steam Frame reference meshes in `generator/assets/valve_cad/` (headset preview, optics barrels, eye-tracking modules, proximity window, and facial interface mounting geometry) are derived from Valve's official published Steam Frame CAD release (Valve Corporation).
https://gitlab.steamos.cloud/SteamHardware/SteamFrame
