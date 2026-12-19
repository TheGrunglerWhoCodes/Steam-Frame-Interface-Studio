# Steam Frame Interface Studio - Custom & Generic Facial Interface Generator

A **privacy-first** parametric CAD Studio (100% in-browser GitHub Pages app, local Flask Web UI, and headless CLI) that lets anyone generate custom face-fitted Valve Steam Frame facial interfaces OR stock-cushion magnetic spacers - with multi-scan averaging, an optional webcam 3D face scanner, configurable hardware/fit options, and an interactive **3D viewer with pulsing red collision conflict highlighting**.

---

## Quick Start (1-Command Local Web UI)

From the repository root:

```bash
.venv/bin/python -m generator.app --port 5050
```

Then open **`http://127.0.0.1:5050`** in your browser.
All face scans and generated STLs stay **100% on your local machine** - zero cloud upload.

## GitHub Pages Hosting (Zero-Download Browser Version)

Steam Frame Interface Studio also runs **100% client-side on GitHub Pages** (no Python install, no backend server, face scans never leave the user's browser) using **Pyodide + `manifold-3d` WebAssembly + a zero-dependency JS BVH raycaster** in a Web Worker.

- **Automatic Deploy:** Push to `main` and enable **Settings → Pages → Source: GitHub Actions**. The workflow at `.github/workflows/deploy-pages.yml` builds `_site/` via `generator/build_gh_pages.py` and publishes it directly to GitHub Pages.
- **Test the exact static site locally:**
  ```bash
  python3 generator/build_gh_pages.py --out-dir _site
  python3 -m http.server -d _site 8080
  # Open http://127.0.0.1:8080 (runs pure in-browser WASM mode!)
  ```

---

## What It Generates

### 4 Base Build Types
1. **Custom 1-Piece TPU (`custom_1piece_tpu`):** Single seamless watertight custom face-scan gasket (`gasket_1piece_tpu.stl`) - just print in Foaming TPU or 85A–95A TPU, drop in 6 magnets, and snap on! Works standalone as a pure comfort gasket (with optional integrated nose light-blocker flaps) or with optional brow/hardware add-ons enabled.
2. **Custom 2-Piece (`custom_face`):** Upload 1 to N face scans (`.ply`, `.obj`, `.stl`, `.glb`/`.gltf` from iPhone **Heges**, EM3D, Polycam, etc., or capture one with the built-in webcam scanner). Automatically detects units (`m / cm / mm`), ICP-aligns and averages multiple scans with outlier rejection, lets you verify `Left Pupil`, `Right Pupil`, and `Nose Tip` directly in 3D, and builds a custom-contoured 2-piece Carrier + Silicone/TPU Cushion (+ optional 2-part ASA Silicone Mold & 1-piece Fit-Check Ring).
3. **Stock Cushion Magnetic Spacer (`stock_spacer`):** Default `8.0 mm` straight-Z magnetic spacer that sandwiches between the Valve Steam Frame headset and Valve's **100% unmodified stock facial interface** - no face scan or cushion fabrication required.
4. **Stock-Shape 2-Piece Kit (`stock_2piece`):** Default left-right symmetric Valve stock-contour 2-piece Carrier + Silicone/TPU Cushion (+ optional 2-part ASA Mold).

### Independent Hardware Feature Toggles (CLI / Engine; Subset Exposed in Web UI)
- **Tundra Tracker Brow Mount:** Flat `Y = 54.50 mm` brow seating saddle + `2× M2` brow mount bores (`heatset` or `selftap`) at **`X = ±7.50 mm, Z = 14.50 mm` (`15.00 mm` exact standardized Rev 6 spacing)**. Supported in engine/CLI; accessory STLs are excluded from the static web bundle while add-on packaging is finalized.
- **AMVR Prescription Insert Clearance:** Enforces optical clearance checks against AMVR v1 Rx inserts across `58–72 mm` IPD.
- **Optional LED Wing Cradles, Wire Routing & Forehead Pod Mount (Engine / CLI):** Support for open-top lay-in LED wing cradles (`v = 6.9..19.9 mm`), recessed rear-brow JST-SH wire channels/chutes (`X = ±13.80 mm`), and the `15.00 mm` Forehead Pod saddle (`Y = 54.50 mm`) remains available in `generator/engine.py` and `generator/cli.py`, though these hardware add-on STLs are currently omitted from the static GitHub Pages bundle until the hardware is finalized.

### Full Customization
- **Attachment:** Blind double-45° Mushroom Pegs (`8/10/12` pegs; `Standard 3.2/4.6`, `FDM Reinforced 3.8/5.4`, `Heavy Duty 4.4/6.2`, or exact custom dimensions) **OR** Pegless Velcro-ready flat mating face.
- **Print Targets:** Home FDM solid (for 15–20% gyroid PETG/ASA), MJF PA12 hollowed (`2.0 mm` uniform walls + mirror-symmetric hidden powder drains), or Both.
- **Magnets:** `Ø5×2`, `Ø5×3`, `Ø6×2`, `Ø7×2 OEM`, or custom diameter/depth.
- **Printability Options:** Magnet fit tolerance (`tight` / `standard` / `loose`), mesh export quality (`fast` / `standard` / `ultra`), auto-orient STLs top-brow-down for slicers, and optional flat top print-bed face.

---

## Interactive 3D Viewer & Collision Conflict Highlighting

Every build automatically runs real-geometry `manifold3d` + `Open3D` (local) / JS BVH raycaster (browser WASM) collision checks against:
- Valve bare optics (`ETS` barrels & skirts) and AMVR v1 prescription inserts across `58–72 mm` IPD
- Center proximity sensor (`PROX_WINDOW__01`)
- Your placed face scan (nose, brow, temples, eyelashes) vs. lenses, AMVR inserts, and optional LED wings
- Optional locked accessory fits (LED diffusers, open-top lay-in path, Forehead Pod base, Tundra brow mount, and JST-SH drop-in chutes when enabled with local assets)
- Unmodified stock facial interface straight-pull (`-Z`) fit & front/rear magnet pocket wall separation (spacer mode)
- Full 209-part Valve Steam Frame chassis CAD (automatically enabled if extracted via `extract_valve_cad.py`)

Any detected collision exports its exact **3D boolean intersection mesh** (`conflicts/conflict_*.stl`) and renders it in **pulsing bright red** in the 3D viewer (with an **X-Ray Conflicts** toggle so internal overlaps shine right through solid walls). Clicking any conflict card zooms the 3D camera straight to it and shows an actionable fix hint.

---

## Headless CLI Usage

```bash
# Custom face-fitted 2-piece gasket averaging 2 scans:
.venv/bin/python -m generator.cli \
  --mode custom_face \
  --scans scan1.ply scan2.ply \
  --peg-preset fdm_strong \
  --out-dir outputs/my_custom_gasket

# Default 8.0 mm stock-cushion spacer with ONLY Forehead Pod Mount enabled:
.venv/bin/python -m generator.cli \
  --mode stock_spacer \
  --no-led-cradles --no-wire-routing --pod-mount \
  --out-dir outputs/pod_only_spacer

# Default stock-shape 2-piece kit, pegless Velcro-ready:
.venv/bin/python -m generator.cli \
  --mode stock_2piece \
  --peg-mode velcro_pegless \
  --out-dir outputs/stock_velcro
```

---

## Optional: Importing Valve's Official Full STEP Files

Minimal reference meshes (`SOFT_GOODS__07/08`, `ETS` optics, `PROX_WINDOW`, `magnets.json`) are vendored in `generator/assets/valve_cad/` for zero-setup turnkey use. To also run full 209-part Valve chassis collision auditing, download Valve's official Steam Frame STEP files and run:

```bash
.venv/bin/python -m generator.extract_valve_cad \
  --head-strap Valve_Steam_frame_head_strap_20260320.stp \
  --core Valve_Steam_frame_core_module_20260320.stp \
  --out-dir generator/assets/valve_cad_full
```

---

## Built-In Webcam 3D Face Scanner (100% Browser-RAM Privacy)

No iPhone TrueDepth camera is required. Step 2 includes an optional **Webcam 3D Face Scanner** that runs **100% inside the user's browser RAM** (zero video frames, landmarks, or face meshes are ever uploaded or persisted externally; all camera streams stop immediately after capture and buffers are cleared when the tab closes):

1. **Metric Forehead Card Calibration:** Press any standard **ISO/IEC 7810 ID-1** card (`85.60 × 53.98 × 0.76 mm`, `3.18 mm` corner radius - gift card, library card, transit card, or blank card back) flat against the center of your forehead. Motion-gated multi-frame averaging and sub-pixel straight-edge RANSAC snapping anchor real-world millimeter scale directly inside the bundle adjustment solver.
2. **Guided Multi-Angle Head Turn:** Captures 9 poses (Front, `±22°`, `±38°`, `±50°` yaw, Up/Down pitch) using local MediaPipe 478-point facial landmarks + iris tracking and upper-face profile silhouettes.
3. **In-Browser 3DMM Bundle Adjustment:** Jointly solves head poses, camera focal length, global metric scale, and 45 **Google GNM v4** identity shape components via SciPy `least_squares` (`trf` / `soft_l1`) inside Pyodide WASM, then immediately drops cached basis matrices before CAD generation to preserve mobile/Safari RAM.

---

## Credits & Third-Party Open-Source Attributions

The **Webcam 3D Face Scanner** and browser-based CAD studio build directly on the following open-source models, datasets, libraries, and published methods. Thank you to all of their authors and maintainers:

| Component | Authors / Maintainers | License | How It Is Used | Direct Links |
| --- | --- | --- | --- | --- |
| **Google GNM v4 (Generative aNthropometric Model)** | Google LLC (`google/GNM`, `google/gnm-v4`) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Default (**Beta**) parametric 3D head/face identity shape basis (`gnm_head.npz`, top 60 exterior head/skin identity PCA modes converted to `generator/assets/webcam_scanner/gnm_face_basis.npz`, with teeth/tongue/mouth-sock and rear eyeballs stripped and exact front cornea caps retained). See bundled [`GNM_V4_APACHE_LICENSE.txt`](assets/webcam_scanner/GNM_V4_APACHE_LICENSE.txt). | [GNM GitHub](https://github.com/google/GNM) • [GNM Project Page](https://google.github.io/GNM/) • [Hugging Face `google/gnm-v4`](https://huggingface.co/google/gnm-v4) |
| **FLAME 2023 Open** *(Original fallback)* | Tianye Li, Timo Bolkart, Michael J. Black, Hao Li, Javier Romero - *Max Planck Institute for Intelligent Systems (MPI-IS)* | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) ([Model License](https://flame.is.tue.mpg.de/modellicense.html)) | Optional (**Original**) fallback parametric 3D head/face identity shape basis (`flame2023_Open.pkl` -> `generator/assets/webcam_scanner/flame_face_basis.npz`, lazy-loaded only if selected). See bundled [`FLAME2023_OPEN_LICENSE.txt`](assets/webcam_scanner/FLAME2023_OPEN_LICENSE.txt). | [FLAME Project Page](https://flame.is.tue.mpg.de/) • [Paper (SIGGRAPH Asia 2017)](https://doi.org/10.1145/3130800.3130813) |
| **Google MediaPipe Tasks Vision** (`@mediapipe/tasks-vision`, `FaceLandmarker`, `SelfieSegmenter`, `canonical_face_model.obj`) | Google AI Edge / MediaPipe Team | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Self-hosted `face_landmarker.task` (478 facial + iris landmarks), `selfie_segmenter.tflite` (upper-face profile silhouettes), WASM runtime (`@mediapipe/tasks-vision@0.10.18`), and `canonical_face_model.obj` for outer-face landmark surface mapping. | [MediaPipe GitHub](https://github.com/google-ai-edge/mediapipe) • [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) • [Image Segmenter](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) • [npm Package](https://www.npmjs.com/package/@mediapipe/tasks-vision) • [Canonical Face OBJ](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj) |
| **USC ICT-FaceKit** *(legacy / optional fallback)* | Vision & Graphics Lab, USC Institute for Creative Technologies | [MIT](https://opensource.org/licenses/MIT) | Original prototyping 3DMM basis and optional fallback builder (`generator/build_webcam_basis.py`). See [`ICT_FACEKIT_LICENSE.txt`](assets/webcam_scanner/ICT_FACEKIT_LICENSE.txt) and [`ICT_FACEKIT_CREDITS.md`](assets/webcam_scanner/ICT_FACEKIT_CREDITS.md). | [ICT-FaceKit GitHub](https://github.com/FacewareTech/ICT-FaceKit) • [USC ICT VGL](https://vgl.ict.usc.edu/) |
| **Pyodide** | Pyodide Contributors | [MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/) | In-browser Python WebAssembly runtime (`v0.27.5`) executing both the webcam 3D reconstruction solver and CAD generator in a Web Worker. | [Pyodide Website](https://pyodide.org/) • [GitHub](https://github.com/pyodide/pyodide) |
| **NumPy & SciPy** | NumPy & SciPy Developers | [BSD-3-Clause](https://opensource.org/licenses/BSD-3-Clause) | Multi-view non-linear least-squares bundle adjustment (`scipy.optimize.least_squares`), 3D rotations (`scipy.spatial.transform.Rotation`), KD-trees (`cKDTree`), and Thin-Plate Spline landmark mapping (`RBFInterpolator`). | [NumPy](https://numpy.org/) • [SciPy](https://scipy.org/) • [SciPy GitHub](https://github.com/scipy/scipy) |
| **Manifold (`manifold-3d`)** | Emmett Lalish & Manifold Contributors | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | Guaranteed-watertight 3D boolean CSG kernel (`manifold-3d@3.0.0` WASM & Python) for custom facial gasket generation and collision auditing. | [Manifold GitHub](https://github.com/elalish/manifold) |
| **Trimesh** | Michael Dawson-Haggerty & Contributors | [MIT](https://opensource.org/licenses/MIT) | Mesh I/O, cross-section slicing, and connected-component geometry cleanup. | [Trimesh GitHub](https://github.com/mikedh/trimesh) |

### Academic & Technical References

- **Google GNM v4:** Google LLC, *GNM: Generative aNthropometric Model*, Apache-2.0, [https://github.com/google/GNM](https://github.com/google/GNM) / [https://google.github.io/GNM/](https://google.github.io/GNM/).
- **Planar Camera Calibration:** Z. Zhang, *"A Flexible New Technique for Camera Calibration,"* IEEE TPAMI, 2000. DOI: [10.1109/34.888718](https://doi.org/10.1109/34.888718)
- **Similarity Alignment:** S. Umeyama, *"Least-Squares Estimation of Transformation Parameters Between Two Point Patterns,"* IEEE TPAMI, 1991. DOI: [10.1109/34.88573](https://doi.org/10.1109/34.88573)
- **Card Reference Standard:** [ISO/IEC 7810 ID-1](https://www.iso.org/standard/70483.html) (`85.60 × 53.98 × 0.76 mm`, `3.18 mm` corner radius).
