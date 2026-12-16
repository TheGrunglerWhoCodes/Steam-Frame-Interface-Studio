# Steam Frame Ambilight Pro — Custom & Generic Facial Interface Generator

A **100% local, privacy-first** parametric CAD Studio (Web UI + Headless CLI) that lets anyone generate custom face-fitted Valve Steam Frame gaskets OR default stock-shape Ambilight facial interfaces — with multi-scan averaging, independent hardware toggles, customizable pegs/magnets, and an interactive **3D viewer with pulsing red collision conflict highlighting**.

---

## Quick Start (1-Command Local Web UI)

From the repository root:

```bash
.venv/bin/python -m generator.app --port 5050
```

Then open **`http://127.0.0.1:5050`** in your browser.
All face scans and generated STLs stay **100% on your local machine** — zero cloud upload.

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
1. **Custom 1-Piece TPU (`custom_1piece_tpu`):** Single seamless watertight custom face-scan gasket (`gasket_1piece_tpu.stl`) — just print in Foaming TPU or 85A–95A TPU, drop in 6 magnets, and snap on! Works both as a pure comfort gasket (add-ons OFF) or with Ambilight add-ons ON.
2. **Custom 2-Piece (`custom_face`):** Upload 1 to N face scans (`.ply`, `.obj`, `.stl`, `.glb` from iPhone HEGE, EM3D, Polycam, Bellus3D, etc.). Automatically detects units (`m / cm / mm`), ICP-aligns and averages multiple scans with outlier rejection, lets you verify `Left Pupil`, `Right Pupil`, and `Nose Tip` directly in 3D, and builds a custom-contoured 2-piece Carrier + Silicone/TPU Cushion (+ optional 2-part ASA Silicone Mold & 1-piece Fit-Check Ring).
3. **Stock Cushion Magnetic Spacer (`stock_spacer`):** Default `8.0 mm` straight-Z magnetic spacer that sandwiches between the Valve Steam Frame headset and Valve's **100% unmodified stock facial interface** — no face scan or cushion fabrication required.
4. **Stock-Shape 2-Piece Kit (`stock_2piece`):** Default left-right symmetric Valve stock-contour 2-piece Carrier + Silicone/TPU Cushion (+ optional 2-part ASA Mold).

### 3 Independent Hardware Feature Toggles (Mix & Match on Any Mode!)
- **LED Array Cradles:** Exact locked Flex Wing v0.5 cradles with the **open-top eye-side lay-in U-notch** (`v = 6.9..19.9 mm`) so assembled PCBs + JST-SH connectors lay straight in. Automatically bundles locked SLS PA12 diffusers & LightDims cut templates into the ZIP!
- **Wire Routing & Brow Chutes:** Recessed rear-brow JST-SH 4-pin wire channels + zero-unpinning vertical top-brow drop-in chutes (`X = ±13.80 mm`), mathematically guarded against front-plate breakthrough.
- **Forehead Pod Brow Mount Saddle:** Flat `Y = 54.50 mm` brow seating saddle + `2× M2×2×3.2 mm OD` brass heat-set insert pockets at **`X = ±7.50 mm, Z = 14.50 mm` (`15.00 mm` exact standardized spacing)** (`Ø2.85` FDM / `Ø2.95` MJF PA12). Automatically bundles v0.5 XIAO Forehead Pod STLs (and optional Tundra Tracker brow mount) into the ZIP!

### Full Customization
- **Attachment:** Blind double-45° Mushroom Pegs (`8/10/12` pegs; `Standard 3.2/4.6`, `Compact 2.8/4.0`, `Low-Profile 2.6/3.6`, or exact custom dimensions) **OR** Pegless Velcro-ready flat mating face.
- **Print Targets:** Home FDM solid (for 15–20% gyroid PETG/ASA), MJF PA12 hollowed (`2.0 mm` uniform walls + mirror-symmetric hidden powder drains), or Both.
- **Magnets:** `Ø5×2`, `Ø5×3`, `Ø6×2`, `Ø7×2 OEM`, or custom diameter/depth.

---

## Interactive 3D Viewer & Collision Conflict Highlighting

Every build automatically runs real-geometry `manifold3d` + `Open3D` collision checks against:
- Valve bare optics (`ETS` barrels & skirts) and AMVR v1 prescription inserts across `58–72 mm` IPD
- Center proximity sensor (`PROX_WINDOW__01`)
- Your placed face scan (nose, brow, temples, eyelashes) vs. lenses, AMVR inserts, and LED wings
- Locked Flex Wing v0.5 open-top lay-in path & diffusers, Forehead Pod v0.5 base, and JST-SH drop-in chutes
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
  --peg-preset compact \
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
