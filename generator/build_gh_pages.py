#!/usr/bin/env python3
"""Assemble the 100% static GitHub Pages bundle for Steam Frame Interface Studio.

Usage:
    python3 generator/build_gh_pages.py --out-dir _site
    python3 -m http.server -d _site 8080

Every file in `_site/` is pure static HTML/JS/CSS/Python/STL - zero backend server
required. Runs 100% locally in the user's browser via Pyodide + manifold-3d WASM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_ROOT = REPO_ROOT / "generator"

# Optional hardware add-on STLs (LED diffusers, Forehead Pod, Tundra mount) are currently
# excluded from the static web bundle until those hardware add-ons are ready to ship.
LOCKED_ACCESSORY_SOURCES: list[tuple[Path, str]] = []

PY_MODULES = [
    "__init__.py",
    "mesh_ops.py",
    "engine.py",
    "face_fusion.py",
    "verify.py",
    "webcam_reconstruct.py",
]

STATIC_FILES = [
    "styles.css",
    "viewer3d.js",
    "bvh_raycaster.js",
    "api_client.js",
    "pyodide_worker.js",
    "manifold_pyodide.py",
    "webcam_scanner.js",
    "app.js",
]


def _copy(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Required site asset missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_static_site(out_dir: Path) -> dict:
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Entry HTML + .nojekyll
    _copy(GEN_ROOT / "static" / "index.html", out_dir / "index.html")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 2. Frontend JS/CSS + Pyodide manifold shim
    for fn in STATIC_FILES:
        _copy(GEN_ROOT / "static" / fn, out_dir / "static" / fn)

    # Manifest of files to mount inside Pyodide's /app/... virtual FS
    mount_files: list[dict[str, str]] = [
        {"src": "static/manifold_pyodide.py", "dst": "generator/static/manifold_pyodide.py"},
    ]

    # 3. Python CAD engine modules
    for fn in PY_MODULES:
        _copy(GEN_ROOT / fn, out_dir / "py" / "generator" / fn)
        mount_files.append({"src": f"py/generator/{fn}", "dst": f"generator/{fn}"})

    # 4. Locked data spec JSON
    _copy(REPO_ROOT / "data" / "tier1_locked_spec.json", out_dir / "assets" / "data" / "tier1_locked_spec.json")
    mount_files.append({"src": "assets/data/tier1_locked_spec.json", "dst": "data/tier1_locked_spec.json"})

    # 5. Vendored Valve CAD assets (headset preview served to WebGL only; CAD meshes mounted into Pyodide)
    valve_src = GEN_ROOT / "assets" / "valve_cad"
    # Pre-bake canonical SG08 station grids (.npz) if missing so WASM & local first-builds skip 6-20s of slicing!
    sg08_cache = valve_src / "sg08_stations_cache.npz"
    if not sg08_cache.exists():
        try:
            import sys
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from generator.engine import bake_sg08_station_cache
            bake_sg08_station_cache(sg08_cache)
        except Exception as exc:
            print(f"Note: skipped SG08 station cache bake ({exc})")

    for p in sorted(valve_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(valve_src).as_posix()
        _copy(p, out_dir / "assets" / "valve_cad" / rel)
        if rel not in ("steam_frame_headset_preview.stl", "head_strap/NG__01.stl", "head_strap/NG__02.stl"):
            mount_files.append({
                "src": f"assets/valve_cad/{rel}",
                "dst": f"generator/assets/valve_cad/{rel}",
            })

    # 6. Locked accessory STLs & templates (diffusers, LightDims, Steam Aero Pod v0.5, Tundra mount)
    #    Listed under lazy_files (~3.7 MB) so browser boot skips them until the user actually enables an add-on!
    lazy_files: list[dict[str, str]] = []
    for folder, fn in LOCKED_ACCESSORY_SOURCES:
        src = GEN_ROOT / "assets" / "locked" / fn
        if not src.exists():
            src = folder / fn
        if not src.exists() and folder.name == "cad_rev6_final":
            src = REPO_ROOT / "outputs" / "cad_rev5_final" / fn
        _copy(src, out_dir / "assets" / "locked" / fn)
        lazy_files.append({
            "src": f"assets/locked/{fn}",
            "dst": f"generator/assets/locked/{fn}",
        })

    # 6b. Lazy-loaded parametric face bases (Google GNM v4 Beta default + FLAME 2023 Open Original fallback)
    #     and self-hosted MediaPipe models - fetched ONLY on demand (only the single selected basis enters RAM!).
    webcam_files: list[dict[str, str]] = []
    wc_src_dir = GEN_ROOT / "assets" / "webcam_scanner"
    if wc_src_dir.exists():
        has_gnm = (wc_src_dir / "gnm_face_basis.npz").exists()
        has_flame = (wc_src_dir / "flame_face_basis.npz").exists()
        skip_legacy = {"ict_face_basis.npz", "ICT_FACEKIT_LICENSE.txt", "ICT_FACEKIT_CREDITS.md"} if (has_gnm or has_flame) else set()
        basis_models = {
            "gnm_face_basis.npz": "gnm",
            "flame_face_basis.npz": "flame",
            "ict_face_basis.npz": "ict",
        }
        for p in sorted(wc_src_dir.iterdir()):
            if not p.is_file() or p.name in skip_legacy:
                continue
            _copy(p, out_dir / "assets" / "webcam_scanner" / p.name)
            if p.name in basis_models:
                webcam_files.append({
                    "model": basis_models[p.name],
                    "src": f"assets/webcam_scanner/{p.name}",
                    "dst": f"generator/assets/webcam_scanner/{p.name}",
                })

    # 7. Bundle pure-Python `trimesh` package into a single compressed zip (~580 KB)
    #    so Pyodide never depends on micropip or PyPI at runtime!
    import importlib.util as _importlib_util
    _tm_spec = _importlib_util.find_spec("trimesh")
    if _tm_spec is None or not _tm_spec.submodule_search_locations:
        raise RuntimeError("Pure-Python 'trimesh' package must be installed to bundle trimesh_pkg.zip")
    tm_root = Path(next(iter(_tm_spec.submodule_search_locations))).resolve()
    tm_zip = out_dir / "assets" / "trimesh_pkg.zip"
    tm_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tm_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(tm_root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            zf.write(p, arcname="trimesh/" + p.relative_to(tm_root).as_posix())
    mount_files.append({"src": "assets/trimesh_pkg.zip", "dst": "trimesh_pkg.zip"})

    # Compute content hash over all Python, JS & CSS files so returning visitors NEVER get stale caches!
    h = hashlib.sha256()
    for item in mount_files:
        if item["src"].endswith(".py"):
            h.update((out_dir / item["src"]).read_bytes())
    for fn in STATIC_FILES:
        h.update((out_dir / "static" / fn).read_bytes())
    for item in webcam_files:
        h.update((out_dir / item["src"]).read_bytes())
    build_id = h.hexdigest()[:12]

    # Stamp ?v=<build_id> into built index.html & static ES modules so GitHub Pages pushes take effect immediately
    idx_path = out_dir / "index.html"
    idx_txt = idx_path.read_text(encoding="utf-8")
    idx_txt = idx_txt.replace('./static/styles.css"', f'./static/styles.css?v={build_id}"')
    idx_txt = idx_txt.replace('./static/app.js"', f'./static/app.js?v={build_id}"')
    idx_path.write_text(idx_txt, encoding="utf-8")

    app_js_path = out_dir / "static" / "app.js"
    app_js_txt = app_js_path.read_text(encoding="utf-8")
    app_js_txt = app_js_txt.replace('./viewer3d.js"', f'./viewer3d.js?v={build_id}"')
    app_js_txt = app_js_txt.replace('./api_client.js"', f'./api_client.js?v={build_id}"')
    app_js_txt = app_js_txt.replace('./webcam_scanner.js"', f'./webcam_scanner.js?v={build_id}"')
    app_js_path.write_text(app_js_txt, encoding="utf-8")

    api_js_path = out_dir / "static" / "api_client.js"
    api_js_txt = api_js_path.read_text(encoding="utf-8")
    import re as _re
    api_js_txt = _re.sub(r'\./pyodide_worker\.js(\?v=[^"]*)?', f'./pyodide_worker.js?v={build_id}', api_js_txt)
    api_js_path.write_text(api_js_txt, encoding="utf-8")

    worker_js_path = out_dir / "static" / "pyodide_worker.js"
    worker_js_txt = worker_js_path.read_text(encoding="utf-8")
    worker_js_txt = worker_js_txt.replace('./bvh_raycaster.js"', f'./bvh_raycaster.js?v={build_id}"')
    worker_js_path.write_text(worker_js_txt, encoding="utf-8")

    manifest = {
        "schema": 2,
        "build_id": build_id,
        "files": mount_files,
        "lazy_files": lazy_files,
        "webcam_files": webcam_files,
    }
    (out_dir / "web_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    summary = {
        "out_dir": str(out_dir),
        "total_files": sum(1 for p in out_dir.rglob("*") if p.is_file()),
        "mounted_worker_files": len(mount_files),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build static GitHub Pages site for Steam Frame Interface Studio")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "_site")
    args = parser.parse_args()
    build_static_site(args.out_dir)


if __name__ == "__main__":
    main()
