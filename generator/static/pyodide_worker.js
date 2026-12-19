/**
 * Steam Frame Interface Studio - Browser Pyodide + manifold-3d WASM Web Worker.
 *
 * Runs the exact same Python CAD engine (`generator/engine.py`, `face_fusion.py`, `verify.py`)
 * 100% locally inside the user's browser with zero backend server and zero face-scan upload.
 */
import { createBvhBridge } from "./bvh_raycaster.js";

const PYODIDE_VERSION = "0.27.5";
const PYODIDE_CDN = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const MANIFOLD_BASE = "https://cdn.jsdelivr.net/npm/manifold-3d@3.0.0/";
const MANIFOLD_CDN = `${MANIFOLD_BASE}manifold.js`;

let pyodide = null;
let ready = false;
let baseUrl = "./";
let lazyFilesManifest = [];
let lazyAccessoriesMounted = false;
let webcamFilesManifest = [];
let skimageLoaded = false;

function emitStatus(stage, pct) {
  self.postMessage({ type: "init_progress", stage, pct });
}

function createManifoldHelper(wasm) {
  const { Manifold, CrossSection, Mesh } = wasm;

  function toF32(buf) {
    if (buf instanceof Float32Array) return buf;
    if (typeof buf.toJs === "function") {
      const v = buf.toJs({ create_proxies: false });
      return v instanceof Float32Array ? v : new Float32Array(v);
    }
    return new Float32Array(buf);
  }

  function toF64(buf) {
    if (buf instanceof Float64Array) return buf;
    if (typeof buf.toJs === "function") {
      const v = buf.toJs({ create_proxies: false });
      return v instanceof Float64Array ? v : new Float64Array(v);
    }
    return new Float64Array(buf);
  }

  function toU32(buf) {
    if (buf instanceof Uint32Array) return buf;
    if (typeof buf.toJs === "function") {
      const v = buf.toJs({ create_proxies: false });
      return v instanceof Uint32Array ? v : new Uint32Array(v);
    }
    return new Uint32Array(buf);
  }

  function toI32(buf) {
    if (buf instanceof Int32Array) return buf;
    if (typeof buf.toJs === "function") {
      const v = buf.toJs({ create_proxies: false });
      return v instanceof Int32Array ? v : new Int32Array(v);
    }
    return new Int32Array(buf);
  }

  return {
    emptyManifold() {
      return new Manifold();
    },
    copyManifold(m) {
      return m.translate([0, 0, 0]);
    },
    fromMeshArrays(vpBuf, tvBuf) {
      const vp = toF32(vpBuf);
      const tv = toU32(tvBuf);
      const meshObj = new Mesh({
        numProp: 3,
        vertProperties: vp,
        triVerts: tv,
      });
      meshObj.merge();
      return new Manifold(meshObj);
    },
    toMeshArrays(m) {
      const mesh = m.getMesh();
      return {
        numProp: mesh.numProp || 3,
        vertProperties: new Float32Array(mesh.vertProperties),
        triVerts: new Uint32Array(mesh.triVerts),
      };
    },
    makeCrossSection(flatCoordsBuf, ringLengthsBuf) {
      const flat = toF64(flatCoordsBuf);
      const lens = toI32(ringLengthsBuf);
      const polys = [];
      let off = 0;
      for (let r = 0; r < lens.length; r++) {
        const n = lens[r];
        const ring = new Array(n);
        for (let i = 0; i < n; i++) {
          ring[i] = [flat[off], flat[off + 1]];
          off += 2;
        }
        polys.push(ring);
      }
      if (typeof CrossSection.ofPolygons === "function") {
        return CrossSection.ofPolygons(polys);
      }
      return new CrossSection(polys);
    },
    cube(sx, sy, sz, center) {
      return Manifold.cube([sx, sy, sz], !!center);
    },
    cylinder(h, rLow, rHigh, segs, center) {
      return Manifold.cylinder(h, rLow, rHigh, segs | 0, !!center);
    },
    sphere(r, segs) {
      return Manifold.sphere(r, segs | 0);
    },
    extrude(cs, h, nDiv, twistDeg, sx, sy) {
      if (typeof cs.extrude === "function") {
        return cs.extrude(h, nDiv | 0, twistDeg, [sx, sy]);
      }
      return Manifold.extrude(cs, h, nDiv | 0, twistDeg, [sx, sy]);
    },
    revolve(cs, segs, deg) {
      if (typeof cs.revolve === "function") {
        return cs.revolve(segs | 0, deg);
      }
      return Manifold.revolve(cs, segs | 0, deg);
    },
    batchBoolean(rawArr, op) {
      if (op === "Add") return Manifold.union(rawArr);
      if (op === "Subtract") return Manifold.difference(rawArr);
      if (op === "Intersect") return Manifold.intersection(rawArr);
      throw new Error(`Unsupported OpType: ${op}`);
    },
    translate(m, x, y, z) {
      return m.translate([x, y, z]);
    },
    rotate(m, rx, ry, rz) {
      return m.rotate([rx, ry, rz]);
    },
    scale(m, sx, sy, sz) {
      return m.scale([sx, sy, sz]);
    },
    transform(m, colMajorBuf) {
      const arr = Array.from(toF64(colMajorBuf));
      return m.transform(arr);
    },
    simplify(m, tol) {
      if (typeof m.simplify === "function") {
        return m.simplify(tol);
      }
      return m.translate([0, 0, 0]);
    },
    volume(m) {
      if (typeof m.volume === "function") return m.volume();
      if (typeof m.getProperties === "function") return m.getProperties().volume;
      return 0.0;
    },
    status(m) {
      if (typeof m.status !== "function") return 0;
      const st = m.status();
      if (typeof st === "number") return st;
      if (typeof st === "string") return st === "NoError" ? 0 : 1;
      if (st && typeof st.value === "number") return st.value;
      return 0;
    },
  };
}

function ensureDir(fs, dirPath) {
  const parts = dirPath.split("/").filter(Boolean);
  let cur = "";
  for (const p of parts) {
    cur += "/" + p;
    try {
      fs.mkdir(cur);
    } catch (_) {}
  }
}

let manifestBuildId = "";

async function fetchBytes(relPath, cacheBust = false) {
  const urlObj = new URL(relPath, baseUrl);
  if (cacheBust && manifestBuildId) {
    urlObj.searchParams.set("v", manifestBuildId);
  }
  const resp = await fetch(urlObj.href);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${relPath} (${resp.status})`);
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function ensureLazyAccessoriesMounted(cfg, progressFn = null) {
  if (lazyAccessoriesMounted || !lazyFilesManifest.length) return;
  const needsLocked = !!(cfg && (cfg.enable_led_cradles || cfg.enable_pod_mount || cfg.enable_tundra_mount));
  if (!needsLocked) return;
  if (progressFn) progressFn("Loading locked add-on accessory STLs...", 4);
  const fs = pyodide.FS;
  const buffers = await Promise.all(lazyFilesManifest.map((item) => fetchBytes(item.src)));
  for (let i = 0; i < lazyFilesManifest.length; i++) {
    const dst = `/app/${lazyFilesManifest[i].dst}`;
    ensureDir(fs, dst.slice(0, dst.lastIndexOf("/")));
    fs.writeFile(dst, buffers[i]);
  }
  lazyAccessoriesMounted = true;
}

let mountedWebcamBasisModel = null;
let mountedWebcamBasisDst = null;

async function ensureWebcamBasisMounted(basisModel = "gnm", progressFn = null) {
  if (!webcamFilesManifest.length) return;
  const reqModel = String(basisModel || "gnm").toLowerCase() === "flame" ? "flame" : "gnm";
  const target =
    webcamFilesManifest.find((item) => item.model === reqModel)
    || webcamFilesManifest.find((item) => item.src.includes(reqModel))
    || webcamFilesManifest[0];
  if (!target) return;
  const targetModel = target.model || reqModel;
  if (mountedWebcamBasisModel === targetModel) return;

  const fs = pyodide.FS;
  // Unlink any previously mounted alternate basis so only ONE basis ever occupies mobile Safari RAM!
  if (mountedWebcamBasisDst && mountedWebcamBasisDst !== `/app/${target.dst}`) {
    try { fs.unlink(mountedWebcamBasisDst); } catch (_) {}
    mountedWebcamBasisModel = null;
    mountedWebcamBasisDst = null;
  }

  const label = targetModel === "flame"
    ? "FLAME 2023 Open parametric face model (1.5 MB)"
    : "Google GNM v4 parametric face model (3.4 MB)";
  if (progressFn) progressFn(`Loading ${label}...`, 6);
  const bytes = await fetchBytes(target.src, true);
  const dst = `/app/${target.dst}`;
  ensureDir(fs, dst.slice(0, dst.lastIndexOf("/")));
  fs.writeFile(dst, bytes);
  mountedWebcamBasisModel = targetModel;
  mountedWebcamBasisDst = dst;
}

async function ensureSkimageLoaded(cfg, progressFn = null) {
  if (skimageLoaded) return;
  const needsMjf = !!(
    cfg
    && (cfg.mode === "custom_face" || cfg.mode === "stock_2piece")
    && (cfg.print_target === "mjf" || cfg.print_target === "both")
  );
  if (!needsMjf) return;
  if (progressFn) progressFn("Loading scikit-image for MJF PA12 hollowing...", 5);
  await pyodide.loadPackage(["scikit-image"]);
  skimageLoaded = true;
}

async function initRuntime(siteBaseUrl) {
  if (ready) return;
  baseUrl = siteBaseUrl;

  // Start manifold-3d WASM, Pyodide runtime, AND web_manifest + CAD asset fetches ALL IN PARALLEL!
  emitStatus("Loading WebAssembly CAD kernel & Python runtime...", 10);
  const manifoldPromise = (async () => {
    const manifoldMod = await import(MANIFOLD_CDN);
    const ModuleFactory = manifoldMod.default || manifoldMod;
    const wasm = await ModuleFactory({ locateFile: (f) => `${MANIFOLD_BASE}${f}` });
    if (typeof wasm.setup === "function") wasm.setup();
    return wasm;
  })();

  const pyodidePromise = (async () => {
    const pyMod = await import(`${PYODIDE_CDN}pyodide.mjs`);
    return pyMod.loadPyodide({ indexURL: PYODIDE_CDN });
  })();

  const assetsPromise = (async () => {
    const manifestUrl = new URL("web_manifest.json", baseUrl).href;
    const manifestResp = await fetch(manifestUrl, { cache: "no-store" });
    if (!manifestResp.ok) {
      throw new Error(`Missing web_manifest.json (${manifestResp.status})`);
    }
    const manifest = await manifestResp.json();
    manifestBuildId = manifest.build_id || "";
    lazyFilesManifest = manifest.lazy_files || [];
    webcamFilesManifest = manifest.webcam_files || [];
    const filesToMount = manifest.files || [];
    const downloaded = new Array(filesToMount.length);
    const batchSize = 8;
    for (let i = 0; i < filesToMount.length; i += batchSize) {
      const batch = filesToMount.slice(i, i + batchSize);
      const bufs = await Promise.all(batch.map((item) => fetchBytes(item.src, item.src.endsWith(".py"))));
      for (let j = 0; j < batch.length; j++) downloaded[i + j] = bufs[j];
    }
    return { filesToMount, downloaded };
  })();

  const [wasm, py] = await Promise.all([manifoldPromise, pyodidePromise]);
  globalThis._manifoldWasm = wasm;
  globalThis._manifoldHelper = createManifoldHelper(wasm);
  globalThis._bvhBridge = createBvhBridge();
  pyodide = py;

  // Load core scientific stack (scikit-image ~20 MB is lazy-loaded only if MJF PA12 hollowing is used!)
  emitStatus("Loading NumPy, SciPy, Shapely & Matplotlib...", 45);
  const [, { filesToMount, downloaded }] = await Promise.all([
    pyodide.loadPackage(["numpy", "scipy", "shapely", "matplotlib"]),
    assetsPromise,
  ]);

  emitStatus(`Mounting ${filesToMount.length} Valve CAD & generator modules...`, 82);
  const fs = pyodide.FS;
  ensureDir(fs, "/app/jobs/scans");
  ensureDir(fs, "/app/jobs/builds");
  ensureDir(fs, "/tmp/mpl");
  for (let i = 0; i < filesToMount.length; i++) {
    const dst = `/app/${filesToMount[i].dst}`;
    ensureDir(fs, dst.slice(0, dst.lastIndexOf("/")));
    fs.writeFile(dst, downloaded[i]);
    downloaded[i] = null;
  }

  emitStatus("Initializing CAD engine & pre-warming caches...", 92);
  await pyodide.runPythonAsync(`
import os, sys, gc, json, uuid, base64, traceback, zipfile, shutil
import numpy as _np

# wasm32 (32-bit Pyodide) guard: trimesh 5.x passes int64 index arrays to np.bincount(),
# which fails safe-casting to 32-bit np.intp on wasm32. Cast down safely when needed.
_orig_bincount = _np.bincount
def _wasm32_bincount(x, weights=None, minlength=0):
    arr = _np.asarray(x)
    if arr.dtype.kind in ("i", "u") and arr.dtype.itemsize > _np.dtype(_np.intp).itemsize:
        arr = arr.astype(_np.intp)
    return _orig_bincount(arr, weights=weights, minlength=minlength)
_np.bincount = _wasm32_bincount

os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

# Unpack bundled pure-Python trimesh package (zero PyPI / micropip dependency!)
if os.path.exists("/app/trimesh_pkg.zip") and not os.path.exists("/app/vendor/trimesh"):
    os.makedirs("/app/vendor", exist_ok=True)
    with zipfile.ZipFile("/app/trimesh_pkg.zip", "r") as _zf:
        _zf.extractall("/app/vendor")
    try:
        os.unlink("/app/trimesh_pkg.zip")
    except Exception:
        pass

sys.path.insert(0, "/app/vendor")
sys.path.insert(0, "/app")
sys.path.insert(0, "/app/generator/static")

# Install manifold3d WASM compatibility shim BEFORE importing generator!
import manifold_pyodide
sys.modules["manifold3d"] = manifold_pyodide

from pathlib import Path
from generator.engine import (
    MAGNET_PRESETS,
    PEG_PRESETS,
    _get_cached_valve_base,
    build_fast_cushion_preview_stl,
    clear_preview_caches,
    default_config,
    generate_interface,
    sample_sg08_stations,
)
from generator.face_fusion import compute_headset_transform, estimate_optimal_headset_pitch, fuse_face_scans, place_face_in_headset, stage_single_scan
from generator.verify import audit_and_package, solve_tight_eye_relief, solve_verified_autofix

SCANS_DIR = Path("/app/jobs/scans")
BUILDS_DIR = Path("/app/jobs/builds")

# Pre-warm SG08 preview stations for snappy live slider updates
try:
    _, _sg8, _sg7, _ = _get_cached_valve_base(None)
    _pc = default_config("custom_1piece_tpu")
    _pc["phi_step_body"] = 0.85
    _pc["phi_step_tip"] = 0.35
    _pc["tip_cosine_pts"] = 8
    _pc["n_w"] = 21
    sample_sg08_stations(_pc, _sg8, _sg7, extract_sg07_contour=False)
except Exception as _e:
    print("Prewarm warning:", _e)

def _get_defaults_json():
    return json.dumps(dict(
        defaults={m: default_config(m) for m in ("custom_face", "custom_1piece_tpu", "stock_spacer", "stock_2piece")},
        magnet_presets=MAGNET_PRESETS,
        peg_presets=PEG_PRESETS,
        full_valve_cad_detected=False,
        runtime="browser_pyodide",
    ))

def _prune_old_scans(keep_id=None):
    try:
        for p in SCANS_DIR.iterdir():
            if p.is_dir() and p.name != keep_id:
                shutil.rmtree(p, ignore_errors=True)
    except Exception:
        pass

def _stage_one_scan(scan_id, idx, filename, unit_mode, orientation, max_faces=120000):
    sdir = SCANS_DIR / scan_id
    raw_path = sdir / "raw" / filename
    staged_path = sdir / "staged" / f"scan_{int(idx):02d}.ply"
    try:
        info = stage_single_scan(raw_path, staged_path, unit_mode=unit_mode, orientation=orientation, max_faces=int(max_faces))
        info["staged_file"] = staged_path.name
    finally:
        # Immediately release raw upload from WASM RAM before the next scan arrives!
        try:
            if raw_path.exists():
                raw_path.unlink()
        except Exception:
            pass
        gc.collect()
    return json.dumps(info)

def _fuse_staged_scans(scan_id, staged_infos_json, fusion_method, progress_fn, low_mem=False):
    sdir = SCANS_DIR / scan_id
    infos = json.loads(staged_infos_json)
    paths = [sdir / "staged" / inf["staged_file"] for inf in infos]
    def cb(stage, pct):
        progress_fn(str(stage), int(pct))
    try:
        rep = fuse_face_scans(
            paths, sdir, unit_mode="mm", orientation="y_up_z_fwd",
            fusion_method=fusion_method, progress_cb=cb, pre_staged_infos=infos,
            low_mem=bool(low_mem),
        )
    finally:
        shutil.rmtree(sdir / "staged", ignore_errors=True)
        shutil.rmtree(sdir / "raw", ignore_errors=True)
        gc.collect()
    return json.dumps(rep)

def _run_scan_fusion(scan_id, filenames_json, unit_mode, orientation, fusion_method, progress_fn):
    sdir = SCANS_DIR / scan_id
    raw_dir = sdir / "raw"
    paths = [raw_dir / fn for fn in json.loads(filenames_json)]
    def cb(stage, pct):
        progress_fn(str(stage), int(pct))
    rep = fuse_face_scans(paths, sdir, unit_mode=unit_mode, orientation=orientation, fusion_method=fusion_method, progress_cb=cb)
    gc.collect()
    return json.dumps(rep)

def _preview_transform(payload_json):
    data = json.loads(payload_json)
    known_ipd = data.get("known_ipd_mm")
    base_pitch = float(data.get("base_pitch_deg", 0.0))
    sweet_spot = None
    scan_job_id = data.get("scan_job_id")
    if data.get("solve_sweet_spot") and scan_job_id:
        native_ply = SCANS_DIR / scan_job_id / "fused_face_native.ply"
        if native_ply.exists():
            sweet_spot = estimate_optimal_headset_pitch(
                native_ply,
                data["pupil_L"], data["pupil_R"], data["nose_tip"],
                eye_relief_mm=float(data.get("eye_relief_mm", 16.5)),
                known_ipd_mm=float(known_ipd) if known_ipd else None,
                shift_xyz=tuple(float(x) for x in data.get("shift_xyz", [0.0, 0.0, 0.0])),
            )
            base_pitch = float(sweet_spot["base_pitch_deg"])
    T, info = compute_headset_transform(
        data["pupil_L"], data["pupil_R"], data["nose_tip"],
        eye_relief_mm=float(data.get("eye_relief_mm", 16.5)),
        face_pitch_deg=float(data.get("face_pitch_deg", 0.0)),
        shift_xyz=tuple(float(x) for x in data.get("shift_xyz", [0.0, 0.0, 0.0])),
        known_ipd_mm=float(known_ipd) if known_ipd else None,
        base_pitch_deg=base_pitch,
    )
    info["transform_4x4"] = T.tolist()
    if sweet_spot is not None:
        info["sweet_spot"] = sweet_spot
    return json.dumps(info)

def _preview_cushion(payload_json):
    payload = json.loads(payload_json)
    cfg = payload.get("config") or {}
    scan_job_id = payload.get("scan_job_id")
    job_id = payload.get("job_id")
    landmarks = payload.get("landmarks")
    known_ipd = cfg.get("photogrammetry_known_ipd_mm") if cfg.get("photogrammetry_ipd_scale") else None
    face_path = None
    T = None
    if scan_job_id:
        sdir = SCANS_DIR / scan_job_id
        native_ply = sdir / "fused_face_native.ply"
        if native_ply.exists():
            if not landmarks and (sdir / "fusion_report.json").exists():
                landmarks = json.load(open(sdir / "fusion_report.json")).get("landmarks_auto")
            if landmarks:
                T, _ = compute_headset_transform(
                    landmarks["pupil_L"], landmarks["pupil_R"], landmarks["nose_tip"],
                    eye_relief_mm=float(cfg.get("eye_relief_mm", 16.5)),
                    face_pitch_deg=float(cfg.get("face_pitch_deg", 0.0)),
                    shift_xyz=tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])),
                    known_ipd_mm=float(known_ipd) if known_ipd else None,
                    base_pitch_deg=float(cfg.get("base_pitch_deg", 0.0)),
                )
                face_path = native_ply
    if face_path is None and job_id:
        cand = BUILDS_DIR / job_id / "placed_face.ply"
        if cand.exists():
            face_path = cand
    if face_path is None:
        raise ValueError("No face scan available for live cushion preview.")
    stl_bytes, meta = build_fast_cushion_preview_stl(cfg, face_path, transform_4x4=T)
    return stl_bytes, json.dumps(meta)

def _prune_old_builds(keep_last=2):
    try:
        dirs = sorted(
            [p for p in BUILDS_DIR.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in dirs[keep_last:]:
            shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass

def _run_generate(job_id, payload_json, progress_fn):
    _prune_old_builds(keep_last=0)
    clear_preview_caches()
    gc.collect()
    payload = json.loads(payload_json)
    cfg = payload.get("config") or {}
    scan_job_id = payload.get("scan_job_id")
    lm = payload.get("landmarks")
    bdir = BUILDS_DIR / job_id
    bdir.mkdir(parents=True, exist_ok=True)
    def set_prog(stage, pct):
        progress_fn(str(stage), int(pct))
    placed_face = None
    if cfg.get("mode", "custom_face") in ("custom_face", "custom_1piece_tpu"):
        if not scan_job_id:
            raise ValueError(f"{cfg.get('mode')} mode requires a fused face scan.")
        sdir = SCANS_DIR / scan_job_id
        fused_ply = sdir / "fused_face_native.ply"
        if not fused_ply.exists():
            raise FileNotFoundError(f"Fused face mesh missing for scan {scan_job_id}")
        if not lm:
            lm = json.load(open(sdir / "fusion_report.json"))["landmarks_auto"]
        set_prog("Placing fused face scan in Valve headset coordinates...", 6)
        known_ipd = cfg.get("photogrammetry_known_ipd_mm") if cfg.get("photogrammetry_ipd_scale") else None
        base_pitch = float(cfg.get("base_pitch_deg", 0.0))
        placed_face = bdir / "placed_face.ply"
        place_info = place_face_in_headset(
            fused_ply, placed_face,
            lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
            eye_relief_mm=float(cfg.get("eye_relief_mm", 16.5)),
            face_pitch_deg=float(cfg.get("face_pitch_deg", 0.0)),
            shift_xyz=tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])),
            known_ipd_mm=float(known_ipd) if known_ipd else None,
            base_pitch_deg=base_pitch,
        )
        prev_ply = sdir / "fused_face_preview.ply"
        if prev_ply.exists():
            place_face_in_headset(
                prev_ply, bdir / "placed_face_preview.ply",
                lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
                eye_relief_mm=float(cfg.get("eye_relief_mm", 16.5)),
                face_pitch_deg=float(cfg.get("face_pitch_deg", 0.0)),
                shift_xyz=tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])),
                known_ipd_mm=float(known_ipd) if known_ipd else None,
                base_pitch_deg=base_pitch,
            )
        with open(bdir / "face_placement.json", "w") as f:
            json.dump(place_info, f, indent=2)

    manifest = generate_interface(
        cfg, bdir, placed_face_mesh=placed_face,
        progress_cb=lambda s, p: set_prog(s, 8 + int(p * 0.62)),
    )
    gc.collect()
    audit = audit_and_package(
        bdir, manifest,
        progress_cb=lambda s, p: set_prog(s, 70 + int(p * 0.30)),
    )
    gc.collect()
    return json.dumps(dict(job_id=job_id, manifest=manifest, audit=audit))

def _run_autofix(job_id, conflict_ids_json):
    cids = json.loads(conflict_ids_json) if conflict_ids_json else None
    res = solve_verified_autofix(BUILDS_DIR / job_id, conflict_ids=cids)
    gc.collect()
    return json.dumps(res)

def _solve_tight_fit(payload_json):
    payload = json.loads(payload_json)
    scan_job_id = payload.get("scan_job_id")
    if not scan_job_id:
        raise ValueError("No fused face scan available.")
    sdir = SCANS_DIR / scan_job_id
    native_ply = sdir / "fused_face_native.ply"
    if not native_ply.exists():
        raise FileNotFoundError("Fused face mesh not found.")
    lm = payload.get("landmarks")
    if not lm and (sdir / "fusion_report.json").exists():
        lm = json.load(open(sdir / "fusion_report.json")).get("landmarks_auto")
    cfg = payload.get("config") or {}
    res = solve_tight_eye_relief(native_ply, lm["pupil_L"], lm["pupil_R"], lm["nose_tip"], cfg)
    gc.collect()
    return json.dumps(res)

def _reconstruct_webcam_scan(scan_id, payload_json, progress_fn):
    from generator.webcam_reconstruct import reconstruct_webcam_face
    _prune_old_scans(scan_id)
    payload = json.loads(payload_json)
    sdir = SCANS_DIR / scan_id
    sdir.mkdir(parents=True, exist_ok=True)
    rep = reconstruct_webcam_face(
        payload, sdir,
        progress_cb=lambda s, p: progress_fn(str(s), int(p)),
    )
    gc.collect()
    return json.dumps(rep)
`);

  ready = true;
  emitStatus("Browser CAD engine ready (100% local)", 100);
}

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === "init") {
      await initRuntime(payload.baseUrl);
      self.postMessage({ id, ok: true, result: { ready: true } });
      return;
    }

    if (!ready) {
      throw new Error("Browser CAD engine is still initializing - please wait a moment.");
    }

    if (cmd === "defaults") {
      const jsonStr = pyodide.globals.get("_get_defaults_json")();
      self.postMessage({ id, ok: true, result: JSON.parse(jsonStr) });
      return;
    }

    if (cmd === "begin_scan_batch") {
      const scanId = Math.random().toString(16).slice(2, 12);
      pyodide.globals.get("_prune_old_scans")(scanId);
      ensureDir(pyodide.FS, `/app/jobs/scans/${scanId}/raw`);
      ensureDir(pyodide.FS, `/app/jobs/scans/${scanId}/staged`);
      self.postMessage({ id, ok: true, result: { scan_job_id: scanId } });
      return;
    }

    if (cmd === "ingest_scan") {
      const scanId = payload.scan_job_id;
      const safeName = String(payload.name || `scan_${payload.index}.ply`).split(/[\\/]/).pop();
      const rawPath = `/app/jobs/scans/${scanId}/raw/${safeName}`;
      pyodide.FS.writeFile(rawPath, new Uint8Array(payload.bytes));
      // Immediately release transferred JS ArrayBuffer before Python parses the scan (critical on iOS Safari!)
      payload.bytes = null;
      const maxFaces = payload.low_mem ? 55000 : 120000;
      const infoJson = pyodide.globals.get("_stage_one_scan")(
        scanId,
        payload.index || 0,
        safeName,
        payload.unit_mode || "auto",
        payload.orientation || "y_up_z_fwd",
        maxFaces,
      );
      self.postMessage({ id, ok: true, result: JSON.parse(infoJson) });
      return;
    }

    if (cmd === "fuse_scan_batch") {
      const progressFn = (stage, pct) => {
        self.postMessage({ type: "rpc_progress", id, stage, pct });
      };
      const repJson = pyodide.globals.get("_fuse_staged_scans")(
        payload.scan_job_id,
        JSON.stringify(payload.staged_infos || []),
        payload.fusion_method || "spherical",
        progressFn,
        !!payload.low_mem,
      );
      self.postMessage({ id, ok: true, result: { scan_job_id: payload.scan_job_id, report: JSON.parse(repJson) } });
      return;
    }

    if (cmd === "upload_scans") {
      const scanId = Math.random().toString(16).slice(2, 12);
      const rawDir = `/app/jobs/scans/${scanId}/raw`;
      ensureDir(pyodide.FS, rawDir);
      const filenames = [];
      for (const f of payload.files) {
        const safeName = String(f.name || "scan.ply").split(/[\\/]/).pop();
        pyodide.FS.writeFile(`${rawDir}/${safeName}`, new Uint8Array(f.bytes));
        filenames.push(safeName);
      }
      const progressFn = (stage, pct) => {
        self.postMessage({ type: "rpc_progress", id, stage, pct });
      };
      const fn = pyodide.globals.get("_run_scan_fusion");
      const repJson = fn(
        scanId,
        JSON.stringify(filenames),
        payload.unit_mode || "auto",
        payload.orientation || "y_up_z_fwd",
        payload.fusion_method || "spherical",
        progressFn,
      );
      self.postMessage({ id, ok: true, result: { scan_job_id: scanId, report: JSON.parse(repJson) } });
      return;
    }

    if (cmd === "reconstruct_webcam_scan") {
      const scanId = Math.random().toString(16).slice(2, 12);
      const progressFn = (stage, pct) => {
        self.postMessage({ type: "rpc_progress", id, stage, pct });
      };
      await ensureWebcamBasisMounted(payload?.basis_model || "gnm", progressFn);
      const repJson = pyodide.globals.get("_reconstruct_webcam_scan")(
        scanId,
        JSON.stringify(payload || {}),
        progressFn,
      );
      self.postMessage({ id, ok: true, result: { scan_job_id: scanId, report: JSON.parse(repJson) } });
      return;
    }

    if (cmd === "preview_transform") {
      const outJson = pyodide.globals.get("_preview_transform")(JSON.stringify(payload));
      self.postMessage({ id, ok: true, result: JSON.parse(outJson) });
      return;
    }

    if (cmd === "solve_tight_fit") {
      const outJson = pyodide.globals.get("_solve_tight_fit")(JSON.stringify(payload));
      self.postMessage({ id, ok: true, result: JSON.parse(outJson) });
      return;
    }

    if (cmd === "preview_cushion") {
      const resTuple = pyodide.globals.get("_preview_cushion")(JSON.stringify(payload));
      const pyBytes = resTuple.get(0);
      const metaJson = resTuple.get(1);
      const u8 = new Uint8Array(pyBytes.toJs({ create_proxies: false }));
      pyBytes.destroy();
      resTuple.destroy();
      self.postMessage(
        { id, ok: true, result: { stl: u8.buffer, meta: JSON.parse(metaJson) } },
        [u8.buffer],
      );
      return;
    }

    if (cmd === "generate") {
      const jobId = Math.random().toString(16).slice(2, 12);
      const progressFn = (stage, pct) => {
        self.postMessage({ type: "rpc_progress", id, stage, pct });
      };
      const cfgObj = (payload && payload.config) || {};
      await Promise.all([
        ensureLazyAccessoriesMounted(cfgObj, progressFn),
        ensureSkimageLoaded(cfgObj, progressFn),
      ]);
      const outJson = pyodide.globals.get("_run_generate")(jobId, JSON.stringify(payload), progressFn);
      self.postMessage({ id, ok: true, result: JSON.parse(outJson) });
      return;
    }

    if (cmd === "autofix") {
      const outJson = pyodide.globals.get("_run_autofix")(
        payload.job_id,
        payload.conflict_ids ? JSON.stringify(payload.conflict_ids) : "",
      );
      self.postMessage({ id, ok: true, result: JSON.parse(outJson) });
      return;
    }

    if (cmd === "read_file") {
      const fullPath = `/app/jobs/${payload.scope}/${payload.jobId}/${payload.relpath}`;
      const bytes = pyodide.FS.readFile(fullPath);
      const copy = new Uint8Array(bytes);
      self.postMessage({ id, ok: true, result: { bytes: copy.buffer } }, [copy.buffer]);
      return;
    }

    throw new Error(`Unknown worker command: ${cmd}`);
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
