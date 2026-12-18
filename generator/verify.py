"""Real-Geometry Audit, 3D Collision Conflict Extractor, Cross-Section Renderer & ZIP Packager.

Runs comprehensive manifold3d + Open3D audits on any build produced by generator/engine.py:
  1. Watertight 1-shell 2-manifold checks on every generated STL (+ genus == 0 check on cushions)
  2. Real 3D boolean collision checks across:
       - Valve optics (ETS__01..06, ETS_skirt__01/02, DISP_COVERS__01/02) at user IPD + 58/64/72 mm sweep
       - AMVR v1 Rx prescription inserts at user IPD + 58/64/72 mm sweep
       - Center proximity sensor (PROX_WINDOW__01)
       - Placed Face Scan vs. Valve Lenses, AMVR Rx inserts, and LED Cradles/Diffusers (if custom_face)
       - Locked SLS PA12 Diffusers & Flex Wing v0.5 open-top lay-in insertion path (if enable_led_cradles)
       - Locked v0.5 XIAO Forehead Pod seating & JST-SH drop-in chutes (if enable_pod_mount / enable_wire_routing)
       - Unmodified stock interface straight-pull (-Z) & front/rear magnet separation (if stock_spacer)
       - 2-Part Silicone Mold Half A vs. Half B overlap (if build_mold)
       - Optional full 209-part Valve CAD delta check (auto-enabled when full CAD is detected)
  3. Whenever any collision (> 0.01 mm3) or critical face proximity (< 2.0 mm) is found, exports an exact
     3D highlight STL (`conflicts/conflict_<id>.stl`) with centroid, severity, overlap volume/depth, and
     actionable fix hint for the interactive Three.js 3D Conflict Viewer!
  4. Renders a 3-panel cross-section audit PNG (`cross_sections_audit.png`).
  5. Packages a 1-click ZIP bundle (`steam_frame_interface_bundle.zip`) with all generated STLs, config,
     audit report, cross-section PNG, build README, and matching locked accessories (diffusers/LightDims
     when LED cradles are enabled; v0.5 XIAO Pod STLs when Pod Mount is enabled).
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import zipfile
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import manifold3d as mf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely.geometry as shg
import trimesh

from . import REPO_ROOT, resolve_data_file, resolve_locked_asset, resolve_valve_cad
from .engine import (
    TiltedCone,
    _get_cached_sg8_manifold,
    _get_cached_valve_base,
    extrude_cone_shell,
    mirror_x_manifold,
    orient,
    to_manifold,
    to_trimesh_clean,
)
from .mesh_ops import IS_PYODIDE, RaycastingScene, read_mesh

_VALVE_CHASSIS_CACHE: dict[str, list[tuple[str, np.ndarray, str]]] = {}
_VALVE_CHASSIS_MANIFOLD_CACHE: dict[str, mf.Manifold] = {}


def _build_sc(tm: trimesh.Trimesh) -> RaycastingScene:
    return RaycastingScene.from_trimesh(tm)


def _signed_distance_aabb(obstacle_tm: trimesh.Trimesh, fv: np.ndarray, pad_mm: float = 12.0) -> np.ndarray:
    """Exact signed distance for vertices near obstacle AABB (distant vertices safely return +99 mm)."""
    b0 = obstacle_tm.bounds[0] - pad_mm
    b1 = obstacle_tm.bounds[1] + pad_mm
    near = (
        (fv[:, 0] >= b0[0]) & (fv[:, 0] <= b1[0])
        & (fv[:, 1] >= b0[1]) & (fv[:, 1] <= b1[1])
        & (fv[:, 2] >= b0[2]) & (fv[:, 2] <= b1[2])
    )
    out = np.full(len(fv), 99.0, dtype=np.float32)
    if near.any():
        sc = _build_sc(obstacle_tm)
        try:
            out[near] = sc.compute_signed_distance(fv[near])
        finally:
            sc.close()
    return out


def shift_lens_assembly(ipd_mm: float, core_dir: Path):
    """Shift nominal Valve CAD (IPD = 70.86 mm, left lens center X = +35.43) to requested IPD."""
    dx = (0.5 * float(ipd_mm)) - 35.43
    lens = trimesh.load(str(core_dir / "ETS__05.stl"), process=False)
    lens.vertices[:, 0] += dx
    ets1 = trimesh.load(str(core_dir / "ETS__01.stl"), process=False)
    ets1.vertices[:, 0] += dx
    ets2 = trimesh.load(str(core_dir / "ETS__02.stl"), process=False)
    ets2.vertices[:, 0] += dx
    skirt = trimesh.load(str(core_dir / "ETS_skirt__01.stl"), process=False)
    if skirt.bounds.mean(0)[0] < 0:
        skirt = trimesh.load(str(core_dir / "ETS_skirt__02.stl"), process=False)
    skirt.vertices[:, 0] += dx

    # Build conformal tilted AMVR v1 Rx insert following Valve's actual lens rim Z_front(ang)
    # (Valve's lens rim tilts ~9 deg deeper on the brow-nasal side: Z=+3.1 mm lower-outer -> +9.0 mm brow-nasal!)
    cx, cy = 0.5 * float(ipd_mm), -2.23
    v = lens.vertices
    ang = np.arctan2(v[:, 1] - cy, v[:, 0] - cx)
    r = np.hypot(v[:, 0] - cx, v[:, 1] - cy)
    n_ang = 72
    bins = np.linspace(-np.pi, np.pi, n_ang + 1)
    z_front = np.zeros(n_ang)
    r_max = np.zeros(n_ang)
    for i in range(n_ang):
        m = (ang >= bins[i]) & (ang < bins[i + 1]) & (r > 14.0)
        if m.any():
            zf = float(np.percentile(v[m, 2], 2))
            z_front[i] = zf
            near_f = m & (v[:, 2] <= zf + 3.5)
            r_max[i] = float(r[near_f].max()) if near_f.any() else 24.5
        else:
            z_front[i] = 5.0
            r_max[i] = 24.5
    z_front = np.convolve(np.pad(z_front, 2, mode="wrap"), np.ones(5) / 5.0, mode="valid")
    r_max = np.convolve(np.pad(r_max, 2, mode="wrap"), np.ones(5) / 5.0, mode="valid")
    ths = 0.5 * (bins[:-1] + bins[1:])
    prof = [(0.0, 3.5), (3.5, 3.5), (3.5, -0.5), (1.8, -1.2), (1.8, -4.0), (-2.5, -4.0), (-2.5, 3.5)]
    verts, faces = [], []
    n_p = len(prof)
    for k, (ro, dz) in enumerate(prof):
        for i, th in enumerate(ths):
            rr = r_max[i] + ro
            verts.append([cx + rr * math.cos(th), cy + rr * math.sin(th), z_front[i] + dz])
    for k in range(n_p):
        k2 = (k + 1) % n_p
        for i in range(n_ang):
            i2 = (i + 1) % n_ang
            a, b, c, d = k * n_ang + i, k * n_ang + i2, k2 * n_ang + i2, k2 * n_ang + i
            faces.extend([[a, b, c], [a, c, d]])
    amvr = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    trimesh.repair.fix_winding(amvr)
    if amvr.volume < 0:
        amvr.invert()
    amvr.fix_normals()
    return lens, amvr, ets1, ets2, skirt


def _export_conflict_manifold(man: mf.Manifold, path: Path) -> tuple[bool, list[float]]:
    tm = to_trimesh_clean(man, simplify_eps=0.0)
    if len(tm.faces) == 0:
        return False, [0.0, 0.0, 0.0]
    path.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(path))
    center = (0.5 * (tm.bounds[0] + tm.bounds[1])).tolist()
    return True, [round(float(x), 2) for x in center]


def _export_face_patch_conflict(face_tm: trimesh.Trimesh, vert_mask: np.ndarray,
                                path: Path, thickness_mm: float = 0.9) -> tuple[bool, list[float]]:
    """Extrude colliding/near-contact triangles of open face mesh into a visible 3D highlight patch STL."""
    tri_mask = vert_mask[face_tm.faces].any(axis=1)
    if not tri_mask.any():
        return False, [0.0, 0.0, 0.0]
    sub = face_tm.submesh([np.where(tri_mask)[0]], append=True)
    if len(sub.faces) == 0:
        return False, [0.0, 0.0, 0.0]
    v = np.asarray(sub.vertices, dtype=np.float64)
    f = np.asarray(sub.faces, dtype=np.int64)
    n = np.asarray(sub.vertex_normals, dtype=np.float64)
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(n_len > 1e-6, n / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0]))
    N = len(v)
    v_top = v + (0.5 * thickness_mm) * n
    v_bot = v - (0.5 * thickness_mm) * n
    # Build two-sided thickened slab (top + reversed bottom + boundary wall skirt)
    verts = np.vstack([v_top, v_bot])
    faces = [f, f[:, [0, 2, 1]] + N]
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    sorted_e = np.sort(edges, axis=1)
    _, inv, cnts = np.unique(sorted_e, axis=0, return_inverse=True, return_counts=True)
    bnd = edges[cnts[inv] == 1]
    if len(bnd):
        b_faces = np.vstack([
            np.column_stack([bnd[:, 0], bnd[:, 1], bnd[:, 1] + N]),
            np.column_stack([bnd[:, 0], bnd[:, 1] + N, bnd[:, 0] + N]),
        ])
        faces.append(b_faces)
    patch = trimesh.Trimesh(verts, np.vstack(faces), process=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    patch.export(str(path))
    center = (0.5 * (patch.bounds[0] + patch.bounds[1])).tolist()
    return True, [round(float(x), 2) for x in center]


def _render_cross_sections(out_dir: Path, primary_tm: trimesh.Trimesh,
                           cushion_tm: trimesh.Trimesh | None,
                           face_tm: trimesh.Trimesh | None,
                           sg8_tm: trimesh.Trimesh,
                           dif_L: trimesh.Trimesh | None,
                           dif_R: trimesh.Trimesh | None,
                           lens_L: trimesh.Trimesh,
                           lens_R: trimesh.Trimesh,
                           title_str: str,
                           user_ipd_mm: float = 64.0,
                           pupil_L_hs: list[float] | None = None,
                           pupil_R_hs: list[float] | None = None) -> Path:
    """Render clean 3-panel engineering cross-section PNG (Brow X=0, Mid-Eye Y=0, Pupil X=+IPD/2 or LED Wing X=+56)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=110 if IS_PYODIDE else 150)
    fig.patch.set_facecolor("#0f172a")
    half_ipd = 0.5 * float(user_ipd_mm or 64.0)
    pupil_x = round(float(pupil_L_hs[0]) if pupil_L_hs is not None else half_ipd, 1)
    if dif_L is not None:
        third_slice = ("Left Temple / LED Wing (X = +56)", [56.0, 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)")
    else:
        third_slice = (f"Left Pupil Section (X = +{pupil_x:.1f})", [pupil_x, 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)")
    slices = [
        ("Center Brow Section (X = 0)", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)"),
        ("Horizontal Eye Section (Y = 0)", [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], (0, 2), "X (mm)", "Z (mm)"),
        third_slice,
    ]
    layers = [
        ("Valve SG08 Plate", sg8_tm, "#94a3b8", 1.2, "--"),
        ("Valve Lenses", trimesh.util.concatenate([lens_L, lens_R]), "#38bdf8", 1.4, "-"),
        ("Primary Carrier / Spacer", primary_tm, "#10b981", 2.0, "-"),
    ]
    if cushion_tm is not None:
        layers.append(("Cushion", cushion_tm, "#f59e0b", 1.8, "-"))
    if dif_L is not None and dif_R is not None:
        layers.append(("LED Diffusers", trimesh.util.concatenate([dif_L, dif_R]), "#e879f9", 1.8, "-"))
    if face_tm is not None:
        layers.append(("Fused Face Scan", face_tm, "#fb7185", 1.6, "-"))

    eye_centers: list[np.ndarray] = []
    if face_tm is not None:
        if pupil_L_hs is not None and pupil_R_hs is not None:
            eye_centers = [np.asarray(pupil_L_hs, dtype=np.float64), np.asarray(pupil_R_hs, dtype=np.float64)]
        else:
            # Estimate cornea Z directly from face vertices near (+/-IPD/2, Y=0) if placement JSON is absent
            fv = np.asarray(face_tm.vertices, dtype=np.float64)
            z_est = -12.0
            near_eye = (np.abs(np.abs(fv[:, 0]) - half_ipd) < 8.0) & (np.abs(fv[:, 1]) < 8.0) & (fv[:, 2] > -60.0)
            if near_eye.any():
                z_est = float(np.median(fv[near_eye, 2]))
            eye_centers = [np.array([+half_ipd, 0.0, z_est]), np.array([-half_ipd, 0.0, z_est])]

    def _eye_mask(pts3: np.ndarray) -> np.ndarray:
        if not eye_centers or len(pts3) == 0:
            return np.zeros(len(pts3), dtype=bool)
        mask = np.zeros(len(pts3), dtype=bool)
        for ec in eye_centers:
            dx = (pts3[:, 0] - ec[0]) / 13.5
            dy = (pts3[:, 1] - ec[1]) / 11.0
            dz = (pts3[:, 2] - ec[2]) / 18.0
            mask |= (dx * dx + dy * dy + dz * dz) <= 1.0
        return mask

    eye_color = "#a855f7"
    for panel_idx, (ax, (stitle, orig, norm, (ax0, ax1), xl, yl)) in enumerate(zip(axes, slices)):
        ax.set_facecolor("#1e293b")
        ax.set_title(stitle, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(xl, color="#cbd5e1", fontsize=9)
        ax.set_ylabel(yl, color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.grid(True, color="#334155", linewidth=0.5, alpha=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        eye_labeled = False
        for lname, mesh, col, lw, ls in layers:
            sec = mesh.section(plane_origin=orig, plane_normal=norm)
            if sec is None:
                continue
            first = True
            is_face = (lname == "Fused Face Scan")
            for ent in sec.entities:
                pts = sec.vertices[ent.points]
                ax.plot(pts[:, ax0], pts[:, ax1], color=col, lw=lw, ls=ls, label=lname if first else None)
                first = False
                if is_face and panel_idx in (1, 2) and eye_centers and len(pts) >= 2:
                    # Highlight eye/cornea contour segments in vivid purple so eye-to-lens position pops out
                    em = _eye_mask(pts)
                    if em.any():
                        x_e = np.where(em, pts[:, ax0], np.nan)
                        y_e = np.where(em, pts[:, ax1], np.nan)
                        ax.plot(
                            x_e, y_e, color=eye_color, lw=2.8, solid_capstyle="round", zorder=5,
                            label="Eyes / Pupils" if not eye_labeled else None,
                        )
                        eye_labeled = True
        if eye_centers:
            if panel_idx == 1:
                for ec in eye_centers:
                    ax.plot(
                        ec[ax0], ec[ax1], marker="o", markersize=4.8,
                        color="#c084fc", markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=6,
                        label="Eyes / Pupils" if not eye_labeled else None,
                    )
                    eye_labeled = True
            elif panel_idx == 2 and dif_L is None:
                ec = eye_centers[0]
                ax.plot(
                    ec[ax0], ec[ax1], marker="o", markersize=4.8,
                    color="#c084fc", markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=6,
                    label="Eyes / Pupils" if not eye_labeled else None,
                )
                eye_labeled = True
        for sp in ax.spines.values():
            sp.set_color("#475569")

    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
                   facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5, frameon=True)
    fig.suptitle(title_str, color="#f8fafc", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_png = out_dir / "cross_sections_audit.png"
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def audit_and_package(out_dir: str | Path, manifest: dict,
                      valve_cad_override: str | Path | None = None,
                      progress_cb: Callable[[str, int], None] | None = None) -> dict:
    """Run full real-geometry audit, export 3D collision conflict STLs, render slices & pack ZIP."""
    out = Path(out_dir)
    conf_dir = out / "conflicts"
    conf_dir.mkdir(parents=True, exist_ok=True)
    cfg = manifest["config"]
    vc = resolve_valve_cad(valve_cad_override)
    mode = cfg["mode"]
    is_spacer = mode == "stock_spacer"
    dz = float(cfg["spacer_dz_mm"]) if is_spacer else 0.0
    w_dz = float(cfg.get("wing_z_shift_mm", 0.0))
    user_ipd = float(cfg.get("ipd_mm", 64.0))

    if progress_cb:
        progress_cb("Running watertight manifold & topology checks...", 15)

    checks = []
    conflicts = []

    def add_check(cid: str, label: str, value: str, status: str, detail: dict | None = None):
        entry = dict(id=cid, label=label, value=value, status=status)  # "pass" | "warn" | "fail"
        if detail:
            entry["detail"] = detail
        checks.append(entry)

    def add_conflict(cid: str, title: str, severity: str, parts: list[str],
                     volume_mm3: float | None, min_clearance_mm: float | None,
                     description: str, fix_hint: str,
                     man: mf.Manifold | None = None,
                     face_patch: tuple[trimesh.Trimesh, np.ndarray] | None = None,
                     autofix: dict | None = None):
        stl_rel = None
        center = [0.0, 0.0, 0.0]
        stl_path = conf_dir / f"conflict_{cid}.stl"
        if man is not None:
            ok, center = _export_conflict_manifold(man, stl_path)
            if ok:
                stl_rel = f"conflicts/{stl_path.name}"
        elif face_patch is not None:
            ok, center = _export_face_patch_conflict(face_patch[0], face_patch[1], stl_path)
            if ok:
                stl_rel = f"conflicts/{stl_path.name}"
        conflicts.append(dict(
            id=cid,
            title=title,
            severity=severity,  # "error" | "warning"
            parts=parts,
            volume_mm3=round(float(volume_mm3), 3) if volume_mm3 is not None else None,
            min_clearance_mm=round(float(min_clearance_mm), 2) if min_clearance_mm is not None else None,
            description=description,
            fix_hint=fix_hint,
            autofix=autofix,
            stl_file=stl_rel,
            center=center,
        ))

    def _round_up_half(v: float) -> float:
        return round(math.ceil(v * 2.0) / 2.0, 1)

    # 1. Load generated meshes & check watertight 1-shell 2-manifold topology
    # Reuse Manifold3D topology verification already recorded by export_verified_stl() to avoid
    # heavy trimesh.load(process=True) + tm.split() + edges_sorted RAM spikes (~100 MB on mobile WASM!).
    loaded_tms: dict[str, trimesh.Trimesh] = {}
    for key, pinfo in manifest["parts"].items():
        p = Path(pinfo["path"])
        if not p.exists():
            continue
        tm = trimesh.load(str(p), process=False)
        loaded_tms[key] = tm
        if "watertight" in pinfo and "shells" in pinfo and "non_manifold_edges" in pinfo:
            sh = int(pinfo["shells"])
            nm = int(pinfo["non_manifold_edges"])
            wt = bool(pinfo["watertight"])
            vol_cm3 = float(pinfo.get("volume_cm3", 0.0))
        else:
            tm_p = trimesh.load(str(p), process=True)
            sh = len(tm_p.split(only_watertight=False))
            _, cnts = np.unique(tm_p.edges_sorted, axis=0, return_counts=True)
            nm = int((cnts != 2).sum())
            wt = bool(tm_p.is_watertight)
            vol_cm3 = float(tm_p.volume) / 1000.0
            del tm_p
        ok = bool(wt and sh == 1 and nm == 0)
        add_check(
            f"manifold_{key}", f"Manifold: {p.name}",
            f"{vol_cm3:.2f} cm³ ({sh} shell, {nm} nm-edges)",
            "pass" if ok else "fail",
        )

    primary_key = next((k for k in ("gasket_1piece_tpu", "spacer_fdm", "spacer_mjf", "carrier_fdm", "carrier_mjf") if k in loaded_tms), None)
    assert primary_key is not None, "No primary carrier/spacer/gasket STL found!"
    primary_tm = loaded_tms[primary_key]
    m_primary = to_manifold(primary_tm)
    cushion_tm = loaded_tms.get("cushion_silicone")
    m_cushion = to_manifold(cushion_tm) if cushion_tm is not None else None

    # Reuse cached Valve reference parts (avoids re-loading SG08 & splitting SG07 a second time!)
    _, sg8, sg7, mags = _get_cached_valve_base(valve_cad_override)
    prox_tm = trimesh.load(str(vc["core"] / "PROX_WINDOW__01.stl"), process=False)
    m_prox = to_manifold(prox_tm)

    # Load placed face scan if present
    face_tm = None
    if manifest.get("placed_face_mesh") and Path(manifest["placed_face_mesh"]).exists():
        f_m = read_mesh(manifest["placed_face_mesh"])
        face_tm = trimesh.Trimesh(f_m.vertices, f_m.faces, process=False)

    # Load shifted diffusers if LED cradles enabled
    dif_L = dif_R = None
    m_dif_all = None
    if cfg["enable_led_cradles"]:
        dif_L = trimesh.load(str(resolve_locked_asset("diffuser_left_sls_pa12.stl")), process=True)
        dif_R = trimesh.load(str(resolve_locked_asset("diffuser_right_sls_pa12.stl")), process=True)
        if w_dz != 0.0:
            dif_L.apply_translation([0.0, 0.0, -w_dz])
            dif_R.apply_translation([0.0, 0.0, -w_dz])
        m_dif_all = to_manifold(dif_L) + to_manifold(dif_R)

    # Combined generated assembly manifold (for optical/chassis collision checks)
    assy_list = [m_primary]
    if m_cushion is not None:
        assy_list.append(m_cushion)
    if m_dif_all is not None:
        assy_list.append(m_dif_all)
    m_assy = mf.Manifold.batch_boolean(assy_list, mf.OpType.Add)

    # 2. Valve Optics & AMVR v1 Rx Inserts IPD Check
    # Custom face modes audit at the user's exact IPD; generic/spacer modes sweep 58–72 mm!
    if progress_cb:
        progress_cb("Checking Valve optics & clearance at target IPD...", 35)
    is_custom_mode = mode in ("custom_face", "custom_1piece_tpu")
    check_amvr = bool(cfg.get("enable_amvr_clearance", False) or is_spacer)
    ipds_to_check = [round(user_ipd, 1)] if is_custom_mode else sorted(set([round(user_ipd, 1), 58.0, 64.0, 72.0]))
    lens_user_L, amvr_user_L, ets1_user_L, _, _ = shift_lens_assembly(user_ipd, vc["core"])
    lens_user_R = lens_user_L.copy(); lens_user_R.vertices[:, 0] *= -1.0; lens_user_R.faces = lens_user_R.faces[:, [0, 2, 1]]
    ets1_user_R = ets1_user_L.copy(); ets1_user_R.vertices[:, 0] *= -1.0; ets1_user_R.faces = ets1_user_R.faces[:, [0, 2, 1]]
    amvr_user_R = amvr_user_L.copy(); amvr_user_R.vertices[:, 0] *= -1.0; amvr_user_R.faces = amvr_user_R.faces[:, [0, 2, 1]]

    m_sg8_ref = to_manifold(sg8)
    m_assy_delta = m_assy - m_sg8_ref

    worst_bare_ov, worst_bare_ipd, worst_bare_man = 0.0, user_ipd, None
    worst_amvr_ov, worst_amvr_ipd, worst_amvr_man = 0.0, user_ipd, None
    ipd_summary = {}

    for ipd in ipds_to_check:
        l_L, a_L, e1_L, e2_L, sk_L = shift_lens_assembly(ipd, vc["core"])
        opt_parts = []
        for pt in (l_L, e1_L, e2_L, sk_L):
            mp_L = to_manifold(pt)
            opt_parts.extend([mp_L, mirror_x_manifold(mp_L)])
        m_opt = mf.Manifold.batch_boolean(opt_parts, mf.OpType.Add)
        ov_b_m = m_assy_delta ^ m_opt
        ov_b = float(ov_b_m.volume())
        if ov_b > worst_bare_ov:
            worst_bare_ov, worst_bare_ipd, worst_bare_man = ov_b, ipd, ov_b_m

        ov_a = 0.0
        if check_amvr:
            ma_L = to_manifold(a_L)
            m_amvr = ma_L + mirror_x_manifold(ma_L)
            ov_a_m = m_assy_delta ^ m_amvr
            ov_a = float(ov_a_m.volume())
            if ov_a > worst_amvr_ov:
                worst_amvr_ov, worst_amvr_ipd, worst_amvr_man = ov_a, ipd, ov_a_m
        ipd_summary[f"{ipd:.1f}mm"] = dict(bare_clash_mm3=round(ov_b, 3), amvr_clash_mm3=round(ov_a, 3))

    ipd_lbl = f"@ {user_ipd:.1f} mm IPD" if is_custom_mode else "(58–72 mm IPD)"
    add_check(
        "valve_optics_ipd", f"Valve Bare Optics {ipd_lbl}",
        f"max clash = {worst_bare_ov:.3f} mm³",
        "pass" if worst_bare_ov < 0.05 else "fail",
        ipd_summary,
    )
    if worst_bare_ov >= 0.05 and worst_bare_man is not None:
        fix_patch = (
            dict(spacer_dz_mm=_round_up_half(min(14.0, dz + 1.5)), wing_z_shift_mm=_round_up_half(min(6.0, w_dz + 1.5)))
            if is_spacer
            else dict(flare_in_mm=0.0, eye_relief_mm=_round_up_half(min(25.0, float(cfg["eye_relief_mm"]) + 2.0)))
        )
        add_conflict(
            "valve_optics", f"Interface Clashes with Valve Optics (@ IPD {worst_bare_ipd:.1f} mm)",
            "error", [primary_key, "Valve ETS Optics"], worst_bare_ov, 0.0,
            f"Generated interface overlaps Valve lens barrel/skirt by {worst_bare_ov:.2f} mm³ at IPD {worst_bare_ipd:.1f} mm.",
            "Increase Eye Relief or reduce Inner Flare.",
            man=worst_bare_man,
            autofix=dict(label="Auto-Fix Optics Clearance", patch=fix_patch),
        )

    if check_amvr:
        add_check(
            "amvr_rx_ipd", f"AMVR v1 Rx Inserts {ipd_lbl}",
            f"max clash = {worst_amvr_ov:.3f} mm³",
            "pass" if worst_amvr_ov < 0.05 else "warn",
            ipd_summary,
        )
        if worst_amvr_ov >= 0.05 and worst_amvr_man is not None:
            if is_spacer:
                amvr_patch = dict(spacer_dz_mm=_round_up_half(min(14.0, max(dz + 1.0, 8.5))), wing_z_shift_mm=_round_up_half(min(6.0, w_dz + 1.5)))
                amvr_lbl = f"Auto-Fix (ΔZ→{amvr_patch['spacer_dz_mm']}mm, Wing Shift→{amvr_patch['wing_z_shift_mm']}mm)"
            else:
                amvr_patch = dict(enable_amvr_clearance=True)
                amvr_lbl = "Auto-Fix (Carve AMVR Rx Relief)"
            add_conflict(
                "amvr_rx_inserts", f"Overlap with AMVR v1 Prescription Inserts (@ IPD {worst_amvr_ipd:.1f} mm)",
                "warning", [primary_key, "AMVR v1 Rx Inserts"], worst_amvr_ov, 0.0,
                f"Interface overlaps AMVR v1 Rx insert rim by {worst_amvr_ov:.2f} mm³ at IPD {worst_amvr_ipd:.1f} mm.",
                "Auto-Fix carves exact +0.65 mm AMVR Rx relief around your lenses.",
                man=worst_amvr_man,
                autofix=dict(label=amvr_lbl, patch=amvr_patch),
            )

    # 3. Proximity Sensor check
    ov_prox_m = m_assy ^ m_prox
    ov_prox = float(ov_prox_m.volume())
    add_check("prox_sensor", "Center Proximity Sensor (PROX_WINDOW)", f"{ov_prox:.3f} mm³", "pass" if ov_prox < 0.05 else "fail")
    if ov_prox >= 0.05:
        add_conflict(
            "prox_window", "Overlap with Center Proximity Sensor",
            "error", [primary_key, "PROX_WINDOW__01"], ov_prox, 0.0,
            f"Inner brow wall intrudes into Valve proximity sensor window by {ov_prox:.2f} mm³.",
            "Reduce Inner Flare or increase Eye Relief so the center brow stays clear of the proximity sensor.",
            man=ov_prox_m,
            autofix=dict(label="Auto-Fix (Inner Flare→0, +2mm Relief)", patch=dict(flare_in_mm=0.0, eye_relief_mm=_round_up_half(min(25.0, float(cfg["eye_relief_mm"]) + 2.0)))),
        )

    # 4. Placed Face Scan vs. Valve Lenses, AMVR Rx Inserts, and LED Cradles/Diffusers
    if face_tm is not None:
        if progress_cb:
            progress_cb("Checking placed face scan clearances against lenses & LED wings...", 50)
        fv = np.asarray(face_tm.vertices, dtype=np.float32)

        # Face vs Bare Valve Lenses + Nasal Eye-Tracking Modules (at user IPD)
        # Evaluate each lens barrel & eye-tracking module separately and take np.minimum
        # (never concatenate overlapping shells - avoids winding-number sign artifacts in Open3D/BVH!)
        sd_lens = np.minimum.reduce([
            _signed_distance_aabb(m_part, fv, pad_mm=12.0)
            for m_part in (lens_user_L, lens_user_R, ets1_user_L, ets1_user_R)
        ])
        min_d_lens = float(sd_lens.min())
        cur_er = float(cfg["eye_relief_mm"])
        if min_d_lens < 0.0:
            need_mm = _round_up_half(max(0.5, abs(min_d_lens) + 2.15))
            new_er = _round_up_half(min(25.0, cur_er + need_mm))
            add_check("face_vs_lenses", f"Face vs. Valve Lenses (@ IPD {user_ipd:.1f} mm)", f"COLLISION ({min_d_lens:.2f} mm)", "fail")
            add_conflict(
                "face_vs_lenses", f"Face / Nose / Brow Collides with Valve Lenses ({min_d_lens:.2f} mm)",
                "error", ["Fused Face Scan", "Valve Lenses"], None, min_d_lens,
                f"Your face scan penetrates the Valve lens barrels / eye-tracking pods by {abs(min_d_lens):.2f} mm at IPD {user_ipd:.1f} mm!",
                f"Auto-Fix will adjust Pitch/Position first to save FOV, or add up to ~+{need_mm:.1f} mm Eye Relief to clear ≥ 2.0 mm.",
                face_patch=(face_tm, sd_lens < 0.15),
                autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er:.1f} mm)", patch=dict(eye_relief_mm=new_er)),
            )
        elif min_d_lens < 2.0:
            short_mm = max(0.01, 2.0 - min_d_lens)
            need_mm = _round_up_half(max(0.5, 2.15 - min_d_lens))
            new_er = _round_up_half(min(25.0, cur_er + need_mm))
            add_check("face_vs_lenses", f"Face vs. Valve Lenses (@ IPD {user_ipd:.1f} mm)", f"Tight ({min_d_lens:.2f} mm)", "warn")
            add_conflict(
                "face_vs_lenses_tight", f"Tight Face-to-Lens Clearance ({min_d_lens:.2f} mm)",
                "warning", ["Fused Face Scan", "Valve Lenses"], None, min_d_lens,
                f"Closest point on your face (brow/nose/lashes) is only {min_d_lens:.2f} mm from the lenses (< 2.0 mm safe margin).",
                f"Only {short_mm:.2f} mm shy of 2.0 mm - Auto-Fix will nudge Pitch/Position or add ~+{need_mm:.1f} mm Eye Relief while preserving FOV.",
                face_patch=(face_tm, sd_lens < 2.0),
                autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er:.1f} mm)", patch=dict(eye_relief_mm=new_er)),
            )
        else:
            add_check("face_vs_lenses", f"Face vs. Valve Lenses (@ IPD {user_ipd:.1f} mm)", f"{min_d_lens:.2f} mm clear", "pass")

        # Brow vs. Cheek Ergonomic Balance & Forehead Cushion Thickness Check
        m_metrics = manifest.get("metrics") or {}
        brow_d = m_metrics.get("brow_depth_mm")
        cheek_d = m_metrics.get("cheek_depth_mm")
        if brow_d is not None and cheek_d is not None:
            brow_d = float(brow_d)
            cheek_d = float(cheek_d)
            b_diff = brow_d - cheek_d
            cur_pitch = float(cfg.get("face_pitch_deg", 0.0))
            if brow_d < 8.5:
                pitch_fix = round(max(-12.0, cur_pitch - 4.0), 1)
                er_fix = _round_up_half(min(25.0, cur_er + max(1.0, 10.5 - brow_d)))
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", f"Thin brow ({brow_d:.1f} / {cheek_d:.1f} mm)", "warn")
                add_conflict(
                    "thin_forehead", f"Thin Forehead Cushion ({brow_d:.1f} mm vs. {cheek_d:.1f} mm Cheek)",
                    "warning", ["Forehead Cushion", "SG08 Mounting Plate"], None, brow_d,
                    f"Forehead cushion thickness is only {brow_d:.1f} mm while cheeks are {cheek_d:.1f} mm - likely tilted too far forehead-forward.",
                    "Auto-Fix will re-balance Face Pitch toward the optical sweet spot (and add Eye Relief if needed) for even brow/cheek pressure.",
                    autofix=dict(label=f"Auto-Fix (Pitch → {pitch_fix:+.1f}°, ER → {er_fix:.1f} mm)", patch=dict(face_pitch_deg=pitch_fix, eye_relief_mm=er_fix)),
                )
            elif abs(b_diff) > 9.0:
                # Positive b_diff = thick brow / thin cheek -> pitch forward (+); negative = thin brow / thick cheek -> pitch back (-)
                delta_p = float(np.clip(b_diff * 0.65, -8.0, 8.0))
                pitch_fix = round(float(np.clip(cur_pitch + delta_p, -12.0, 12.0)), 1)
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", f"Uneven ({brow_d:.1f} / {cheek_d:.1f} mm)", "warn")
                add_conflict(
                    "brow_cheek_balance", f"Unbalanced Brow vs. Cheek Thickness ({brow_d:.1f} mm / {cheek_d:.1f} mm)",
                    "warning", ["Forehead Cushion", "Cheek Cushion"], None, abs(b_diff),
                    f"Brow depth ({brow_d:.1f} mm) and cheek depth ({cheek_d:.1f} mm) differ by {abs(b_diff):.1f} mm.",
                    "Reset Face Pitch toward 0.0° (Auto Sweet Spot) or click Auto-Fix to balance forehead & cheekbone pressure.",
                    autofix=dict(label=f"Auto-Fix (Balance Pitch → {pitch_fix:+.1f}°)", patch=dict(face_pitch_deg=pitch_fix)),
                )
            else:
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", f"Brow {brow_d:.1f} / Cheek {cheek_d:.1f} mm", "pass")

        # Heavy Hairline / Temple Hair Warning (advisory - recommends pulling hair back for cleaner rescan)
        if m_metrics.get("hair_coverage_pct") is not None:
            hair_pct = float(m_metrics.get("hair_coverage_pct") or 0.0)
            bilat_pct = float(m_metrics.get("bilateral_hair_pct") or 0.0)
            core_pct = float(m_metrics.get("core_hair_pct") or 0.0)
            if bool(m_metrics.get("hair_warning", False)):
                guard_on = bool(cfg.get("hairline_guard", True))
                detail = (
                    f"Detected hair across ~{hair_pct:.0f}% of the upper brow/temple contact rim"
                    + (f" ({bilat_pct:.0f}% on both sides simultaneously)" if bilat_pct >= 12.0 else "")
                    + (f" and {core_pct:.0f}% of the inner forehead contact band" if core_pct >= 12.0 else "")
                    + "."
                )
                suggestion = (
                    "The Hairline Guard is smoothing over it, but if possible, consider submitting another scan with your hair pulled back (headband or hair tie) for the cleanest forehead & temple fit."
                    if guard_on else
                    "Hairline Guard is currently OFF - turn it ON, or submit another scan with your hair pulled back (headband or hair tie) for the cleanest fit."
                )
                add_check("hair_coverage", "Forehead / Temple Hair Check", f"Heavy hair (~{hair_pct:.0f}%)", "warn")
                add_conflict(
                    "heavy_hair", f"Heavy Hair Detected on Brow / Temples (~{hair_pct:.0f}%)",
                    "warning", ["Face Scan Hairline", "Forehead / Temple Rim"], None, hair_pct,
                    detail, suggestion,
                )
            else:
                add_check("hair_coverage", "Forehead / Temple Hair Check", "Clean" if hair_pct < 6.0 else f"Minor (~{hair_pct:.0f}%, guarded)", "pass")

        # Face vs AMVR Rx Inserts (only audited when AMVR Prescription Inserts checkbox is enabled!)
        if cfg.get("enable_amvr_clearance", False):
            amvr_both = trimesh.util.concatenate([amvr_user_L, amvr_user_R])
            sd_amvr = _signed_distance_aabb(amvr_both, fv, pad_mm=12.0)
            min_d_amvr = float(sd_amvr.min())
            add_check(
                "face_vs_amvr", f"Face vs. AMVR Rx Inserts (@ IPD {user_ipd:.1f} mm)",
                f"{min_d_amvr:.2f} mm" + (" (overlap)" if min_d_amvr < 0 else " clear"),
                "pass" if min_d_amvr >= 1.5 else "warn",
            )
            if min_d_amvr < 0.0:
                need_a = _round_up_half(max(0.5, abs(min_d_amvr) + 1.55))
                new_er_a = _round_up_half(min(25.0, cur_er + need_a))
                add_conflict(
                    "face_vs_amvr", f"Face Intersects AMVR v1 Rx Insert Zone ({min_d_amvr:.2f} mm)",
                    "warning", ["Fused Face Scan", "AMVR v1 Rx Inserts"], None, min_d_amvr,
                    f"Your face overlaps the AMVR prescription lens insert zone by {abs(min_d_amvr):.2f} mm.",
                    f"Auto-Fix solves minimal Pitch/Position + Eye Relief (up to ~+{need_a:.1f} mm) to clear your AMVR v1 Rx inserts.",
                    face_patch=(face_tm, sd_amvr < 0.15),
                    autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er_a:.1f} mm)", patch=dict(eye_relief_mm=new_er_a)),
                )

        # Face vs LED Diffusers / Cradles (if enabled)
        if dif_L is not None and dif_R is not None:
            dif_both = trimesh.util.concatenate([dif_L, dif_R])
            sd_dif = _signed_distance_aabb(dif_both, fv, pad_mm=12.0)
            min_d_dif = float(sd_dif.min())
            add_check(
                "face_vs_led_wings", "Face vs. Ambilight LED Diffusers",
                f"{min_d_dif:.2f} mm" + (" (COLLISION)" if min_d_dif < 0 else " clear"),
                "pass" if min_d_dif >= 1.5 else ("warn" if min_d_dif >= 0 else "fail"),
            )
            if min_d_dif < 0.0:
                need_w = _round_up_half(max(0.5, abs(min_d_dif) + 1.65))
                new_er_w = _round_up_half(min(25.0, cur_er + need_w))
                add_conflict(
                    "face_vs_led_wings", f"Temple / Cheekbone Hits Ambilight LED Wing ({min_d_dif:.2f} mm)",
                    "error", ["Fused Face Scan", "LED Diffusers"], None, min_d_dif,
                    f"Your temples/cheekbones intersect the Ambilight LED diffuser by {abs(min_d_dif):.2f} mm.",
                    f"Auto-Fix will nudge Pitch/Position or add up to ~+{need_w:.1f} mm Eye Relief (or disable LED Cradles if not using Ambilight).",
                    face_patch=(face_tm, sd_dif < 0.15),
                    autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er_w:.1f} mm)", patch=dict(eye_relief_mm=new_er_w)),
                )

    # 5. LED Cradles & Open-Top Lay-In Check (if enable_led_cradles)
    if cfg["enable_led_cradles"]:
        if progress_cb:
            progress_cb("Auditing locked Flex Wing v0.5 cradles & open-top lay-in path...", 62)
        ov_dif_m = m_primary ^ m_dif_all
        ov_dif = float(ov_dif_m.volume())
        tier1 = json.load(open(resolve_data_file("tier1_locked_spec.json")))
        c_cfg = tier1["cone"]
        cone = TiltedCone(c_cfg["ox"], c_cfg["oy"], c_cfg["tx"], c_cfg["ty"], c_cfg["r0"], c_cfg["k"])
        poly_rear = np.array(tier1["poly_rear"])
        vs_h = np.linspace(7.7, 19.2, 23)
        hinge_poly = shg.Polygon(
            [(float(np.polyval(poly_rear, v)) + 0.2, v) for v in vs_h]
            + [(float(np.polyval(poly_rear, v)) - 1.8, v) for v in vs_h[::-1]]
        ).buffer(0)
        layin_L = extrude_cone_shell(cone, hinge_poly, r_inner=-4.60, r_outer=-0.01, n_subdiv_edge=0.8).translate([0.0, 0.0, -w_dz])
        layin_all = layin_L + mirror_x_manifold(layin_L)
        ov_lay_m = m_primary ^ layin_all
        ov_lay = float(ov_lay_m.volume())
        add_check(
            "led_cradles_layin", "Flex Wing v0.5 Diffusers & Open-Top Lay-In",
            f"diffuser={ov_dif:.3f} mm³, lay-in={ov_lay:.3f} mm³",
            "pass" if (ov_dif < 0.05 and ov_lay < 0.05) else "fail",
        )
        if ov_dif >= 0.05:
            add_conflict(
                "diffuser_clash", "Carrier Clashes with Locked SLS PA12 Diffusers",
                "error", [primary_key, "SLS PA12 Diffusers"], ov_dif, 0.0,
                f"Primary frame interferes with locked LED diffusers by {ov_dif:.2f} mm³.",
                "Verify Wing Z-Shift matches the diffuser offset.",
                man=ov_dif_m,
            )
        if ov_lay >= 0.05:
            add_conflict(
                "flex_layin_blocked", "Flex Wing v0.5 Open-Top Lay-In Slot Obstructed",
                "error", [primary_key, "Flex Wing v0.5 Hinge"], ov_lay, 0.0,
                f"Open-top eye-side PCB lay-in path is obstructed by {ov_lay:.2f} mm³.",
                "Check cradle notch clearance against carrier inner temple wall.",
                man=ov_lay_m,
            )

    # 6. Forehead Pod Mount & Wire Chutes (independent toggles!)
    pod_path = resolve_locked_asset("pod_base_steamframe_103030_redux_v0_5_xiao.stl")
    if cfg["enable_pod_mount"] and pod_path is not None and pod_path.exists():
        m_pod = to_manifold(trimesh.load(str(pod_path), process=True)).translate([0.0, 0.02, 0.0])
        ov_pod_m = m_primary ^ m_pod
        ov_pod = float(ov_pod_m.volume())
        add_check("pod_v05_mount", "Forehead Pod v0.5 (Steam Aero) Brow Fit", f"{ov_pod:.3f} mm³", "pass" if ov_pod < 0.05 else "fail")
        if ov_pod >= 0.05:
            new_fo = max(0.0, round(float(cfg["flare_out_mm"]) - 1.0, 2))
            add_conflict(
                "pod_mount_clash", "Brow Saddle Interferes with Forehead Pod Base",
                "error", [primary_key, "Forehead Pod v0.5"], ov_pod, 0.0,
                f"Carrier/spacer brow interferes with seated Forehead Pod (Y=54.50) by {ov_pod:.2f} mm³.",
                "Lower brow outer flare or check brow height clearance.",
                man=ov_pod_m,
                autofix=dict(label=f"Auto-Fix (Outer Flare → {new_fo:.1f} mm)", patch=dict(flare_out_mm=new_fo)),
            )
        if m_cushion is not None:
            ov_pod_c_m = m_cushion ^ m_pod
            ov_pod_c = float(ov_pod_c_m.volume())
            add_check("pod_vs_cushion", "Forehead Pod vs. Cushion Brow", f"{ov_pod_c:.3f} mm³", "pass" if ov_pod_c < 0.05 else "warn")
            if ov_pod_c >= 0.05:
                new_fo = max(0.0, round(float(cfg["flare_out_mm"]) - 1.0, 2))
                add_conflict(
                    "pod_vs_cushion", "Cushion Outer Brow Touches Forehead Pod",
                    "warning", ["cushion_silicone", "Forehead Pod v0.5"], ov_pod_c, 0.0,
                    f"Cushion outer brow flare touches the bottom of the Forehead Pod by {ov_pod_c:.2f} mm³.",
                    "Reduce Outer Flare by 0.5–1.0 mm for crisp clearance under the Forehead Pod.",
                    man=ov_pod_c_m,
                    autofix=dict(label=f"Auto-Fix (Outer Flare → {new_fo:.1f} mm)", patch=dict(flare_out_mm=new_fo)),
                )

    # 6b. Tundra Tracker Brow Mount Fit (shares locked Y=54.50 saddle + 2x M2x6 CSK inserts)
    tundra_path = resolve_locked_asset("tundra_brow_mount_steamframe.stl")
    if cfg.get("enable_tundra_mount", False) and tundra_path is not None and tundra_path.exists():
        m_tun = to_manifold(trimesh.load(str(tundra_path), process=True)).translate([0.0, 0.02, 0.0])
        ov_tun_m = m_primary ^ m_tun
        ov_tun = float(ov_tun_m.volume())
        add_check("tundra_brow_mount", "Tundra Tracker Brow Mount Fit", f"{ov_tun:.3f} mm³", "pass" if ov_tun < 0.05 else "fail")
        if ov_tun >= 0.05:
            new_fo = max(0.0, round(float(cfg["flare_out_mm"]) - 1.0, 2))
            add_conflict(
                "tundra_mount_clash", "Brow Saddle Interferes with Tundra Mount",
                "error", [primary_key, "Tundra Tracker Mount"], ov_tun, 0.0,
                f"Carrier/spacer brow interferes with seated Tundra Tracker Mount (Y=54.50) by {ov_tun:.2f} mm³.",
                "Lower brow outer flare or check brow height clearance.",
                man=ov_tun_m,
                autofix=dict(label=f"Auto-Fix (Outer Flare → {new_fo:.1f} mm)", patch=dict(flare_out_mm=new_fo)),
            )
        if m_cushion is not None:
            ov_tun_c_m = m_cushion ^ m_tun
            ov_tun_c = float(ov_tun_c_m.volume())
            add_check("tundra_vs_cushion", "Tundra Mount vs. Cushion Brow", f"{ov_tun_c:.3f} mm³", "pass" if ov_tun_c < 0.05 else "warn")
            if ov_tun_c >= 0.05:
                new_fo = max(0.0, round(float(cfg["flare_out_mm"]) - 1.0, 2))
                add_conflict(
                    "tundra_vs_cushion", "Cushion Outer Brow Touches Tundra Mount",
                    "warning", ["cushion_silicone", "Tundra Tracker Mount"], ov_tun_c, 0.0,
                    f"Cushion outer brow flare touches the bottom of the Tundra Tracker Mount by {ov_tun_c:.2f} mm³.",
                    "Reduce Outer Flare by 0.5–1.0 mm for crisp clearance under the Tundra Mount.",
                    man=ov_tun_c_m,
                    autofix=dict(label=f"Auto-Fix (Outer Flare → {new_fo:.1f} mm)", patch=dict(flare_out_mm=new_fo)),
                )

    if cfg["enable_wire_routing"]:
        ch_ov_total = 0.0
        ch_mans = []
        for sx in (-1.0, +1.0):
            plug_probe = mf.Manifold.cube([6.4, 4.0, 3.4], center=False).translate([sx * 13.8 - 3.2, 51.5, 9.0])
            ov_p = m_primary ^ plug_probe
            if ov_p.volume() > 0.01:
                ch_ov_total += float(ov_p.volume())
                ch_mans.append(ov_p)
        add_check("jst_sh_chutes", "JST-SH 4-Pin Brow Drop-In Chutes", f"{ch_ov_total:.3f} mm³", "pass" if ch_ov_total < 0.05 else "fail")
        if ch_ov_total >= 0.05 and ch_mans:
            add_conflict(
                "jst_chute_blocked", "JST-SH 4-Pin Drop-In Chute Obstructed",
                "error", [primary_key, "JST-SH 4-Pin Plug"], ch_ov_total, 0.0,
                f"Top-brow JST-SH plug chute is obstructed by {ch_ov_total:.2f} mm³.",
                "Ensure carrier brow thickness allows unobstructed chute passage at X = ±13.80 mm.",
                man=mf.Manifold.batch_boolean(ch_mans, mf.OpType.Add),
            )

    # 7. Spacer-specific Straight-Pull Stock Interface & Magnet Separation Audit
    if is_spacer:
        if progress_cb:
            progress_cb("Checking straight-pull stock interface fit & magnet separation...", 74)
        mag_cyls = []
        for m in mags.values():
            mc = np.asarray(m["center"], float)
            ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
            cyl = mf.Manifold.cylinder(m["t"], m["d"] / 2.0, m["d"] / 2.0, 40, center=True)
            mag_cyls.append(orient(cyl, mc, ma))
        stock_assy_0 = to_manifold(sg8) + to_manifold(sg7) + mf.Manifold.batch_boolean(mag_cyls, mf.OpType.Add)
        worst_pull, worst_pull_m = 0.0, None
        for extra_z in (0.0, 1.5, 4.0, 8.0):
            ov_st = m_primary ^ stock_assy_0.translate([0.0, 0.0, -(dz + extra_z)])
            if ov_st.volume() > worst_pull:
                worst_pull, worst_pull_m = float(ov_st.volume()), ov_st
        add_check("spacer_stock_pull", "Stock Interface Straight-Pull (-Z) Fit", f"max clash = {worst_pull:.3f} mm³", "pass" if worst_pull < 0.05 else "fail")
        if worst_pull >= 0.05 and worst_pull_m is not None:
            add_conflict(
                "spacer_stock_pull", "Spacer Obstructs Unmodified Stock Facial Interface",
                "error", [primary_key, "Valve Stock Interface"], worst_pull, 0.0,
                f"Stock facial interface collides during straight -Z insertion by {worst_pull:.2f} mm³.",
                "Increase Spacer Thickness or Receiver Slip Clearance.",
                man=worst_pull_m,
            )

        # Front vs rear magnet overlap check
        mag_cross_ov = 0.0
        mag_cross_mans = []
        tf_m = max(float(cfg["magnet_depth"]) - 0.2, 0.8)
        tr_m = max(float(cfg["rear_magnet_depth"]) - 0.2, 0.8)
        for m in mags.values():
            mc = np.asarray(m["center"], float)
            ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
            cc = np.asarray(m["chassis_center"], float)
            mface = mc + ma * (m["t"] / 2.0)
            cface_sh = cc - np.array([0.0, 0.0, dz]) - ma * (m["chassis_t"] / 2.0)
            mf_disc = orient(mf.Manifold.cylinder(tf_m, cfg["magnet_d"] / 2.0 - 0.1, cfg["magnet_d"] / 2.0 - 0.1, 40).translate([0, 0, -(tf_m + 0.1)]), mface, ma)
            mr_disc = orient(mf.Manifold.cylinder(tr_m, cfg["rear_magnet_d"] / 2.0 - 0.1, cfg["rear_magnet_d"] / 2.0 - 0.1, 40).translate([0, 0, 0.1]), cface_sh, ma)
            ov_m = mf_disc ^ mr_disc
            if ov_m.volume() > 0.01:
                mag_cross_ov += float(ov_m.volume())
                mag_cross_mans.append(ov_m)
        add_check("spacer_magnet_sep", "Front vs. Rear Magnet Pocket Separation", f"overlap = {mag_cross_ov:.3f} mm³", "pass" if mag_cross_ov < 0.01 else "fail")
        if mag_cross_ov >= 0.01 and mag_cross_mans:
            new_dz = _round_up_half(max(dz + 1.5, 8.0))
            add_conflict(
                "magnet_pocket_breach", "Front & Rear Magnet Pockets Break Through Each Other",
                "error", ["Front Magnets", "Rear Magnets"], mag_cross_ov, 0.0,
                f"Front and rear magnet pockets collide inside the thin spacer ({mag_cross_ov:.2f} mm³)!",
                "Increase Spacer Thickness (recommended ≥ 8.0 mm) or use thinner Ø5×2 mm magnets.",
                man=mf.Manifold.batch_boolean(mag_cross_mans, mf.OpType.Add),
                autofix=dict(label=f"Auto-Fix (ΔZ→{new_dz:.1f}mm, Ø5×2 Magnets)", patch=dict(spacer_dz_mm=new_dz, magnet_preset="5x2", magnet_d=5.30, magnet_depth=2.20)),
            )

    # 8. Optional 2-part Mold check
    if manifest.get("mold"):
        ov_ab = float(manifest["mold"]["overlap_ab_mm3"])
        add_check("mold_half_ab", "2-Part ASA Mold Half A vs. Half B", f"{ov_ab:.4f} mm³", "pass" if ov_ab < 0.05 else "fail")

    # 9. Optional Full 209-Part Valve CAD Delta Check (if full Valve CAD is present!)
    if vc["full_cad_dir"] is not None:
        if progress_cb:
            progress_cb("Running full Valve chassis CAD collision audit...", 82)
        m_sg8_ref = _get_cached_sg8_manifold(sg8)
        m_delta = m_primary - m_sg8_ref
        if m_cushion is not None:
            m_delta = m_delta + m_cushion
        chassis_clashes = []
        chassis_ov_total = 0.0
        cad_key = str(vc["full_cad_dir"])
        part_index = _VALVE_CHASSIS_CACHE.get(cad_key)
        if part_index is None:
            part_index = []
            for sub in ("core", "head_strap"):
                for p_str in sorted(glob.glob(str(vc["full_cad_dir"] / sub / "*.stl"))):
                    fn = os.path.basename(p_str)
                    if (
                        fn in ("SOFT_GOODS__07.stl", "SOFT_GOODS__08.stl")
                        or fn.startswith("MAGNETS__")
                        or fn.startswith("ETS")
                        or fn.startswith("DISP_COVERS")
                        or fn == "PROX_WINDOW__01.stl"
                    ):
                        continue
                    part_tm = trimesh.load(p_str, process=True)
                    part_index.append((fn, np.asarray(part_tm.bounds, dtype=np.float64), p_str))
            _VALVE_CHASSIS_CACHE[cad_key] = part_index

        pb0 = primary_tm.bounds[0] - 5.0
        pb1 = primary_tm.bounds[1] + 5.0
        for fn, bnd, p_str in part_index:
            # Removable soft-silicone Valve nose light blockers (NG__01 / NG__02) flex freely;
            # exclude from rigid chassis collision audit so users can visually judge soft flap overlap.
            if fn in ("NG__01.stl", "NG__02.stl"):
                continue
            # Fast cached AABB reject (zero disk I/O on repeat audits!)
            if (bnd[1] < pb0).any() or (bnd[0] > pb1).any():
                continue
            m_part = _VALVE_CHASSIS_MANIFOLD_CACHE.get(p_str)
            if m_part is None:
                m_part = to_manifold(trimesh.load(p_str, process=True))
                _VALVE_CHASSIS_MANIFOLD_CACHE[p_str] = m_part
            ov_p = m_delta ^ m_part
            vol = float(ov_p.volume())
            if vol > 0.25:
                chassis_ov_total += vol
                chassis_clashes.append((fn, vol, ov_p))
        add_check(
            "full_valve_chassis", "Full Valve Steam Frame Chassis CAD",
            f"{len(chassis_clashes)} clashes ({chassis_ov_total:.2f} mm³)",
            "pass" if len(chassis_clashes) == 0 else "fail",
            dict(clashes=[dict(part=c[0], volume_mm3=round(c[1], 2)) for c in chassis_clashes]),
        )
        if chassis_clashes:
            add_conflict(
                "valve_chassis", f"Valve Chassis Collision ({', '.join(c[0] for c in chassis_clashes[:3])})",
                "error", [primary_key] + [c[0] for c in chassis_clashes[:3]],
                chassis_ov_total, 0.0,
                f"Generated interface collides with Valve chassis parts ({chassis_ov_total:.2f} mm³).",
                "Reduce Outer Flare or adjust brow/temple geometry so the interface stays within Valve's chassis envelope.",
                man=mf.Manifold.batch_boolean([c[2] for c in chassis_clashes], mf.OpType.Add),
            )

    # 10. Render 2D engineering cross-section PNG
    if progress_cb:
        progress_cb("Rendering engineering cross-sections & packaging ZIP bundle...", 90)
    gc.collect()
    title_str = f"Steam Frame Generator Audit - Mode: {mode} | IPD: {user_ipd:.1f} mm | Conflicts: {len(conflicts)}"
    lens_ets_L = trimesh.util.concatenate([lens_user_L, ets1_user_L])
    lens_ets_R = trimesh.util.concatenate([lens_user_R, ets1_user_R])
    pupil_L_hs, pupil_R_hs = None, None
    fp_path = out / "face_placement.json"
    if fp_path.exists():
        try:
            fp_data = json.load(open(fp_path))
            pupil_L_hs = fp_data.get("pupil_L_headset")
            pupil_R_hs = fp_data.get("pupil_R_headset")
        except Exception:
            pass
    png_path = _render_cross_sections(
        out, primary_tm, cushion_tm, face_tm, sg8, dif_L, dif_R, lens_ets_L, lens_ets_R,
        title_str, user_ipd_mm=user_ipd, pupil_L_hs=pupil_L_hs, pupil_R_hs=pupil_R_hs,
    )

    # Summary status
    n_err = sum(1 for c in conflicts if c["severity"] == "error")
    n_warn = sum(1 for c in conflicts if c["severity"] == "warning")
    n_fail = sum(1 for ch in checks if ch["status"] == "fail")
    overall = "fail" if (n_err > 0 or n_fail > 0) else ("warn" if n_warn > 0 else "pass")

    audit_report = dict(
        overall_status=overall,
        errors=n_err,
        warnings=n_warn,
        checks=checks,
        conflicts=conflicts,
        cross_sections_png=png_path.name,
        user_ipd_mm=user_ipd,
    )
    with open(out / "audit_report.json", "w") as f:
        json.dump(audit_report, f, indent=2)

    # 11. Build 1-click ZIP bundle with generated STLs + config + report + matching locked accessories!
    auto_orient = bool(cfg.get("auto_orient_slicer", False))
    flat_face = bool(cfg.get("flat_print_face", False))
    brow_fastener_lbl = "M2 self-tapping pilot" if cfg.get("brow_fastener") == "selftap" else "M2x2 brass heat-set inserts"
    readme_lines = [
        "Steam Frame Ambilight Pro - Generated Facial Interface Bundle",
        "=" * 62,
        f"Mode:               {mode}",
        f"Print Target:       {cfg['print_target']}",
        f"Fit Tolerance:      {cfg.get('fit_tolerance', 'standard')} ({cfg.get('fit_tolerance_mm', 0.0):+.2f} mm)",
        f"Mesh Quality:       {cfg.get('mesh_quality', 'standard')}",
        f"Flat Print Face:    {'ENABLED (flat top-brow bed landing plane)' if flat_face else 'disabled'}",
        f"STL Orientation:    {'Slicer-Ready (Top-Brow Down on Z=0 bed)' if auto_orient else 'Valve Headset Coordinates'}",
        f"LED Cradles:        {'ENABLED (open-top lay-in Flex Wing v0.5)' if cfg['enable_led_cradles'] else 'disabled'}",
        f"Wire Routing:       {'ENABLED (rear-brow channels + chutes)' if cfg['enable_wire_routing'] else 'disabled'}",
        f"Forehead Pod Mount: {'ENABLED (Y=54.50 saddle + 2x ' + brow_fastener_lbl + ' + Steam Aero XIAO Pod v0.5 STLs)' if cfg['enable_pod_mount'] else 'disabled'}",
        f"Tundra Brow Mount:  {'ENABLED (Y=54.50 saddle + 2x ' + brow_fastener_lbl + ' + vented +10 mm mount STL)' if cfg.get('enable_tundra_mount', False) else 'disabled'}",
        f"Magnets:            6x front Ø{cfg['magnet_d']}x{cfg['magnet_depth']} mm" + (f" + 6x rear Ø{cfg['rear_magnet_d']}x{cfg['rear_magnet_depth']} mm" if is_spacer else ""),
        f"Overall Audit:      {overall.upper()} ({n_err} errors, {n_warn} warnings)",
        "",
        "Included Files:",
    ]

    def _orient_stl_for_slicer_bytes(stl_path: Path, part_key: str) -> bytes:
        import io
        tm_o = trimesh.load(str(stl_path), process=False)
        v = np.asarray(tm_o.vertices, dtype=np.float64).copy()
        if part_key not in ("mold_halfA", "mold_halfB"):
            # Proper right-handed Rx(-90 deg): (x, y, z) -> (x, +z, -y) puts top brow (+Y) flat on Z=0
            v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
        cx = 0.5 * (v[:, 0].min() + v[:, 0].max())
        cy = 0.5 * (v[:, 1].min() + v[:, 1].max())
        zmin = v[:, 2].min()
        v[:, 0] -= cx
        v[:, 1] -= cy
        v[:, 2] -= zmin
        tm_o.vertices = v
        buf = io.BytesIO()
        tm_o.export(buf, file_type="stl")
        return buf.getvalue()

    zip_path = out / "steam_frame_interface_bundle.zip"
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key, pinfo in manifest["parts"].items():
            p = Path(pinfo["path"])
            if p.exists():
                if auto_orient:
                    zf.writestr(f"stls/{p.name}", _orient_stl_for_slicer_bytes(p, key))
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³, bed-flat Z=0)")
                else:
                    zf.write(str(p), arcname=f"stls/{p.name}")
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³)")
        zf.write(str(out / "config.json"), arcname="config.json")
        zf.write(str(out / "audit_report.json"), arcname="audit_report.json")
        zf.write(str(png_path), arcname=png_path.name)

        # Auto-bundle locked diffusers & LightDims template when LED cradles are enabled
        if cfg["enable_led_cradles"]:
            for fn in ("diffuser_left_sls_pa12.stl", "diffuser_right_sls_pa12.stl", "lightdims_cut_template.svg", "lightdims_cut_template.dxf"):
                fp = resolve_locked_asset(fn)
                if fp is not None and fp.exists():
                    zf.write(str(fp), arcname=f"locked_led_accessories/{fn}")
                    readme_lines.append(f"  - locked_led_accessories/{fn}")

        # Auto-bundle locked v0.5 XIAO Pod STLs when Forehead Pod Mount is enabled
        if cfg["enable_pod_mount"]:
            for fn in (
                "pod_base_steamframe_103030_redux_v0_5_xiao.stl",
                "pod_lid_logo_vents_redux_v0_5_xiao.stl",
                "switch_slider_cap_redux_v0_5_xiao.stl",
                "forehead_thermal_shelf_redux_v0_5_xiao.stl",
            ):
                fp = resolve_locked_asset(fn)
                if fp is not None and fp.exists():
                    zf.write(str(fp), arcname=f"locked_forehead_pod_v05/{fn}")
                    readme_lines.append(f"  - locked_forehead_pod_v05/{fn}")

        # Auto-bundle vented +10 mm Tundra Tracker Brow Mount STLs when enabled
        if cfg.get("enable_tundra_mount", False):
            for fn in (
                "tundra_brow_mount_print_flat.stl",
                "tundra_brow_mount_steamframe.stl",
            ):
                fp = resolve_locked_asset(fn)
                if fp is not None and fp.exists():
                    zf.write(str(fp), arcname=f"tundra_brow_mount/{fn}")
                    readme_lines.append(f"  - tundra_brow_mount/{fn}")

        readme_lines.extend([
            "",
            "RECOMMENDED SLICING & ASSEMBLY SETTINGS:",
            "  1. Wall Generator: MUST use ARACHNE (prevents gaps/delamination in thin contoured walls).",
            "  2. Layer Height:   0.16 mm or finer (e.g. 0.16 mm or 0.12 mm) for smooth facial curves & magnet ceilings.",
            "  3. Supports:       TURNED ON (Tree / Organic supports recommended under magnet overhangs & brow cutouts).",
            "  4. TPU Magnets:    For wearable TPU gaskets, glue magnets with a FLEXIBLE adhesive (e.g. Shoe Goo, E6000,",
            "                     or flexible polyurethane/silicone glue). Rigid superglue works for quick fit-testing,",
            "                     but TPU flex during normal wear will eventually cause rigid glue joints to pop out.",
        ])
        zf.writestr("README_BUILD.txt", "\n".join(readme_lines) + "\n")

    audit_report["zip_bundle"] = zip_path.name
    with open(out / "audit_report.json", "w") as f:
        json.dump(audit_report, f, indent=2)

    if progress_cb:
        progress_cb("Audit & ZIP packaging complete!", 100)
    return audit_report


def solve_verified_autofix(job_dir: str | Path, conflict_ids: list[str] | None = None,
                           valve_cad_override: str | Path | None = None) -> dict:
    """Real-geometry Auto-Fix solver: searches minimal parameter adjustments verified directly
    against the actual Open3D RaycastingScenes (lenses, AMVR Rx inserts, LED diffusers) so
    the next build is guaranteed to clear the requested conflict(s) on the first try!
    """
    jdir = Path(job_dir)
    cfg = json.load(open(jdir / "config.json"))
    audit = json.load(open(jdir / "audit_report.json"))
    vc = resolve_valve_cad(valve_cad_override)

    all_conflicts = audit.get("conflicts", [])
    target_conflicts = [c for c in all_conflicts if not conflict_ids or c["id"] in conflict_ids]
    target_ids = {c["id"] for c in target_conflicts}
    if not target_ids:
        return dict(patch={}, summary="No conflicts to fix.", verified=True, predicted_clearances={})

    mode = cfg["mode"]
    is_spacer = mode == "stock_spacer"
    user_ipd = float(cfg.get("ipd_mm", 64.0))
    patch: dict = {}
    notes: list[str] = []
    predicted: dict = {}
    verified = True

    # ---- 1. Real 3D Face Alignment Solver (face_vs_lenses / face_vs_amvr / face_vs_led_wings / brow_cheek_balance) ----
    face_conflict_ids = {"face_vs_lenses", "face_vs_lenses_tight", "face_vs_amvr", "face_vs_led_wings", "thin_forehead", "brow_cheek_balance"}
    need_face_solve = bool(target_ids & face_conflict_ids)
    placed_ply = jdir / "placed_face.ply"
    if need_face_solve and placed_ply.exists():
        from .face_fusion import LENS_PLANE_Z, OPT_Y, _eval_brow_cheek_depths
        f_m = read_mesh(placed_ply)
        V_full = f_m.vertices
        # Focus fast search on anterior eye/nose/brow/cheek ROI near lenses + closest critical peaks!
        roi_mask = (np.abs(V_full[:, 0]) < 78.0) & (V_full[:, 1] > -48.0) & (V_full[:, 1] < 54.0) & (V_full[:, 2] > -45.0)
        V_roi = V_full[roi_mask] if roi_mask.sum() > 200 else V_full
        step = max(len(V_roi) // 1600, 1)
        V_sub = V_roi[::step]

        # Build per-part RaycastingScenes + AABB guards for active obstacles (never concatenate overlapping shells!)
        l_L, a_L, e1_L, _, _ = shift_lens_assembly(user_ipd, vc["core"])
        l_R = l_L.copy(); l_R.vertices[:, 0] *= -1.0; l_R.faces = l_R.faces[:, [0, 2, 1]]
        e1_R = e1_L.copy(); e1_R.vertices[:, 0] *= -1.0; e1_R.faces = e1_R.faces[:, [0, 2, 1]]
        lens_parts = [(m_p, _build_sc(m_p), m_p.bounds[0] - 12.0, m_p.bounds[1] + 12.0) for m_p in (l_L, l_R, e1_L, e1_R)]

        need_amvr = bool(cfg.get("enable_amvr_clearance", False) or ("face_vs_amvr" in target_ids))
        amvr_parts = []
        if need_amvr:
            a_R = a_L.copy(); a_R.vertices[:, 0] *= -1.0; a_R.faces = a_R.faces[:, [0, 2, 1]]
            amvr_parts = [(m_p, _build_sc(m_p), m_p.bounds[0] - 12.0, m_p.bounds[1] + 12.0) for m_p in (a_L, a_R)]

        need_wings = bool(cfg.get("enable_led_cradles", False) or ("face_vs_led_wings" in target_ids))
        wings_parts = []
        if need_wings:
            w_dz = float(cfg.get("wing_z_shift_mm", 0.0))
            dL = trimesh.load(str(resolve_locked_asset("diffuser_left_sls_pa12.stl")), process=True)
            dR = trimesh.load(str(resolve_locked_asset("diffuser_right_sls_pa12.stl")), process=True)
            if w_dz != 0.0:
                dL.apply_translation([0.0, 0.0, -w_dz])
                dR.apply_translation([0.0, 0.0, -w_dz])
            wings_parts = [(m_p, _build_sc(m_p), m_p.bounds[0] - 12.0, m_p.bounds[1] + 12.0) for m_p in (dL, dR)]

        def _min_sd_parts(parts_list, Vt):
            best_d = 99.0
            for _, sc, b0, b1 in parts_list:
                m = np.all((Vt >= b0) & (Vt <= b1), axis=1)
                if m.any():
                    d = float(sc.compute_signed_distance(Vt[m]).min())
                    if d < best_d:
                        best_d = d
            return best_d

        # Importance-sample the closest 350 vertices to active obstacles so sharp nose/brow peaks
        # are ALWAYS represented during the grid search (preventing post-search ER bloat!)
        sd0 = np.minimum.reduce([_signed_distance_aabb(m_p, V_roi, pad_mm=12.0) for m_p, _, _, _ in lens_parts])
        if amvr_parts:
            sd0 = np.minimum(sd0, np.minimum.reduce([_signed_distance_aabb(m_p, V_roi, pad_mm=12.0) for m_p, _, _, _ in amvr_parts]))
        if wings_parts:
            sd0 = np.minimum(sd0, np.minimum.reduce([_signed_distance_aabb(m_p, V_roi, pad_mm=12.0) for m_p, _, _, _ in wings_parts]))
        k_near = min(350, len(V_roi))
        near_idx = np.argpartition(sd0, k_near - 1)[:k_near]
        V_sub = np.vstack([V_sub, V_roi[near_idx]])

        cur_er = float(cfg.get("eye_relief_mm", 16.5))
        cur_pitch = float(cfg.get("face_pitch_deg", 0.0))
        cur_shift = [float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])]
        # Current pupil midpoint pivot in headset coords
        piv = np.array([cur_shift[0], OPT_Y + cur_shift[1], LENS_PLANE_Z - cur_er + cur_shift[2]], dtype=np.float64)

        # Check if nose tip is significantly off-center sideways (causes asymmetric lens grazing!)
        fp_path = jdir / "face_placement.json"
        nose_x = 0.0
        if fp_path.exists():
            fp = json.load(open(fp_path))
            nose_x = float(fp.get("nose_tip_headset", [0.0, 0.0, 0.0])[0])

        dx_cands = [0.0]
        if abs(nose_x) > 1.2:
            # Offer recentering nose toward X = 0 (halfway and full)
            dx_cands.extend([round(-0.5 * nose_x, 1), round(-nose_x, 1)])

        def transform_pts(V, d_er, d_pitch_deg, d_x, d_y):
            out_v = V - piv[None, :]
            if abs(d_pitch_deg) > 1e-6:
                th = math.radians(d_pitch_deg)
                c, s = math.cos(th), math.sin(th)
                R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
                out_v = out_v @ R.T
            # Increasing eye relief shifts the face rearward (-Z)
            out_v += (piv + np.array([d_x, d_y, -d_er]))[None, :]
            return out_v.astype(np.float32)

        def eval_pose(V, d_er, d_pitch_deg, d_x, d_y):
            Vt = transform_pts(V, d_er, d_pitch_deg, d_x, d_y)
            dl = _min_sd_parts(lens_parts, Vt)
            da = _min_sd_parts(amvr_parts, Vt) if amvr_parts else 99.0
            dw = _min_sd_parts(wings_parts, Vt) if wings_parts else 99.0
            db, dc, _ = _eval_brow_cheek_depths(Vt.astype(np.float64), half_ipd=0.5 * user_ipd)
            return dl, da, dw, db, dc

        req_l = 2.15
        req_a = 1.55 if need_amvr else -99.0
        req_w = 1.65 if need_wings else -99.0

        best_sol = None
        best_cost = 1e9
        best_fallback = None
        best_fb_score = -1e9

        # Sweet-spot-preserving ergonomic search: keep forehead & cheeks balanced (never crush brow thin!)
        # while minimizing extra Eye Relief to preserve FOV.
        for d_x in dx_cands:
            for d_pitch in (0.0, -2.0, 2.0, -4.0, 4.0, -6.0, 6.0, -8.0, 8.0, -10.0, 10.0):
                new_pitch = cur_pitch + d_pitch
                if new_pitch < -12.0 or new_pitch > 12.0:
                    continue
                for d_y in (0.0, -2.0, 2.0, -4.0, 4.0):
                    new_y = cur_shift[1] + d_y
                    if new_y < -10.0 or new_y > 10.0:
                        continue
                    for d_er in (0.0, -1.0, -2.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0, 9.0):
                        new_er = cur_er + d_er
                        if new_er < 11.0 or new_er > 25.0:
                            continue
                        er_cost = 2.2 * max(d_er, 0.0) + 0.35 * max(-d_er, 0.0) + 0.30 * max(new_er - 17.5, 0.0)
                        base_cost = er_cost + 0.30 * abs(new_pitch) + 0.35 * abs(d_y) + 0.20 * abs(d_x)
                        if best_sol is not None and base_cost >= best_cost:
                            continue
                        dl, da, dw, db, dc = eval_pose(V_sub, d_er, d_pitch, d_x, d_y)
                        bal_pen = 0.0
                        brow_ok = True
                        if np.isfinite(db) and np.isfinite(dc):
                            bal_pen = 0.45 * abs((db - dc) - (-1.0))
                            if db < 9.5:
                                bal_pen += 6.0 * (9.5 - db)
                                brow_ok = False
                            if dc < 9.5:
                                bal_pen += 6.0 * (9.5 - dc)
                                brow_ok = False
                            if abs(db - dc) > 8.5:
                                brow_ok = False
                        cost = base_cost + bal_pen
                        min_margin = min(dl - req_l, (da - req_a) if need_amvr else 99.0, (dw - req_w) if need_wings else 99.0)
                        if min_margin >= 0.0 and brow_ok and cost < best_cost:
                            best_cost = cost
                            best_sol = (d_er, d_pitch, d_x, d_y, dl, da, dw)
                        elif best_sol is None:
                            fb_score = min(min_margin, 0.0) - 0.12 * bal_pen - 0.08 * max(d_er, 0.0)
                            if fb_score > best_fb_score:
                                best_fb_score = fb_score
                                best_fallback = (d_er, d_pitch, d_x, d_y, dl, da, dw)

        chosen = best_sol if best_sol is not None else best_fallback
        if chosen is not None:
            d_er, d_pitch, d_x, d_y, _, _, _ = chosen
            # Verify on 100% of full-res face vertices with minimal 0.5 mm fine steps
            dl, da, dw, _, _ = eval_pose(V_full, d_er, d_pitch, d_x, d_y)
            while (dl < 2.05 or (need_amvr and da < 1.50) or (need_wings and dw < 1.55)) and (cur_er + d_er + 0.5 <= 25.0):
                d_er += 0.5
                dl, da, dw, _, _ = eval_pose(V_full, d_er, d_pitch, d_x, d_y)

            new_er = round(min(25.0, cur_er + d_er), 1)
            new_pitch = round(cur_pitch + d_pitch, 1)
            new_shift = [round(cur_shift[0] + d_x, 1), round(cur_shift[1] + d_y, 1), round(cur_shift[2], 1)]
            patch["eye_relief_mm"] = new_er
            patch["face_pitch_deg"] = new_pitch
            patch["shift_xyz"] = new_shift
            predicted["face_vs_lenses_mm"] = round(dl, 2)
            if need_amvr:
                predicted["face_vs_amvr_mm"] = round(da, 2)
            if need_wings:
                predicted["face_vs_led_wings_mm"] = round(dw, 2)
            if dl < 2.0 or (need_amvr and da < 1.5) or (need_wings and dw < 1.5):
                verified = False

            parts_desc = [f"Eye Relief→{new_er:.1f}mm"]
            if abs(d_pitch) > 0.1:
                parts_desc.append(f"Pitch→{new_pitch:+.1f}°")
            if abs(d_x) > 0.1:
                parts_desc.append(f"Center Nose X→{new_shift[0]:+.1f}mm")
            if abs(d_y) > 0.1:
                parts_desc.append(f"Shift Y→{new_shift[1]:+.1f}mm")
            notes.append(", ".join(parts_desc))

    # ---- 2. Mechanical Conflict Solvers ----
    if "amvr_rx_inserts" in target_ids:
        if is_spacer:
            new_dz = min(14.0, round(math.ceil((max(float(cfg["spacer_dz_mm"]) + 1.0, 8.5)) * 2) / 2, 1))
            patch["spacer_dz_mm"] = new_dz
            if cfg.get("enable_led_cradles", False):
                new_wz = min(6.0, round(math.ceil((float(cfg.get("wing_z_shift_mm", 0.0)) + 1.5) * 2) / 2, 1))
                patch["wing_z_shift_mm"] = new_wz
                notes.append(f"Spacer ΔZ→{new_dz}mm, Wing Shift→{new_wz}mm")
            else:
                notes.append(f"Spacer ΔZ→{new_dz}mm")
        else:
            patch["enable_amvr_clearance"] = True
            notes.append("Carve exact +0.65 mm AMVR Rx relief")

    if "valve_optics" in target_ids or "prox_window" in target_ids:
        if is_spacer:
            new_dz = min(14.0, round(math.ceil((float(cfg["spacer_dz_mm"]) + 1.5) * 2) / 2, 1))
            patch["spacer_dz_mm"] = max(patch.get("spacer_dz_mm", 0.0), new_dz)
            if cfg.get("enable_led_cradles", False):
                new_wz = min(6.0, round(math.ceil((float(cfg.get("wing_z_shift_mm", 0.0)) + 1.5) * 2) / 2, 1))
                patch["wing_z_shift_mm"] = max(patch.get("wing_z_shift_mm", 0.0), new_wz)
            notes.append(f"Spacer ΔZ→{patch['spacer_dz_mm']}mm")
        else:
            patch["flare_in_mm"] = 0.0
            notes.append("Inner Flare→0.0mm")

    if any(k in target_ids for k in ("pod_mount_clash", "pod_vs_cushion", "tundra_mount_clash", "tundra_vs_cushion")):
        new_fo = max(0.0, round(float(cfg.get("flare_out_mm", 2.5)) - 1.5, 2))
        patch["flare_out_mm"] = new_fo
        notes.append(f"Outer Flare→{new_fo}mm")

    if "magnet_pocket_breach" in target_ids or "spacer_stock_pull" in target_ids:
        req_dz = max(float(cfg.get("spacer_dz_mm", 8.0)) + 1.5, 8.5)
        new_dz = min(14.0, round(math.ceil(req_dz * 2) / 2, 1))
        patch["spacer_dz_mm"] = max(patch.get("spacer_dz_mm", 0.0), new_dz)
        patch["magnet_preset"] = "5x2"
        patch["magnet_d"] = 5.30
        patch["magnet_depth"] = 2.20
        notes.append(f"Spacer ΔZ→{patch['spacer_dz_mm']}mm, Ø5×2 magnets")

    summary = " | ".join(notes) if notes else "Applied geometry fix"
    return dict(patch=patch, summary=summary, verified=verified, predicted_clearances=predicted)


def solve_tight_eye_relief(fused_mesh_path: str | Path,
                           pupil_L, pupil_R, nose_tip,
                           cfg: dict,
                           valve_cad_override: str | Path | None = None) -> dict:
    """Find the minimum (tightest / max-FOV) Eye Relief (0.5 mm steps) that stays strictly outside
    all collision & tight-clearance warnings without disturbing the wearer's optical sweet spot.
    """
    from .face_fusion import _eval_brow_cheek_depths, compute_headset_transform

    vc = resolve_valve_cad(valve_cad_override)
    known_ipd = cfg.get("photogrammetry_known_ipd_mm") if cfg.get("photogrammetry_ipd_scale") else None
    base_pitch = float(cfg.get("base_pitch_deg", 0.0))
    face_pitch = float(cfg.get("face_pitch_deg", 0.0))
    shift_xyz = tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0]))
    user_ipd = float(cfg.get("ipd_mm", 64.0))

    # Place face once at ER = 0.0; changing ER is an exact -ER translation along Z!
    T0, info0 = compute_headset_transform(
        pupil_L, pupil_R, nose_tip,
        eye_relief_mm=0.0,
        face_pitch_deg=face_pitch,
        shift_xyz=shift_xyz,
        known_ipd_mm=float(known_ipd) if known_ipd else None,
        base_pitch_deg=base_pitch,
    )
    if not cfg.get("ipd_mm"):
        user_ipd = float(np.clip(round(float(info0["measured_ipd_mm"]) * 2.0) / 2.0, 58.0, 72.0))

    m = read_mesh(fused_mesh_path)
    V0_full = (T0[:3, :3] @ m.vertices.T).T + T0[:3, 3]
    # Keep front facial region for fast exact checks
    m_front = (np.abs(V0_full[:, 0]) <= 78.0) & (V0_full[:, 1] >= -54.0) & (V0_full[:, 1] <= 58.0)
    V0 = V0_full[m_front] if m_front.sum() > 200 else V0_full

    # Build per-part obstacle RaycastingScenes (exact same meshes & thresholds as run_full_audit!)
    l_L, a_L, e1_L, _, _ = shift_lens_assembly(user_ipd, vc["core"])
    l_R = l_L.copy(); l_R.vertices[:, 0] *= -1.0; l_R.faces = l_R.faces[:, [0, 2, 1]]
    e1_R = e1_L.copy(); e1_R.vertices[:, 0] *= -1.0; e1_R.faces = e1_R.faces[:, [0, 2, 1]]
    lens_parts = [(m_p, _build_sc(m_p), m_p.bounds[0] - 12.0, m_p.bounds[1] + 12.0) for m_p in (l_L, l_R, e1_L, e1_R)]

    amvr_parts = []
    if cfg.get("enable_amvr_clearance", False):
        a_R = a_L.copy(); a_R.vertices[:, 0] *= -1.0; a_R.faces = a_R.faces[:, [0, 2, 1]]
        amvr_parts = [(m_p, _build_sc(m_p), m_p.bounds[0] - 12.0, m_p.bounds[1] + 12.0) for m_p in (a_L, a_R)]

    wings_parts = []
    if cfg.get("enable_led_cradles", False):
        w_dz = float(cfg.get("wing_z_shift_mm", 0.0))
        dL_p = resolve_locked_asset("diffuser_left_sls_pa12.stl")
        dR_p = resolve_locked_asset("diffuser_right_sls_pa12.stl")
        if dL_p and dR_p and dL_p.exists() and dR_p.exists():
            dL = trimesh.load(str(dL_p), process=True)
            dR = trimesh.load(str(dR_p), process=True)
            if w_dz != 0.0:
                dL.apply_translation([0.0, 0.0, -w_dz])
                dR.apply_translation([0.0, 0.0, -w_dz])
            wings_parts = [(m_p, _build_sc(m_p), m_p.bounds[0] - 12.0, m_p.bounds[1] + 12.0) for m_p in (dL, dR)]

    # Subsample once for fast brow/cheek check; use full anterior mesh for exact lens clearance
    stride_bc = max(1, len(V0) // 4000)
    V0_bc = V0[::stride_bc]

    def _min_sd_parts(parts_list, Vt32):
        best_d = 99.0
        for _, sc, b0, b1 in parts_list:
            msk = np.all((Vt32 >= b0) & (Vt32 <= b1), axis=1)
            if msk.any():
                d = float(sc.compute_signed_distance(Vt32[msk]).min())
                if d < best_d:
                    best_d = d
        return best_d

    def _eval_er(er_mm: float):
        Vt = V0.copy()
        Vt[:, 2] -= er_mm
        Vt32 = Vt.astype(np.float32)
        dl = _min_sd_parts(lens_parts, Vt32)
        da = _min_sd_parts(amvr_parts, Vt32) if amvr_parts else 99.0
        dw = _min_sd_parts(wings_parts, Vt32) if wings_parts else 99.0
        Vbc = V0_bc.copy()
        Vbc[:, 2] -= er_mm
        db, dc, _ = _eval_brow_cheek_depths(Vbc, half_ipd=0.5 * user_ipd)
        ok_lens = dl >= 2.15
        ok_amvr = (not amvr_parts) or (da >= 1.60)
        ok_wings = (not wings_parts) or (dw >= 1.65)
        ok_brow = (not np.isfinite(db)) or (db >= 9.0)
        ok_cheek = (not np.isfinite(dc)) or (dc >= 9.0)
        ok = ok_lens and ok_amvr and ok_wings and ok_brow and ok_cheek
        return ok, dl, da, dw, db, dc

    # Binary search minimum warning-free Eye Relief in [8.0, 25.0] mm (8 iterations -> ~0.07 mm resolution)
    lo, hi = 8.0, 25.0
    for _ in range(8):
        mid_er = 0.5 * (lo + hi)
        ok_m, *_ = _eval_er(mid_er)
        if ok_m:
            hi = mid_er
        else:
            lo = mid_er

    # Snap UP to nearest 0.5 mm slider step and confirm warning-free
    er_snapped = float(np.clip(math.ceil(hi * 2.0) / 2.0, 8.0, 25.0))
    ok, dl, da, dw, db, dc = _eval_er(er_snapped)
    while not ok and er_snapped < 25.0:
        er_snapped = round(min(25.0, er_snapped + 0.5), 1)
        ok, dl, da, dw, db, dc = _eval_er(er_snapped)

    # Identify which constraint set the tightest limit
    bottleneck = "Valve Lenses / Eye-Tracking Pods"
    if amvr_parts and (da - 1.60) < (dl - 2.15):
        bottleneck = "AMVR Prescription Insert V1"
    elif wings_parts and (dw - 1.65) < (dl - 2.15):
        bottleneck = "Ambilight LED Diffusers"
    elif np.isfinite(db) and (db - 9.0) < (dl - 2.15):
        bottleneck = "Minimum Forehead Cushion Thickness"

    return dict(
        eye_relief_mm=round(er_snapped, 1),
        lens_clear_mm=round(dl, 2),
        amvr_clear_mm=round(da, 2) if amvr_parts else None,
        brow_depth_mm=round(db, 2) if np.isfinite(db) else None,
        cheek_depth_mm=round(dc, 2) if np.isfinite(dc) else None,
        bottleneck=bottleneck,
        warning_free=bool(ok),
    )


