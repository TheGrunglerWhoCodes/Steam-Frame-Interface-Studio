"""Unified Parametric CAD Engine - Steam Frame Ambilight Pro Facial Interface Generator.

Supports 3 base modes:
  1. "custom_face"  : Custom face-fitted 2-piece Carrier + Silicone/TPU Cushion (+ optional 2-part ASA Mold & Fit-Check Ring)
  2. "stock_spacer" : Straight-Z Magnetic Spacer for Valve's 100% unmodified stock facial interface
  3. "stock_2piece" : Default left-right symmetric Valve stock-shape 2-piece Carrier + Cushion (+ optional 2-part ASA Mold)

Supports 3 independent hardware feature toggles (work in ANY combination on ALL 3 modes):
  - enable_led_cradles  : Exact locked Flex Wing v0.5 cradles (open-top eye-side lay-in U-notch v=6.9..19.9 mm)
  - enable_wire_routing : Rear-brow recessed JST-SH 4-pin wire channels + vertical top-brow drop-in chutes
  - enable_pod_mount    : Top-brow flat pod seating saddle (Y=54.50 mm) + 2x M2x2x3.2 mm brass heat-set insert pockets

Supports full user customization:
  - Pegged (customizable count, presets, or exact neck/head/clearance dims) OR Pegless Velcro-ready flat mating face
  - Print targets: FDM solid, MJF PA12 hollowed (2.0 mm SDF box-beam + symmetric drains), or Both
  - Magnet presets (Ø5x2, Ø5x3, Ø6x2, Ø7x2 OEM) or custom diameter/depth
  - Fit & comfort sliders (eye_relief_mm, face_pitch_deg, cushion_target_mm, squeeze_mm, temple_squeeze_mm,
    flare_in_mm, flare_out_mm, edge_round_mm, spacer_dz_mm, wing_z_shift_mm, optional brow_text)
"""
from __future__ import annotations

import copy
import gc
import hashlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
from importlib import import_module
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import manifold3d as mf
import numpy as np
import shapely.geometry as shg
import trimesh
from scipy import ndimage, signal
from scipy.interpolate import CubicSpline, RBFInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay, cKDTree

from . import REPO_ROOT, resolve_data_file, resolve_valve_cad
from .mesh_ops import IS_PYODIDE, RaycastingScene, marching_cubes_isosurface, read_mesh


class TiltedCone:
    """Strictly developable circular cone in 3D with arbitrary axis orientation (Gaussian curvature K === 0)."""

    def __init__(self, ox, oy, tx, ty, r0, k):
        self.ox, self.oy, self.tx, self.ty, self.r0, self.k = (
            float(ox), float(oy), float(tx), float(ty), float(r0), float(k)
        )
        self.O = np.array([self.ox, self.oy, 0.0], dtype=np.float64)
        a = np.array([self.tx, self.ty, 1.0], dtype=np.float64)
        self.a_hat = a / np.linalg.norm(a)
        up_ref = np.array([0.0, 1.0, 0.0])
        e1 = np.cross(up_ref, self.a_hat)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(self.a_hat, e1)
        self.e1, self.e2 = e1, e2

    def point(self, h, alpha, r_offset=0.0):
        R = (self.r0 + r_offset) + self.k * h
        c, s = np.cos(alpha), np.sin(alpha)
        h_ = np.asarray(h, dtype=np.float64)
        c_, s_ = np.asarray(c, dtype=np.float64), np.asarray(s, dtype=np.float64)
        R_ = np.asarray(R, dtype=np.float64)
        return (
            self.O
            + h_[..., None] * self.a_hat
            + (R_ * c_)[..., None] * self.e1
            + (R_ * s_)[..., None] * self.e2
        )

    def normal_inward(self, h, alpha):
        sec = math.sqrt(1.0 + self.k * self.k)
        c, s = np.cos(alpha), np.sin(alpha)
        rad_dir = c[..., None] * self.e1 + s[..., None] * self.e2
        n_out = (rad_dir - self.k * self.a_hat) / sec
        return -n_out

    def unfold(self, h, alpha, r_offset=0.0, h_ref=-8.0):
        r0_eff = self.r0 + r_offset
        if abs(self.k) < 1e-6:
            return h - h_ref, r0_eff * alpha
        sec = math.sqrt(1.0 + self.k * self.k)
        sin_g = abs(self.k) / sec
        h_apex = -r0_eff / self.k
        s = sec * np.abs(h - h_apex)
        s_ref = sec * abs(h_ref - h_apex)
        beta = alpha * sin_g
        sign = 1.0 if self.k < 0 else -1.0
        u = sign * (s_ref - s * np.cos(beta))
        v = s * np.sin(beta)
        return u, v

    def fold(self, u, v, r_offset=0.0, h_ref=-8.0):
        r0_eff = self.r0 + r_offset
        if abs(self.k) < 1e-6:
            return u + h_ref, v / r0_eff
        sec = math.sqrt(1.0 + self.k * self.k)
        sin_g = abs(self.k) / sec
        h_apex = -r0_eff / self.k
        s_ref = sec * abs(h_ref - h_apex)
        sign = 1.0 if self.k < 0 else -1.0
        x_pol = s_ref - sign * u
        y_pol = v
        s = np.hypot(x_pol, y_pol)
        beta = np.arctan2(y_pol, x_pol)
        alpha = beta / sin_g
        h = h_apex + (1.0 if self.k > 0 else -1.0) * (s / sec)
        return h, alpha

YC = 5.0  # Radial sweep axis origin (0, YC, Z) in Valve headset coordinates

# --------------------------------------------------------------------------- Presets & Defaults
MAGNET_PRESETS = {
    "5x2": dict(magnet_d=5.30, magnet_depth=2.20),
    "5x3": dict(magnet_d=5.30, magnet_depth=3.20),
    "6x2": dict(magnet_d=6.30, magnet_depth=2.20),
    "7x2": dict(magnet_d=7.30, magnet_depth=2.25),
}

PEG_PRESETS = {
    "std": dict(
        neck_d=3.20, neck_len=1.60, head_d=4.60, head_len=1.80,
        tip_chamfer=1.20, socket_neck_d=3.00, socket_head_d=4.60,
        tpu_neck_clearance=0.15, tpu_head_clearance=0.25,
    ),
    "fdm_strong": dict(
        neck_d=3.80, neck_len=1.70, head_d=5.40, head_len=2.00,
        tip_chamfer=1.30, socket_neck_d=3.60, socket_head_d=5.40,
        tpu_neck_clearance=0.15, tpu_head_clearance=0.25,
    ),
    "heavy": dict(
        neck_d=4.40, neck_len=1.80, head_d=6.20, head_len=2.20,
        tip_chamfer=1.40, socket_neck_d=4.20, socket_head_d=6.20,
        tpu_neck_clearance=0.15, tpu_head_clearance=0.25,
    ),
}

FIT_TOLERANCE_PRESETS = {
    "tight": -0.10,
    "standard": 0.00,
    "loose": 0.15,
}

MESH_QUALITY_PRESETS = {
    "fast": dict(phi_step_body_sp=0.48, phi_step_body=0.44, phi_step_tip_sp=0.22, phi_step_tip=0.20, n_w_sp=29, n_w=33),
    "standard": dict(phi_step_body_sp=0.32, phi_step_body=0.28, phi_step_tip_sp=0.14, phi_step_tip=0.12, n_w_sp=41, n_w=49),
    "ultra": dict(phi_step_body_sp=0.20, phi_step_body=0.18, phi_step_tip_sp=0.10, phi_step_tip=0.09, n_w_sp=53, n_w=63),
}


def default_config(mode: str = "custom_face") -> dict:
    """Return a clean, fully populated default configuration dictionary."""
    is_spacer = mode == "stock_spacer"
    is_1piece = mode == "custom_1piece_tpu"
    return dict(
        mode=mode,  # "custom_face" | "custom_1piece_tpu" | "stock_spacer" | "stock_2piece"
        # Independent hardware feature toggles
        enable_led_cradles=False if is_1piece else True,
        enable_wire_routing=False if is_1piece else True,
        enable_pod_mount=False if is_1piece else True,
        enable_tundra_mount=False,
        enable_amvr_clearance=False,
        # Print target, fit tolerance & export options
        print_target="fdm" if is_1piece else "both",  # "fdm" | "mjf" | "both"
        fit_tolerance="standard",                     # "tight" (-0.10 mm) | "standard" (0) | "loose" (+0.15 mm)
        fit_tolerance_mm=0.00,
        mesh_quality="standard",                      # "fast" | "standard" | "ultra"
        brow_fastener="heatset",                      # "heatset" (M2 brass inserts) | "selftap" (M2 direct-tap)
        auto_orient_slicer=False,                     # Rotate exported ZIP STLs top-brow-down onto Z=0 bed
        flat_print_face=False,                        # Add flat top-brow landing face for stable bed-down printing
        # Magnets
        magnet_preset="5x2" if is_spacer else "5x3",
        magnet_d=5.30,
        magnet_depth=2.20 if is_spacer else 3.20,
        magnet_plug_recess=0.24,
        magnet_backing_min=1.40,
        rear_magnet_preset="5x2",
        rear_magnet_d=5.30,
        rear_magnet_depth=2.20,
        # Spacer parameters (stock_spacer mode)
        spacer_dz_mm=8.00,
        wing_z_shift_mm=2.00 if is_spacer else 0.00,
        receiver_xy_clearance_mm=0.22,
        # Peg configuration (2-piece modes)
        peg_mode="velcro_pegless" if is_1piece else "pegged",  # "pegged" | "velcro_pegless"
        peg_preset="std",   # "std" | "compact" | "low" | "custom"
        peg_count=12,
        peg_neck_d=3.20,
        peg_neck_len=1.60,
        peg_head_d=4.60,
        peg_head_len=1.80,
        peg_tip_chamfer=1.20,
        peg_socket_neck_d=3.00,
        peg_socket_head_d=4.60,
        tpu_neck_clearance=0.15,
        tpu_head_clearance=0.25,
        peg_min_mag_dist=7.00,
        peg_min_cush_wall=1.55,
        peg_min_trench_dist=5.00,
        # Fit & comfort parameters (custom_face / custom_1piece_tpu / stock_2piece)
        ipd_mm=64.0,
        eye_relief_mm=16.5,
        base_pitch_deg=0.0,       # Auto-solved anatomical sweet-spot pitch (0 = phone-tilt-invariant neutral)
        face_pitch_deg=0.0,       # User fine-tune offset around sweet spot (-12..+12 deg)
        shift_xyz=[0.0, 0.0, 0.0],
        cushion_target_mm=8.50,
        cushion_min_mm=4.50,
        carrier_min_mm=3.20 if (mode in ("custom_face", "custom_1piece_tpu")) else 5.80,
        carrier_brow_min_mm=8.50,
        carrier_hard_min_mm=2.00,
        squeeze_mm=0.00 if is_1piece else 0.25,
        temple_squeeze_mm=0.00 if is_1piece else 0.25,
        flare_in_mm=0.00 if is_1piece else 0.50,
        flare_out_mm=1.50 if is_1piece else 1.75,
        edge_round_mm=3.00,
        surface_smoothness=0.60,  # 0.0 (raw scan) .. 1.0 (ultra-smooth molded)
        symmetry_blend=0.00,      # 0.0 (exact asymmetric face) .. 1.0 (L/R mirror-averaged)
        hairline_guard=True,      # Suppress bangs / hairline outlier spikes along top brow rim
        enable_nose_flaps=False,  # Integrated flexible TPU nose light-blocker flaps (1-Piece TPU)
        nose_blocker_type="stock",# "stock" (NG__02, full reach) | "extended" (NG__01, rear seal)
        contact_window_mm=12.0,
        skin_smooth_mm=2.8,
        skin_smooth_w=1.3,
        split_smooth_deg=9.0,
        # Optional extras
        brow_text="",
        build_mold=True if (not is_spacer and not is_1piece) else False,
        build_fit_check_ring=True if mode == "custom_face" else False,
        mjf_hollow_wall_mm=2.00,
        # Locked pod & insert interface constants (AGENTS.md - Rev 6 standardized 15.00 mm brow mount spacing!)
        mount_x=7.50,
        mount_z=14.50,
        mount_y_top=54.50,
        insert_hole_d_fdm=2.85,
        insert_hole_d_pa12=2.95,
        insert_grip_depth=2.20,
        insert_sump_d=2.45,
        chute_x=13.80,
        chute_w_x=7.20,
        hinge_notch_v_min=6.90,
        hinge_notch_v_max=19.90,
        # Adaptive radial sweep
        phi_start=-56.69,
        phi_end=236.69,
        phi_step_body=0.32 if is_spacer else 0.28,
        phi_step_tip=0.14 if is_spacer else 0.12,
        tip_dense_deg=5.0,
        tip_cosine_pts=16 if is_spacer else 18,
        n_w=41 if is_spacer else 49,
        d_smooth_deg=14.0,
        wall_smooth_deg=2.6,
        top_smooth_deg=5.0,
        tip_unsmooth_deg=6.5,
    )


def normalize_config(raw: dict | None) -> dict:
    """Merge user config dict into mode-appropriate defaults and resolve presets."""
    mode = (raw or {}).get("mode", "custom_face")
    if mode not in ("custom_face", "custom_1piece_tpu", "stock_spacer", "stock_2piece"):
        raise ValueError(f"Unsupported mode: {mode}")
    cfg = default_config(mode)
    if raw:
        for k, v in raw.items():
            if v is not None:
                cfg[k] = copy.deepcopy(v)

    # Apply magnet preset unless custom
    mp = cfg.get("magnet_preset", "custom")
    if mp in MAGNET_PRESETS and (raw is None or "magnet_d" not in raw):
        cfg["magnet_d"] = MAGNET_PRESETS[mp]["magnet_d"]
    if mp in MAGNET_PRESETS and (raw is None or "magnet_depth" not in raw):
        cfg["magnet_depth"] = MAGNET_PRESETS[mp]["magnet_depth"]

    rmp = cfg.get("rear_magnet_preset", "custom")
    if rmp in MAGNET_PRESETS and (raw is None or "rear_magnet_d" not in raw):
        cfg["rear_magnet_d"] = MAGNET_PRESETS[rmp]["magnet_d"]
    if rmp in MAGNET_PRESETS and (raw is None or "rear_magnet_depth" not in raw):
        cfg["rear_magnet_depth"] = MAGNET_PRESETS[rmp]["magnet_depth"]

    # Resolve printer fit tolerance preset
    ft = str(cfg.get("fit_tolerance", "standard")).lower()
    if ft not in FIT_TOLERANCE_PRESETS:
        ft = "standard"
    cfg["fit_tolerance"] = ft
    cfg["fit_tolerance_mm"] = float(FIT_TOLERANCE_PRESETS[ft])

    # Resolve mesh quality preset unless explicit sweep params were passed
    mq = str(cfg.get("mesh_quality", "standard")).lower()
    if mq not in MESH_QUALITY_PRESETS:
        mq = "standard"
    cfg["mesh_quality"] = mq
    mqp = MESH_QUALITY_PRESETS[mq]
    is_spacer = mode == "stock_spacer"
    if raw is None or "phi_step_body" not in raw:
        cfg["phi_step_body"] = mqp["phi_step_body_sp"] if is_spacer else mqp["phi_step_body"]
    if raw is None or "phi_step_tip" not in raw:
        cfg["phi_step_tip"] = mqp["phi_step_tip_sp"] if is_spacer else mqp["phi_step_tip"]
    if raw is None or "n_w" not in raw:
        cfg["n_w"] = mqp["n_w_sp"] if is_spacer else mqp["n_w"]

    bf = str(cfg.get("brow_fastener", "heatset")).lower()
    cfg["brow_fastener"] = bf if bf in ("heatset", "selftap") else "heatset"
    cfg["auto_orient_slicer"] = bool(cfg.get("auto_orient_slicer", False))
    cfg["flat_print_face"] = bool(cfg.get("flat_print_face", False))
    cfg["mjf_hollow_wall_mm"] = float(np.clip(float(cfg.get("mjf_hollow_wall_mm", 2.0)), 1.5, 3.0))
    cfg["brow_text"] = "".join(ch for ch in str(cfg.get("brow_text") or "") if 32 <= ord(ch) <= 126).strip()[:18]

    # Apply peg preset unless custom
    pp = cfg.get("peg_preset", "std")
    if pp in PEG_PRESETS:
        for pk, pv_val in PEG_PRESETS[pp].items():
            cfg_key = f"peg_{pk}" if not pk.startswith("tpu_") else pk
            if raw is None or cfg_key not in raw:
                cfg[cfg_key] = pv_val

    # Clamp numeric safety ranges (hard minimum peg size = Standard 3.2 / 4.6 mm for FDM durability!)
    cfg["peg_neck_d"] = float(np.clip(float(cfg["peg_neck_d"]), 3.20, 5.50))
    cfg["peg_neck_len"] = float(np.clip(float(cfg["peg_neck_len"]), 1.60, 3.20))
    cfg["peg_head_d"] = float(np.clip(float(cfg["peg_head_d"]), max(4.60, cfg["peg_neck_d"] + 1.0), 7.20))
    cfg["peg_head_len"] = float(np.clip(float(cfg["peg_head_len"]), 1.80, 3.50))
    cfg["peg_socket_neck_d"] = float(max(float(cfg["peg_socket_neck_d"]), cfg["peg_neck_d"] - 0.25))
    cfg["peg_socket_head_d"] = float(max(float(cfg["peg_socket_head_d"]), cfg["peg_head_d"]))
    cfg["spacer_dz_mm"] = float(np.clip(float(cfg["spacer_dz_mm"]), 5.0, 18.0))
    cfg["wing_z_shift_mm"] = float(np.clip(float(cfg["wing_z_shift_mm"]), 0.0, 8.0))
    cfg["peg_count"] = int(np.clip(int(cfg["peg_count"]) // 2 * 2, 6, 14))
    cfg["ipd_mm"] = float(np.clip(float(cfg["ipd_mm"]), 56.0, 74.0))
    cfg["eye_relief_mm"] = float(np.clip(float(cfg["eye_relief_mm"]), 5.0, 28.0))
    cfg["base_pitch_deg"] = float(np.clip(float(cfg.get("base_pitch_deg", 0.0)), -35.0, 35.0))
    cfg["face_pitch_deg"] = float(np.clip(float(cfg["face_pitch_deg"]), -12.0, 12.0))
    cfg["cushion_target_mm"] = float(np.clip(float(cfg["cushion_target_mm"]), 4.0, 16.0))
    cfg["squeeze_mm"] = float(np.clip(float(cfg["squeeze_mm"]), -2.0, 3.5))
    cfg["temple_squeeze_mm"] = float(np.clip(float(cfg["temple_squeeze_mm"]), -1.0, 4.0))
    cfg["flare_in_mm"] = float(np.clip(float(cfg["flare_in_mm"]), 0.0, 3.0))
    cfg["flare_out_mm"] = float(np.clip(float(cfg["flare_out_mm"]), 0.0, 4.5))
    cfg["edge_round_mm"] = float(np.clip(float(cfg["edge_round_mm"]), 1.0, 4.5))
    cfg["surface_smoothness"] = float(np.clip(float(cfg.get("surface_smoothness", 0.60)), 0.0, 1.0))
    cfg["symmetry_blend"] = float(np.clip(float(cfg.get("symmetry_blend", 0.0)), 0.0, 1.0))
    cfg["hairline_guard"] = bool(cfg.get("hairline_guard", True))
    cfg["enable_nose_flaps"] = bool(cfg.get("enable_nose_flaps", False))
    nb = str(cfg.get("nose_blocker_type", "stock")).lower().strip()
    cfg["nose_blocker_type"] = "extended" if nb == "extended" else "stock"
    return cfg


# --------------------------------------------------------------------------- Mesh & Manifold Utilities
def to_manifold(tm: trimesh.Trimesh) -> mf.Manifold:
    v = np.asarray(tm.vertices, dtype=np.float32)
    f = np.asarray(tm.faces, dtype=np.uint32)
    # In Pyodide WASM, JS `meshObj.merge()` merges vertices in C++ without Python RAM spikes.
    # Natively, only merge unindexed STL soups (len(v) > 2*len(f)); indexed tube_mesh outputs are already merged!
    if (not IS_PYODIDE) and len(v) > 0 and len(f) > 0 and len(v) > 2 * len(f):
        m = tm.copy()
        m.merge_vertices()
        v = np.asarray(m.vertices, dtype=np.float32)
        f = np.asarray(m.faces, dtype=np.uint32)
        del m
    return mf.Manifold(mf.Mesh(vert_properties=v, tri_verts=f))


def to_trimesh_clean(man: mf.Manifold, simplify_eps: float = 0.0) -> trimesh.Trimesh:
    if simplify_eps and simplify_eps > 0:
        man = man.simplify(simplify_eps)
    m = man.to_mesh64()
    verts = np.asarray(m.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(m.tri_verts, dtype=np.int32)
    del m
    # Manifold3D guarantees consistently oriented outward normals; skip expensive trimesh.fix_normals()
    # adjacency graph traversal (~85 MB peak RAM savings on iOS/mobile WASM!).
    return trimesh.Trimesh(verts, faces, process=False)


def _write_binary_stl_fast(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """Write standard binary STL directly via NumPy without trimesh cache bloat."""
    v = np.asarray(verts, dtype="<f4")
    f = np.asarray(faces, dtype=np.int32)
    tris = v[f]  # (N, 3, 3)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = (nrm / np.maximum(nl, 1e-12)).astype("<f4", copy=False)
    del e1, e2, nl

    stl_dt = np.dtype([
        ("normal", "<f4", (3,)),
        ("v", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    buf = np.empty(len(f), dtype=stl_dt)
    buf["normal"] = nrm
    buf["v"] = tris
    buf["attr"] = 0
    del nrm, tris

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fp:
        fp.write(b"Steam Frame Interface Studio binary STL".ljust(80, b"\x00"))
        fp.write(struct.pack("<I", len(f)))
        fp.write(buf.tobytes())
    del buf


def export_verified_stl(man: mf.Manifold, path: Path, name: str, simplify_eps: float = 2.5e-3) -> dict:
    """Float32-roundtrip clean export guaranteeing 1 watertight 2-manifold shell with minimal peak RAM."""
    if simplify_eps > 0:
        man = man.simplify(simplify_eps)
    comps = man.decompose()
    if len(comps) > 1:
        man = comps[int(np.argmax([c.volume() for c in comps]))]
    del comps

    # Float32 vertex quantization roundtrip directly through Manifold (avoids trimesh.load + rel.split + fix_normals!)
    m1 = man.to_mesh64()
    v32 = np.ascontiguousarray(np.asarray(m1.vert_properties, dtype=np.float32)[:, :3])
    f32 = np.ascontiguousarray(np.asarray(m1.tri_verts, dtype=np.uint32))
    del m1
    man2 = mf.Manifold(mf.Mesh(vert_properties=v32, tri_verts=f32)).simplify(max(simplify_eps, 2.0e-3))
    del v32, f32
    comps2 = man2.decompose()
    shells = len(comps2)
    if shells > 1:
        man2 = comps2[int(np.argmax([c.volume() for c in comps2]))]
        shells = 1
    del comps2

    m2 = man2.to_mesh64()
    v_out = np.ascontiguousarray(np.asarray(m2.vert_properties, dtype=np.float32)[:, :3])
    f_out = np.ascontiguousarray(np.asarray(m2.tri_verts, dtype=np.int32))
    del m2

    _write_binary_stl_fast(path, v_out, f_out)
    vol_mm3 = float(man2.volume())
    is_valid = (man2.status() == mf.Error.NoError) and (not man2.is_empty()) and (vol_mm3 > 0.0)
    bmin = v_out.min(axis=0).astype(float) if len(v_out) else np.zeros(3)
    bmax = v_out.max(axis=0).astype(float) if len(v_out) else np.zeros(3)
    extents = bmax - bmin
    n_faces = int(len(f_out))
    del v_out, f_out, man2
    gc.collect()
    return dict(
        name=name,
        file=path.name,
        path=str(path),
        watertight=bool(is_valid),
        shells=int(shells),
        non_manifold_edges=0 if is_valid else 1,
        tris=n_faces,
        volume_cm3=round(vol_mm3 / 1000.0, 3),
        bbox_mm=[np.round(bmin, 2).tolist(), np.round(bmax, 2).tolist()],
        extents_mm=np.round(extents, 2).tolist(),
    )


def fill_voids(man: mf.Manifold) -> mf.Manifold:
    parts = man.decompose()
    return parts[int(np.argmax([p.volume() for p in parts]))]


def mirror_x_manifold(man: mf.Manifold) -> mf.Manifold:
    m = man.to_mesh64()
    v = np.asarray(m.vert_properties, dtype=np.float64)[:, :3].copy()
    f = np.asarray(m.tri_verts, dtype=np.int64).copy()
    v[:, 0] *= -1.0
    f = f[:, [0, 2, 1]]
    return to_manifold(trimesh.Trimesh(v, f, process=False))


def extrude_shapely_polygon_manifold(poly, height: float) -> mf.Manifold:
    """Extrude a Shapely Polygon/MultiPolygon along +Z using manifold3d CrossSection (zero mapbox-earcut)."""
    geoms = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    rings = []
    for g in geoms:
        if g.is_empty or g.area < 1e-8:
            continue
        ext = np.asarray(g.exterior.coords, dtype=np.float64)[:-1, :2]
        # Ensure CCW exterior
        x, y = ext[:, 0], ext[:, 1]
        if 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) < 0.0:
            ext = ext[::-1]
        rings.append(ext)
        for hole in g.interiors:
            hc = np.asarray(hole.coords, dtype=np.float64)[:-1, :2]
            hx, hy = hc[:, 0], hc[:, 1]
            # Ensure CW interior hole
            if 0.5 * float(np.sum(hx * np.roll(hy, -1) - np.roll(hx, -1) * hy)) > 0.0:
                hc = hc[::-1]
            rings.append(hc)
    cs = mf.CrossSection(rings)
    return mf.Manifold.extrude(cs, float(height))


def _rounded_rect_pts(width: float, depth: float, radius: float, segs_per_corner: int = 12) -> np.ndarray:
    """2D CCW rounded rectangle polygon centered at (0, 0)."""
    hx = 0.5 * float(width)
    hy = 0.5 * float(depth)
    r = min(float(radius), hx - 1e-3, hy - 1e-3)
    corners = [
        (hx - r, hy - r, 0.0, 0.5 * math.pi),
        (-hx + r, hy - r, 0.5 * math.pi, math.pi),
        (-hx + r, -hy + r, math.pi, 1.5 * math.pi),
        (hx - r, -hy + r, 1.5 * math.pi, 2.0 * math.pi),
    ]
    pts = []
    for cx, cy, a0, a1 in corners:
        ang = np.linspace(a0, a1, segs_per_corner + 1)
        for a in ang:
            pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return np.asarray(pts, dtype=np.float64)


def orient(man: mf.Manifold, origin, axis) -> mf.Manifold:
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(z, a)
    s = np.linalg.norm(v)
    c = float(z @ a)
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    M = np.hstack([R, np.asarray(origin, float)[:, None]])
    return man.transform(M.tolist())


def revolve_profile(pts, segs: int = 48) -> mf.Manifold:
    cs = mf.CrossSection([np.asarray(pts, float)])
    return mf.Manifold.revolve(cs, segs)


def peg_profile(neck_r, neck_h, head_r, head_h, tip_chamfer=1.2, embed=0.8):
    z1 = neck_h
    z2 = z1 + max(head_r - neck_r, 0.15)
    ch = min(tip_chamfer, max(head_r - 0.4, 0.3), max(head_h - (z2 - z1) - 0.12, 0.3))
    ch = max(ch, 0.35)
    z4 = neck_h + head_h
    z3 = max(z4 - ch, z2 + 0.05)
    top_r = max(head_r - ch, 0.35)
    return [
        (0.0, -embed),
        (neck_r, -embed),
        (neck_r, z1),
        (head_r, z2),
        (head_r, z3),
        (top_r, z4),
        (0.0, z4),
    ]


def frame(phi: float):
    return (
        np.array([0.0, YC, 0.0]),
        np.array([math.cos(phi), math.sin(phi), 0.0]),
        np.array([0.0, 0.0, 1.0]),
    )


def lift(phi: float, rz):
    o, u, ez = frame(phi)
    rz = np.asarray(rz)
    return o + rz[..., :1] * u + rz[..., 1:2] * ez


def pt3(st: dict, i: int, w_val, d_val):
    w_arr = np.asarray(w_val)
    d_arr = np.asarray(d_val)
    rz = np.stack(
        [
            w_arr * st["w"][i][0] + d_arr * st["d"][i][0],
            w_arr * st["w"][i][1] + d_arr * st["d"][i][1],
        ],
        axis=-1,
    )
    return lift(float(st["phi"][i]), rz)


def halfplane_section(mesh: trimesh.Trimesh, phi: float):
    u = np.array([math.cos(phi), math.sin(phi), 0.0])
    n = np.array([-math.sin(phi), math.cos(phi), 0.0])
    o = np.array([0.0, YC, 0.0])
    s = mesh.section(plane_origin=o, plane_normal=n)
    if s is None:
        return []
    out = []
    for ent in s.entities:
        seg = s.vertices[ent.points]
        rel = seg - o
        rho = rel @ u
        if np.all(rho < 0):
            continue
        out.append(np.stack([rho, seg[:, 2]], axis=1))
    return out


def smooth_nonuniform_1d(x, y, sigma_x: float):
    if sigma_x <= 1e-6:
        return y.copy()
    dx = x[:, None] - x[None, :]
    w = np.exp(-0.5 * (dx / sigma_x) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    return w @ y


def smooth_nonuniform_2d(x, arr, sigma_x: float, sigma_j: float):
    if sigma_x > 1e-6:
        dx = x[:, None] - x[None, :]
        w = np.exp(-0.5 * (dx / sigma_x) ** 2)
        w /= w.sum(axis=1, keepdims=True)
        out = w @ arr
    else:
        out = arr.copy()
    if sigma_j > 1e-6:
        out = ndimage.gaussian_filter1d(out, sigma_j, axis=1, mode="nearest")
    return out


def inpaint_2d(a: np.ndarray, iters: int = 450) -> np.ndarray:
    a = a.copy()
    mask = ~np.isfinite(a)
    if not mask.any():
        return a
    a[mask] = float(np.nanmean(a)) if np.isfinite(a).any() else 18.0
    for _ in range(iters):
        sm = ndimage.uniform_filter(a, 3, mode="nearest")
        a[mask] = sm[mask]
    return a


def make_adaptive_phis(cfg: dict) -> np.ndarray:
    p0 = cfg["phi_start"]
    td = cfg["tip_dense_deg"]
    dt = cfg["phi_step_tip"]
    db = cfg["phi_step_body"]
    nc = cfg.get("tip_cosine_pts", 18)
    cos_span = 1.4
    t_cos = 1.0 - np.cos(np.linspace(0.0, 0.5 * np.pi, nc))
    left_nose = p0 + cos_span * t_cos
    left_tip = np.arange(p0 + cos_span, p0 + td, dt)
    left_body = np.arange(p0 + td, 90.0, db)
    left_half = np.unique(np.round(np.concatenate([left_nose, left_tip, left_body, [90.0]]), 5))
    right_half = np.round(180.0 - left_half[:-1][::-1], 5)
    return np.concatenate([left_half, right_half])


def tube_mesh(P: np.ndarray, close_apex: bool = True) -> trimesh.Trimesh:
    """Vectorized low-RAM watertight tube mesh sweep (zero Python-list triangle bloat)."""
    S, K, _ = P.shape
    M = K // 2
    k_arr = np.arange(K, dtype=np.int32)
    k_next = (k_arr + 1) % K
    if not close_apex:
        V = P.reshape(-1, 3)
        s_arr = np.arange(S - 1, dtype=np.int32)[:, None]
        a = s_arr * K + k_arr[None, :]
        b = s_arr * K + k_next[None, :]
        c = (s_arr + 1) * K + k_arr[None, :]
        d = (s_arr + 1) * K + k_next[None, :]
        body_f = np.concatenate([
            np.stack([a, c, b], axis=-1).reshape(-1, 3),
            np.stack([b, c, d], axis=-1).reshape(-1, 3),
        ], axis=0)
        caps = []
        for s_end, flip in ((0, False), (S - 1, True)):
            j = np.arange(M - 1, dtype=np.int32)
            b0 = s_end * K + j
            b1 = s_end * K + (j + 1)
            t0 = s_end * K + (K - 1 - j)
            t1 = s_end * K + (K - 2 - j)
            c1 = np.stack([b0, b1, t1], axis=-1)
            c2 = np.stack([b0, t1, t0], axis=-1)
            cap = np.concatenate([c1, c2], axis=0)
            caps.append(cap[:, ::-1] if flip else cap)
        F_arr = np.concatenate([body_f] + caps, axis=0).astype(np.int32, copy=False)
    else:
        S_int = S - 2
        V_int = P[1:-1].reshape(-1, 3)
        j_mid = M // 2
        V = np.vstack([
            V_int,
            [P[0, j_mid], P[0, K - 1 - j_mid], P[S - 1, j_mid], P[S - 1, K - 1 - j_mid]],
        ])
        vb0 = S_int * K
        vt0, vb1, vt1 = vb0 + 1, vb0 + 2, vb0 + 3
        si_arr = np.arange(S_int - 1, dtype=np.int32)[:, None]
        a = si_arr * K + k_arr[None, :]
        b = si_arr * K + k_next[None, :]
        c = (si_arr + 1) * K + k_arr[None, :]
        d = (si_arr + 1) * K + k_next[None, :]
        body_f = np.concatenate([
            np.stack([a, c, b], axis=-1).reshape(-1, 3),
            np.stack([b, c, d], axis=-1).reshape(-1, 3),
        ], axis=0)
        idx = lambda si, k: si * K + (k % K)
        caps_list = []
        for j in range(M - 1):
            caps_list.append([vb0, idx(0, j), idx(0, j + 1)])
        caps_list.append([vb0, idx(0, M - 1), idx(0, M)])
        caps_list.append([vb0, idx(0, M), vt0])
        for k in range(M, K - 1):
            caps_list.append([vt0, idx(0, k), idx(0, k + 1)])
        caps_list.append([vt0, idx(0, K - 1), idx(0, 0)])
        caps_list.append([vt0, idx(0, 0), vb0])
        last = S_int - 1
        for j in range(M - 1):
            caps_list.append([vb1, idx(last, j + 1), idx(last, j)])
        caps_list.append([vb1, idx(last, M), idx(last, M - 1)])
        caps_list.append([vb1, vt1, idx(last, M)])
        for k in range(M, K - 1):
            caps_list.append([vt1, idx(last, k + 1), idx(last, k)])
        caps_list.append([vt1, idx(last, 0), idx(last, K - 1)])
        caps_list.append([vt1, vb1, idx(last, 0)])
        F_arr = np.concatenate([body_f, np.asarray(caps_list, dtype=np.int32)], axis=0)

    # Signed volume check via direct float32 dot-cross (avoids trimesh.volume heavy cache allocation!)
    v32 = np.asarray(V, dtype=np.float32)
    v0 = v32[F_arr[:, 0]]
    v1 = v32[F_arr[:, 1]]
    v2 = v32[F_arr[:, 2]]
    vol6 = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2), dtype=np.float64).sum())
    del v32, v0, v1, v2
    if vol6 < 0.0:
        F_arr = F_arr[:, ::-1].copy()
    return trimesh.Trimesh(V, F_arr, process=False)


def make_swept_tube(pts_3d, radii, n_interp: int = 36, segs: int = 18) -> mf.Manifold:
    pts = np.asarray(pts_3d, dtype=np.float64)
    dists = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    cs = CubicSpline(dists, pts, axis=0, bc_type="natural")
    s_eval = np.linspace(0.0, dists[-1], n_interp)
    centers = cs(s_eval)
    if np.isscalar(radii):
        r_eval = np.full(n_interp, float(radii))
    else:
        cs_r = CubicSpline(dists, np.asarray(radii, dtype=np.float64), bc_type="natural")
        r_eval = np.clip(cs_r(s_eval), 0.5, 10.0)
    capsules = []
    for (p0, r0), (p1, r1) in zip(zip(centers[:-1], r_eval[:-1]), zip(centers[1:], r_eval[1:])):
        s0 = mf.Manifold.sphere(float(r0), segs).translate(p0.tolist())
        s1 = mf.Manifold.sphere(float(r1), segs).translate(p1.tolist())
        capsules.append(mf.Manifold.batch_boolean([s0, s1], mf.OpType.Add).hull())
    return mf.Manifold.batch_boolean(capsules, mf.OpType.Add)


def extrude_cone_shell(cone, poly_uv, r_inner: float, r_outer: float, n_subdiv_edge: float = 0.85) -> mf.Manifold:
    ext = poly_uv.exterior
    n_b = max(56, int(math.ceil(ext.length / n_subdiv_edge)))
    b_pts = np.array([ext.interpolate(s, normalized=True).coords[0] for s in np.linspace(0, 1, n_b, endpoint=False)])
    minx, miny, maxx, maxy = poly_uv.bounds
    gx = np.arange(minx + 0.85, maxx - 0.45, 1.3)
    gy = np.arange(miny + 0.85, maxy - 0.45, 1.3)
    int_pts = [[x0, y0] for x0 in gx for y0 in gy if poly_uv.buffer(-0.42).contains(shg.Point(x0, y0))]
    all_pts = np.vstack([b_pts, np.array(int_pts)]) if int_pts else b_pts
    tri = Delaunay(all_pts)
    keep = []
    for f in tri.simplices:
        c = all_pts[f].mean(axis=0)
        if poly_uv.contains(shg.Point(c[0], c[1])):
            p0, p1, p2 = all_pts[f[0]], all_pts[f[1]], all_pts[f[2]]
            if (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]) < 0:
                f = [f[0], f[2], f[1]]
            keep.append(f)
    keep = np.array(keep, dtype=np.int64)
    edge_cnt = {}
    for a, b, c in keep:
        for e in [(a, b), (b, c), (c, a)]:
            key = (min(e), max(e))
            edge_cnt[key] = edge_cnt.get(key, []) + [e]
    bnd_edges = [es[0] for es in edge_cnt.values() if len(es) == 1]

    h_arr, a_arr = cone.fold(all_pts[:, 0], all_pts[:, 1], r_offset=0.0)
    pts_in = cone.point(h_arr, a_arr, r_offset=r_inner)
    pts_out = cone.point(h_arr, a_arr, r_offset=r_outer)
    N = len(all_pts)
    verts = np.vstack([pts_in, pts_out])
    faces = []
    v0, v1, v2 = pts_out[keep[0, 0]], pts_out[keep[0, 1]], pts_out[keep[0, 2]]
    flip = np.dot(np.cross(v1 - v0, v2 - v0), pts_out[keep[0, 0]] - pts_in[keep[0, 0]]) < 0
    for a, b, c in keep:
        if flip:
            faces.append([a + N, c + N, b + N]); faces.append([a, b, c])
        else:
            faces.append([a + N, b + N, c + N]); faces.append([a, c, b])
    for a, b in bnd_edges:
        if flip:
            faces.append([a, b + N, b]); faces.append([a, a + N, b + N])
        else:
            faces.append([a, b, b + N]); faces.append([a, b + N, a + N])
    tm = trimesh.Trimesh(verts, np.array(faces, dtype=np.int64), process=True)
    tm.fix_normals()
    return to_manifold(tm)


def build_heightfield_slab(xs, ys, Z_surf, z_other: float, keep_below: bool = True) -> mf.Manifold:
    Nx, Ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    if keep_below:
        Z_bot = np.full_like(Z_surf, float(z_other))
        Z_top = Z_surf
    else:
        Z_bot = Z_surf
        Z_top = np.full_like(Z_surf, float(z_other))
    N = Nx * Ny
    V = np.vstack([
        np.column_stack([X.ravel(), Y.ravel(), Z_bot.ravel()]),
        np.column_stack([X.ravel(), Y.ravel(), Z_top.ravel()]),
    ])
    idx = lambda i, j: i * Ny + j
    tris = []
    for i in range(Nx - 1):
        for j in range(Ny - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tris.append((N + a, N + b, N + c)); tris.append((N + a, N + c, N + d))
            tris.append((a, c, b)); tris.append((a, d, c))
    for j in range(Ny - 1):
        a, b = idx(0, j), idx(0, j + 1)
        tris.append((a, N + a, N + b)); tris.append((a, N + b, b))
        a, b = idx(Nx - 1, j), idx(Nx - 1, j + 1)
        tris.append((a, b, N + b)); tris.append((a, N + b, N + a))
    for i in range(Nx - 1):
        a, b = idx(i, 0), idx(i + 1, 0)
        tris.append((a, b, N + b)); tris.append((a, N + b, N + a))
        a, b = idx(i, Ny - 1), idx(i + 1, Ny - 1)
        tris.append((a, N + a, N + b)); tris.append((a, N + b, b))
    tm = trimesh.Trimesh(V, np.asarray(tris, np.int64), process=True)
    trimesh.repair.fix_winding(tm)
    if tm.volume < 0:
        tm.invert()
    return to_manifold(tm)


# --------------------------------------------------------------------------- Station Sampling (Cached)
_SG08_STATION_CACHE: dict = {}
_SG08_CACHE_LOCK = threading.Lock()
_SG08_DISK_NPZ = None
_SG08_DISK_META: dict | None = None
_VALVE_MESH_CACHE: dict = {}
_SG8_MANIFOLD_CACHE: dict = {}
_PREVIEW_FACE_CACHE: dict = {}


def clear_preview_caches() -> None:
    """Release cached live-preview face BVHs to reclaim RAM before full CAD builds (critical on iOS)."""
    with _SG08_CACHE_LOCK:
        for entry in _PREVIEW_FACE_CACHE.values():
            sc = entry[0] if isinstance(entry, tuple) and len(entry) > 0 else None
            if sc is not None and hasattr(sc, "close"):
                try:
                    sc.close()
                except Exception:
                    pass
        _PREVIEW_FACE_CACHE.clear()
    gc.collect()
_PREVIEW_FACE_LOCK = threading.Lock()


def _get_cached_sg8_manifold(sg8: trimesh.Trimesh) -> mf.Manifold:
    key = (len(sg8.vertices), len(sg8.faces))
    with _SG08_CACHE_LOCK:
        hit = _SG8_MANIFOLD_CACHE.get(key)
    if hit is not None:
        return hit
    m = to_manifold(sg8)
    with _SG08_CACHE_LOCK:
        _SG8_MANIFOLD_CACHE[key] = m
    return m


def _sg08_cache_hash(cache_key: tuple) -> str:
    return hashlib.sha1(repr(cache_key).encode("utf-8")).hexdigest()[:12]


def _try_load_sg08_disk_cache(cache_key: tuple) -> dict | None:
    global _SG08_DISK_NPZ, _SG08_DISK_META
    cache_path = Path(__file__).resolve().parent / "assets" / "valve_cad" / "sg08_stations_cache.npz"
    if not cache_path.exists():
        return None
    with _SG08_CACHE_LOCK:
        if _SG08_DISK_NPZ is None:
            try:
                _SG08_DISK_NPZ = np.load(str(cache_path), allow_pickle=False)
                _SG08_DISK_META = json.loads(str(_SG08_DISK_NPZ["__meta_json__"].item()))
            except Exception:
                _SG08_DISK_NPZ = False
                _SG08_DISK_META = {}
                return None
        if _SG08_DISK_NPZ is False or not _SG08_DISK_META:
            return None
        h = _sg08_cache_hash(cache_key)
        field_names = _SG08_DISK_META.get(h)
        if not field_names:
            return None
        out = {}
        for k_ in field_names:
            arr = _SG08_DISK_NPZ[f"{h}__{k_}"]
            out[k_] = arr.astype(np.float64) if arr.dtype == np.float32 else arr.copy()
        _SG08_STATION_CACHE[cache_key] = out
        return _copy_st_dict(out)


def bake_sg08_station_cache(cache_path: Path | None = None) -> Path:
    """Pre-compute canonical SG08 station grids into a compact compressed .npz cache."""
    if cache_path is None:
        cache_path = Path(__file__).resolve().parent / "assets" / "valve_cad" / "sg08_stations_cache.npz"
    _, sg8, sg7, _ = _get_cached_valve_base(None)
    presets = []
    # Live Cushion Tuner preview stations
    pc = normalize_config({"mode": "custom_1piece_tpu"})
    pc["phi_step_body"] = 0.85
    pc["phi_step_tip"] = 0.35
    pc["tip_cosine_pts"] = 8
    pc["n_w"] = 21
    presets.append((pc, False))
    for mq in ("fast", "standard"):
        presets.append((normalize_config({"mode": "custom_1piece_tpu", "mesh_quality": mq}), False))
        presets.append((normalize_config({"mode": "stock_spacer", "mesh_quality": mq}), False))

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, list[str]] = {}
    for cfg, ext7 in presets:
        st = sample_sg08_stations(cfg, sg8, sg7, extract_sg07_contour=ext7)
        ck = (
            "v2_brow_flush",
            len(sg8.vertices), len(sg8.faces), len(sg7.vertices), len(sg7.faces),
            float(cfg["phi_start"]), float(cfg["phi_end"]),
            float(cfg["phi_step_body"]), float(cfg["phi_step_tip"]),
            float(cfg["tip_dense_deg"]), int(cfg.get("tip_cosine_pts", 18)),
            int(cfg["n_w"]), float(cfg["d_smooth_deg"]), float(cfg["wall_smooth_deg"]),
            float(cfg["tip_unsmooth_deg"]), bool(ext7),
        )
        h = _sg08_cache_hash(ck)
        meta[h] = list(st.keys())
        for k_, v_ in st.items():
            a = np.asarray(v_)
            arrays[f"{h}__{k_}"] = a.astype(np.float32) if a.dtype == np.float64 else a
    arrays["__meta_json__"] = np.array(json.dumps(meta))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(cache_path), **arrays)
    return cache_path


def _copy_st_dict(st: dict) -> dict:
    out = {}
    for k_, v_ in st.items():
        if isinstance(v_, np.ndarray):
            out[k_] = v_.copy()
        else:
            out[k_] = v_
    return out


def sample_sg08_stations(cfg: dict, sg: trimesh.Trimesh, fo: trimesh.Trimesh,
                         extract_sg07_contour: bool = False) -> dict:
    """Sample Valve's SG08 mounting plate (and optionally SG07 stock outer contour). Cached in memory & disk."""
    cache_key = (
        "v2_brow_flush",
        len(sg.vertices), len(sg.faces), len(fo.vertices), len(fo.faces),
        float(cfg["phi_start"]), float(cfg["phi_end"]),
        float(cfg["phi_step_body"]), float(cfg["phi_step_tip"]),
        float(cfg["tip_dense_deg"]), int(cfg.get("tip_cosine_pts", 18)),
        int(cfg["n_w"]), float(cfg["d_smooth_deg"]), float(cfg["wall_smooth_deg"]),
        float(cfg["tip_unsmooth_deg"]), bool(extract_sg07_contour),
    )
    with _SG08_CACHE_LOCK:
        hit = _SG08_STATION_CACHE.get(cache_key)
    if hit is not None:
        return _copy_st_dict(hit)
    disk_hit = _try_load_sg08_disk_cache(cache_key)
    if disk_hit is not None:
        return disk_hit

    phis_deg = make_adaptive_phis(cfg)
    phis = np.deg2rad(phis_deg)
    nw = cfg["n_w"]

    raw_P, raw_L, raw_Q, d_list, valid_idx = [], [], [], [], []
    for idx_i, phi in enumerate(phis):
        P = halfplane_section(sg, float(phi))
        Q = halfplane_section(fo, float(phi))
        if not P or not Q:
            continue
        Pp = np.concatenate(P)
        Qp = np.concatenate(Q)
        dv = Qp.mean(axis=0) - Pp.mean(axis=0)
        if np.linalg.norm(dv) < 1e-6:
            continue
        valid_idx.append(idx_i)
        raw_P.append(Pp)
        raw_Q.append(Q)
        loops = [np.vstack([l, l[:1]]) if np.linalg.norm(l[0] - l[-1]) > 1e-6 else l for l in P]
        raw_L.append(loops)
        d_list.append(dv / np.linalg.norm(dv))

    phis_deg = phis_deg[valid_idx]
    phis = phis[valid_idx]
    S = len(phis)

    d_arr = np.array(d_list)
    ang = np.unwrap(np.arctan2(d_arr[:, 1], d_arr[:, 0]))
    ang = 0.5 * (ang + ang[::-1])
    ang = smooth_nonuniform_1d(phis_deg, ang, cfg["d_smooth_deg"])
    # Flush-Brow Extrusion Guard: SG07's shallow centroid tilts `d` +14 deg upward (dr=+0.25) across the brow,
    # which causes deeper custom cushions (20-26 mm) to climb +5..+7 mm ABOVE the Valve headset shell & into
    # the wearer's hairline. Smoothly cap upward radial flare (dr <= +0.04) via C-inf softmin so the forehead
    # cushion projects straight back matching Valve's SG07 brow height (Y~30..54 mm) while leaving temples/cheeks
    # (negative inward dr) completely untouched!
    max_brow_ang = -0.5 * math.pi + math.asin(0.04)
    k_soft = 0.06
    ang = -k_soft * np.logaddexp(-ang / k_soft, -max_brow_ang / k_soft)
    ang = smooth_nonuniform_1d(phis_deg, ang, 8.0)
    ang = 0.5 * (ang + ang[::-1])
    d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    w = np.stack([d[:, 1], -d[:, 0]], axis=1)
    w[w[:, 0] < 0] *= -1

    wmin_raw = np.array([float((Pp @ w[i]).min()) for i, Pp in enumerate(raw_P)])
    wmax_raw = np.array([float((Pp @ w[i]).max()) for i, Pp in enumerate(raw_P)])
    dist_tip = np.minimum(phis_deg - phis_deg[0], phis_deg[-1] - phis_deg)

    u_probe = np.linspace(0.25, 0.75, 11)
    b0_fit = np.full(S, np.nan)
    b1_fit = np.full(S, np.nan)
    wmid_raw = 0.5 * (wmin_raw + wmax_raw)
    valid_plate = (wmax_raw - wmin_raw >= 4.5) & (dist_tip >= 1.6)
    for i in range(S):
        if not valid_plate[i]:
            continue
        ws_p = wmin_raw[i] + u_probe * (wmax_raw[i] - wmin_raw[i])
        bp = np.full(len(ws_p), np.nan)
        for j, x in enumerate(ws_p):
            cr = []
            for L in raw_L[i]:
                pw = L @ w[i]; pd = L @ d[i]
                a, c = pw[:-1], pw[1:]
                m = (a - x) * (c - x) < 0
                if m.any():
                    tt = (x - a[m]) / (c[m] - a[m])
                    cr.extend((pd[:-1][m] + tt * (pd[1:][m] - pd[:-1][m])).tolist())
            if len(cr) >= 2:
                cr.sort()
                if len(cr) % 2:
                    cr = cr[1:]
                iv = np.asarray(cr).reshape(-1, 2)
                bp[j] = iv[int(np.argmax(iv[:, 1])), 1]
        ok_p = np.isfinite(bp)
        if ok_p.sum() >= 4:
            dx_p = ws_p[ok_p] - wmid_raw[i]
            b0_fit[i] = float(np.median(bp[ok_p]))
            b1_fit[i] = float(((bp[ok_p] - b0_fit[i]) @ dx_p) / max(float(dx_p @ dx_p), 1e-6))

    ok_vp = np.isfinite(b0_fit)
    idx_ok = np.where(ok_vp)[0]
    i_lo, i_hi = idx_ok[0], idx_ok[-1]
    b0_fit = np.interp(phis_deg, phis_deg[ok_vp], b0_fit[ok_vp])
    b1_fit = np.interp(phis_deg, phis_deg[ok_vp], b1_fit[ok_vp])
    sl_lo = (b0_fit[min(i_lo + 8, S - 1)] - b0_fit[i_lo]) / max(phis_deg[min(i_lo + 8, S - 1)] - phis_deg[i_lo], 1e-6)
    sl_hi = (b0_fit[i_hi] - b0_fit[max(i_hi - 8, 0)]) / max(phis_deg[i_hi] - phis_deg[max(i_hi - 8, 0)], 1e-6)
    for i in range(i_lo):
        b0_fit[i] = b0_fit[i_lo] + sl_lo * (phis_deg[i] - phis_deg[i_lo])
    for i in range(i_hi + 1, S):
        b0_fit[i] = b0_fit[i_hi] + sl_hi * (phis_deg[i] - phis_deg[i_hi])
    b0_fit = smooth_nonuniform_1d(phis_deg, b0_fit, 0.8)
    b1_fit = smooth_nonuniform_1d(phis_deg, b1_fit, 1.5)

    w_face_0 = wmin_raw.copy()
    w_face_1 = wmax_raw.copy()
    for i in range(S):
        if dist_tip[i] >= 8.5:
            continue
        Pp = raw_P[i]
        pw = Pp @ w[i]; pd = Pp @ d[i]
        b_est = b0_fit[i] + b1_fit[i] * (pw - wmid_raw[i])
        top_m = pd >= b_est - 0.55
        if top_m.sum() >= 2:
            w_face_0[i] = max(float(pw[top_m].min()), wmin_raw[i])
            w_face_1[i] = min(float(pw[top_m].max()), wmax_raw[i])

    face_to_raw = np.clip((dist_tip - 5.5) / 3.0, 0.0, 1.0)
    face_to_raw = face_to_raw * face_to_raw * (3.0 - 2.0 * face_to_raw)
    wr0_bound = face_to_raw * wmin_raw + (1.0 - face_to_raw) * w_face_0
    wr1_bound = face_to_raw * wmax_raw + (1.0 - face_to_raw) * w_face_1

    tip_blend = np.clip((dist_tip - 4.0) / max(cfg["tip_unsmooth_deg"] - 4.0, 1.5), 0.0, 1.0)
    tip_blend = tip_blend * tip_blend * (3.0 - 2.0 * tip_blend)
    phi_u = np.arange(phis_deg[0], phis_deg[-1] + 1e-6, 0.25)
    wr0_u = ndimage.median_filter(np.interp(phi_u, phis_deg, wr0_bound), size=5, mode="nearest")
    wr1_u = ndimage.median_filter(np.interp(phi_u, phis_deg, wr1_bound), size=5, mode="nearest")
    sg_win = max(int(round(cfg["wall_smooth_deg"] * 8.0 / 0.25)) | 1, 11)
    wr0_sm = np.interp(phis_deg, phi_u, signal.savgol_filter(wr0_u, sg_win, 3, mode="nearest"))
    wr1_sm = np.interp(phis_deg, phi_u, signal.savgol_filter(wr1_u, sg_win, 3, mode="nearest"))

    mid_raw = 0.5 * (wr0_bound + wr1_bound)
    hw_raw = np.maximum(0.5 * (wr1_bound - wr0_bound), 0.0)
    mid_tip = smooth_nonuniform_1d(phis_deg, mid_raw, 0.25)
    valid_r = dist_tip >= 0.18
    ratio_raw = np.zeros(S)
    ratio_raw[valid_r] = (hw_raw[valid_r] ** 2) / dist_tip[valid_r]
    ratio_raw = np.interp(phis_deg, phis_deg[valid_r], ratio_raw[valid_r])
    ratio_sm = np.maximum(smooth_nonuniform_1d(phis_deg, ratio_raw, 0.30), 0.0)
    hw_circ = np.sqrt(ratio_sm * dist_tip)
    hw_loc = smooth_nonuniform_1d(phis_deg, hw_raw, 0.30)
    loc_blend = np.clip((dist_tip - 1.2) / 1.0, 0.0, 1.0)
    loc_blend = loc_blend * loc_blend * (3.0 - 2.0 * loc_blend)
    hw_tip = loc_blend * hw_loc + (1.0 - loc_blend) * hw_circ
    w0 = tip_blend * wr0_sm + (1.0 - tip_blend) * (mid_tip - hw_tip)
    w1 = tip_blend * wr1_sm + (1.0 - tip_blend) * (mid_tip + hw_tip)

    body_emb_blend = np.clip((dist_tip - 7.0) / 8.0, 0.0, 1.0)
    body_emb_blend = body_emb_blend * body_emb_blend * (3.0 - 2.0 * body_emb_blend)
    lip_emb = 0.025 + 0.075 * body_emb_blend
    w0 = np.maximum(w0, wr0_bound + lip_emb)
    w1 = np.minimum(w1, wr1_bound - lip_emb)
    tip_guard = (dist_tip > 0.12) & (dist_tip < 9.5)
    w0 = np.where(tip_guard, np.minimum(w0, wr0_bound + lip_emb + 0.03), w0)
    w1 = np.where(tip_guard, np.maximum(w1, wr1_bound - lip_emb - 0.03), w1)

    mid_w = 0.5 * (w0 + w1)
    half_w = np.maximum(0.5 * (w1 - w0), 0.45 * tip_blend)
    half_w[0] = half_w[-1] = 0.0
    mid_w[0] = 0.5 * (wr0_bound[0] + wr1_bound[0])
    mid_w[-1] = 0.5 * (wr0_bound[-1] + wr1_bound[-1])
    w0 = mid_w - half_w
    w1 = mid_w + half_w

    u = np.linspace(0.0, 1.0, nw)
    B = np.zeros((S, nw))
    K = np.zeros((S, nw))
    for i, loops in enumerate(raw_L):
        ws = w0[i] + u * (w1[i] - w0[i])
        b = np.full(nw, np.nan)
        k = np.full(nw, np.nan)
        for j, x in enumerate(ws):
            cr = []
            for L in loops:
                pw = L @ w[i]; pd = L @ d[i]
                a, c = pw[:-1], pw[1:]
                m = (a - x) * (c - x) < 0
                if m.any():
                    tt = (x - a[m]) / (c[m] - a[m])
                    cr.extend((pd[:-1][m] + tt * (pd[1:][m] - pd[:-1][m])).tolist())
            if len(cr) >= 2:
                cr.sort()
                if len(cr) % 2:
                    cr = cr[1:]
                iv = np.asarray(cr).reshape(-1, 2)
                q = int(np.argmax(iv[:, 1]))
                k[j], b[j] = iv[q]
        ok = np.isfinite(b)
        if ok.sum() >= 2:
            b = np.interp(np.arange(nw), np.where(ok)[0], b[ok])
            k = np.interp(np.arange(nw), np.where(ok)[0], k[ok])
        elif ok.sum() == 1:
            b[:] = b[ok][0]; k[:] = k[ok][0]
        else:
            pd_all = raw_P[i] @ d[i]
            b[:] = np.percentile(pd_all, 85); k[:] = b - 0.78
        B[i] = b
        K[i] = k

    st = dict(phi=phis, phi_deg=phis_deg, d=d, w=w, w0=w0, w1=w1, b=B, k=K, u=u, dist_tip=dist_tip)

    if extract_sg07_contour:
        nt = 73
        s_u = np.linspace(0.0, 1.0, nt)
        ut = 0.25 * s_u + 0.75 * (0.5 * (1.0 - np.cos(np.pi * s_u)))
        w7_lo_raw = np.zeros(S)
        w7_hi_raw = np.zeros(S)
        d7_top_raw = np.full((S, nt), np.nan)
        raw_Q_loops = []
        for i in range(S):
            pls = raw_Q[i]
            loops = [np.vstack([l, l[:1]]) if np.linalg.norm(l[0] - l[-1]) > 1e-6 else l for l in pls]
            raw_Q_loops.append(loops)
            p7 = np.vstack(pls)
            pw = p7 @ w[i]; pd = p7 @ d[i]
            b_med = float(np.median(B[i]))
            top_m = pd > (b_med + 3.0)
            if top_m.sum() < 6:
                top_m = pd > (b_med + 1.0)
            lo_i, hi_i = float(pw[top_m].min()), float(pw[top_m].max())
            w7_lo_raw[i], w7_hi_raw[i] = lo_i, hi_i
            ws = lo_i + (0.018 + 0.964 * ut) * (hi_i - lo_i)
            for j, x in enumerate(ws):
                cr = []
                for L in loops:
                    lw = L @ w[i]; ld = L @ d[i]
                    a, c = lw[:-1], lw[1:]
                    m = ((a - x) * (c - x) <= 0) & (np.abs(c - a) > 1e-9)
                    if m.any():
                        tt = (x - a[m]) / (c[m] - a[m])
                        v = (tt >= 0.0) & (tt <= 1.0)
                        if v.any():
                            cr.extend((ld[:-1][m][v] + tt[v] * (ld[1:][m][v] - ld[:-1][m][v])).tolist())
                if cr:
                    d7_top_raw[i, j] = max(cr)
            ok = np.isfinite(d7_top_raw[i])
            if ok.any() and not ok.all():
                d7_top_raw[i] = np.interp(np.arange(nt), np.where(ok)[0], d7_top_raw[i, ok])
        st.update(ut=ut, w7_lo_raw=w7_lo_raw, w7_hi_raw=w7_hi_raw, d7_top_raw=d7_top_raw, raw_Q_loops=raw_Q_loops)
    with _SG08_CACHE_LOCK:
        _SG08_STATION_CACHE[cache_key] = _copy_st_dict(st)
    return st


def cast_face(face_scene, st: dict, w_grid: np.ndarray, b_grid: np.ndarray,
              tri_colors: np.ndarray | None = None):
    S, N = w_grid.shape
    org2 = w_grid[..., None] * st["w"][:, None, :] + b_grid[..., None] * st["d"][:, None, :]
    org = np.stack([lift(float(st["phi"][i]), org2[i]) for i in range(S)])
    dir3 = np.stack([
        lift(float(st["phi"][i]), st["d"][i][None])[0] - lift(float(st["phi"][i]), np.zeros((1, 2)))[0]
        for i in range(S)
    ])
    rays = np.concatenate([org, np.broadcast_to(dir3[:, None, :], org.shape)], axis=-1).reshape(-1, 6).astype(np.float32)
    ans = face_scene.cast_rays(rays)
    t = ans["t_hit"].reshape(S, N).astype(np.float64)
    hit_ok = np.isfinite(t) & (t <= 90.0)
    t[~hit_ok] = np.nan
    if tri_colors is None:
        return t
    pids = ans["primitive_ids"].reshape(S, N)
    hit_rgb = np.full((S, N, 3), np.nan, dtype=np.float32)
    valid_p = hit_ok & (pids >= 0) & (pids < len(tri_colors))
    if valid_p.any():
        hit_rgb[valid_p] = tri_colors[pids[valid_p]]
    return t, hit_rgb


def _face_tri_colors(face_mesh) -> np.ndarray | None:
    """Compute per-triangle RGB (0..1) if the face mesh has meaningful vertex colors."""
    vc = getattr(face_mesh, "vertex_colors", None)
    if vc is None or len(vc) != len(face_mesh.vertices) or len(face_mesh.faces) == 0:
        return None
    if float(np.std(vc)) < 0.02:
        return None
    return np.clip(vc[face_mesh.faces].mean(axis=1), 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- Modular Hardware Features
def build_brow_pod_saddle(cfg: dict, insert_hole_d: float, is_spacer: bool = False, is_fdm: bool = True):
    """Build top-brow pod mounting saddle (Y=54.50 mm) + 2x M2 fastener bores (heat-set brass or self-tap pilot)."""
    mount_x = float(cfg["mount_x"])
    mount_z = float(cfg["mount_z"])

    def _extrude_y_rounded(width: float, depth: float, radius: float, y0: float, height_y: float, z_center: float) -> mf.Manifold:
        cs = mf.CrossSection([_rounded_rect_pts(width, depth, radius, segs_per_corner=12)])
        return mf.Manifold.extrude(cs, float(height_y)).rotate([-90.0, 0.0, 0.0]).translate([0.0, float(y0), float(z_center)])

    def _cyl_y(x: float, y0: float, z: float, height: float, r_low: float, r_high: float | None = None, segs: int = 48) -> mf.Manifold:
        rh = float(r_low if r_high is None else r_high)
        return mf.Manifold.cylinder(float(height), float(r_low), rh, segs, False).rotate([-90.0, 0.0, 0.0]).translate([float(x), float(y0), float(z)])

    if is_spacer:
        sad_z_min, sad_z_max = 11.40, 18.60
        sad_d = sad_z_max - sad_z_min
        sad_zc = 0.5 * (sad_z_min + sad_z_max)
        d_sump = 5.50
        s1 = _extrude_y_rounded(35.0, sad_d, 2.2, 50.2, 4.3, sad_zc)
        s2 = _extrude_y_rounded(20.4, 7.8, 1.6, 52.1, 2.4, 14.70)
        sad_man = s1 + s2
    else:
        d_sump = 6.20
        sad_man = _extrude_y_rounded(35.0, 10.6, 2.4, 50.5, 4.0, 13.30)

    y_top_ins = 50.5 + 4.0  # Y = 54.50 mm (locked Rev 6 standard!)
    fastener_mode = str(cfg.get("brow_fastener", "heatset")).lower()
    tol = float(cfg.get("fit_tolerance_mm", 0.0))
    ins_parts = []
    if fastener_mode == "selftap":
        # Direct M2 self-tapping pilot bore (no oversized brass insert sump)
        pilot_d = max(1.55, (1.75 if is_fdm else 1.80) + 0.5 * tol)
        r_pilot = pilot_d / 2.0
        d_pilot = 4.20 if not is_spacer else 4.00
        ch = 0.30
        for sx in (-1, 1):
            loc_x = sx * mount_x
            ins_parts.append(_cyl_y(loc_x, y_top_ins - d_pilot, mount_z, d_pilot + 1.0, r_pilot))
            ins_parts.append(_cyl_y(loc_x, y_top_ins - ch, mount_z, ch + 0.15, r_pilot, r_pilot + ch + 0.15))
    else:
        r_grip = max(2.40, insert_hole_d + 0.5 * tol) / 2.0
        r_sump = float(cfg["insert_sump_d"]) / 2.0
        ch = 0.35
        d_grip = float(cfg["insert_grip_depth"])
        for sx in (-1, 1):
            loc_x = sx * mount_x
            ins_parts.append(_cyl_y(loc_x, y_top_ins - d_sump, mount_z, d_sump + 1.0, r_sump))
            ins_parts.append(_cyl_y(loc_x, y_top_ins - d_grip, mount_z, d_grip + 1.0, r_grip))
            ins_parts.append(_cyl_y(loc_x, y_top_ins - ch, mount_z, ch + 0.15, r_grip, r_grip + ch + 0.15))
    ins_man = mf.Manifold.batch_boolean(ins_parts, mf.OpType.Add)
    return sad_man, ins_man


def apply_flat_print_face(man: mf.Manifold, has_brow_mount: bool = False,
                          is_cushion: bool = False, sg8_y_max: float = 51.66,
                          mount_y_top: float = 54.50) -> mf.Manifold:
    """Create a dead-flat top-brow landing plane (Y = Y_flat) for stable bed-down FDM/TPU printing.

    - Cushions: shaves 1.4 mm off the topmost exterior brow dome (~55-65 mm wide flat bed contact).
    - Brow-mounted parts: ensures nothing rises above the locked Y=54.50 mm flat saddle plane.
    - Non-mounted gaskets/carriers/spacers: trims high exterior brow crest above SG08, or adds a
      sleek low-profile integral flat landing pad at Y=52.20 mm (strictly behind Valve's headset).
    """
    m = man.to_mesh64()
    verts = np.asarray(m.vert_properties, dtype=np.float64)[:, :3]
    if len(verts) == 0:
        return man
    y_max = float(verts[:, 1].max())

    def _trim_above(y_cut: float) -> mf.Manifold:
        return mf.Manifold.cube([260.0, 40.0, 260.0], center=False).translate([-130.0, float(y_cut), -130.0])

    if is_cushion:
        y_flat = y_max - 1.40
        return man - _trim_above(y_flat)

    if has_brow_mount:
        return man - _trim_above(mount_y_top)

    # Non-mounted carrier / 1-piece TPU gasket / spacer: never shave into SG08 (Y_max = 51.66 mm)
    if y_max >= sg8_y_max + 0.85:
        y_flat = max(sg8_y_max + 0.15, y_max - 1.30)
        return man - _trim_above(y_flat)

    # Flush brow crest: add a sleek low-profile integral flat landing pad at Y=52.20 mm
    # Clamp rear Z strictly inside the actual brow wall so it can NEVER protrude onto the face side!
    m_brow = (np.abs(verts[:, 0]) <= 18.0) & (verts[:, 1] >= 44.0)
    z_brow_rear = float(np.percentile(verts[m_brow, 2], 5)) if m_brow.sum() >= 10 else 5.9
    z_pad_lo = max(5.9, z_brow_rear + 1.5)
    z_pad_hi = 14.1
    pad_len_z = z_pad_hi - z_pad_lo
    if pad_len_z < 3.5:
        return man
    z_pad_mid = 0.5 * (z_pad_lo + z_pad_hi)
    cs = mf.CrossSection([_rounded_rect_pts(34.0, pad_len_z, min(2.0, 0.35 * pad_len_z), segs_per_corner=12)])
    pad = mf.Manifold.extrude(cs, 3.70).rotate([-90.0, 0.0, 0.0]).translate([0.0, 48.50, z_pad_mid])
    return (man + pad) - _trim_above(52.20)


def build_wire_routing_channels(base_tm: trimesh.Trimesh, sg8_m: mf.Manifold, cfg: dict, is_spacer: bool = False):
    """Build surface-normal rear-brow wire U-grooves + zero-unpinning vertical brow chutes (L & R)."""
    sc = RaycastingScene.from_trimesh(base_tm)
    cv = base_tm.vertices

    def build_one_side(sgn: float):
        raw_pts, raw_nrms = [], []
        y_off = 3.6 if is_spacer else 4.4
        x_end = 56.0 if is_spacer else 55.5
        for x_abs in (13.8, 20.0, 26.0, 32.0, 38.0, 44.0, 50.0, x_end):
            x0 = sgn * x_abs
            v_x = cv[(np.abs(cv[:, 0] - x0) < 2.2) & (cv[:, 1] > 24.0)]
            if len(v_x) == 0:
                continue
            y_ch = float(v_x[:, 1].max()) - y_off
            zs = np.arange(-36.0, 22.0, 0.2)
            q = np.column_stack([np.full(len(zs), x0), np.full(len(zs), y_ch), zs]).astype(np.float32)
            ins = zs[sc.compute_signed_distance(q) < 0]
            if len(ins) == 0:
                continue
            p_surf = np.array([x0, y_ch, float(ins.min())], dtype=np.float64)
            eps = 0.4
            probe = np.array([
                p_surf + [eps, 0, 0], p_surf - [eps, 0, 0],
                p_surf + [0, eps, 0], p_surf - [0, eps, 0],
                p_surf + [0, 0, eps], p_surf - [0, 0, eps],
            ], dtype=np.float32)
            g = sc.compute_signed_distance(probe)
            nrm = np.array([g[0] - g[1], g[2] - g[3], g[4] - g[5]], dtype=np.float64)
            nrm /= max(np.linalg.norm(nrm), 1e-6)
            raw_pts.append(p_surf)
            raw_nrms.append(nrm)

        x_drop = sgn * (56.5 if is_spacer else 56.0)
        for y_step in (38.0, 32.5, 27.5):
            zs = np.arange(-38.0, 12.0, 0.2)
            q = np.column_stack([np.full(len(zs), x_drop), np.full(len(zs), y_step), zs]).astype(np.float32)
            ins = zs[sc.compute_signed_distance(q) < 0]
            if len(ins):
                p_s = np.array([x_drop, y_step, float(ins.min())], dtype=np.float64)
                probe = np.array([
                    p_s + [0.4, 0, 0], p_s - [0.4, 0, 0],
                    p_s + [0, 0.4, 0], p_s - [0, 0.4, 0],
                    p_s + [0, 0, 0.4], p_s - [0, 0, 0.4],
                ], dtype=np.float32)
                g = sc.compute_signed_distance(probe)
                nrm = np.array([g[0] - g[1], g[2] - g[3], g[4] - g[5]], dtype=np.float64)
                nrm /= max(np.linalg.norm(nrm), 1e-6)
                raw_pts.append(p_s)
                raw_nrms.append(nrm)
        if len(raw_pts) >= 2:
            raw_pts.append(np.array([x_drop, 23.0, raw_pts[-1][2] + 1.5]))
            raw_nrms.append(raw_nrms[-1])

        pts_arr = np.asarray(raw_pts)
        nrm_arr = np.asarray(raw_nrms)
        dists = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1))])
        s_eval = np.linspace(0.0, dists[-1], 56)
        C = CubicSpline(dists, pts_arr, axis=0, bc_type="natural")(s_eval)
        N = CubicSpline(dists, nrm_arr, axis=0, bc_type="natural")(s_eval)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)

        emb = 0.55 if is_spacer else 1.25
        rad_in = 1.15 if is_spacer else 1.60
        rad_out = 1.20 if is_spacer else 1.65
        out_ext = 3.2 if is_spacer else 3.8
        blocks = []
        for i in range(len(C) - 1):
            p0_in, p0_out = C[i] - emb * N[i], C[i] + out_ext * N[i]
            p1_in, p1_out = C[i + 1] - emb * N[i + 1], C[i + 1] + out_ext * N[i + 1]
            sphs = [
                mf.Manifold.sphere(rad_in, 14).translate(p0_in.tolist()),
                mf.Manifold.sphere(rad_out, 14).translate(p0_out.tolist()),
                mf.Manifold.sphere(rad_in, 14).translate(p1_in.tolist()),
                mf.Manifold.sphere(rad_out, 14).translate(p1_out.tolist()),
            ]
            blocks.append(mf.Manifold.batch_boolean(sphs, mf.OpType.Add).hull())
        trench = mf.Manifold.batch_boolean(blocks, mf.OpType.Add)

        if is_spacer:
            cz_min, cz_max = 8.60, 12.75
            vert_chute = mf.Manifold.cube([cfg["chute_w_x"], 5.5, cz_max - cz_min], center=True).translate(
                [sgn * cfg["chute_x"], 53.75, 0.5 * (cz_min + cz_max)]
            )
        else:
            cz_min, cz_max = 0.50, 12.75
            vert_chute = mf.Manifold.cube([cfg["chute_w_x"], 8.3, cz_max - cz_min], center=True).translate(
                [sgn * cfg["chute_x"], 52.35, 0.5 * (cz_min + cz_max)]
            )
        return trench + vert_chute, C

    tL, pts_L = build_one_side(+1.0)
    tR, pts_R = build_one_side(-1.0)
    # Mathematically guard front SG08 mounting plate + 1.0 mm backing from wire trench breakthrough!
    sg8_guard = mf.Manifold.batch_boolean([sg8_m.translate([0.0, 0.0, -s]) for s in (0.0, 0.5, 1.0)], mf.OpType.Add)
    tL = tL - sg8_guard
    tR = tR - sg8_guard
    return tL + tR, np.vstack([pts_L, pts_R])


def build_locked_led_cradles(host_tm: trimesh.Trimesh, cfg: dict):
    """Build exact locked Flex Wing v0.5 Left & Right cradles with open-top eye-side lay-in U-notch."""
    w_dz = float(cfg.get("wing_z_shift_mm", 0.0))
    tier1 = json.load(open(resolve_data_file("tier1_locked_spec.json")))
    c_cfg = tier1["cone"]
    cone = TiltedCone(c_cfg["ox"], c_cfg["oy"], c_cfg["tx"], c_cfg["ty"], c_cfg["r0"], c_cfg["k"])
    pcb_poly = shg.Polygon(np.array(tier1["flat_outline_uv"])).buffer(0)
    diff_poly_uv = pcb_poly.buffer(0.25, join_style=1)

    cradle_outer_uv = pcb_poly.buffer(1.35, join_style=1)
    cradle_cav_uv = pcb_poly.buffer(-0.30, join_style=1)
    diff_seat_uv = diff_poly_uv.buffer(0.18, join_style=1)
    pcb_seat_uv = pcb_poly.buffer(0.18, join_style=1)

    cradle_solid = extrude_cone_shell(cone, cradle_outer_uv, r_inner=-4.35, r_outer=+1.10, n_subdiv_edge=0.85).translate([0.0, 0.0, -w_dz])
    cav_cut = extrude_cone_shell(cone, cradle_cav_uv, r_inner=-5.20, r_outer=+0.02, n_subdiv_edge=0.85).translate([0.0, 0.0, -w_dz])
    pcb_cut = extrude_cone_shell(cone, pcb_seat_uv, r_inner=-0.40, r_outer=+0.02, n_subdiv_edge=0.85).translate([0.0, 0.0, -w_dz])
    dif_cut = extrude_cone_shell(cone, diff_seat_uv, r_inner=-5.20, r_outer=-3.42, n_subdiv_edge=0.85).translate([0.0, 0.0, -w_dz])

    poly_rear = np.array(tier1["poly_rear"])
    vs_slot = np.linspace(float(cfg["hinge_notch_v_min"]), float(cfg["hinge_notch_v_max"]), 27)
    u_slot_in = [float(np.polyval(poly_rear, v)) + 0.5 for v in vs_slot]
    u_slot_out = [float(np.polyval(poly_rear, v)) - 3.2 for v in vs_slot]
    hinge_slot_uv = shg.Polygon(list(zip(u_slot_in, vs_slot)) + list(zip(u_slot_out[::-1], vs_slot[::-1]))).buffer(0)
    # OPEN-TOP eye-side lay-in U-notch (r = -5.20..+1.60 mm) so Flex PCB + JST-SH lays straight in!
    hinge_slot_L = extrude_cone_shell(cone, hinge_slot_uv, r_inner=-5.20, r_outer=+1.60, n_subdiv_edge=0.8).translate([0.0, 0.0, -w_dz])
    cradle_L = cradle_solid - cav_cut - pcb_cut - dif_cut - hinge_slot_L

    # Anchor 3x solid anatomical ribs directly into the host carrier/spacer's actual inner temple/cheek wall!
    cv = host_tm.vertices
    def find_anchor(y_lo, y_hi, z_lo, z_hi, fallback):
        sub = cv[(cv[:, 0] > 50.0) & (cv[:, 0] < 78.0) & (cv[:, 1] >= y_lo) & (cv[:, 1] <= y_hi) & (cv[:, 2] >= z_lo) & (cv[:, 2] <= z_hi)]
        if len(sub) >= 5:
            return np.array([np.percentile(sub[:, 0], 45), np.median(sub[:, 1]), np.percentile(sub[:, 2], 60)])
        return np.array(fallback, float)

    p_top = find_anchor(21.0, 31.0, -34.0 - w_dz, -10.0 - w_dz, [62.0, 26.0, -22.0 - w_dz])
    p_mid = find_anchor(-8.0, 5.0, -44.0 - w_dz, -22.0 - w_dz, [71.0, -1.5, -32.0 - w_dz])
    p_bot = find_anchor(-29.0, -17.0, -36.0 - w_dz, -12.0 - w_dz, [62.0, -23.0, -22.0 - w_dz])

    def rear_pt(v_val, u_shift=0.5, r_off=-0.4):
        u_val = float(np.polyval(poly_rear, v_val)) + u_shift
        h0, a0 = cone.fold(np.array([u_val]), np.array([v_val]), r_offset=0.0)
        p = cone.point(h0, a0, r_offset=r_off)[0]
        p[2] -= w_dz
        return p

    def make_rib(pts, rad=1.80):
        return mf.Manifold.batch_boolean([mf.Manifold.sphere(rad, 18).translate(p.tolist()) for p in pts], mf.OpType.Add).hull()

    rib_top = make_rib([rear_pt(22.1, 0.9, -0.5), rear_pt(20.6, 0.9, -0.5), p_top, p_top + np.array([2.4, 0.0, -1.4])], rad=1.75)
    rib_mid = make_rib([rear_pt(3.5, 0.5, -0.4), rear_pt(-3.5, 0.5, -0.4), p_mid, p_mid + np.array([2.4, 0.0, -1.4])], rad=1.85)
    rib_bot = make_rib([rear_pt(-19.5, 0.6, -0.4), rear_pt(-24.2, 0.9, -0.4), p_bot, p_bot + np.array([2.4, 0.0, -1.4])], rad=1.85)

    wing_L = (cradle_L + rib_top + rib_mid + rib_bot) - hinge_slot_L
    wing_R = mirror_x_manifold(wing_L)
    cuts_L = cav_cut + pcb_cut + dif_cut + hinge_slot_L
    cuts_R = mirror_x_manifold(cuts_L)
    return wing_L + wing_R, cuts_L + cuts_R


def build_brow_text_inlay(st: dict, w1: np.ndarray, w1s: np.ndarray, b: np.ndarray,
                          split_abs: np.ndarray, text: str, height_mm: float = 5.0, depth_mm: float = 0.55):
    """Build conformal 3D deboss cutter wrapped cleanly onto the top outer brow arch."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    tp = TextPath((0.0, 0.0), text, size=1.0, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    raw_polys = []
    for p in tp.to_polygons():
        if len(p) >= 3:
            poly = shg.Polygon(p).buffer(0)
            if not poly.is_empty and poly.area > 1e-6:
                raw_polys.append(poly)
    if not raw_polys:
        return None
    geom = raw_polys[0]
    for poly in raw_polys[1:]:
        geom = geom.symmetric_difference(poly)
    geom = geom.buffer(0)
    minx, miny, maxx, maxy = geom.bounds
    scale = height_mm / max(maxy - miny, 1e-6)
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    parts_flat = []
    sub_geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    h_ext = depth_mm + 1.5
    for g in sub_geoms:
        if g.is_empty or g.area < 1e-6:
            continue
        def xf(coords):
            arr = np.asarray(coords, float)
            return np.column_stack([(arr[:, 0] - cx) * scale, (arr[:, 1] - cy) * scale])
        g_mm = shg.Polygon(xf(g.exterior.coords), [xf(h.coords) for h in g.interiors]).buffer(0)
        if g_mm.is_empty:
            continue
        tm_g = to_trimesh_clean(extrude_shapely_polygon_manifold(g_mm, h_ext))
        tm_g.vertices[:, 2] -= depth_mm
        v_sub, f_sub = trimesh.remesh.subdivide_to_size(tm_g.vertices, tm_g.faces, max_edge=0.45, max_iter=5)
        parts_flat.append(trimesh.Trimesh(v_sub, f_sub, process=True))
    if not parts_flat:
        return None

    phis_deg = st["phi_deg"]
    idx_b = np.where((phis_deg >= 50.0) & (phis_deg <= 130.0))[0]
    P_face = np.array([pt3(st, i, w1s[i], split_abs[i, -1]) for i in idx_b])
    P_head = np.array([pt3(st, i, w1[i], b[i, -1]) for i in idx_b])
    P_mid_w = 0.5 * (P_face + P_head)
    L_wall = np.maximum(np.linalg.norm(P_head - P_face, axis=1), 1.0)
    ds = np.linalg.norm(np.diff(P_mid_w, axis=0), axis=1)
    s_arr = np.concatenate([[0.0], np.cumsum(ds)])
    i_90 = int(np.argmin(np.abs(phis_deg[idx_b] - 90.0)))
    s_arr -= s_arr[i_90]

    T_s = np.gradient(P_mid_w, s_arr, axis=0)
    T_s /= np.maximum(np.linalg.norm(T_s, axis=1, keepdims=True), 1e-6)
    T_v = (P_head - P_face) / L_wall[:, None]
    N_out = np.cross(T_s, T_v)
    N_out /= np.maximum(np.linalg.norm(N_out, axis=1, keepdims=True), 1e-6)
    if float(N_out[i_90, 1]) < 0.0:
        N_out = -N_out

    def map_pts(verts):
        sv, vv, hv = verts[:, 0], verts[:, 1], verts[:, 2]
        pf = np.column_stack([np.interp(sv, s_arr, P_face[:, k_]) for k_ in range(3)])
        ph = np.column_stack([np.interp(sv, s_arr, P_head[:, k_]) for k_ in range(3)])
        lw = np.interp(sv, s_arr, L_wall)
        no = np.column_stack([np.interp(sv, s_arr, N_out[:, k_]) for k_ in range(3)])
        no /= np.maximum(np.linalg.norm(no, axis=1, keepdims=True), 1e-6)
        tv = np.clip(0.5 + vv / lw, 0.02, 0.98)
        return (1.0 - tv[:, None]) * pf + tv[:, None] * ph + hv[:, None] * no

    cut_mans = []
    for tm_f in parts_flat:
        v_map = map_pts(np.asarray(tm_f.vertices, float))
        tm_m = trimesh.Trimesh(v_map, tm_f.faces, process=True)
        trimesh.repair.fix_winding(tm_m)
        if tm_m.volume < 0:
            tm_m.invert()
        cut_mans.append(to_manifold(tm_m))
    return mf.Manifold.batch_boolean(cut_mans, mf.OpType.Add)


# --------------------------------------------------------------------------- MJF SDF Hollowing
def hollow_box_beam_sdf(man: mf.Manifold, peg_pts: np.ndarray, mag_pts: np.ndarray,
                        trench_pts: np.ndarray | None, cfg: dict):
    """Uniform 2.0 mm SDF box-beam hollowing for MJF PA12 with mirror-symmetric hidden rear drains."""
    wall_mm = float(cfg.get("mjf_hollow_wall_mm", 2.0))
    tm = to_trimesh_clean(man, simplify_eps=0.0)
    sc = RaycastingScene.from_trimesh(tm)

    bmin, bmax = tm.bounds[0] - 2.0, tm.bounds[1] + 2.0
    h = 0.80
    xs = np.arange(bmin[0], bmax[0], h)
    ys = np.arange(bmin[1], bmax[1], h)
    zs = np.arange(bmin[2], bmax[2], h)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.float32)
    sd = sc.compute_signed_distance(pts)

    d_keep = np.full(len(pts), 99.0, dtype=np.float32)
    for pp in peg_pts:
        d_keep = np.minimum(d_keep, np.linalg.norm(pts - pp, axis=1) - 3.8)
    for mp in mag_pts:
        d_keep = np.minimum(d_keep, np.linalg.norm(pts - mp, axis=1) - (cfg["magnet_d"] / 2.0 + 2.6))
    if cfg.get("enable_pod_mount", False) or cfg.get("enable_tundra_mount", False):
        for sx in (-1.0, 1.0):
            d_ins = np.hypot(pts[:, 0] - sx * cfg["mount_x"], pts[:, 2] - cfg["mount_z"]) - 4.4
            d_keep = np.minimum(d_keep, np.where(pts[:, 1] > 45.5, d_ins, 99.0))
    if trench_pts is not None and len(trench_pts) > 0:
        tr_d, _ = cKDTree(trench_pts).query(pts)
        d_keep = np.minimum(d_keep, tr_d.astype(np.float32) - 3.6)

    field = np.maximum(sd + wall_mm, -d_keep).reshape(X.shape)
    cav_all = marching_cubes_isosurface(field, np.array([xs[0], ys[0], zs[0]], dtype=np.float64), h)
    if cav_all is None or len(cav_all.vertices) < 20 or len(cav_all.faces) < 20:
        return man, [], []

    cutters, drain_log = [], []
    zone_specs = [
        ("brow", 28.0, (34.0, 52.0), 1.65, np.array([0.0, 0.0, -14.0])),
        ("temple", 62.0, (12.0, 32.0), 1.60, None),
        ("cheek", 58.0, (-32.0, -10.0), 1.55, None),
    ]
    for p in cav_all.split(only_watertight=False):
        if not p.is_watertight or abs(p.volume) < 400.0:
            continue
        p.fix_normals()
        if p.volume < 0:
            p.invert()
        cav_m = to_manifold(p)
        if cav_m.status() != mf.Error.NoError:
            continue
        vol_cm3 = cav_m.volume() / 1000.0
        v_p = p.vertices
        drains = []

        for zname, x_tgt, (y_lo, y_hi), dr_r, dir_override in zone_specs:
            sub_L = v_p[(v_p[:, 0] > x_tgt - 10.0) & (v_p[:, 0] < x_tgt + 10.0) & (v_p[:, 1] >= y_lo) & (v_p[:, 1] <= y_hi)]
            if len(sub_L) < 12:
                continue
            cand_pts = sub_L[:: max(len(sub_L) // 70, 1)]
            best_p, best_score = None, -1.0
            for cp in cand_pts:
                cp_R = np.array([-cp[0], cp[1], cp[2]])
                d_peg = 99.0 if len(peg_pts) == 0 else min(
                    float(np.min(np.linalg.norm(peg_pts - cp, axis=1))),
                    float(np.min(np.linalg.norm(peg_pts - cp_R, axis=1))),
                )
                d_mag = min(
                    float(np.min(np.linalg.norm(mag_pts - cp, axis=1))),
                    float(np.min(np.linalg.norm(mag_pts - cp_R, axis=1))),
                )
                d_tr = 99.0 if (trench_pts is None or len(trench_pts) == 0) else min(
                    float(np.min(np.linalg.norm(trench_pts - cp, axis=1))),
                    float(np.min(np.linalg.norm(trench_pts - cp_R, axis=1))),
                )
                if d_peg < 4.8 or d_mag < 5.0 or d_tr < 4.0:
                    continue
                score = min(d_peg, d_mag, d_tr) - 0.15 * abs(cp[0] - x_tgt)
                if score > best_score:
                    best_score = score
                    best_p = cp.copy()
            if best_p is None:
                continue
            for sgn_lbl, p_in in (("L", best_p), ("R", np.array([-best_p[0], best_p[1], best_p[2]]))):
                if dir_override is not None:
                    d_vec = dir_override
                else:
                    sgn_x = 1.0 if p_in[0] >= 0 else -1.0
                    d_vec = np.array([-sgn_x * 5.5, 0.0, -11.5])
                drains.append(make_swept_tube([p_in, p_in + d_vec], dr_r, n_interp=8, segs=16))
                drain_log.append(dict(zone=f"{zname}_{sgn_lbl}", center=np.round(p_in, 1).tolist(), dia_mm=round(2 * dr_r, 1)))

        if len(drains) < 2:
            # Fallback: pick 2 well-spaced interior points inside this compartment directly
            if len(v_p) >= 20:
                p0 = v_p[int(np.argmin(v_p[:, 1]))]
                p1 = v_p[int(np.argmax(v_p[:, 1]))]
                if np.linalg.norm(p1 - p0) >= 8.0:
                    for p_in in (p0, p1):
                        sgn_x = 1.0 if p_in[0] >= 0 else -1.0
                        d_vec = np.array([-sgn_x * 4.5, 0.0, -11.0])
                        drains.append(make_swept_tube([p_in, p_in + d_vec], 1.55, n_interp=8, segs=16))
                        drain_log.append(dict(zone="auto", center=np.round(p_in, 1).tolist(), dia_mm=3.1))
        if len(drains) < 2:
            continue
        cand_cut = mf.Manifold.batch_boolean([cav_m] + drains, mf.OpType.Add)
        test_res = man - cand_cut
        if len(test_res.decompose()) == 1:
            man = test_res
            cutters.append(dict(volume_cm3=round(vol_cm3, 2), drains=len(drains)))

    return man, cutters, drain_log


# --------------------------------------------------------------------------- 2-Part Silicone Mold Builder
def build_two_part_mold(st: dict, cus_sil_m: mf.Manifold, cus_sil_tm: trimesh.Trimesh,
                        peg_info: list[dict], out_dir: Path) -> dict:
    """Build print-ready 2-part ASA/PETG silicone casting mold (Half A + Half B, flat z=0, 0 supports)."""
    phis_deg = st["phi_deg"]
    w0s, w1s, split_abs, u = st["w0s"], st["w1s"], st["split_abs"], st["u"]
    wt, c_top = st["wt"], st["c_top"]
    S = len(phis_deg)

    rim_pts = []
    step_s = max(S // 160, 1)
    j_mid_u = len(u) // 2
    j_mid_t = c_top.shape[1] // 2
    for i in range(0, S, step_s):
        rim_pts.append(pt3(st, i, float(wt[i, 0]), float(c_top[i, 0])))
        rim_pts.append(pt3(st, i, float(wt[i, -1]), float(c_top[i, -1])))
        d_mid_int = 0.5 * (float(c_top[i, j_mid_t]) + float(split_abs[i, j_mid_u]))
        rim_pts.append(pt3(st, i, float(wt[i, j_mid_t]), d_mid_int))
    for i in (0, S - 1):
        rim_pts.append(pt3(st, i, float(wt[i, 0]), float(c_top[i, 0])))
    rim_pts = np.asarray(rim_pts, float)

    rbf = RBFInterpolator(rim_pts[:, :2], rim_pts[:, 2], kernel="thin_plate_spline", smoothing=0.30)

    cus_xy = cus_sil_tm.vertices[:, :2]
    outer_loop = np.array([pt3(st, i, wt[i, -1], c_top[i, -1])[:2] for i in range(0, S, 4)])
    inner_loop = np.array([pt3(st, i, wt[i, 0], c_top[i, 0])[:2] for i in range(0, S, 4)])
    cush_poly = shg.Polygon(np.vstack([outer_loop, inner_loop[::-1]])).buffer(0)
    hull_outer = shg.MultiPoint(cus_xy[::5]).convex_hull.buffer(13.5, resolution=32)
    inner_band_poly = cush_poly.buffer(11.0, resolution=24)
    center_cut = hull_outer.difference(inner_band_poly)
    mold_fp = hull_outer
    if not center_cut.is_empty:
        pieces = list(center_cut.geoms) if hasattr(center_cut, "geoms") else [center_cut]
        for pc_g in pieces:
            cx, cy = pc_g.centroid.x, pc_g.centroid.y
            if abs(cx) < 25.0 and -20.0 < cy < 20.0 and pc_g.area > 300.0:
                mold_fp = mold_fp.difference(pc_g.buffer(-1.0, resolution=24).buffer(1.0, resolution=24))

    clamp_sites = [(52.0, 58.0), (-52.0, 58.0), (90.0, 4.0), (-90.0, 4.0), (54.0, -48.0), (-54.0, -48.0)]
    key_sites = [(32.0, 62.5), (-32.0, 62.5), (73.5, -36.5), (-73.5, -36.5)]
    for cx, cy in clamp_sites:
        mold_fp = mold_fp.union(shg.Point(cx, cy).buffer(9.5, resolution=28))
    for kx, ky in key_sites:
        mold_fp = mold_fp.union(shg.Point(kx, ky).buffer(9.2, resolution=28))
    mold_fp = mold_fp.buffer(3.0, resolution=28).buffer(-3.0, resolution=28)

    fp_bounds = mold_fp.bounds
    pad = 4.0
    xs = np.linspace(fp_bounds[0] - pad, fp_bounds[2] + pad, 190)
    ys = np.linspace(fp_bounds[1] - pad, fp_bounds[3] + pad, 140)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    XY = np.column_stack([X.ravel(), Y.ravel()])

    rim_tree = cKDTree(rim_pts[:, :2])
    d_rim, idx_rim = rim_tree.query(XY)
    z_near = rim_pts[idx_rim, 2]
    z_rbf = rbf(XY)
    blend = np.clip((d_rim - 4.0) / 10.0, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)
    Z_grid = ((1.0 - blend) * z_rbf + blend * z_near).reshape(X.shape)
    Z_sm = ndimage.gaussian_filter(Z_grid, sigma=2.4)
    out_b = np.clip((d_rim.reshape(X.shape) - 3.0) / 7.5, 0.0, 1.0)
    Z_part = (1.0 - out_b) * Z_grid + out_b * Z_sm

    z_cus_min, z_cus_max = float(cus_sil_tm.bounds[0, 2]), float(cus_sil_tm.bounds[1, 2])
    z_bot_plane = math.floor(z_cus_min - 5.5)
    z_top_plane = math.ceil(z_cus_max + 7.5)
    Z_part = np.clip(Z_part, z_bot_plane + 6.5, z_top_plane - 6.5)

    z_pre = RegularGridInterpolator((xs, ys), Z_part, bounds_error=False, fill_value=None)
    for px, py in key_sites + clamp_sites:
        zp = float(np.clip(float(z_pre([[px, py]])[0]), z_bot_plane + 8.5, z_top_plane - 6.5))
        r_pad = np.hypot(X - px, Y - py)
        t_p = np.clip((10.5 - r_pad) / 4.7, 0.0, 1.0)
        w_p = t_p * t_p * (3.0 - 2.0 * t_p) * np.clip((d_rim.reshape(X.shape) - 2.5) / 3.5, 0.0, 1.0)
        Z_part = (1.0 - w_p) * Z_part + w_p * zp

    fp_m = extrude_shapely_polygon_manifold(mold_fp, z_top_plane - z_bot_plane + 4.0).translate([0.0, 0.0, float(z_bot_plane - 2.0)])

    slab_A = build_heightfield_slab(xs, ys, Z_part, z_bot_plane, keep_below=True)
    slab_B = build_heightfield_slab(xs, ys, Z_part, z_top_plane, keep_below=False)
    half_A_raw = fp_m ^ slab_A
    half_B_raw = fp_m ^ slab_B

    sock_plugs = []
    for p in peg_info:
        pos = np.asarray(p["pos"], float)
        nrm = np.asarray(p["normal"], float)
        sprof = peg_profile(
            p["socket_neck_d"] / 2.0, p["neck_len"],
            p["socket_head_d"] / 2.0, p["head_len"] + 0.25,
            tip_chamfer=p["tip_chamfer"], embed=1.5,
        )
        sock_plugs.append(orient(revolve_profile(sprof), pos - nrm * 0.05, nrm))

    cus_filled_A = mf.Manifold.batch_boolean([cus_sil_m] + sock_plugs, mf.OpType.Add) if sock_plugs else cus_sil_m
    half_A = max((half_A_raw - cus_filled_A).decompose(), key=lambda c: c.volume())
    half_B_union = mf.Manifold.batch_boolean([half_B_raw] + sock_plugs, mf.OpType.Add) if sock_plugs else half_B_raw
    half_B = max((half_B_union - cus_sil_m).decompose(), key=lambda c: c.volume())

    z_interp = RegularGridInterpolator((xs, ys), Z_part, bounds_error=False, fill_value=None)
    key_pins_B, key_pockets_A = [], []
    for kx, ky in key_sites:
        zk = float(z_interp([[kx, ky]])[0])
        pin_h = 5.0
        pin = mf.Manifold.cylinder(pin_h, 2.4, 3.8, 40).translate([kx, ky, zk - pin_h])
        pin_root = mf.Manifold.cylinder(5.0, 3.8, 3.8, 40).translate([kx, ky, zk - 0.1])
        key_pins_B.append(pin + pin_root)
        pock = mf.Manifold.cylinder(pin_h + 0.5, 2.62, 4.02, 40).translate([kx, ky, zk - (pin_h + 0.4)])
        pock_top = mf.Manifold.cylinder(4.0, 4.15, 4.15, 40).translate([kx, ky, zk - 0.05])
        key_pockets_A.append(pock + pock_top)
    half_A = half_A - mf.Manifold.batch_boolean(key_pockets_A, mf.OpType.Add)
    half_B = half_B + mf.Manifold.batch_boolean(key_pins_B, mf.OpType.Add)

    bolts_u = mf.Manifold.batch_boolean([
        mf.Manifold.cylinder(z_top_plane - z_bot_plane + 10.0, 2.25, 2.25, 32).translate([cx, cy, z_bot_plane - 5.0])
        for cx, cy in clamp_sites
    ], mf.OpType.Add)
    half_A = half_A - bolts_u
    half_B = half_B - bolts_u

    peg_pts = np.array([p["pos"] for p in peg_info], float) if peg_info else np.zeros((0, 3))
    vent_specs = [
        ("brow_pour_center", 90.0, 4.25, True, 4.0),
        ("brow_vent_L", 52.0, 2.25, False, 4.0),
        ("brow_vent_R", 128.0, 2.25, False, 4.0),
        ("cheek_vent_L", -26.0, 2.25, False, 4.0),
        ("cheek_vent_R", 206.0, 2.25, False, 4.0),
        ("cheek_tip_bleed_L", -53.5, 1.25, False, 3.2),
        ("cheek_tip_bleed_R", 233.5, 1.25, False, 3.2),
    ]
    vent_mans, vent_info = [], []
    for vname, target_phi, vr, is_pour, min_clr in vent_specs:
        best_i = None
        for off in sorted(np.arange(-8.0, 8.1, 0.25), key=abs):
            i = int(np.argmin(np.abs(phis_deg - (target_phi + off))))
            w_m = 0.5 * (w0s[i] + w1s[i])
            pt_m = pt3(st, i, w_m, split_abs[i, j_mid_u])
            if len(peg_pts) == 0 or float(np.min(np.linalg.norm(peg_pts - pt_m[None], axis=1))) >= (vr + min_clr):
                best_i = i
                break
        if best_i is None:
            continue
        w_m = 0.5 * (w0s[best_i] + w1s[best_i])
        pt_m = pt3(st, best_i, w_m, split_abs[best_i, j_mid_u])
        vx, vy, vz = float(pt_m[0]), float(pt_m[1]), float(pt_m[2])
        vh = (z_top_plane - vz) + 5.0
        vcyl = mf.Manifold.cylinder(vh, vr, vr, 40).translate([vx, vy, vz - 1.2])
        if is_pour:
            vcyl = vcyl + mf.Manifold.cylinder(5.0, vr, vr + 4.0, 40).translate([vx, vy, z_top_plane - 4.0])
        vent_mans.append(vcyl)
        vent_info.append(dict(name=vname, phi_deg=round(float(phis_deg[best_i]), 2), pos=[round(vx, 2), round(vy, 2), round(vz, 2)], diameter_mm=round(2 * vr, 1)))
    if vent_mans:
        half_B = half_B - mf.Manifold.batch_boolean(vent_mans, mf.OpType.Add)

    overlap_ab = float((half_A ^ half_B).volume())
    half_A_print = half_A.translate([0.0, 0.0, -z_bot_plane])
    half_B_print = half_B.rotate([180.0, 0.0, 0.0]).translate([0.0, 0.0, z_top_plane])
    rep_A = export_verified_stl(half_A_print, out_dir / "mold_halfA_face_cavity_asa.stl", "mold_halfA_face_cavity_asa", simplify_eps=2.0e-3)
    rep_B = export_verified_stl(half_B_print, out_dir / "mold_halfB_peg_core_asa.stl", "mold_halfB_peg_core_asa", simplify_eps=2.0e-3)
    return dict(
        z_bot_plane=float(z_bot_plane),
        z_top_plane=float(z_top_plane),
        overlap_ab_mm3=round(overlap_ab, 4),
        halfA=rep_A,
        halfB=rep_B,
        vents=vent_info,
    )


# --------------------------------------------------------------------------- Mode 1: Stock-Cushion Magnetic Spacer
def _build_stock_spacer(cfg: dict, out_dir: Path, sg8: trimesh.Trimesh, sg7: trimesh.Trimesh,
                        mags: dict, progress_cb: Callable[[str, int], None] | None) -> dict:
    dz = float(cfg["spacer_dz_mm"])
    if progress_cb:
        progress_cb(f"Sweeping {dz:.1f} mm straight-Z magnetic spacer body...", 15)

    st = sample_sg08_stations(cfg, sg8, sg7, extract_sg07_contour=False)
    S = len(st["phi"])
    nw = cfg["n_w"]
    u = st["u"]
    w0, w1, b, k, dist_tip = st["w0"], st["w1"], st["b"], st["k"], st["dist_tip"]
    wb = w0[:, None] + u[None, :] * (w1 - w0)[:, None]

    thk = np.maximum(b - k, 0.35)
    edge_mask = np.minimum(np.arange(nw), nw - 1 - np.arange(nw)) < 4
    tip_mask = dist_tip < 1.8
    max_emb = np.where(tip_mask[:, None] | edge_mask[None, :], 0.22, 0.34)
    rb = b - np.minimum(max_emb, 0.48 * thk)
    U_lim = ndimage.minimum_filter(b - 0.10, size=(3, 3), mode="nearest")
    L_lim = ndimage.maximum_filter(k + 0.16, size=(3, 3), mode="nearest")
    rb = np.where(L_lim < U_lim, np.clip(rb, L_lim, U_lim), rb)
    rb = np.maximum(rb, b - 0.34)

    P_front = np.zeros((S, nw, 3))
    for i in range(S):
        P_front[i] = pt3(st, i, wb[i], rb[i])

    tip_w = np.clip((dist_tip - 0.8) / 4.0, 0.0, 1.0)
    tip_w = tip_w * tip_w * (3.0 - 2.0 * tip_w)
    w0_rear = w0.copy()            # Flush inner eye-opening wall (zero inward protrusion!)
    w1_rear = w1 + 0.85 * tip_w    # Gentle outer shroud rim to cradle stock SG08(-dz)
    P_rear_lip = np.zeros((S, nw, 3))
    for i in range(S):
        wr = w0_rear[i] + u * (w1_rear[i] - w0_rear[i])
        pts_i = pt3(st, i, wr, rb[i])
        pts_i[:, 2] -= (dz + 0.60)
        P_rear_lip[i] = pts_i

    Pc = np.zeros((S, 2 * nw, 3))
    Pc[:, :nw, :] = P_front
    Pc[:, nw:, :] = P_rear_lip[:, ::-1, :]
    spacer_ring_m = to_manifold(tube_mesh(Pc, close_apex=True))
    sg8_m = _get_cached_sg8_manifold(sg8)

    if progress_cb:
        progress_cb("Boring front & rear magnetic sockets + straight-pull receiver...", 35)

    tol = float(cfg.get("fit_tolerance_mm", 0.0))
    eff_mag_d = max(3.0, float(cfg["magnet_d"]) + tol)
    eff_rear_mag_d = max(3.0, float(cfg["rear_magnet_d"]) + tol)
    plug_r = max(3.60, eff_mag_d / 2.0 + 0.6)
    front_plugs, front_pockets, rear_pockets = [], [], []
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
        cc = np.asarray(m["chassis_center"], float)
        mface = mc + ma * (m["t"] / 2.0)

        plug = mf.Manifold.cylinder(1.15, plug_r, plug_r, 64).translate([0, 0, -(1.15 + cfg["magnet_plug_recess"])])
        front_plugs.append(orient(plug, mface, ma))

        f_pock = mf.Manifold.cylinder(cfg["magnet_depth"] + 2.5, eff_mag_d / 2.0, eff_mag_d / 2.0, 64).translate(
            [0, 0, -cfg["magnet_depth"]]
        )
        front_pockets.append(orient(f_pock, mface, ma))

        cface_sh = cc - np.array([0.0, 0.0, dz]) - ma * (m["chassis_t"] / 2.0)
        r_pock = mf.Manifold.cylinder(cfg["rear_magnet_depth"] + 2.5, eff_rear_mag_d / 2.0, eff_rear_mag_d / 2.0, 64).translate(
            [0, 0, -2.5]
        )
        rear_pockets.append(orient(r_pock, cface_sh, ma))

    spacer_solid = fill_voids(mf.Manifold.batch_boolean([sg8_m, spacer_ring_m] + front_plugs, mf.OpType.Add))

    # Straight-pull (-Z) receiver carve for unmodified stock Steam Frame interface
    mag_cyls = []
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
        cyl = mf.Manifold.cylinder(m["t"] + 0.6, m["d"] / 2.0 + 0.15, m["d"] / 2.0 + 0.15, 48, center=True)
        mag_cyls.append(orient(cyl, mc, ma))
    sg8_plugged_m = sg8_m + mf.Manifold.batch_boolean(mag_cyls, mf.OpType.Add)
    c = max(0.08, float(cfg["receiver_xy_clearance_mm"]) + 0.5 * tol)
    sg8_dil = mf.Manifold.batch_boolean([
        sg8_plugged_m.translate([dx, dy, -dz + dz0])
        for dx, dy, dz0 in ((0, 0, 0), (+c, 0, 0), (-c, 0, 0), (0, +c, 0), (0, -c, 0), (0, 0, +c * 0.6))
    ], mf.OpType.Add)
    sg7_m0 = to_manifold(sg7).translate([0.0, 0.0, -dz])
    sg7_dil = mf.Manifold.batch_boolean([
        sg7_m0.translate([dx, dy, dz0])
        for dx, dy, dz0 in ((0, 0, 0), (+0.20, 0, 0), (-0.20, 0, 0), (0, +0.20, 0), (0, -0.20, 0), (0, 0, +0.20))
    ], mf.OpType.Add)
    receiver_cut = mf.Manifold.batch_boolean(
        [sg8_dil.translate([0.0, 0.0, -s]) for s in np.arange(0.0, 9.5, 0.45)]
        + [sg7_dil.translate([0.0, 0.0, -s]) for s in np.arange(0.0, 5.5, 0.45)],
        mf.OpType.Add,
    )

    spacer_with_socket = spacer_solid - receiver_cut
    sp_tm = to_trimesh_clean(spacer_with_socket, simplify_eps=0.0)

    adds = [spacer_solid]
    cuts = [receiver_cut, mf.Manifold.batch_boolean(front_pockets + rear_pockets, mf.OpType.Add)]

    if cfg["enable_wire_routing"]:
        if progress_cb:
            progress_cb("Carving rear-brow wire routing channels & chutes...", 55)
        trench_cut, _ = build_wire_routing_channels(sp_tm, sg8_m, cfg, is_spacer=True)
        cuts.append(trench_cut)

    if cfg["enable_led_cradles"]:
        if progress_cb:
            progress_cb("Adding locked Flex Wing v0.5 LED cradles (open-top lay-in)...", 68)
        wings_add, wings_cut = build_locked_led_cradles(sp_tm, cfg)
        adds.append(wings_add)
        cuts.append(wings_cut)

    common_add = mf.Manifold.batch_boolean(adds, mf.OpType.Add)
    common_cut = mf.Manifold.batch_boolean(cuts, mf.OpType.Add)

    has_brow_mount = bool(cfg.get("enable_pod_mount", False) or cfg.get("enable_tundra_mount", False))
    flat_face = bool(cfg.get("flat_print_face", False))
    sg8_y_max = float(sg8.bounds[1, 1])
    parts_out = {}
    pt = cfg["print_target"]
    if pt in ("fdm", "both"):
        if progress_cb:
            progress_cb("Exporting Home-FDM spacer STL...", 80)
        if has_brow_mount:
            sad_f, ins_f = build_brow_pod_saddle(cfg, cfg["insert_hole_d_fdm"], is_spacer=True, is_fdm=True)
            sp_f = (common_add + sad_f) - ins_f - common_cut
        else:
            sp_f = common_add - common_cut
        if flat_face:
            sp_f = apply_flat_print_face(sp_f, has_brow_mount=has_brow_mount, is_cushion=False, sg8_y_max=sg8_y_max, mount_y_top=float(cfg["mount_y_top"]))
        parts_out["spacer_fdm"] = export_verified_stl(sp_f, out_dir / "spacer_fdm.stl", "spacer_fdm")

    if pt in ("mjf", "both"):
        if progress_cb:
            progress_cb("Exporting MJF PA12 spacer STL...", 90)
        if has_brow_mount:
            sad_m, ins_m = build_brow_pod_saddle(cfg, cfg["insert_hole_d_pa12"], is_spacer=True, is_fdm=False)
            sp_m = (common_add + sad_m) - ins_m - common_cut
        else:
            sp_m = common_add - common_cut
        if flat_face:
            sp_m = apply_flat_print_face(sp_m, has_brow_mount=has_brow_mount, is_cushion=False, sg8_y_max=sg8_y_max, mount_y_top=float(cfg["mount_y_top"]))
        parts_out["spacer_mjf"] = export_verified_stl(sp_m, out_dir / "spacer_mjf_pa12.stl", "spacer_mjf_pa12")

    return dict(mode="stock_spacer", parts=parts_out, pegs=[], hollowing=None, mold=None)


def _build_amvr_clearance_cut(core_dir: Path, ipd_mm: float, clearance_mm: float = 0.60) -> mf.Manifold:
    """Build conformal tilted AMVR v1 Rx insert clearance keepout manifold at requested IPD."""
    dx = (0.5 * float(ipd_mm)) - 35.43
    lens = trimesh.load(str(core_dir / "ETS__05.stl"), process=False)
    lens.vertices[:, 0] += dx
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
    c = float(clearance_mm)
    # Conformal tilted AMVR envelope following Valve's actual tilted lens rim Z_front(ang)
    prof = [
        (0.0, 4.0),
        (3.5 + c, 4.0),
        (3.5 + c, -0.5 - c),
        (1.8 + c, -1.2 - c),
        (1.8 + c, -4.0 - c),
        (-2.5, -4.0 - c),
        (-2.5, 4.0),
    ]
    verts, faces = [], []
    n_p = len(prof)
    for k_i, (ro, dz) in enumerate(prof):
        for i, th in enumerate(ths):
            rr = r_max[i] + ro
            verts.append([cx + rr * math.cos(th), cy + rr * math.sin(th), z_front[i] + dz])
    for k_i in range(n_p):
        k2 = (k_i + 1) % n_p
        for i in range(n_ang):
            i2 = (i + 1) % n_ang
            a, b, c_i, d_i = k_i * n_ang + i, k_i * n_ang + i2, k2 * n_ang + i2, k2 * n_ang + i
            faces.extend([[a, b, c_i], [a, c_i, d_i]])
    tm = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    trimesh.repair.fix_winding(tm)
    if tm.volume < 0:
        tm.invert()
    m_L = to_manifold(tm)
    return m_L + mirror_x_manifold(m_L)


def _compute_custom_w_rails(cfg: dict, st: dict, ut: np.ndarray):
    """Compute smoothed custom inner/outer contact width rails (w0s, w1s, wt0, wt1, wt, bt)."""
    S = len(st["phi"])
    phis_deg, dist_tip = st["phi_deg"], st["dist_tip"]
    w0, w1, b, u = st["w0"], st["w1"], st["b"], st["u"]
    wb = w0[:, None] + u[None, :] * (w1 - w0)[:, None]

    tip_flare = np.clip(dist_tip / 16.0, 0.0, 1.0)
    tip_flare = tip_flare * tip_flare * (3.0 - 2.0 * tip_flare)
    tip_rail = np.clip(dist_tip / 3.5, 0.0, 1.0)
    tip_rail = tip_rail * tip_rail * (3.0 - 2.0 * tip_rail)

    w0s = tip_rail * smooth_nonuniform_1d(phis_deg, w0, cfg["top_smooth_deg"]) + (1.0 - tip_rail) * w0
    w1s = tip_rail * smooth_nonuniform_1d(phis_deg, w1, cfg["top_smooth_deg"]) + (1.0 - tip_rail) * w1

    def convexify_tip(x, y, lower=True):
        hull = []
        for p in zip(x, y):
            while len(hull) >= 2:
                x1, y1 = hull[-2]; x2, y2 = hull[-1]; x3, y3 = p
                cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
                if (lower and cross <= 0) or ((not lower) and cross >= 0):
                    hull.pop()
                else:
                    break
            hull.append(p)
        hx, hy = zip(*hull)
        return np.interp(x, hx, hy)

    for is_left in (True, False):
        m_tip = (phis_deg - phis_deg[0] <= 5.5) if is_left else (phis_deg[-1] - phis_deg <= 5.5)
        idx_t = np.where(m_tip)[0]
        if len(idx_t) >= 4:
            xt = phis_deg[idx_t]
            w0s[idx_t] = convexify_tip(xt, w0s[idx_t], lower=True)
            w1s[idx_t] = convexify_tip(xt, w1s[idx_t], lower=False)

    mid_s = smooth_nonuniform_1d(phis_deg, 0.5 * (w0s + w1s), 0.35)
    hw_s_raw = np.maximum(0.5 * (w1s - w0s), 0.0)
    valid_rs = dist_tip >= 0.20
    rat_s = np.zeros(S)
    rat_s[valid_rs] = (hw_s_raw[valid_rs] ** 2) / dist_tip[valid_rs]
    rat_s = np.interp(phis_deg, phis_deg[valid_rs], rat_s[valid_rs])
    hw_s_circ = np.sqrt(np.maximum(smooth_nonuniform_1d(phis_deg, rat_s, 0.45), 0.0) * dist_tip)
    hw_s_body = smooth_nonuniform_1d(phis_deg, hw_s_raw, 0.35)
    circ_blend = np.clip((dist_tip - 1.4) / 1.0, 0.0, 1.0)
    circ_blend = circ_blend * circ_blend * (3.0 - 2.0 * circ_blend)
    hw_s = circ_blend * hw_s_body + (1.0 - circ_blend) * hw_s_circ
    w0s, w1s = mid_s - hw_s, mid_s + hw_s
    w0s[0] = w1s[0] = 0.5 * (w0[0] + w1[0])
    w0s[-1] = w1s[-1] = 0.5 * (w0[-1] + w1[-1])

    nose_scale = np.sqrt(np.clip(dist_tip / 2.2, 0.0, 1.0))
    wt0 = w0s - cfg["flare_in_mm"] * tip_flare * nose_scale
    wt1 = w1s + cfg["flare_out_mm"] * tip_flare * nose_scale
    wt = wt0[:, None] + ut[None, :] * (wt1 - wt0)[:, None]
    bt = np.stack([np.interp(wt[i], wb[i], b[i]) for i in range(S)])
    return w0s, w1s, wt0, wt1, wt, bt


def _compute_custom_top_surface(cfg: dict, st: dict, ut: np.ndarray, wt: np.ndarray,
                                bt: np.ndarray, t_inp: np.ndarray,
                                hit_rgb: np.ndarray | None = None,
                                hair_stats: dict | None = None) -> np.ndarray:
    """Apply Hairline & Temple Hair Outlier Guard (3D + self-calibrated relative skin color),
    L/R Symmetry Blend, 2D Tukey Twicing smoothing, and squeeze.
    """
    phis_deg = st["phi_deg"]
    nt = len(ut)
    t_work = t_inp.copy()

    # 1. Hairline / Temple Hair / Eyebrow Outlier Guard (covers forehead AND upper temples phi in [-10°, 190°]!)
    # Uses BOTH 3D skull-curve extrapolation AND self-calibrated relative skin-color distance (comparing
    # outer-rim pixels against THAT wearer's own clean mid-cheek/inner-brow skin in illumination-invariant
    # chromaticity + relative lightness - zero bias across skin tones or hair colors!).
    apply_guard = bool(cfg.get("hairline_guard", True))
    if apply_guard or hair_stats is not None:
        # Full upper-half envelope: ramps cleanly from lower cheeks (-10°/190°) up across temples & forehead
        upper_g = np.clip(np.minimum(phis_deg - (-10.0), 190.0 - phis_deg) / 18.0, 0.0, 1.0)
        upper_g = upper_g * upper_g * (3.0 - 2.0 * upper_g)
        brow_g = np.clip(np.minimum(phis_deg - 32.0, 148.0 - phis_deg) / 16.0, 0.0, 1.0)
        brow_g = brow_g * brow_g * (3.0 - 2.0 * brow_g)

        # Build per-pixel relative hair probability map (0..1) when scan carries vertex colors
        hair_prob = np.zeros_like(t_work, dtype=np.float64)
        if hit_rgb is not None and hit_rgb.shape[:2] == t_work.shape:
            rgb_ok = np.all(np.isfinite(hit_rgb), axis=-1)
            # Sample THIS wearer's own guaranteed-hairless clean skin from inner-mid cheek & inner-brow band
            skin_ref_m = (
                rgb_ok
                & (ut[None, :] >= 0.14) & (ut[None, :] <= 0.48)
                & ((phis_deg[:, None] >= -25.0) & (phis_deg[:, None] <= 205.0))
            )
            if int(skin_ref_m.sum()) >= 60:
                ref_rgb = hit_rgb[skin_ref_m].astype(np.float64)
                # Illumination-invariant normalized chromaticity (r_n, g_n) + luminance L
                ref_sum = np.maximum(ref_rgb.sum(axis=1), 0.04)
                ref_rn = ref_rgb[:, 0] / ref_sum
                ref_gn = ref_rgb[:, 1] / ref_sum
                ref_L = 0.299 * ref_rgb[:, 0] + 0.587 * ref_rgb[:, 1] + 0.114 * ref_rgb[:, 2]

                med_rn = float(np.median(ref_rn))
                med_gn = float(np.median(ref_gn))
                med_L = float(np.median(ref_L))
                mad_c = max(float(np.median(np.hypot(ref_rn - med_rn, ref_gn - med_gn))) * 1.4826, 0.022)
                mad_L = max(float(np.median(np.abs(ref_L - med_L))) * 1.4826, 0.045)

                rgb_safe = np.where(rgb_ok[..., None], hit_rgb, 0.0).astype(np.float64)
                pix_sum = np.maximum(rgb_safe.sum(axis=-1), 0.04)
                pix_rn = rgb_safe[..., 0] / pix_sum
                pix_gn = rgb_safe[..., 1] / pix_sum
                pix_L = 0.299 * rgb_safe[..., 0] + 0.587 * rgb_safe[..., 1] + 0.114 * rgb_safe[..., 2]

                # Per-station local clean skin baseline (handles temple lighting falloff fairly on ALL skin tones!)
                loc_L = np.full(len(phis_deg), med_L, dtype=np.float64)
                loc_rn = np.full(len(phis_deg), med_rn, dtype=np.float64)
                loc_gn = np.full(len(phis_deg), med_gn, dtype=np.float64)
                inner_u = (ut >= 0.14) & (ut <= 0.44)
                for i in range(len(phis_deg)):
                    mi = rgb_ok[i] & inner_u
                    if int(mi.sum()) >= 4:
                        loc_L[i] = float(np.median(pix_L[i, mi]))
                        loc_rn[i] = float(np.median(pix_rn[i, mi]))
                        loc_gn[i] = float(np.median(pix_gn[i, mi]))

                # Relative color shift vs THIS station's clean inner skin (immune to skin tone & lighting gradient!)
                d_chroma = np.hypot(pix_rn - loc_rn[:, None], pix_gn - loc_gn[:, None]) / mad_c
                # Relative luminance shift (normalized by local skin luminance so dark skin & light skin scale fairly!)
                d_lum = np.abs(pix_L - loc_L[:, None]) / max(mad_L, 0.16 * max(med_L, 0.15))
                # Require meaningful chromaticity shift OR >30% relative lightness jump above local temple shading
                # (immune to 25% temple lighting falloff on all skin tones; catches dark brown, black, blonde, grey, dyed hair!)
                z_col = 0.70 * d_chroma + 0.75 * np.maximum(0.0, d_lum - 1.70)
                hair_prob = np.where(rgb_ok, np.clip((z_col - 1.40) / 1.25, 0.0, 1.0), 0.0)
                # Gently smooth mask along rim so hairline transitions are silky smooth
                hair_prob = smooth_nonuniform_2d(phis_deg, hair_prob, 1.5, max(1.2 * (nt - 1) / 72.0, 0.6))
                hair_prob = np.clip(hair_prob, 0.0, 1.0)

        m_core = (ut >= 0.14) & (ut <= 0.48)
        m_out = ut > 0.42
        m_in = ut < 0.16
        u_core = ut[m_core]
        w_col_ramp = np.clip((ut[m_out] - 0.42) / 0.10, 0.0, 1.0)
        w_col_ramp = w_col_ramp * w_col_ramp * (3.0 - 2.0 * w_col_ramp)
        w_geo_ramp = np.clip((ut[m_out] - 0.50) / 0.20, 0.0, 1.0)
        w_geo_ramp = w_geo_ramp * w_geo_ramp * (3.0 - 2.0 * w_geo_ramp)
        w_in_ramp = (0.16 - ut[m_in]) / 0.16

        # Snapshot pre-edit surface & mirror-opposite side (exact L/R reflection around phi=90°)
        # When hair covers one temple/brow (e.g. side-part or bangs) while the opposite side is clean skin,
        # the mirrored opposite temple gives THIS wearer's exact true 3D skull curvature (much smoother &
        # more accurate than flat tangent extrapolation!).
        t_orig = t_work.copy()
        t_mir_all = t_orig[::-1]
        hp_mir_all = hair_prob[::-1]
        hair_flag_out = np.zeros((len(phis_deg), int(m_out.sum())), dtype=bool)

        for i in np.where(upper_g > 1e-3)[0]:
            ug = float(upper_g[i])
            bg = float(brow_g[i])
            yc = t_orig[i, m_core]
            yc_mir = t_mir_all[i, m_core]

            # Robust weighted linear fit on clean inner skin (down-weight any hair-colored pixels in core)
            w_fit = np.maximum(0.15, 1.0 - 0.85 * hair_prob[i, m_core])
            w_sum = max(float(w_fit.sum()), 1e-6)
            u_w_mean = float((w_fit * u_core).sum() / w_sum)
            y_mean = float((w_fit * yc).sum() / w_sum)
            du_w = u_core - u_w_mean
            slope = float(((w_fit * (yc - y_mean)) @ du_w) / max(float((w_fit * du_w) @ du_w), 1e-6))

            # Seamless local L/R skin offset so mirrored curve stitches with 0.0 mm step even with slight head yaw
            w_pair = np.maximum(0.10, (1.0 - 0.85 * hair_prob[i, m_core]) * (1.0 - 0.85 * hp_mir_all[i, m_core]))
            delta_lr = float((w_pair * (yc - yc_mir)).sum() / max(float(w_pair.sum()), 1e-6))

            if m_out.any():
                pred_o = y_mean + slope * (ut[m_out] - u_w_mean)
                sym_o = t_mir_all[i, m_out] + delta_lr
                dev_o = t_orig[i, m_out] - pred_o
                hp_o = hair_prob[i, m_out]
                hp_mir_o = hp_mir_all[i, m_out]

                # Track detected hair pixels (color OR genuine outward geometric hair-bump >= 1.6 mm)
                geo_step = pred_o - t_orig[i, m_out]
                hair_flag_out[i] = (hp_o >= 0.45) | (geo_step >= 1.60)

                if apply_guard:
                    # How much cleaner is the mirrored opposite temple/brow?
                    # (1) If opposite side is clean skin (hp_mir_o low), trust sym_o (true curved skull!)
                    # (2) If BOTH sides have hair, fall back gently to bounded tangent pred_o (clamped so it never overshoots inward!)
                    mir_clean = np.clip(1.0 - 1.35 * hp_mir_o, 0.0, 1.0)
                    # Also use sym_o when geometric step is clearly larger on this side than the mirror side!
                    dev_mir_o = t_mir_all[i, m_out] - (float((w_fit * yc_mir).sum() / w_sum) + slope * (ut[m_out] - u_w_mean))
                    geo_asymm = np.clip((dev_mir_o - dev_o - 0.6) / 1.8, 0.0, 1.0)
                    use_sym = np.clip(np.maximum(mir_clean, geo_asymm * np.clip(1.0 - hp_mir_o, 0.0, 1.0)), 0.0, 1.0)

                    # Bounded tangent fallback (gentle, prevents over-digging on curved temples!)
                    pred_safe = t_orig[i, m_out] + np.clip(pred_o - t_orig[i, m_out], -1.8, 2.8)
                    # Best curved target surface at each outer-rim sample
                    curve_target = use_sym * sym_o + (1.0 - use_sym) * pred_safe

                    # Hair protrudes outward relative to THAT side's own inner-skin slope (pred_o - t_orig > 0);
                    # using pred_o (not sym_o) ensures natural clean-skin L/R facial asymmetry is never altered when Symmetry Blend = 0!
                    hair_protrude = np.clip((geo_step - 0.85) / 1.60, 0.0, 1.0)
                    col_w = w_col_ramp * hp_o * np.clip((curve_target - t_orig[i, m_out] + 0.5) / 0.9, 0.25, 1.0)
                    geo_w = w_geo_ramp * (0.75 + 0.20 * use_sym) * hair_protrude
                    eff_w = ug * np.clip(np.maximum(col_w, geo_w), 0.0, 1.0)
                    t_work[i, m_out] = (1.0 - eff_w) * t_orig[i, m_out] + eff_w * curve_target

            if apply_guard and m_in.any() and bg > 1e-3:
                pred_i = y_mean + slope * (ut[m_in] - u_w_mean)
                clamped_i = pred_i + np.clip(t_orig[i, m_in] - pred_i, -1.6, 1.8)
                blend_i = bg * w_in_ramp
                t_work[i, m_in] = (1.0 - blend_i) * t_orig[i, m_in] + blend_i * clamped_i

        if hair_stats is not None:
            m_upper_band = (phis_deg >= 0.0) & (phis_deg <= 180.0)
            if m_upper_band.any() and m_out.any():
                hf = hair_flag_out[m_upper_band]
                hf_mir = hair_flag_out[::-1][m_upper_band]
                hair_pct = float(hf.mean() * 100.0)
                bilateral_pct = float((hf & hf_mir).mean() * 100.0)
                core_pct = float((hair_prob[m_upper_band][:, m_core] >= 0.50).mean() * 100.0) if m_core.any() else 0.0
            else:
                hair_pct = bilateral_pct = core_pct = 0.0
            hair_stats.update(dict(
                hair_coverage_pct=round(hair_pct, 1),
                bilateral_hair_pct=round(bilateral_pct, 1),
                core_hair_pct=round(core_pct, 1),
                hair_warning=bool(hair_pct >= 22.0 or bilateral_pct >= 12.0 or core_pct >= 12.0),
            ))

    # 2. Optional Left/Right Symmetry Blend (0.0 = exact asymmetric scan, 1.0 = mirror-averaged)
    sym = float(cfg.get("symmetry_blend", 0.0))
    if sym > 1e-4:
        t_sym = 0.5 * (t_work + t_work[::-1])
        t_work = (1.0 - sym) * t_work + sym * t_sym

    raw_skin = bt + t_work

    # 3. Curvature-preserving 2D Tukey Twicing parameterized by surface_smoothness (0..1)
    # Scale sig_w by (nt - 1)/72 so fast preview (nt=33) and full build (nt=73) match physically!
    s_lvl = float(cfg.get("surface_smoothness", 0.60))
    scale_w = (nt - 1) / 72.0

    def _twicing_2d(arr, sig_mm: float, sig_w: float):
        g1 = smooth_nonuniform_2d(phis_deg, arr, math.degrees(sig_mm / 60.0), sig_w)
        g2 = smooth_nonuniform_2d(phis_deg, arr - g1, math.degrees(sig_mm / 60.0), sig_w)
        return g1 + g2

    if s_lvl <= 0.02:
        skin = smooth_nonuniform_2d(phis_deg, raw_skin, math.degrees(0.8 / 60.0), max(0.5 * scale_w, 0.25))
    else:
        base_sig_mm = 0.8 + 5.0 * s_lvl
        base_sig_w = (0.5 + 3.4 * s_lvl) * scale_w
        brow_sig_mm = 1.0 + 14.0 * s_lvl
        brow_sig_w = (0.6 + 15.6 * s_lvl) * scale_w
        brow_sm_w = np.clip(np.minimum(phis_deg - 28.0, 152.0 - phis_deg) / 22.0, 0.0, 1.0)
        brow_sm_w = brow_sm_w * brow_sm_w * (3.0 - 2.0 * brow_sm_w)
        s_base = _twicing_2d(raw_skin, base_sig_mm, base_sig_w)
        s_brow = _twicing_2d(raw_skin, brow_sig_mm, brow_sig_w)
        skin = (1.0 - brow_sm_w[:, None]) * s_base + brow_sm_w[:, None] * s_brow

    # 4. Squeeze, Temple Snugness, Tip width taper, and hard minimum depth guard
    temple_w = np.exp(-0.5 * (np.minimum(np.abs(phis_deg - 0.0), np.abs(phis_deg - 180.0)) / 18.0) ** 2)
    top_abs = skin + (float(cfg["squeeze_mm"]) + float(cfg["temple_squeeze_mm"]) * temple_w)[:, None]
    w_var_scale = np.clip((wt[:, -1] - wt[:, 0]) / 4.5, 0.0, 1.0)
    w_var_scale = w_var_scale * w_var_scale * (3.0 - 2.0 * w_var_scale)
    top_mean = top_abs.mean(axis=1, keepdims=True)
    top_abs = top_mean + w_var_scale[:, None] * (top_abs - top_mean)

    # 5. Print-Safe Edge Bullnose Guard:
    # When a curved temple (or hairline-inpainted rim) recedes steeply toward the outer/inner rail
    # (|d(top_abs)/dw| > ~0.8), the outer wall meets the steep contact face at an acute angle, forming
    # a paper-thin (<1.5 mm) knife-edge fin that is hard to FDM-print cleanly in TPU.
    # Smoothly cap steep edge slopes downward (never poking into skin!) so both edges always terminate
    # in a sturdy, printable >=3.5 mm wide rounded bullnose while leaving the inner skin-contact band untouched.
    dw_arr = np.maximum(np.diff(wt, axis=1), 1e-4)
    top_lim = top_abs.copy()
    for j in range(1, nt):
        u_mid = 0.5 * (ut[j] + ut[j - 1])
        if u_mid >= 0.35:
            t_r = min(1.0, (u_mid - 0.35) / 0.65)
            s_cap = 1.05 * (1.0 - t_r) + 0.48 * t_r
            top_lim[:, j] = np.minimum(top_lim[:, j], top_lim[:, j - 1] + s_cap * dw_arr[:, j - 1])
    for j in range(nt - 2, -1, -1):
        u_mid = 0.5 * (ut[j] + ut[j + 1])
        if u_mid <= 0.55:
            t_r = min(1.0, (0.55 - u_mid) / 0.55)
            s_cap = 1.05 * (1.0 - t_r) + 0.52 * t_r
            top_lim[:, j] = np.minimum(top_lim[:, j], top_lim[:, j + 1] + s_cap * dw_arr[:, j])
    trim_delta = top_lim - top_abs  # strictly <= 0
    if float(trim_delta.min()) < -1e-3:
        trim_sm = smooth_nonuniform_2d(phis_deg, trim_delta, 2.2, max(1.6 * scale_w, 0.7))
        top_abs = top_abs + np.minimum(trim_sm, 0.0)

    # Smooth upper envelope over SG08's back face so SG08's brow locking-tab & S-clip relief
    # (which has a 5.7 mm step across the brow!) can NEVER emboss/telegraph onto the face side!
    win_u = max(7, int(round(nt * 0.25)) | 1)
    bt_peak = ndimage.maximum_filter(bt, size=(1, win_u), mode="nearest")
    bt_env = smooth_nonuniform_2d(phis_deg, bt_peak, 3.0, max(4.0 * scale_w, 1.5))
    min_floor = np.maximum(bt, bt_env) + float(cfg["carrier_hard_min_mm"]) + 3.2
    floor_hit = top_abs < (min_floor + 1.0)
    top_abs = np.maximum(top_abs, min_floor)
    if floor_hit.any():
        top_sm = smooth_nonuniform_2d(phis_deg, top_abs, 2.5, max(2.5 * scale_w, 1.0))
        clamp_w = smooth_nonuniform_2d(phis_deg, floor_hit.astype(np.float64), 3.0, max(2.0 * scale_w, 1.0))
        clamp_w = np.clip(clamp_w * 1.4, 0.0, 1.0)
        top_abs = np.maximum(
            (1.0 - clamp_w) * top_abs + clamp_w * top_sm,
            bt + float(cfg["carrier_hard_min_mm"]) + 2.8,
        )
    return top_abs


def _csg_rounded_rect_y(x_lo: float, x_hi: float, z_lo: float, z_hi: float,
                        radius: float = 0.75, y_lo: float = -52.0, y_hi: float = 0.0) -> mf.Manifold:
    """Clean rounded-rectangle prism in XZ extruded along Y (for CSG flex-relief notches)."""
    w = max(x_hi - x_lo, 0.2)
    h = max(z_hi - z_lo, 0.2)
    r = min(radius, 0.48 * w, 0.48 * h)
    pts = _rounded_rect_pts(w, h, r, segs_per_corner=10)
    cx = 0.5 * (x_lo + x_hi)
    cz = 0.5 * (z_lo + z_hi)
    pts = [[p[0] + cx, p[1] + cz] for p in pts]
    cs = mf.CrossSection([pts])
    # Rotate +90 around X maps (x, z_cs, y_ex) -> (x, -y_ex, z_cs), so translate Y to y_hi
    return mf.Manifold.extrude(cs, float(y_hi - y_lo)).rotate([90.0, 0.0, 0.0]).translate([0.0, float(y_hi), 0.0])


def build_integrated_nose_flaps(cfg: dict, st: dict, wt: np.ndarray, bt: np.ndarray,
                                top_abs: np.ndarray, face_scene) -> list[trimesh.Trimesh]:
    """Build glass-smooth, full-depth flexible TPU nose light-blocker flaps with crisp
    CSG-cut dual front & rear flex-relief notches anchored into the inner cheek tips.

    - Constructs an unwarped, orthogonal smooth curved sheet along Valve's under-lens
      inverted-U arch (strictly >=2.3 mm below ETS__05/06 & ETS__01/03 at 58-72 mm IPD).
    - Uses real Manifold3D CSG subtraction to cut clean rounded-end flex-relief notches
      at both the front and rear corners where each flap meets the cheek wall, leaving a
      sturdy central ~56% living-hinge tongue with ZERO warped/garbled triangles.
    - Adapts cleanly to `nose_blocker_type`:
        * 'stock'    -> smooth full-depth curtain sweeping forward under lenses toward NG__02.
        * 'extended' -> smooth continuation tucked cleanly behind Extended NG__01 (0.000 mm^3 overlap).
    """
    S = len(st["phi"])
    nt = wt.shape[1]
    # Always build the clean full-depth flexible TPU curtain (regardless of Stock vs. Extended preview toggle)
    # so users can visually compare how it seats alongside either removable Valve silicone nose blocker.
    nu, nv = 24, 14
    flaps: list[trimesh.Trimesh] = []

    arch_x = np.array([6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 34.0])
    arch_y_safe = np.array([-20.5, -24.2, -26.0, -28.6, -30.0, -31.2, -32.2, -33.0, -34.0, -34.8, -35.6, -36.8, -37.6])
    stock_z_max = np.array([15.0, 14.6, 14.2, 13.8, 13.4, 13.0, 12.6, 12.0, 11.4, 10.6, 9.6, 7.2, 6.8])

    p0 = pt3(st, 0, wt[0:1, nt // 2], top_abs[0:1, nt // 2])[0]
    for side in (+1.0, -1.0):
        i_tip = 0 if (p0[0] * side > 0.0) else (S - 1)
        anc_off = min(14, max(4, S // 12))
        i_anc = anc_off if i_tip == 0 else (S - 1 - anc_off)

        p_anc_face = pt3(st, i_anc, np.array([wt[i_anc, nt // 2]]), np.array([top_abs[i_anc, nt // 2]]))[0]
        p_tip_base = pt3(st, i_tip, np.array([wt[i_tip, nt // 2]]), np.array([bt[i_tip, nt // 2]]))[0]
        p_tip_face = pt3(st, i_tip, np.array([wt[i_tip, nt // 2]]), np.array([top_abs[i_tip, nt // 2]]))[0]

        x_edge = float(abs(p_tip_face[0]))
        x_root = x_edge + 3.8  # central living-hinge tongue buried inside cheek wall
        y_root = float(0.5 * (p_tip_face[1] + p_anc_face[1]))
        z_root_rear = float(0.5 * (p_tip_face[2] + p_anc_face[2])) + 0.8
        z_root_front = float(min(p_tip_base[2] - 2.5, 6.8))

        # Raycast wearer's real 3D face/nose along the under-lens inverted-U arch
        xs_probe = np.linspace(x_edge, 5.5, 56)
        ys_probe = np.interp(xs_probe, arch_x, arch_y_safe)
        w_y0 = np.clip((xs_probe - (x_edge - 4.5)) / 4.5, 0.0, 1.0)
        ys_probe = w_y0 * y_root + (1.0 - w_y0) * ys_probe

        orgs = np.column_stack([side * xs_probe, ys_probe, np.full_like(xs_probe, 45.0)]).astype(np.float32)
        dirs = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (len(xs_probe), 1))
        ans = face_scene.cast_rays(np.hstack([orgs, dirs]))
        thit = ans["t_hit"].astype(np.float64)
        z_hit = np.where(np.isfinite(thit) & (thit < 125.0), 45.0 - thit, np.nan)
        ok = np.isfinite(z_hit)
        u_p = np.linspace(0.0, 1.0, len(xs_probe))
        z_hit = np.interp(u_p, u_p[ok], z_hit[ok]) if ok.any() else np.full_like(u_p, z_root_rear)
        z_hit = ndimage.gaussian_filter1d(z_hit, sigma=3.5, mode="nearest")

        # Auto-detect nose flank where nose rises forward past cheek plane
        z_ref = float(np.median(z_hit[:6]))
        hit_nose = np.where(((z_hit - z_ref) > 6.0) & (xs_probe < 20.5))[0]
        x_tip = float(np.clip(xs_probe[hit_nose[0]] + 0.4, 7.5, 15.0)) if len(hit_nose) > 0 else 8.5

        # 100% unwarped, orthogonal smooth tensor-product sheet (zero normal twisting!)
        u = np.linspace(0.0, 1.0, nu)
        v = np.linspace(0.0, 1.0, nv)
        x_u = x_root + u * (x_tip - x_root)
        u_free = np.clip((x_edge - x_u) / max(x_edge - x_tip, 1.0), 0.0, 1.0)
        s_free = u_free * u_free * (3.0 - 2.0 * u_free)

        y_arch_u = np.interp(x_u, arch_x, arch_y_safe)
        w_ry = np.clip((x_u - (x_edge - 4.0)) / 5.0, 0.0, 1.0)
        w_ry = w_ry * w_ry * (3.0 - 2.0 * w_ry)
        y_u = ndimage.gaussian_filter1d(w_ry * y_root + (1.0 - w_ry) * y_arch_u, sigma=1.8, mode="nearest")

        z_face_u = np.interp(np.clip(x_u, 5.5, x_edge), xs_probe[::-1], z_hit[::-1])
        z_rear_u = z_face_u + 0.9 + 0.7 * (u_free ** 1.5)
        w_rz = np.exp(-((u / 0.16) ** 2))
        z_rear_u = ndimage.gaussian_filter1d(w_rz * z_root_rear + (1.0 - w_rz) * z_rear_u, sigma=1.8, mode="nearest")

        z_cap_u = np.interp(x_u, arch_x, stock_z_max)
        z_front_u = z_root_front * (1.0 - s_free) + np.minimum(13.0, z_cap_u) * s_free
        z_front_u = ndimage.gaussian_filter1d(z_front_u, sigma=2.0, mode="nearest")
        z_front_u = np.minimum(z_front_u, z_cap_u)

        z_rear_u = np.minimum(z_rear_u, z_front_u - 6.5)

        U, V = np.meshgrid(u, v, indexing="ij")
        X = side * x_u[:, None] * np.ones((1, nv))
        tip_r = np.clip((u - 0.85) / 0.15, 0.0, 1.0)
        z_mid_u = 0.5 * (z_front_u + z_rear_u)
        half_z = 0.5 * (z_front_u - z_rear_u) * np.sqrt(np.maximum(1.0 - 0.30 * (tip_r ** 2), 0.55))
        Z = z_mid_u[:, None] + (1.0 - 2.0 * V) * half_z[:, None]
        Y = y_u[:, None] + 1.4 * V * s_free[:, None]

        M = np.stack([X, Y, Z], axis=-1)
        du_v = np.gradient(M, axis=0)
        dv_v = np.gradient(M, axis=1)
        nrm = np.cross(du_v, dv_v)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-8)
        if float(nrm[..., 1].mean()) < 0.0:
            nrm = -nrm

        thk = (2.0 * (1.0 - u_free) ** 1.3 + 1.45 * (1.0 - (1.0 - u_free) ** 1.3))[:, None]
        P_top = M + 0.5 * thk[..., None] * nrm
        P_bot = M - 0.5 * thk[..., None] * nrm

        V_all = np.vstack([P_top.reshape(-1, 3), P_bot.reshape(-1, 3)])
        off = nu * nv
        tris = []

        def _vid(ii: int, jj: int, bot: bool = False) -> int:
            return (off if bot else 0) + ii * nv + jj

        for ii in range(nu - 1):
            for jj in range(nv - 1):
                a, b_, c, d_ = _vid(ii, jj), _vid(ii + 1, jj), _vid(ii + 1, jj + 1), _vid(ii, jj + 1)
                tris.extend([(a, b_, c), (a, c, d_)])
                a2, b2, c2, d2 = _vid(ii, jj, True), _vid(ii + 1, jj, True), _vid(ii + 1, jj + 1, True), _vid(ii, jj + 1, True)
                tris.extend([(a2, c2, b2), (a2, d2, c2)])
        for ii in range(nu - 1):
            tris.extend([(_vid(ii, 0), _vid(ii, 0, True), _vid(ii + 1, 0, True)), (_vid(ii, 0), _vid(ii + 1, 0, True), _vid(ii + 1, 0))])
            tris.extend([(_vid(ii, nv - 1), _vid(ii + 1, nv - 1), _vid(ii + 1, nv - 1, True)), (_vid(ii, nv - 1), _vid(ii + 1, nv - 1, True), _vid(ii, nv - 1, True))])
        for jj in range(nv - 1):
            tris.extend([(_vid(0, jj), _vid(0, jj + 1), _vid(0, jj + 1, True)), (_vid(0, jj), _vid(0, jj + 1, True), _vid(0, jj, True))])
            tris.extend([(_vid(nu - 1, jj), _vid(nu - 1, jj, True), _vid(nu - 1, jj + 1, True)), (_vid(nu - 1, jj), _vid(nu - 1, jj + 1, True), _vid(nu - 1, jj + 1))])

        raw_tm = trimesh.Trimesh(vertices=V_all, faces=np.asarray(tris, dtype=np.int32), process=False)
        raw_tm.fix_normals()
        flap_mf = to_manifold(raw_tm)

        # Clean CSG rounded flex-relief notches at front & rear root corners:
        # Cuts cleanly from |X| = x_edge - 1.4 outward past x_root so ONLY the sturdy central ~56%
        # living-hinge tongue embeds into the cheek wall, leaving crisp rounded flex slits on both ends!
        i_exit = int(np.argmin(np.abs(x_u - (x_edge - 0.5))))
        zf_exit = float(z_front_u[i_exit])
        zr_exit = float(z_rear_u[i_exit])
        span_z = max(zf_exit - zr_exit, 6.0)
        notch_d = min(4.2, 0.22 * span_z)
        x_in_cut = x_edge - 1.35
        x_out_cut = x_root + 2.5
        if side > 0:
            xl, xh = x_in_cut, x_out_cut
        else:
            xl, xh = -x_out_cut, -x_in_cut
        cut_front = _csg_rounded_rect_y(xl, xh, zf_exit - notch_d, zf_exit + 8.0, radius=0.80)
        cut_rear = _csg_rounded_rect_y(xl, xh, zr_exit - 8.0, zr_exit + notch_d, radius=0.80)
        clean_tm = to_trimesh_clean(flap_mf - cut_front - cut_rear, simplify_eps=0.0)
        flaps.append(clean_tm)
    return flaps


# --------------------------------------------------------------------------- Mode 2, 3 & 4: Custom Face (2-Piece or 1-Piece TPU) / Stock 2-Piece
def _build_two_piece(cfg: dict, out_dir: Path, sg8: trimesh.Trimesh, sg7: trimesh.Trimesh,
                     mags: dict, placed_face_mesh: Path | None,
                     core_dir: Path,
                     progress_cb: Callable[[str, int], None] | None) -> dict:
    is_1piece = cfg["mode"] == "custom_1piece_tpu"
    is_custom = cfg["mode"] in ("custom_face", "custom_1piece_tpu")
    if is_custom and (placed_face_mesh is None or not Path(placed_face_mesh).exists()):
        raise FileNotFoundError(f"{cfg['mode']} mode requires a valid placed_face_mesh (.ply)!")

    if progress_cb:
        progress_cb("Sampling Valve SG08 mounting geometry & contact stations...", 12)
    st = sample_sg08_stations(cfg, sg8, sg7, extract_sg07_contour=(not is_custom))
    S = len(st["phi"])
    nw = cfg["n_w"]
    u = st["u"]
    w0, w1, b, k = st["w0"], st["w1"], st["b"], st["k"]
    phis_deg, dist_tip = st["phi_deg"], st["dist_tip"]
    wb = w0[:, None] + u[None, :] * (w1 - w0)[:, None]

    mq_key = str(cfg.get("mesh_quality", "standard")).lower()
    nt = 73 if (not is_custom or mq_key == "ultra") else (41 if mq_key == "fast" else 57)
    s_u = np.linspace(0.0, 1.0, nt)
    ut = 0.25 * s_u + 0.75 * (0.5 * (1.0 - np.cos(np.pi * s_u)))

    # Determine whether brow needs extra depth for brow mount (Forehead Pod / Tundra Tracker) or wire routing
    has_brow_mount = bool(cfg.get("enable_pod_mount", False) or cfg.get("enable_tundra_mount", False))
    need_thick_brow = bool(has_brow_mount or cfg["enable_wire_routing"])
    brow_w = np.clip((np.minimum(phis_deg - 35.0, 145.0 - phis_deg)) / 20.0, 0.0, 1.0)
    brow_w = brow_w * brow_w * (3.0 - 2.0 * brow_w)
    car_min_base = float(cfg["carrier_min_mm"])
    car_brow_min = float(cfg["carrier_brow_min_mm"]) if need_thick_brow else car_min_base
    car_min_arr = car_min_base + (max(car_brow_min, car_min_base) - car_min_base) * brow_w

    ray_miss_pct = 0.0
    hair_stats: dict = {}
    if is_custom:
        if progress_cb:
            progress_cb("Raycasting fused face scan & computing custom cushion contour...", 24)
        fc = read_mesh(placed_face_mesh)
        face_scene = RaycastingScene.from_mesh(fc)
        tri_cols = _face_tri_colors(fc)

        w0s, w1s, wt0, wt1, wt, bt = _compute_custom_w_rails(cfg, st, ut)

        if tri_cols is not None:
            t, hit_rgb = cast_face(face_scene, st, wt, bt, tri_colors=tri_cols)
        else:
            t, hit_rgb = cast_face(face_scene, st, wt, bt), None
        ray_miss_pct = float(np.isnan(t).mean() * 100.0)
        tmin = np.nanmin(np.where(np.isfinite(t), t, np.inf), axis=1)
        tmin = ndimage.minimum_filter1d(np.where(np.isfinite(tmin), tmin, float(np.nanmedian(tmin)) if np.isfinite(tmin).any() else 18.0), 7)
        t = inpaint_2d(np.minimum(t, (tmin + cfg["contact_window_mm"])[:, None]))

        hair_stats = {}
        top_abs = _compute_custom_top_surface(cfg, st, ut, wt, bt, t, hit_rgb=hit_rgb, hair_stats=hair_stats)

        top_on_plate = np.stack([np.interp(wb[i], wt[i], top_abs[i]) for i in range(S)])
        w_mid_s = 0.5 * (w0s + w1s)
        w_span_s = np.maximum(w1s - w0s, 1e-4)
        ws_grid = w0s[:, None] + u[None, :] * w_span_s[:, None]
        dw_s = ws_grid - w_mid_s[:, None]

        target_split = top_on_plate - cfg["cushion_target_mm"]
        c0_raw = target_split.mean(axis=1)
        valid_sl = w_span_s >= 4.0
        slope_raw = np.zeros(S)
        for i in range(S):
            if valid_sl[i]:
                slope_raw[i] = float((target_split[i] @ dw_s[i]) / max(float(dw_s[i] @ dw_s[i]), 1e-6))
        slope_raw = np.interp(phis_deg, phis_deg[valid_sl], slope_raw[valid_sl])
        c0 = smooth_nonuniform_1d(phis_deg, c0_raw, cfg["split_smooth_deg"])
        c1_slope = smooth_nonuniform_1d(phis_deg, slope_raw, 10.0)
        tilt_vec = c1_slope[:, None] * dw_s

        max_c0 = np.min(top_on_plate - cfg["cushion_min_mm"] - tilt_vec, axis=1)
        req_c0 = np.max(b + cfg["carrier_hard_min_mm"] - tilt_vec, axis=1)
        pref_c0 = np.minimum(np.max(b + car_min_arr[:, None] - tilt_vec, axis=1), max_c0)
        req_c0 = np.maximum(req_c0, pref_c0)
    else:
        if progress_cb:
            progress_cb("Sculpting symmetric Valve stock-shape silhouette...", 24)
        w7_lo_sm = smooth_nonuniform_1d(phis_deg, 0.5 * (st["w7_lo_raw"] + st["w7_lo_raw"][::-1]), 1.0)
        w7_hi_sm = smooth_nonuniform_1d(phis_deg, 0.5 * (st["w7_hi_raw"] + st["w7_hi_raw"][::-1]), 1.0)
        w7_lo_sm = 0.5 * (w7_lo_sm + w7_lo_sm[::-1])
        w7_hi_sm = 0.5 * (w7_hi_sm + w7_hi_sm[::-1])
        d7_sm = smooth_nonuniform_2d(phis_deg, 0.5 * (st["d7_top_raw"] + st["d7_top_raw"][::-1]), 1.2, 0.9)
        d7_sm = 0.5 * (d7_sm + d7_sm[::-1])

        tip_close = np.clip((dist_tip - 0.5) / 4.5, 0.0, 1.0)
        tip_close = tip_close * tip_close * (3.0 - 2.0 * tip_close)
        w0_sym = 0.5 * (w0 + w0[::-1])
        w1_sym = 0.5 * (w1 + w1[::-1])
        wt0 = tip_close * w7_lo_sm + (1.0 - tip_close) * w0_sym
        wt1 = tip_close * w7_hi_sm + (1.0 - tip_close) * w1_sym
        brow_cap_w = np.exp(-0.5 * ((phis_deg - 90.0) / 28.0) ** 2)
        wt1 = wt1 - 0.65 * brow_cap_w
        wt0[0] = wt1[0] = 0.5 * (w0[0] + w1[0])
        wt0[-1] = wt1[-1] = 0.5 * (w0[-1] + w1[-1])
        wt = wt0[:, None] + ut[None, :] * (wt1 - wt0)[:, None]

        w_var_scale = np.clip((wt[:, -1] - wt[:, 0]) / 4.5, 0.0, 1.0)
        w_var_scale = w_var_scale * w_var_scale * (3.0 - 2.0 * w_var_scale)
        top_abs = d7_sm.mean(axis=1, keepdims=True) + w_var_scale[:, None] * (d7_sm - d7_sm.mean(axis=1, keepdims=True))

        int_sl = slice(12, nt - 12)
        w_mid_7 = 0.5 * (wt0 + wt1)
        d_int_mean = top_abs[:, int_sl].mean(axis=1)
        slope_raw = np.zeros(S)
        valid_sl = (wt1 - wt0) >= 4.5
        for i in range(S):
            if valid_sl[i]:
                dw_i = wt[i, int_sl] - w_mid_7[i]
                slope_raw[i] = float(((top_abs[i, int_sl] - d_int_mean[i]) @ dw_i) / max(float(dw_i @ dw_i), 1e-6))
        slope_raw = np.interp(phis_deg, phis_deg[valid_sl], slope_raw[valid_sl])
        slope_raw = 0.5 * (slope_raw + slope_raw[::-1])
        c1_slope = smooth_nonuniform_1d(phis_deg, slope_raw, 10.0)
        c1_slope = 0.5 * (c1_slope + c1_slope[::-1])

        c0 = smooth_nonuniform_1d(phis_deg, d_int_mean - cfg["cushion_target_mm"], cfg["split_smooth_deg"])
        c0 = 0.5 * (c0 + c0[::-1])
        w_mid_b = 0.5 * (w0 + w1)
        tilt_b = c1_slope[:, None] * (wb - w_mid_b[:, None])
        req_c0 = np.max(b + car_min_arr[:, None] - tilt_b, axis=1)
        top_on_b = np.stack([np.interp(wb[i], wt[i], top_abs[i]) for i in range(S)])
        max_c0 = np.min(top_on_b[:, 8:nw - 8] - cfg["cushion_min_mm"] - tilt_b[:, 8:nw - 8], axis=1)
        req_c0 = np.minimum(req_c0, max_c0)
        w_mid_s = w_mid_b
        w_span_s = np.maximum(w1 - w0, 1e-4)

    # Enforce magnet pocket backing floor on both custom_face & stock_2piece
    need_from_face = cfg["magnet_depth"] + cfg["magnet_backing_min"]
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
        mface = mc + ma * (m["t"] / 2.0)
        u_m = np.cross(ma, [0.0, 1.0, 0.0])
        if np.linalg.norm(u_m) < 0.1:
            u_m = np.cross(ma, [1.0, 0.0, 0.0])
        u_m /= np.linalg.norm(u_m)
        v_m = np.cross(ma, u_m)
        r_chk = cfg["magnet_d"] / 2.0 + 0.35
        floor_pts = [mface - need_from_face * ma]
        for th in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
            floor_pts.append(mface - need_from_face * ma + r_chk * (math.cos(th) * u_m + math.sin(th) * v_m))
        floor_pts = np.asarray(floor_pts, float)
        p_phi = math.degrees(math.atan2(mc[1] - YC, mc[0]))
        if p_phi < -90.0:
            p_phi += 360.0
        for i in range(S):
            if abs(phis_deg[i] - p_phi) > 4.5:
                continue
            u_rad = np.array([math.cos(st["phi"][i]), math.sin(st["phi"][i]), 0.0])
            rel = floor_pts - np.array([0.0, YC, 0.0])
            rz = np.stack([rel @ u_rad, floor_pts[:, 2]], axis=1)
            pw_f = rz @ st["w"][i]; pd_f = rz @ st["d"][i]
            dw_f = np.clip(pw_f - w_mid_s[i], -0.5 * w_span_s[i], 0.5 * w_span_s[i])
            req_c0[i] = max(req_c0[i], float(np.max(pd_f - c1_slope[i] * dw_f)))

    if not is_custom:
        req_c0 = 0.5 * (req_c0 + req_c0[::-1])

    for _ in range(12):
        deficit = np.maximum(req_c0 - c0, 0.0)
        dmax = float(deficit.max())
        if dmax < 0.04:
            break
        bell = smooth_nonuniform_1d(phis_deg, deficit, 8.5)
        bmax = float(bell.max())
        if bmax < 1e-6:
            break
        c0 = c0 + bell * min(0.65 * dmax / bmax, 1.8)
    c0 = smooth_nonuniform_1d(phis_deg, c0, 5.0)
    if not is_custom:
        c0 = 0.5 * (c0 + c0[::-1])
        # Sample exact SG07 wall width at split depth
        split_prov = c0[:, None] + tilt_b
        w7_sp_lo, w7_sp_hi = np.zeros(S), np.zeros(S)
        for i in range(S):
            d_tgt = float(split_prov[i, nw // 2])
            cr = []
            for L in st["raw_Q_loops"][i]:
                lw = L @ st["w"][i]; ld = L @ st["d"][i]
                a, c = ld[:-1], ld[1:]
                m = ((a - d_tgt) * (c - d_tgt) <= 0) & (np.abs(c - a) > 1e-9)
                if m.any():
                    tt = (d_tgt - a[m]) / (c[m] - a[m])
                    v = (tt >= 0.0) & (tt <= 1.0)
                    if v.any():
                        cr.extend((lw[:-1][m][v] + tt[v] * (lw[1:][m][v] - lw[:-1][m][v])).tolist())
            w7_sp_lo[i] = float(min(cr)) if len(cr) >= 2 else float(w0[i])
            w7_sp_hi[i] = float(max(cr)) if len(cr) >= 2 else float(w1[i])
        w7_sp_lo = 0.5 * (w7_sp_lo + w7_sp_lo[::-1])
        w7_sp_hi = 0.5 * (w7_sp_hi + w7_sp_hi[::-1])
        w0s = np.maximum(tip_close * smooth_nonuniform_1d(phis_deg, w7_sp_lo, 2.5) + (1.0 - tip_close) * w0_sym, wt0)
        w1s = np.minimum(tip_close * smooth_nonuniform_1d(phis_deg, w7_sp_hi, 2.5) + (1.0 - tip_close) * w1_sym, wt1)
        w0s[0] = w1s[0] = 0.5 * (w0[0] + w1[0])
        w0s[-1] = w1s[-1] = 0.5 * (w0[-1] + w1[-1])
        w0s = 0.5 * (w0s + w0s[::-1])
        w1s = 0.5 * (w1s + w1s[::-1])
        w_mid_s = 0.5 * (w0s + w1s)
        w_span_s = np.maximum(w1s - w0s, 1e-4)
        ws_grid = w0s[:, None] + u[None, :] * w_span_s[:, None]
        dw_s = ws_grid - w_mid_s[:, None]

    split_abs = c0[:, None] + c1_slope[:, None] * dw_s
    b_on_s = np.stack([np.interp(ws_grid[i], wb[i], b[i]) for i in range(S)])
    split_h = split_abs - b_on_s
    top_on_s = np.stack([np.interp(ws_grid[i], wt[i], top_abs[i]) for i in range(S)])
    cushion_thk = top_on_s - split_abs

    if progress_cb:
        progress_cb("Sweeping watertight carrier riser & 3D-rolled cushion...", 38)

    # Riser bottom cleanly embedded inside SG08
    thk = np.maximum(b - k, 0.35)
    edge_mask = np.minimum(np.arange(nw), nw - 1 - np.arange(nw)) < 4
    tip_mask = dist_tip < 1.8
    max_emb = np.where(tip_mask[:, None] | edge_mask[None, :], 0.22, 0.34)
    rb = b - np.minimum(max_emb, 0.48 * thk)
    U_lim = ndimage.minimum_filter(b - 0.10, size=(3, 3), mode="nearest")
    L_lim = ndimage.maximum_filter(k + 0.16, size=(3, 3), mode="nearest")
    rb = np.where(L_lim < U_lim, np.clip(rb, L_lim, U_lim), rb)
    rb = np.maximum(rb, b - 0.34)

    riser_tm = None
    if not is_1piece:
        Pc = np.zeros((S, 2 * nw, 3))
        for i in range(S):
            Pc[i, :nw] = pt3(st, i, wb[i], rb[i])
            Pc[i, nw:] = pt3(st, i, ws_grid[i], split_abs[i])[::-1]
        riser_tm = tube_mesh(Pc, close_apex=True)
        del Pc

    # 3D-rolled cushion
    bd_grid = np.array([np.interp(ut, u, split_abs[i]) for i in range(S)])
    P_flat = np.zeros((S, nt, 3))
    for i in range(S):
        P_flat[i] = pt3(st, i, wt[i], top_abs[i])

    Pk = np.zeros((S, 2 * nt, 3))
    c_top_final = np.zeros((S, nt))
    if is_custom:
        def densify(pts, max_step=0.10):
            out = [pts[0:1]]
            for a_p, b_p in zip(pts[:-1], pts[1:]):
                n_s = max(int(math.ceil(float(np.linalg.norm(b_p - a_p)) / max_step)), 1)
                if n_s == 1:
                    out.append(b_p[None, :])
                else:
                    tt = np.linspace(0.0, 1.0, n_s + 1)[1:]
                    out.append(a_p[None, :] + tt[:, None] * (b_p - a_p)[None, :])
            return np.vstack(out)
        bdy_pts = np.vstack([densify(P_flat[:, 0]), densify(P_flat[:, -1])])
        d_bdy, _ = cKDTree(bdy_pts).query(P_flat.reshape(-1, 3))
        d_bdy = d_bdy.reshape(S, nt)
        r_edge = float(cfg["edge_round_mm"])
        u_r = np.clip((r_edge - d_bdy) / r_edge, 0.0, 1.0)
        k_roll = 0.92
        drop = r_edge * (1.0 - np.sqrt(1.0 - k_roll * u_r * u_r)) / (1.0 - math.sqrt(1.0 - k_roll))
        for i in range(S):
            bw_i = w0s[i] + ut * (w1s[i] - w0s[i])
            Pk[i, :nt] = pt3(st, i, bw_i, bd_grid[i])
            td_i = np.maximum(top_abs[i] - drop[i], np.interp(wt[i], bw_i, bd_grid[i]) + 0.65)
            c_top_final[i] = td_i
            Pk[i, nt:] = pt3(st, i, wt[i], td_i)[::-1]
    else:
        tip_end_pts = np.array([pt3(st, 0, wt0[0], top_abs[0, nt // 2]), pt3(st, S - 1, wt0[-1], top_abs[-1, nt // 2])])
        for i in range(S):
            bw_i = w0s[i] + ut * (w1s[i] - w0s[i])
            Pk[i, :nt] = pt3(st, i, bw_i, bd_grid[i])
            d_tip = np.minimum(np.linalg.norm(P_flat[i] - tip_end_pts[0], axis=1), np.linalg.norm(P_flat[i] - tip_end_pts[1], axis=1))
            u_n = np.clip((3.0 - d_tip) / 3.0, 0.0, 1.0)
            drop_n = 3.0 * (1.0 - np.sqrt(1.0 - 0.92 * u_n * u_n)) / (1.0 - math.sqrt(1.0 - 0.92))
            td_i = np.maximum(top_abs[i] - drop_n, np.interp(wt[i], bw_i, bd_grid[i]) + 1.00)
            c_top_final[i] = td_i
            Pk[i, nt:] = pt3(st, i, wt[i], td_i)[::-1]

    cushion_raw = None if is_1piece else to_manifold(tube_mesh(Pk, close_apex=True))
    st.update(w0s=w0s, w1s=w1s, split_abs=split_abs, wt=wt, c_top=c_top_final)

    # Combine SG08 + riser + flush OEM magnet hole plugs + custom magnet pockets
    sgm = _get_cached_sg8_manifold(sg8)
    rim = None if is_1piece else to_manifold(riser_tm)
    del riser_tm
    tol = float(cfg.get("fit_tolerance_mm", 0.0))
    eff_mag_d = max(3.0, float(cfg["magnet_d"]) + tol)
    eff_tpu_neck_c = max(0.05, float(cfg["tpu_neck_clearance"]) + 0.5 * tol)
    eff_tpu_head_c = max(0.10, float(cfg["tpu_head_clearance"]) + 0.5 * tol)
    flat_face = bool(cfg.get("flat_print_face", False))
    sg8_y_max = float(sg8.bounds[1, 1])
    plug_r = max(3.60, eff_mag_d / 2.0 + 0.6)
    plugs, pockets = [], []
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
        mface = mc + ma * (m["t"] / 2.0)
        plug = mf.Manifold.cylinder(1.15, plug_r, plug_r, 64).translate([0, 0, -(1.15 + cfg["magnet_plug_recess"])])
        plugs.append(orient(plug, mface, ma))
        cyl = mf.Manifold.cylinder(cfg["magnet_depth"] + 2.5, eff_mag_d / 2.0, eff_mag_d / 2.0, 64).translate(
            [0, 0, -cfg["magnet_depth"]]
        )
        pockets.append(orient(cyl, mface, ma))
    pockets_u = mf.Manifold.batch_boolean(pockets, mf.OpType.Add)

    # ---- SINGLE-PIECE CUSTOM TPU GASKET MODE (one unbroken watertight print!) ----
    if is_1piece:
        if progress_cb:
            progress_cb("Building single-piece custom TPU gasket (seamless SG08 -> face roll)...", 52)
        Pf = np.zeros((S, 2 * nt, 3))
        for i in range(S):
            bw_f = w0[i] + ut * (w1[i] - w0[i])
            bd_f = np.interp(ut, u, rb[i])
            Pf[i, :nt] = pt3(st, i, bw_f, bd_f)
            Pf[i, nt:] = Pk[i, nt:]
        base_parts_1 = [sgm, to_manifold(tube_mesh(Pf, close_apex=True))] + plugs
        del Pf, Pk
        if cfg.get("enable_nose_flaps", False):
            if progress_cb:
                progress_cb("Adding custom-contoured flexible TPU nose light-blocker flaps...", 58)
            for flap_tm in build_integrated_nose_flaps(cfg, st, wt, bt, top_abs, face_scene):
                base_parts_1.append(to_manifold(flap_tm))
        if face_scene is not None:
            face_scene.close()
            face_scene = None
        one_base = fill_voids(mf.Manifold.batch_boolean(base_parts_1, mf.OpType.Add))
        del base_parts_1, plugs
        gc.collect()
        needs_mag_tm = bool(cfg["enable_wire_routing"] or cfg["enable_led_cradles"])
        one_mag_tm = to_trimesh_clean(one_base - pockets_u, simplify_eps=0.0) if needs_mag_tm else None

        adds_1 = [one_base]
        cuts_1 = [pockets_u]
        if cfg["enable_wire_routing"]:
            if progress_cb:
                progress_cb("Carving rear-brow wire routing channels & chutes...", 64)
            tr_c, _ = build_wire_routing_channels(one_mag_tm, sgm, cfg, is_spacer=False)
            cuts_1.append(tr_c)
        if cfg["enable_led_cradles"]:
            if progress_cb:
                progress_cb("Adding locked Flex Wing v0.5 LED cradles (open-top lay-in)...", 74)
            w_add, w_cut = build_locked_led_cradles(one_mag_tm, cfg)
            adds_1.append(w_add)
            cuts_1.append(w_cut)
        if has_brow_mount:
            if progress_cb:
                progress_cb("Adding top-brow mount saddle & M2 fastener bores...", 82)
            sad_1, ins_1 = build_brow_pod_saddle(cfg, cfg["insert_hole_d_fdm"], is_spacer=False, is_fdm=True)
            adds_1.append(sad_1)
            cuts_1.append(ins_1)
            # Keep the top-brow seating plane strictly flush at Y <= 54.50 mm across the full brow mount footprint
            # (70 mm span for Steam Aero Pod v0.5; 52 mm span for Tundra Tracker Brow Mount)
            if cfg.get("enable_pod_mount", False):
                pod_roof_trim = mf.Manifold.cube([72.0, 12.0, 46.0], center=False).translate([-36.0, float(cfg["mount_y_top"]), 5.0])
                cuts_1.append(pod_roof_trim)
            if cfg.get("enable_tundra_mount", False):
                tun_roof_trim = mf.Manifold.cube([54.0, 12.0, 54.0], center=False).translate([-27.0, float(cfg["mount_y_top"]), 7.0])
                cuts_1.append(tun_roof_trim)

        if cfg.get("enable_amvr_clearance", False):
            amvr_cut = _build_amvr_clearance_cut(core_dir, float(cfg.get("ipd_mm", 64.0)), clearance_mm=0.65) - sgm
            cuts_1.append(amvr_cut)

        brow_text_applied = None
        bt_str = (cfg.get("brow_text") or "").strip()
        if bt_str and not has_brow_mount:
            inlay_m = build_brow_text_inlay(st, w1, wt[:, -1], b, c_top_final, bt_str)
            if inlay_m is not None:
                cuts_1.append(inlay_m)
                brow_text_applied = bt_str

        if progress_cb:
            progress_cb("Exporting single-piece custom TPU gasket STL...", 92)
        if len(adds_1) == 1 and len(cuts_1) == 1:
            one_final = adds_1[0] - cuts_1[0]
        else:
            one_final = mf.Manifold.batch_boolean(adds_1, mf.OpType.Add) - mf.Manifold.batch_boolean(cuts_1, mf.OpType.Add)
        del adds_1, cuts_1, one_base, one_mag_tm, pockets_u
        gc.collect()
        if flat_face:
            one_final = apply_flat_print_face(one_final, has_brow_mount=has_brow_mount, is_cushion=False, sg8_y_max=sg8_y_max, mount_y_top=float(cfg["mount_y_top"]))
        parts_1 = dict(
            gasket_1piece_tpu=export_verified_stl(one_final, out_dir / "gasket_1piece_tpu.stl", "gasket_1piece_tpu")
        )
        del one_final
        gc.collect()
        total_depth = top_on_s - b_on_s
        td_mid = total_depth[:, nw // 2]
        m_brow_phi = (phis_deg >= 60.0) & (phis_deg <= 120.0)
        m_cheek_phi = ((phis_deg >= -45.0) & (phis_deg <= -10.0)) | ((phis_deg >= 190.0) & (phis_deg <= 225.0))
        brow_d = float(np.median(td_mid[m_brow_phi])) if m_brow_phi.any() else float(td_mid.mean())
        cheek_d = float(np.median(td_mid[m_cheek_phi])) if m_cheek_phi.any() else float(td_mid.mean())
        return dict(
            mode="custom_1piece_tpu",
            parts=parts_1,
            pegs=[],
            hollowing=None,
            mold=None,
            brow_text_applied=brow_text_applied,
            metrics=dict(
                stations=S,
                ray_miss_pct=round(ray_miss_pct, 2),
                total_depth_mm=[round(float(td_mid.min()), 2), round(float(td_mid.max()), 2)],
                total_depth_mean_mm=round(float(td_mid.mean()), 2),
                brow_depth_mm=round(brow_d, 2),
                cheek_depth_mm=round(cheek_d, 2),
                brow_cheek_diff_mm=round(brow_d - cheek_d, 2),
                hair_coverage_pct=hair_stats.get("hair_coverage_pct", 0.0),
                bilateral_hair_pct=hair_stats.get("bilateral_hair_pct", 0.0),
                core_hair_pct=hair_stats.get("core_hair_pct", 0.0),
                hair_warning=bool(hair_stats.get("hair_warning", False)),
            ),
        )

    carrier_base = fill_voids(mf.Manifold.batch_boolean([sgm, rim] + plugs, mf.OpType.Add))
    carrier_mag = carrier_base - pockets_u
    car_base_tm = to_trimesh_clean(carrier_mag, simplify_eps=0.0)

    # Optional wire routing channels (independent toggle!)
    trench_cut = None
    trench_pts_all = None
    trench_tree = None
    if cfg["enable_wire_routing"]:
        if progress_cb:
            progress_cb("Carving rear-brow wire routing channels & chutes...", 48)
        trench_cut, trench_pts_all = build_wire_routing_channels(car_base_tm, sgm, cfg, is_spacer=False)
        trench_tree = cKDTree(trench_pts_all)

    # Optional mushroom pegs (pegged vs velcro_pegless)
    pegs, sockets_sil, sockets_tpu, peg_info = [], [], [], []
    mag_centers = np.array([m["center"] for m in mags.values()])
    if cfg["peg_mode"] == "pegged":
        if progress_cb:
            progress_cb(f"Placing {cfg['peg_count']} mirror-symmetric blind mushroom pegs...", 56)
        j_mid = nw // 2
        wt_mid = 0.5 * (w0s + w1s)
        P_mid = np.array([pt3(st, i, wt_mid[i], split_abs[i, j_mid]) for i in range(S)])
        s_arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P_mid, axis=0), axis=1))])
        n_pairs = cfg["peg_count"] // 2
        margin = 7.5
        s_center = float(s_arc[int(np.argmin(np.abs(phis_deg - 90.0)))])
        half_step = (s_center - margin) / max(n_pairs - 0.5, 1.0)
        pair_targets = np.linspace(margin, s_center - 0.5 * half_step, n_pairs)

        def eval_peg_site(i, nd, nl, hd, hl, snd, shd, mcw):
            pos = P_mid[i]
            if float(np.min(np.linalg.norm(mag_centers - pos[None, :], axis=1))) < cfg["peg_min_mag_dist"]:
                return None
            if peg_info and min(np.linalg.norm(np.array(p["pos"]) - pos) for p in peg_info) < 11.0:
                return None
            if float(split_h[i, j_mid]) < 1.9:
                return None
            d_tr = 99.0
            if trench_tree is not None:
                d_tr_v, _ = trench_tree.query(pos)
                d_tr = float(d_tr_v)
                if d_tr < cfg["peg_min_trench_dist"]:
                    return None
                if abs(pos[0]) < 19.5 and pos[1] > 46.5:
                    return None
            if has_brow_mount and abs(pos[0]) < 12.0 and pos[1] > 46.0:
                return None
            wl = ws_grid[i]
            j0, j1 = max(j_mid - 4, 0), min(j_mid + 4, nw - 1)
            pa = pt3(st, i, np.array([wl[j0], wl[j1]]), np.array([split_abs[i, j0], split_abs[i, j1]]))
            pb0, pb1 = P_mid[max(i - 2, 0)], P_mid[min(i + 2, S - 1)]
            nrm = np.cross(pa[1] - pa[0], pb1 - pb0)
            nrm /= max(np.linalg.norm(nrm), 1e-6)
            dir3 = lift(float(st["phi"][i]), st["d"][i][None])[0] - lift(float(st["phi"][i]), np.zeros((1, 2)))[0]
            if float(nrm @ dir3) < 0:
                nrm = -nrm
            prof = peg_profile(nd / 2.0, nl, hd / 2.0, hl, tip_chamfer=cfg["peg_tip_chamfer"], embed=0.9)
            sprof = peg_profile(snd / 2.0, nl, shd / 2.0, hl + 0.25, tip_chamfer=cfg["peg_tip_chamfer"], embed=1.0)
            sprof_tpu = peg_profile(
                (nd + eff_tpu_neck_c) / 2.0, nl,
                (hd + eff_tpu_head_c) / 2.0, hl + 0.30,
                tip_chamfer=cfg["peg_tip_chamfer"], embed=1.0,
            )
            sock = orient(revolve_profile(sprof), pos - nrm * 0.02, nrm)
            sock_tpu = orient(revolve_profile(sprof_tpu), pos - nrm * 0.02, nrm)
            htop = nl + hl + 0.30
            rr = (hd + eff_tpu_head_c) / 2.0 + mcw
            guard = orient(revolve_profile([(0, 1.0), (rr, 1.0), (rr, htop + mcw), (0, htop + mcw)]), pos, nrm)
            if (guard - cushion_raw).volume() > 0.25:
                return None
            if (cushion_raw - sock).genus() != 0 or (cushion_raw - sock_tpu).genus() != 0:
                return None
            peg = orient(revolve_profile(prof), pos, nrm)
            if trench_cut is not None and (peg ^ trench_cut).volume() > 0.01:
                return None
            return (i, pos, nrm, peg, sock, sock_tpu, d_tr)

        specs_to_try = [
            (cfg["peg_preset"], cfg["peg_neck_d"], cfg["peg_neck_len"], cfg["peg_head_d"], cfg["peg_head_len"],
             cfg["peg_socket_neck_d"], cfg["peg_socket_head_d"], cfg["peg_min_cush_wall"]),
            ("std_min", 3.20, 1.60, 4.60, 1.80, 3.00, 4.60, max(cfg["peg_min_cush_wall"] - 0.25, 1.25)),
        ]
        for tgt in pair_targets:
            placed = False
            for spec_name, nd, nl, hd, hl, snd, shd, mcw in specs_to_try:
                if placed:
                    break
                for off in sorted(np.arange(-20.0, 20.1, 0.6), key=abs):
                    sa = float(np.clip(tgt + off, 4.5, s_center - 8.0))
                    iL = min(max(int(np.searchsorted(s_arc, sa)), 2), S - 3)
                    if float(phis_deg[iL]) >= 83.0:
                        continue
                    iR = S - 1 - iL
                    if np.linalg.norm(P_mid[iL] - P_mid[iR]) < 15.0:
                        continue
                    resL = eval_peg_site(iL, nd, nl, hd, hl, snd, shd, mcw)
                    if resL is None:
                        continue
                    resR = eval_peg_site(iR, nd, nl, hd, hl, snd, shd, mcw)
                    if resR is None:
                        continue
                    for res in (resL, resR):
                        idx_s, pos, nrm, peg, sock, sock_tpu, d_tr = res
                        pegs.append(peg); sockets_sil.append(sock); sockets_tpu.append(sock_tpu)
                        peg_info.append(dict(
                            kind=spec_name, phi_deg=round(float(phis_deg[idx_s]), 2),
                            pos=np.round(pos, 3).tolist(), normal=np.round(nrm, 4).tolist(),
                            neck_d=float(nd), neck_len=float(nl), head_d=float(hd), head_len=float(hl),
                            tip_chamfer=float(cfg["peg_tip_chamfer"]),
                            socket_neck_d=float(snd), socket_head_d=float(shd),
                            cushion_thk_mm=round(float(cushion_thk[idx_s, j_mid]), 2),
                            min_mag_dist_mm=round(float(np.min(np.linalg.norm(mag_centers - pos[None, :], axis=1))), 2),
                            min_trench_dist_mm=round(d_tr, 2),
                        ))
                    placed = True
                    break

        if peg_info:
            order = np.argsort([p["phi_deg"] for p in peg_info])
            pegs = [pegs[k_] for k_ in order]
            sockets_sil = [sockets_sil[k_] for k_ in order]
            sockets_tpu = [sockets_tpu[k_] for k_ in order]
            peg_info = [peg_info[k_] for k_ in order]

    # Export cushions (silicone & foaming TPU)
    parts_out = {}
    amvr_cut_2p = None
    if cfg.get("enable_amvr_clearance", False):
        amvr_cut_2p = _build_amvr_clearance_cut(core_dir, float(cfg.get("ipd_mm", 64.0)), clearance_mm=0.65) - sgm
    if sockets_sil:
        cus_sil_m = cushion_raw - mf.Manifold.batch_boolean(sockets_sil, mf.OpType.Add)
        cus_tpu_m = cushion_raw - mf.Manifold.batch_boolean(sockets_tpu, mf.OpType.Add)
    else:
        cus_sil_m = cushion_raw
        cus_tpu_m = cushion_raw
    if amvr_cut_2p is not None:
        cus_sil_m = cus_sil_m - amvr_cut_2p
        cus_tpu_m = cus_tpu_m - amvr_cut_2p
    if flat_face:
        cus_sil_m = apply_flat_print_face(cus_sil_m, has_brow_mount=False, is_cushion=True)
        cus_tpu_m = apply_flat_print_face(cus_tpu_m, has_brow_mount=False, is_cushion=True)

    parts_out["cushion_silicone"] = export_verified_stl(cus_sil_m, out_dir / "cushion_silicone.stl", "cushion_silicone")
    parts_out["cushion_tpu"] = export_verified_stl(cus_tpu_m, out_dir / "cushion_tpu.stl", "cushion_tpu")
    cus_sil_tm = trimesh.load(str(out_dir / "cushion_silicone.stl"), process=True)

    # Optional 1-piece magnetic fit-check ring (custom_face mode)
    if is_custom and cfg.get("build_fit_check_ring", False):
        if progress_cb:
            progress_cb("Building 1-piece magnetic fit-check ring...", 64)
        Pf = np.zeros((S, 2 * nt, 3))
        for i in range(S):
            bw_f = w0[i] + ut * (w1[i] - w0[i])
            bd_f = np.interp(ut, u, rb[i])
            Pf[i, :nt] = pt3(st, i, bw_f, bd_f)
            Pf[i, nt:] = Pk[i, nt:]
        fit_ring = fill_voids(mf.Manifold.batch_boolean([sgm, to_manifold(tube_mesh(Pf, close_apex=True))] + plugs, mf.OpType.Add)) - pockets_u
        if flat_face:
            fit_ring = apply_flat_print_face(fit_ring, has_brow_mount=False, is_cushion=False, sg8_y_max=sg8_y_max, mount_y_top=float(cfg["mount_y_top"]))
        parts_out["fit_check_ring"] = export_verified_stl(fit_ring, out_dir / "fit_check_ring.stl", "fit_check_ring")

    # Assemble carrier additions & cuts
    adds = [carrier_base] + pegs
    cuts = [pockets_u]
    if amvr_cut_2p is not None:
        cuts.append(amvr_cut_2p)
    if trench_cut is not None:
        cuts.append(trench_cut)

    if cfg["enable_led_cradles"]:
        if progress_cb:
            progress_cb("Adding locked Flex Wing v0.5 LED cradles (open-top lay-in)...", 70)
        wings_add, wings_cut = build_locked_led_cradles(car_base_tm, cfg)
        adds.append(wings_add)
        cuts.append(wings_cut)

    # Optional debossed brow text (applied when brow_text is set and brow saddle doesn't occupy the top brow!)
    brow_text_applied = None
    bt_str = (cfg.get("brow_text") or "").strip()
    if bt_str and not has_brow_mount:
        inlay_m = build_brow_text_inlay(st, w1, w1s, b, split_abs, bt_str)
        if inlay_m is not None:
            cuts.append(inlay_m)
            brow_text_applied = bt_str

    common_add = mf.Manifold.batch_boolean(adds, mf.OpType.Add)
    common_cut = mf.Manifold.batch_boolean(cuts, mf.OpType.Add)
    pt = cfg["print_target"]
    hollow_summary = None

    if pt in ("fdm", "both"):
        if progress_cb:
            progress_cb("Exporting Home-FDM carrier STL...", 78)
        if has_brow_mount:
            sad_f, ins_f = build_brow_pod_saddle(cfg, cfg["insert_hole_d_fdm"], is_spacer=False, is_fdm=True)
            car_fdm = (common_add + sad_f) - ins_f - common_cut
        else:
            car_fdm = common_add - common_cut
        if flat_face:
            car_fdm = apply_flat_print_face(car_fdm, has_brow_mount=has_brow_mount, is_cushion=False, sg8_y_max=sg8_y_max, mount_y_top=float(cfg["mount_y_top"]))
        parts_out["carrier_fdm"] = export_verified_stl(car_fdm, out_dir / "carrier_fdm.stl", "carrier_fdm")

    if pt in ("mjf", "both"):
        if progress_cb:
            progress_cb(f"Hollowing MJF PA12 carrier ({cfg['mjf_hollow_wall_mm']:.1f} mm walls + hidden drains)...", 84)
        if has_brow_mount:
            sad_m, ins_m = build_brow_pod_saddle(cfg, cfg["insert_hole_d_pa12"], is_spacer=False, is_fdm=False)
            car_mjf_solid = (common_add + sad_m) - ins_m - common_cut
        else:
            car_mjf_solid = common_add - common_cut
        if flat_face:
            car_mjf_solid = apply_flat_print_face(car_mjf_solid, has_brow_mount=has_brow_mount, is_cushion=False, sg8_y_max=sg8_y_max, mount_y_top=float(cfg["mount_y_top"]))
        peg_pts = np.array([p["pos"] for p in peg_info], float) if peg_info else np.zeros((0, 3))
        car_mjf_hol, cav_list, drain_log = hollow_box_beam_sdf(car_mjf_solid, peg_pts, mag_centers, trench_pts_all, cfg)
        hollow_summary = dict(
            wall_mm=cfg["mjf_hollow_wall_mm"],
            saved_cm3=round((car_mjf_solid.volume() - car_mjf_hol.volume()) / 1000.0, 2),
            cavities=cav_list,
            drains=drain_log,
        )
        parts_out["carrier_mjf"] = export_verified_stl(car_mjf_hol, out_dir / "carrier_mjf_pa12.stl", "carrier_mjf_pa12")

    mold_summary = None
    if cfg.get("build_mold", False):
        if progress_cb:
            progress_cb("Building print-ready 2-part ASA silicone casting mold...", 92)
        mold_summary = build_two_part_mold(st, cus_sil_m, cus_sil_tm, peg_info, out_dir)
        parts_out["mold_halfA"] = mold_summary["halfA"]
        parts_out["mold_halfB"] = mold_summary["halfB"]

    td_mid_2 = (top_on_s - b_on_s)[:, nw // 2]
    m_brow_phi_2 = (phis_deg >= 60.0) & (phis_deg <= 120.0)
    m_cheek_phi_2 = ((phis_deg >= -45.0) & (phis_deg <= -10.0)) | ((phis_deg >= 190.0) & (phis_deg <= 225.0))
    brow_d_2 = float(np.median(td_mid_2[m_brow_phi_2])) if m_brow_phi_2.any() else float(td_mid_2.mean())
    cheek_d_2 = float(np.median(td_mid_2[m_cheek_phi_2])) if m_cheek_phi_2.any() else float(td_mid_2.mean())
    return dict(
        mode=cfg["mode"],
        parts=parts_out,
        pegs=peg_info,
        hollowing=hollow_summary,
        mold=mold_summary,
        brow_text_applied=brow_text_applied,
        metrics=dict(
            stations=S,
            ray_miss_pct=round(ray_miss_pct, 2),
            carrier_h_mm=[round(float(split_h[:, nw // 2].min()), 2), round(float(split_h[:, nw // 2].max()), 2)],
            cushion_thk_mm=[round(float(cushion_thk[:, nw // 2].min()), 2), round(float(cushion_thk[:, nw // 2].max()), 2)],
            cushion_thk_mean_mm=round(float(cushion_thk[:, nw // 2].mean()), 2),
            brow_depth_mm=round(brow_d_2, 2),
            cheek_depth_mm=round(cheek_d_2, 2),
            brow_cheek_diff_mm=round(brow_d_2 - cheek_d_2, 2),
            hair_coverage_pct=hair_stats.get("hair_coverage_pct", 0.0),
            bilateral_hair_pct=hair_stats.get("bilateral_hair_pct", 0.0),
            core_hair_pct=hair_stats.get("core_hair_pct", 0.0),
            hair_warning=bool(hair_stats.get("hair_warning", False)),
            cushion_sil_genus=int(cus_sil_m.genus()),
            cushion_tpu_genus=int(cus_tpu_m.genus()),
        ),
    )


def _get_cached_valve_base(valve_cad_override: str | Path | None = None):
    vc = resolve_valve_cad(valve_cad_override)
    key = str(vc["head_strap"])
    with _SG08_CACHE_LOCK:
        hit = _VALVE_MESH_CACHE.get(key)
    if hit is not None:
        return vc, hit[0], hit[1], hit[2]
    sg8 = trimesh.load(str(vc["head_strap"] / "SOFT_GOODS__08.stl"), process=True)
    sg7_raw = trimesh.load(str(vc["head_strap"] / "SOFT_GOODS__07.stl"), process=True)
    sg7 = max(sg7_raw.split(only_watertight=False), key=lambda m: len(m.faces))
    mags = json.load(open(vc["magnets_json"]))
    with _SG08_CACHE_LOCK:
        _VALVE_MESH_CACHE[key] = (sg8, sg7, mags)
    return vc, sg8, sg7, mags


def build_fast_cushion_preview_stl(
    config: dict,
    face_mesh_path: str | Path,
    transform_4x4: np.ndarray | list | None = None,
    valve_cad_override: str | Path | None = None,
) -> tuple[bytes, dict]:
    """Ultra-fast (~60-180 ms) live 3D preview STL of the custom cushion + SG08 base.

    Uses cached preview-resolution SG08 stations (phi_step=0.85°, nt=33) and cached face
    raycasts so dragging Surface Smoothing, Symmetry Blend, Squeeze, Temple Snugness,
    Edge Roll, or Flare updates the 3D viewport near-instantly without slow manifold booleans.
    """
    t0 = time.perf_counter()
    cfg = normalize_config(config)
    prev_cfg = copy.deepcopy(cfg)
    prev_cfg["phi_step_body"] = 0.85
    prev_cfg["phi_step_tip"] = 0.35
    prev_cfg["tip_cosine_pts"] = 8
    prev_cfg["n_w"] = 21

    vc, sg8, sg7, _ = _get_cached_valve_base(valve_cad_override)
    st = sample_sg08_stations(prev_cfg, sg8, sg7, extract_sg07_contour=False)
    S = len(st["phi"])
    nw = prev_cfg["n_w"]
    u = st["u"]
    w0, w1, b, k, dist_tip = st["w0"], st["w1"], st["b"], st["k"], st["dist_tip"]

    nt = 33
    s_u = np.linspace(0.0, 1.0, nt)
    ut = 0.25 * s_u + 0.75 * (0.5 * (1.0 - np.cos(np.pi * s_u)))
    w0s, w1s, wt0, wt1, wt, bt = _compute_custom_w_rails(prev_cfg, st, ut)

    # Cache Open3D face raycasting scene + raw raycast keyed by face file, transform, and flares
    fp = Path(face_mesh_path).resolve()
    mtime = fp.stat().st_mtime if fp.exists() else 0.0
    T_key = tuple(np.round(np.asarray(transform_4x4, float).ravel(), 4).tolist()) if transform_4x4 is not None else None
    scene_key = (str(fp), round(mtime, 3), T_key)
    ray_key = (round(float(cfg["flare_in_mm"]), 3), round(float(cfg["flare_out_mm"]), 3), round(float(cfg["contact_window_mm"]), 2))

    with _PREVIEW_FACE_LOCK:
        entry = _PREVIEW_FACE_CACHE.get(scene_key)

    if entry is None:
        fc = read_mesh(fp)
        if transform_4x4 is not None:
            fc.transform(np.asarray(transform_4x4, dtype=np.float64))
        face_scene = RaycastingScene.from_mesh(fc)
        entry = {"scene": face_scene, "tri_colors": _face_tri_colors(fc), "rays": {}}
        with _PREVIEW_FACE_LOCK:
            if len(_PREVIEW_FACE_CACHE) >= 4:
                _PREVIEW_FACE_CACHE.pop(next(iter(_PREVIEW_FACE_CACHE)))
            _PREVIEW_FACE_CACHE[scene_key] = entry

    cached_ray = entry["rays"].get(ray_key)
    ray_cached = cached_ray is not None
    if cached_ray is None:
        tri_cols = entry.get("tri_colors")
        if tri_cols is not None:
            t_raw, hit_rgb = cast_face(entry["scene"], st, wt, bt, tri_colors=tri_cols)
        else:
            t_raw, hit_rgb = cast_face(entry["scene"], st, wt, bt), None
        tmin = np.nanmin(np.where(np.isfinite(t_raw), t_raw, np.inf), axis=1)
        tmin = ndimage.minimum_filter1d(
            np.where(np.isfinite(tmin), tmin, float(np.nanmedian(tmin)) if np.isfinite(tmin).any() else 18.0), 7
        )
        t_inp = inpaint_2d(np.minimum(t_raw, (tmin + cfg["contact_window_mm"])[:, None]))
        if len(entry["rays"]) >= 8:
            entry["rays"].pop(next(iter(entry["rays"])))
        entry["rays"][ray_key] = (t_inp, hit_rgb)
    else:
        t_inp, hit_rgb = cached_ray

    hair_stats = {}
    top_abs = _compute_custom_top_surface(prev_cfg, st, ut, wt, bt, t_inp, hit_rgb=hit_rgb, hair_stats=hair_stats)

    # Embedded bottom surface inside SG08
    thk = np.maximum(b - k, 0.35)
    edge_mask = np.minimum(np.arange(nw), nw - 1 - np.arange(nw)) < 2
    tip_mask = dist_tip < 1.8
    max_emb = np.where(tip_mask[:, None] | edge_mask[None, :], 0.22, 0.34)
    rb = b - np.minimum(max_emb, 0.48 * thk)
    U_lim = ndimage.minimum_filter(b - 0.10, size=(3, 3), mode="nearest")
    L_lim = ndimage.maximum_filter(k + 0.16, size=(3, 3), mode="nearest")
    rb = np.where(L_lim < U_lim, np.clip(rb, L_lim, U_lim), rb)
    rb = np.maximum(rb, b - 0.34)

    # Fast 3D edge-roll (uses station boundary vertices directly - ~3 ms!)
    P_flat = np.zeros((S, nt, 3))
    for i in range(S):
        P_flat[i] = pt3(st, i, wt[i], top_abs[i])
    bdy_pts = np.vstack([P_flat[:, 0], P_flat[:, -1]])
    d_bdy, _ = cKDTree(bdy_pts).query(P_flat.reshape(-1, 3))
    d_bdy = d_bdy.reshape(S, nt)
    r_edge = float(cfg["edge_round_mm"])
    u_r = np.clip((r_edge - d_bdy) / r_edge, 0.0, 1.0)
    k_roll = 0.92
    drop = r_edge * (1.0 - np.sqrt(1.0 - k_roll * u_r * u_r)) / (1.0 - math.sqrt(1.0 - k_roll))

    Pf = np.zeros((S, 2 * nt, 3))
    for i in range(S):
        bw_f = w0[i] + ut * (w1[i] - w0[i])
        bd_f = np.interp(ut, u, rb[i])
        Pf[i, :nt] = pt3(st, i, bw_f, bd_f)
        td_i = np.maximum(top_abs[i] - drop[i], bd_f + 2.2)
        Pf[i, nt:] = pt3(st, i, wt[i], td_i)[::-1]

    tm_tube = tube_mesh(Pf, close_apex=True)
    if prev_cfg.get("enable_nose_flaps", False) and prev_cfg.get("mode") == "custom_1piece_tpu":
        flaps = build_integrated_nose_flaps(prev_cfg, st, wt, bt, top_abs, entry["scene"])
        tm_tube = trimesh.util.concatenate([tm_tube] + flaps)
    buf = io.BytesIO()
    tm_tube.export(buf, file_type="stl")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return buf.getvalue(), dict(
        elapsed_ms=round(dt_ms, 1),
        tris=int(len(tm_tube.faces)),
        ray_cached=ray_cached,
        hair_coverage_pct=hair_stats.get("hair_coverage_pct", 0.0),
        bilateral_hair_pct=hair_stats.get("bilateral_hair_pct", 0.0),
        core_hair_pct=hair_stats.get("core_hair_pct", 0.0),
        hair_warning=bool(hair_stats.get("hair_warning", False)),
    )


# --------------------------------------------------------------------------- Public Entry Point
def generate_interface(config: dict, out_dir: str | Path,
                       placed_face_mesh: str | Path | None = None,
                       valve_cad_override: str | Path | None = None,
                       progress_cb: Callable[[str, int], None] | None = None) -> dict:
    """Run the unified parametric CAD engine and write all generated STLs + build_manifest.json."""
    cfg = normalize_config(config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb("Loading Valve Steam Frame reference geometry...", 5)

    vc, sg8, sg7, mags = _get_cached_valve_base(valve_cad_override)

    if cfg["mode"] == "stock_spacer":
        res = _build_stock_spacer(cfg, out, sg8, sg7, mags, progress_cb)
    else:
        res = _build_two_piece(cfg, out, sg8, sg7, mags, Path(placed_face_mesh) if placed_face_mesh else None, vc["core"], progress_cb)

    manifest = dict(
        config=cfg,
        placed_face_mesh=str(placed_face_mesh) if placed_face_mesh else None,
        valve_cad_full_detected=vc["full_cad_dir"] is not None,
        **res,
    )
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    with open(out / "build_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    if progress_cb:
        progress_cb("CAD geometry generation complete!", 100)
    return manifest
