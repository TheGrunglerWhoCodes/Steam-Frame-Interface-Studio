"""Hybrid Multi-View Webcam 3D Face Reconstruction Engine (100% Local / Pyodide-Compatible).

Reconstructs a metric-scaled (millimeter) 3D upper/mid-face mesh suitable for
Steam Frame custom facial interfaces from:
  1. A small curated webcam HFOV/distortion prior table (starting guess only),
  2. An ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm) pressed flat against the forehead
     (plus optional 2-second multi-angle card tilt for exact focal length & k1),
  3. 5-9 guided multi-pose webcam keyframes (Front, +/-22 deg, +/-38 deg, +/-50 deg
     profile, up/down pitch) with MediaPipe 2D landmarks & outer profile silhouettes.

Runs identically in native Python (Flask backend) and browser Pyodide WASM
using only `numpy`, `scipy`, and the Apache-2.0 Google GNM v4 PCA basis.
"""
from __future__ import annotations

import base64
import gc
import io
import json
import math
import re
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import GEN_ROOT
from .face_fusion import estimate_optimal_headset_pitch
from .mesh_ops import IS_PYODIDE, SimpleMesh, decimate_preview_mesh, taubin_smooth, write_ply

# ISO/IEC 7810 ID-1 standard card dimensions (credit, debit, gift, transit, library, ID cards)
CARD_WIDTH_MM = 85.60
CARD_HEIGHT_MM = 53.98
CARD_THICKNESS_MM = 0.76
CARD_CORNERS_3D = np.array(
    [
        [-0.5 * CARD_WIDTH_MM, +0.5 * CARD_HEIGHT_MM, 0.0],  # Top-Left
        [+0.5 * CARD_WIDTH_MM, +0.5 * CARD_HEIGHT_MM, 0.0],  # Top-Right
        [+0.5 * CARD_WIDTH_MM, -0.5 * CARD_HEIGHT_MM, 0.0],  # Bottom-Right
        [-0.5 * CARD_WIDTH_MM, -0.5 * CARD_HEIGHT_MM, 0.0],  # Bottom-Left
    ],
    dtype=np.float64,
)

# Curated starting priors for recognizable webcams (starting guess ONLY - refined by solver!)
# Each entry: (regex_pattern, friendly_name, nominal_hfov_deg_16x9, nominal_k1, prior_weight)
WEBCAM_FOV_PRIORS: list[tuple[str, str, float, float, float]] = [
    (r"elgato.*facecam.*pro", "Elgato Facecam Pro", 82.0, -0.04, 0.35),
    (r"elgato.*facecam", "Elgato Facecam", 74.0, -0.02, 0.35),
    (r"mx\s*brio", "Logitech MX Brio", 78.0, -0.03, 0.25),
    (r"brio\s*4k|logitech\s*brio", "Logitech Brio", 78.0, -0.04, 0.20),
    (r"streamcam", "Logitech StreamCam", 70.0, -0.02, 0.30),
    (r"c930e|c930", "Logitech C930e", 82.0, -0.05, 0.30),
    (r"c922|c920|hd\s*pro\s*webcam", "Logitech C920/C922", 70.4, -0.03, 0.40),
    (r"c270", "Logitech C270", 52.0, -0.02, 0.35),
    (r"c505|c525", "Logitech C505/C525", 58.0, -0.02, 0.30),
    (r"razer.*kiyo.*pro", "Razer Kiyo Pro", 80.0, -0.05, 0.20),
    (r"razer.*kiyo", "Razer Kiyo", 72.0, -0.03, 0.35),
    (r"insta360\s*link", "Insta360 Link", 69.0, -0.02, 0.35),
    (r"obsbot.*tiny", "OBSBOT Tiny", 75.0, -0.03, 0.25),
    (r"lifecam\s*studio|lifecam\s*cinema", "Microsoft LifeCam", 66.0, -0.03, 0.35),
    (r"anker.*powerconf|ankerwork", "Anker PowerConf", 78.0, -0.04, 0.25),
    (r"studio\s*display", "Apple Studio Display", 78.0, -0.02, 0.20),
    (r"continuity\s*camera", "iPhone Continuity Camera", 68.0, -0.01, 0.25),
    (r"facetime\s*hd", "Apple FaceTime HD", 74.0, -0.02, 0.15),
    (r"front\s*camera|truedepth", "Mobile Front Camera", 68.0, -0.01, 0.15),
]

# Curated MediaPipe 468 landmark subsets weighted by anatomical rigidity for VR gasket fitting
# Tier A (weight 2.4): Eye corners, nose bridge/tip, eyebrows (highest rigidity & precision)
_LM_TIER_A = [
    # Right & Left eye inner/outer corners + lids
    33, 133, 159, 145, 160, 158, 153, 144,
    362, 263, 386, 374, 385, 387, 373, 380,
    # Nose bridge centerline (glabella -> nasion -> dorsum -> tip)
    9, 8, 168, 6, 197, 195, 5, 4, 1, 2,
    # Upper/mid nasal sidewalls (pins true left/right nose-bridge width & prevents narrow-bridge prior collapse!)
    193, 188, 174, 236,
    417, 412, 399, 456,
    # Eyebrows (outer -> inner, both sides)
    70, 63, 105, 66, 107, 46, 53, 52, 65, 55,
    300, 293, 334, 296, 336, 276, 283, 282, 295, 285,
]
# Tier B (weight 1.4): Forehead, temples, cheekbones, inner-canthus nasal walls & nose alae
_LM_TIER_B = [
    # Forehead & upper brow rim
    10, 151, 109, 67, 103, 54, 21, 108, 69, 104, 68,
    338, 297, 332, 284, 251, 337, 299, 333, 298,
    # Inner-canthus & lower nasal sidewall flare
    245, 198, 131,
    465, 420, 360,
    # Temples & outer orbital rim
    127, 162, 139, 71, 156, 35, 124, 143, 111, 117, 118, 119, 120, 121, 128,
    356, 389, 368, 301, 383, 265, 353, 372, 340, 346, 347, 348, 349, 350, 357,
    # Cheekbones & mid-face
    50, 101, 123, 116, 147, 187, 205, 36, 142, 126, 209, 49, 48, 115, 220, 45, 98, 97,
    280, 330, 352, 345, 376, 411, 425, 266, 371, 355, 429, 279, 278, 344, 440, 275, 327, 326,
]
# Tier C (weight 0.65): Lower cheeks, jaw & chin front profile (gives realistic chin/jaw profile without overriding upper face)
_LM_TIER_C = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    164, 0, 17, 18, 200, 199, 175, 170, 395, 211, 431,
    61, 291,
]

_BASIS_CACHE: dict[str, dict] = {}


def resolve_basis_path(basis_model: str | None = None) -> Path:
    """Resolve requested parametric basis (`gnm` default, `flame`, `ict`, or explicit path)."""
    bm = (basis_model or "").strip().lower()
    if bm in ("flame", "flame2023"):
        flame_p = GEN_ROOT / "assets" / "webcam_scanner" / "flame_face_basis.npz"
        if flame_p.exists():
            return flame_p
    if bm in ("ict", "ict_facekit"):
        ict_p = GEN_ROOT / "assets" / "webcam_scanner" / "ict_face_basis.npz"
        if ict_p.exists():
            return ict_p
    gnm_p = GEN_ROOT / "assets" / "webcam_scanner" / "gnm_face_basis.npz"
    if gnm_p.exists():
        return gnm_p
    flame_p = GEN_ROOT / "assets" / "webcam_scanner" / "flame_face_basis.npz"
    if flame_p.exists():
        return flame_p
    return GEN_ROOT / "assets" / "webcam_scanner" / "ict_face_basis.npz"


def default_basis_path() -> Path:
    return resolve_basis_path("gnm")


def lookup_webcam_prior(device_label: str | None, img_w: int, img_h: int) -> dict:
    """Return initial HFOV/focal-length & radial-distortion prior for a browser camera label."""
    label = (device_label or "").strip()
    aspect = float(img_w) / max(float(img_h), 1.0)
    hfov_deg = 70.0
    k1 = 0.0
    weight = 0.12
    matched = "Generic Webcam (Auto-Calibrated)"

    if label:
        for pat, name, fov_16x9, k1_val, w_val in WEBCAM_FOV_PRIORS:
            if re.search(pat, label, flags=re.IGNORECASE):
                matched = name
                hfov_rad_16x9 = math.radians(fov_16x9)
                if aspect < 1.0:
                    # Portrait mobile camera: the sensor is rotated 90 deg so the longer (vertical)
                    # axis carries the nominal wide-angle FOV; horizontal FOV scales by aspect = w / h.
                    hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * hfov_rad_16x9) * aspect))
                else:
                    # Landscape webcam: adjust 16:9 nominal HFOV if stream is cropped to 4:3
                    scale_crop = min(aspect / (16.0 / 9.0), 1.0)
                    hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * hfov_rad_16x9) * scale_crop))
                k1 = k1_val
                weight = w_val
                break
        else:
            if aspect < 1.0:
                # Portrait mobile camera: horizontal FOV is the shorter axis (~44-54 deg)
                vfov_rad = math.radians(68.0)
                hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * vfov_rad) * aspect))
                matched = "Portrait Camera (Auto-Calibrated)"
    elif aspect < 1.0:
        vfov_rad = math.radians(68.0)
        hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * vfov_rad) * aspect))

    f_px = 0.5 * float(img_w) / math.tan(0.5 * math.radians(hfov_deg))
    return dict(
        device_label=label,
        matched_profile=matched,
        hfov_deg_prior=round(hfov_deg, 2),
        f_px_prior=round(f_px, 2),
        k1_prior=k1,
        prior_weight=weight,
    )


def load_ict_basis(basis_path: str | Path | None = None, n_fit_modes: int = 45) -> dict:
    """Load and cache the compact FLAME 2023 Open PCA basis + precomputed MediaPipe landmark basis."""
    p = Path(basis_path) if basis_path else default_basis_path()
    key = f"{p.resolve()}::{n_fit_modes}"
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    if not p.exists():
        raise FileNotFoundError(
            f"Webcam face basis not found at {p}. Run generator/build_flame_basis.py first."
        )

    raw = np.load(p)
    neutral_verts = raw["neutral_verts"].astype(np.float64)
    faces = raw["faces"].astype(np.int32)
    n_skin_tris = int(raw["n_skin_tris"])
    deltas_q = raw["deltas_q"]  # (K_all, V, 3) int16
    delta_scale = float(raw["delta_scale"])
    K_all = deltas_q.shape[0]
    K = min(int(n_fit_modes), K_all)

    mp_tri_idx = raw["mp_tri_idx"].astype(np.int32)
    mp_bary = raw["mp_bary"].astype(np.float64)
    pupil_L_neutral = raw["pupil_L_neutral"].astype(np.float64)
    pupil_R_neutral = raw["pupil_R_neutral"].astype(np.float64)
    pupil_L_basis = raw["pupil_L_basis"][:K].astype(np.float64)
    pupil_R_basis = raw["pupil_R_basis"][:K].astype(np.float64)
    nose_tip_vidx = int(raw["nose_tip_vidx"])
    sil_vidx = raw["sil_vidx"].astype(np.int32)

    # Deduplicated ordered fit landmark list + weights
    lm_ids: list[int] = []
    lm_wts: list[float] = []
    seen: set[int] = set()
    for grp, w in ((_LM_TIER_A, 2.4), (_LM_TIER_B, 1.4), (_LM_TIER_C, 0.65)):
        for idx in grp:
            if idx not in seen:
                seen.add(idx)
                lm_ids.append(idx)
                lm_wts.append(w)
    lm_ids_arr = np.asarray(lm_ids, dtype=np.int32)
    lm_wts_arr = np.asarray(lm_wts, dtype=np.float64)

    # Precompute barycentric landmark neutral positions (L, 3), outward normals (L, 3), & PCA basis (K, L, 3)
    tri_vidx = faces[mp_tri_idx[lm_ids_arr]]  # (L, 3)
    bary_sel = mp_bary[lm_ids_arr]  # (L, 3)
    lm_neutral = np.einsum("lj,ljk->lk", bary_sel, neutral_verts[tri_vidx])

    # Triangle outward normals at each landmark for view-dependent visibility gating
    e1 = neutral_verts[tri_vidx[:, 1]] - neutral_verts[tri_vidx[:, 0]]
    e2 = neutral_verts[tri_vidx[:, 2]] - neutral_verts[tri_vidx[:, 0]]
    lm_normals = np.cross(e1, e2)
    lm_normals /= np.maximum(np.linalg.norm(lm_normals, axis=1, keepdims=True), 1e-9)

    lm_basis = np.zeros((K, len(lm_ids_arr), 3), dtype=np.float64)
    sil_basis = np.zeros((K, len(sil_vidx), 3), dtype=np.float64)
    for k in range(K):
        dk = deltas_q[k].astype(np.float64) * delta_scale
        lm_basis[k] = np.einsum("lj,ljk->lk", bary_sel, dk[tri_vidx])
        sil_basis[k] = dk[sil_vidx]

    # Forehead contact patch vertices (center forehead directly under card: |X|<=24, Y in [54, 86], Z>85)
    fh_mask = (
        (np.abs(neutral_verts[:, 0]) <= 24.0)
        & (neutral_verts[:, 1] >= 54.0)
        & (neutral_verts[:, 1] <= 86.0)
        & (neutral_verts[:, 2] >= 80.0)
    )
    fh_vidx = np.where(fh_mask)[0].astype(np.int32)
    fh_neutral = neutral_verts[fh_vidx].mean(axis=0)
    fh_basis = np.zeros((K, 3), dtype=np.float64)
    for k in range(K):
        fh_basis[k] = (deltas_q[k, fh_vidx].astype(np.float64) * delta_scale).mean(axis=0)

    # Precompute vertex normals for neutral mesh (for silhouette visibility & vertex color blending)
    v_nrm = np.zeros_like(neutral_verts)
    skin_f = faces[:n_skin_tris]
    fn = np.cross(
        neutral_verts[skin_f[:, 1]] - neutral_verts[skin_f[:, 0]],
        neutral_verts[skin_f[:, 2]] - neutral_verts[skin_f[:, 0]],
    )
    np.add.at(v_nrm, skin_f[:, 0], fn)
    np.add.at(v_nrm, skin_f[:, 1], fn)
    np.add.at(v_nrm, skin_f[:, 2], fn)
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-9)

    data = dict(
        neutral_verts=neutral_verts,
        faces=faces,
        n_skin_tris=n_skin_tris,
        deltas_q=deltas_q[:K],
        delta_scale=delta_scale,
        K=K,
        lm_ids=lm_ids_arr,
        lm_wts=lm_wts_arr,
        lm_neutral=lm_neutral,
        lm_normals=lm_normals,
        lm_basis=lm_basis,
        pupil_L_neutral=pupil_L_neutral,
        pupil_R_neutral=pupil_R_neutral,
        pupil_L_basis=pupil_L_basis,
        pupil_R_basis=pupil_R_basis,
        nose_tip_vidx=nose_tip_vidx,
        fh_neutral=fh_neutral,
        fh_basis=fh_basis,
        sil_vidx=sil_vidx,
        sil_neutral=neutral_verts[sil_vidx],
        sil_normals=v_nrm[sil_vidx],
        sil_basis=sil_basis,
        v_normals=v_nrm,
    )
    _BASIS_CACHE[key] = data
    return data


# --------------------------------------------------------------------------- Camera Projection Helpers
def _project_points(pts_3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
                    f: float, cx: float, cy: float, k1: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points into image pixel coordinates (x-right, y-down; camera looks along +Z).

    Note: Face coordinates are (+X subject's left, +Y up, +Z forward out of nose).
    Standard OpenCV/browser image coordinates have +u right, +v down, +z into scene.
    """
    R = Rotation.from_rotvec(rvec).as_matrix()
    pc = pts_3d @ R.T + tvec[None, :]
    z = np.maximum(pc[:, 2], 1.0)
    xn = pc[:, 0] / z
    yn = pc[:, 1] / z
    if abs(k1) > 1e-7:
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2
        xn = xn * d
        yn = yn * d
    u = cx + f * xn
    v = cy + f * yn
    return np.column_stack([u, v]), pc


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 image corners deterministically as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    # Sort by y first to split top pair & bottom pair, then x within each pair
    s_y = np.argsort(p[:, 1])
    top = p[s_y[:2]]
    bot = p[s_y[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.vstack([tl, tr, br, bl])


def _homography_dlt(src_2d: np.ndarray, dst_2d: np.ndarray) -> np.ndarray:
    """Direct Linear Transform homography mapping src_2d (N,2) -> dst_2d (N,2)."""
    A = []
    for (x, y), (u, v) in zip(src_2d, dst_2d):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = Vt[-1].reshape(3, 3)
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)


def _init_planar_pose_from_homography(card_corners_px: np.ndarray, f: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Initialize 6-DoF planar card pose (rvec, tvec) from 4 image corners + camera intrinsics."""
    # Note: image +v is down while CARD_CORNERS_3D has +Y up; handle cleanly in rotation
    H = _homography_dlt(CARD_CORNERS_3D[:, :2], card_corners_px)
    K_inv = np.array([[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = K_inv @ H
    lam = 0.5 * (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if lam < 1e-9:
        return np.array([math.pi, 0.0, 0.0]), np.array([0.0, 0.0, 500.0])
    r1 = M[:, 0] / lam
    r2 = M[:, 1] / lam
    t = M[:, 2] / lam
    if t[2] < 0.0:
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, r3]))
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, 2] *= -1.0
        R = U @ Vt
    rvec = Rotation.from_matrix(R).as_rotvec()
    return rvec, t


def solve_single_card_pose(card_corners_px: np.ndarray, f: float, cx: float, cy: float,
                           k1: float = 0.0) -> dict:
    """Solve exact 3D pose of an ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm) in camera coords."""
    quad = _order_quad_tl_tr_br_bl(card_corners_px)
    r0, t0 = _init_planar_pose_from_homography(quad, f, cx, cy)
    x0 = np.concatenate([r0, t0])

    def res_fn(x):
        proj, _ = _project_points(CARD_CORNERS_3D, x[:3], x[3:6], f, cx, cy, k1)
        return (proj - quad).ravel()

    sol = least_squares(res_fn, x0, method="lm", max_nfev=80)
    rvec = sol.x[:3]
    tvec = sol.x[3:6]
    R = Rotation.from_rotvec(rvec).as_matrix()
    # Card normal in camera coordinates (oriented toward camera, i.e. n_z < 0)
    n_cam = R[:, 2]
    if n_cam[2] > 0.0:
        n_cam = -n_cam
    tilt_deg = math.degrees(math.acos(float(np.clip(-n_cam[2], -1.0, 1.0))))
    proj, _ = _project_points(CARD_CORNERS_3D, rvec, tvec, f, cx, cy, k1)
    reproj_rms = float(np.sqrt(np.mean(np.sum((proj - quad) ** 2, axis=1))))

    # Also compute pixel aspect vs expected 85.60 / 53.98 = 1.5858 (sanity diagnostic)
    w_px = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))
    h_px = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))

    return dict(
        rvec=rvec,
        tvec=tvec,
        R=R,
        normal_cam=n_cam,
        center_cam=tvec,
        card_z_mm=float(tvec[2]),
        tilt_deg=round(tilt_deg, 2),
        reproj_rms_px=round(reproj_rms, 3),
        mm_per_px=round(float(tvec[2] / f), 4),
        quad_w_px=round(float(w_px), 1),
        quad_h_px=round(float(h_px), 1),
        quad_ordered=quad,
    )


def refine_intrinsics_from_card_quads(card_quads_px: list[np.ndarray], img_w: int, img_h: int,
                                      f_prior: float, k1_prior: float = 0.0,
                                      prior_weight: float = 0.25) -> dict:
    """Optional multi-frame Zhang-style refinement of (f, k1) when >= 3 tilted card frames exist."""
    cx, cy = 0.5 * float(img_w), 0.5 * float(img_h)
    quads = [_order_quad_tl_tr_br_bl(q) for q in card_quads_px]
    n_q = len(quads)
    if n_q < 3:
        pose0 = solve_single_card_pose(quads[0], f_prior, cx, cy, k1_prior)
        return dict(
            f_px=float(f_prior),
            k1=float(k1_prior),
            refined_from_card_tilt=False,
            n_card_frames=n_q,
            mean_reproj_px=pose0["reproj_rms_px"],
        )

    # Initialize per-quad poses at f_prior
    p0_list = []
    tilts = []
    for q in quads:
        ps = solve_single_card_pose(q, f_prior, cx, cy, k1_prior)
        p0_list.append(np.concatenate([ps["rvec"], ps["tvec"]]))
        tilts.append(ps["tilt_deg"])

    # Require meaningful perspective diversity (at least one tilted card > 12 deg)
    if max(tilts) < 12.0:
        return dict(
            f_px=float(f_prior),
            k1=float(k1_prior),
            refined_from_card_tilt=False,
            n_card_frames=n_q,
            mean_reproj_px=float(np.mean([solve_single_card_pose(q, f_prior, cx, cy, k1_prior)["reproj_rms_px"] for q in quads])),
        )

    x0 = np.concatenate([[math.log(f_prior), k1_prior]] + p0_list)
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0], ub[0] = math.log(0.40 * img_w), math.log(2.40 * img_w)
    lb[1], ub[1] = -0.35, 0.15

    w_f_reg = math.sqrt(max(prior_weight, 0.05)) * 0.45
    w_k_reg = 5.0

    def res_fn(x):
        f_cur = math.exp(x[0])
        k1_cur = x[1]
        errs = []
        for i in range(n_q):
            off = 2 + 6 * i
            proj, _ = _project_points(CARD_CORNERS_3D, x[off:off + 3], x[off + 3:off + 6], f_cur, cx, cy, k1_cur)
            errs.append((proj - quads[i]).ravel())
        errs.append(np.array([w_f_reg * (x[0] - math.log(f_prior)), w_k_reg * (k1_cur - k1_prior)]))
        return np.concatenate(errs)

    sol = least_squares(res_fn, x0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=200)
    f_est = float(math.exp(sol.x[0]))
    k1_est = float(sol.x[1])
    rms_list = []
    for i in range(n_q):
        off = 2 + 6 * i
        proj, _ = _project_points(CARD_CORNERS_3D, sol.x[off:off + 3], sol.x[off + 3:off + 6], f_est, cx, cy, k1_est)
        rms_list.append(float(np.sqrt(np.mean(np.sum((proj - quads[i]) ** 2, axis=1)))))

    return dict(
        f_px=round(f_est, 2),
        k1=round(k1_est, 5),
        refined_from_card_tilt=True,
        n_card_frames=n_q,
        mean_reproj_px=round(float(np.mean(rms_list)), 3),
    )


# --------------------------------------------------------------------------- Landmark & Silhouette Helpers
def _to_pixel_landmarks(lm_raw, img_w: int, img_h: int) -> np.ndarray:
    """Accept normalized [0..1] OR pixel (u,v[,z]) landmarks and return float64 (N, 2) in pixels."""
    arr = np.asarray(lm_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Landmarks must be an (N, 2) or (N, 3) array.")
    xy = arr[:, :2].copy()
    if float(np.nanmax(np.abs(xy))) <= 2.5:
        xy[:, 0] *= float(img_w)
        xy[:, 1] *= float(img_h)
    return xy


def _extract_iris_pixels(lm_px: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (pupil_L_px, pupil_R_px) with automatic L/R proximity disambiguation (immune to mirroring!)."""
    if len(lm_px) >= 478:
        c0 = lm_px[468]
        c1 = lm_px[473]
        leye_mid = 0.5 * (lm_px[362] + lm_px[263])
        reye_mid = 0.5 * (lm_px[33] + lm_px[133])
        if np.linalg.norm(c0 - leye_mid) + np.linalg.norm(c1 - reye_mid) <= np.linalg.norm(c1 - leye_mid) + np.linalg.norm(c0 - reye_mid):
            return c0.copy(), c1.copy()
        return c1.copy(), c0.copy()
    # Fallback to eye-corner midpoints if iris refinement wasn't enabled
    if len(lm_px) >= 468:
        return 0.5 * (lm_px[362] + lm_px[263]), 0.5 * (lm_px[33] + lm_px[133])
    return None, None


def _init_head_pose_pnp(pts_3d: np.ndarray, pts_2d: np.ndarray, f: float, cx: float, cy: float,
                        k1: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Fast weak-perspective + LM nonlinear PnP initialization for a single view."""
    # Pick stable central anchors (eye corners + nose bridge/tip + brows)
    c3 = pts_3d.mean(axis=0)
    c2 = pts_2d.mean(axis=0)
    span3 = float(np.sqrt(np.mean(np.sum((pts_3d - c3) ** 2, axis=1))))
    span2 = float(np.sqrt(np.mean(np.sum((pts_2d - c2) ** 2, axis=1))))
    z_init = float(np.clip(f * span3 / max(span2, 1.0), 180.0, 2200.0))

    # Face +Y is up while image +v is down, and face +Z points toward camera (-z_cam),
    # so neutral frontal face looking straight into webcam has R = diag(-1, -1, -1)??
    # Check handedness:
    # Subject's LEFT (+X) appears on viewer's RIGHT (+u in unmirrored webcam -> +x_cam)
    # Wait: in an UNMIRRORED webcam facing the user:
    #   - Subject's RIGHT (-X_face) is on image LEFT (-u -> -x_cam) => x_cam = +X_face!
    #   - Subject's UP (+Y_face) is on image TOP (-v -> -y_cam) => y_cam = -Y_face!
    #   - Subject's FORWARD (+Z_face) points TOWARD camera (-z_cam) => z_cam = -Z_face!
    # Check det(diag(+1, -1, -1)) = +1 (proper rotation: 180 deg around X axis)!
    r_front = np.array([math.pi, 0.0, 0.0], dtype=np.float64)
    R0 = Rotation.from_rotvec(r_front).as_matrix()
    t0 = np.array([(c2[0] - cx) * z_init / f, (c2[1] - cy) * z_init / f, z_init], dtype=np.float64) - R0 @ c3

    # Test 5 coarse yaw seeds (-65, -30, 0, +30, +65 deg) so near-profile frames never fall in local minima
    best_sol = None
    for yaw_deg in (0.0, -35.0, 35.0, -70.0, 70.0):
        R_seed = Rotation.from_euler("y", math.radians(yaw_deg)).as_matrix() @ R0
        r_seed = Rotation.from_matrix(R_seed).as_rotvec()
        t_seed = np.array([(c2[0] - cx) * z_init / f, (c2[1] - cy) * z_init / f, z_init], dtype=np.float64) - R_seed @ c3
        x0 = np.concatenate([r_seed, t_seed])

        def res_fn(x):
            proj, _ = _project_points(pts_3d, x[:3], x[3:6], f, cx, cy, k1)
            return (proj - pts_2d).ravel()

        sol = least_squares(res_fn, x0, method="lm", max_nfev=40)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    return best_sol.x[:3], best_sol.x[3:6]


def _yaw_deg_from_rvec(rvec: np.ndarray) -> float:
    """Return signed head yaw in degrees (0 = facing camera, + = nose pointing image-right, - = image-left)."""
    R = Rotation.from_rotvec(rvec).as_matrix()
    # Face +Z axis in camera coordinates: facing camera is (0, 0, -1)
    fwd = R[:, 2]
    return math.degrees(math.atan2(float(fwd[0]), float(-fwd[2])))


def _profile_silhouette_residual(sil_pts_3d: np.ndarray, sil_nrm_3d: np.ndarray,
                                 rvec: np.ndarray, tvec: np.ndarray,
                                 f: float, cx: float, cy: float, k1: float,
                                 contour_px: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Vectorized profile/3/4 outer silhouette contour residual (pixels, ALWAYS fixed length len(contour_px)).

    For a head turned left or right (|yaw| >= 22 deg), the front facial profile
    (forehead -> brow -> nasion -> nose bridge -> nose tip -> upper cheek) forms the
    extremal X boundary (max-u if nose points right, min-u if nose points left) as a
    function of image row v. Comparing this 1D envelope u_model(v) against the measured
    contour u_obs(v) directly constrains true Z depth of brow, nose, and cheek!
    """
    n_c = len(contour_px) if contour_px is not None else 0
    if n_c < 6 or abs(yaw_deg) < 22.0:
        return np.zeros(n_c, dtype=np.float64)

    proj, _ = _project_points(sil_pts_3d, rvec, tvec, f, cx, cy, k1)
    R = Rotation.from_rotvec(rvec).as_matrix()
    # Keep vertices on the front/grazing hemisphere (exclude far-back skull)
    n_cam_z = sil_nrm_3d @ R[2, :]
    keep = n_cam_z <= 0.35
    if keep.sum() < 40:
        return np.zeros(n_c, dtype=np.float64)
    pu = proj[keep, 0]
    pv = proj[keep, 1]

    # For each measured contour point (u_c, v_c), find the extremal model u within a narrow vertical band |pv - v_c| <= dv
    v_span = max(float(contour_px[:, 1].max() - contour_px[:, 1].min()), 30.0)
    dv = max(v_span / 24.0, 5.5)
    # Determine side directly from projected geometry (immune to Euler/yaw sign conventions!)
    nose_right = float(np.median(contour_px[:, 0])) > float(np.median(pu))
    # Ignore any contour rows that fall outside the projected upper-face vertical span
    pv_lo, pv_hi = float(pv.min()) - 2.0, float(pv.max()) + 2.0
    in_v_span = (contour_px[:, 1] >= pv_lo) & (contour_px[:, 1] <= pv_hi)

    diff_v = np.abs(pv[None, :] - contour_px[:, 1:2])  # (C, M)
    in_band = diff_v <= dv
    has_pts = in_band.any(axis=1) & in_v_span
    if not has_pts.any():
        return np.zeros(n_c, dtype=np.float64)

    if nose_right:
        u_ext = np.where(in_band, pu[None, :], -1e9).max(axis=1)
    else:
        u_ext = np.where(in_band, pu[None, :], +1e9).min(axis=1)

    # IMPORTANT: Always return fixed-length (n_c,) array so scipy least_squares never sees changing residual shapes!
    return np.where(has_pts, u_ext - contour_px[:, 0], 0.0)


# --------------------------------------------------------------------------- Vertex Color Baking
def _decode_rgb_image(img_b64: str) -> np.ndarray | None:
    """Decode base64 JPEG/PNG data-URL or raw bytes to float32 RGB [0..1] (H, W, 3)."""
    if not img_b64:
        return None
    s = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
    raw = base64.b64decode(s)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(im, dtype=np.float32) / 255.0
    except Exception:
        try:
            import matplotlib.image as mpimg
            arr = mpimg.imread(io.BytesIO(raw), format="jpg")
            arr = np.asarray(arr, dtype=np.float32)
            if arr.max() > 1.5:
                arr /= 255.0
            return arr[..., :3]
        except Exception:
            return None


def _subdivide_mesh_midpoint(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1x exact 1-to-4 midpoint triangle subdivision (pure NumPy, ~8 ms in Pyodide).

    Preserves all original vertices at indices 0..len(verts)-1 so landmark/nose indices
    remain valid, while giving 4x crisper baked vertex colors & smooth gasket sampling.
    """
    n_v = len(verts)
    f = np.asarray(faces, dtype=np.int32)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges_all = np.vstack([e01, e12, e20])
    keys = edges_all[:, 0].astype(np.int64) * np.int64(n_v) + edges_all[:, 1].astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    u0 = (uniq_keys // np.int64(n_v)).astype(np.int32)
    u1 = (uniq_keys % np.int64(n_v)).astype(np.int32)
    mid_verts = 0.5 * (verts[u0] + verts[u1])
    new_verts = np.vstack([verts, mid_verts])

    n_f = len(f)
    m01 = (inv[:n_f] + n_v).astype(np.int32)
    m12 = (inv[n_f:2 * n_f] + n_v).astype(np.int32)
    m20 = (inv[2 * n_f:] + n_v).astype(np.int32)
    v0, v1, v2 = f[:, 0], f[:, 1], f[:, 2]
    new_faces = np.vstack([
        np.column_stack([v0, m01, m20]),
        np.column_stack([v1, m12, m01]),
        np.column_stack([v2, m20, m12]),
        np.column_stack([m01, m12, m20]),
    ]).astype(np.int32)
    return new_verts, new_faces


def _compute_vertex_normals_fast(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float64)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    return vn


def _blend_webcam_fits(fits: list[dict], K: int) -> dict:
    """Quality-weighted multi-scan average in shared FLAME PCA + scale space with MAD outlier rejection."""
    n = len(fits)
    betas = np.array([np.pad(np.asarray(f["beta"], dtype=np.float64)[:K], (0, max(0, K - len(f["beta"])))) for f in fits])
    scales = np.array([float(f["global_scale"]) for f in fits], dtype=np.float64)
    ipds = np.array([float(f["solved_ipd_mm"]) for f in fits], dtype=np.float64)

    # Quality weights: grade + landmark precision + gentle card-tilt penalty
    q_map = {"good": 1.0, "fair": 0.65, "check_calibration": 0.35}
    wts = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(fits):
        wq = q_map.get(str(f.get("quality_grade", "fair")), 0.6)
        w_lm = 1.0 / max(float(f.get("landmark_rms_px", 2.5)), 1.2)
        tilt = f.get("card_tilt_deg")
        w_tilt = 0.7 if (tilt is not None and float(tilt) > 18.0) else 1.0
        wts[i] = max(wq * w_lm * w_tilt, 0.05)

    # Robust MAD outlier rejection when >= 3 scans are present (keeps 1 bad card snap from poisoning average!)
    inlier = np.ones(n, dtype=bool)
    if n >= 3:
        med_ipd = float(np.median(ipds))
        mad_ipd = float(1.4826 * np.median(np.abs(ipds - med_ipd)))
        thresh_ipd = max(2.8, 2.5 * mad_ipd)
        inlier &= np.abs(ipds - med_ipd) <= thresh_ipd

        med_beta = np.median(betas, axis=0)
        b_dists = np.linalg.norm(betas - med_beta[None, :], axis=1)
        med_bd = float(np.median(b_dists))
        if med_bd > 1e-4:
            inlier &= b_dists <= max(2.8 * med_bd, 4.0)

        if int(inlier.sum()) < 2:
            inlier[:] = True

    w_use = wts * inlier.astype(np.float64)
    w_sum = float(np.sum(w_use))
    beta_avg = (w_use[:, None] * betas).sum(axis=0) / max(w_sum, 1e-9)
    s_avg = float(np.sum(w_use * scales) / max(w_sum, 1e-9))

    in_ipds = ipds[inlier]
    ipd_spread = float(in_ipds.max() - in_ipds.min()) if len(in_ipds) >= 2 else 0.0
    outlier_indices = [int(i) for i in range(n) if not inlier[i]]

    return dict(
        beta_avg=beta_avg,
        scale_avg=s_avg,
        multi_scan=dict(
            count=n,
            inliers=int(inlier.sum()),
            outliers=len(outlier_indices),
            outlier_indices=outlier_indices,
            ipd_spread_mm=round(ipd_spread, 2),
            scan_ipds=[round(float(x), 1) for x in ipds],
            scan_grades=[str(f.get("quality_grade", "fair")) for f in fits],
        ),
    )


def _bake_vertex_colors(verts: np.ndarray, v_normals: np.ndarray,
                        views_meta: list[dict], f: float, cx: float, cy: float,
                        k1: float, img_w: int, img_h: int) -> np.ndarray:
    """Project fitted mesh vertices into captured RGB keyframes to bake vertex colors."""
    V = len(verts)
    c_acc = np.zeros((V, 3), dtype=np.float64)
    w_acc = np.zeros(V, dtype=np.float64)

    for vm in views_meta:
        rgb = vm.get("rgb_img")
        if rgb is None:
            continue
        ih, iw = rgb.shape[:2]
        sx = float(iw) / float(img_w)
        sy = float(ih) / float(img_h)
        rvec = vm["rvec"]
        tvec = vm["tvec"]
        R = Rotation.from_rotvec(rvec).as_matrix()
        n_cam_z = v_normals @ R[2, :]  # negative when facing camera
        facing = np.clip(-n_cam_z, 0.0, 1.0)
        vis = facing > 0.25
        if not vis.any():
            continue
        proj, _ = _project_points(verts[vis], rvec, tvec, f, cx, cy, k1)
        u_s = proj[:, 0] * sx
        v_s = proj[:, 1] * sy
        in_b = (u_s >= 1.0) & (u_s < iw - 2.0) & (v_s >= 1.0) & (v_s < ih - 2.0)
        if not in_b.any():
            continue
        vis_idx = np.where(vis)[0][in_b]
        ui = np.round(u_s[in_b]).astype(np.int32)
        vi = np.round(v_s[in_b]).astype(np.int32)
        # Prefer frontal view slightly more to keep consistent skin exposure
        view_w = 1.6 if abs(vm.get("yaw_deg", 0.0)) < 15.0 else 0.9
        w = (facing[vis_idx] ** 2.5) * view_w
        c_acc[vis_idx] += rgb[vi, ui] * w[:, None]
        w_acc[vis_idx] += w

    ok = w_acc > 1e-6
    if ok.any():
        med_skin = np.median(c_acc[ok] / w_acc[ok, None], axis=0)
    else:
        med_skin = np.array([0.78, 0.70, 0.65], dtype=np.float64)
    out = np.tile(med_skin, (V, 1))
    out[ok] = c_acc[ok] / w_acc[ok, None]
    return np.clip(out, 0.0, 1.0).astype(np.float64)


# --------------------------------------------------------------------------- Main Reconstruction Entry Point
def reconstruct_webcam_face(payload: dict, out_dir: str | Path,
                            basis_path: str | Path | None = None,
                            progress_cb: Callable[[str, int], None] | None = None) -> dict:
    """Reconstruct a metric 3D face mesh from guided multi-view webcam keyframes + forehead card.

    Writes `fused_face_native.ply`, `fused_face_preview.ply`, and `fusion_report.json`
    into `out_dir`, returning the exact `fusion_report` dict expected by Steps 3 & 4!
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_bp = Path(basis_path) if basis_path else resolve_basis_path(payload.get("basis_model"))
    bp_low = str(resolved_bp).lower()
    basis_label = (
        "Google GNM v4" if "gnm" in bp_low else ("FLAME 2023 Open" if "flame" in bp_low else "ICT-FaceKit")
    )
    if progress_cb:
        progress_cb(f"Loading {basis_label} parametric basis...", 8)

    n_modes = int(payload.get("n_modes", 45))
    basis = load_ict_basis(resolved_bp, n_fit_modes=n_modes)
    K = basis["K"]

    img_w = int(payload["img_w"])
    img_h = int(payload["img_h"])
    cx, cy = 0.5 * float(img_w), 0.5 * float(img_h)
    device_label = str(payload.get("device_label", ""))

    # 1. Lookup webcam prior & optionally refine (f, k1) from multi-angle card tilt frames
    prior = lookup_webcam_prior(device_label, img_w, img_h)
    f_init = float(prior["f_px_prior"])
    k1_est = float(prior["k1_prior"])
    prior_w = float(prior["prior_weight"])

    card_cal = payload.get("card_calibration") or {}
    card_corners = card_cal.get("card_corners_px")
    extra_quads = card_cal.get("extra_card_quads_px") or []
    known_ipd_mm = card_cal.get("known_ipd_mm")
    if known_ipd_mm is not None:
        known_ipd_mm = float(known_ipd_mm)
        if known_ipd_mm < 45.0 or known_ipd_mm > 82.0:
            known_ipd_mm = None

    card_tilt_report = None
    has_card = card_corners is not None and len(card_corners) == 4
    if has_card and len(extra_quads) >= 2:
        if progress_cb:
            progress_cb("Refining lens focal length & distortion from card tilt...", 15)
        all_quads = [np.asarray(card_corners, dtype=np.float64)] + [
            np.asarray(q, dtype=np.float64) for q in extra_quads if len(q) == 4
        ]
        card_tilt_report = refine_intrinsics_from_card_quads(all_quads, img_w, img_h, f_init, k1_est, prior_w)
        f_init = float(card_tilt_report["f_px"])
        k1_est = float(card_tilt_report["k1"])
        if card_tilt_report["refined_from_card_tilt"]:
            prior_w = max(prior_w, 0.55)

    # 2. Parse multi-view keyframes (+ forehead calibration view if landmarks were captured on it)
    raw_views = list(payload.get("views") or [])
    if not raw_views:
        raise ValueError("No webcam keyframes provided for reconstruction.")

    lm_ids = basis["lm_ids"]
    lm_wts = basis["lm_wts"]
    L = len(lm_ids)

    parsed_views: list[dict] = []
    for idx_v, v in enumerate(raw_views):
        lm_px_all = _to_pixel_landmarks(v["landmarks_2d"], img_w, img_h)
        if len(lm_px_all) < 468:
            raise ValueError(f"View {idx_v} has only {len(lm_px_all)} landmarks (need >= 468).")
        pL_px, pR_px = _extract_iris_pixels(lm_px_all)
        sil_raw = v.get("silhouette_contour")
        sil_px = None
        if sil_raw is not None and len(sil_raw) >= 6:
            sil_px = _to_pixel_landmarks(sil_raw, img_w, img_h)
        rgb_img = _decode_rgb_image(v.get("rgb_jpeg_b64")) if v.get("rgb_jpeg_b64") else None
        parsed_views.append(
            dict(
                pose_tag=str(v.get("pose_tag", f"view_{idx_v}")),
                lm_px=lm_px_all[lm_ids],  # (L, 2)
                pupil_L_px=pL_px,
                pupil_R_px=pR_px,
                sil_px=sil_px,
                rgb_img=rgb_img,
                is_card_frame=bool(v.get("is_card_frame", False)),
                card_corners_px=np.asarray(v["card_corners_px"], dtype=np.float64) if v.get("card_corners_px") else None,
            )
        )

    # Include the forehead-card frame itself as a view if its landmarks were passed separately
    card_view_idx: int | None = None
    for i, pv in enumerate(parsed_views):
        if pv["is_card_frame"] and pv["card_corners_px"] is not None:
            card_view_idx = i
            break
    if card_view_idx is None and has_card and card_cal.get("landmarks_2d") is not None:
        lm_card_all = _to_pixel_landmarks(card_cal["landmarks_2d"], img_w, img_h)
        pL_c, pR_c = _extract_iris_pixels(lm_card_all)
        parsed_views.insert(
            0,
            dict(
                pose_tag="card_calibration",
                lm_px=lm_card_all[lm_ids],
                pupil_L_px=pL_c,
                pupil_R_px=pR_c,
                sil_px=None,
                rgb_img=None,
                is_card_frame=True,
                card_corners_px=np.asarray(card_corners, dtype=np.float64),
            ),
        )
        card_view_idx = 0

    V = len(parsed_views)
    if progress_cb:
        progress_cb(f"Initializing 6-DoF head poses across {V} views...", 25)

    # 3. Stage 1: Initial per-view PnP on neutral ICT face
    lm_neutral = basis["lm_neutral"]
    lm_normals = basis["lm_normals"]
    lm_basis = basis["lm_basis"]
    pL_neu, pR_neu = basis["pupil_L_neutral"], basis["pupil_R_neutral"]
    pL_bas, pR_bas = basis["pupil_L_basis"], basis["pupil_R_basis"]
    fh_neu, fh_bas = basis["fh_neutral"], basis["fh_basis"]

    # On card_calibration frame, forehead landmarks are occluded by the card -> zero out forehead/brow weights on that frame!
    _FOREHEAD_BROW_IDS = {10, 151, 109, 67, 103, 54, 21, 108, 69, 104, 68, 338, 297, 332, 284, 251, 337, 299, 333, 298, 9, 8}
    is_fh_lm = np.array([int(i) in _FOREHEAD_BROW_IDS for i in lm_ids], dtype=bool)

    rvecs0 = []
    tvecs0 = []
    for i, pv in enumerate(parsed_views):
        # Use non-occluded landmarks for initial PnP
        use_m = ~is_fh_lm if pv["is_card_frame"] else np.ones(L, dtype=bool)
        rv, tv = _init_head_pose_pnp(lm_neutral[use_m], pv["lm_px"][use_m], f_init, cx, cy, k1_est)
        rvecs0.append(rv)
        tvecs0.append(tv)

    # Compute initial global scale from the forehead card plane (or known IPD fallback)
    s_init = 1.0
    card_pose_init = None
    card_est_ipd_mm = None
    if card_view_idx is not None:
        card_pose_init = solve_single_card_pose(
            parsed_views[card_view_idx]["card_corners_px"], f_init, cx, cy, k1_est
        )
        # Distance ratio between true card forehead depth and neutral-face PnP forehead depth
        R_c = Rotation.from_rotvec(rvecs0[card_view_idx]).as_matrix()
        fh_cam_neutral = R_c @ fh_neu + tvecs0[card_view_idx]
        z_face_fh = float(fh_cam_neutral[2])
        z_card = float(card_pose_init["card_z_mm"]) + 0.5 * CARD_THICKNESS_MM
        if z_face_fh > 80.0 and z_card > 80.0:
            s_init = float(np.clip(z_card / z_face_fh, 0.79, 1.25))
            # Rescale all initial translations by s_init so projections stay unchanged!
            tvecs0 = [tv * s_init for tv in tvecs0]
        # Direct FOV-invariant metric IPD estimate on the card frame (from pure card-quad pose,
        # BEFORE 3,000 noisy landmarks can push tc_card or f_cur off-scale!).
        pv_c = parsed_views[card_view_idx]
        if pv_c["pupil_L_px"] is not None and pv_c["pupil_R_px"] is not None:
            ipd_px = float(np.linalg.norm(pv_c["pupil_L_px"] - pv_c["pupil_R_px"]))
            brow_to_cornea_dz = float(fh_neu[2] - 0.5 * (pL_neu[2] + pR_neu[2]))  # ~10.5 mm on FLAME
            # Correct gently for slight head yaw on card frame
            eye_dir0 = R_c @ ((pL_neu - pR_neu) / max(float(np.linalg.norm(pL_neu - pR_neu)), 1e-6))
            foreshort0 = max(float(math.hypot(eye_dir0[0], eye_dir0[1])), 0.88)
            pnp_ipd = (ipd_px / foreshort0) * (z_card + brow_to_cornea_dz) / f_init
            # Cross-check with roll-invariant Shoelace quad area mm/px (immune to planar-PnP tilt flips!)
            q_ord = card_pose_init["quad_ordered"]
            area_px = 0.5 * abs(sum(
                q_ord[j, 0] * q_ord[(j + 1) % 4, 1] - q_ord[(j + 1) % 4, 0] * q_ord[j, 1]
                for j in range(4)
            ))
            area_mm_per_px = math.sqrt((CARD_WIDTH_MM * CARD_HEIGHT_MM) / max(area_px, 1.0))
            z_from_area = max(f_init * area_mm_per_px, 180.0)
            area_ipd = (ipd_px / foreshort0) * area_mm_per_px * (1.0 + brow_to_cornea_dz / z_from_area)
            # Planar 4-corner PnP suffers from +/-15 deg tilt flips under 1-2 px handheld corner jitter,
            # whereas Shoelace area_ipd is roll-invariant and stable to < 0.7% for near-frontal forehead cards.
            # Trust area_ipd primarily and only blend PnP when PnP tilt is modest and consistent with area_ipd.
            tilt_c = float(card_pose_init["tilt_deg"])
            if tilt_c <= 14.0 and abs(pnp_ipd - area_ipd) <= 2.5:
                card_est_ipd_mm = round(float(0.65 * area_ipd + 0.35 * pnp_ipd), 2)
            else:
                card_est_ipd_mm = round(float(area_ipd), 2)
    elif known_ipd_mm is not None:
        neu_ipd = float(np.linalg.norm(pL_neu - pR_neu))
        s_init = float(np.clip(known_ipd_mm / neu_ipd, 0.75, 1.30))
        tvecs0 = [tv * s_init for tv in tvecs0]

    # Precompute view-dependent landmark visibility weights (down-weight far-side grazing landmarks!)
    view_lm_weights = []
    view_yaws = []
    for i, pv in enumerate(parsed_views):
        R_i = Rotation.from_rotvec(rvecs0[i]).as_matrix()
        # Landmark outward normal in camera frame: facing camera means n_cam_z < 0
        n_cam_z = lm_normals @ R_i[2, :]
        w_vis = np.clip((-n_cam_z - 0.12) / 0.35, 0.0, 1.0)
        w = np.sqrt(lm_wts) * w_vis
        if pv["is_card_frame"]:
            w[is_fh_lm] = 0.0
        view_lm_weights.append(w)
        view_yaws.append(_yaw_deg_from_rvec(rvecs0[i]))

    # 4. Stage 2: Joint Multi-View Bundle Adjustment (beta + log_scale + log_f + V * 6 poses)
    if progress_cb:
        progress_cb("Solving multi-view 3D face geometry & silhouette fit...", 48)

    # Keep silhouette vertices strictly on the rigid upper/mid-face (Y >= -18 mm: above mouth/chin!)
    # so lower-face shadows, beards, or jaw motion can never trigger Habsburg-chin/caveman-brow PCA blowups.
    upper_sil_m = basis["sil_neutral"][:, 1] >= -18.0
    sil_neutral = basis["sil_neutral"][upper_sil_m]
    sil_normals = basis["sil_normals"][upper_sil_m]
    sil_basis = basis["sil_basis"][:, upper_sil_m, :]

    # Identify which views have usable, geometrically sane profile silhouettes
    # (filters out messy background segmentation masks in dim/backlit rooms automatically!)
    sil_views = []
    for i, pv in enumerate(parsed_views):
        if pv["sil_px"] is None or len(pv["sil_px"]) < 6 or abs(view_yaws[i]) < 22.0:
            continue
        s0 = _profile_silhouette_residual(
            sil_neutral * s_init, sil_normals, rvecs0[i], tvecs0[i], f_init, cx, cy, k1_est, pv["sil_px"], view_yaws[i]
        )
        nz = np.abs(s0[s0 != 0.0])
        if len(nz) >= 6 and float(np.median(nz)) <= 20.0:
            sil_views.append(i)

    # Parameter vector: [beta (K), log_s (1), log_f (1), poses (V * 6), optional card_pose (6)]
    has_card_pose_opt = card_view_idx is not None and card_pose_init is not None
    x0_parts = [np.zeros(K, dtype=np.float64), np.array([math.log(s_init), math.log(f_init)], dtype=np.float64)]
    for i in range(V):
        x0_parts.append(np.concatenate([rvecs0[i], tvecs0[i]]))
    if has_card_pose_opt:
        x0_parts.append(np.concatenate([card_pose_init["rvec"], card_pose_init["tvec"]]))
    x0 = np.concatenate(x0_parts)

    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    # Tight anatomical bounds (+/-2.5 sigma per PCA mode) prevent caricature brow/chin blowups under noisy frames!
    lb[:K], ub[:K] = -2.5, 2.5
    lb[K], ub[K] = math.log(0.78), math.log(1.26)
    long_dim = float(max(img_w, img_h))
    lb[K + 1], ub[K + 1] = math.log(0.45 * long_dim), math.log(2.25 * long_dim)
    # Guarantee x0 is strictly feasible inside [lb, ub] regardless of card/prior extremes
    x0[:K + 2] = np.clip(x0[:K + 2], lb[:K + 2] + 1e-5, ub[:K + 2] - 1e-5)

    # Regularization weights (calibrated in pixel-equivalent residual units)
    # Realistic MAP prior on PCA modes (beta ~ N(0, I)) prevents noisy views from chasing extreme modes
    mode_idx = np.arange(K, dtype=np.float64)
    w_beta_reg = 1.65 * (1.0 + 0.05 * mode_idx)
    w_scale_reg = 0.6
    w_f_reg = 3.0 * math.sqrt(max(prior_w, 0.05))
    w_iris = 3.5
    w_sil = 0.90
    w_card_corners = 4.5  # Exact 4-corner card reprojection inside joint BA (smooth d/df!)
    w_card_plane = 3.5    # Soft forehead depth tie (lets card pose follow forehead without distorting scale!)
    w_card_ipd = 0.0 if known_ipd_mm is not None else 7.5  # Pure card-frame metric IPD anchor (yields cleanly if user enters Known IPD)
    w_known_ipd = 12.0    # Replicated across 16 entries so explicit known IPD is strictly respected under soft_l1

    card_quad_ordered = card_pose_init["quad_ordered"] if has_card_pose_opt else None
    card_off = K + 2 + 6 * V

    # Pre-reshape basis matrices for single-BLAS matmul speed in Pyodide
    lm_basis_2d = lm_basis.reshape(K, L * 3)
    sil_basis_2d = sil_basis.reshape(K, len(sil_neutral) * 3) if sil_views else None

    def residuals(x: np.ndarray) -> np.ndarray:
        beta = x[:K]
        s_g = math.exp(x[K])
        f_cur = math.exp(x[K + 1])

        lm_3d = s_g * (lm_neutral + (beta @ lm_basis_2d).reshape(L, 3))
        pL_3d = s_g * (pL_neu + beta @ pL_bas)
        pR_3d = s_g * (pR_neu + beta @ pR_bas)
        eyes_3d = np.vstack([pL_3d, pR_3d])

        if sil_views:
            sil_3d = s_g * (sil_neutral + (beta @ sil_basis_2d).reshape(-1, 3))
        else:
            sil_3d = None

        parts: list[np.ndarray] = []

        # A. Multi-view landmark + iris reprojection residuals
        for i, pv in enumerate(parsed_views):
            off = K + 2 + 6 * i
            rv = x[off:off + 3]
            tv = x[off + 3:off + 6]
            proj, _ = _project_points(lm_3d, rv, tv, f_cur, cx, cy, k1_est)
            diff = (proj - pv["lm_px"]) * view_lm_weights[i][:, None]
            parts.append(diff.ravel())

            # Sub-pixel iris centers (when head is within +-45 deg yaw)
            if abs(view_yaws[i]) < 48.0 and pv["pupil_L_px"] is not None and pv["pupil_R_px"] is not None:
                e_proj, _ = _project_points(eyes_3d, rv, tv, f_cur, cx, cy, k1_est)
                parts.append(((e_proj[0] - pv["pupil_L_px"]) * w_iris))
                parts.append(((e_proj[1] - pv["pupil_R_px"]) * w_iris))

            # B. Profile / 3/4 outer silhouette contour residual
            if sil_3d is not None and i in sil_views:
                s_res = _profile_silhouette_residual(
                    sil_3d, sil_normals, rv, tv, f_cur, cx, cy, k1_est, pv["sil_px"], view_yaws[i]
                )
                if len(s_res) > 0:
                    parts.append(s_res * w_sil)

        # C. Exact joint ID-1 card pose + forehead-contact metric scale constraint (100% smooth d/df!)
        if has_card_pose_opt:
            rc_card = x[card_off:card_off + 3]
            tc_card = x[card_off + 3:card_off + 6]
            c_proj, _ = _project_points(CARD_CORNERS_3D, rc_card, tc_card, f_cur, cx, cy, k1_est)
            parts.append(((c_proj - card_quad_ordered) * w_card_corners).ravel())

            R_card_cur = Rotation.from_rotvec(rc_card).as_matrix()
            n_card = R_card_cur[:, 2]
            if n_card[2] > 0.0:
                n_card = -n_card
            off = K + 2 + 6 * card_view_idx
            R_c = Rotation.from_rotvec(x[off:off + 3]).as_matrix()
            t_c = x[off + 3:off + 6]
            # Card is pressed flat against the forehead -> card normal softly tracks head forward axis (+Z_face in cam coords)
            # Breaks the classic planar-PnP tilt/depth flip while still permitting real +/-10 deg forehead slope!
            n_fh_cam = R_c[:, 2]
            if n_fh_cam[2] > 0.0:
                n_fh_cam = -n_fh_cam
            parts.append((n_card - n_fh_cam) * 6.0)

            # Bound PCA contribution to the forehead card-contact plane (+/-5 mm max) so the optimizer
            # respects real forehead depth while NEVER mutating beta into a protruding brow/chin to chase a card offset!
            fh_3d = s_g * (fh_neu + np.clip(beta @ fh_bas, -5.0, 5.0))
            fh_cam = R_c @ fh_3d + t_c
            card_back = tc_card - CARD_THICKNESS_MM * n_card
            plane_err_mm = float(np.dot(fh_cam - card_back, n_card))
            # Replicate across 12 entries (scaled by 1/sqrt(12)) so soft_l1's per-element cap cannot
            # crush the only physical scale constraint under 3,000 real-world MediaPipe landmark residuals!
            parts.append(np.full(12, plane_err_mm * w_card_plane / math.sqrt(12.0), dtype=np.float64))

            # Direct FOV-invariant card-frame metric IPD anchor: locks solved 3D IPD directly to the
            # pure card-frame measurement (`card_est_ipd_mm`), preventing noisy multi-view landmarks or
            # focal-length drift from pulling tc_card backward and swinging IPD by +/-4-6 mm across scans!
            if w_card_ipd > 0.0 and card_est_ipd_mm is not None and 48.0 <= card_est_ipd_mm <= 82.0:
                cur_ipd = float(np.linalg.norm(pL_3d - pR_3d))
                parts.append(np.full(16, (cur_ipd - card_est_ipd_mm) * w_card_ipd / 4.0, dtype=np.float64))

        # D. Optional known-IPD cross-constraint (replicated so soft_l1 cannot ignore it)
        if known_ipd_mm is not None:
            cur_ipd = float(np.linalg.norm(pL_3d - pR_3d))
            parts.append(np.full(16, (cur_ipd - known_ipd_mm) * w_known_ipd / 4.0, dtype=np.float64))

        # E. Statistical priors (MAP regularization)
        parts.append(w_beta_reg * beta)
        parts.append(np.array([w_scale_reg * x[K], w_f_reg * (x[K + 1] - math.log(f_init))], dtype=np.float64))
        return np.concatenate(parts)

    sol = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=2.2,
        x_scale="jac",
        diff_step=3e-5,
        xtol=1e-4,
        ftol=1e-4,
        max_nfev=75,
    )

    if progress_cb:
        progress_cb("Reconstructing metric 3D face mesh & baking skin color...", 78)

    x_opt = sol.x
    beta_opt = x_opt[:K]
    s_opt = float(math.exp(x_opt[K]))
    f_opt = float(math.exp(x_opt[K + 1]))
    hfov_opt_deg = math.degrees(2.0 * math.atan(0.5 * float(img_w) / f_opt))

    # 5. Evaluate final diagnostic metrics (landmark RMS px, silhouette RMS px, card scale agreement)
    lm_3d_opt = s_opt * (lm_neutral + (beta_opt @ lm_basis_2d).reshape(L, 3))
    pL_opt = s_opt * (pL_neu + beta_opt @ pL_bas)
    pR_opt = s_opt * (pR_neu + beta_opt @ pR_bas)

    per_view_rms = []
    sil_errs_all = []
    views_meta_for_bake = []
    sil_3d_opt = s_opt * (sil_neutral + (beta_opt @ sil_basis_2d).reshape(-1, 3)) if sil_views else None

    for i, pv in enumerate(parsed_views):
        off = K + 2 + 6 * i
        rv = x_opt[off:off + 3]
        tv = x_opt[off + 3:off + 6]
        proj, _ = _project_points(lm_3d_opt, rv, tv, f_opt, cx, cy, k1_est)
        vis_m = view_lm_weights[i] > 0.25
        if vis_m.any():
            d_px = np.linalg.norm(proj[vis_m] - pv["lm_px"][vis_m], axis=1)
            per_view_rms.append(float(np.sqrt(np.mean(d_px ** 2))))
        yaw_i = _yaw_deg_from_rvec(rv)
        if sil_3d_opt is not None and i in sil_views:
            sr = _profile_silhouette_residual(
                sil_3d_opt, sil_normals, rv, tv, f_opt, cx, cy, k1_est, pv["sil_px"], yaw_i
            )
            if len(sr) > 0:
                sil_errs_all.append(np.abs(sr))
        views_meta_for_bake.append(dict(rvec=rv, tvec=tv, yaw_deg=yaw_i, rgb_img=pv.get("rgb_img")))

    lm_rms_px = round(float(np.mean(per_view_rms)) if per_view_rms else 0.0, 2)
    sil_rms_px = round(float(np.sqrt(np.mean(np.concatenate(sil_errs_all) ** 2))) if sil_errs_all else 0.0, 2)
    solved_ipd_mm = float(np.linalg.norm(pL_opt - pR_opt))

    # Re-evaluate final card calibration at solved f_opt
    card_final = None
    scale_warnings: list[str] = []
    if card_view_idx is not None:
        card_final = solve_single_card_pose(
            parsed_views[card_view_idx]["card_corners_px"], f_opt, cx, cy, k1_est
        )
        if card_final["tilt_deg"] > 20.0:
            scale_warnings.append(
                f"Card was tilted {card_final['tilt_deg']:.0f} deg - press the card flatter against your forehead for highest accuracy."
            )
        if card_final["reproj_rms_px"] > 3.5:
            scale_warnings.append(
                f"Card corner fit residual was {card_final['reproj_rms_px']:.1f} px - verify all 4 corners sat cleanly on the card edges."
            )
        if card_est_ipd_mm is not None and abs(solved_ipd_mm - card_est_ipd_mm) > 2.5:
            scale_warnings.append(
                f"Solved IPD ({solved_ipd_mm:.1f} mm) differed from Card Est. IPD ({card_est_ipd_mm:.1f} mm) - check card edge alignment."
            )
        if known_ipd_mm is not None and abs(solved_ipd_mm - known_ipd_mm) > 2.5:
            scale_warnings.append(
                f"Card scale ({solved_ipd_mm:.1f} mm IPD) differed from entered IPD ({known_ipd_mm:.1f} mm) - check card corners or IPD."
            )
    elif known_ipd_mm is None:
        scale_warnings.append(
            "No forehead card or known IPD provided - mesh uses average adult scale; enable IPD calibration in Step 3!"
        )

    # Compute overall scan confidence badge for THIS individual scan
    if lm_rms_px <= 2.6 and (card_view_idx is not None or known_ipd_mm is not None) and len(sil_views) >= 2:
        quality_grade = "good"
    elif lm_rms_px <= 4.2 and (card_view_idx is not None or known_ipd_mm is not None):
        quality_grade = "fair"
    else:
        quality_grade = "check_calibration"

    basis_key = "gnm" if "gnm" in bp_low else ("flame" if "flame" in bp_low else "ict")

    # Compact ~400-byte anonymous fit record (NO images, NO landmarks!) for multi-scan averaging
    cur_fit = dict(
        basis_key=basis_key,
        beta=[round(float(b), 5) for b in beta_opt],
        global_scale=round(s_opt, 5),
        solved_ipd_mm=round(solved_ipd_mm, 3),
        card_est_ipd_mm=card_est_ipd_mm,
        card_tilt_deg=card_final["tilt_deg"] if card_final else None,
        landmark_rms_px=lm_rms_px,
        silhouette_rms_px=sil_rms_px,
        hfov_solved_deg=round(hfov_opt_deg, 2),
        quality_grade=quality_grade,
        n_views=V,
    )

    # Optional multi-scan quality-weighted PCA averaging (zero ICP drift, MAD outlier rejection!)
    # Strictly filter to matching basis_key so GNM and FLAME PCA vectors are never blended together.
    prev_fits = [
        f for f in (payload.get("previous_fits") or [])
        if isinstance(f, dict)
        and isinstance(f.get("beta"), list)
        and f.get("global_scale") is not None
        and f.get("basis_key", basis_key) == basis_key
    ]
    multi_scan_meta = None
    beta_export = beta_opt
    s_export = s_opt
    if prev_fits:
        blended = _blend_webcam_fits([*prev_fits, cur_fit], K)
        beta_export = blended["beta_avg"]
        s_export = float(blended["scale_avg"])
        multi_scan_meta = blended["multi_scan"]
        pL_opt = s_export * (pL_neu + beta_export @ pL_bas)
        pR_opt = s_export * (pR_neu + beta_export @ pR_bas)
        solved_ipd_mm = float(np.linalg.norm(pL_opt - pR_opt))
        multi_scan_meta["avg_ipd_mm"] = round(solved_ipd_mm, 2)
        if multi_scan_meta["outliers"] > 0:
            scale_warnings.append(
                f"Multi-scan average excluded {multi_scan_meta['outliers']} outlier scan(s) that disagreed with the others."
            )

    # 6. Build full high-res 3D mesh in mm (from single OR averaged fit) + bake vertex RGB colors
    verts_full = basis["neutral_verts"].copy()
    dq = basis["deltas_q"]
    d_scale = basis["delta_scale"]
    for k in range(K):
        if abs(beta_export[k]) > 1e-6:
            verts_full += (beta_export[k] * d_scale) * dq[k].astype(np.float64)
    verts_full *= s_export

    nose_tip_opt = verts_full[basis["nose_tip_vidx"]].copy()
    faces_out = basis["faces"].copy()
    if len(faces_out) < 16000:
        # 1x midpoint subdivision (FLAME 8k -> 32k tris) for silky surface & 4x crisper vertex RGB baking
        verts_full, faces_out = _subdivide_mesh_midpoint(verts_full, faces_out)
        mesh_tmp = taubin_smooth(SimpleMesh(verts_full, faces_out), n_iter=2, lam=0.30, mu=-0.32, drop_folded=False)
        verts_full = np.asarray(mesh_tmp.vertices, dtype=np.float64)
        v_nrm_bake = _compute_vertex_normals_fast(verts_full, faces_out)
    else:
        v_nrm_bake = basis["v_normals"]

    vcols = _bake_vertex_colors(
        verts_full, v_nrm_bake, views_meta_for_bake, f_opt, cx, cy, k1_est, img_w, img_h
    )

    mesh_native = SimpleMesh(verts_full, faces_out, vcols)
    mesh_native.compute_vertex_normals()

    # Exact landmarks directly from solved FLAME 2023 Open anatomy (zero heuristic guessing!)
    landmarks_auto = dict(
        nose_tip=[round(float(c), 2) for c in nose_tip_opt],
        pupil_L=[round(float(c), 2) for c in pL_opt],
        pupil_R=[round(float(c), 2) for c in pR_opt],
    )

    if progress_cb:
        progress_cb("Solving optical sweet-spot pitch & exporting scan...", 90)

    sweet_spot = estimate_optimal_headset_pitch(
        mesh_native,
        landmarks_auto["pupil_L"],
        landmarks_auto["pupil_R"],
        landmarks_auto["nose_tip"],
        eye_relief_mm=16.5,
    )

    fused_path = out_dir / "fused_face_native.ply"
    write_ply(fused_path, mesh_native)

    # Preview mesh: 32k tris is already light, polish gently for crisp WebGL display
    prev = mesh_native if len(mesh_native.faces) <= 34000 else decimate_preview_mesh(mesh_native, target_tris=30000)
    prev = taubin_smooth(prev, n_iter=2, lam=0.35, mu=-0.38, drop_folded=False)
    prev_path = out_dir / "fused_face_preview.ply"
    write_ply(prev_path, prev)

    webcam_diag = dict(
        source="webcam_multiview_3dmm",
        basis_model=(
            "Google_GNM_v4_Apache_2.0"
            if "gnm" in bp_low
            else ("FLAME_2023_Open_CC_BY_4.0" if "flame" in bp_low else "ICT_FaceKit_MIT")
        ),
        device_label=device_label,
        matched_prior=prior["matched_profile"],
        hfov_prior_deg=prior["hfov_deg_prior"],
        hfov_solved_deg=round(hfov_opt_deg, 2),
        f_solved_px=round(f_opt, 2),
        k1_used=round(k1_est, 5),
        card_tilt_calibration=card_tilt_report,
        card_used=card_view_idx is not None,
        card_z_mm=round(card_final["card_z_mm"], 1) if card_final else None,
        card_tilt_deg=card_final["tilt_deg"] if card_final else None,
        card_reproj_px=card_final["reproj_rms_px"] if card_final else None,
        card_est_ipd_mm=card_est_ipd_mm,
        known_ipd_mm=known_ipd_mm,
        solved_ipd_mm=round(solved_ipd_mm, 2),
        global_scale=round(s_export, 4),
        n_views=V,
        n_silhouette_views=len(sil_views),
        landmark_rms_px=lm_rms_px,
        silhouette_rms_px=sil_rms_px,
        beta_norm=round(float(np.linalg.norm(beta_export)), 2),
        quality_grade=quality_grade,
        warnings=scale_warnings,
        fit_params=cur_fit,
        multi_scan=multi_scan_meta,
    )

    report = dict(
        scans=[dict(filename="webcam_multiview_scan.ply", detected_unit="mm", has_color=True, raw_verts=int(len(verts_full)))],
        icp=[dict(scan="webcam_multiview", role="3dmm_ba", fitness=1.0, rmse_mm=round(lm_rms_px * (card_final["mm_per_px"] if card_final else 0.45), 2))],
        fusion=dict(method="webcam_3dmm", scan_count=V, landmark_rms_px=lm_rms_px, silhouette_rms_px=sil_rms_px),
        webcam=webcam_diag,
        landmarks_auto=landmarks_auto,
        sweet_spot_auto=sweet_spot,
        fused_mesh=str(fused_path),
        preview_mesh=str(prev_path),
        fused_verts=int(len(verts_full)),
        fused_tris=int(len(mesh_native.faces)),
    )

    with open(out_dir / "fusion_report.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    # In browser Pyodide WASM (especially iOS Safari), drop cached float64 PCA matrices (~18 MB)
    # immediately after export so maximum RAM stays free for the manifold-3d gasket build!
    if IS_PYODIDE:
        _BASIS_CACHE.clear()
    gc.collect()
    if progress_cb:
        progress_cb("Webcam 3D face scan complete!", 100)
    return report
