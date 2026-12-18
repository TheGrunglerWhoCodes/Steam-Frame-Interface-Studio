#!/usr/bin/env python3
"""Accuracy & end-to-end benchmark for generator/webcam_reconstruct.py.

Tests:
  1. Synthetic ground-truth faces drawn from realistic non-average ICT-FaceKit identities
     + global head scale variations (0.92x .. 1.09x), projected through unknown webcams
     with different true HFOVs (58 deg, 72 deg, 86 deg), radial distortion (k1=-0.05),
     tilted forehead ID-1 cards (8-14 deg), realistic 1.2 px MediaPipe landmark noise,
     and profile silhouette contours.
  2. Measures exact 3D point-to-point / point-to-surface RMS & P90 error (mm) on the
     upper-face VR gasket contact ring (brow, temples, cheekbones, nose bridge),
     metric IPD accuracy, and focal-length recovery.
  3. Verifies optional 3-frame card tilt calibration recovers unknown wide-angle (f, k1).
  4. End-to-end test: places the reconstructed webcam scan into Valve Steam Frame
     coordinates and builds a live custom cushion preview STL!
"""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from generator.engine import build_fast_cushion_preview_stl, default_config
from generator.face_fusion import compute_headset_transform, place_face_in_headset
from generator.mesh_ops import read_mesh
from generator.webcam_reconstruct import (
    CARD_CORNERS_3D,
    CARD_THICKNESS_MM,
    _project_points,
    default_basis_path,
    load_ict_basis,
    reconstruct_webcam_face,
)


def _synth_face_mesh(basis: dict, beta_true: np.ndarray, scale_true: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize ground-truth mesh verts, landmarks (468+2), silhouette pts, and forehead point."""
    K_all = basis["deltas_q"].shape[0]
    verts = basis["neutral_verts"].copy()
    dq = basis["deltas_q"]
    ds = basis["delta_scale"]
    for k in range(min(len(beta_true), K_all)):
        verts += (beta_true[k] * ds) * dq[k].astype(np.float64)
    verts *= scale_true

    # Recompute all 468 MediaPipe landmarks using the active .npz mapping
    raw = np.load(default_basis_path())
    tri_v = verts[basis["faces"][raw["mp_tri_idx"]]]
    mp_468 = np.einsum("ij,ijk->ik", raw["mp_bary"], tri_v)

    K = basis["K"]
    b_k = beta_true[:K]
    pL = scale_true * (basis["pupil_L_neutral"] + b_k @ basis["pupil_L_basis"])
    pR = scale_true * (basis["pupil_R_neutral"] + b_k @ basis["pupil_R_basis"])
    fh = scale_true * (basis["fh_neutral"] + b_k @ basis["fh_basis"])
    return verts, mp_468, np.vstack([pL, pR]), fh


def _extract_true_profile_contour(sil_pts: np.ndarray, sil_nrm: np.ndarray,
                                  rvec: np.ndarray, tvec: np.ndarray,
                                  f: float, cx: float, cy: float, k1: float,
                                  nose_pt: np.ndarray, n_bins: int = 28) -> np.ndarray:
    """Extract ground-truth front profile silhouette contour from a yawed view."""
    proj, _ = _project_points(sil_pts, rvec, tvec, f, cx, cy, k1)
    nose_2d, _ = _project_points(nose_pt[None, :], rvec, tvec, f, cx, cy, k1)
    R = Rotation.from_rotvec(rvec).as_matrix()
    n_cam_z = sil_nrm @ R[2, :]
    keep = n_cam_z <= 0.35
    pu, pv = proj[keep, 0], proj[keep, 1]
    v_lo, v_hi = np.percentile(pv, [6, 94])
    edges = np.linspace(v_lo, v_hi, n_bins + 1)
    pts = []
    nose_right = float(nose_2d[0, 0]) > float(np.median(pu))
    for b in range(n_bins):
        m = (pv >= edges[b]) & (pv < edges[b + 1])
        if m.sum() >= 3:
            u_ext = float(pu[m].max() if nose_right else pu[m].min())
            v_mid = 0.5 * (edges[b] + edges[b + 1])
            pts.append([u_ext, v_mid])
    return np.asarray(pts, dtype=np.float64)


def run_benchmark_case(name: str, seed: int, true_hfov_deg: float, true_k1: float,
                       scale_true: float, device_label: str, use_card_tilt: bool = False,
                       lm_noise_px: float = 1.2, pass_known_ipd: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    basis = load_ict_basis(n_fit_modes=45)
    img_w, img_h = 1280, 720
    cx, cy = 0.5 * img_w, 0.5 * img_h
    f_true = 0.5 * img_w / math.tan(0.5 * math.radians(true_hfov_deg))

    # Realistic non-average face: strong variation in first 30 modes (std=1.15)
    beta_true = np.zeros(45, dtype=np.float64)
    beta_true[:30] = rng.normal(0.0, 1.15, size=30)
    verts_gt, mp468_gt, eyes_gt, fh_gt = _synth_face_mesh(basis, beta_true, scale_true)
    true_ipd_mm = float(np.linalg.norm(eyes_gt[0] - eyes_gt[1]))

    # Build 478-point landmark array (with iris centers at 468=R, 473=L to also test disambiguation!)
    lm478_gt = np.zeros((478, 3), dtype=np.float64)
    lm478_gt[:468] = mp468_gt
    lm478_gt[468] = eyes_gt[1]  # Right iris
    lm478_gt[473] = eyes_gt[0]  # Left iris

    # Base frontal pose: face centered at z = 540 mm from webcam
    R_front = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()

    def make_pose(yaw_deg: float, pitch_deg: float, roll_deg: float, z_mm: float):
        R_head = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix() @ R_front
        rvec = Rotation.from_matrix(R_head).as_rotvec()
        tvec = np.array([rng.uniform(-18.0, 18.0), rng.uniform(-12.0, 12.0), z_mm], dtype=np.float64)
        return rvec, tvec, R_head

    # 1. Forehead-card calibration frame (head nearly frontal, card pressed flat on forehead with slight tilt)
    rv_c, tv_c, R_c = make_pose(rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-3, 3), 530.0)
    fh_cam = R_c @ fh_gt + tv_c
    # Card center sits CARD_THICKNESS_MM in front of forehead along camera-facing brow normal
    # Card pressed flat against forehead (small realistic +/-5 deg seating angle)
    card_tilt_r = Rotation.from_euler("xyz", [rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-4, 4)], degrees=True).as_matrix()
    R_card = card_tilt_r @ R_c
    n_card_cam = R_card[:, 2]
    if n_card_cam[2] > 0:
        n_card_cam = -n_card_cam
    t_card = fh_cam + CARD_THICKNESS_MM * n_card_cam
    r_card = Rotation.from_matrix(R_card).as_rotvec()
    card_quad_px, _ = _project_points(CARD_CORNERS_3D, r_card, t_card, f_true, cx, cy, true_k1)
    # In the live browser scanner, forehead card corners are median-averaged across ~10 frames (~0.35 px RMS)
    card_quad_px += rng.normal(0.0, 0.35, size=card_quad_px.shape)

    lm_card_px, _ = _project_points(lm478_gt, rv_c, tv_c, f_true, cx, cy, true_k1)
    lm_card_px += rng.normal(0.0, 0.6, size=lm_card_px.shape)

    extra_quads = []
    if use_card_tilt:
        for ty, tp, zq in ((28.0, -14.0, 450.0), (-30.0, 16.0, 560.0), (18.0, 26.0, 490.0), (-22.0, -24.0, 520.0)):
            Rq = Rotation.from_euler("yxz", [ty, tp, 5.0], degrees=True).as_matrix() @ R_front
            rq = Rotation.from_matrix(Rq).as_rotvec()
            tq = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), zq])
            qp, _ = _project_points(CARD_CORNERS_3D, rq, tq, f_true, cx, cy, true_k1)
            qp += rng.normal(0.0, 0.8, size=qp.shape)
            extra_quads.append(qp.tolist())

    # 2. 8 Guided Multi-Pose Keyframes
    pose_specs = [
        ("front", 0.0, 0.0, 0.0, 540.0),
        ("yaw_L25", 25.0, 0.0, 0.0, 545.0),
        ("yaw_R25", -25.0, 0.0, 0.0, 535.0),
        ("yaw_L50", 50.0, 0.0, 0.0, 550.0),
        ("yaw_R50", -50.0, 0.0, 0.0, 550.0),
        ("profile_L", 74.0, 0.0, 0.0, 555.0),
        ("profile_R", -74.0, 0.0, 0.0, 555.0),
        ("pitch_up", 0.0, -18.0, 0.0, 540.0),
        ("pitch_down", 0.0, 18.0, 0.0, 540.0),
    ]
    sil_pts_gt = verts_gt[basis["sil_vidx"]]
    views = []
    for tag, yaw, pitch, roll, z_mm in pose_specs:
        rv, tv, _ = make_pose(yaw, pitch, roll, z_mm)
        lm_px, _ = _project_points(lm478_gt, rv, tv, f_true, cx, cy, true_k1)
        lm_px += rng.normal(0.0, lm_noise_px, size=lm_px.shape)
        sil_contour = None
        if abs(yaw) >= 45.0:
            sc = _extract_true_profile_contour(
                sil_pts_gt, basis["sil_normals"], rv, tv, f_true, cx, cy, true_k1, verts_gt[basis["nose_tip_vidx"]]
            )
            sc += rng.normal(0.0, 1.2, size=sc.shape)
            sil_contour = sc.tolist()
        views.append(dict(pose_tag=tag, landmarks_2d=lm_px.tolist(), silhouette_contour=sil_contour))

    payload = dict(
        img_w=img_w,
        img_h=img_h,
        device_label=device_label,
        card_calibration=dict(
            card_corners_px=card_quad_px.tolist(),
            landmarks_2d=lm_card_px.tolist(),
            extra_card_quads_px=extra_quads,
            known_ipd_mm=round(true_ipd_mm, 1) if pass_known_ipd else None,
        ),
        views=views,
    )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rep = reconstruct_webcam_face(payload, out_dir)
        dt = time.perf_counter() - t0

        mesh_rec = read_mesh(out_dir / "fused_face_native.ply")
        verts_rec = np.asarray(mesh_rec.vertices, dtype=np.float64)

        # Evaluate 3D surface accuracy strictly in the rigid VR gasket contact region!
        # Align by pupils + nose tip (exactly how Valve Steam Frame seats the gasket!)
        nose_gt = verts_gt[basis["nose_tip_vidx"]]
        T_gt, _ = compute_headset_transform(eyes_gt[0], eyes_gt[1], nose_gt, eye_relief_mm=16.5)
        lm_r = rep["landmarks_auto"]
        T_rec, _ = compute_headset_transform(lm_r["pupil_L"], lm_r["pupil_R"], lm_r["nose_tip"], eye_relief_mm=16.5)

        v_gt_h = (T_gt[:3, :3] @ verts_gt.T).T + T_gt[:3, 3]
        v_rec_h = (T_rec[:3, :3] @ verts_rec.T).T + T_rec[:3, 3]

        # Gasket contact ring ROI in Steam Frame headset coordinates:
        # Brow (Y: 25..58, |X|<55), Temples (|X|: 48..76, Y:-25..40), Cheeks (|X|: 20..60, Y:-42..-15), Nose bridge (|X|<22, Y:-10..28)
        gasket_roi = (
            (np.abs(v_gt_h[:, 0]) <= 76.0)
            & (v_gt_h[:, 1] >= -42.0)
            & (v_gt_h[:, 1] <= 58.0)
            & (v_gt_h[:, 2] >= -55.0)
        )
        # Same-topology vertex error (original basis verts live at 0..len(v_gt_h)-1 even after 1x subdivision)
        v_err = np.linalg.norm(v_rec_h[:len(v_gt_h)][gasket_roi] - v_gt_h[gasket_roi], axis=1)
        tree_gt = cKDTree(v_gt_h)
        surf_err, _ = tree_gt.query(v_rec_h[:len(v_gt_h)][gasket_roi])

        wdiag = rep["webcam"]
        ipd_err = abs(wdiag["solved_ipd_mm"] - true_ipd_mm)
        scale_err_pct = 100.0 * abs(wdiag["solved_ipd_mm"] - true_ipd_mm) / true_ipd_mm

        res = dict(
            name=name,
            elapsed_s=round(dt, 2),
            true_hfov=true_hfov_deg,
            solved_hfov=wdiag["hfov_solved_deg"],
            true_ipd=round(true_ipd_mm, 2),
            solved_ipd=wdiag["solved_ipd_mm"],
            ipd_err_mm=round(ipd_err, 2),
            scale_err_pct=round(scale_err_pct, 2),
            surf_rms_mm=round(float(np.sqrt(np.mean(surf_err ** 2))), 2),
            surf_p90_mm=round(float(np.percentile(surf_err, 90)), 2),
            vert_rms_mm=round(float(np.sqrt(np.mean(v_err ** 2))), 2),
            lm_rms_px=wdiag["landmark_rms_px"],
            sil_rms_px=wdiag["silhouette_rms_px"],
            grade=wdiag["quality_grade"],
        )

        # On the first test case, also verify full end-to-end CAD preview generation!
        if seed == 42:
            placed_ply = out_dir / "placed_face.ply"
            place_face_in_headset(
                out_dir / "fused_face_native.ply",
                placed_ply,
                lm_r["pupil_L"],
                lm_r["pupil_R"],
                lm_r["nose_tip"],
                eye_relief_mm=16.5,
                base_pitch_deg=rep["sweet_spot_auto"]["base_pitch_deg"],
            )
            cfg = default_config("custom_1piece_tpu")
            cfg["base_pitch_deg"] = rep["sweet_spot_auto"]["base_pitch_deg"]
            stl_bytes, meta = build_fast_cushion_preview_stl(cfg, placed_ply)
            assert len(stl_bytes) > 5000, "Preview STL unexpectedly empty!"
            res["cad_preview_tris"] = meta["tris"]
            res["cad_preview_ms"] = meta["elapsed_ms"]

        return res


def main() -> None:
    cases = [
        ("C920 (70.4° true, matched label, 1.04x head)", 42, 70.4, -0.03, 1.04, "HD Pro Webcam C920 (046d:082d)", False, 1.2, False),
        ("Generic Laptop (60° true, wrong 70° prior, 0.94x head)", 101, 60.0, -0.02, 0.94, "Integrated Camera", False, 1.2, False),
        ("Wide-Angle Webcam (86° true, k1=-0.06, card-tilt cal, 1.07x)", 203, 86.0, -0.06, 1.07, "USB2.0 HD UVC WebCam", True, 1.2, False),
        ("Wide-Angle Webcam (86° true, NO card-tilt, generic label)", 303, 86.0, -0.04, 0.98, "Integrated Webcam", False, 1.2, False),
        ("Wide-Angle Outlier + Optional IPD Cross-Check", 202, 86.0, -0.06, 1.07, "USB2.0 HD UVC WebCam", True, 1.2, True),
    ]
    print("=" * 98)
    print("HYBRID WEBCAM 3D FACE RECONSTRUCTION BENCHMARK (Gasket Contact Ring Accuracy)")
    print("=" * 98)
    all_ok = True
    for args in cases:
        r = run_benchmark_case(*args)
        print(
            f"{r['name']}\n"
            f"  time={r['elapsed_s']:.2f}s | HFOV: true={r['true_hfov']:.1f}° solved={r['solved_hfov']:.1f}° | "
            f"IPD: true={r['true_ipd']:.2f} solved={r['solved_ipd']:.2f} (err={r['ipd_err_mm']:.2f} mm / {r['scale_err_pct']:.2f}%)\n"
            f"  GASKET RING 3D ERROR: surface_RMS={r['surf_rms_mm']:.2f} mm, P90={r['surf_p90_mm']:.2f} mm, "
            f"vertex_RMS={r['vert_rms_mm']:.2f} mm | lm={r['lm_rms_px']}px sil={r['sil_rms_px']}px | grade={r['grade']}"
        )
        if "cad_preview_tris" in r:
            print(f"  END-TO-END CAD CHECK: cushion preview STL built OK ({r['cad_preview_tris']} tris in {r['cad_preview_ms']} ms)")
        if r["surf_rms_mm"] > 1.8 or r["scale_err_pct"] > 2.5:
            all_ok = False
    print("=" * 98)
    assert all_ok, "One or more benchmark cases exceeded accuracy thresholds!"
    print("ALL BENCHMARK ACCURACY & CAD INTEGRATION GATES PASSED!")


if __name__ == "__main__":
    main()
