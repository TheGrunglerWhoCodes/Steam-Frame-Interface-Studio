#!/usr/bin/env python3
"""Build the compact CC-BY-4.0 FLAME 2023 Open PCA basis for in-browser webcam scanning.

Reads Max Planck Institute's `flame2023_Open.pkl` (CC-BY-4.0), official
`mediapipe_landmark_embedding.npz` (105 exact FLAME<->MediaPipe barycentric
landmarks), and MediaPipe's `canonical_face_model.obj` (Apache-2.0), strips
interior eyeball rear hemispheres and occluded eye-socket/inner-lip walls so
cross-sections are razor-clean, computes exact cornea-front UV-sphere pole
pupil landmarks, maps all 468 MediaPipe landmarks onto FLAME's exterior skin
surface (preserving all 105 official FLAME landmarks verbatim), and writes a
compact (~1.3 MB) `.npz` bundle to:
    `generator/assets/webcam_scanner/flame_face_basis.npz`

Usage:
    .venv/bin/python generator/build_flame_basis.py \
        --flame-pkl /tmp/flame_src/extracted/flame2023_Open.pkl \
        --mp-emb /tmp/flame_src/mediapipe_landmark_embedding.npz \
        --mp-obj /tmp/flame_src/canonical_face_model.obj \
        --modes 80
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import RBFInterpolator

from generator.build_webcam_basis import _closest_point_on_triangles, _rigid_umeyama
from generator.mesh_ops import RaycastingScene, SimpleMesh

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "generator" / "assets" / "webcam_scanner"

# Perimeter MediaPipe indices (forehead hairline, temples, cheeks, jaw, chin)
# used as smooth non-rigid surface anchors in addition to the 105 official FLAME landmarks
_MP_PERIMETER = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    151, 9, 8, 108, 69, 104, 68, 337, 299, 333, 298,
    50, 101, 123, 116, 147, 187, 205, 175, 199, 200, 18,
    280, 330, 352, 345, 376, 411, 425,
]

FLAME_LICENSE_TEXT = """\
FLAME 2023 Open - License & Attribution Notice
==============================================

The compact parametric facial shape basis bundled in `flame_face_basis.npz`
is derived from the FLAME 2023 Open 3D head model provided by the Max Planck
Institute for Intelligent Systems (MPI-IS).

License:
  Creative Commons Attribution 4.0 International (CC-BY-4.0)
  https://creativecommons.org/licenses/by/4.0/
  https://flame.is.tue.mpg.de/modellicense.html

Required Citation:
  T. Li, T. Bolkart, M. J. Black, H. Li, and J. Romero,
  "Learning a model of facial shape and expression from 4D scans,"
  ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.
  Project page: http://flame.is.tue.mpg.de

Modifications made for Steam Frame Interface Studio:
  - Extracted the neutral head template (`v_template`) and top 80 identity
    PCA shape components (`shapedirs[:, :, :80]`, >98.4% identity variance),
    converted from meters to millimeters, translated so mid-eye sits at
    (0, 35, 85) mm, and int16-quantized (<0.002 mm precision) for compact
    client-side browser RAM execution.
  - Removed rear eyeball hemispheres and occluded interior eye-socket back
    walls while preserving front cornea caps for clean VR cross-sectioning.
  - Embedded MediaPipe 468 barycentric landmark correspondences using the
    official FLAME MediaPipe 105-landmark embedding plus smooth surface
    interpolation for outer forehead/temple/cheek/jaw landmarks.
"""


def _load_flame_pkl(pkl_path: Path) -> dict:
    with open(pkl_path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def build_flame_basis(
    flame_pkl: Path,
    mp_emb_path: Path,
    mp_obj_path: Path,
    n_modes: int = 80,
    out_dir: Path = OUT_DIR,
    diag_dir: Path | None = None,
) -> Path:
    raw = _load_flame_pkl(flame_pkl)
    v_full = np.asarray(raw["v_template"], dtype=np.float64) * 1000.0  # m -> mm
    faces_full = np.asarray(raw["f"], dtype=np.int32)
    weights = np.asarray(raw["weights"], dtype=np.float64)
    J_full = np.asarray(raw["J"], dtype=np.float64) * 1000.0
    sd_full = np.asarray(raw["shapedirs"], dtype=np.float64)[:, :, :n_modes] * 1000.0  # (5023, 3, K)
    deltas_full = np.transpose(sd_full, (2, 0, 1))  # (K, 5023, 3)

    # Canonical translation: place mid-eye joint center at [0.0, 35.0, 85.0] mm
    # (matches Steam Frame / ICT canonical coordinates with zero rotation distortion)
    mid_eye = 0.5 * (J_full[3] + J_full[4])
    t_can = np.array([0.0, 35.0, 85.0], dtype=np.float64) - mid_eye
    v0_full = v_full + t_can
    J_can = J_full + t_can

    # 1. Separate skin vs L/R eyeball triangles via FLAME LBS joint weights
    is_eye_L_v = weights[:, 3] > 0.5
    is_eye_R_v = weights[:, 4] > 0.5
    is_eye_v = is_eye_L_v | is_eye_R_v
    is_eye_f = is_eye_v[faces_full].any(axis=1)
    assert not (is_eye_v[faces_full].any(axis=1) & (~is_eye_v[faces_full]).any(axis=1)).any(), (
        "Unexpected mixed skin/eyeball triangle in FLAME!"
    )

    skin_f_orig_idx = np.where(~is_eye_f)[0]
    eye_f_orig_idx = np.where(is_eye_f)[0]
    sf = faces_full[skin_f_orig_idx]
    ef = faces_full[eye_f_orig_idx]

    # 2. Identify exact front cornea UV-sphere poles (valence == 32, max Z) on L & R eyeballs
    def _find_cornea_pole(eye_v_mask: np.ndarray) -> int:
        ev = np.where(eye_v_mask)[0]
        ef_sub = faces_full[np.isin(faces_full, ev).all(axis=1)]
        vals = np.bincount(ef_sub.ravel(), minlength=len(v0_full))
        # UV sphere has exactly 2 poles with max valence (~32); pick the front (+Z) pole
        max_val = int(vals[ev].max())
        poles = ev[vals[ev] >= max_val - 2]
        front_pole = int(poles[np.argmax(v0_full[poles, 2])])
        return front_pole

    pole_L_full = _find_cornea_pole(is_eye_L_v)
    pole_R_full = _find_cornea_pole(is_eye_R_v)
    pupil_L_neutral = v0_full[pole_L_full].copy()
    pupil_R_neutral = v0_full[pole_R_full].copy()
    pupil_L_basis = deltas_full[:, pole_L_full, :].copy()
    pupil_R_basis = deltas_full[:, pole_R_full, :].copy()
    ipd_neutral = float(np.linalg.norm(pupil_L_neutral - pupil_R_neutral))
    print(
        f"FLAME cornea poles: L=v[{pole_L_full}] {np.round(pupil_L_neutral, 2)}, "
        f"R=v[{pole_R_full}] {np.round(pupil_R_neutral, 2)}, neutral_IPD={ipd_neutral:.2f} mm"
    )

    # 3. Keep strictly front cornea caps sealing the eyelid openings (strip rear eyeball spheres)
    ec = v0_full[ef].mean(axis=1)
    en = np.cross(v0_full[ef[:, 1]] - v0_full[ef[:, 0]], v0_full[ef[:, 2]] - v0_full[ef[:, 0]])
    en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-9)
    # Eyeball radius ~13.15 mm centered at J_can[3/4].z = 85.0 -> front cornea cap Z > 92.5, n_z > 0.58
    ef_front = ef[(ec[:, 2] > 92.0) & (en[:, 2] > 0.55)]
    tm_e = trimesh.Trimesh(vertices=v0_full, faces=ef_front, process=False)
    e_comps = trimesh.graph.connected_components(tm_e.face_adjacency, nodes=np.arange(len(ef_front)))
    big_eye = np.concatenate([c for c in e_comps if len(c) >= 30])
    big_eye.sort()
    ef_clean = ef_front[big_eye]

    # 4. Load official 105 FLAME<->MediaPipe barycentric landmarks before skin pruning
    emb = np.load(mp_emb_path)
    off_f_idx = emb["lmk_face_idx"].astype(np.int32)
    off_bary = emb["lmk_b_coords"].astype(np.float64)
    off_mp_idx = emb["landmark_indices"].astype(np.int32)
    off_pos_3d = np.einsum("ij,ijk->ik", off_bary, v0_full[faces_full[off_f_idx]])
    protected_orig_faces = set(int(i) for i in off_f_idx)

    # 5. Strip occluded interior eye-socket back walls & inner-lip pocket from skin mesh
    #    using outward radial raycast from deep head center O=(0, 20, 20)
    f_comb = np.vstack([sf, ef_clean])
    sc = v0_full[sf].mean(axis=1)
    O = np.array([0.0, 20.0, 20.0], dtype=np.float64)
    vec = sc - O[None, :]
    u = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
    scene = RaycastingScene.from_mesh(SimpleMesh(v0_full, f_comb))
    ans = scene.cast_rays(np.hstack([sc + 1.0 * u, u]).astype(np.float32))
    scene.close()
    t_hit = ans["t_hit"]

    # Only prune genuinely interior eye-socket/inner-lip triangles in the front face core
    # (never touch outer nose/nostrils, ears |X|>60, or protected official landmark faces)
    is_protected = np.array([int(orig_i) in protected_orig_faces for orig_i in skin_f_orig_idx], dtype=bool)
    is_interior = (
        np.isfinite(t_hit)
        & (t_hit < 120.0)
        & (np.abs(sc[:, 0]) < 56.0)
        & (sc[:, 2] > 50.0)
        & (sc[:, 1] > -55.0)
        & (sc[:, 1] < 55.0)
        # Protect outer nostrils / alar base around nose tip
        & ~((np.abs(sc[:, 0]) < 22.0) & (sc[:, 1] > -22.0) & (sc[:, 1] < 18.0) & (sc[:, 2] > 105.0))
        & (~is_protected)
    )
    sf_keep_mask = ~is_interior
    sf_clean = sf[sf_keep_mask]
    sf_clean_orig_idx = skin_f_orig_idx[sf_keep_mask]

    # Drop any tiny disconnected floating interior fragments (< 100 tris)
    tm_s = trimesh.Trimesh(vertices=v0_full, faces=sf_clean, process=False)
    comps = trimesh.graph.connected_components(tm_s.face_adjacency, nodes=np.arange(len(sf_clean)))
    big_skin = np.concatenate([c for c in comps if len(c) >= 100])
    big_skin.sort()
    sf_clean = sf_clean[big_skin]
    sf_clean_orig_idx = sf_clean_orig_idx[big_skin]

    n_skin_tris = len(sf_clean)
    faces_new_oldv = np.vstack([sf_clean, ef_clean])

    # Build map from original FLAME face index -> new compacted face index (for official 105 landmarks)
    orig_f_to_new = {int(orig_i): new_i for new_i, orig_i in enumerate(sf_clean_orig_idx)}
    missing_off = [int(i) for i in off_f_idx if int(i) not in orig_f_to_new]
    assert not missing_off, f"Official FLAME landmark faces were unexpectedly pruned: {missing_off}"

    # Compact vertex array & PCA deltas
    used_v = np.unique(faces_new_oldv)
    old_to_new = np.full(len(v0_full), -1, dtype=np.int32)
    old_to_new[used_v] = np.arange(len(used_v), dtype=np.int32)

    v0 = v0_full[used_v].astype(np.float64)
    faces = old_to_new[faces_new_oldv].astype(np.int32)
    deltas = deltas_full[:, used_v, :].astype(np.float64)
    print(
        f"Cleaned FLAME shell: {len(v0_full)}->{len(v0)} verts, "
        f"{len(faces_full)}->{len(faces)} tris (skin={n_skin_tris}, eye_caps={len(ef_clean)}, "
        f"stripped_interior_skin={int(is_interior.sum())})"
    )

    # 6. Map ALL 468 MediaPipe landmarks onto FLAME's exterior skin triangles:
    #    - Stage A: Umeyama rigid similarity from MediaPipe canonical -> FLAME on 105 official landmarks
    #    - Stage B: Smooth TPS anchored on 105 official landmarks + projected facial perimeter landmarks
    #               (front-face subset only so jaw/temples never jump to ears or neck)
    #    - Stage C: Project all 468 onto clean FLAME skin triangles, then lock all 105 official landmarks
    #               to their EXACT official FLAME barycentric coordinates!
    mp_mesh = trimesh.load(mp_obj_path, process=False)
    v_mp = np.asarray(mp_mesh.vertices, dtype=np.float64) * 10.0  # cm -> mm

    s_u, R_u, t_u = _rigid_umeyama(v_mp[off_mp_idx], off_pos_3d)
    v_mp_rig = s_u * (v_mp @ R_u.T) + t_u

    # Restrict perimeter projection targets to FLAME's anterior face skin (exclude ears & lower neck)
    skin_c = v0[faces[:n_skin_tris]].mean(axis=1)
    skin_n = np.cross(
        v0[faces[:n_skin_tris, 1]] - v0[faces[:n_skin_tris, 0]],
        v0[faces[:n_skin_tris, 2]] - v0[faces[:n_skin_tris, 0]],
    )
    skin_n /= np.maximum(np.linalg.norm(skin_n, axis=1, keepdims=True), 1e-9)
    front_face_mask = (
        (skin_c[:, 2] >= 28.0)
        & (skin_c[:, 1] >= -92.0)
        & (skin_c[:, 1] <= 115.0)
        & (np.abs(skin_c[:, 0]) <= 80.0)
        & (skin_n[:, 2] > -0.15)
    )
    front_face_tris = faces[:n_skin_tris][front_face_mask]

    # Iterative damped TPS + perimeter surface relaxation (2 passes)
    perim_ids = np.array([i for i in _MP_PERIMETER if i not in set(off_mp_idx.tolist())], dtype=np.int32)
    v_mp_cur = v_mp_rig.copy()
    for it in range(2):
        p_tri, p_bary, _ = _closest_point_on_triangles(v_mp_cur[perim_ids], v0, front_face_tris)
        p_dst = np.einsum("ij,ijk->ik", p_bary, v0[front_face_tris[p_tri]])
        # Keep smooth lateral/vertical alignment while snapping onto FLAME's true outer contour
        anc_src = np.vstack([v_mp_rig[off_mp_idx], v_mp_rig[perim_ids]])
        anc_dst = np.vstack([off_pos_3d, p_dst])
        rbf = RBFInterpolator(anc_src, anc_dst - anc_src, kernel="thin_plate_spline", smoothing=12.0 if it == 0 else 6.0)
        v_mp_cur = v_mp_rig + rbf(v_mp_rig)

    # Snap all 468 warped landmarks onto FLAME's anterior face triangles (indices into full faces[:n_skin_tris])
    front_face_global_idx = np.where(front_face_mask)[0].astype(np.int32)
    sub_tri, mp_bary, snap_dists = _closest_point_on_triangles(v_mp_cur, v0, front_face_tris)
    mp_tri_idx = front_face_global_idx[sub_tri].astype(np.int32)

    # Overwrite all 105 official FLAME<->MediaPipe landmarks with their EXACT official triangle & barycentric coords
    for j in range(len(off_mp_idx)):
        mp_id = int(off_mp_idx[j])
        mp_tri_idx[mp_id] = int(orig_f_to_new[int(off_f_idx[j])])
        mp_bary[mp_id] = off_bary[j].astype(np.float32)

    snapped_pos = np.einsum("ij,ijk->ik", mp_bary.astype(np.float64), v0[faces[mp_tri_idx]])
    off_err = np.linalg.norm(snapped_pos[off_mp_idx] - off_pos_3d, axis=1)
    print(
        f"Official 105 MP landmarks exact check: max_err={off_err.max():.6f} mm | "
        f"All 468 snap dist: median={np.median(snap_dists):.2f} mm, p95={np.percentile(snap_dists, 95):.2f} mm"
    )

    # Exact nose tip vertex closest to official MediaPipe #4 nose tip
    nose_pos = snapped_pos[4]
    skin_verts_idx = np.unique(faces[:n_skin_tris])
    nose_tip_vidx = int(skin_verts_idx[int(np.argmin(np.linalg.norm(v0[skin_verts_idx] - nose_pos, axis=1)))])
    print(
        f"Nose tip: official MP#4={np.round(nose_pos, 2)}, "
        f"nearest skin v[{nose_tip_vidx}]={np.round(v0[nose_tip_vidx], 2)}"
    )

    # 7. Build silhouette-eligible skin vertices (clean forehead/brow/nose/cheek/temple band)
    sv = v0[skin_verts_idx]
    sil_mask = (sv[:, 1] >= -45.0) & (sv[:, 1] <= 118.0) & (sv[:, 2] >= 5.0) & (np.abs(sv[:, 0]) <= 105.0)
    sil_vidx = skin_verts_idx[sil_mask]
    vox = np.floor(v0[sil_vidx] / 5.5).astype(np.int32)
    _, uniq_i = np.unique(vox, axis=0, return_index=True)
    sil_vidx = np.sort(sil_vidx[uniq_i]).astype(np.int32)
    print(f"Silhouette skin points: {len(sil_vidx)}")

    # 8. Quantize PCA deltas cleanly as int16 (precision < 0.002 mm)
    max_abs = float(np.max(np.abs(deltas)))
    delta_scale = max_abs / 32760.0
    deltas_q = np.round(deltas / delta_scale).astype(np.int16)
    max_q_err = float(np.max(np.abs(deltas_q.astype(np.float64) * delta_scale - deltas)))
    print(f"Quantization max_abs={max_abs:.3f} mm, scale={delta_scale:.6f} mm, max_err={max_q_err:.5f} mm")

    # 9. Save compressed .npz + CC-BY-4.0 license/attribution file
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "flame_face_basis.npz"
    np.savez_compressed(
        out_npz,
        neutral_verts=v0.astype(np.float32),
        faces=faces.astype(np.int32),
        n_skin_tris=np.int32(n_skin_tris),
        deltas_q=deltas_q,
        delta_scale=np.float32(delta_scale),
        mp_tri_idx=mp_tri_idx.astype(np.int32),
        mp_bary=mp_bary.astype(np.float32),
        pupil_L_neutral=pupil_L_neutral.astype(np.float32),
        pupil_R_neutral=pupil_R_neutral.astype(np.float32),
        pupil_L_basis=pupil_L_basis.astype(np.float32),
        pupil_R_basis=pupil_R_basis.astype(np.float32),
        nose_tip_vidx=np.int32(nose_tip_vidx),
        sil_vidx=sil_vidx.astype(np.int32),
    )

    lic_path = out_dir / "FLAME2023_OPEN_LICENSE.txt"
    lic_path.write_text(FLAME_LICENSE_TEXT, encoding="utf-8")

    mb = out_npz.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_npz} ({mb:.2f} MB) and {lic_path.name}")

    if diag_dir is not None:
        _render_diagnostics(diag_dir, v0, faces, n_skin_tris, snapped_pos, pupil_L_neutral, pupil_R_neutral)

    return out_npz


def _render_diagnostics(
    diag_dir: Path,
    v0: np.ndarray,
    faces: np.ndarray,
    n_skin_tris: int,
    mp_pos: np.ndarray,
    pupil_L: np.ndarray,
    pupil_R: np.ndarray,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from generator.webcam_reconstruct import _LM_TIER_A, _LM_TIER_B, _LM_TIER_C

    diag_dir.mkdir(parents=True, exist_ok=True)
    tm = trimesh.Trimesh(vertices=v0, faces=faces, process=False)

    # 1. Clean 3-panel cross-section check
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0f172a")
    specs = [
        ("Center Brow (X = 0)", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)"),
        ("Horizontal Eye (Y = 35)", [0.0, 35.0, 0.0], [0.0, 1.0, 0.0], (0, 2), "X (mm)", "Z (mm)"),
        (f"Left Pupil (X = +{pupil_L[0]:.1f})", [pupil_L[0], 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)"),
    ]
    for ax, (title, orig, norm, (i0, i1), xl, yl) in zip(axes, specs):
        ax.set_facecolor("#1e293b")
        sec = tm.section(plane_origin=orig, plane_normal=norm)
        if sec is not None:
            for ent in sec.entities:
                pts = sec.vertices[ent.points]
                ax.plot(pts[:, i0], pts[:, i1], color="#fb7185", lw=1.6)
        ax.set_title(title, color="white", fontsize=11)
        ax.set_xlabel(xl, color="#cbd5e1")
        ax.set_ylabel(yl, color="#cbd5e1")
        ax.tick_params(colors="#94a3b8")
        ax.set_aspect("equal", "box")
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(diag_dir / "flame_clean_slices.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Zoomed eye-pole & cornea alignment check
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="#0f172a")
    for ax, (title, p_ctr, eye_lms, x_sign) in zip(
        axes,
        [
            ("Right Eye (Wearer R, -X)", pupil_R, [33, 133, 159, 145, 160, 158, 153, 144], -1),
            ("Left Eye (Wearer L, +X)", pupil_L, [362, 263, 386, 374, 385, 387, 373, 380], +1),
        ],
    ):
        ax.set_facecolor("#1e293b")
        # Plot eye cap triangles
        ef = faces[n_skin_tris:]
        ec = v0[ef].mean(axis=1)
        side_ef = ef[(ec[:, 0] * x_sign) > 0]
        for tri in side_ef:
            pts = v0[np.append(tri, tri[0])]
            ax.plot(pts[:, 0], pts[:, 1], color="#94a3b8", lw=0.6, alpha=0.7)
        # Plot nearby skin edges
        sf = faces[:n_skin_tris]
        sc = v0[sf].mean(axis=1)
        near_sf = sf[(np.abs(sc[:, 0] - p_ctr[0]) < 24) & (np.abs(sc[:, 1] - p_ctr[1]) < 16) & (sc[:, 2] > 75)]
        for tri in near_sf:
            pts = v0[np.append(tri, tri[0])]
            ax.plot(pts[:, 0], pts[:, 1], color="#f8fafc", lw=0.4, alpha=0.35)
        ax.scatter(mp_pos[eye_lms, 0], mp_pos[eye_lms, 1], c="#22c55e", s=36, zorder=5, label="Official Eye LMs")
        ax.scatter([p_ctr[0]], [p_ctr[1]], c="#38bdf8", s=90, marker="o", edgecolors="white", zorder=6, label="Cornea Pole Pupil")
        ax.set_title(title, color="white")
        ax.set_xlim(p_ctr[0] - 24, p_ctr[0] + 24)
        ax.set_ylim(p_ctr[1] - 16, p_ctr[1] + 16)
        ax.set_aspect("equal", "box")
        ax.tick_params(colors="#94a3b8")
        ax.legend(facecolor="#0f172a", labelcolor="white", fontsize=8)
    fig.tight_layout()
    fig.savefig(diag_dir / "flame_eye_poles.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Front + Right-Side MediaPipe 468 landmark verification overlay
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), facecolor="#0f172a")
    front_v = v0[v0[:, 2] > 20.0]
    fh_mask = (np.abs(v0[:, 0]) <= 24.0) & (v0[:, 1] >= 54.0) & (v0[:, 1] <= 86.0) & (v0[:, 2] >= 80.0)
    for ax, (i0, i1, title, xl, yl) in zip(
        axes,
        [
            (0, 1, "FLAME Front View (X vs Y)", "X (mm)", "Y (mm)"),
            (2, 1, "FLAME Side View (Z vs Y)", "Z (mm)", "Y (mm)"),
        ],
    ):
        ax.set_facecolor("#1e293b")
        ax.scatter(front_v[:, i0], front_v[:, i1], c="#475569", s=3, alpha=0.45)
        ax.scatter(v0[fh_mask, i0], v0[fh_mask, i1], c="#e879f9", s=26, label="Card Forehead Patch", zorder=4)
        ax.scatter(mp_pos[_LM_TIER_C, i0], mp_pos[_LM_TIER_C, i1], c="#facc15", s=24, label="Tier C (Jaw/Chin)", zorder=5)
        ax.scatter(mp_pos[_LM_TIER_B, i0], mp_pos[_LM_TIER_B, i1], c="#38bdf8", s=24, label="Tier B (Forehead/Temple/Cheek)", zorder=6)
        ax.scatter(mp_pos[_LM_TIER_A, i0], mp_pos[_LM_TIER_A, i1], c="#22c55e", s=26, label="Tier A (Eyes/Brows/Nose)", zorder=7)
        ax.scatter([pupil_L[i0], pupil_R[i0]], [pupil_L[i1], pupil_R[i1]], c="#f43f5e", s=65, marker="x", lw=2, label="Pupils", zorder=8)
        # Annotate key landmarks
        for lid in (10, 151, 168, 4, 2, 152, 175, 127, 356, 234, 454):
            ax.annotate(str(lid), (mp_pos[lid, i0], mp_pos[lid, i1]), color="white", fontsize=7, xytext=(2, 2), textcoords="offset points")
        ax.set_title(title, color="white")
        ax.set_xlabel(xl, color="#cbd5e1")
        ax.set_ylabel(yl, color="#cbd5e1")
        ax.tick_params(colors="#94a3b8")
        ax.set_aspect("equal", "box")
        ax.grid(True, alpha=0.2)
        ax.legend(facecolor="#0f172a", labelcolor="white", fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(diag_dir / "flame_mp_landmarks.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved FLAME diagnostics to {diag_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flame-pkl", type=Path, default=Path("/tmp/flame_src/extracted/flame2023_Open.pkl"))
    ap.add_argument("--mp-emb", type=Path, default=Path("/tmp/flame_src/mediapipe_landmark_embedding.npz"))
    ap.add_argument("--mp-obj", type=Path, default=Path("/tmp/flame_src/canonical_face_model.obj"))
    ap.add_argument("--modes", type=int, default=80)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--diag-dir", type=Path, default=Path("/tmp/flame_src/diag"))
    args = ap.parse_args()
    build_flame_basis(
        flame_pkl=args.flame_pkl,
        mp_emb_path=args.mp_emb,
        mp_obj_path=args.mp_obj,
        n_modes=args.modes,
        out_dir=args.out_dir,
        diag_dir=args.diag_dir,
    )


if __name__ == "__main__":
    main()
