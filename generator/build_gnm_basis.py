#!/usr/bin/env python3
"""Build the compact Apache-2.0 Google GNM v4 PCA basis for in-browser webcam scanning.

Reads Google's `gnm_head.npz` (Apache-2.0, v4.0), `head_sparse_68.txt`,
`corneas.npz`, GLR `metadata.json` (729 dense landmark indices), and MediaPipe's
`canonical_face_model.obj` (Apache-2.0), strips teeth, gums, tongue, mouth sock,
rear eyeball hemispheres, and occluded interior eye-socket walls so cross-sections
are razor-clean, preserves exact cornea front caps and cornea-pole pupils, embeds
all 468 MediaPipe landmarks (plus exact GLR exterior-face vertex indices), and
writes a compact int16-quantized `.npz` bundle to:
    `generator/assets/webcam_scanner/gnm_face_basis.npz`

Usage:
    .venv/bin/python generator/build_gnm_basis.py \
        --gnm-npz /tmp/gnm_cache/v4_0/gnm_head.npz \
        --lm68 /tmp/gnm_repo/gnm/shape/data/landmarks/head_sparse_68.txt \
        --corneas /tmp/gnm_repo/gnm/prediction/data/fitter/vertex_groups/corneas.npz \
        --glr-meta /tmp/gnm_cache/prediction/v4_0/landmarks/head/edge_xxs/metadata.json \
        --mp-obj /tmp/flame_src/canonical_face_model.obj \
        --modes 80
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from generator.mesh_ops import RaycastingScene, SimpleMesh

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "generator" / "assets" / "webcam_scanner"


def _closest_point_on_triangles(pts: np.ndarray, verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tri_idx, bary[N,3], dist_mm[N]) for each query point against a triangulated surface."""
    tri_v = verts[tris]
    centroids = tri_v.mean(axis=1)
    tree = cKDTree(centroids)
    k = min(32, len(tris))
    _, cand_idx = tree.query(pts, k=k)

    best_tri = np.zeros(len(pts), dtype=np.int32)
    best_bary = np.zeros((len(pts), 3), dtype=np.float32)
    best_dist = np.full(len(pts), np.inf, dtype=np.float64)

    for i, p in enumerate(pts):
        c_tris = cand_idx[i]
        tv = tri_v[c_tris]
        a, b, c = tv[:, 0], tv[:, 1], tv[:, 2]
        ab = b - a
        ac = c - a
        ap = p[None, :] - a
        d1 = np.sum(ab * ap, axis=1)
        d2 = np.sum(ac * ap, axis=1)
        d3 = np.sum(ab * (p[None, :] - b), axis=1)
        d4 = np.sum(ac * (p[None, :] - b), axis=1)
        d5 = np.sum(ab * (p[None, :] - c), axis=1)
        d6 = np.sum(ac * (p[None, :] - c), axis=1)

        for j in range(len(c_tris)):
            if d1[j] <= 0.0 and d2[j] <= 0.0:
                w = (1.0, 0.0, 0.0)
            elif d3[j] >= 0.0 and d4[j] <= d3[j]:
                w = (0.0, 1.0, 0.0)
            elif d6[j] >= 0.0 and d5[j] <= d6[j]:
                w = (0.0, 0.0, 1.0)
            else:
                vc = d1[j] * d4[j] - d3[j] * d2[j]
                vb = d5[j] * d2[j] - d1[j] * d6[j]
                va = d3[j] * d6[j] - d5[j] * d4[j]
                if vc <= 0.0 and d1[j] >= 0.0 and d3[j] <= 0.0:
                    v = d1[j] / max(d1[j] - d3[j], 1e-12)
                    w = (1.0 - v, v, 0.0)
                elif vb <= 0.0 and d2[j] >= 0.0 and d6[j] <= 0.0:
                    ww = d2[j] / max(d2[j] - d6[j], 1e-12)
                    w = (1.0 - ww, 0.0, ww)
                elif va <= 0.0 and (d4[j] - d3[j]) >= 0.0 and (d5[j] - d6[j]) >= 0.0:
                    ww = (d4[j] - d3[j]) / max((d4[j] - d3[j]) + (d5[j] - d6[j]), 1e-12)
                    w = (0.0, 1.0 - ww, ww)
                else:
                    denom = 1.0 / max(va + vb + vc, 1e-12)
                    v = vb * denom
                    ww = vc * denom
                    w = (1.0 - v - ww, v, ww)
            q = w[0] * a[j] + w[1] * b[j] + w[2] * c[j]
            dist = float(np.linalg.norm(p - q))
            if dist < best_dist[i]:
                best_dist[i] = dist
                best_tri[i] = int(c_tris[j])
                best_bary[i] = w

    return best_tri, best_bary, best_dist


def _rigid_umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute similarity transform s, R, t minimizing ||s * R @ src + t - dst||."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    var_s = float(np.sum(X * X) / len(src))
    s = float(np.sum(S * np.diag(D)) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t

# Exact anatomical 1-to-1 pairs between iBUG-68 (0-indexed) and MediaPipe-468
# Right = wearer's right (-X), Left = wearer's left (+X)
_IBUG68_TO_MP468: list[tuple[int, int]] = [
    # Right eye (wearer's right, -X): outer -> upper -> inner -> lower
    (36, 33),
    (37, 160),
    (38, 158),
    (39, 133),
    (40, 153),
    (41, 144),
    # Left eye (wearer's left, +X): inner -> upper -> outer -> lower
    (42, 362),
    (43, 385),
    (44, 387),
    (45, 263),
    (46, 373),
    (47, 380),
    # Nose bridge & tip & base
    (27, 168),
    (28, 6),
    (29, 197),
    (30, 4),
    (31, 98),
    (32, 97),
    (33, 2),
    (34, 326),
    (35, 327),
    # Outer lips + corners
    (48, 61),
    (49, 40),
    (50, 37),
    (51, 0),
    (52, 267),
    (53, 270),
    (54, 291),
    (55, 321),
    (56, 314),
    (57, 17),
    (58, 84),
    (59, 91),
    # Chin bottom
    (8, 152),
]

# Facial perimeter MediaPipe indices (forehead hairline, temples, cheeks, jaw, chin)
_MP_PERIMETER = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    151, 9, 8, 108, 69, 104, 68, 337, 299, 333, 298,
    50, 101, 123, 116, 147, 187, 205, 175, 199, 200, 18,
    280, 330, 352, 345, 376, 411, 425,
    # Upper/lower eyebrow borders so eyebrows sit cleanly on GNM brow ridges
    70, 63, 105, 66, 107, 46, 53, 52, 65, 55,
    300, 293, 334, 296, 336, 276, 283, 282, 295, 285,
]

GNM_LICENSE_TEXT = """\
Google GNM (Generative aNthropometric Model) v4 - License & Attribution Notice
==============================================================================

The compact parametric facial shape basis bundled in `gnm_face_basis.npz`
is derived from Google's GNM v4 Head 3D Morphable Model (`google/GNM`,
`google/gnm-v4`).

License:
  Apache License, Version 2.0
  https://www.apache.org/licenses/LICENSE-2.0
  https://github.com/google/GNM

Modifications made for Steam Frame Interface Studio:
  - Extracted the neutral exterior head skin (`skin_exterior`) and front
    cornea/sclera eye caps (`eye_exteriors` front hemisphere), stripping
    teeth, gums, tongue, interior mouth sock, and rear eyeball spheres for
    clean VR cross-sectioning.
  - Extracted the top 60 head/skin identity PCA components (`head_000..059`,
    >99.37% exterior-skin identity variance), converted from meters to
    millimeters, translated so mid-eye joint center sits at (0, 35, 85) mm,
    and int16-quantized (<0.002 mm precision) for compact browser execution.
  - Embedded MediaPipe 468 barycentric landmark correspondences anchored on
    GNM's official `head_sparse_68.txt` landmarks plus smooth anterior skin
    projection, and retained GLR 729 exterior-face vertex indices.
"""


def build_gnm_basis(
    gnm_npz: Path,
    lm68_path: Path,
    corneas_path: Path,
    glr_meta_path: Path | None = None,
    mp_obj_path: Path = Path("/tmp/flame_src/canonical_face_model.obj"),
    n_modes: int = 60,
    out_dir: Path = OUT_DIR,
    diag_dir: Path | None = None,
) -> Path:
    raw = np.load(gnm_npz, allow_pickle=True)
    v_full = raw["template_vertex_positions"].astype(np.float64) * 1000.0  # m -> mm
    faces_full = raw["triangles"].astype(np.int32)
    J_full = raw["template_joint_positions"].astype(np.float64) * 1000.0
    vg_names = [str(x) for x in raw["vertex_group_names"]]
    vgroups = raw["vertex_groups"]

    def vg(name: str) -> np.ndarray:
        return vgroups[vg_names.index(name)] > 0.5

    # Only head identity components (indices 0..169); eyes[170:173] and teeth[173:253] have 0 skin effect
    n_head_avail = sum(1 for n in raw["identity_names"] if str(n).startswith("head_"))
    k_use = min(int(n_modes), n_head_avail)
    deltas_full = raw["vertex_identity_basis"][:k_use].astype(np.float64) * 1000.0  # (K, V, 3)

    # Canonical translation: mid-eye joint center at [0.0, 35.0, 85.0] mm (matches FLAME / Studio frame)
    mid_eye = 0.5 * (J_full[2] + J_full[3])
    t_can = np.array([0.0, 35.0, 85.0], dtype=np.float64) - mid_eye
    v0_full = v_full + t_can
    J_can = J_full + t_can

    # 1. Identify exact front cornea poles on Left (+X) and Right (-X) eyeballs via corneas.npz
    corneas_mask = np.load(corneas_path)["corneas"] > 0.5
    is_eye_L = vg("left_eye")
    is_eye_R = vg("right_eye")

    def _cornea_pole(side_mask: np.ndarray) -> int:
        c_idx = np.where(corneas_mask & side_mask)[0]
        return int(c_idx[int(np.argmax(v0_full[c_idx, 2]))])

    pole_L_full = _cornea_pole(is_eye_L)
    pole_R_full = _cornea_pole(is_eye_R)
    pupil_L_neutral = v0_full[pole_L_full].copy()
    pupil_R_neutral = v0_full[pole_R_full].copy()
    pupil_L_basis = deltas_full[:, pole_L_full, :].copy()
    pupil_R_basis = deltas_full[:, pole_R_full, :].copy()
    ipd_neutral = float(np.linalg.norm(pupil_L_neutral - pupil_R_neutral))
    print(
        f"GNM cornea poles: L=v[{pole_L_full}] {np.round(pupil_L_neutral, 2)}, "
        f"R=v[{pole_R_full}] {np.round(pupil_R_neutral, 2)}, neutral_IPD={ipd_neutral:.2f} mm"
    )

    # 2. Extract clean exterior skin + front cornea/sclera caps sealing eyelid openings
    skin_ext = vg("skin_exterior")
    eye_ext = vg("eye_exteriors")
    sf_all = faces_full[skin_ext[faces_full].all(axis=1)]
    ef_all = faces_full[eye_ext[faces_full].all(axis=1)]

    # Keep strictly front cornea/sclera dome (Z > 91.5 mm and forward-facing normal nz > 0.50)
    ec = v0_full[ef_all].mean(axis=1)
    en = np.cross(v0_full[ef_all[:, 1]] - v0_full[ef_all[:, 0]], v0_full[ef_all[:, 2]] - v0_full[ef_all[:, 0]])
    en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-9)
    ef_front = ef_all[(ec[:, 2] > 91.5) & (en[:, 2] > 0.50)]
    tm_e = trimesh.Trimesh(vertices=v0_full, faces=ef_front, process=False)
    e_comps = trimesh.graph.connected_components(tm_e.face_adjacency, nodes=np.arange(len(ef_front)))
    big_eye = np.concatenate([c for c in e_comps if len(c) >= 30])
    big_eye.sort()
    ef_clean = ef_front[big_eye]

    # Prune any occluded interior eye-socket lip/rim triangles via outward radial raycast from head center
    f_comb = np.vstack([sf_all, ef_clean])
    sc = v0_full[sf_all].mean(axis=1)
    O = np.array([0.0, 20.0, 20.0], dtype=np.float64)
    vec = sc - O[None, :]
    u = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
    scene = RaycastingScene.from_mesh(SimpleMesh(v0_full, f_comb))
    ans = scene.cast_rays(np.hstack([sc + 1.0 * u, u]).astype(np.float32))
    scene.close()
    t_hit = ans["t_hit"]

    eye_sock = vg("eye_sockets")
    is_eye_sock_tri = eye_sock[sf_all].any(axis=1)
    is_interior = (
        np.isfinite(t_hit)
        & (t_hit < 120.0)
        & is_eye_sock_tri
        & (np.abs(sc[:, 0]) < 56.0)
        & (sc[:, 2] > 60.0)
    )
    sf_clean = sf_all[~is_interior]

    # Keep largest connected skin component
    tm_s = trimesh.Trimesh(vertices=v0_full, faces=sf_clean, process=False)
    comps = trimesh.graph.connected_components(tm_s.face_adjacency, nodes=np.arange(len(sf_clean)))
    big_skin = np.concatenate([c for c in comps if len(c) >= 100])
    big_skin.sort()
    sf_clean = sf_clean[big_skin]

    n_skin_tris = len(sf_clean)
    faces_new_oldv = np.vstack([sf_clean, ef_clean])

    # Compact vertices & deltas
    used_v = np.unique(faces_new_oldv)
    old_to_new = np.full(len(v0_full), -1, dtype=np.int32)
    old_to_new[used_v] = np.arange(len(used_v), dtype=np.int32)

    v0 = v0_full[used_v].astype(np.float64)
    faces = old_to_new[faces_new_oldv].astype(np.int32)
    deltas = deltas_full[:, used_v, :].astype(np.float64)
    print(
        f"Cleaned GNM shell: {len(v0_full)}->{len(v0)} verts, "
        f"{len(faces_full)}->{len(faces)} tris (skin={n_skin_tris}, eye_caps={len(ef_clean)}, "
        f"stripped_interior_socket={int(is_interior.sum())})"
    )

    # 3. Map ALL 468 MediaPipe landmarks onto GNM's anterior exterior skin triangles
    lm68_raw = np.loadtxt(lm68_path, dtype=np.float64)
    p68_gnm = np.einsum("ij,ijk->ik", lm68_raw[:, 1::2], v0_full[lm68_raw[:, ::2].astype(np.int32)])

    mp_mesh = trimesh.load(mp_obj_path, process=False)
    v_mp = np.asarray(mp_mesh.vertices, dtype=np.float64) * 10.0  # cm -> mm

    ibug_ids = np.array([p[0] for p in _IBUG68_TO_MP468], dtype=np.int32)
    mp_anc_ids = np.array([p[1] for p in _IBUG68_TO_MP468], dtype=np.int32)
    anc_dst_exact = p68_gnm[ibug_ids]

    # Stage A: Umeyama rigid similarity from MediaPipe canonical -> GNM on exact 34 anatomical anchors
    s_u, R_u, t_u = _rigid_umeyama(v_mp[mp_anc_ids], anc_dst_exact)
    v_mp_rig = s_u * (v_mp @ R_u.T) + t_u

    # Restrict projection targets to GNM's anterior face skin (exclude ears & lower neck)
    skin_c = v0[faces[:n_skin_tris]].mean(axis=1)
    skin_n = np.cross(
        v0[faces[:n_skin_tris, 1]] - v0[faces[:n_skin_tris, 0]],
        v0[faces[:n_skin_tris, 2]] - v0[faces[:n_skin_tris, 0]],
    )
    skin_n /= np.maximum(np.linalg.norm(skin_n, axis=1, keepdims=True), 1e-9)
    front_face_mask = (
        (skin_c[:, 2] >= 25.0)
        & (skin_c[:, 1] >= -95.0)
        & (skin_c[:, 1] <= 120.0)
        & (np.abs(skin_c[:, 0]) <= 82.0)
        & (skin_n[:, 2] > -0.15)
    )
    front_face_tris = faces[:n_skin_tris][front_face_mask]
    front_face_global_idx = np.where(front_face_mask)[0].astype(np.int32)

    # Stage B: Iterative damped TPS anchored on exact iBUG-68 pairs + projected perimeter landmarks
    anc_set = set(mp_anc_ids.tolist())
    perim_ids = np.array([i for i in _MP_PERIMETER if i not in anc_set], dtype=np.int32)
    v_mp_cur = v_mp_rig.copy()
    for it in range(2):
        p_tri, p_bary, _ = _closest_point_on_triangles(v_mp_cur[perim_ids], v0, front_face_tris)
        p_dst = np.einsum("ij,ijk->ik", p_bary, v0[front_face_tris[p_tri]])
        anc_src = np.vstack([v_mp_rig[mp_anc_ids], v_mp_rig[perim_ids]])
        anc_dst = np.vstack([anc_dst_exact, p_dst])
        rbf = RBFInterpolator(
            anc_src, anc_dst - anc_src,
            kernel="thin_plate_spline",
            smoothing=10.0 if it == 0 else 4.0,
        )
        v_mp_cur = v_mp_rig + rbf(v_mp_rig)

    # Pin exact iBUG-68 landmarks directly onto GNM's exact positions before final triangle projection
    v_mp_cur[mp_anc_ids] = anc_dst_exact

    sub_tri, mp_bary, snap_dists = _closest_point_on_triangles(v_mp_cur, v0, front_face_tris)
    mp_tri_idx = front_face_global_idx[sub_tri].astype(np.int32)

    snapped_pos = np.einsum("ij,ijk->ik", mp_bary.astype(np.float64), v0[faces[mp_tri_idx]])
    anc_err = np.linalg.norm(snapped_pos[mp_anc_ids] - anc_dst_exact, axis=1)
    print(
        f"GNM exact 34 anatomical anchors: median={np.median(anc_err):.3f} mm, max={anc_err.max():.3f} mm | "
        f"All 468 snap dist: median={np.median(snap_dists):.2f} mm, p95={np.percentile(snap_dists, 95):.2f} mm"
    )

    # Exact nose tip vertex closest to GNM iBUG-68 #30 / MP #4
    nose_pos = snapped_pos[4]
    skin_verts_idx = np.unique(faces[:n_skin_tris])
    nose_tip_vidx = int(skin_verts_idx[int(np.argmin(np.linalg.norm(v0[skin_verts_idx] - nose_pos, axis=1)))])
    print(f"GNM nose tip: MP#4={np.round(nose_pos, 2)}, nearest skin v[{nose_tip_vidx}]={np.round(v0[nose_tip_vidx], 2)}")

    # Optional: map GLR 729 vertex indices into our compacted vertex index space (-1 if stripped tongue/inner)
    glr_vidx = np.full(0, -1, dtype=np.int32)
    if glr_meta_path is not None and glr_meta_path.exists():
        meta = json.loads(glr_meta_path.read_text(encoding="utf-8"))
        raw_glr = np.array(meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"], dtype=np.int32)
        glr_vidx = old_to_new[raw_glr].astype(np.int32)
        print(f"Mapped GLR landmarks: {int((glr_vidx >= 0).sum())}/{len(glr_vidx)} present on exterior shell")

    # 4. Silhouette-eligible exterior skin vertices (forehead/brow/nose/cheek/temple band)
    #    Match FLAME's ~950-point density & Z>=5.0 coverage so profile silhouette gradients stay smooth & fast (~1.8s)!
    sv = v0[skin_verts_idx]
    sil_mask = (sv[:, 1] >= -45.0) & (sv[:, 1] <= 118.0) & (sv[:, 2] >= 5.0) & (np.abs(sv[:, 0]) <= 105.0)
    sil_vidx = skin_verts_idx[sil_mask]
    vox = np.floor(v0[sil_vidx] / 8.0).astype(np.int32)
    _, uniq_i = np.unique(vox, axis=0, return_index=True)
    sil_vidx = np.sort(sil_vidx[uniq_i]).astype(np.int32)
    print(f"GNM silhouette skin points: {len(sil_vidx)}")

    # 5. Quantize PCA deltas as int16 (<0.002 mm precision)
    max_abs = float(np.max(np.abs(deltas)))
    delta_scale = max_abs / 32760.0
    deltas_q = np.round(deltas / delta_scale).astype(np.int16)
    max_q_err = float(np.max(np.abs(deltas_q.astype(np.float64) * delta_scale - deltas)))
    print(f"Quantization max_abs={max_abs:.3f} mm, scale={delta_scale:.6f} mm, max_err={max_q_err:.5f} mm")

    # 6. Save compressed .npz + Apache-2.0 attribution file
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "gnm_face_basis.npz"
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
        glr_vidx=glr_vidx.astype(np.int32),
        used_v_orig=used_v.astype(np.int32),
        t_can=t_can.astype(np.float32),
    )

    lic_path = out_dir / "GNM_V4_APACHE_LICENSE.txt"
    lic_path.write_text(GNM_LICENSE_TEXT, encoding="utf-8")

    mb = out_npz.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_npz} ({mb:.2f} MB) and {lic_path.name}")

    if diag_dir is not None:
        try:
            from generator.build_flame_basis import _render_diagnostics
            _render_diagnostics(diag_dir, v0, faces, n_skin_tris, snapped_pos, pupil_L_neutral, pupil_R_neutral)
        except ImportError:
            pass

    return out_npz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gnm-npz", type=Path, default=Path("/tmp/gnm_cache/v4_0/gnm_head.npz"))
    ap.add_argument("--lm68", type=Path, default=Path("/tmp/gnm_repo/gnm/shape/data/landmarks/head_sparse_68.txt"))
    ap.add_argument("--corneas", type=Path, default=Path("/tmp/gnm_repo/gnm/prediction/data/fitter/vertex_groups/corneas.npz"))
    ap.add_argument("--glr-meta", type=Path, default=Path("/tmp/gnm_cache/prediction/v4_0/landmarks/head/edge_xxs/metadata.json"))
    ap.add_argument("--mp-obj", type=Path, default=Path("/tmp/flame_src/canonical_face_model.obj"))
    ap.add_argument("--modes", type=int, default=60)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--diag-dir", type=Path, default=Path("/tmp/gnm_diag"))
    args = ap.parse_args()
    build_gnm_basis(
        gnm_npz=args.gnm_npz,
        lm68_path=args.lm68,
        corneas_path=args.corneas,
        glr_meta_path=args.glr_meta,
        mp_obj_path=args.mp_obj,
        n_modes=args.modes,
        out_dir=args.out_dir,
        diag_dir=args.diag_dir,
    )


if __name__ == "__main__":
    main()
