"""Multi-Scan Face Fusion, Auto-Landmarking & Headset Placement Engine.

Accepts 1 to N user face scans (.ply, .obj, .stl, .glb/.gltf), automatically detects units
(m / cm / mm), crops the head ROI, aligns scans via robust point-to-plane ICP, averages them
via Screened Poisson (native Open3D) or feathered spherical depth-map fusion (portable / browser
Pyodide with outlier rejection, hole-filling, bilateral filtering & Taubin polish), guesses
initial facial landmarks (Left Pupil, Right Pupil, Nose Tip), and places the fused face cleanly
into Valve Steam Frame headset coordinates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .mesh_ops import (
    HAS_OPEN3D,
    RaycastingScene,
    SimpleMesh,
    decimate_preview_mesh,
    icp_point_to_plane,
    read_mesh,
    select_vertices_and_largest_component,
    taubin_smooth,
    voxel_downsample_pts,
    write_ply,
)

LENS_PLANE_Z = 3.0408   # Eye-facing clearance plane of Valve ETS lens barrels (mm)
OPT_Y = -0.92           # Optical axis vertical coordinate in Valve CAD (mm)


def _apply_orientation_preset(verts: np.ndarray, preset: str) -> np.ndarray:
    """Apply optional coordinate-frame preset so +Y is up and face looks toward +Z."""
    v = verts.copy()
    if preset == "y_up_z_fwd":
        return v
    if preset == "y_up_z_back":
        v[:, 0] *= -1.0
        v[:, 2] *= -1.0
        return v
    if preset == "z_up_y_neg_fwd":
        return np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    if preset == "z_up_y_pos_fwd":
        return np.column_stack([-v[:, 0], v[:, 2], v[:, 1]])
    return v


def load_face_scan(path: str | Path, unit_mode: str = "auto",
                   orientation: str = "y_up_z_fwd") -> tuple[SimpleMesh, dict]:
    """Load any .ply/.obj/.stl/.glb face scan into SimpleMesh in millimeters."""
    p = Path(path)
    raw = read_mesh(p)
    verts = raw.vertices
    faces = raw.faces
    colors = raw.vertex_colors

    if verts is None or len(verts) < 100 or len(faces) < 100:
        raise ValueError(f"Scan '{p.name}' does not contain a valid triangle mesh.")

    # Auto-detect units from bounding box diagonal
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if unit_mode == "m" or (unit_mode == "auto" and diag < 2.5):
        scale = 1000.0
        detected_unit = "m"
    elif unit_mode == "cm" or (unit_mode == "auto" and diag < 65.0):
        scale = 10.0
        detected_unit = "cm"
    else:
        scale = 1.0
        detected_unit = "mm"

    verts = _apply_orientation_preset(verts * scale, orientation)
    if colors is None or len(colors) != len(verts):
        has_color = False
        colors = np.tile([0.78, 0.72, 0.68], (len(verts), 1))
    else:
        has_color = True
        colors = np.clip(colors, 0.0, 1.0)

    mesh = SimpleMesh(verts, faces, colors)
    mesh.compute_vertex_normals()
    return mesh, dict(
        filename=p.name,
        raw_diag=round(diag, 4),
        detected_unit=detected_unit,
        scale_applied=scale,
        raw_verts=int(len(verts)),
        raw_faces=int(len(faces)),
        has_color=has_color,
    )


def crop_head(mesh: SimpleMesh) -> tuple[SimpleMesh, np.ndarray]:
    """Isolate the head/face cluster and locate an approximate nose tip (+Z forward, +Y up)."""
    v = mesh.vertices
    ytop = float(np.percentile(v[:, 1], 99.5))
    ybot = float(np.percentile(v[:, 1], 0.5))
    span_y = ytop - ybot
    if span_y > 220.0:
        band = (v[:, 1] < ytop - 70.0) & (v[:, 1] > ytop - 175.0)
    else:
        ymid = 0.5 * (ytop + ybot)
        band = (v[:, 1] > ymid - 45.0) & (v[:, 1] < ymid + 45.0)
    if band.sum() < 50:
        band = np.ones(len(v), dtype=bool)
    xc = float(np.median(v[band, 0]))
    band &= np.abs(v[:, 0] - xc) < 48.0
    if band.sum() < 20:
        band = np.abs(v[:, 0] - xc) < 60.0
    zz = np.where(band, v[:, 2], -1e9)
    tip = v[int(np.argmax(zz))].copy()

    ctr = tip + np.array([0.0, 10.0, -70.0])
    d = np.linalg.norm(v - ctr, axis=1)
    keep = (d < 140.0) & (v[:, 1] > tip[1] - 85.0)
    if keep.sum() < 200:
        keep = np.ones(len(v), dtype=bool)
    m2 = select_vertices_and_largest_component(mesh, keep)
    return m2, tip


def _rigid_face_roi(pts: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Rigid upper-face ROI for ICP (forehead, brow, nose bridge, cheekbones; excludes mouth/jaw)."""
    rel = pts - tip
    return (rel[:, 1] > -15.0) & (rel[:, 1] < 95.0) & (np.abs(rel[:, 0]) < 85.0)


def _spherical_fuse(aligned_meshes: list[SimpleMesh],
                    ref_tip: np.ndarray, step_deg: float = 0.35) -> tuple[SimpleMesh, dict]:
    """Feathered spherical depth-map averaging of 1..N aligned scans with outlier rejection."""
    O = ref_tip + np.array([0.0, 28.0, -100.0])
    az = np.deg2rad(np.arange(-112.0, 112.0 + 1e-9, step_deg))
    el = np.deg2rad(np.arange(-68.0, 72.0 + 1e-9, step_deg))
    A, E = np.meshgrid(az, el)
    D = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], axis=-1)
    rays = np.concatenate([np.broadcast_to(O, D.shape), D], axis=-1).reshape(-1, 6).astype(np.float32)

    maps, wts, cols = [], [], []
    coverages = []
    for m in aligned_meshes:
        sc = RaycastingScene.from_mesh(m)
        ans = sc.cast_rays(rays)
        t = ans["t_hit"].reshape(D.shape[:2])
        tri = ans["primitive_ids"].reshape(D.shape[:2])
        nrm = ans["primitive_normals"].reshape(D.shape)

        valid = np.isfinite(t) & (t > 20.0) & (t < 240.0)
        cosang = np.abs(np.einsum("ijk,ijk->ij", nrm, D))
        valid &= cosang > 0.10
        valid = ndimage.binary_opening(valid, iterations=1)
        lab, n_lab = ndimage.label(valid)
        if n_lab > 1:
            sizes = ndimage.sum(valid, lab, range(1, n_lab + 1))
            valid = lab == (1 + int(np.argmax(sizes)))
        dist = ndimage.distance_transform_edt(valid)
        w = np.clip(dist / 6.0, 0.0, 1.0) * np.clip((cosang - 0.08) / 0.30, 0.08, 1.0)
        w[~valid] = 0.0
        maps.append(np.where(valid, t, 0.0))
        wts.append(w)

        vc = m.vertex_colors
        F = m.faces
        c = np.full(D.shape, 0.75, dtype=np.float64)
        ok = valid & (tri >= 0) & (tri < len(F))
        if vc is not None and len(vc) > 0:
            c[ok] = vc[F[tri[ok], 0]]
        cols.append(c)
        coverages.append(round(float(valid.mean() * 100.0), 1))

    M = np.stack(maps, axis=0)
    Wt = np.stack(wts, axis=0)

    overlap_stats = dict(method="spherical", scan_count=len(aligned_meshes), coverages_pct=coverages)
    if len(aligned_meshes) >= 2:
        valid_mask = Wt > 0
        n_valid = valid_mask.sum(axis=0)
        multi = n_valid >= 2
        if multi.any():
            M_multi = np.where(valid_mask[:, multi], M[:, multi], np.nan)
            med_multi = np.nanmedian(M_multi, axis=0)
            spread_multi = np.nanmax(np.abs(M_multi - med_multi[None]), axis=0)
            overlap_stats["overlap_median_diff_mm"] = round(float(np.nanmedian(spread_multi)), 3)
            overlap_stats["overlap_p90_diff_mm"] = round(float(np.nanpercentile(spread_multi, 90)), 3)
            if len(aligned_meshes) == 2:
                both = (Wt[0] > 0) & (Wt[1] > 0)
                diff = np.abs(M[0] - M[1])
                sm0 = ndimage.median_filter(np.where(Wt[0] > 0, M[0], M[1]), size=11)
                sm1 = ndimage.median_filter(np.where(Wt[1] > 0, M[1], M[0]), size=11)
                d0 = np.abs(M[0] - sm0)
                d1 = np.abs(M[1] - sm1)
                pen0 = np.where(both & (diff > 1.0) & (d0 > d1), np.exp(-0.5 * ((d0 - d1) / 1.0) ** 2), 1.0)
                pen1 = np.where(both & (diff > 1.0) & (d1 > d0), np.exp(-0.5 * ((d1 - d0) / 1.0) ** 2), 1.0)
                Wt[0] *= pen0
                Wt[1] *= pen1
            else:
                med_r = np.zeros(M.shape[1:], dtype=np.float64)
                med_r[multi] = med_multi
                dev = np.abs(M - med_r[None])
                pen = np.where(valid_mask & multi[None], np.exp(-0.5 * (np.maximum(dev - 0.8, 0.0) / 1.2) ** 2), 1.0)
                Wt *= pen

    wsum = Wt.sum(axis=0)
    valid = wsum > 1e-6
    R = np.where(valid, (M * Wt).sum(axis=0) / np.maximum(wsum, 1e-9), 0.0)
    C = np.where(valid[..., None], (np.stack(cols, axis=0) * Wt[..., None]).sum(axis=0) / np.maximum(wsum, 1e-9)[..., None], 0.75)

    # Automatic interior hole-filling (heals nose sidewalls, mouth/lip gaps & scan dropouts!)
    filled = ndimage.binary_fill_holes(valid)
    holes = filled & (~valid)
    n_hole_cells = int(holes.sum())
    if n_hole_cells > 0:
        _, nearest_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        R_fill = R.copy()
        R_fill[holes] = R[nearest_idx[0][holes], nearest_idx[1][holes]]
        C_fill = C.copy()
        for ch in range(3):
            C_fill[holes, ch] = C[nearest_idx[0][holes], nearest_idx[1][holes], ch]
        for _ in range(90):
            sm_r = ndimage.uniform_filter(R_fill, size=3, mode="nearest")
            R_fill[holes] = sm_r[holes]
        for ch in range(3):
            c_ch = C_fill[..., ch]
            for _ in range(35):
                sm_c = ndimage.uniform_filter(c_ch, size=3, mode="nearest")
                c_ch[holes] = sm_c[holes]
            C_fill[..., ch] = c_ch
        R = R_fill
        C = C_fill
        valid = filled
    overlap_stats["holes_filled_cells"] = n_hole_cells

    # Edge-preserving bilateral depth filter: removes 1-4 mm TrueDepth camera ripples
    R_raw_valid = R.copy()
    R_work = R.copy()
    for sig_s, sig_r in ((3.2, 2.2), (2.2, 1.8)):
        rad = int(math.ceil(2.0 * sig_s))
        num_b = np.zeros_like(R_work)
        den_b = np.zeros_like(R_work)
        R_pad = np.pad(R_work, rad, mode="edge")
        V_pad = np.pad(valid.astype(np.float64), rad, mode="constant", constant_values=0.0)
        H0, W0 = R_work.shape
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                w_sp = math.exp(-0.5 * (dx * dx + dy * dy) / (sig_s * sig_s))
                nbr = R_pad[rad + dy:rad + dy + H0, rad + dx:rad + dx + W0]
                v_nbr = V_pad[rad + dy:rad + dy + H0, rad + dx:rad + dx + W0]
                w_rng = np.exp(-0.5 * ((nbr - R_work) / sig_r) ** 2)
                w_tot = w_sp * w_rng * v_nbr
                num_b += w_tot * nbr
                den_b += w_tot
        R_work = np.where(valid & (den_b > 1e-6), num_b / np.maximum(den_b, 1e-9), R_work)

    sig = 0.95
    num = ndimage.gaussian_filter(np.where(valid, R_work, 0.0), sig)
    den = ndimage.gaussian_filter(valid.astype(np.float64), sig)
    Rs = np.where(valid, num / np.maximum(den, 1e-9), 0.0)
    valid &= den > 0.5
    if valid.any():
        overlap_stats["ripple_smooth_rms_mm"] = round(float(np.sqrt(np.mean((Rs[valid] - R_raw_valid[valid]) ** 2))), 3)

    P = O + D * Rs[..., None]
    H_g, W_g = valid.shape
    vid = np.full((H_g, W_g), -1, dtype=np.int32)
    vid[valid] = np.arange(int(valid.sum()), dtype=np.int32)
    verts = P[valid]
    vcols = np.clip(C[valid], 0.0, 1.0)

    a = vid[:-1, :-1]
    b = vid[:-1, 1:]
    c = vid[1:, 1:]
    d_idx = vid[1:, :-1]
    q_ok = (a >= 0) & (b >= 0) & (c >= 0) & (d_idx >= 0)
    jump_ok = (
        (np.abs(Rs[:-1, :-1] - Rs[:-1, 1:]) < 10.0)
        & (np.abs(Rs[:-1, 1:] - Rs[1:, 1:]) < 10.0)
        & (np.abs(Rs[1:, 1:] - Rs[1:, :-1]) < 10.0)
        & (np.abs(Rs[1:, :-1] - Rs[:-1, :-1]) < 10.0)
    )
    ok = q_ok & jump_ok
    t1 = np.stack([a[ok], b[ok], c[ok]], axis=1)
    t2 = np.stack([a[ok], c[ok], d_idx[ok]], axis=1)
    faces = np.vstack([t1, t2]).astype(np.int32)

    fused = SimpleMesh(verts, faces, vcols)
    fused = select_vertices_and_largest_component(fused, np.ones(len(verts), dtype=bool))
    fused = taubin_smooth(fused, n_iter=10, lam=0.50, mu=-0.53)
    return fused, overlap_stats


def guess_landmarks(fused: SimpleMesh, approx_tip: np.ndarray) -> dict:
    """Color + 3D eye-socket bilateral pupil & nose-tip detector (with geometry fallback)."""
    v = fused.vertices
    near_t = np.linalg.norm(v - approx_tip, axis=1) < 28.0
    if near_t.sum() > 20:
        sub = v[near_t]
        apex = sub[int(np.argmax(sub[:, 2]))]
        top_cluster = sub[np.linalg.norm(sub - apex, axis=1) < 2.5]
        nose_tip = top_cluster.mean(axis=0) if len(top_cluster) > 0 else apex.copy()
    else:
        nose_tip = approx_tip.copy()

    def _fallback_pupils():
        out = {}
        for key, sgn in (("pupil_L", +1.0), ("pupil_R", -1.0)):
            m = (
                (v[:, 1] > nose_tip[1] + 20.0) & (v[:, 1] < nose_tip[1] + 40.0)
                & (sgn * (v[:, 0] - nose_tip[0]) > 24.0) & (sgn * (v[:, 0] - nose_tip[0]) < 40.0)
                & (v[:, 2] > nose_tip[2] - 42.0)
            )
            if m.sum() >= 10:
                sub = v[m]
                tgt = np.array([nose_tip[0] + sgn * 32.0, nose_tip[1] + 28.0, float(np.median(sub[:, 2]))])
                idx = int(np.argmin(np.hypot(sub[:, 0] - tgt[0], sub[:, 1] - tgt[1])))
                out[key] = sub[idx].tolist()
            else:
                out[key] = [float(nose_tip[0] + sgn * 32.0), float(nose_tip[1] + 28.0), float(nose_tip[2] - 20.0)]
        return out

    # Project upper-face ROI onto a 0.75 mm 2D grid for fast RGB iris/sclera + 3D orbital socket scoring
    x_min, x_max = nose_tip[0] - 52.0, nose_tip[0] + 52.0
    y_min, y_max = nose_tip[1] + 6.0, nose_tip[1] + 54.0
    step = 0.75
    roi_m = (
        (v[:, 0] >= x_min) & (v[:, 0] <= x_max)
        & (v[:, 1] >= y_min) & (v[:, 1] <= y_max)
        & (v[:, 2] >= nose_tip[2] - 58.0)
    )
    if int(roi_m.sum()) < 200:
        pupils = _fallback_pupils()
        return dict(
            nose_tip=[round(float(x), 2) for x in nose_tip],
            pupil_L=[round(float(x), 2) for x in pupils["pupil_L"]],
            pupil_R=[round(float(x), 2) for x in pupils["pupil_R"]],
        )

    vr = v[roi_m]
    nx = int(round((x_max - x_min) / step)) + 1
    ny = int(round((y_max - y_min) / step)) + 1
    ix = np.clip(np.round((vr[:, 0] - x_min) / step).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.round((vr[:, 1] - y_min) / step).astype(np.int32), 0, ny - 1)
    lin = (iy * nx + ix).astype(np.int32)
    n_cells = nx * ny
    cnt = np.bincount(lin, minlength=n_cells).astype(np.float64)
    valid = (cnt > 0).reshape(ny, nx)
    denom = np.maximum(cnt, 1.0)
    Z_grid = (np.bincount(lin, weights=vr[:, 2], minlength=n_cells) / denom).reshape(ny, nx)

    # Nearest-neighbor fill for sparse grid cells
    if not valid.all():
        _, nn_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        Z_fill = Z_grid[nn_idx[0], nn_idx[1]]
    else:
        nn_idx = None
        Z_fill = Z_grid

    # 1. 3D orbital eye-socket recess score (positive inside eye socket; negative on protruding brow ridge!)
    Z_broad = ndimage.gaussian_filter(Z_fill, sigma=10.0)
    Z_fine = ndimage.gaussian_filter(Z_fill, sigma=4.0)
    socket_raw = Z_broad - Z_fine
    sock_scale = max(float(np.percentile(socket_raw[valid], 95)), 1.5) if valid.any() else 2.0
    socket_score = np.clip(socket_raw / sock_scale, -0.8, 1.4)

    # 2. RGB color-map pupil/iris + sclera-flank score (when vertex colors exist!)
    has_real_color = False
    col_score = np.zeros((ny, nx), dtype=np.float64)
    if fused.vertex_colors is not None and len(fused.vertex_colors) == len(v):
        cr = fused.vertex_colors[roi_m]
        if float(np.std(cr)) > 0.025:
            has_real_color = True
            R = (np.bincount(lin, weights=cr[:, 0], minlength=n_cells) / denom).reshape(ny, nx)
            G = (np.bincount(lin, weights=cr[:, 1], minlength=n_cells) / denom).reshape(ny, nx)
            B = (np.bincount(lin, weights=cr[:, 2], minlength=n_cells) / denom).reshape(ny, nx)
            if nn_idx is not None:
                R = R[nn_idx[0], nn_idx[1]]
                G = G[nn_idx[0], nn_idx[1]]
                B = B[nn_idx[0], nn_idx[1]]

            # Luminance & chroma saturation
            L = 0.299 * R + 0.587 * G + 0.114 * B
            sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
            L_s = ndimage.gaussian_filter(L, sigma=1.6)    # ~1.2 mm: preserves ~9 mm iris/pupil
            L_bg = ndimage.gaussian_filter(L, sigma=7.5)   # ~5.6 mm: local skin/socket surround
            S_s = ndimage.gaussian_filter(sat, sigma=1.8)

            # Compact dark blob (DoG)
            dog = np.maximum(0.0, L_bg - L_s)

            # Horizontal sclera-flank contrast (brighter, less-saturated whites of eye at x +/- 5.25 mm)
            # Strongly distinguishes circular pupils/irises from horizontal eyebrows!
            off_x = int(round(5.25 / step))  # 7 px
            L_l = np.roll(L_s, off_x, axis=1)
            L_r = np.roll(L_s, -off_x, axis=1)
            S_l = np.roll(S_s, off_x, axis=1)
            S_r = np.roll(S_s, -off_x, axis=1)
            horiz_contrast = np.maximum(0.0, 0.5 * (L_l + L_r) - L_s)

            # Bonus when both left & right flanks are brighter than center (compact iris, not a strip!)
            both_flanks = np.maximum(0.0, np.minimum(L_l, L_r) - L_s)

            # Low-saturation sclera whiteness bonus on left/right flanks
            whiteness_flanks = 0.5 * ((L_l - S_l) + (L_r - S_r))
            white_med = float(np.median((L_s - S_s)[valid])) if valid.any() else 0.3
            sclera_bonus = np.maximum(0.0, whiteness_flanks - white_med)

            raw_col = 0.45 * dog + 0.90 * horiz_contrast + 0.85 * both_flanks + 0.35 * sclera_bonus
            # Suppress the protruding upper brow ridge so dark eyebrows cannot hijack the pupil score
            brow_guard = np.where(socket_raw < -0.6, 0.25, 1.0)
            raw_col *= brow_guard

            xs_1d = x_min + np.arange(nx) * step
            ys_1d = y_min + np.arange(ny) * step
            XX, YY = np.meshgrid(xs_1d, ys_1d)
            eye_band = (
                valid
                & (np.abs(XX - nose_tip[0]) >= 22.0) & (np.abs(XX - nose_tip[0]) <= 42.0)
                & (YY >= nose_tip[1] + 16.0) & (YY <= nose_tip[1] + 40.0)
            )
            c_scale = max(float(np.percentile(raw_col[eye_band], 98)), 0.025) if eye_band.any() else 0.05
            col_score = np.clip(raw_col / c_scale, 0.0, 1.8)

    xs_1d = x_min + np.arange(nx) * step
    ys_1d = y_min + np.arange(ny) * step
    XX, YY = np.meshgrid(xs_1d, ys_1d)
    # Gentle anatomical prior centered around typical adult eyes (|x|=32 mm, y=+28 mm above nose tip)
    prior = np.exp(-(((np.abs(XX - nose_tip[0]) - 32.0) / 9.5) ** 2 + ((YY - (nose_tip[1] + 28.0)) / 9.0) ** 2))

    if has_real_color:
        score_map = 0.72 * col_score + 0.28 * socket_score + 0.18 * prior
    else:
        score_map = 0.72 * socket_score + 0.28 * prior

    # Smooth score map slightly (~1.2 mm) to pick true iris center instead of noisy edge pixel
    score_map = ndimage.gaussian_filter(score_map, sigma=1.5)

    def _top_candidates(sgn: float, k_max: int = 45):
        m_side = (
            valid
            & (sgn * (XX - nose_tip[0]) >= 23.0) & (sgn * (XX - nose_tip[0]) <= 41.0)
            & (YY >= nose_tip[1] + 16.0) & (YY <= nose_tip[1] + 40.0)
        )
        if int(m_side.sum()) < 10:
            return []
        # Prefer local peaks in 3x3 neighborhood, falling back to top pixels
        local_max = (score_map == ndimage.maximum_filter(score_map, size=3)) & m_side
        ys_c, xs_c = np.where(local_max)
        if len(xs_c) < 6:
            ys_c, xs_c = np.where(m_side)
        sc = score_map[ys_c, xs_c]
        order = np.argsort(sc)[::-1][:k_max]
        return [(float(xs_1d[xs_c[j]]), float(ys_1d[ys_c[j]]), float(sc[j])) for j in order]

    cands_L = _top_candidates(+1.0)
    cands_R = _top_candidates(-1.0)
    if not cands_L or not cands_R:
        pupils = _fallback_pupils()
        return dict(
            nose_tip=[round(float(x), 2) for x in nose_tip],
            pupil_L=[round(float(x), 2) for x in pupils["pupil_L"]],
            pupil_R=[round(float(x), 2) for x in pupils["pupil_R"]],
        )

    # Joint bilateral L/R symmetry matching (enforces level eye line & symmetric IPD around nose bridge)
    best_pair = None
    best_val = -1e9
    for xL, yL, sL in cands_L:
        for xR, yR, sR in cands_R:
            ipd = xL - xR
            dy = abs(yL - yR)
            if ipd < 52.0 or ipd > 78.0 or dy > 5.0:
                continue
            asym_x = (xL - nose_tip[0]) + (xR - nose_tip[0])
            val = sL + sR - 0.045 * (dy * dy) - 0.030 * (asym_x * asym_x)
            if val > best_val:
                best_val = val
                best_pair = ((xL, yL), (xR, yR))

    if best_pair is None:
        best_pair = ((cands_L[0][0], cands_L[0][1]), (cands_R[0][0], cands_R[0][1]))

    def _snap_to_surface(xy):
        d2 = np.hypot(vr[:, 0] - xy[0], vr[:, 1] - xy[1])
        near = d2 < 2.2
        if near.any():
            z_med = float(np.median(vr[near, 2]))
            return [float(xy[0]), float(xy[1]), z_med]
        j = int(np.argmin(d2))
        return vr[j].tolist()

    pL = _snap_to_surface(best_pair[0])
    pR = _snap_to_surface(best_pair[1])
    return dict(
        nose_tip=[round(float(x), 2) for x in nose_tip],
        pupil_L=[round(float(x), 2) for x in pL],
        pupil_R=[round(float(x), 2) for x in pR],
    )


def _poisson_fuse_open3d(aligned_meshes: list[SimpleMesh],
                         ref_tip: np.ndarray, depth: int = 8) -> tuple[SimpleMesh, dict]:
    """True 3D Screened Poisson surface reconstruction (native Open3D only)."""
    import open3d as o3d  # type: ignore

    O = ref_tip + np.array([0.0, 20.0, -90.0])
    pcds_pts, pcds_nrm, pcds_col = [], [], []
    trees = []

    for m in aligned_meshes:
        m.compute_vertex_normals()
        p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(m.vertices))
        p.normals = o3d.utility.Vector3dVector(m.vertex_normals)
        if m.vertex_colors is not None:
            p.colors = o3d.utility.Vector3dVector(m.vertex_colors)
        p = p.voxel_down_sample(0.70)
        pts = np.asarray(p.points, dtype=np.float64)
        nrm = np.asarray(p.normals, dtype=np.float64)
        col = np.asarray(p.colors, dtype=np.float64) if p.has_colors() else np.tile([0.78, 0.72, 0.68], (len(pts), 1))
        radial = pts - O[None, :]
        flip = np.einsum("ij,ij->i", nrm, radial) < 0.0
        nrm[flip] *= -1.0
        pcds_pts.append(pts)
        pcds_nrm.append(nrm)
        pcds_col.append(col)
        trees.append(cKDTree(pts))

    overlap_stats = dict(method="poisson_3d", scan_count=len(aligned_meshes), poisson_depth=depth)

    kept_pts, kept_nrm, kept_col = [], [], []
    if len(aligned_meshes) >= 2:
        all_diffs = []
        for i in range(len(aligned_meshes)):
            pts_i = pcds_pts[i]
            d_other = np.full(len(pts_i), np.inf)
            for j in range(len(aligned_meshes)):
                if i == j:
                    continue
                dj, _ = trees[j].query(pts_i)
                d_other = np.minimum(d_other, dj)
            in_ov = d_other < 8.0
            if in_ov.any():
                all_diffs.append(d_other[in_ov])
            keep = (~in_ov) | (d_other <= 2.8)
            kept_pts.append(pts_i[keep])
            kept_nrm.append(pcds_nrm[i][keep])
            kept_col.append(pcds_col[i][keep])
        if all_diffs:
            ad = np.concatenate(all_diffs)
            overlap_stats["overlap_median_diff_mm"] = round(float(np.median(ad)), 3)
            overlap_stats["overlap_p90_diff_mm"] = round(float(np.percentile(ad, 90)), 3)
    else:
        kept_pts, kept_nrm, kept_col = pcds_pts, pcds_nrm, pcds_col

    P_all = np.vstack(kept_pts)
    N_all = np.vstack(kept_nrm)
    C_all = np.vstack(kept_col)

    pcd_comb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P_all))
    pcd_comb.normals = o3d.utility.Vector3dVector(N_all)
    pcd_comb.colors = o3d.utility.Vector3dVector(np.clip(C_all, 0.0, 1.0))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_comb, depth=depth, width=0, scale=1.15, linear_fit=True
    )
    dens = np.asarray(densities)
    verts = np.asarray(mesh.vertices, dtype=np.float64)

    comb_tree = cKDTree(P_all)
    d_to_scan, _ = comb_tree.query(verts)
    d_thresh = float(np.quantile(dens, 0.06))
    remove_mask = (dens < d_thresh) | (d_to_scan > 5.5)
    mesh.remove_vertices_by_mask(remove_mask)

    tc, nt, _ = mesh.cluster_connected_triangles()
    tc, nt = np.asarray(tc), np.asarray(nt)
    if len(nt) > 0:
        mesh.remove_triangles_by_mask(tc != int(np.argmax(nt)))
        mesh.remove_unreferenced_vertices()

    mesh = mesh.filter_smooth_taubin(number_of_iterations=4, lambda_filter=0.45, mu=-0.48)
    v_final = np.asarray(mesh.vertices, dtype=np.float64)
    f_final = np.asarray(mesh.triangles, dtype=np.int32)
    dists_k, idx_k = comb_tree.query(v_final, k=6)
    wts_k = 1.0 / (dists_k + 0.35)
    wts_k /= wts_k.sum(axis=1, keepdims=True)
    vcols = np.clip(np.einsum("ij,ijk->ik", wts_k, C_all[idx_k]), 0.0, 1.0)

    mesh_tree = cKDTree(v_final)
    d_fit, _ = mesh_tree.query(P_all[::4])
    overlap_stats["poisson_fit_median_mm"] = round(float(np.median(d_fit)), 3)
    overlap_stats["poisson_fit_p90_mm"] = round(float(np.percentile(d_fit, 90)), 3)
    out = SimpleMesh(v_final, f_final, vcols)
    out.compute_vertex_normals()
    return out, overlap_stats


def stage_single_scan(raw_path: str | Path, staged_ply_path: str | Path,
                      unit_mode: str = "auto", orientation: str = "y_up_z_fwd",
                      max_faces: int = 120000) -> dict:
    """Load 1 raw scan, normalize units/orientation, crop head, decimate if dense, and write compact binary PLY."""
    m, info = load_face_scan(raw_path, unit_mode=unit_mode, orientation=orientation)
    mc, tip = crop_head(m)
    if len(mc.faces) > max_faces:
        mc = decimate_preview_mesh(mc, target_tris=max_faces)
    info["cropped_verts"] = int(len(mc.vertices))
    info["staged_faces"] = int(len(mc.faces))
    info["nose_tip_approx"] = np.round(tip, 1).tolist()
    Path(staged_ply_path).parent.mkdir(parents=True, exist_ok=True)
    write_ply(staged_ply_path, mc)
    return info


def fuse_face_scans(scan_paths: list[str | Path], out_dir: Path,
                    unit_mode: str = "auto", orientation: str = "y_up_z_fwd",
                    fusion_method: str = "poisson",
                    progress_cb: Callable[[str, int], None] | None = None,
                    pre_staged_infos: list[dict] | None = None) -> dict:
    """Clean, ICP-align, average (1..N scans), decimate preview, and guess landmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb("Loading & cropping face scan(s)...", 10)

    meshes, tips, scan_infos = [], [], []
    for idx_sp, sp in enumerate(scan_paths):
        if pre_staged_infos is not None and idx_sp < len(pre_staged_infos):
            m, _ = load_face_scan(sp, unit_mode="mm", orientation="y_up_z_fwd")
            mc, tip = crop_head(m)
            info = dict(pre_staged_infos[idx_sp])
        else:
            m, info = load_face_scan(sp, unit_mode=unit_mode, orientation=orientation)
            mc, tip = crop_head(m)
            info["cropped_verts"] = int(len(mc.vertices))
            info["nose_tip_approx"] = np.round(tip, 1).tolist()
        meshes.append(mc)
        tips.append(tip)
        scan_infos.append(info)

    ref_idx = 0
    if len(meshes) > 1:
        roi_counts = [int(_rigid_face_roi(m.vertices, t).sum()) for m, t in zip(meshes, tips)]
        ref_idx = int(np.argmax(roi_counts))

    if progress_cb:
        progress_cb(f"Aligning {len(meshes)} scan(s) via point-to-plane ICP...", 35)

    ref_mesh = meshes[ref_idx]
    ref_tip = tips[ref_idx]
    ref_mesh.compute_vertex_normals()
    tgt_pts_all, tgt_nrm_all = voxel_downsample_pts(ref_mesh.vertices, ref_mesh.vertex_normals, 1.0)
    tgt_roi_m = _rigid_face_roi(tgt_pts_all, ref_tip)
    if tgt_roi_m.sum() > 100:
        tgt_pts, tgt_nrms = tgt_pts_all[tgt_roi_m], tgt_nrm_all[tgt_roi_m]
    else:
        tgt_pts, tgt_nrms = tgt_pts_all, tgt_nrm_all

    aligned = []
    icp_reports = []
    for i, (m, tip) in enumerate(zip(meshes, tips)):
        if i == ref_idx:
            aligned.append(m)
            icp_reports.append(dict(scan=scan_infos[i]["filename"], role="reference", fitness=1.0, rmse_mm=0.0))
            continue
        m.compute_vertex_normals()
        src_pts_all, src_nrm_all = voxel_downsample_pts(m.vertices, m.vertex_normals, 1.0)
        src_roi_m = _rigid_face_roi(src_pts_all, tip)
        if src_roi_m.sum() > 100:
            src_pts, src_nrms = src_pts_all[src_roi_m], src_nrm_all[src_roi_m]
        else:
            src_pts, src_nrms = src_pts_all, src_nrm_all

        T0 = np.eye(4)
        T0[:3, 3] = ref_tip - tip
        T, fitness, rmse = icp_point_to_plane(src_pts, src_nrms, tgt_pts, tgt_nrms, T0)
        m_al = m.copy().transform(T)
        aligned.append(m_al)
        icp_reports.append(dict(
            scan=scan_infos[i]["filename"], role="aligned",
            fitness=round(float(fitness), 4),
            rmse_mm=round(float(rmse), 3),
        ))

    use_poisson = (fusion_method != "spherical") and HAS_OPEN3D
    if not use_poisson:
        if progress_cb:
            progress_cb("Averaging scans via spherical depth-map fusion...", 65)
        # 0.58 deg (~1.0 mm sub-mm spacing at 100 mm radius) keeps ~3x fewer tris & 3x lower WASM RAM
        # while staying ~2.8x finer than the cushion's 2.8 mm skin smoothing kernel!
        fused, overlap_stats = _spherical_fuse(aligned, ref_tip, step_deg=0.58 if not HAS_OPEN3D else 0.45)
    else:
        if progress_cb:
            progress_cb("Reconstructing smooth 3D surface via Screened Poisson...", 65)
        fused, overlap_stats = _poisson_fuse_open3d(aligned, ref_tip, depth=8)
    landmarks = guess_landmarks(fused, ref_tip)

    fused_path = out_dir / "fused_face_native.ply"
    write_ply(fused_path, fused)

    prev = decimate_preview_mesh(fused, target_tris=45000)
    prev = taubin_smooth(prev, n_iter=4, lam=0.45, mu=-0.48)
    prev_path = out_dir / "fused_face_preview.ply"
    write_ply(prev_path, prev)

    report = dict(
        scans=scan_infos,
        icp=icp_reports,
        fusion=overlap_stats,
        landmarks_auto=landmarks,
        fused_mesh=str(fused_path),
        preview_mesh=str(prev_path),
        fused_verts=int(len(fused.vertices)),
        fused_tris=int(len(fused.faces)),
    )
    with open(out_dir / "fusion_report.json", "w") as f:
        json.dump(report, f, indent=2)

    if progress_cb:
        progress_cb("Face fusion complete!", 100)
    return report


def compute_headset_transform(pupil_L, pupil_R, nose_tip,
                              eye_relief_mm: float = 16.5,
                              face_pitch_deg: float = 5.0,
                              shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                              known_ipd_mm: float | None = None) -> tuple[np.ndarray, dict]:
    """Compute 4x4 transform placing the fused face into Valve Steam Frame headset coordinates.

    Headset coords: +X wearer's left, +Y up, +Z forward toward visor.
    Pupil midpoint lands at (shift_x, OPT_Y + shift_y, LENS_PLANE_Z - eye_relief_mm + shift_z).
    When `known_ipd_mm` is provided (Android / Photogrammetry beta), uniformly scales the scan
    around the pupil midpoint so ||pL - pR|| equals `known_ipd_mm` exactly.
    """
    pL = np.asarray(pupil_L, dtype=np.float64)
    pR = np.asarray(pupil_R, dtype=np.float64)
    nose = np.asarray(nose_tip, dtype=np.float64)
    mid = 0.5 * (pL + pR)
    raw_ipd = float(np.linalg.norm(pL - pR))
    scale_factor = 1.0
    if known_ipd_mm is not None and float(known_ipd_mm) > 0.0:
        if raw_ipd < 1.0:
            raise ValueError(f"Pupil markers overlap ({raw_ipd:.2f} mm). Click Left & Right Pupil centers first!")
        target_ipd = float(np.clip(float(known_ipd_mm), 48.0, 82.0))
        scale_factor = float(np.clip(target_ipd / raw_ipd, 0.15, 6.0))
        ipd = raw_ipd * scale_factor
    else:
        if raw_ipd < 35.0 or raw_ipd > 90.0:
            raise ValueError(
                f"Unusual pupil distance ({raw_ipd:.1f} mm). Verify Left & Right Pupil clicks, "
                "scan units, or enable Android / Photogrammetry IPD Scale Calibration!"
            )
        ipd = raw_ipd

    xax = (pL - pR) / raw_ipd
    up_hint = mid - nose
    up_hint -= xax * float(up_hint @ xax)
    if np.linalg.norm(up_hint) < 1e-6:
        up_hint = np.array([0.0, 1.0, 0.0])
    else:
        up_hint /= np.linalg.norm(up_hint)
    scan_up = np.array([0.0, 1.0, 0.0])
    scan_up -= xax * float(scan_up @ xax)
    if np.linalg.norm(scan_up) > 0.2 and float(scan_up @ up_hint) > 0.3:
        yax = scan_up / np.linalg.norm(scan_up)
    else:
        yax = up_hint
    zax = np.cross(xax, yax)
    zax /= np.linalg.norm(zax)
    if float((nose - mid) @ zax) < 0.0:
        zax = -zax
        yax = np.cross(zax, xax)

    R0 = np.stack([xax, yax, zax], axis=0)
    RS = scale_factor * R0
    sx, sy, sz = shift_xyz
    target_mid = np.array([float(sx), OPT_Y + float(sy), LENS_PLANE_Z - float(eye_relief_mm) + float(sz)])
    T0 = np.eye(4)
    T0[:3, :3] = RS
    T0[:3, 3] = target_mid - RS @ mid

    th = math.radians(float(face_pitch_deg))
    Rp = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]])
    Tp = np.eye(4)
    Tp[:3, :3] = Rp
    Tp[:3, 3] = target_mid - Rp @ target_mid
    T = Tp @ T0

    pL_h = T[:3, :3] @ pL + T[:3, 3]
    pR_h = T[:3, :3] @ pR + T[:3, 3]
    nose_h = T[:3, :3] @ nose + T[:3, 3]
    return T, dict(
        raw_ipd_mm=round(raw_ipd, 2),
        ipd_scale_factor=round(scale_factor, 4),
        measured_ipd_mm=round(ipd, 2),
        eye_relief_mm=round(float(eye_relief_mm), 2),
        face_pitch_deg=round(float(face_pitch_deg), 2),
        pupil_L_headset=np.round(pL_h, 2).tolist(),
        pupil_R_headset=np.round(pR_h, 2).tolist(),
        nose_tip_headset=np.round(nose_h, 2).tolist(),
        nose_to_lens_plane_mm=round(float(LENS_PLANE_Z - nose_h[2]), 2),
    )


def place_face_in_headset(fused_mesh_path: str | Path, out_path: str | Path,
                          pupil_L, pupil_R, nose_tip,
                          eye_relief_mm: float = 16.5,
                          face_pitch_deg: float = 5.0,
                          shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                          known_ipd_mm: float | None = None) -> dict:
    """Transform fused face mesh into Valve Steam Frame headset coordinates and save PLY."""
    T, info = compute_headset_transform(
        pupil_L, pupil_R, nose_tip, eye_relief_mm, face_pitch_deg, shift_xyz, known_ipd_mm=known_ipd_mm
    )
    m = read_mesh(fused_mesh_path)
    m.transform(T)
    write_ply(out_path, m)
    info["transform_4x4"] = T.tolist()
    info["placed_mesh"] = str(out_path)
    return info
