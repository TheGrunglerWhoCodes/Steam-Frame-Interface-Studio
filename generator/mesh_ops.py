"""Portable Geometry, Raycasting, SDF, PLY I/O, ICP & Surface Ops.

Provides a unified backend that runs identically in:
  1. Native Python with Open3D (fastest local CLI / Flask server)
  2. Browser Pyodide WebAssembly with JS BVH Raycaster (`js._bvhBridge`)
  3. Pure NumPy/SciPy fallback (for headless environments without Open3D)
"""
from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_FORCE_PORTABLE = os.environ.get("STEAM_FRAME_FORCE_PORTABLE", "").strip().lower() in ("1", "true", "yes")
IS_PYODIDE = ("pyodide" in sys.modules) or (sys.platform == "emscripten")

if not _FORCE_PORTABLE and not IS_PYODIDE:
    try:
        import open3d as _o3d
        HAS_OPEN3D = True
    except Exception:
        _o3d = None
        HAS_OPEN3D = False
else:
    _o3d = None
    HAS_OPEN3D = False


def _get_js_bvh():
    if not IS_PYODIDE:
        return None
    try:
        import js  # type: ignore
        return getattr(js, "_bvhBridge", None)
    except Exception:
        return None


# --------------------------------------------------------------------------- Mesh Data & Normals
def compute_triangle_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(lens, 1e-12)


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(lens, 1e-12)


class SimpleMesh:
    """Lightweight triangle mesh container compatible with native & Pyodide pipelines."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray,
                 vertex_colors: np.ndarray | None = None,
                 vertex_normals: np.ndarray | None = None):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        if vertex_colors is not None and len(vertex_colors) == len(self.vertices):
            self.vertex_colors = np.clip(np.asarray(vertex_colors, dtype=np.float64), 0.0, 1.0)
        else:
            self.vertex_colors = None
        self.vertex_normals = (
            np.asarray(vertex_normals, dtype=np.float64)
            if (vertex_normals is not None and len(vertex_normals) == len(self.vertices))
            else None
        )
        self.triangle_normals: np.ndarray | None = None

    def copy(self) -> "SimpleMesh":
        return SimpleMesh(
            self.vertices.copy(),
            self.faces.copy(),
            None if self.vertex_colors is None else self.vertex_colors.copy(),
            None if self.vertex_normals is None else self.vertex_normals.copy(),
        )

    def compute_vertex_normals(self) -> np.ndarray:
        self.vertex_normals = compute_vertex_normals(self.vertices, self.faces)
        return self.vertex_normals

    def compute_triangle_normals(self) -> np.ndarray:
        self.triangle_normals = compute_triangle_normals(self.vertices, self.faces)
        return self.triangle_normals

    def transform(self, T: np.ndarray) -> "SimpleMesh":
        T = np.asarray(T, dtype=np.float64)
        R = T[:3, :3]
        t = T[:3, 3]
        self.vertices = self.vertices @ R.T + t[None, :]
        if self.vertex_normals is not None:
            vn = self.vertex_normals @ R.T
            self.vertex_normals = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        if self.triangle_normals is not None:
            tn = self.triangle_normals @ R.T
            self.triangle_normals = tn / np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-12)
        return self


# --------------------------------------------------------------------------- Fast Portable PLY I/O
def write_ply(path: str | Path, mesh: SimpleMesh) -> None:
    """Write binary little-endian PLY (vertices + optional RGB colors + triangle faces)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    has_col = mesh.vertex_colors is not None and len(mesh.vertex_colors) == len(v)
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(v)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_col:
        header.extend([
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ])
    header.extend([
        f"element face {len(f)}",
        "property list uchar int vertex_indices",
        "end_header\n",
    ])

    with open(p, "wb") as fp:
        fp.write("\n".join(header).encode("ascii"))
        if has_col:
            c = np.clip(np.round(mesh.vertex_colors * 255.0), 0, 255).astype(np.uint8)
            dt_v = np.dtype([
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ])
            vbuf = np.empty(len(v), dtype=dt_v)
            vbuf["x"] = v[:, 0]
            vbuf["y"] = v[:, 1]
            vbuf["z"] = v[:, 2]
            vbuf["r"] = c[:, 0]
            vbuf["g"] = c[:, 1]
            vbuf["b"] = c[:, 2]
            fp.write(vbuf.tobytes())
        else:
            fp.write(np.ascontiguousarray(v, dtype="<f4").tobytes())

        dt_f = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
        fbuf = np.empty(len(f), dtype=dt_f)
        fbuf["n"] = 3
        fbuf["i0"] = f[:, 0]
        fbuf["i1"] = f[:, 1]
        fbuf["i2"] = f[:, 2]
        fp.write(fbuf.tobytes())


_PLY_TYPE_MAP = {
    "char": "i1", "int8": "i1",
    "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2",
    "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4",
    "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def _read_ply_fast(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Low-memory direct NumPy reader for binary little/big-endian triangle PLY files.

    Avoids trimesh's multi-copy dict overhead (~5x lower peak RAM on iOS/mobile WASM!).
    Returns None to fall back to trimesh for ASCII, non-triangle polygons, or exotic layouts.
    """
    try:
        with open(path, "rb") as fp:
            magic = fp.readline().strip()
            if magic != b"ply":
                return None
            endian = None
            elements = []
            cur_elem = None
            while True:
                raw_line = fp.readline()
                if not raw_line:
                    return None
                line = raw_line.decode("ascii", errors="ignore").strip()
                if not line or line.startswith("comment") or line.startswith("obj_info"):
                    continue
                if line == "end_header":
                    break
                parts = line.split()
                if parts[0] == "format":
                    if parts[1] == "binary_little_endian":
                        endian = "<"
                    elif parts[1] == "binary_big_endian":
                        endian = ">"
                    else:
                        return None
                elif parts[0] == "element" and len(parts) >= 3:
                    cur_elem = {"name": parts[1], "count": int(parts[2]), "props": []}
                    elements.append(cur_elem)
                elif parts[0] == "property" and cur_elem is not None:
                    cur_elem["props"].append(parts[1:])

            if endian is None or not elements:
                return None
            # Require vertex first and face second (standard Heges / EM3D / Polycam / our own PLY layout)
            if elements[0]["name"] != "vertex":
                return None

            v_elem = elements[0]
            n_v = v_elem["count"]
            if n_v <= 0:
                return None
            v_fields = []
            for p_spec in v_elem["props"]:
                if p_spec[0] == "list" or len(p_spec) < 2:
                    return None
                dt_code = _PLY_TYPE_MAP.get(p_spec[0])
                if dt_code is None:
                    return None
                v_fields.append((p_spec[1], endian + dt_code))
            v_dtype = np.dtype(v_fields)
            v_names = set(v_dtype.names or ())
            if not {"x", "y", "z"}.issubset(v_names):
                return None

            v_raw = np.fromfile(fp, dtype=v_dtype, count=n_v)
            if len(v_raw) != n_v:
                return None
            verts = np.empty((n_v, 3), dtype=np.float64)
            verts[:, 0] = v_raw["x"]
            verts[:, 1] = v_raw["y"]
            verts[:, 2] = v_raw["z"]

            colors = None
            if {"red", "green", "blue"}.issubset(v_names):
                c_keys = ("red", "green", "blue")
            elif {"r", "g", "b"}.issubset(v_names):
                c_keys = ("r", "g", "b")
            else:
                c_keys = None
            if c_keys is not None:
                c0 = v_raw[c_keys[0]]
                scale = 255.0 if np.issubdtype(c0.dtype, np.integer) else 1.0
                colors = np.empty((n_v, 3), dtype=np.float64)
                colors[:, 0] = c0 / scale
                colors[:, 1] = v_raw[c_keys[1]] / scale
                colors[:, 2] = v_raw[c_keys[2]] / scale
            del v_raw

            # Read faces if present
            f_elem = next((el for el in elements[1:] if el["name"] == "face"), None)
            if f_elem is None or f_elem["count"] <= 0:
                return None
            # Only fast-path when face immediately follows vertex and has a single list property
            if elements[1]["name"] != "face" or len(f_elem["props"]) != 1:
                return None
            fp_spec = f_elem["props"][0]
            if fp_spec[0] != "list" or len(fp_spec) < 4:
                return None
            cnt_code = _PLY_TYPE_MAP.get(fp_spec[1])
            idx_code = _PLY_TYPE_MAP.get(fp_spec[2])
            if cnt_code is None or idx_code is None:
                return None
            n_f = f_elem["count"]
            tri_dtype = np.dtype([("n", endian + cnt_code), ("i0", endian + idx_code), ("i1", endian + idx_code), ("i2", endian + idx_code)])
            pos_before_faces = fp.tell()
            f_raw = np.fromfile(fp, dtype=tri_dtype, count=n_f)
            if len(f_raw) == n_f and bool(np.all(f_raw["n"] == 3)):
                faces = np.empty((n_f, 3), dtype=np.int32)
                faces[:, 0] = f_raw["i0"]
                faces[:, 1] = f_raw["i1"]
                faces[:, 2] = f_raw["i2"]
                del f_raw
                return verts, faces, colors
            # Non-triangle faces present: let trimesh triangulate
            fp.seek(pos_before_faces)
            return None
    except Exception:
        return None


def read_mesh(path: str | Path) -> SimpleMesh:
    """Load .ply/.obj/.stl/.glb into SimpleMesh (with vertex colors when present)."""
    p = Path(path)
    ext = p.suffix.lower()
    verts = None
    faces = None
    colors = None

    if ext == ".ply" and HAS_OPEN3D:
        m_o3d = _o3d.io.read_triangle_mesh(str(p))
        if len(m_o3d.vertices) > 0 and len(m_o3d.triangles) > 0:
            verts = np.asarray(m_o3d.vertices, dtype=np.float64)
            faces = np.asarray(m_o3d.triangles, dtype=np.int32)
            if m_o3d.has_vertex_colors():
                colors = np.asarray(m_o3d.vertex_colors, dtype=np.float64)

    if verts is None and ext == ".ply":
        fast = _read_ply_fast(p)
        if fast is not None:
            verts, faces, colors = fast

    if verts is None:
        tm = trimesh.load(str(p), force="mesh", process=False)
        if isinstance(tm, trimesh.Scene):
            geoms = [g for g in tm.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
            if not geoms:
                raise ValueError(f"Scan '{p.name}' contains no triangle geometry.")
            tm = trimesh.util.concatenate(geoms)
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int32)
        if hasattr(tm.visual, "to_color"):
            try:
                vc = np.asarray(tm.visual.to_color().vertex_colors, dtype=np.float64)
                if len(vc) == len(verts):
                    colors = vc[:, :3] / 255.0
            except Exception:
                pass
        elif getattr(tm.visual, "vertex_colors", None) is not None and len(tm.visual.vertex_colors) == len(verts):
            colors = np.asarray(tm.visual.vertex_colors[:, :3], dtype=np.float64) / 255.0
        del tm

    m = SimpleMesh(verts, faces, colors)
    if len(verts) > 0 and len(faces) > 0:
        m.compute_vertex_normals()
    return m


# --------------------------------------------------------------------------- Topology, Smoothing & Decimation
def select_vertices_and_largest_component(mesh: SimpleMesh, keep_vert_mask: np.ndarray) -> SimpleMesh:
    """Keep triangles whose 3 vertices satisfy keep_vert_mask, then retain largest connected component."""
    keep_vert_mask = np.asarray(keep_vert_mask, dtype=bool)
    f = mesh.faces
    tri_keep = keep_vert_mask[f[:, 0]] & keep_vert_mask[f[:, 1]] & keep_vert_mask[f[:, 2]]
    if tri_keep.sum() < 10:
        f_sub = f.copy()
    else:
        f_sub = f[tri_keep]

    # Connected components over undirected vertex adjacency (3 int32 edges per tri -> 4x lower peak RAM!)
    n_v = len(mesh.vertices)
    if len(f_sub) > 0:
        rows = np.concatenate([f_sub[:, 0], f_sub[:, 1], f_sub[:, 2]]).astype(np.int32, copy=False)
        cols = np.concatenate([f_sub[:, 1], f_sub[:, 2], f_sub[:, 0]]).astype(np.int32, copy=False)
        adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
        del rows, cols
        n_comp, labels = connected_components(adj, directed=False)
        del adj
        if n_comp > 1:
            tri_labels = labels[f_sub[:, 0]]
            counts = np.bincount(tri_labels)
            big = int(np.argmax(counts))
            f_sub = f_sub[tri_labels == big]

    # Compact unreferenced vertices
    used, inv = np.unique(f_sub.ravel(), return_inverse=True)
    v_new = mesh.vertices[used]
    f_new = inv.reshape(-1, 3).astype(np.int32)
    c_new = None if mesh.vertex_colors is None else mesh.vertex_colors[used]
    out = SimpleMesh(v_new, f_new, c_new)
    out.compute_vertex_normals()
    return out


def taubin_smooth(
    mesh: SimpleMesh,
    n_iter: int = 4,
    lam: float = 0.45,
    mu: float = -0.48,
    drop_folded: bool = False,
) -> SimpleMesh:
    """Volume-preserving Taubin Laplacian surface smoothing (pure NumPy/SciPy)."""
    v0 = mesh.vertices
    v = v0.copy()
    f = mesh.faces
    n_v = len(v)
    if n_v < 4 or len(f) < 2:
        return mesh.copy()

    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    adj = sparse.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_v, n_v)).tocsr()
    del rows, cols
    adj.data[:] = 1.0  # deduplicate shared edges
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    W = sparse.diags(inv_deg) @ adj
    del adj, deg, inv_deg

    for _ in range(n_iter):
        v = v + lam * (W @ v - v)
        v = v + mu * (W @ v - v)
    del W

    f_out = f.copy()
    if drop_folded and len(f_out):
        v0_f32 = v0.astype(np.float32, copy=False)
        v_f32 = v.astype(np.float32, copy=False)
        fn0 = np.cross(v0_f32[f_out[:, 1]] - v0_f32[f_out[:, 0]], v0_f32[f_out[:, 2]] - v0_f32[f_out[:, 0]])
        fn1 = np.cross(v_f32[f_out[:, 1]] - v_f32[f_out[:, 0]], v_f32[f_out[:, 2]] - v_f32[f_out[:, 0]])
        keep = (fn0 * fn1).sum(axis=1) > 0.0
        del v0_f32, v_f32, fn0, fn1
        if not keep.all():
            f_out = f_out[keep]

    out = SimpleMesh(v, f_out, None if mesh.vertex_colors is None else mesh.vertex_colors.copy())
    out.compute_vertex_normals()
    return out


def decimate_preview_mesh(mesh: SimpleMesh, target_tris: int = 45000) -> SimpleMesh:
    """Decimate mesh for silky interactive 3D preview (Open3D quadric natively, vertex clustering in WASM)."""
    if len(mesh.faces) <= target_tris:
        return mesh.copy()

    if HAS_OPEN3D:
        om = _o3d.geometry.TriangleMesh(
            _o3d.utility.Vector3dVector(mesh.vertices),
            _o3d.utility.Vector3iVector(mesh.faces),
        )
        if mesh.vertex_colors is not None:
            om.vertex_colors = _o3d.utility.Vector3dVector(mesh.vertex_colors)
        om = om.simplify_quadric_decimation(target_tris)
        out = SimpleMesh(
            np.asarray(om.vertices, dtype=np.float64),
            np.asarray(om.triangles, dtype=np.int32),
            np.asarray(om.vertex_colors, dtype=np.float64) if om.has_vertex_colors() else None,
        )
        out.compute_vertex_normals()
        return out

    # Fast portable vertex-grid clustering targeting ~target_tris triangles
    v = mesh.vertices
    f = mesh.faces
    c = mesh.vertex_colors
    ratio = math.sqrt(len(f) / float(target_tris))
    # Estimate median edge length to pick cluster voxel size
    sample_f = f[:: max(len(f) // 2000, 1)]
    el = np.linalg.norm(v[sample_f[:, 1]] - v[sample_f[:, 0]], axis=1)
    edge_med = float(np.median(el)) if len(el) else 1.0
    voxel = max(edge_med * ratio * 1.15, 0.4)

    vmin = v.min(axis=0)
    keys = np.floor((v - vmin) / voxel).astype(np.int64)
    # Hash 3D integer cell coords into 1D keys
    stride_y = int(keys[:, 1].max()) + 2
    stride_z = int(keys[:, 2].max()) + 2
    flat_keys = (keys[:, 0] * stride_y + keys[:, 1]) * stride_z + keys[:, 2]
    uniq_k, inv = np.unique(flat_keys, return_inverse=True)
    n_new = len(uniq_k)

    counts = np.bincount(inv, minlength=n_new).astype(np.float64)[:, None]
    v_new = np.zeros((n_new, 3), dtype=np.float64)
    np.add.at(v_new, inv, v)
    v_new /= np.maximum(counts, 1.0)

    c_new = None
    if c is not None:
        c_new = np.zeros((n_new, 3), dtype=np.float64)
        np.add.at(c_new, inv, c)
        c_new /= np.maximum(counts, 1.0)

    f_mapped = inv[f]
    non_deg = (f_mapped[:, 0] != f_mapped[:, 1]) & (f_mapped[:, 1] != f_mapped[:, 2]) & (f_mapped[:, 2] != f_mapped[:, 0])
    f_new = f_mapped[non_deg].astype(np.int32)
    del f_mapped
    if len(f_new):
        # Drop folded/inverted-winding triangles and zero-area slivers created by voxel collapse (float32 for low RAM)
        f_orig = f[non_deg]
        v_f32 = v.astype(np.float32, copy=False)
        vn_f32 = v_new.astype(np.float32, copy=False)
        fn_orig = np.cross(v_f32[f_orig[:, 1]] - v_f32[f_orig[:, 0]], v_f32[f_orig[:, 2]] - v_f32[f_orig[:, 0]])
        fn_new = np.cross(vn_f32[f_new[:, 1]] - vn_f32[f_new[:, 0]], vn_f32[f_new[:, 2]] - vn_f32[f_new[:, 0]])
        orig_len = np.linalg.norm(fn_orig, axis=1)
        new_len = np.linalg.norm(fn_new, axis=1)
        valid = (
            (new_len > 1e-6)
            & (orig_len > 1e-12)
            & ((fn_new * fn_orig).sum(axis=1) > 0.15 * new_len * orig_len)
        )
        del f_orig, v_f32, vn_f32, fn_orig, fn_new, orig_len, new_len
        f_new = f_new[valid]
        del valid
    del non_deg
    if len(f_new):
        # Deduplicate unordered vertex triplets so [a,b,c] and [a,c,b] never double-blend in WebGL
        f_sorted = np.sort(f_new, axis=1)
        _, uniq_idx = np.unique(f_sorted, axis=0, return_index=True)
        del f_sorted
        f_new = f_new[np.sort(uniq_idx)]
        del uniq_idx
        # Compact any unreferenced vertices
        used, inv2 = np.unique(f_new.ravel(), return_inverse=True)
        v_new = v_new[used]
        f_new = inv2.reshape(-1, 3).astype(np.int32)
        if c_new is not None:
            c_new = c_new[used]
        del used, inv2
    out = SimpleMesh(v_new, f_new, c_new)
    out.compute_vertex_normals()
    return out


# --------------------------------------------------------------------------- Portable Point-to-Plane ICP
def voxel_downsample_pts(pts: np.ndarray, nrms: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) == 0:
        return pts, nrms
    pmin = pts.min(axis=0)
    keys = np.floor((pts - pmin) / float(voxel)).astype(np.int64)
    sy = int(keys[:, 1].max()) + 2
    sz = int(keys[:, 2].max()) + 2
    fk = (keys[:, 0] * sy + keys[:, 1]) * sz + keys[:, 2]
    uniq, inv = np.unique(fk, return_inverse=True)
    n = len(uniq)
    cnt = np.bincount(inv, minlength=n).astype(np.float64)[:, None]
    p_out = np.zeros((n, 3), dtype=np.float64)
    n_out = np.zeros((n, 3), dtype=np.float64)
    np.add.at(p_out, inv, pts)
    np.add.at(n_out, inv, nrms)
    p_out /= np.maximum(cnt, 1.0)
    n_out /= np.maximum(np.linalg.norm(n_out, axis=1, keepdims=True), 1e-12)
    return p_out, n_out


def icp_point_to_plane(
    src_pts: np.ndarray,
    src_nrms: np.ndarray,
    tgt_pts: np.ndarray,
    tgt_nrms: np.ndarray,
    init_T: np.ndarray,
    dists: tuple[float, ...] = (20.0, 10.0, 5.0, 2.5, 1.2),
    max_iter: int = 50,
) -> tuple[np.ndarray, float, float]:
    """Multi-scale Tukey-IRLS point-to-plane rigid ICP (Open3D natively, NumPy/SciPy in browser)."""
    if HAS_OPEN3D:
        src_p = _o3d.geometry.PointCloud(_o3d.utility.Vector3dVector(src_pts))
        src_p.normals = _o3d.utility.Vector3dVector(src_nrms)
        tgt_p = _o3d.geometry.PointCloud(_o3d.utility.Vector3dVector(tgt_pts))
        tgt_p.normals = _o3d.utility.Vector3dVector(tgt_nrms)
        T = np.array(init_T, dtype=np.float64)
        res = None
        for dist in dists:
            est = _o3d.pipelines.registration.TransformationEstimationPointToPlane(
                _o3d.pipelines.registration.TukeyLoss(k=dist)
            )
            res = _o3d.pipelines.registration.registration_icp(
                src_p, tgt_p, dist, T, est,
                _o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80),
            )
            T = np.array(res.transformation, dtype=np.float64)
        return T, float(res.fitness), float(res.inlier_rmse)

    # Pure NumPy/SciPy Tukey-IRLS point-to-plane ICP (linearized SE(3) normal equations)
    tree = cKDTree(tgt_pts)
    T = np.array(init_T, dtype=np.float64)
    n_src = len(src_pts)
    fitness = 0.0
    rmse = 0.0

    for dist in dists:
        k_tukey = float(dist)
        for _ in range(max_iter):
            P = src_pts @ T[:3, :3].T + T[:3, 3][None, :]
            d, idx = tree.query(P, distance_upper_bound=dist)
            inlier = np.isfinite(d) & (idx < len(tgt_pts))
            n_in = int(inlier.sum())
            if n_in < 16:
                break
            Pi = P[inlier]
            Qi = tgt_pts[idx[inlier]]
            Ni = tgt_nrms[idx[inlier]]
            # Point-to-plane signed residual r = (Pi - Qi) . Ni
            r = np.einsum("ij,ij->i", Pi - Qi, Ni)
            # Tukey biweight robust IRLS weight
            u = r / max(k_tukey, 1e-6)
            w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            w_ok = w > 1e-9
            if int(w_ok.sum()) < 16:
                break
            Pi, Ni, r, w = Pi[w_ok], Ni[w_ok], r[w_ok], w[w_ok]
            # Jacobian rows: [Pi x Ni, Ni] for delta = [wx, wy, wz, tx, ty, tz]
            J = np.hstack([np.cross(Pi, Ni), Ni])
            Jw = J * w[:, None]
            H = Jw.T @ J + 1e-7 * np.eye(6)
            g = -(Jw.T @ r)
            try:
                dx = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break

            # Exponential map / Rodrigues update for small SO(3) rotation + translation
            omega = dx[:3]
            trans = dx[3:]
            ang = float(np.linalg.norm(omega))
            dT = np.eye(4)
            if ang > 1e-12:
                k = omega / ang
                K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
                dT[:3, :3] = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
            dT[:3, 3] = trans
            T = dT @ T

            fitness = n_in / max(float(n_src), 1.0)
            rmse = float(np.sqrt(np.mean(d[inlier] ** 2)))
            if np.linalg.norm(dx[:3]) < 1e-5 and np.linalg.norm(dx[3:]) < 1e-4:
                break

    return T, fitness, rmse


# --------------------------------------------------------------------------- Portable Marching Cubes
def marching_cubes_isosurface(field: np.ndarray, origin: np.ndarray, spacing: float) -> trimesh.Trimesh | None:
    """Extract 0.0 isosurface from 3D scalar field (nx, ny, nz) and Taubin-smooth it."""
    try:
        from skimage.measure import marching_cubes  # type: ignore
        if not (field.min() < 0.0 < field.max()):
            return None
        verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(spacing, spacing, spacing))
        if len(verts) < 20 or len(faces) < 20:
            return None
        verts = verts + np.asarray(origin, dtype=np.float64)[None, :]
        sm = taubin_smooth(SimpleMesh(verts, faces.astype(np.int32)), n_iter=16, lam=0.45, mu=-0.48)
        tm = trimesh.Trimesh(sm.vertices, sm.faces, process=True)
        tm.fix_normals()
        return tm
    except ImportError:
        pass

    # Fallback to PyVista when skimage is not installed in local venv
    import pyvista as pv  # type: ignore
    grid = pv.ImageData(
        dimensions=field.shape,
        spacing=(spacing, spacing, spacing),
        origin=tuple(float(x) for x in origin),
    )
    grid.point_data["f"] = field.ravel(order="F")
    iso = grid.contour([0.0], scalars="f")
    if iso.n_points < 20 or iso.n_cells < 20:
        return None
    iso_tri = iso.triangulate().smooth_taubin(n_iter=16, pass_band=0.1)
    faces = iso_tri.faces.reshape(-1, 4)[:, 1:4]
    tm = trimesh.Trimesh(iso_tri.points, faces, process=True)
    tm.fix_normals()
    return tm


# --------------------------------------------------------------------------- Portable Raycasting & SDF Scene
class _NumpyBVH:
    """Pure NumPy/SciPy fallback BVH (used only if neither Open3D nor JS BVH is available)."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray):
        self.v = np.ascontiguousarray(verts, dtype=np.float64)
        self.f = np.ascontiguousarray(faces, dtype=np.int32)
        self.v0 = self.v[self.f[:, 0]]
        self.v1 = self.v[self.f[:, 1]]
        self.v2 = self.v[self.f[:, 2]]
        self.fn = compute_triangle_normals(self.v, self.f)
        self.centroids = (self.v0 + self.v1 + self.v2) / 3.0
        self.tri_radii = np.max(
            np.linalg.norm(np.stack([self.v0, self.v1, self.v2], axis=1) - self.centroids[:, None, :], axis=2),
            axis=1,
        )
        self.max_r = float(self.tri_radii.max()) if len(self.tri_radii) else 1.0
        self.tree = cKDTree(self.centroids)
        # Build binary AABB tree for fast raycasting
        n_f = len(self.f)
        self.tri_min = np.minimum(np.minimum(self.v0, self.v1), self.v2)
        self.tri_max = np.maximum(np.maximum(self.v0, self.v1), self.v2)
        self.order = np.arange(n_f, dtype=np.int32)
        self.nodes_min: list[np.ndarray] = []
        self.nodes_max: list[np.ndarray] = []
        self.nodes_left: list[int] = []
        self.nodes_right: list[int] = []  # if left < 0: leaf start = -left - 1, count = right
        if n_f > 0:
            self._build_node(0, n_f)
        self.bmin_arr = np.array(self.nodes_min, dtype=np.float64) if self.nodes_min else np.zeros((0, 3))
        self.bmax_arr = np.array(self.nodes_max, dtype=np.float64) if self.nodes_max else np.zeros((0, 3))

    def _build_node(self, start: int, end: int) -> int:
        idx = len(self.nodes_min)
        sub = self.order[start:end]
        bmin = self.tri_min[sub].min(axis=0)
        bmax = self.tri_max[sub].max(axis=0)
        self.nodes_min.append(bmin)
        self.nodes_max.append(bmax)
        self.nodes_left.append(-start - 1)
        self.nodes_right.append(end - start)
        if end - start <= 12:
            return idx
        axis = int(np.argmax(bmax - bmin))
        c_ax = self.centroids[sub, axis]
        med = float(np.median(c_ax))
        left_mask = c_ax <= med
        n_left = int(left_mask.sum())
        if n_left == 0 or n_left == len(sub):
            mid = (start + end) // 2
        else:
            self.order[start:end] = np.concatenate([sub[left_mask], sub[~left_mask]])
            mid = start + n_left
        li = self._build_node(start, mid)
        ri = self._build_node(mid, end)
        self.nodes_left[idx] = li
        self.nodes_right[idx] = ri
        return idx

    def cast_rays(self, rays: np.ndarray) -> dict[str, np.ndarray]:
        n = len(rays)
        t_hit = np.full(n, np.inf, dtype=np.float32)
        prim_id = np.full(n, -1, dtype=np.int32)
        prim_nrm = np.zeros((n, 3), dtype=np.float32)
        if len(self.f) == 0 or n == 0:
            return dict(t_hit=t_hit, primitive_ids=prim_id, primitive_normals=prim_nrm)

        bmin_a, bmax_a = self.bmin_arr, self.bmax_arr
        n_left, n_right = self.nodes_left, self.nodes_right
        order = self.order
        v0, v1, v2, fn = self.v0, self.v1, self.v2, self.fn

        for ri in range(n):
            ox, oy, oz, dx, dy, dz = rays[ri]
            inv_dx = 1.0 / dx if abs(dx) > 1e-12 else 1e12
            inv_dy = 1.0 / dy if abs(dy) > 1e-12 else 1e12
            inv_dz = 1.0 / dz if abs(dz) > 1e-12 else 1e12
            best_t = float("inf")
            best_f = -1
            stack = [0]
            while stack:
                ni = stack.pop()
                mn = bmin_a[ni]
                mx = bmax_a[ni]
                t1 = (mn[0] - ox) * inv_dx; t2 = (mx[0] - ox) * inv_dx
                tmin = t1 if t1 < t2 else t2; tmax = t2 if t1 < t2 else t1
                t1 = (mn[1] - oy) * inv_dy; t2 = (mx[1] - oy) * inv_dy
                if (t1 if t1 < t2 else t2) > tmin: tmin = t1 if t1 < t2 else t2
                if (t2 if t1 < t2 else t1) < tmax: tmax = t2 if t1 < t2 else t1
                t1 = (mn[2] - oz) * inv_dz; t2 = (mx[2] - oz) * inv_dz
                if (t1 if t1 < t2 else t2) > tmin: tmin = t1 if t1 < t2 else t2
                if (t2 if t1 < t2 else t1) < tmax: tmax = t2 if t1 < t2 else t1
                if tmax < 0.0 or tmin > tmax or tmin > best_t:
                    continue
                lf = n_left[ni]
                if lf < 0:
                    st = -lf - 1
                    cnt = n_right[ni]
                    tris = order[st:st + cnt]
                    # Vectorized Möller-Trumbore over leaf triangles
                    a = v0[tris]
                    e1 = v1[tris] - a
                    e2 = v2[tris] - a
                    px = dy * e2[:, 2] - dz * e2[:, 1]
                    py = dz * e2[:, 0] - dx * e2[:, 2]
                    pz = dx * e2[:, 1] - dy * e2[:, 0]
                    det = e1[:, 0] * px + e1[:, 1] * py + e1[:, 2] * pz
                    ok = np.abs(det) > 1e-10
                    if not ok.any():
                        continue
                    inv_det = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
                    tx = ox - a[:, 0]; ty = oy - a[:, 1]; tz = oz - a[:, 2]
                    u = (tx * px + ty * py + tz * pz) * inv_det
                    ok &= (u >= -1e-6) & (u <= 1.0 + 1e-6)
                    if not ok.any():
                        continue
                    qx = ty * e1[:, 2] - tz * e1[:, 1]
                    qy = tz * e1[:, 0] - tx * e1[:, 2]
                    qz = tx * e1[:, 1] - ty * e1[:, 0]
                    v_b = (dx * qx + dy * qy + dz * qz) * inv_det
                    ok &= (v_b >= -1e-6) & (u + v_b <= 1.0 + 1e-6)
                    if not ok.any():
                        continue
                    t_c = (e2[:, 0] * qx + e2[:, 1] * qy + e2[:, 2] * qz) * inv_det
                    ok &= (t_c > 1e-7) & (t_c < best_t)
                    if ok.any():
                        t_masked = np.where(ok, t_c, np.inf)
                        j = int(np.argmin(t_masked))
                        best_t = float(t_masked[j])
                        best_f = int(tris[j])
                else:
                    stack.append(n_right[ni])
                    stack.append(lf)
            if best_f >= 0:
                t_hit[ri] = best_t
                prim_id[ri] = best_f
                prim_nrm[ri] = fn[best_f]
        return dict(t_hit=t_hit, primitive_ids=prim_id, primitive_normals=prim_nrm)

    def compute_signed_distance(self, pts: np.ndarray) -> np.ndarray:
        """Exact unsigned distance via trimesh/KDTree + parity sign via raycasting."""
        pts = np.asarray(pts, dtype=np.float64)
        n = len(pts)
        if n == 0 or len(self.f) == 0:
            return np.full(n, 999.0, dtype=np.float32)
        tm = trimesh.Trimesh(self.v, self.f, process=False)
        _, dist, _ = trimesh.proximity.closest_point(tm, pts)
        # Determine inside/outside via generalized winding or parity ray along oblique dir
        d_ray = np.array([0.812341, 0.431721, 0.391847], dtype=np.float64)
        d_ray /= np.linalg.norm(d_ray)
        signs = np.ones(n, dtype=np.float64)
        for i in range(n):
            ox, oy, oz = pts[i]
            # Count all positive hits along oblique ray
            hits = 0
            stack = [0]
            inv_dx, inv_dy, inv_dz = 1.0 / d_ray[0], 1.0 / d_ray[1], 1.0 / d_ray[2]
            while stack:
                ni = stack.pop()
                mn, mx = self.bmin_arr[ni], self.bmax_arr[ni]
                t1 = (mn[0] - ox) * inv_dx; t2 = (mx[0] - ox) * inv_dx
                tmin = min(t1, t2); tmax = max(t1, t2)
                t1 = (mn[1] - oy) * inv_dy; t2 = (mx[1] - oy) * inv_dy
                tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2))
                t1 = (mn[2] - oz) * inv_dz; t2 = (mx[2] - oz) * inv_dz
                tmin = max(tmin, min(t1, t2)); tmax = min(tmax, max(t1, t2))
                if tmax < 0.0 or tmin > tmax:
                    continue
                lf = self.nodes_left[ni]
                if lf < 0:
                    st = -lf - 1
                    tris = self.order[st:st + self.nodes_right[ni]]
                    a = self.v0[tris]; e1 = self.v1[tris] - a; e2 = self.v2[tris] - a
                    p = np.cross(d_ray[None, :], e2)
                    det = np.einsum("ij,ij->i", e1, p)
                    ok = np.abs(det) > 1e-10
                    if not ok.any(): continue
                    inv_d = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
                    tv = pts[i][None, :] - a
                    u = np.einsum("ij,ij->i", tv, p) * inv_d
                    q = np.cross(tv, e1)
                    vb = np.einsum("j,ij->i", d_ray, q) * inv_d
                    tc = np.einsum("ij,ij->i", e2, q) * inv_d
                    hits += int((ok & (u >= 0.0) & (vb >= 0.0) & (u + vb <= 1.0) & (tc > 1e-7)).sum())
                else:
                    stack.append(self.nodes_right[ni])
                    stack.append(lf)
            if (hits % 2) == 1:
                signs[i] = -1.0
        return (dist * signs).astype(np.float32)


class RaycastingScene:
    """Unified high-speed Raycasting + Signed-Distance scene across Native Open3D & Browser JS BVH."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        v = np.ascontiguousarray(vertices, dtype=np.float32)
        f = np.ascontiguousarray(faces, dtype=np.int32)
        self._mode = "numpy"
        self._o3d_sc = None
        self._js_bridge = None
        self._js_id = -1
        self._np_bvh = None

        js_bvh = _get_js_bvh()
        if js_bvh is not None:
            self._mode = "js_bvh"
            self._js_bridge = js_bvh
            self._js_id = int(js_bvh.buildScene(v.ravel(), f.ravel()))
        elif HAS_OPEN3D:
            self._mode = "open3d"
            sc = _o3d.t.geometry.RaycastingScene()
            om = _o3d.geometry.TriangleMesh(
                _o3d.utility.Vector3dVector(np.array(vertices, dtype=np.float64, copy=True)),
                _o3d.utility.Vector3iVector(np.array(faces, dtype=np.int32, copy=True)),
            )
            sc.add_triangles(_o3d.t.geometry.TriangleMesh.from_legacy(om))
            self._o3d_sc = sc
        else:
            self._mode = "numpy"
            self._np_bvh = _NumpyBVH(vertices, faces)

    @classmethod
    def from_trimesh(cls, tm: trimesh.Trimesh) -> "RaycastingScene":
        return cls(np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int32))

    @classmethod
    def from_mesh(cls, m: SimpleMesh) -> "RaycastingScene":
        return cls(m.vertices, m.faces)

    def close(self) -> None:
        if self._mode == "js_bvh" and self._js_bridge is not None and self._js_id >= 0:
            try:
                self._js_bridge.freeScene(self._js_id)
            except Exception:
                pass
            self._js_id = -1

    def __del__(self):
        self.close()

    def cast_rays(self, rays: np.ndarray) -> dict[str, np.ndarray]:
        rays_f32 = np.ascontiguousarray(rays, dtype=np.float32).reshape(-1, 6)
        if self._mode == "js_bvh":
            res = self._js_bridge.castRays(self._js_id, rays_f32.ravel())
            t_hit = np.array(res.t_hit.to_py() if hasattr(res.t_hit, "to_py") else res.t_hit, dtype=np.float32)
            p_id = np.array(res.primitive_ids.to_py() if hasattr(res.primitive_ids, "to_py") else res.primitive_ids, dtype=np.int32)
            p_nrm = np.array(res.primitive_normals.to_py() if hasattr(res.primitive_normals, "to_py") else res.primitive_normals, dtype=np.float32).reshape(-1, 3)
            return dict(t_hit=t_hit, primitive_ids=p_id, primitive_normals=p_nrm)
        if self._mode == "open3d":
            ans = self._o3d_sc.cast_rays(_o3d.core.Tensor(rays_f32))
            return dict(
                t_hit=ans["t_hit"].numpy(),
                primitive_ids=ans["primitive_ids"].numpy().astype(np.int32),
                primitive_normals=ans["primitive_normals"].numpy(),
            )
        return self._np_bvh.cast_rays(rays_f32)

    def compute_signed_distance(self, pts: np.ndarray) -> np.ndarray:
        pts_f32 = np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 3)
        if self._mode == "js_bvh":
            res = self._js_bridge.computeSignedDistance(self._js_id, pts_f32.ravel())
            return np.array(res.to_py() if hasattr(res, "to_py") else res, dtype=np.float32)
        if self._mode == "open3d":
            return self._o3d_sc.compute_signed_distance(_o3d.core.Tensor(pts_f32)).numpy()
        return self._np_bvh.compute_signed_distance(pts_f32)
