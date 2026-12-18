"""Python `manifold3d` Compatibility Shim for Browser Pyodide + `manifold-3d` WASM.

Installed as `sys.modules["manifold3d"]` inside the Web Worker before importing
`generator.*`, delegating all solid-geometry booleans, extrusions, revolutions,
hulls, simplifications, and decompositions to the official `manifold-3d` WASM engine
via `js._manifoldHelper`.
"""
from __future__ import annotations

import numpy as np
import js  # type: ignore


def _helper():
    h = getattr(js, "_manifoldHelper", None)
    if h is None:
        raise RuntimeError("manifold-3d WASM helper is not initialized on globalThis._manifoldHelper")
    return h


class Error:
    NoError = 0


class OpType:
    Add = "Add"
    Subtract = "Subtract"
    Intersect = "Intersect"


class Mesh:
    """Data container mirroring Python manifold3d.Mesh (vert_properties, tri_verts)."""

    def __init__(self, vert_properties, tri_verts):
        self.vert_properties = np.ascontiguousarray(vert_properties, dtype=np.float32)
        if self.vert_properties.ndim == 1:
            self.vert_properties = self.vert_properties.reshape(-1, 3)
        self.tri_verts = np.ascontiguousarray(tri_verts, dtype=np.uint32)
        if self.tri_verts.ndim == 1:
            self.tri_verts = self.tri_verts.reshape(-1, 3)


class CrossSection:
    """Wrapper around `manifold-3d` WASM CrossSection."""

    def __init__(self, polygons):
        coords = []
        lengths = []
        for poly in polygons:
            arr = np.asarray(poly, dtype=np.float64)
            if len(arr) >= 3:
                coords.append(arr[:, :2])
                lengths.append(len(arr))
        if coords:
            flat = np.ascontiguousarray(np.vstack(coords), dtype=np.float64).ravel()
            lens = np.ascontiguousarray(lengths, dtype=np.int32)
        else:
            flat = np.zeros(0, dtype=np.float64)
            lens = np.zeros(0, dtype=np.int32)
        self._cs = _helper().makeCrossSection(flat, lens)

    def __del__(self):
        cs = getattr(self, "_cs", None)
        if cs is not None:
            try:
                cs.delete()
            except Exception:
                pass
            self._cs = None


def _wrap_raw(raw_m) -> "Manifold":
    obj = object.__new__(Manifold)
    obj._m = raw_m
    return obj


class Manifold:
    """Wrapper around `manifold-3d` WASM Manifold mirroring Python `manifold3d.Manifold`."""

    def __init__(self, mesh: Mesh | None = None):
        if mesh is None:
            self._m = _helper().emptyManifold()
            return
        if isinstance(mesh, Manifold):
            self._m = _helper().copyManifold(mesh._m)
            return
        vp = np.ascontiguousarray(mesh.vert_properties[:, :3], dtype=np.float32).ravel()
        tv = np.ascontiguousarray(mesh.tri_verts[:, :3], dtype=np.uint32).ravel()
        self._m = _helper().fromMeshArrays(vp, tv)

    def __del__(self):
        m = getattr(self, "_m", None)
        if m is not None:
            try:
                m.delete()
            except Exception:
                pass
            self._m = None

    @staticmethod
    def cube(size, center: bool = False) -> "Manifold":
        if hasattr(size, "__len__"):
            sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
        else:
            sx = sy = sz = float(size)
        return _wrap_raw(_helper().cube(sx, sy, sz, bool(center)))

    @staticmethod
    def cylinder(height: float, radius_low: float, radius_high: float = -1.0,
                 circular_segments: int = 0, center: bool = False) -> "Manifold":
        rh = float(radius_low if radius_high is None or radius_high < 0 else radius_high)
        return _wrap_raw(
            _helper().cylinder(float(height), float(radius_low), rh, int(circular_segments), bool(center))
        )

    @staticmethod
    def sphere(radius: float, circular_segments: int = 0) -> "Manifold":
        return _wrap_raw(_helper().sphere(float(radius), int(circular_segments)))

    @staticmethod
    def extrude(cross_section: CrossSection, height: float, n_divisions: int = 0,
                twist_degrees: float = 0.0, scale_top=(1.0, 1.0)) -> "Manifold":
        return _wrap_raw(
            _helper().extrude(
                cross_section._cs,
                float(height),
                int(n_divisions),
                float(twist_degrees),
                float(scale_top[0]),
                float(scale_top[1]),
            )
        )

    @staticmethod
    def revolve(cross_section: CrossSection, circular_segments: int = 0,
                revolve_degrees: float = 360.0) -> "Manifold":
        return _wrap_raw(
            _helper().revolve(cross_section._cs, int(circular_segments), float(revolve_degrees))
        )

    @staticmethod
    def batch_boolean(manifolds: list["Manifold"], op: str) -> "Manifold":
        if not manifolds:
            return Manifold()
        if len(manifolds) == 1:
            return _wrap_raw(_helper().copyManifold(manifolds[0]._m))
        raw_arr = js.Array.new()
        for m in manifolds:
            raw_arr.push(m._m)
        return _wrap_raw(_helper().batchBoolean(raw_arr, str(op)))

    def __add__(self, other: "Manifold") -> "Manifold":
        return _wrap_raw(self._m.add(other._m))

    def __sub__(self, other: "Manifold") -> "Manifold":
        return _wrap_raw(self._m.subtract(other._m))

    def __xor__(self, other: "Manifold") -> "Manifold":
        return _wrap_raw(self._m.intersect(other._m))

    def translate(self, v) -> "Manifold":
        return _wrap_raw(_helper().translate(self._m, float(v[0]), float(v[1]), float(v[2])))

    def rotate(self, v) -> "Manifold":
        return _wrap_raw(_helper().rotate(self._m, float(v[0]), float(v[1]), float(v[2])))

    def scale(self, v) -> "Manifold":
        if hasattr(v, "__len__"):
            sx, sy, sz = float(v[0]), float(v[1]), float(v[2])
        else:
            sx = sy = sz = float(v)
        return _wrap_raw(_helper().scale(self._m, sx, sy, sz))

    def transform(self, mat_3x4) -> "Manifold":
        """Convert Python 3x4 row-major affine matrix to manifold-3d WASM 16-elem column-major Mat4."""
        M = np.asarray(mat_3x4, dtype=np.float64)
        if M.shape == (3, 4):
            col_major = np.array([
                M[0, 0], M[1, 0], M[2, 0], 0.0,
                M[0, 1], M[1, 1], M[2, 1], 0.0,
                M[0, 2], M[1, 2], M[2, 2], 0.0,
                M[0, 3], M[1, 3], M[2, 3], 1.0,
            ], dtype=np.float64)
        elif M.shape == (4, 4):
            col_major = np.ascontiguousarray(M.T.ravel(), dtype=np.float64)
        else:
            col_major = np.ascontiguousarray(M.ravel(), dtype=np.float64)
        return _wrap_raw(_helper().transform(self._m, col_major))

    def hull(self) -> "Manifold":
        return _wrap_raw(self._m.hull())

    def simplify(self, tolerance: float = 0.0) -> "Manifold":
        return _wrap_raw(_helper().simplify(self._m, float(tolerance)))

    def decompose(self) -> list["Manifold"]:
        raw_list = self._m.decompose()
        out = []
        for i in range(int(raw_list.length)):
            out.append(_wrap_raw(raw_list[i]))
        return out

    def volume(self) -> float:
        return float(_helper().volume(self._m))

    def genus(self) -> int:
        return int(self._m.genus())

    def is_empty(self) -> bool:
        return bool(self._m.isEmpty())

    def status(self) -> int:
        return int(_helper().status(self._m))

    def to_mesh64(self) -> Mesh:
        data = _helper().toMeshArrays(self._m)
        vp = np.asarray(data.vertProperties.to_py() if hasattr(data.vertProperties, "to_py") else data.vertProperties, dtype=np.float32)
        tv = np.asarray(data.triVerts.to_py() if hasattr(data.triVerts, "to_py") else data.triVerts, dtype=np.uint32)
        num_prop = int(data.numProp)
        vp = vp.reshape(-1, num_prop)[:, :3]
        tv = tv.reshape(-1, 3)
        return Mesh(vp, tv)

    def to_mesh(self) -> Mesh:
        return self.to_mesh64()
