/**
 * High-Performance Zero-Dependency Flat-Array BVH Raycaster & Signed-Distance Engine
 * for Steam Frame Interface Studio (Browser Pyodide / Web Worker Runtime).
 *
 * Exposes `createBvhBridge()` matching `generator/mesh_ops.py`'s `js._bvhBridge` contract:
 *   - buildScene(vertsFlatF32, facesFlatI32) -> sceneId
 *   - freeScene(sceneId)
 *   - castRays(sceneId, raysFlatF32) -> { t_hit, primitive_ids, primitive_normals }
 *   - computeSignedDistance(sceneId, ptsFlatF32) -> Float32Array
 */

class TriangleBVH {
  constructor(vertsFlat, facesFlat) {
    const nVerts = (vertsFlat.length / 3) | 0;
    const nTris = (facesFlat.length / 3) | 0;
    this.nTris = nTris;
    this.verts = new Float32Array(vertsFlat);
    this.faces = new Int32Array(facesFlat);

    // Precompute triangle bounding boxes, centroids, and unit normals
    this.triMinX = new Float32Array(nTris);
    this.triMinY = new Float32Array(nTris);
    this.triMinZ = new Float32Array(nTris);
    this.triMaxX = new Float32Array(nTris);
    this.triMaxY = new Float32Array(nTris);
    this.triMaxZ = new Float32Array(nTris);
    this.centX = new Float32Array(nTris);
    this.centY = new Float32Array(nTris);
    this.centZ = new Float32Array(nTris);
    this.fn = new Float32Array(nTris * 3);

    const v = this.verts;
    const f = this.faces;
    for (let i = 0; i < nTris; i++) {
      const i0 = f[i * 3] * 3;
      const i1 = f[i * 3 + 1] * 3;
      const i2 = f[i * 3 + 2] * 3;
      const x0 = v[i0], y0 = v[i0 + 1], z0 = v[i0 + 2];
      const x1 = v[i1], y1 = v[i1 + 1], z1 = v[i1 + 2];
      const x2 = v[i2], y2 = v[i2 + 1], z2 = v[i2 + 2];

      this.triMinX[i] = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2);
      this.triMinY[i] = y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2);
      this.triMinZ[i] = z0 < z1 ? (z0 < z2 ? z0 : z2) : (z1 < z2 ? z1 : z2);
      this.triMaxX[i] = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
      this.triMaxY[i] = y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2);
      this.triMaxZ[i] = z0 > z1 ? (z0 > z2 ? z0 : z2) : (z1 > z2 ? z1 : z2);

      this.centX[i] = (x0 + x1 + x2) * (1 / 3);
      this.centY[i] = (y0 + y1 + y2) * (1 / 3);
      this.centZ[i] = (z0 + z1 + z2) * (1 / 3);

      const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
      const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const nl = Math.hypot(nx, ny, nz) || 1.0;
      this.fn[i * 3] = nx / nl;
      this.fn[i * 3 + 1] = ny / nl;
      this.fn[i * 3 + 2] = nz / nl;
    }

    // Build flat binary BVH using spatial midpoint partitioning
    this.order = new Int32Array(nTris);
    for (let i = 0; i < nTris; i++) this.order[i] = i;

    const maxNodes = Math.max(2 * nTris + 2, 4);
    this.bmin = new Float32Array(maxNodes * 3);
    this.bmax = new Float32Array(maxNodes * 3);
    // If left[n] < 0 -> leaf: start = -left[n] - 1, count = right[n]
    this.left = new Int32Array(maxNodes);
    this.right = new Int32Array(maxNodes);
    this.nodeCount = 0;

    if (nTris > 0 && nVerts > 0) {
      this._buildNode(0, nTris);
    }
    // Release build-only per-triangle AABB & centroid scratch arrays (~36 bytes/tri) immediately!
    this.triMinX = this.triMinY = this.triMinZ = null;
    this.triMaxX = this.triMaxY = this.triMaxZ = null;
    this.centX = this.centY = this.centZ = null;
    // Compact node arrays to exact nodeCount (often ~40% of worst-case 2*nTris)
    if (this.nodeCount > 0 && this.nodeCount < maxNodes) {
      this.bmin = this.bmin.slice(0, this.nodeCount * 3);
      this.bmax = this.bmax.slice(0, this.nodeCount * 3);
      this.left = this.left.slice(0, this.nodeCount);
      this.right = this.right.slice(0, this.nodeCount);
    }
    this._stack = new Int32Array(128);
    this._dstack = new Float32Array(128);
  }

  _buildNode(start, end) {
    const idx = this.nodeCount++;
    const order = this.order;
    const tMinX = this.triMinX, tMinY = this.triMinY, tMinZ = this.triMinZ;
    const tMaxX = this.triMaxX, tMaxY = this.triMaxY, tMaxZ = this.triMaxZ;

    let mnx = Infinity, mny = Infinity, mnz = Infinity;
    let mxx = -Infinity, mxy = -Infinity, mxz = -Infinity;
    for (let i = start; i < end; i++) {
      const t = order[i];
      if (tMinX[t] < mnx) mnx = tMinX[t];
      if (tMinY[t] < mny) mny = tMinY[t];
      if (tMinZ[t] < mnz) mnz = tMinZ[t];
      if (tMaxX[t] > mxx) mxx = tMaxX[t];
      if (tMaxY[t] > mxy) mxy = tMaxY[t];
      if (tMaxZ[t] > mxz) mxz = tMaxZ[t];
    }
    const b3 = idx * 3;
    this.bmin[b3] = mnx; this.bmin[b3 + 1] = mny; this.bmin[b3 + 2] = mnz;
    this.bmax[b3] = mxx; this.bmax[b3 + 1] = mxy; this.bmax[b3 + 2] = mxz;

    const count = end - start;
    if (count <= 8) {
      this.left[idx] = -start - 1;
      this.right[idx] = count;
      return idx;
    }

    const dx = mxx - mnx, dy = mxy - mny, dz = mxz - mnz;
    let cArr, split;
    if (dx >= dy && dx >= dz) {
      cArr = this.centX;
      split = 0.5 * (mnx + mxx);
    } else if (dy >= dz) {
      cArr = this.centY;
      split = 0.5 * (mny + mxy);
    } else {
      cArr = this.centZ;
      split = 0.5 * (mnz + mxz);
    }

    // In-place Hoare partition around spatial midpoint
    let lo = start, hi = end - 1;
    while (lo <= hi) {
      if (cArr[order[lo]] < split) {
        lo++;
      } else {
        const tmp = order[lo];
        order[lo] = order[hi];
        order[hi] = tmp;
        hi--;
      }
    }
    let mid = lo;
    if (mid <= start || mid >= end) {
      mid = (start + end) >> 1;
    }

    const li = this._buildNode(start, mid);
    const ri = this._buildNode(mid, end);
    this.left[idx] = li;
    this.right[idx] = ri;
    return idx;
  }

  castRays(raysFlat) {
    const nRays = (raysFlat.length / 6) | 0;
    const tHit = new Float32Array(nRays);
    const primId = new Int32Array(nRays);
    const primNrm = new Float32Array(nRays * 3);
    tHit.fill(Infinity);
    primId.fill(-1);
    if (this.nodeCount === 0 || nRays === 0) {
      return { t_hit: tHit, primitive_ids: primId, primitive_normals: primNrm };
    }

    const bmin = this.bmin, bmax = this.bmax;
    const left = this.left, right = this.right;
    const order = this.order, verts = this.verts, faces = this.faces, fn = this.fn;
    const stack = this._stack;

    for (let r = 0; r < nRays; r++) {
      const r6 = r * 6;
      const ox = raysFlat[r6], oy = raysFlat[r6 + 1], oz = raysFlat[r6 + 2];
      const dx = raysFlat[r6 + 3], dy = raysFlat[r6 + 4], dz = raysFlat[r6 + 5];
      const idxX = Math.abs(dx) > 1e-12 ? 1.0 / dx : 1e12;
      const idxY = Math.abs(dy) > 1e-12 ? 1.0 / dy : 1e12;
      const idxZ = Math.abs(dz) > 1e-12 ? 1.0 / dz : 1e12;

      let bestT = Infinity;
      let bestF = -1;
      let sp = 0;
      stack[sp++] = 0;

      while (sp > 0) {
        const ni = stack[--sp];
        const b3 = ni * 3;
        let t1 = (bmin[b3] - ox) * idxX;
        let t2 = (bmax[b3] - ox) * idxX;
        let tmin = t1 < t2 ? t1 : t2;
        let tmax = t1 > t2 ? t1 : t2;

        t1 = (bmin[b3 + 1] - oy) * idxY;
        t2 = (bmax[b3 + 1] - oy) * idxY;
        const tny = t1 < t2 ? t1 : t2;
        const txy = t1 > t2 ? t1 : t2;
        if (tny > tmin) tmin = tny;
        if (txy < tmax) tmax = txy;

        t1 = (bmin[b3 + 2] - oz) * idxZ;
        t2 = (bmax[b3 + 2] - oz) * idxZ;
        const tnz = t1 < t2 ? t1 : t2;
        const txz = t1 > t2 ? t1 : t2;
        if (tnz > tmin) tmin = tnz;
        if (txz < tmax) tmax = txz;

        if (tmax < 0.0 || tmin > tmax || tmin > bestT) continue;

        const lf = left[ni];
        if (lf < 0) {
          const st = -lf - 1;
          const ed = st + right[ni];
          for (let k = st; k < ed; k++) {
            const fi = order[k];
            const f3 = fi * 3;
            const i0 = faces[f3] * 3;
            const i1 = faces[f3 + 1] * 3;
            const i2 = faces[f3 + 2] * 3;
            const ax = verts[i0], ay = verts[i0 + 1], az = verts[i0 + 2];
            const e1x = verts[i1] - ax, e1y = verts[i1 + 1] - ay, e1z = verts[i1 + 2] - az;
            const e2x = verts[i2] - ax, e2y = verts[i2 + 1] - ay, e2z = verts[i2 + 2] - az;

            const px = dy * e2z - dz * e2y;
            const py = dz * e2x - dx * e2z;
            const pz = dx * e2y - dy * e2x;
            const det = e1x * px + e1y * py + e1z * pz;
            if (det > -1e-10 && det < 1e-10) continue;
            const invDet = 1.0 / det;

            const tx = ox - ax, ty = oy - ay, tz = oz - az;
            const u = (tx * px + ty * py + tz * pz) * invDet;
            if (u < -1e-6 || u > 1.0 + 1e-6) continue;

            const qx = ty * e1z - tz * e1y;
            const qy = tz * e1x - tx * e1z;
            const qz = tx * e1y - ty * e1x;
            const v = (dx * qx + dy * qy + dz * qz) * invDet;
            if (v < -1e-6 || u + v > 1.0 + 1e-6) continue;

            const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
            if (t > 1e-7 && t < bestT) {
              bestT = t;
              bestF = fi;
            }
          }
        } else {
          stack[sp++] = right[ni];
          stack[sp++] = lf;
        }
      }

      if (bestF >= 0) {
        tHit[r] = bestT;
        primId[r] = bestF;
        primNrm[r * 3] = fn[bestF * 3];
        primNrm[r * 3 + 1] = fn[bestF * 3 + 1];
        primNrm[r * 3 + 2] = fn[bestF * 3 + 2];
      }
    }
    return { t_hit: tHit, primitive_ids: primId, primitive_normals: primNrm };
  }

  _countRayHits(ox, oy, oz, dx, dy, dz) {
    const idxX = 1.0 / dx, idxY = 1.0 / dy, idxZ = 1.0 / dz;
    const bmin = this.bmin, bmax = this.bmax;
    const left = this.left, right = this.right;
    const order = this.order, verts = this.verts, faces = this.faces;
    const stack = this._stack;
    let hits = 0;
    let sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
      const ni = stack[--sp];
      const b3 = ni * 3;
      let t1 = (bmin[b3] - ox) * idxX;
      let t2 = (bmax[b3] - ox) * idxX;
      let tmin = t1 < t2 ? t1 : t2;
      let tmax = t1 > t2 ? t1 : t2;

      t1 = (bmin[b3 + 1] - oy) * idxY;
      t2 = (bmax[b3 + 1] - oy) * idxY;
      if ((t1 < t2 ? t1 : t2) > tmin) tmin = t1 < t2 ? t1 : t2;
      if ((t1 > t2 ? t1 : t2) < tmax) tmax = t1 > t2 ? t1 : t2;

      t1 = (bmin[b3 + 2] - oz) * idxZ;
      t2 = (bmax[b3 + 2] - oz) * idxZ;
      if ((t1 < t2 ? t1 : t2) > tmin) tmin = t1 < t2 ? t1 : t2;
      if ((t1 > t2 ? t1 : t2) < tmax) tmax = t1 > t2 ? t1 : t2;

      if (tmax < 0.0 || tmin > tmax) continue;

      const lf = left[ni];
      if (lf < 0) {
        const st = -lf - 1;
        const ed = st + right[ni];
        for (let k = st; k < ed; k++) {
          const fi = order[k];
          const f3 = fi * 3;
          const i0 = faces[f3] * 3;
          const i1 = faces[f3 + 1] * 3;
          const i2 = faces[f3 + 2] * 3;
          const ax = verts[i0], ay = verts[i0 + 1], az = verts[i0 + 2];
          const e1x = verts[i1] - ax, e1y = verts[i1 + 1] - ay, e1z = verts[i1 + 2] - az;
          const e2x = verts[i2] - ax, e2y = verts[i2 + 1] - ay, e2z = verts[i2 + 2] - az;
          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (det > -1e-10 && det < 1e-10) continue;
          const invDet = 1.0 / det;
          const tx = ox - ax, ty = oy - ay, tz = oz - az;
          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < 0.0 || u > 1.0) continue;
          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;
          const v = (dx * qx + dy * qy + dz * qz) * invDet;
          if (v < 0.0 || u + v > 1.0) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t > 1e-7) hits++;
        }
      } else {
        stack[sp++] = right[ni];
        stack[sp++] = lf;
      }
    }
    return hits;
  }

  computeSignedDistance(ptsFlat) {
    const nPts = (ptsFlat.length / 3) | 0;
    const out = new Float32Array(nPts);
    if (this.nodeCount === 0 || nPts === 0) {
      out.fill(999.0);
      return out;
    }

    const bmin = this.bmin, bmax = this.bmax;
    const left = this.left, right = this.right;
    const order = this.order, verts = this.verts, faces = this.faces;
    const stack = this._stack;
    const dstack = this._dstack;

    // 3 oblique non-axis-aligned unit ray directions for majority-vote inside/outside parity
    const R0x = 0.812341, R0y = 0.431721, R0z = 0.391847;
    const R1x = -0.371294, R1y = 0.841932, R1z = 0.391524;
    const R2x = 0.294817, R2y = -0.461928, R2z = 0.836484;

    const rMinX = bmin[0], rMinY = bmin[1], rMinZ = bmin[2];
    const rMaxX = bmax[0], rMaxY = bmax[1], rMaxZ = bmax[2];

    for (let p = 0; p < nPts; p++) {
      const px = ptsFlat[p * 3];
      const py = ptsFlat[p * 3 + 1];
      const pz = ptsFlat[p * 3 + 2];

      // 1. Exact closest-point squared distance via branch-and-bound BVH traversal
      let bestD2 = Infinity;
      let sp = 0;
      stack[sp] = 0;
      dstack[sp] = _aabbDistSq(px, py, pz, rMinX, rMinY, rMinZ, rMaxX, rMaxY, rMaxZ);
      sp++;

      while (sp > 0) {
        sp--;
        if (dstack[sp] >= bestD2) continue;
        const ni = stack[sp];
        const lf = left[ni];
        if (lf < 0) {
          const st = -lf - 1;
          const ed = st + right[ni];
          for (let k = st; k < ed; k++) {
            const fi = order[k];
            const f3 = fi * 3;
            const i0 = faces[f3] * 3;
            const i1 = faces[f3 + 1] * 3;
            const i2 = faces[f3 + 2] * 3;
            const d2 = _ptTriDistSq(
              px, py, pz,
              verts[i0], verts[i0 + 1], verts[i0 + 2],
              verts[i1], verts[i1 + 1], verts[i1 + 2],
              verts[i2], verts[i2 + 1], verts[i2 + 2]
            );
            if (d2 < bestD2) bestD2 = d2;
          }
        } else {
          const ri = right[ni];
          const l3 = lf * 3, r3 = ri * 3;
          const dl = _aabbDistSq(px, py, pz, bmin[l3], bmin[l3 + 1], bmin[l3 + 2], bmax[l3], bmax[l3 + 1], bmax[l3 + 2]);
          const dr = _aabbDistSq(px, py, pz, bmin[r3], bmin[r3 + 1], bmin[r3 + 2], bmax[r3], bmax[r3 + 1], bmax[r3 + 2]);
          // Visit closer child first
          if (dl < dr) {
            if (dr < bestD2) { stack[sp] = ri; dstack[sp] = dr; sp++; }
            if (dl < bestD2) { stack[sp] = lf; dstack[sp] = dl; sp++; }
          } else {
            if (dl < bestD2) { stack[sp] = lf; dstack[sp] = dl; sp++; }
            if (dr < bestD2) { stack[sp] = ri; dstack[sp] = dr; sp++; }
          }
        }
      }

      const dist = Math.sqrt(bestD2);
      // Fast reject: points outside the root AABB cannot be inside a closed mesh
      if (px < rMinX || px > rMaxX || py < rMinY || py > rMaxY || pz < rMinZ || pz > rMaxZ) {
        out[p] = dist;
        continue;
      }

      // 2. Inside/outside parity sign via oblique raycast (2-of-3 tiebreaker if needed)
      const h0 = this._countRayHits(px, py, pz, R0x, R0y, R0z) & 1;
      const h1 = this._countRayHits(px, py, pz, R1x, R1y, R1z) & 1;
      let inside;
      if (h0 === h1) {
        inside = h0 === 1;
      } else {
        const h2 = this._countRayHits(px, py, pz, R2x, R2y, R2z) & 1;
        inside = (h0 + h1 + h2) >= 2;
      }
      out[p] = inside ? -dist : dist;
    }
    return out;
  }
}

function _aabbDistSq(px, py, pz, mnx, mny, mnz, mxx, mxy, mxz) {
  let dx = 0.0, dy = 0.0, dz = 0.0;
  if (px < mnx) dx = mnx - px; else if (px > mxx) dx = px - mxx;
  if (py < mny) dy = mny - py; else if (py > mxy) dy = py - mxy;
  if (pz < mnz) dz = mnz - pz; else if (pz > mxz) dz = pz - mxz;
  return dx * dx + dy * dy + dz * dz;
}

// Exact Voronoi-region closest point on triangle (Christer Ericson, Real-Time Collision Detection §5.1.5)
function _ptTriDistSq(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0.0 && d2 <= 0.0) {
    return apx * apx + apy * apy + apz * apz;
  }

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0.0 && d4 <= d3) {
    return bpx * bpx + bpy * bpy + bpz * bpz;
  }

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const v = d1 / (d1 - d3);
    const dx = px - (ax + v * abx);
    const dy = py - (ay + v * aby);
    const dz = pz - (az + v * abz);
    return dx * dx + dy * dy + dz * dz;
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0.0 && d5 <= d6) {
    return cpx * cpx + cpy * cpy + cpz * cpz;
  }

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const w = d2 / (d2 - d6);
    const dx = px - (ax + w * acx);
    const dy = py - (ay + w * acy);
    const dz = pz - (az + w * acz);
    return dx * dx + dy * dy + dz * dz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    const dx = px - (bx + w * (cx - bx));
    const dy = py - (by + w * (cy - by));
    const dz = pz - (bz + w * (cz - bz));
    return dx * dx + dy * dy + dz * dz;
  }

  const denom = 1.0 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  const dx = px - (ax + abx * v + acx * w);
  const dy = py - (ay + aby * v + acy * w);
  const dz = pz - (az + abz * v + acz * w);
  return dx * dx + dy * dy + dz * dz;
}

export function createBvhBridge() {
  const scenes = new Map();
  let nextId = 1;

  function _toF32(buf) {
    if (buf instanceof Float32Array) return buf;
    if (typeof buf.toJs === "function") {
      const jsVal = buf.toJs({ create_proxies: false });
      return jsVal instanceof Float32Array ? jsVal : new Float32Array(jsVal);
    }
    return new Float32Array(buf);
  }

  function _toI32(buf) {
    if (buf instanceof Int32Array) return buf;
    if (typeof buf.toJs === "function") {
      const jsVal = buf.toJs({ create_proxies: false });
      return jsVal instanceof Int32Array ? jsVal : new Int32Array(jsVal);
    }
    return new Int32Array(buf);
  }

  return {
    buildScene(vertsFlat, facesFlat) {
      const id = nextId++;
      scenes.set(id, new TriangleBVH(_toF32(vertsFlat), _toI32(facesFlat)));
      return id;
    },
    freeScene(id) {
      scenes.delete(id);
    },
    castRays(id, raysFlat) {
      const sc = scenes.get(id);
      if (!sc) throw new Error(`BVH scene ${id} not found`);
      return sc.castRays(_toF32(raysFlat));
    },
    computeSignedDistance(id, ptsFlat) {
      const sc = scenes.get(id);
      if (!sc) throw new Error(`BVH scene ${id} not found`);
      return sc.computeSignedDistance(_toF32(ptsFlat));
    },
    clearAll() {
      scenes.clear();
    },
  };
}
