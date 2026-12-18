/**
 * Zero-dependency WebGL2 3D CAD Viewer for Steam Frame Ambilight Pro Generator.
 * Supports:
 *   - Binary & ASCII STL loading
 *   - Binary little-endian & ASCII vertex-colored PLY loading (RGB face scans!)
 *   - Smooth orbit / pan / zoom + preset camera views + fly-to conflict focus
 *   - Ray-triangle picking for 3-click facial landmarking (Left Pupil, Right Pupil, Nose Tip)
 *   - Real-time 4x4 matrix transforms on any layer (live Eye Relief / Pitch / Shift preview)
 *   - Pulsing bright red Collision Conflict meshes with optional X-Ray (always-on-top) pass
 */

class Mat4 {
  static identity() {
    return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  }
  static multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c*4 + r] =
          a[0*4 + r]*b[c*4 + 0] +
          a[1*4 + r]*b[c*4 + 1] +
          a[2*4 + r]*b[c*4 + 2] +
          a[3*4 + r]*b[c*4 + 3];
      }
    }
    return out;
  }
  static perspective(fovyRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovyRad / 2);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }
  static lookAt(eye, target, up) {
    let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
    let zl = Math.hypot(zx, zy, zz) || 1;
    zx /= zl; zy /= zl; zz /= zl;
    let xx = up[1]*zz - up[2]*zy;
    let xy = up[2]*zx - up[0]*zz;
    let xz = up[0]*zy - up[1]*zx;
    let xl = Math.hypot(xx, xy, xz) || 1;
    xx /= xl; xy /= xl; xz /= xl;
    const yx = zy*xz - zz*xy;
    const yy = zz*xx - zx*xz;
    const yz = zx*xy - zy*xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
      -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
      -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
      1,
    ]);
  }
  static fromRowMajor(rows) {
    const out = new Float32Array(16);
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        out[c*4 + r] = rows[r][c];
      }
    }
    return out;
  }
  static invert(m) {
    const inv = new Float32Array(16);
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (Math.abs(det) < 1e-12) return Mat4.identity();
    det = 1.0 / det;
    for (let i = 0; i < 16; i++) inv[i] *= det;
    return inv;
  }
  static transformPoint(m, p) {
    const x = p[0], y = p[1], z = p[2];
    const w = m[3]*x + m[7]*y + m[11]*z + m[15] || 1;
    return [
      (m[0]*x + m[4]*y + m[8]*z + m[12]) / w,
      (m[1]*x + m[5]*y + m[9]*z + m[13]) / w,
      (m[2]*x + m[6]*y + m[10]*z + m[14]) / w,
    ];
  }
  static transformDir(m, d) {
    return [
      m[0]*d[0] + m[4]*d[1] + m[8]*d[2],
      m[1]*d[0] + m[5]*d[1] + m[9]*d[2],
      m[2]*d[0] + m[6]*d[1] + m[10]*d[2],
    ];
  }
  static translate(x, y, z) {
    const m = Mat4.identity();
    m[12] = x; m[13] = y; m[14] = z;
    return m;
  }
}

function parseSTL(buffer) {
  const dv = new DataView(buffer);
  const byteLen = buffer.byteLength;
  let isBinary = false;
  if (byteLen >= 84) {
    const triCount = dv.getUint32(80, true);
    if (84 + triCount * 50 === byteLen) isBinary = true;
  }
  if (isBinary) {
    const nTri = dv.getUint32(80, true);
    const pos = new Float32Array(nTri * 9);
    const nrm = new Float32Array(nTri * 9);
    let off = 84;
    for (let i = 0; i < nTri; i++) {
      let nx = dv.getFloat32(off, true);
      let ny = dv.getFloat32(off + 4, true);
      let nz = dv.getFloat32(off + 8, true);
      const ax = dv.getFloat32(off + 12, true), ay = dv.getFloat32(off + 16, true), az = dv.getFloat32(off + 20, true);
      const bx = dv.getFloat32(off + 24, true), by = dv.getFloat32(off + 28, true), bz = dv.getFloat32(off + 32, true);
      const cx = dv.getFloat32(off + 36, true), cy = dv.getFloat32(off + 40, true), cz = dv.getFloat32(off + 44, true);
      if (Math.hypot(nx, ny, nz) < 1e-6) {
        const ux = bx-ax, uy = by-ay, uz = bz-az;
        const vx = cx-ax, vy = cy-ay, vz = cz-az;
        nx = uy*vz - uz*vy; ny = uz*vx - ux*vz; nz = ux*vy - uy*vx;
        const l = Math.hypot(nx, ny, nz) || 1;
        nx /= l; ny /= l; nz /= l;
      }
      const k = i * 9;
      pos[k]=ax; pos[k+1]=ay; pos[k+2]=az;
      pos[k+3]=bx; pos[k+4]=by; pos[k+5]=bz;
      pos[k+6]=cx; pos[k+7]=cy; pos[k+8]=cz;
      for (let j = 0; j < 9; j += 3) { nrm[k+j]=nx; nrm[k+j+1]=ny; nrm[k+j+2]=nz; }
      off += 50;
    }
    return { positions: pos, normals: computeAutoSmoothNormals(pos, 42), colors: null, vertexCount: nTri * 3 };
  }
  // ASCII STL fallback
  const text = new TextDecoder().decode(buffer);
  const re = /vertex\s+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)\s+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)/g;
  const pts = [];
  let m;
  while ((m = re.exec(text)) !== null) pts.push(+m[1], +m[2], +m[3]);
  const pos = new Float32Array(pts);
  const nrm = computeAutoSmoothNormals(pos, 42);
  return { positions: pos, normals: nrm, colors: null, vertexCount: pos.length / 3 };
}

function computeFaceNormals(pos) {
  const nrm = new Float32Array(pos.length);
  for (let i = 0; i < pos.length; i += 9) {
    const ux = pos[i+3]-pos[i], uy = pos[i+4]-pos[i+1], uz = pos[i+5]-pos[i+2];
    const vx = pos[i+6]-pos[i], vy = pos[i+7]-pos[i+1], vz = pos[i+8]-pos[i+2];
    let nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    for (let j = 0; j < 9; j += 3) { nrm[i+j]=nx; nrm[i+j+1]=ny; nrm[i+j+2]=nz; }
  }
  return nrm;
}

/**
 * Blender-style "Shade Auto Smooth": welds coincident STL vertices (0.01 mm grid)
 * and averages area-weighted normals across adjacent faces within creaseDeg,
 * keeping curved surfaces silky smooth while preserving sharp mechanical edges.
 */
function computeAutoSmoothNormals(pos, creaseDeg = 42) {
  const nVerts = (pos.length / 3) | 0;
  const nTri = (nVerts / 3) | 0;
  if (nTri === 0) return new Float32Array(0);
  const cosCrease = Math.cos((creaseDeg * Math.PI) / 180);

  const fnx = new Float32Array(nTri);
  const fny = new Float32Array(nTri);
  const fnz = new Float32Array(nTri);
  const unx = new Float32Array(nTri);
  const uny = new Float32Array(nTri);
  const unz = new Float32Array(nTri);

  for (let t = 0; t < nTri; t++) {
    const i = t * 9;
    const ax = pos[i], ay = pos[i+1], az = pos[i+2];
    const ux = pos[i+3] - ax, uy = pos[i+4] - ay, uz = pos[i+5] - az;
    const vx = pos[i+6] - ax, vy = pos[i+7] - ay, vz = pos[i+8] - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    fnx[t] = nx; fny[t] = ny; fnz[t] = nz;
    const l = Math.hypot(nx, ny, nz);
    if (l > 1e-12) {
      unx[t] = nx / l; uny[t] = ny / l; unz[t] = nz / l;
    } else {
      unx[t] = 0; uny[t] = 0; unz[t] = 1;
    }
  }

  // Zero-allocation linked-list spatial hash keyed by quantized 0.01 mm position
  const head = new Map();
  const next = new Int32Array(nVerts);
  const vKeys = new Array(nVerts);
  for (let v = 0; v < nVerts; v++) {
    const k3 = v * 3;
    const x = pos[k3], y = pos[k3 + 1], z = pos[k3 + 2];
    let key;
    if (x > -600 && x < 600 && y > -600 && y < 600 && z > -600 && z < 600) {
      const qx = Math.round(x * 100) + 65536;
      const qy = Math.round(y * 100) + 65536;
      const qz = Math.round(z * 100) + 65536;
      key = (qx * 131072 + qy) * 131072 + qz;
    } else {
      key = `${Math.round(x * 100)},${Math.round(y * 100)},${Math.round(z * 100)}`;
    }
    vKeys[v] = key;
    const prev = head.get(key);
    next[v] = prev === undefined ? -1 : prev;
    head.set(key, v);
  }

  const nrm = new Float32Array(pos.length);
  for (let v = 0; v < nVerts; v++) {
    const t = (v / 3) | 0;
    const nx0 = unx[t], ny0 = uny[t], nz0 = unz[t];
    let sx = fnx[t], sy = fny[t], sz = fnz[t];
    let j = head.get(vKeys[v]);
    let steps = 0;
    while (j !== -1 && steps < 64) {
      const t2 = (j / 3) | 0;
      if (t2 !== t && (nx0 * unx[t2] + ny0 * uny[t2] + nz0 * unz[t2]) >= cosCrease) {
        sx += fnx[t2];
        sy += fny[t2];
        sz += fnz[t2];
      }
      j = next[j];
      steps++;
    }
    const l = Math.hypot(sx, sy, sz);
    const k3 = v * 3;
    if (l > 1e-12) {
      nrm[k3] = sx / l; nrm[k3 + 1] = sy / l; nrm[k3 + 2] = sz / l;
    } else {
      nrm[k3] = nx0; nrm[k3 + 1] = ny0; nrm[k3 + 2] = nz0;
    }
  }
  return nrm;
}

function parsePLY(buffer) {
  const bytes = new Uint8Array(buffer);
  let headerEnd = 0;
  const marker = "end_header";
  let headerStr = "";
  for (let i = 0; i < Math.min(bytes.length, 16384); i++) {
    headerStr += String.fromCharCode(bytes[i]);
    if (headerStr.endsWith(marker)) {
      headerEnd = i + 1;
      if (bytes[headerEnd] === 13) headerEnd++;
      if (bytes[headerEnd] === 10) headerEnd++;
      break;
    }
  }
  const lines = headerStr.split(/\r?\n/);
  let format = "ascii", nVerts = 0, nFaces = 0, curElem = "";
  const vertProps = [];
  let faceCountType = "uchar", faceIdxType = "int";
  for (const raw of lines) {
    const p = raw.trim().split(/\s+/);
    if (p[0] === "format") format = p[1];
    else if (p[0] === "element") {
      curElem = p[1];
      if (curElem === "vertex") nVerts = parseInt(p[2], 10);
      if (curElem === "face") nFaces = parseInt(p[2], 10);
    } else if (p[0] === "property" && curElem === "vertex") {
      vertProps.push({ type: p[1], name: p[2] });
    } else if (p[0] === "property" && curElem === "face" && p[1] === "list") {
      faceCountType = p[2];
      faceIdxType = p[3];
    }
  }
  const typeSize = (t) => ({ char:1, uchar:1, int8:1, uint8:1, short:2, ushort:2, int16:2, uint16:2, int:4, uint:4, int32:4, uint32:4, float:4, float32:4, double:8, float64:8 }[t] || 4);
  const readVal = (dv, off, t) => {
    switch (t) {
      case "double": case "float64": return dv.getFloat64(off, true);
      case "float": case "float32": return dv.getFloat32(off, true);
      case "uchar": case "uint8": return dv.getUint8(off);
      case "char": case "int8": return dv.getInt8(off);
      case "ushort": case "uint16": return dv.getUint16(off, true);
      case "short": case "int16": return dv.getInt16(off, true);
      case "uint": case "uint32": return dv.getUint32(off, true);
      default: return dv.getInt32(off, true);
    }
  };

  const vx = new Float32Array(nVerts), vy = new Float32Array(nVerts), vz = new Float32Array(nVerts);
  const vnx = new Float32Array(nVerts), vny = new Float32Array(nVerts), vnz = new Float32Array(nVerts);
  const vr = new Float32Array(nVerts).fill(0.78), vg = new Float32Array(nVerts).fill(0.72), vb = new Float32Array(nVerts).fill(0.68);
  let hasNorm = false, hasColor = false;
  const idx = [];

  if (format === "binary_little_endian") {
    const dv = new DataView(buffer);
    let off = headerEnd;
    for (let i = 0; i < nVerts; i++) {
      for (const pr of vertProps) {
        const v = readVal(dv, off, pr.type);
        off += typeSize(pr.type);
        if (pr.name === "x") vx[i] = v;
        else if (pr.name === "y") vy[i] = v;
        else if (pr.name === "z") vz[i] = v;
        else if (pr.name === "nx") { vnx[i] = v; hasNorm = true; }
        else if (pr.name === "ny") vny[i] = v;
        else if (pr.name === "nz") vnz[i] = v;
        else if (pr.name === "red" || pr.name === "r") { vr[i] = (pr.type === "uchar" || pr.type === "uint8") ? v / 255 : v; hasColor = true; }
        else if (pr.name === "green" || pr.name === "g") vg[i] = (pr.type === "uchar" || pr.type === "uint8") ? v / 255 : v;
        else if (pr.name === "blue" || pr.name === "b") vb[i] = (pr.type === "uchar" || pr.type === "uint8") ? v / 255 : v;
      }
    }
    const cSz = typeSize(faceCountType), iSz = typeSize(faceIdxType);
    for (let f = 0; f < nFaces; f++) {
      const cnt = readVal(dv, off, faceCountType);
      off += cSz;
      const fIdx = [];
      for (let j = 0; j < cnt; j++) { fIdx.push(readVal(dv, off, faceIdxType)); off += iSz; }
      for (let j = 1; j < cnt - 1; j++) idx.push(fIdx[0], fIdx[j], fIdx[j + 1]);
    }
  } else {
    const body = new TextDecoder().decode(bytes.subarray(headerEnd)).trim().split(/\r?\n/);
    const propMap = {};
    vertProps.forEach((p, k) => propMap[p.name] = k);
    hasNorm = "nx" in propMap;
    hasColor = ("red" in propMap) || ("r" in propMap);
    for (let i = 0; i < nVerts; i++) {
      const tok = body[i].trim().split(/\s+/).map(Number);
      vx[i] = tok[propMap.x]; vy[i] = tok[propMap.y]; vz[i] = tok[propMap.z];
      if (hasNorm) { vnx[i] = tok[propMap.nx]; vny[i] = tok[propMap.ny]; vnz[i] = tok[propMap.nz]; }
      if (hasColor) {
        const cr = tok[propMap.red ?? propMap.r], cg = tok[propMap.green ?? propMap.g], cb = tok[propMap.blue ?? propMap.b];
        vr[i] = cr > 1 ? cr / 255 : cr; vg[i] = cg > 1 ? cg / 255 : cg; vb[i] = cb > 1 ? cb / 255 : cb;
      }
    }
    for (let f = 0; f < nFaces; f++) {
      const tok = body[nVerts + f].trim().split(/\s+/).map(Number);
      for (let j = 1; j < tok[0] - 1; j++) idx.push(tok[1], tok[1 + j], tok[2 + j]);
    }
  }

  if (!hasNorm) {
    // Compute smooth area-weighted vertex normals directly on indexed PLY mesh
    for (let i = 0; i < idx.length; i += 3) {
      const a = idx[i], b = idx[i + 1], c = idx[i + 2];
      const ux = vx[b] - vx[a], uy = vy[b] - vy[a], uz = vz[b] - vz[a];
      const vx_ = vx[c] - vx[a], vy_ = vy[c] - vy[a], vz_ = vz[c] - vz[a];
      const nx = uy * vz_ - uz * vy_;
      const ny = uz * vx_ - ux * vz_;
      const nz = ux * vy_ - uy * vx_;
      vnx[a] += nx; vny[a] += ny; vnz[a] += nz;
      vnx[b] += nx; vny[b] += ny; vnz[b] += nz;
      vnx[c] += nx; vny[c] += ny; vnz[c] += nz;
    }
    for (let i = 0; i < nVerts; i++) {
      const l = Math.hypot(vnx[i], vny[i], vnz[i]) || 1;
      vnx[i] /= l; vny[i] /= l; vnz[i] /= l;
    }
  }

  const pos = new Float32Array(idx.length * 3);
  const col = new Float32Array(idx.length * 3);
  const nrm = new Float32Array(idx.length * 3);
  for (let i = 0; i < idx.length; i++) {
    const vi = idx[i], k = i * 3;
    pos[k] = vx[vi]; pos[k+1] = vy[vi]; pos[k+2] = vz[vi];
    col[k] = vr[vi]; col[k+1] = vg[vi]; col[k+2] = vb[vi];
    nrm[k] = vnx[vi]; nrm[k+1] = vny[vi]; nrm[k+2] = vnz[vi];
  }
  return { positions: pos, normals: nrm, colors: col, vertexCount: idx.length };
}

function makeSphereGeometry(radius = 2.2, latBands = 14, lonBands = 18) {
  const pos = [], nrm = [];
  for (let lat = 0; lat < latBands; lat++) {
    const t0 = (lat / latBands) * Math.PI, t1 = ((lat + 1) / latBands) * Math.PI;
    for (let lon = 0; lon < lonBands; lon++) {
      const p0 = (lon / lonBands) * 2 * Math.PI, p1 = ((lon + 1) / lonBands) * 2 * Math.PI;
      const pt = (t, p) => [Math.sin(t)*Math.cos(p), Math.cos(t), Math.sin(t)*Math.sin(p)];
      const a = pt(t0, p0), b = pt(t1, p0), c = pt(t1, p1), d = pt(t0, p1);
      for (const tri of [[a, b, c], [a, c, d]]) {
        for (const v of tri) {
          pos.push(v[0]*radius, v[1]*radius, v[2]*radius);
          nrm.push(v[0], v[1], v[2]);
        }
      }
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(nrm), colors: null, vertexCount: pos.length / 3 };
}

export class CADViewer3D {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: true });
    if (!this.gl) throw new Error("WebGL2 is required for the 3D CAD viewer.");
    this.layers = new Map();
    this.markers = new Map();
    this.xrayConflicts = true;
    this.focusedConflictId = null;
    this.pickCallback = opts.onPick || null;
    this.pickEnabled = false;

    // Camera spherical orbit state (headset space: +X left, +Y up, +Z visor)
    this.target = [0, 8, -8];
    this.yaw = 0.55;
    this.pitch = 0.25;
    this.dist = 230;
    this._anim = null;
    this._dirty = true;
    this._lastW = 0;
    this._lastH = 0;

    this._initGL();
    this._initControls();
    window.addEventListener("resize", () => this.requestRender());
    this._startLoop();
  }

  requestRender() {
    this._dirty = true;
  }

  _initGL() {
    const gl = this.gl;
    const vsSrc = `#version 300 es
      layout(location=0) in vec3 aPos;
      layout(location=1) in vec3 aNrm;
      layout(location=2) in vec3 aCol;
      uniform mat4 uProj;
      uniform mat4 uView;
      uniform mat4 uModel;
      uniform float uUseVertColor;
      uniform vec3 uBaseColor;
      out vec3 vWorldPos;
      out vec3 vNormal;
      out vec3 vColor;
      void main() {
        vec4 wp = uModel * vec4(aPos, 1.0);
        vWorldPos = wp.xyz;
        vNormal = normalize(mat3(uModel) * aNrm);
        vColor = mix(uBaseColor, aCol, uUseVertColor);
        gl_Position = uProj * uView * wp;
      }`;
    const fsSrc = `#version 300 es
      precision highp float;
      in vec3 vWorldPos;
      in vec3 vNormal;
      in vec3 vColor;
      uniform mat4 uView;
      uniform vec3 uCamPos;
      uniform float uUseVertColor;
      uniform float uAlpha;
      uniform float uEmissive;
      out vec4 outColor;
      void main() {
        vec3 N = normalize(vNormal);
        vec3 V = normalize(uCamPos - vWorldPos);
        if (dot(N, V) < 0.0) N = -N;
        // Camera-space orthonormal basis directly from uView (zero per-fragment pole/cone seam!)
        vec3 camR = vec3(uView[0][0], uView[1][0], uView[2][0]);
        vec3 camU = vec3(uView[0][1], uView[1][1], uView[2][1]);
        vec3 camF = vec3(uView[0][2], uView[1][2], uView[2][2]);
        vec3 L1 = normalize(camF * 0.72 + camR * 0.42 + camU * 0.55);
        vec3 L2 = normalize(camF * 0.48 - camR * 0.62 - camU * 0.25);
        float d1 = max(dot(N, L1), 0.0);
        float d2 = max(dot(N, L2), 0.0);
        vec3 H1 = normalize(L1 + V);
        // Matte natural skin shading for vertex-colored face scans; studio specular sheen for CAD meshes
        float spec = pow(max(dot(N, H1), 0.0), 36.0) * mix(0.16, 0.0, uUseVertColor);
        float hemi = mix(0.28 + 0.10 * N.y, 0.50 + 0.06 * N.y, uUseVertColor);
        float diff = mix(0.52 * d1 + 0.34 * d2, 0.34 * d1 + 0.20 * d2, uUseVertColor);
        vec3 lit = vColor * (hemi + diff) + vec3(spec);
        vec3 col = mix(lit, vColor * 1.25, uEmissive);
        outColor = vec4(col, uAlpha);
      }`;
    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    };
    this.prog = gl.createProgram();
    gl.attachShader(this.prog, compile(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(this.prog, compile(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(this.prog);
    this.u = {
      uProj: gl.getUniformLocation(this.prog, "uProj"),
      uView: gl.getUniformLocation(this.prog, "uView"),
      uModel: gl.getUniformLocation(this.prog, "uModel"),
      uUseVertColor: gl.getUniformLocation(this.prog, "uUseVertColor"),
      uBaseColor: gl.getUniformLocation(this.prog, "uBaseColor"),
      uCamPos: gl.getUniformLocation(this.prog, "uCamPos"),
      uAlpha: gl.getUniformLocation(this.prog, "uAlpha"),
      uEmissive: gl.getUniformLocation(this.prog, "uEmissive"),
    };

    // Subtle reference grid at Y = -65 mm
    const gPos = [];
    for (let i = -120; i <= 120; i += 20) {
      gPos.push(i, -68, -120, i, -68, 120);
      gPos.push(-120, -68, i, 120, -68, i);
    }
    this.gridVao = gl.createVertexArray();
    gl.bindVertexArray(this.gridVao);
    const gb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, gb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gPos), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(1);
    gl.vertexAttrib3f(1, 0, 1, 0);
    gl.disableVertexAttribArray(2);
    gl.vertexAttrib3f(2, 0.25, 0.32, 0.42);
    this.gridCount = gPos.length / 3;
    gl.bindVertexArray(null);
  }

  _uploadMesh(geom) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const bufs = [];
    const bindBuf = (loc, arr) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      bufs.push(b);
    };
    bindBuf(0, geom.positions);
    bindBuf(1, geom.normals);
    if (geom.colors) {
      bindBuf(2, geom.colors);
    } else {
      gl.disableVertexAttribArray(2);
      gl.vertexAttrib3f(2, 1, 1, 1);
    }
    gl.bindVertexArray(null);
    return { vao, bufs, vertexCount: geom.vertexCount, hasColors: !!geom.colors, positions: geom.positions };
  }

  async loadLayer(id, url, opts = {}) {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
    const buf = await resp.arrayBuffer();
    const u8 = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
    const isPlyMagic = u8.length >= 3 && u8[0] === 0x70 && u8[1] === 0x6c && u8[2] === 0x79; // "ply"
    const isPly = opts.format === "ply" || isPlyMagic || url.toLowerCase().includes(".ply");
    const geom = isPly ? parsePLY(buf) : parseSTL(buf);
    this.setLayerGeometry(id, geom, opts);
  }

  setLayerSTLBuffer(id, arrayBuffer, opts = {}) {
    const geom = parseSTL(arrayBuffer);
    this.setLayerGeometry(id, geom, opts);
  }

  setLayerGeometry(id, geom, opts = {}) {
    this.removeLayer(id);
    const gpu = this._uploadMesh(geom);
    this.layers.set(id, {
      id,
      gpu,
      visible: opts.visible !== false,
      color: opts.color || [0.65, 0.72, 0.80],
      alpha: opts.alpha ?? 1.0,
      model: opts.model || Mat4.identity(),
      isConflict: !!opts.isConflict,
      conflictId: opts.conflictId || null,
      pickable: !!opts.pickable,
      emissive: opts.emissive ?? 0.0,
    });
    this._dirty = true;
  }

  setLayerTransform(id, rowMajor4x4) {
    const layer = this.layers.get(id);
    if (layer) {
      layer.model = Mat4.fromRowMajor(rowMajor4x4);
      this._dirty = true;
    }
  }

  setLayerVisible(id, visible) {
    const layer = this.layers.get(id);
    if (layer) {
      layer.visible = !!visible;
      this._dirty = true;
    }
  }

  setLayerAlpha(id, alpha) {
    const layer = this.layers.get(id);
    if (layer) {
      layer.alpha = Number(alpha);
      this._dirty = true;
    }
  }

  removeLayer(id) {
    const old = this.layers.get(id);
    if (!old) return;
    const gl = this.gl;
    gl.deleteVertexArray(old.gpu.vao);
    old.gpu.bufs.forEach((b) => gl.deleteBuffer(b));
    this.layers.delete(id);
    this._dirty = true;
  }

  clearLayers(prefix = null) {
    for (const key of Array.from(this.layers.keys())) {
      if (!prefix || key.startsWith(prefix)) this.removeLayer(key);
    }
  }

  setMarker(id, xyz, color = [0.0, 0.9, 1.0], radius = 2.4) {
    if (!this._sphereGpu) this._sphereGpu = this._uploadMesh(makeSphereGeometry(1.0));
    const prev = this.markers.get(id);
    this.markers.set(id, {
      xyz: [xyz[0], xyz[1], xyz[2]],
      baseRadius: radius,
      color,
      pulseStart: prev ? prev.pulseStart : 0,
      pulseCycles: prev ? prev.pulseCycles : 0,
    });
    this._dirty = true;
  }

  pulseMarker(id, cycles = 3) {
    const mk = this.markers.get(id);
    if (!mk) return;
    mk.pulseStart = performance.now();
    mk.pulseCycles = cycles;
    this._dirty = true;
  }

  clearMarkers() {
    this.markers.clear();
    this._dirty = true;
  }

  _portraitZoomFactor() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(rect.width || this.canvas.clientWidth || 1, 1);
    const h = Math.max(rect.height || this.canvas.clientHeight || 1, 1);
    const aspect = w / h;
    // Perspective uses a fixed vertical FOV, so narrow portrait viewports (aspect < 1)
    // pull the camera back proportionally so the full headset & face fit cleanly on screen.
    return aspect < 1.0 ? Math.min(2.05, 1.08 / Math.max(aspect, 0.48)) : 1.0;
  }

  setCameraPreset(preset) {
    const presets = {
      iso:   { yaw: 0.58, pitch: 0.24, dist: 230, target: [0, 8, -8] },
      front: { yaw: 0.0,  pitch: 0.05, dist: 210, target: [0, 6, -5] },
      back:  { yaw: Math.PI, pitch: 0.08, dist: 210, target: [0, 6, -5] },
      side:  { yaw: Math.PI / 2, pitch: 0.05, dist: 215, target: [0, 8, -10] },
      top:   { yaw: 0.0,  pitch: 1.48, dist: 235, target: [0, 8, -8] },
      face:  { yaw: 0.0,  pitch: 0.06, dist: 260, target: [0, 2, -25] },
    };
    const p = presets[preset] || presets.iso;
    const zf = this._portraitZoomFactor();
    this.flyTo(p.target, p.yaw, p.pitch, Math.min(560, p.dist * zf));
  }

  focusOnPoint(xyz, dist = 95) {
    this.flyTo(xyz, this.yaw, this.pitch, dist);
  }

  flyTo(target, yaw, pitch, dist, durationMs = 360) {
    this._anim = {
      t0: performance.now(),
      dur: durationMs,
      from: { target: [...this.target], yaw: this.yaw, pitch: this.pitch, dist: this.dist },
      to: { target: [...target], yaw, pitch, dist },
    };
    this._dirty = true;
  }

  _getEye() {
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw);
    return [
      this.target[0] + this.dist * cp * sy,
      this.target[1] + this.dist * sp,
      this.target[2] + this.dist * cp * cy,
    ];
  }

  _initControls() {
    const pointers = new Map();
    let btn = 0, downX = 0, downY = 0, hadMultiTouch = false;
    let prevPinchDist = 0, prevMidX = 0, prevMidY = 0;
    const c = this.canvas;
    const panBy = (dx, dy) => {
      const scale = this.dist * 0.0014;
      const right = [Math.cos(this.yaw), 0, -Math.sin(this.yaw)];
      const up = [
        -Math.sin(this.pitch) * Math.sin(this.yaw),
        Math.cos(this.pitch),
        -Math.sin(this.pitch) * Math.cos(this.yaw),
      ];
      for (let i = 0; i < 3; i++) {
        this.target[i] += (-dx * right[i] + dy * up[i]) * scale;
      }
    };
    const updatePinchState = () => {
      const pts = Array.from(pointers.values());
      if (pts.length >= 2) {
        prevPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        prevMidX = 0.5 * (pts[0].x + pts[1].x);
        prevMidY = 0.5 * (pts[0].y + pts[1].y);
      } else {
        prevPinchDist = 0;
      }
    };

    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => {
      this._anim = null;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType });
      if (pointers.size === 1) {
        btn = e.button;
        downX = e.clientX;
        downY = e.clientY;
        hadMultiTouch = false;
      } else {
        hadMultiTouch = true;
        updatePinchState();
      }
      try { c.setPointerCapture(e.pointerId); } catch (_) {}
    });
    c.addEventListener("pointermove", (e) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      prev.x = e.clientX;
      prev.y = e.clientY;

      if (pointers.size >= 2) {
        const pts = Array.from(pointers.values());
        const distNow = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        const midX = 0.5 * (pts[0].x + pts[1].x);
        const midY = 0.5 * (pts[0].y + pts[1].y);
        if (prevPinchDist > 8 && distNow > 8) {
          this.dist = Math.max(35, Math.min(600, this.dist * (prevPinchDist / distNow)));
        }
        panBy(midX - prevMidX, midY - prevMidY);
        prevPinchDist = distNow;
        prevMidX = midX;
        prevMidY = midY;
        this._dirty = true;
        return;
      }

      if (btn === 2 || e.shiftKey) {
        panBy(dx, dy);
      } else {
        this.yaw -= dx * 0.007;
        this.pitch = Math.max(-1.52, Math.min(1.52, this.pitch + dy * 0.007));
      }
      this._dirty = true;
    });
    const endPointer = (e, allowPick) => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      pointers.delete(e.pointerId);
      if (pointers.size >= 2) {
        updatePinchState();
        return;
      }
      if (pointers.size === 1) {
        prevPinchDist = 0;
        return;
      }
      if (allowPick && !hadMultiTouch && this.pickEnabled && this.pickCallback) {
        const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
        const tol = prev.type === "touch" ? 11 : 5;
        if (moved < tol && (btn === 0 || prev.type === "touch")) {
          const hit = this._raycastPick(e.clientX, e.clientY);
          if (hit) this.pickCallback(hit);
        }
      }
    };
    c.addEventListener("pointerup", (e) => endPointer(e, true));
    c.addEventListener("pointercancel", (e) => endPointer(e, false));
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      this._anim = null;
      this.dist = Math.max(35, Math.min(600, this.dist * Math.exp(e.deltaY * 0.0012)));
      this._dirty = true;
    }, { passive: false });
  }

  _raycastPick(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
    const aspect = rect.width / Math.max(rect.height, 1);
    const proj = Mat4.perspective(0.72, aspect, 1.0, 2000.0);
    const view = Mat4.lookAt(this._getEye(), this.target, [0, 1, 0]);
    const invVP = Mat4.invert(Mat4.multiply(proj, view));
    const pNear = Mat4.transformPoint(invVP, [nx, ny, -1]);
    const pFar = Mat4.transformPoint(invVP, [nx, ny, 1]);
    let dir = [pFar[0]-pNear[0], pFar[1]-pNear[1], pFar[2]-pNear[2]];
    const dl = Math.hypot(...dir) || 1;
    dir = dir.map((v) => v / dl);

    let bestT = Infinity, bestHit = null;
    for (const layer of this.layers.values()) {
      if (!layer.visible || !layer.pickable) continue;
      const invM = Mat4.invert(layer.model);
      const ro = Mat4.transformPoint(invM, pNear);
      let rd = Mat4.transformDir(invM, dir);
      const rdl = Math.hypot(...rd) || 1;
      rd = rd.map((v) => v / rdl);
      const pos = layer.gpu.positions;
      for (let i = 0; i < pos.length; i += 9) {
        const ax = pos[i], ay = pos[i+1], az = pos[i+2];
        const e1x = pos[i+3]-ax, e1y = pos[i+4]-ay, e1z = pos[i+5]-az;
        const e2x = pos[i+6]-ax, e2y = pos[i+7]-ay, e2z = pos[i+8]-az;
        const hx = rd[1]*e2z - rd[2]*e2y, hy = rd[2]*e2x - rd[0]*e2z, hz = rd[0]*e2y - rd[1]*e2x;
        const a = e1x*hx + e1y*hy + e1z*hz;
        if (Math.abs(a) < 1e-7) continue;
        const f = 1.0 / a;
        const sx = ro[0]-ax, sy = ro[1]-ay, sz = ro[2]-az;
        const u = f * (sx*hx + sy*hy + sz*hz);
        if (u < 0 || u > 1) continue;
        const qx = sy*e1z - sz*e1y, qy = sz*e1x - sx*e1z, qz = sx*e1y - sy*e1x;
        const v = f * (rd[0]*qx + rd[1]*qy + rd[2]*qz);
        if (v < 0 || u + v > 1) continue;
        const t = f * (e2x*qx + e2y*qy + e2z*qz);
        if (t > 0.1 && t < bestT) {
          bestT = t;
          const localPt = [ro[0]+rd[0]*t, ro[1]+rd[1]*t, ro[2]+rd[2]*t];
          const worldPt = Mat4.transformPoint(layer.model, localPt);
          bestHit = { layerId: layer.id, local: localPt, world: worldPt };
        }
      }
    }
    return bestHit;
  }

  _hasActiveAnimation(now) {
    if (this._anim) return true;
    for (const l of this.layers.values()) {
      if (l.visible && l.isConflict) return true;
    }
    for (const mk of this.markers.values()) {
      if (mk.pulseStart && mk.pulseCycles > 0 && (now - mk.pulseStart) < mk.pulseCycles * 560 + 40) {
        return true;
      }
    }
    return false;
  }

  _startLoop() {
    const draw = (now) => {
      if (this._anim) {
        const t = Math.min(1, (now - this._anim.t0) / this._anim.dur);
        const s = t * t * (3 - 2 * t);
        const { from, to } = this._anim;
        this.target = [0,1,2].map((i) => from.target[i] + s*(to.target[i]-from.target[i]));
        this.yaw = from.yaw + s*(to.yaw - from.yaw);
        this.pitch = from.pitch + s*(to.pitch - from.pitch);
        this.dist = from.dist + s*(to.dist - from.dist);
        if (t >= 1) this._anim = null;
        this._dirty = true;
      }
      const cw = this.canvas.clientWidth;
      const ch = this.canvas.clientHeight;
      if (cw !== this._lastW || ch !== this._lastH) {
        this._lastW = cw;
        this._lastH = ch;
        this._dirty = true;
      }
      if (this._dirty || this._hasActiveAnimation(now)) {
        this._dirty = false;
        this._render(now);
      }
      requestAnimationFrame(draw);
    };
    requestAnimationFrame(draw);
  }

  _render(now) {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.082, 0.125, 0.176, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const proj = Mat4.perspective(0.72, w / h, 1.0, 2000.0);
    const eye = this._getEye();
    const view = Mat4.lookAt(eye, this.target, [0, 1, 0]);

    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.u.uProj, false, proj);
    gl.uniformMatrix4fv(this.u.uView, false, view);
    gl.uniform3fv(this.u.uCamPos, eye);

    // Subtle floor grid
    gl.uniformMatrix4fv(this.u.uModel, false, Mat4.identity());
    gl.uniform1f(this.u.uUseVertColor, 0.0);
    gl.uniform3f(this.u.uBaseColor, 0.22, 0.29, 0.40);
    gl.uniform1f(this.u.uAlpha, 0.35);
    gl.uniform1f(this.u.uEmissive, 0.8);
    gl.bindVertexArray(this.gridVao);
    gl.drawArrays(gl.LINES, 0, this.gridCount);

    // Separate opaque, transparent, and conflict layers
    const opaque = [], trans = [], conflicts = [];
    for (const l of this.layers.values()) {
      if (!l.visible) continue;
      if (l.isConflict) conflicts.push(l);
      else if (l.alpha < 0.99) trans.push(l);
      else opaque.push(l);
    }

    const drawLayer = (l, alphaOverride = null, emissiveOverride = null) => {
      gl.uniformMatrix4fv(this.u.uModel, false, l.model);
      gl.uniform1f(this.u.uUseVertColor, l.gpu.hasColors ? 1.0 : 0.0);
      gl.uniform3fv(this.u.uBaseColor, l.color);
      gl.uniform1f(this.u.uAlpha, alphaOverride ?? l.alpha);
      gl.uniform1f(this.u.uEmissive, emissiveOverride ?? l.emissive);
      gl.bindVertexArray(l.gpu.vao);
      gl.drawArrays(gl.TRIANGLES, 0, l.gpu.vertexCount);
    };

    gl.depthMask(true);
    for (const l of opaque) {
      if (l.id === "ref_headset") {
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1.5, 2.0);
        drawLayer(l);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      } else {
        drawLayer(l);
      }
    }

    // Depth-prepass per translucent mesh eliminates internal back-triangle speckling cleanly!
    for (const l of trans) {
      gl.colorMask(false, false, false, false);
      gl.depthMask(true);
      gl.depthFunc(gl.LEQUAL);
      drawLayer(l);
      gl.colorMask(true, true, true, true);
      gl.depthMask(false);
      gl.depthFunc(gl.LEQUAL);
      drawLayer(l);
    }

    // Render Collision Conflicts in bright pulsing red/amber!
    const pulse = 0.55 + 0.45 * Math.sin(now * 0.0065);
    for (const l of conflicts) {
      const isFocused = this.focusedConflictId && l.conflictId === this.focusedConflictId;
      const em = isFocused ? 0.95 : (0.55 + 0.30 * pulse);
      // 1) Normal depth-tested solid pass
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(true);
      drawLayer(l, 0.94, em);
      // 2) Optional X-Ray pass so internal/occluded collision conflicts glow right through the carrier!
      if (this.xrayConflicts) {
        gl.depthFunc(gl.ALWAYS);
        gl.depthMask(false);
        drawLayer(l, isFocused ? 0.62 : (0.30 + 0.18 * pulse), 0.92);
      }
    }
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);

    // Render 3D Landmark Markers (always visible on top of face mesh, with 2-3x breathing pulse when selected!)
    if (this._sphereGpu && this.markers.size > 0) {
      gl.depthFunc(gl.ALWAYS);
      const cycleMs = 560; // Smooth ~0.56s per breath -> 3 breaths in ~1.7s
      for (const mk of this.markers.values()) {
        let scale = mk.baseRadius;
        let em = 0.55;
        let col = mk.color;
        if (mk.pulseStart && mk.pulseCycles > 0) {
          const elapsed = now - mk.pulseStart;
          const totalMs = mk.pulseCycles * cycleMs;
          if (elapsed >= 0 && elapsed < totalMs) {
            const phase = (elapsed / cycleMs) * Math.PI * 2;
            const breath = 0.5 - 0.5 * Math.cos(phase); // 0 -> 1 -> 0 smoothly each cycle
            scale = mk.baseRadius * (1.0 + 1.25 * breath);
            em = 0.55 + 0.45 * breath;
            // Subtle bright white highlight at peak of breath
            col = [
              Math.min(1.0, mk.color[0] + 0.35 * breath),
              Math.min(1.0, mk.color[1] + 0.35 * breath),
              Math.min(1.0, mk.color[2] + 0.35 * breath),
            ];
          } else if (elapsed >= totalMs) {
            mk.pulseStart = 0;
            mk.pulseCycles = 0;
          }
        }
        const m = Mat4.identity();
        m[0] = scale; m[5] = scale; m[10] = scale;
        m[12] = mk.xyz[0]; m[13] = mk.xyz[1]; m[14] = mk.xyz[2];
        gl.uniformMatrix4fv(this.u.uModel, false, m);
        gl.uniform1f(this.u.uUseVertColor, 0.0);
        gl.uniform3fv(this.u.uBaseColor, col);
        gl.uniform1f(this.u.uAlpha, 0.96);
        gl.uniform1f(this.u.uEmissive, em);
        gl.bindVertexArray(this._sphereGpu.vao);
        gl.drawArrays(gl.TRIANGLES, 0, this._sphereGpu.vertexCount);
      }
      gl.depthFunc(gl.LEQUAL);
    }

    gl.bindVertexArray(null);
  }
}
