/**
 * 100% Client-Side RAM-Only Webcam 3D Face Scanner for Steam Frame Interface Studio.
 *
 * Uses MediaPipe Face Landmarker + Selfie Segmenter (WASM/WebGL via jsDelivr,
 * lazy-loaded ONLY when the user opens the scanner) to capture:
 *   1. Forehead ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm) calibration frame with
 *      automatic forehead ROI quad detection + interactive 4-corner fine-tuning
 *      (plus optional known-IPD cross-check / skip-card mode).
 *   2. Guided FaceID-style multi-pose keyframes (Front, +/-22°, +/-38°, +/-50° profile,
 *      up/down pitch) with live framing, motion-blur, and neutral-expression guards,
 *      plus outer profile silhouette extraction on yawed views.
 *
 * Zero camera frames ever leave browser RAM; stream tracks stop the instant capture ends.
 */

const MEDIAPIPE_VERSION = "0.10.18";
// Exact pinned immutable upstream module (matches path-scoped CSP; no mutable +esm rebundle)
const MEDIAPIPE_ESM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/vision_bundle.mjs`;
const MEDIAPIPE_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
// Self-hosted same-origin model files (zero calls to storage.googleapis.com!)
const FACE_LANDMARKER_FILE = "face_landmarker.task";
const SELFIE_SEGMENTER_FILE = "selfie_segmenter.tflite";

const CARD_W_MM = 85.60;
const CARD_H_MM = 53.98;
const CARD_CORNER_R_MM = 3.18; // ISO/IEC 7810 ID-1 standard corner radius
const CARD_ASPECT = CARD_W_MM / CARD_H_MM; // 1.58577
const CARD_R_FRAC_W = CARD_CORNER_R_MM / CARD_W_MM; // 0.03715
const CARD_R_FRAC_H = CARD_CORNER_R_MM / CARD_H_MM; // 0.05891

// Guided multi-pose targets (yaw in raw unmirrored camera deg: + = nose points image-right, - = image-left)
// Thresholds stay comfortably inside MediaPipe's reliable tracking envelope even in dim rooms!
const POSE_TARGETS = [
  { id: "front",      label: "Look Straight Ahead",      short: "Front",  ringAngle: -90,  check: (y, p) => Math.abs(y) <= 8.5 && Math.abs(p) <= 10, rgb: true,  sil: false, core: true },
  { id: "yaw_L25",    label: "Turn Gently Left (~22°)",  short: "L 22°",  ringAngle: -145, check: (y, p) => y >= 15 && y <= 31 && Math.abs(p) <= 20,  rgb: true,  sil: false, core: true },
  { id: "yaw_R25",    label: "Turn Gently Right (~22°)", short: "R 22°",  ringAngle: -35,  check: (y, p) => y <= -15 && y >= -31 && Math.abs(p) <= 20, rgb: true, sil: false, core: true },
  { id: "yaw_L50",    label: "Turn Further Left (~38°)", short: "L 38°",  ringAngle: 175,  check: (y, p) => y >= 32 && y <= 46 && Math.abs(p) <= 26,  rgb: false, sil: true,  core: true },
  { id: "yaw_R50",    label: "Turn Further Right (~38°)",short: "R 38°",  ringAngle: 5,    check: (y, p) => y <= -32 && y >= -46 && Math.abs(p) <= 26, rgb: false, sil: true,  core: true },
  { id: "profile_L",  label: "Side Profile Left (~50°)", short: "Prof L", ringAngle: 135,  check: (y, p) => y >= 47 && Math.abs(p) <= 32,               rgb: false, sil: true,  core: false },
  { id: "profile_R",  label: "Side Profile Right (~50°)",short: "Prof R", ringAngle: 45,   check: (y, p) => y <= -47 && Math.abs(p) <= 32,              rgb: false, sil: true,  core: false },
  { id: "pitch_up",   label: "Tilt Chin Slightly Up",    short: "Up",     ringAngle: -90,  check: (y, p) => Math.abs(y) <= 18 && p <= -10.5,            rgb: false, sil: false, core: false },
  { id: "pitch_down", label: "Tilt Chin Slightly Down",  short: "Down",   ringAngle: 90,   check: (y, p) => Math.abs(y) <= 18 && p >= 10.5,             rgb: false, sil: false, core: false },
];

const IS_IOS_OR_MOBILE =
  /iPad|iPhone|iPod|Android/i.test(navigator.userAgent || "")
  || (navigator.platform === "MacIntel" && (navigator.maxTouchPoints || 0) > 1);
const IS_IOS =
  /iPad|iPhone|iPod/i.test(navigator.userAgent || "")
  || (navigator.platform === "MacIntel" && (navigator.maxTouchPoints || 0) > 1);

let mpModulePromise = null;
let faceLandmarkerPromise = null;
let imageSegmenterPromise = null;

async function releaseMediaPipeMemory() {
  try {
    if (faceLandmarkerPromise) {
      const lm = await faceLandmarkerPromise.catch(() => null);
      lm?.close?.();
    }
  } catch (_) {}
  try {
    if (imageSegmenterPromise) {
      const seg = await imageSegmenterPromise.catch(() => null);
      seg?.close?.();
    }
  } catch (_) {}
  faceLandmarkerPromise = null;
  imageSegmenterPromise = null;
}

async function loadMediaPipe(api, onStatus) {
  if (!mpModulePromise) {
    if (onStatus) onStatus("Loading MediaPipe Face Vision (WASM, 100% local)...");
    mpModulePromise = import(MEDIAPIPE_ESM);
  }
  const mp = await mpModulePromise;
  const { FilesetResolver, FaceLandmarker, ImageSegmenter } = mp;
  const landmarkerUrl = api.webcamAssetUrl(FACE_LANDMARKER_FILE);
  const segmenterUrl = api.webcamAssetUrl(SELFIE_SEGMENTER_FILE);

  if (!faceLandmarkerPromise) {
    faceLandmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
      const create = async (delegate) =>
        FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: landmarkerUrl, delegate },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      // On iOS Safari, CPU WASM avoids competing with WebGL 3D viewer GPU contexts & saves tab RAM
      if (IS_IOS) return await create("CPU");
      try {
        return await create("GPU");
      } catch (_) {
        return await create("CPU");
      }
    })();
  }

  // Lazy non-fatal selfie segmenter for crisp profile silhouette extraction (self-hosted!)
  if (!imageSegmenterPromise) {
    imageSegmenterPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
        return await ImageSegmenter.createFromOptions(vision, {
          baseOptions: { modelAssetPath: segmenterUrl, delegate: "CPU" },
          runningMode: "IMAGE",
          outputCategoryMask: false,
          outputConfidenceMasks: true,
        });
      } catch (err) {
        console.warn("[WebcamScanner] Selfie segmenter unavailable, falling back to landmark-only:", err);
        return null;
      }
    })();
  }

  const [landmarker, segmenter] = await Promise.all([faceLandmarkerPromise, imageSegmenterPromise]);
  return { landmarker, segmenter };
}

/** Extract signed yaw & pitch (degrees) from MediaPipe's 4x4 facial transformation matrix (column-major). */
function poseAnglesFromMatrix(matData, lmNorm = null) {
  if (!matData || matData.length < 16) return null;
  // MediaPipe Tasks Vision outputs a column-major 4x4 matrix (m[8], m[9], m[10] = col 2 = +Z face normal)
  // Fallback check: verify sign against 2D nose-vs-eyes offset so yaw sign is 100% consistent!
  let fx = matData[8];
  const fy = matData[9];
  const fz = matData[10];
  if (Math.hypot(fx, fy, fz) < 0.2) {
    // Row-major fallback just in case
    fx = matData[2];
  }
  let yawDeg = (Math.atan2(fx, Math.abs(fz) + 1e-6) * 180) / Math.PI;
  const pitchDeg = (Math.atan2(-fy, Math.hypot(fx, fz) + 1e-6) * 180) / Math.PI;
  if (lmNorm && lmNorm.length >= 264) {
    const noseX = lmNorm[4].x;
    const eyeMidX = 0.5 * (lmNorm[33].x + lmNorm[263].x);
    // If nose is clearly shifted to one side (>0.015), ensure yawDeg sign matches nose shift
    if (Math.abs(noseX - eyeMidX) > 0.015 && (noseX - eyeMidX) * yawDeg < 0) {
      yawDeg = -yawDeg;
    }
  }
  return { yawDeg, pitchDeg };
}

/** Fallback geometric yaw/pitch from 2D landmarks if matrix isn't available. */
function poseAnglesFromLandmarks(lm) {
  const nose = lm[4];
  const lEye = lm[263];
  const rEye = lm[33];
  const midX = 0.5 * (lEye.x + rEye.x);
  const midY = 0.5 * (lEye.y + rEye.y);
  const eyeSpan = Math.max(Math.hypot(lEye.x - rEye.x, lEye.y - rEye.y), 0.04);
  const yawDeg = Math.max(-85, Math.min(85, ((nose.x - midX) / (0.5 * eyeSpan)) * 45));
  const pitchDeg = Math.max(-45, Math.min(45, (((nose.y - midY) / eyeSpan) - 0.42) * 75));
  return { yawDeg, pitchDeg };
}

/** Order 4 arbitrary 2D points as [TL, TR, BR, BL] (in raw image coordinates). */
function orderQuadCorners(pts) {
  const arr = pts.map((p) => [p[0], p[1]]);
  arr.sort((a, b) => a[1] - b[1]);
  const top = arr.slice(0, 2).sort((a, b) => a[0] - b[0]);
  const bot = arr.slice(2, 4).sort((a, b) => a[0] - b[0]);
  return [top[0], top[1], bot[1], bot[0]];
}

/** Compute live card aspect ratio, perspective skew, and brow-plane estimated IPD (mm). */
function evaluateCardQuadMetrics(rawCorners, lmPx) {
  const [tl, tr, br, bl] = orderQuadCorners(rawCorners);
  const wTop = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
  const wBot = Math.hypot(br[0] - bl[0], br[1] - bl[1]);
  const hLeft = Math.hypot(bl[0] - tl[0], bl[1] - tl[1]);
  const hRight = Math.hypot(br[0] - tr[0], br[1] - tr[1]);
  const wMean = 0.5 * (wTop + wBot);
  const hMean = 0.5 * (hLeft + hRight);
  const ratio = wMean / Math.max(hMean, 1e-3);
  const wSkew = Math.abs(wTop - wBot) / Math.max(wMean, 1e-3);
  const hSkew = Math.abs(hLeft - hRight) / Math.max(hMean, 1e-3);
  const ratioOk = ratio >= 1.46 && ratio <= 1.72 && wSkew < 0.14 && hSkew < 0.14;

  // Shoelace quad area (in px^2) -> roll-invariant mm/px at forehead plane
  const poly = [tl, tr, br, bl];
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    area2 += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
  }
  const areaPx = Math.max(0.5 * Math.abs(area2), 1.0);
  const mmPerPxBrow = Math.sqrt((CARD_W_MM * CARD_H_MM) / areaPx);

  let estIpdMm = null;
  if (lmPx && lmPx.length >= 468) {
    let pL, pR;
    if (lmPx.length >= 478) {
      pL = lmPx[468];
      pR = lmPx[473];
    } else {
      pL = [0.5 * (lmPx[362][0] + lmPx[263][0]), 0.5 * (lmPx[362][1] + lmPx[263][1])];
      pR = [0.5 * (lmPx[33][0] + lmPx[133][0]), 0.5 * (lmPx[33][1] + lmPx[133][1])];
    }
    const ipdPx = Math.hypot(pL[0] - pR[0], pL[1] - pR[1]);
    // Adapt forehead-to-cornea Z perspective (~10.5 mm) to actual camera distance (close phone vs desktop)
    const estDistMm = Math.max(180.0, Math.min(900.0, 680.0 * mmPerPxBrow));
    estIpdMm = ipdPx * mmPerPxBrow * (1.0 + 10.5 / estDistMm);
  }
  const ipdOk = estIpdMm !== null && estIpdMm >= 52.0 && estIpdMm <= 76.0;
  return { ratio, ratioOk, estIpdMm, ipdOk, wMean, hMean };
}

/**
 * Sub-pixel straight-edge line snap for an ISO/IEC 7810 ID-1 card quad.
 * Uses directional RGB color gradients (catches colored cards whose luminance matches skin),
 * collects up to top-2 local gradient peaks per scanline across 18 scanlines (middle 72%
 * of each side, skipping the 3.18 mm rounded corners & immune to interior magstripes/text),
 * fits 4 color-step-consistent straight lines via 1D RANSAC + weighted OLS, and intersects
 * them for exact sharp virtual corners. Uses < 20 KB transient memory on the existing ImageData.
 */
function snapCardQuadSubpixel(imgData, rawCorners, searchRadOverride = null) {
  const w = imgData.width;
  const h = imgData.height;
  const data = imgData.data;
  const ordered = orderQuadCorners(rawCorners);

  const sampleRgb = (x, y, outRgb) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) return false;
    const fx = x - x0;
    const fy = y - y0;
    const w00 = (1 - fx) * (1 - fy);
    const w10 = fx * (1 - fy);
    const w01 = (1 - fx) * fy;
    const w11 = fx * fy;
    const p00 = (y0 * w + x0) * 4;
    const p10 = p00 + 4;
    const p01 = p00 + w * 4;
    const p11 = p01 + 4;
    outRgb[0] = w00 * data[p00] + w10 * data[p10] + w01 * data[p01] + w11 * data[p11];
    outRgb[1] = w00 * data[p00 + 1] + w10 * data[p10 + 1] + w01 * data[p01 + 1] + w11 * data[p11 + 1];
    outRgb[2] = w00 * data[p00 + 2] + w10 * data[p10 + 2] + w01 * data[p01 + 2] + w11 * data[p11 + 2];
    return true;
  };

  const wMean = 0.5 * (
    Math.hypot(ordered[1][0] - ordered[0][0], ordered[1][1] - ordered[0][1]) +
    Math.hypot(ordered[2][0] - ordered[3][0], ordered[2][1] - ordered[3][1])
  );
  const hMean = 0.5 * (
    Math.hypot(ordered[3][0] - ordered[0][0], ordered[3][1] - ordered[0][1]) +
    Math.hypot(ordered[2][0] - ordered[1][0], ordered[2][1] - ordered[1][1])
  );
  const searchRad = searchRadOverride
    ? Math.max(4, Math.min(20, Math.round(searchRadOverride)))
    : Math.max(7, Math.min(15, Math.round(Math.min(wMean, hMean) * 0.11)));

  const cMidX = 0.25 * (ordered[0][0] + ordered[1][0] + ordered[2][0] + ordered[3][0]);
  const cMidY = 0.25 * (ordered[0][1] + ordered[1][1] + ordered[2][1] + ordered[3][1]);

  const lines = [];
  let snappedEdges = 0;
  const tmpRgb = new Float64Array(3);
  const nProf = 2 * searchRad + 3;
  const profR = new Float64Array(nProf);
  const profG = new Float64Array(nProf);
  const profB = new Float64Array(nProf);
  const nGrad = 2 * searchRad + 1;
  const mags = new Float64Array(nGrad);
  const dR = new Float64Array(nGrad);
  const dG = new Float64Array(nGrad);
  const dB = new Float64Array(nGrad);

  for (let e = 0; e < 4; e++) {
    const pA = ordered[e];
    const pB = ordered[(e + 1) % 4];
    const ex = pB[0] - pA[0];
    const ey = pB[1] - pA[1];
    const elen = Math.hypot(ex, ey);
    if (elen < 20) return { corners: ordered, snappedEdges: 0, accepted: false };
    const tx = ex / elen;
    const ty = ey / elen;
    let nx = -ty;
    let ny = tx;
    // Ensure normal points strictly OUTWARD from card center (+s = outside, -s = inside card)
    const midX = 0.5 * (pA[0] + pB[0]);
    const midY = 0.5 * (pA[1] + pB[1]);
    if ((midX - cMidX) * nx + (midY - cMidY) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }

    const origLine = { nx, ny, c: nx * pA[0] + ny * pA[1] };

    const samples = [];
    const nScan = 18;
    for (let k = 0; k < nScan; k++) {
      const t = 0.14 + (k / (nScan - 1)) * 0.72;
      const bx = pA[0] + t * ex;
      const by = pA[1] + t * ey;
      let valid = true;
      for (let idx = 0; idx < nProf; idx++) {
        const s = idx - searchRad - 1;
        if (!sampleRgb(bx + s * nx, by + s * ny, tmpRgb)) {
          valid = false;
          break;
        }
        profR[idx] = tmpRgb[0];
        profG[idx] = tmpRgb[1];
        profB[idx] = tmpRgb[2];
      }
      if (!valid) continue;

      for (let j = 0; j < nGrad; j++) {
        const gr = 0.5 * (profR[j + 2] - profR[j]);
        const gg = 0.5 * (profG[j + 2] - profG[j]);
        const gb = 0.5 * (profB[j + 2] - profB[j]);
        dR[j] = gr;
        dG[j] = gg;
        dB[j] = gb;
        mags[j] = Math.sqrt((gr * gr + gg * gg + gb * gb) / 3.0);
      }

      // Collect up to top-2 local maxima per scanline (prevents interior magstripes/text from hiding outer border!)
      const peaks = [];
      for (let j = 1; j < nGrad - 1; j++) {
        const m = mags[j];
        if (m >= 4.5 && m >= mags[j - 1] && m >= mags[j + 1]) {
          const denom = mags[j - 1] - 2.0 * m + mags[j + 1];
          let ds = 0.0;
          if (Math.abs(denom) > 1e-6) {
            ds = Math.max(-0.5, Math.min(0.5, (0.5 * (mags[j - 1] - mags[j + 1])) / denom));
          }
          const sPos = (j - searchRad) + ds;
          const vNorm = Math.max(Math.hypot(dR[j], dG[j], dB[j]), 1e-6);
          const satM = (m - 3.5) / ((m - 3.5) + 14.0);
          peaks.push({
            u: t - 0.5,
            s: sPos,
            satM,
            ur: dR[j] / vNorm,
            ug: dG[j] / vNorm,
            ub: dB[j] / vNorm,
          });
        }
      }
      peaks.sort((a, b) => b.satM - a.satM);
      for (let p = 0; p < Math.min(2, peaks.length); p++) {
        samples.push(peaks[p]);
      }
    }

    // 1D RANSAC requiring consistent RGB color-step direction along the straight card side
    let bestInliers = [];
    let bestScore = -1;
    for (let i = 0; i < samples.length; i++) {
      const si = samples[i];
      for (let j = i + 1; j < samples.length; j++) {
        const sj = samples[j];
        const du = sj.u - si.u;
        if (Math.abs(du) < 0.22) continue;
        const dotIJ = si.ur * sj.ur + si.ug * sj.ug + si.ub * sj.ub;
        if (dotIJ < 0.65) continue;
        const b = (sj.s - si.s) / du;
        if (Math.abs(b) > elen * 0.24) continue;
        const a = si.s - b * si.u;
        let score = 0;
        const inl = [];
        for (let m = 0; m < samples.length; m++) {
          const q = samples[m];
          const dotQ = si.ur * q.ur + si.ug * q.ug + si.ub * q.ub;
          if (dotQ < 0.60) continue;
          if (Math.abs(q.s - (a + b * q.u)) <= 1.35) {
            inl.push(q);
            score += 0.65 + 0.55 * q.satM;
          }
        }
        // Mild proximity prior around current edge (extra mild penalty against jumping inward into magstripes)
        const inwardPen = a < -3.0 ? 0.012 * (-a - 3.0) : 0.0;
        score *= Math.max(0.2, 1.0 - 0.015 * Math.abs(a) - inwardPen);
        if (score > bestScore) {
          bestScore = score;
          bestInliers = inl;
        }
      }
    }

    if (bestInliers.length < 6) {
      lines.push(origLine);
      continue;
    }

    // Deduplicate to at most 1 strongest inlier per scanline u, then weighted OLS refit: s = a + b * u
    const byU = new Map();
    for (const q of bestInliers) {
      const key = Math.round(q.u * 10000);
      const prev = byU.get(key);
      if (!prev || q.satM > prev.satM) byU.set(key, q);
    }
    const uniqInl = Array.from(byU.values());
    if (uniqInl.length < 6) {
      lines.push(origLine);
      continue;
    }

    let sw = 0, su = 0, ss = 0, suu = 0, sus = 0;
    for (const q of uniqInl) {
      const wt = q.satM;
      sw += wt;
      su += wt * q.u;
      ss += wt * q.s;
      suu += wt * q.u * q.u;
      sus += wt * q.u * q.s;
    }
    const det = sw * suu - su * su;
    if (Math.abs(det) < 1e-6) {
      lines.push(origLine);
      continue;
    }
    const a = (suu * ss - su * sus) / det;
    const b = (sw * sus - su * ss) / det;
    if (Math.abs(a) > searchRad * 0.95 || Math.abs(b) > elen * 0.24) {
      lines.push(origLine);
      continue;
    }

    const q0x = pA[0] + (a - 0.5 * b) * nx;
    const q0y = pA[1] + (a - 0.5 * b) * ny;
    const q1x = pB[0] + (a + 0.5 * b) * nx;
    const q1y = pB[1] + (a + 0.5 * b) * ny;
    const dl = Math.hypot(q1x - q0x, q1y - q0y);
    if (dl < 20) {
      lines.push(origLine);
      continue;
    }
    const lnx = -(q1y - q0y) / dl;
    const lny = (q1x - q0x) / dl;
    lines.push({ nx: lnx, ny: lny, c: lnx * q0x + lny * q0y });
    snappedEdges++;
  }

  if (snappedEdges === 0) {
    return { corners: ordered, snappedEdges: 0, accepted: false };
  }

  // Intersect adjacent lines -> 4 sharp virtual corners
  const out = [];
  for (let i = 0; i < 4; i++) {
    const l1 = lines[(i + 3) % 4];
    const l2 = lines[i];
    const det = l1.nx * l2.ny - l1.ny * l2.nx;
    if (Math.abs(det) < 0.25) {
      return { corners: ordered, snappedEdges: 0, accepted: false };
    }
    const x = (l1.c * l2.ny - l1.ny * l2.c) / det;
    const y = (l1.nx * l2.c - l1.c * l2.nx) / det;
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 2 || x > w - 2 || y < 2 || y > h - 2) {
      return { corners: ordered, snappedEdges: 0, accepted: false };
    }
    if (Math.hypot(x - ordered[i][0], y - ordered[i][1]) > Math.max(searchRad * 1.75, 18)) {
      return { corners: ordered, snappedEdges: 0, accepted: false };
    }
    out.push([x, y]);
  }

  const mAfter = evaluateCardQuadMetrics(out, null);
  if (mAfter.ratio < 1.32 || mAfter.ratio > 1.85) {
    return { corners: ordered, snappedEdges: 0, accepted: false };
  }
  return { corners: out, snappedEdges, accepted: true };
}

/**
 * 2-stage RGB integral-image + oriented forehead ID-1 card detector (raw image coordinates).
 * - Uses soft-saturated RGB color gradients (catches same-luminance colored cards & resists internal magstripes/logos)
 * - Scores strictly the middle 70% of all 4 sides via O(1) integral images (ignores eyebrows, hair, & background)
 * - Applies 3-of-4 side balance + corner-termination checks (resists dark card on dark hair & finger occlusion)
 * - Refines roll angle across +/-10 deg around the user's eye line so tilted cards lock cleanly!
 */
function detectForeheadCardQuad(offCanvas, lmPx, imgW, imgH) {
  const lEye = lmPx[263];
  const rEye = lmPx[33];
  const browL = lmPx[334];
  const browR = lmPx[105];
  const midX = 0.5 * (lEye[0] + rEye[0]);
  const browY = Math.min(browL[1], browR[1]);
  const eyeSpan = Math.max(Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]), 40);

  // Eye-line roll angle (safe against mirrored cameras by sorting left/right in pixel X)
  const leftEyePx = lEye[0] < rEye[0] ? lEye : rEye;
  const rightEyePx = lEye[0] < rEye[0] ? rEye : lEye;
  const eyeRollRad = Math.max(-0.25, Math.min(0.25, Math.atan2(rightEyePx[1] - leftEyePx[1], rightEyePx[0] - leftEyePx[0])));

  // Expected card width on forehead: ~85.6 mm vs outer eye span ~90 mm => ~0.96 * eyeSpan
  const estW = Math.max(55, Math.min(imgW * 0.45, eyeSpan * 0.96));
  const estH = estW / CARD_ASPECT;
  const defCx = midX;
  const defCy = Math.max(estH * 0.55 + 8, browY - estH * 0.54);

  const fallback = [
    [defCx - estW * 0.5, defCy - estH * 0.5],
    [defCx + estW * 0.5, defCy - estH * 0.5],
    [defCx + estW * 0.5, defCy + estH * 0.5],
    [defCx - estW * 0.5, defCy + estH * 0.5],
  ];

  const x0 = Math.max(4, Math.floor(defCx - estW * 0.90));
  const y0 = Math.max(4, Math.floor(defCy - estH * 0.90));
  const x1 = Math.min(imgW - 4, Math.ceil(defCx + estW * 0.90));
  const y1 = Math.min(Math.floor(browY + estH * 0.30), Math.ceil(defCy + estH * 0.90));
  const rw = x1 - x0;
  const rh = y1 - y0;
  if (rw < 48 || rh < 34) return { quad: fallback, autoDetected: false };

  try {
    const ctx = offCanvas.getContext("2d", { willReadFrequently: true });
    const rgba = ctx.getImageData(x0, y0, rw, rh).data;
    const nPix = rw * rh;

    // 1. Soft-saturated RGB directional edge maps in [0, 1]
    const gx = new Float32Array(nPix);
    const gy = new Float32Array(nPix);
    const invSqrt3 = 1.0 / Math.sqrt(3.0);
    for (let y = 1; y < rh - 1; y++) {
      const row = y * rw;
      for (let x = 1; x < rw - 1; x++) {
        const idx = row + x;
        const pL = (idx - 1) * 4;
        const pR = (idx + 1) * 4;
        const drx = rgba[pR] - rgba[pL];
        const dgx = rgba[pR + 1] - rgba[pL + 1];
        const dbx = rgba[pR + 2] - rgba[pL + 2];
        const mx = 0.5 * Math.sqrt(drx * drx + dgx * dgx + dbx * dbx) * invSqrt3;
        const exVal = mx > 3.5 ? mx - 3.5 : 0.0;
        gx[idx] = exVal / (exVal + 12.0);

        const pU = (idx - rw) * 4;
        const pD = (idx + rw) * 4;
        const dry = rgba[pD] - rgba[pU];
        const dgy = rgba[pD + 1] - rgba[pU + 1];
        const dby = rgba[pD + 2] - rgba[pU + 2];
        const my = 0.5 * Math.sqrt(dry * dry + dgy * dgy + dby * dby) * invSqrt3;
        const eyVal = my > 3.5 ? my - 3.5 : 0.0;
        gy[idx] = eyVal / (eyVal + 12.0);
      }
    }

    // 5-px perpendicular tolerance blur so cards rolled up to ~10 deg still peak cleanly
    const gxS = new Float32Array(nPix);
    const gyS = new Float32Array(nPix);
    for (let y = 0; y < rh; y++) {
      const row = y * rw;
      for (let x = 2; x < rw - 2; x++) {
        const idx = row + x;
        gxS[idx] = 0.10 * gx[idx - 2] + 0.22 * gx[idx - 1] + 0.36 * gx[idx] + 0.22 * gx[idx + 1] + 0.10 * gx[idx + 2];
      }
    }
    for (let y = 2; y < rh - 2; y++) {
      const row = y * rw;
      for (let x = 0; x < rw; x++) {
        const idx = row + x;
        gyS[idx] = 0.10 * gy[idx - 2 * rw] + 0.22 * gy[idx - rw] + 0.36 * gy[idx] + 0.22 * gy[idx + rw] + 0.10 * gy[idx + 2 * rw];
      }
    }

    // 2. O(1) Integral images: colSum[(y+1)*rw + x] along columns of gxS, rowSum[y*(rw+1) + x+1] along rows of gyS
    const colSum = new Float32Array((rh + 1) * rw);
    for (let y = 0; y < rh; y++) {
      const srcRow = y * rw;
      const prevRow = y * rw;
      const dstRow = (y + 1) * rw;
      for (let x = 0; x < rw; x++) {
        colSum[dstRow + x] = colSum[prevRow + x] + gxS[srcRow + x];
      }
    }
    const rw1 = rw + 1;
    const rowSum = new Float32Array(rh * rw1);
    for (let y = 0; y < rh; y++) {
      const srcRow = y * rw;
      const dstRow = y * rw1;
      let acc = 0.0;
      for (let x = 0; x < rw; x++) {
        acc += gyS[srcRow + x];
        rowSum[dstRow + x + 1] = acc;
      }
    }

    // 3. Stage 1: Fast integral-image coarse search across realistic adult forehead card width [0.85..1.18]*estW
    const midRx = defCx - x0;
    const midRy = defCy - y0;
    const topCands = [];
    const cwMin = Math.max(48, Math.round(estW * 0.85));
    const cwMax = Math.min(rw - 8, Math.round(estW * 1.18));
    for (let cw = cwMin; cw <= cwMax; cw += 4) {
      const ch = Math.round(cw / CARD_ASPECT);
      if (ch < 30 || ch >= rh - 8) continue;
      const padX = Math.max(2, Math.round(cw * 0.15));
      const padY = Math.max(2, Math.round(ch * 0.15));
      const spanX = Math.max(cw - 2 * padX, 1);
      const spanY = Math.max(ch - 2 * padY, 1);
      const extY = Math.max(4, Math.round(ch * 0.12));
      const sizePen = 0.16 * Math.abs(cw - estW) / Math.max(estW, 1.0);

      for (let lx = 3; lx + cw < rw - 3; lx += 4) {
        const rx = lx + cw;
        const cxPen = Math.abs(0.5 * (lx + rx) - midRx) / Math.max(estW, 1.0);
        if (cxPen > 0.42) continue;
        for (let ty = 3; ty + ch < rh - 3; ty += 4) {
          const by = ty + ch;
          const cyPen = Math.abs(0.5 * (ty + by) - midRy) / Math.max(estH, 1.0);
          if (cyPen > 0.55) continue;

          const yLo = ty + padY;
          const yHi = by - padY;
          const eL = (colSum[yHi * rw + lx] - colSum[yLo * rw + lx]) / spanY;
          const eR = (colSum[yHi * rw + rx] - colSum[yLo * rw + rx]) / spanY;
          const xLo = lx + padX;
          const xHi = rx - padX;
          const eT = (rowSum[ty * rw1 + xHi] - rowSum[ty * rw1 + xLo]) / spanX;
          const eB = (rowSum[by * rw1 + xHi] - rowSum[by * rw1 + xLo]) / spanX;

          // Sort 4 side strengths (fast 4-element sort network)
          let s0 = eL, s1 = eR, s2 = eT, s3 = eB, tmp;
          if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
          if (s2 > s3) { tmp = s2; s2 = s3; s3 = tmp; }
          if (s0 > s2) { tmp = s0; s0 = s2; s2 = tmp; }
          if (s1 > s3) { tmp = s1; s1 = s3; s3 = tmp; }
          if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }

          // Vertical continuation penalty past top/bottom corners (blocks internal magstripes!)
          let cont = 0.0;
          if (ty - extY >= 1) {
            const av = 0.5 * (
              (colSum[(ty - 1) * rw + lx] - colSum[(ty - extY) * rw + lx]) +
              (colSum[(ty - 1) * rw + rx] - colSum[(ty - extY) * rw + rx])
            ) / Math.max(extY - 1, 1);
            if (av > 0.12) cont += av - 0.12;
          }
          if (by + extY < rh) {
            const bv = 0.5 * (
              (colSum[(by + extY) * rw + lx] - colSum[(by + 1) * rw + lx]) +
              (colSum[(by + extY) * rw + rx] - colSum[(by + 1) * rw + rx])
            ) / Math.max(extY - 1, 1);
            if (bv > 0.12) cont += bv - 0.12;
          }

          const sc = (0.42 * s1 + 0.34 * s2 + 0.16 * s3 + 0.08 * s0 - 0.25 * cont) *
            (1.0 - 0.14 * cxPen - 0.08 * cyPen - sizePen);
          if (topCands.length < 10 || sc > topCands[topCands.length - 1].sc) {
            topCands.push({ sc, cx: 0.5 * (lx + rx), cy: 0.5 * (ty + by), cw });
            topCands.sort((a, b) => b.sc - a.sc);
            if (topCands.length > 10) topCands.pop();
          }
        }
      }
    }

    // 4. Stage 2: Oriented fine search (roll -10..+10 deg around eye line + local dx/dy/dw)
    const sampleSide = (ax, ay, bx, by, emap) => {
      let acc = 0.0;
      const n = 9;
      for (let k = 0; k < n; k++) {
        const t = 0.15 + (k / (n - 1)) * 0.70;
        const ix = Math.round(ax + t * (bx - ax));
        const iy = Math.round(ay + t * (by - ay));
        acc += emap[iy * rw + ix];
      }
      return acc / n;
    };

    const seeds = topCands.slice(0, 5).map((c) => [c.cx, c.cy, c.cw]);
    seeds.push([midRx, midRy, estW]);

    const rollDegs = [-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0];
    const dws = [-6, 0, 6];
    const dys = [-10, -5, 0, 5, 10];
    const dxs = [-6, 0, 6];

    let bestSc = -1.0;
    let bestQuad = null;
    for (let si = 0; si < seeds.length; si++) {
      const [scx, scy, scw] = seeds[si];
      for (let ri = 0; ri < rollDegs.length; ri++) {
        const rDeg = rollDegs[ri];
        const rr = eyeRollRad + (rDeg * Math.PI) / 180.0;
        const c = Math.cos(rr);
        const s = Math.sin(rr);
        for (let wi = 0; wi < dws.length; wi++) {
          const cw = Math.max(estW * 0.84, Math.min(estW * 1.18, scw + dws[wi]));
          const ch = cw / CARD_ASPECT;
          const hw = 0.5 * cw;
          const hh = 0.5 * ch;
          const sizePen = 0.14 * Math.abs(cw - estW) / Math.max(estW, 1.0);
          const extY = Math.max(4.0, ch * 0.12);
          const extX = Math.max(4.0, cw * 0.10);

          for (let yi = 0; yi < dys.length; yi++) {
            const cyR = scy + dys[yi];
            const cyPen = Math.abs(cyR - midRy) / Math.max(estH, 1.0);
            for (let xi = 0; xi < dxs.length; xi++) {
              const cxR = scx + dxs[xi];
              const cxPen = Math.abs(cxR - midRx) / Math.max(estW, 1.0);

              const p0x = cxR - c * hw + s * hh;
              const p0y = cyR - s * hw - c * hh;
              const p1x = cxR + c * hw + s * hh;
              const p1y = cyR + s * hw - c * hh;
              const p2x = cxR + c * hw - s * hh;
              const p2y = cyR + s * hw + c * hh;
              const p3x = cxR - c * hw - s * hh;
              const p3y = cyR - s * hw + c * hh;

              if (
                p0x < 2 || p0x >= rw - 2 || p0y < 2 || p0y >= rh - 2 ||
                p1x < 2 || p1x >= rw - 2 || p1y < 2 || p1y >= rh - 2 ||
                p2x < 2 || p2x >= rw - 2 || p2y < 2 || p2y >= rh - 2 ||
                p3x < 2 || p3x >= rw - 2 || p3y < 2 || p3y >= rh - 2
              ) {
                continue;
              }

              const eT = sampleSide(p0x, p0y, p1x, p1y, gyS);
              const eR = sampleSide(p1x, p1y, p2x, p2y, gxS);
              const eB = sampleSide(p2x, p2y, p3x, p3y, gyS);
              const eL = sampleSide(p3x, p3y, p0x, p0y, gxS);

              let s0 = eL, s1 = eR, s2 = eT, s3 = eB, tmp;
              if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
              if (s2 > s3) { tmp = s2; s2 = s3; s3 = tmp; }
              if (s0 > s2) { tmp = s0; s0 = s2; s2 = tmp; }
              if (s1 > s3) { tmp = s1; s1 = s3; s3 = tmp; }
              if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }

              let edgeSc = 0.42 * s1 + 0.34 * s2 + 0.16 * s3 + 0.08 * s0;

              // Corner-termination continuation check along all 4 sides
              let cont = 0.0;
              for (const sgnY of [-1, 1]) {
                const yyE = sgnY * (hh + extY);
                for (const xxE of [-hw, hw]) {
                  const px = Math.round(cxR + c * xxE - s * yyE);
                  const py = Math.round(cyR + s * xxE + c * yyE);
                  if (px >= 1 && px < rw - 1 && py >= 1 && py < rh - 1) {
                    const g = gxS[py * rw + px];
                    if (g > 0.12) cont += g - 0.12;
                  }
                }
              }
              for (const sgnX of [-1, 1]) {
                const xxE = sgnX * (hw + extX);
                for (const yyE of [-hh, hh]) {
                  const px = Math.round(cxR + c * xxE - s * yyE);
                  const py = Math.round(cyR + s * xxE + c * yyE);
                  if (px >= 1 && px < rw - 1 && py >= 1 && py < rh - 1) {
                    const g = gyS[py * rw + px];
                    if (g > 0.12) cont += g - 0.12;
                  }
                }
              }
              edgeSc -= 0.16 * cont;

              const tot = edgeSc * (1.0 - 0.12 * cxPen - 0.08 * cyPen - sizePen - 0.004 * Math.abs(rDeg));
              if (tot > bestSc) {
                bestSc = tot;
                bestQuad = [
                  [x0 + p0x, y0 + p0y],
                  [x0 + p1x, y0 + p1y],
                  [x0 + p2x, y0 + p2y],
                  [x0 + p3x, y0 + p3y],
                ];
              }
            }
          }
        }
      }
    }

    if (bestQuad && bestSc > 0.16) {
      return { quad: bestQuad, autoDetected: true, score: bestSc };
    }
  } catch (_) {}

  return { quad: fallback, autoDetected: false, score: 0.0 };
}

/** Extract front-facing profile silhouette contour (28 points) from SelfieSegmenter mask on a yawed frame. */
function extractProfileSilhouette(segmenter, offCanvas, lmPx, imgW, imgH, yawDeg) {
  if (!segmenter || Math.abs(yawDeg) < 34) return null;
  try {
    const res = segmenter.segment(offCanvas);
    const masks = res?.confidenceMasks;
    if (!masks || !masks.length) return null;
    const mask = masks[0];
    const mw = mask.width;
    const mh = mask.height;
    const buf = mask.getAsFloat32Array();
    if (!buf || buf.length < mw * mh) return null;

    // Restrict silhouette strictly to the rigid upper/mid-face (forehead -> brow -> nose bridge -> upper cheek)
    // Stopping near the base of the nose (lm 2) excludes mouth, jaw, beard, chin shadow & collars!
    const nose = lmPx[4];
    const noseBot = lmPx[2];
    const fh = lmPx[10];
    const faceMidX = 0.5 * (lmPx[33][0] + lmPx[263][0]);
    const noseRight = nose[0] > faceMidX;

    const sx = mw / imgW;
    const sy = mh / imgH;
    const upperSpanY = Math.max(Math.abs(noseBot[1] - fh[1]), 45);
    const yTopPx = Math.max(4, fh[1] - 0.14 * upperSpanY);
    const yBotPx = Math.min(imgH - 4, noseBot[1] + 0.08 * upperSpanY);
    const xSearchMin = Math.max(2, Math.floor((Math.min(faceMidX, nose[0]) - 0.95 * upperSpanY) * sx));
    const xSearchMax = Math.min(mw - 3, Math.ceil((Math.max(faceMidX, nose[0]) + 0.95 * upperSpanY) * sx));

    const nBins = 22;
    const contour = [];
    for (let b = 0; b < nBins; b++) {
      const yPx = yTopPx + ((b + 0.5) / nBins) * (yBotPx - yTopPx);
      const my = Math.max(0, Math.min(mh - 1, Math.round(yPx * sy)));
      const rowOff = my * mw;
      let edgeX = -1;
      if (noseRight) {
        // Scan from right to left to find the outermost foreground pixel on the nose/brow profile
        for (let mx = xSearchMax; mx >= xSearchMin; mx--) {
          if (buf[rowOff + mx] >= 0.55) {
            edgeX = mx;
            break;
          }
        }
      } else {
        for (let mx = xSearchMin; mx <= xSearchMax; mx++) {
          if (buf[rowOff + mx] >= 0.55) {
            edgeX = mx;
            break;
          }
        }
      }
      if (edgeX >= 0) {
        const uPx = (edgeX + 0.5) / sx;
        // Sanity check: contour point must sit reasonably near the upper-face profile
        if (Math.abs(uPx - nose[0]) < 0.90 * upperSpanY) {
          contour.push([Number(uPx.toFixed(1)), Number(yPx.toFixed(1))]);
        }
      }
    }
    mask.close?.();
    res.close?.();
    return contour.length >= 10 ? contour : null;
  } catch (err) {
    console.warn("[WebcamScanner] Silhouette extraction skipped:", err);
    return null;
  }
}

/** Main WebcamScannerModal controller */
export class WebcamFaceScanner {
  constructor(api, { onComplete, onClose } = {}) {
    this.api = api;
    this.onComplete = onComplete;
    this.onClose = onClose;

    this.modal = document.getElementById("webcamScannerModal");
    this.video = document.getElementById("wcVideo");
    this.canvas = document.getElementById("wcCanvas");
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;
    this.offCanvas = document.createElement("canvas");
    this.offCtx = this.offCanvas.getContext("2d", { willReadFrequently: true });
    this.thumbCanvas = document.createElement("canvas");
    this.thumbCanvas.width = 320;
    this.thumbCanvas.height = 180;
    this.thumbCtx = this.thumbCanvas.getContext("2d");

    this.stream = null;
    this.landmarker = null;
    this.segmenter = null;
    this.rafId = 0;
    this.lastVideoTime = -1;
    this.imgW = 1280;
    this.imgH = 720;
    this.deviceLabel = "";
    this.selectedDeviceId = "";

    // Wizard state: "loading" | "card_live" | "card_adjust" | "poses" | "solving"
    this.phase = "loading";
    this.latestLmPx = null;
    this.latestPose = null;
    this.latestBlend = null;
    this.lmHistory = []; // rolling 6-frame history for jitter-averaging & motion velocity

    // Card calibration data
    this.cardFrozenImage = null;
    this.cardCorners = null; // [[u,v] x 4] in RAW (unmirrored) image coords
    this.cardCornersBeforeSnap = null;
    this.cardLmPx = null;
    this._capturingCard = false;
    this._frameSeq = 0;
    this.extraCardQuads = [];
    this.dragCornerIdx = -1;
    this.skipCardMode = false;
    this.blurCardInterior = true; // Default ON: obscures printed digits/photos/barcodes while keeping edges crisp
    this.previousFits = []; // Compact ~400-byte anonymous prior fits for multi-scan averaging
    this.latestResult = null; // Latest solved { scan_job_id, report } waiting for user accept or add-another in review phase

    // Multi-pose captures keyed by target id
    this.capturedViews = new Map();
    this.poseHoldCounters = new Map();

    this._bindUI();
    this._bindPrivacyGuards();
  }

  _bindPrivacyGuards() {
    // Auto-kill camera tracks immediately if the user switches tabs, minimizes, or leaves the page!
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && this.stream) {
        this.close("Camera paused automatically because you switched tabs.");
      }
    });
    const hardCleanup = () => {
      this._stopCamera();
      this._wipeCanvasBuffers();
    };
    window.addEventListener("pagehide", hardCleanup);
    window.addEventListener("beforeunload", hardCleanup);
  }

  _wipeCanvasBuffers() {
    this.cardFrozenImage = null;
    for (const c of [this.canvas, this.offCanvas, this.thumbCanvas]) {
      if (!c) continue;
      try {
        const ctx = c.getContext("2d");
        if (ctx) ctx.clearRect(0, 0, c.width, c.height);
      } catch (_) {}
    }
  }

  _el(id) {
    return document.getElementById(id);
  }

  _bindUI() {
    if (!this.modal) return;
    this._el("btnWcClose")?.addEventListener("click", () => this.close());
    this._el("wcCameraSelect")?.addEventListener("change", (e) => {
      this.selectedDeviceId = e.target.value || "";
      this._startCamera(this.selectedDeviceId);
    });
    this._el("wcModelToggle")?.addEventListener("change", () => {
      this._syncModelToggleUI();
      // Never mix GNM v4 and FLAME 2023 PCA vectors across multi-scan averages
      const curKey = this._selectedBasisModel();
      if (this.previousFits.some((f) => f?.basis_key && f.basis_key !== curKey)) {
        this.previousFits = [];
      }
    });
    this._syncModelToggleUI();

    this._el("btnWcCaptureCard")?.addEventListener("click", () => this._captureCardFrame());
    document.addEventListener("keydown", (ev) => {
      if (ev.code !== "Space") return;
      if (!this.modal?.classList.contains("show") || this.phase !== "card_live" || this._capturingCard) return;
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (this.latestLmPx) {
        ev.preventDefault();
        this._captureCardFrame();
      }
    });
    this._el("btnWcSkipCard")?.addEventListener("click", () => this._skipCardAndStartPoses());
    this._el("btnWcCardRetake")?.addEventListener("click", () => {
      this.cardFrozenImage = null;
      this.cardCorners = null;
      this.cardCornersBeforeSnap = null;
      this._el("btnWcUndoSnap")?.classList.add("hidden");
      this._setPhase("card_live");
    });
    this._el("btnWcSnapEdges")?.addEventListener("click", () => this._snapCardEdgesNow());
    this._el("btnWcToggleCardBlur")?.addEventListener("click", () => {
      this.blurCardInterior = !this.blurCardInterior;
      this._syncCardBlurButton();
      this._drawFrozenCardAdjust();
    });
    this._el("btnWcUndoSnap")?.addEventListener("click", () => {
      if (!this.cardCornersBeforeSnap) return;
      this.cardCorners = this.cardCornersBeforeSnap.map((p) => [p[0], p[1]]);
      this.cardCornersBeforeSnap = null;
      this._el("btnWcUndoSnap")?.classList.add("hidden");
      this._setStatus("Reverted edge snap - drag any corner with the 3× loupe to fine-tune.");
      this._drawFrozenCardAdjust();
    });
    this._el("btnWcCardConfirm")?.addEventListener("click", () => this._confirmCardAndStartPoses());
    this._el("btnWcRestartPoses")?.addEventListener("click", () => {
      this.capturedViews.clear();
      this.poseHoldCounters.clear();
      this._renderPoseChips();
    });
    this._el("btnWcFinishSolve")?.addEventListener("click", () => this._finishAndReconstruct());
    this._el("btnWcReviewAddMore")?.addEventListener("click", () => this._startAnotherScanInModal());
    this._el("btnWcReviewReset")?.addEventListener("click", () => {
      this.previousFits = [];
      this.latestResult = null;
      this._startAnotherScanInModal();
    });
    this._el("btnWcReviewAccept")?.addEventListener("click", () => this._acceptReviewAndClose());

    // Pointer handlers for dragging the 4 card corners on frozen card_adjust canvas
    const getRawCanvasPt = (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const dispX = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * this.imgW;
      const dispY = ((ev.clientY - rect.top) / Math.max(rect.height, 1)) * this.imgH;
      // Display is horizontally mirrored -> convert back to raw camera pixel X!
      return [this.imgW - dispX, dispY];
    };

    this.canvas?.addEventListener("pointerdown", (ev) => {
      if (this.phase !== "card_adjust" || !this.cardCorners) return;
      const [rx, ry] = getRawCanvasPt(ev);
      let best = -1;
      const hitFrac = IS_IOS_OR_MOBILE ? 0.085 : 0.055;
      let bestD = Math.max(Math.min(this.imgW, this.imgH) * hitFrac, 38);
      this.cardCorners.forEach((pt, idx) => {
        const d = Math.hypot(pt[0] - rx, pt[1] - ry);
        if (d < bestD) {
          bestD = d;
          best = idx;
        }
      });
      if (best >= 0) {
        this.dragCornerIdx = best;
        this.canvas.setPointerCapture?.(ev.pointerId);
        ev.preventDefault();
      }
    });

    this.canvas?.addEventListener("pointermove", (ev) => {
      if (this.phase !== "card_adjust" || this.dragCornerIdx < 0 || !this.cardCorners) return;
      const [rx, ry] = getRawCanvasPt(ev);
      this.cardCorners[this.dragCornerIdx] = [
        Math.max(4, Math.min(this.imgW - 4, rx)),
        Math.max(4, Math.min(this.imgH - 4, ry)),
      ];
      this._drawFrozenCardAdjust();
      ev.preventDefault();
    });

    const stopDrag = () => {
      if (this.dragCornerIdx >= 0) {
        this.dragCornerIdx = -1;
        this._drawFrozenCardAdjust();
      }
    };
    this.canvas?.addEventListener("pointerup", stopDrag);
    this.canvas?.addEventListener("pointercancel", stopDrag);
  }

  async open(previousFits = []) {
    if (!this.modal) return;
    // Clickjacking / cross-origin iframe protection (GitHub Pages cannot emit X-Frame-Options headers)
    if (window.self !== window.top) {
      alert("For your security, webcam scanning is disabled inside embedded iframes. Open this page directly in its own browser tab.");
      return;
    }
    this.previousFits = Array.isArray(previousFits) ? previousFits.slice() : [];
    this.latestResult = null;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert("Your browser does not support webcam capture (`navigator.mediaDevices.getUserMedia`). Make sure you are on HTTPS or localhost.");
      return;
    }

    this.modal.classList.remove("hidden");
    this.modal.classList.add("show");
    this.capturedViews.clear();
    this.poseHoldCounters.clear();
    this.lmHistory = [];
    this.cardFrozenImage = null;
    this.cardCorners = null;
    this.cardCornersBeforeSnap = null;
    this.cardLmPx = null;
    this._capturingCard = false;
    this.extraCardQuads = [];
    this.skipCardMode = false;
    this._setPhase("loading");
    this._setStatus("Requesting camera permission & loading local AI vision...");

    try {
      // Kick off MediaPipe WASM + self-hosted model load in parallel while starting camera immediately
      const mpPromise = loadMediaPipe(this.api, (msg) => this._setStatus(msg));
      await this._startCamera(this.selectedDeviceId);
      await this._populateCameras();
      // Start drawing live mirrored video immediately so the user sees their camera while AI loads!
      this._startLoop();
      this._setStatus("Camera active! Finishing local MediaPipe face tracker setup...");

      const mpRes = await mpPromise;
      // Guard against modal being closed while MediaPipe was still loading
      if (!this.modal.classList.contains("show")) return;
      this.landmarker = mpRes.landmarker;
      this.segmenter = mpRes.segmenter;
      this._setPhase("card_live");
    } catch (err) {
      this._stopCamera();
      this._setStatus(`Error: ${err.message || err}`);
      console.error("[WebcamScanner] open failed:", err);
    }
  }

  close(reason = null) {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    this._stopCamera();
    this._wipeCanvasBuffers();
    this._capturingCard = false;
    this.capturedViews.clear();
    this.lmHistory = [];
    if (IS_IOS_OR_MOBILE) {
      this.landmarker = null;
      this.segmenter = null;
      releaseMediaPipeMemory();
    }
    if (this.modal) {
      this.modal.classList.remove("show");
      this.modal.classList.add("hidden");
    }
    if (this.onClose) this.onClose(reason);
  }

  _stopCamera() {
    if (this.stream) {
      for (const t of this.stream.getTracks()) {
        try { t.stop(); } catch (_) {}
      }
      this.stream = null;
    }
    if (this.video) this.video.srcObject = null;
  }

  async _startCamera(deviceId) {
    if (window.self !== window.top) {
      throw new Error("Webcam scanning is disabled inside embedded frames.");
    }
    const hadStream = !!this.stream;
    this._stopCamera();
    if (IS_IOS_OR_MOBILE && hadStream) {
      // Give iOS AVFoundation a brief moment to release the hardware camera lock before reopening
      await new Promise((r) => setTimeout(r, 220));
    }
    // Cap resolution on mobile so high-MP phone cameras don't bloat canvas/WASM RAM!
    const makeConstraints = (useDeviceId) => {
      const vc = IS_IOS_OR_MOBILE
        ? { width: { ideal: 960, max: 1280 }, height: { ideal: 720, max: 1280 }, frameRate: { ideal: 24, max: 30 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
      if (useDeviceId) {
        vc.deviceId = { exact: useDeviceId };
      } else {
        vc.facingMode = "user";
      }
      return { video: vc, audio: false };
    };
    try {
      this.stream = await navigator.mediaDevices.getUserMedia(makeConstraints(deviceId));
    } catch (firstErr) {
      if (deviceId) {
        // Stale deviceId after stop/restart on iOS Safari -> retry cleanly with front-facing camera
        this.selectedDeviceId = "";
        await new Promise((r) => setTimeout(r, 200));
        this.stream = await navigator.mediaDevices.getUserMedia(makeConstraints(""));
      } else if (IS_IOS_OR_MOBILE) {
        await new Promise((r) => setTimeout(r, 350));
        this.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      } else {
        throw firstErr;
      }
    }
    const track = this.stream.getVideoTracks()[0];
    this.deviceLabel = track?.label || "";
    this.video.srcObject = this.stream;
    await this.video.play();

    this.imgW = this.video.videoWidth || 1280;
    this.imgH = this.video.videoHeight || 720;
    this.canvas.width = this.imgW;
    this.canvas.height = this.imgH;
    this.canvas.style.aspectRatio = `${this.imgW} / ${this.imgH}`;
    this.offCanvas.width = this.imgW;
    this.offCanvas.height = this.imgH;

    const infoEl = this._el("wcCameraInfo");
    if (infoEl) {
      infoEl.textContent = `${this.deviceLabel || "Webcam"} • ${this.imgW}×${this.imgH} • Auto-FOV`;
    }
  }

  async _populateCameras() {
    const sel = this._el("wcCameraSelect");
    if (!sel || !navigator.mediaDevices?.enumerateDevices) return;
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter((d) => d.kind === "videoinput");
    sel.innerHTML = "";
    cams.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${idx + 1}`;
      if (this.deviceLabel && c.label === this.deviceLabel) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.classList.toggle("hidden", cams.length <= 1);
  }

  _selectedBasisModel() {
    const tog = this._el("wcModelToggle");
    return !tog || tog.checked ? "gnm" : "flame";
  }

  _syncModelToggleUI() {
    const isBeta = this._selectedBasisModel() === "gnm";
    const badge = this._el("wcModelBadge");
    if (badge) {
      badge.textContent = isBeta ? "Beta" : "Original";
      badge.classList.toggle("beta", isBeta);
      badge.classList.toggle("orig", !isBeta);
    }
    const attrib = this._el("wcModelAttribution");
    if (attrib) {
      attrib.innerHTML = isBeta
        ? 'Face shape prior powered by <a href="https://github.com/google/GNM" target="_blank" rel="noopener noreferrer">Google GNM v4</a> (<a href="https://google.github.io/GNM/" target="_blank" rel="noopener noreferrer">Generative aNthropometric Model</a> • <a href="https://www.apache.org/licenses/LICENSE-2.0" target="_blank" rel="noopener noreferrer">Apache-2.0</a>)'
        : 'Face shape prior powered by <a href="https://flame.is.tue.mpg.de/" target="_blank" rel="noopener noreferrer">FLAME 2023 Open</a> (Li et al., SIGGRAPH Asia 2017, MPI-IS • <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC-BY-4.0</a>)';
    }
  }

  _setStatus(msg) {
    const el = this._el("wcStatusBanner");
    if (el) el.textContent = msg;
  }

  _setPhase(phase) {
    this.phase = phase;
    const panels = {
      loading: "wcPanelLoading",
      card_live: "wcPanelCardLive",
      card_adjust: "wcPanelCardAdjust",
      poses: "wcPanelPoses",
      solving: "wcPanelSolving",
      review: "wcPanelReview",
    };
    Object.entries(panels).forEach(([k, id]) => {
      const el = this._el(id);
      if (el) el.classList.toggle("hidden", k !== phase);
    });
    // Hide the empty camera canvas stage cleanly during the post-solve review/averaging summary
    const stageWrap = this.modal?.querySelector(".wc-stage-wrap");
    if (stageWrap) stageWrap.classList.toggle("hidden", phase === "review");
    const modelTog = this._el("wcModelToggle");
    if (modelTog) modelTog.disabled = phase === "solving";

    document.querySelectorAll(".wc-step-pill").forEach((p) => {
      const s = p.dataset.wcStep;
      const isCard = phase === "card_live" || phase === "card_adjust";
      const isEnd = phase === "solving" || phase === "review";
      p.classList.toggle("active", (s === "card" && isCard) || (s === "poses" && phase === "poses") || (s === "solve" && isEnd));
      p.classList.toggle("done", (s === "card" && (phase === "poses" || isEnd)) || (s === "poses" && isEnd));
    });
    if (phase === "poses") this._renderPoseChips();
  }

  _renderReviewPanel(result) {
    const wc = result?.report?.webcam;
    if (!wc) return;
    const ms = wc.multi_scan;
    const nScans = this.previousFits.length;
    const isAvg = !!(ms && ms.count >= 2);

    const titleEl = this._el("wcReviewTitle");
    if (titleEl) {
      titleEl.textContent = isAvg
        ? `Averaged ${ms.inliers}/${ms.count} Webcam Scans`
        : `Scan #${Math.max(1, nScans)} Complete`;
    }
    const subEl = this._el("wcReviewSub");
    const modelTag = this._selectedBasisModel() === "flame" ? "FLAME" : "GNM v4";
    if (subEl) {
      subEl.textContent = isAvg
        ? `Camera stopped. ${ms.inliers} inlier scan(s) blended in ${modelTag} shape space (IPD spread ${ms.ipd_spread_mm} mm).`
        : "Camera stopped. Review your solved IPD below - you can add another scan to average or continue right away.";
    }
    const ipdLbl = this._el("wcReviewIpdLabel");
    if (ipdLbl) ipdLbl.textContent = isAvg ? "Averaged IPD" : "Solved IPD";
    const ipdVal = this._el("wcReviewIpdValue");
    if (ipdVal) ipdVal.textContent = `${Number(wc.solved_ipd_mm).toFixed(1)} mm`;

    const metricsEl = this._el("wcReviewMetrics");
    if (metricsEl) {
      const pills = [];
      if (wc.card_est_ipd_mm != null) {
        const diff = Math.abs(Number(wc.solved_ipd_mm) - Number(wc.card_est_ipd_mm));
        pills.push(`<span class="wc-metric-pill ${diff <= 2.5 ? "ok" : "warn"}">Card Est: ${wc.card_est_ipd_mm} mm</span>`);
      }
      if (wc.card_tilt_deg != null) {
        pills.push(`<span class="wc-metric-pill ${wc.card_tilt_deg <= 16 ? "ok" : "warn"}">Card Tilt: ${wc.card_tilt_deg}°</span>`);
      }
      if (wc.landmark_rms_px != null) {
        pills.push(`<span class="wc-metric-pill ${wc.landmark_rms_px <= 3.5 ? "ok" : "warn"}">Fit: ${wc.landmark_rms_px} px RMS</span>`);
      }
      if (wc.hfov_solved_deg != null) {
        pills.push(`<span class="wc-metric-pill">HFOV: ${wc.hfov_solved_deg}°</span>`);
      }
      pills.push(`<span class="wc-metric-pill ${wc.quality_grade === "good" ? "ok" : "warn"}">Quality: ${wc.quality_grade}</span>`);
      metricsEl.innerHTML = pills.join("");
    }

    const warnEl = this._el("wcReviewWarn");
    if (warnEl) {
      if (wc.warnings && wc.warnings.length) {
        warnEl.textContent = `⚠ ${wc.warnings.join(" • ")}`;
        warnEl.classList.remove("hidden");
      } else {
        warnEl.classList.add("hidden");
      }
    }

    const chipsEl = this._el("wcReviewChips");
    if (chipsEl) {
      const outliers = new Set(ms?.outlier_indices || []);
      let html = this.previousFits.map((f, i) => {
        const isOut = outliers.has(i);
        const cls = isOut ? "wc-avg-chip outlier" : "wc-avg-chip";
        const tag = isOut ? " (outlier excluded)" : "";
        return `<span class="${cls}">Scan #${i + 1}: ${Number(f.solved_ipd_mm).toFixed(1)} mm${tag}</span>`;
      }).join("");
      if (isAvg) {
        html += `<span class="wc-avg-chip avg">Avg: ${Number(ms.avg_ipd_mm).toFixed(1)} mm (Δ${Number(ms.ipd_spread_mm).toFixed(1)})</span>`;
      }
      chipsEl.innerHTML = html;
    }

    const addBtn = this._el("btnWcReviewAddMore");
    if (addBtn) {
      addBtn.textContent = `➕ Scan Again & Average (Scan #${nScans + 1})`;
    }
    const tipEl = this._el("wcReviewTip");
    if (tipEl) {
      if (nScans === 1) {
        tipEl.innerHTML = "💡 <b>Tip:</b> Taking <b>2–3 scans</b> averages out small card-alignment &amp; framing jitter (and automatically excludes any outlier scan at 3+).";
      } else if (nScans === 2) {
        tipEl.innerHTML = "💡 <b>2 scans averaged!</b> Taking a <b>3rd scan</b> enables automatic outlier rejection if one of your card captures was slightly off.";
      } else {
        tipEl.innerHTML = `✅ <b>${nScans} scans averaged</b> with automatic outlier rejection - add more if you like, or click <b>Use This Face Scan</b> to inspect in 3D.`;
      }
    }
  }

  async _startAnotherScanInModal() {
    this.skipCardMode = false;
    this.cardFrozenImage = null;
    this.cardCorners = null;
    this.cardCornersBeforeSnap = null;
    this.cardLmPx = null;
    this.extraCardQuads = [];
    this.capturedViews.clear();
    this.poseHoldCounters.clear();
    this.lmHistory = [];
    this._el("btnWcUndoSnap")?.classList.add("hidden");
    this._setPhase("loading");
    this._setStatus(`Restarting camera for Scan #${this.previousFits.length + 1}...`);
    try {
      await this._startCamera(this.selectedDeviceId);
      await this._populateCameras();
      if (!this.landmarker) {
        this._setStatus("Reloading local AI vision...");
        const mp = await loadMediaPipe(this.api, (m) => this._setStatus(m));
        this.landmarker = mp.landmarker;
        this.segmenter = mp.segmenter;
      }
      this._setPhase("card_live");
      this._setStatus(`Scan #${this.previousFits.length + 1}: Press card flat against forehead and click Capture Forehead Card.`);
      this._startLoop();
    } catch (err) {
      console.error("[WebcamScanner] restart failed:", err);
      alert(`Could not restart webcam: ${err.message || err}`);
      if (this.latestResult) {
        this._setPhase("review");
      } else {
        this.close();
      }
    }
  }

  async _acceptReviewAndClose() {
    const res = this.latestResult;
    if (!res) {
      this.close();
      return;
    }
    const allFits = this.previousFits.slice();
    this.latestResult = null;
    this.modal.classList.remove("show");
    this.modal.classList.add("hidden");
    if (this.onComplete) await this.onComplete({ ...res, all_fits: allFits });
  }

  _startLoop() {
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (!this.video || this.video.readyState < 2) return;
      if (this.phase === "card_adjust" || this.phase === "solving") return;

      const t = this.video.currentTime;
      if (t === this.lastVideoTime) return;
      this.lastVideoTime = t;

      // Draw raw (unmirrored) video into offscreen canvas for MediaPipe & card detection
      this.offCtx.drawImage(this.video, 0, 0, this.imgW, this.imgH);

      let lmPx = null;
      let pose = null;
      let blend = null;
      if (this.landmarker) {
        try {
          const res = this.landmarker.detectForVideo(this.video, performance.now());
          if (res?.faceLandmarks?.length) {
            const lmNorm = res.faceLandmarks[0];
            lmPx = lmNorm.map((p) => [p.x * this.imgW, p.y * this.imgH]);
            const mat = res.facialTransformationMatrixes?.[0]?.data;
            pose = poseAnglesFromMatrix(mat, lmNorm) || poseAnglesFromLandmarks(lmNorm);
            blend = {};
            const cats = res.faceBlendshapes?.[0]?.categories || [];
            for (const c of cats) blend[c.categoryName] = c.score;
          }
        } catch (_) {}
      }

      this.latestLmPx = lmPx;
      this.latestPose = pose;
      this.latestBlend = blend;
      this._frameSeq++;

      if (lmPx) {
        this.lmHistory.push(lmPx);
        if (this.lmHistory.length > 6) this.lmHistory.shift();
      } else {
        this.lmHistory = [];
      }

      // Check pose capture BEFORE rendering so the newly captured segment flashes bright green immediately!
      let completedAllNow = false;
      if (this.phase === "poses" && lmPx && pose) {
        completedAllNow = this._checkPoseAutoCapture(lmPx, pose, blend);
      }

      this._renderLiveOverlay(lmPx, pose, blend);

      if (completedAllNow) {
        // Hold the 100% green completed ring visible briefly (~350 ms) so the user gets crisp confirmation!
        if (this.rafId) {
          cancelAnimationFrame(this.rafId);
          this.rafId = 0;
        }
        setTimeout(() => {
          if (this.phase === "poses") this._finishAndReconstruct();
        }, 350);
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _motionVelocityPx() {
    if (this.lmHistory.length < 3) return 99.0;
    const a = this.lmHistory[this.lmHistory.length - 1];
    const b = this.lmHistory[this.lmHistory.length - 2];
    let sum = 0;
    // Exclude forehead landmark 10 (occluded when holding a calibration card!)
    const sampleIds = [4, 33, 133, 263, 362, 152];
    for (const id of sampleIds) {
      sum += Math.hypot(a[id][0] - b[id][0], a[id][1] - b[id][1]);
    }
    return sum / sampleIds.length;
  }

  _averagedLandmarks() {
    if (!this.lmHistory.length) return this.latestLmPx;
    const n = this.lmHistory.length;
    const L = this.lmHistory[0].length;
    const out = new Array(L);
    for (let i = 0; i < L; i++) {
      let sx = 0, sy = 0;
      for (let k = 0; k < n; k++) {
        sx += this.lmHistory[k][i][0];
        sy += this.lmHistory[k][i][1];
      }
      out[i] = [sx / n, sy / n];
    }
    return out;
  }

  _isCenteredInLens(lmPx) {
    const nose = lmPx[4];
    const rx = Math.abs(nose[0] / this.imgW - 0.5);
    const ry = Math.abs(nose[1] / this.imgH - 0.5);
    const lim = IS_IOS_OR_MOBILE ? 0.36 : 0.30;
    return rx <= lim && ry <= lim;
  }

  _isNeutralExpression(blend) {
    if (!blend) return true;
    const smile = Math.max(blend.mouthSmileLeft || 0, blend.mouthSmileRight || 0);
    const jaw = blend.jawOpen || 0;
    const browUp = blend.browInnerUp || 0;
    return smile < 0.38 && jaw < 0.25 && browUp < 0.48;
  }

  _drawMirroredBase() {
    const ctx = this.ctx;
    ctx.save();
    ctx.translate(this.imgW, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(this.offCanvas, 0, 0, this.imgW, this.imgH);
    ctx.restore();
  }

  _mx(rawX) {
    return this.imgW - rawX;
  }

  _renderLiveOverlay(lmPx, pose, blend) {
    const ctx = this.ctx;
    this._drawMirroredBase();

    const cx = this.imgW * 0.5;
    const cy = this.imgH * 0.5;
    const minDim = Math.min(this.imgW, this.imgH);
    const isCompact = IS_IOS_OR_MOBILE || window.innerWidth <= 720 || this.imgW < this.imgH;
    const dispW = this.canvas?.clientWidth || this.imgW;
    const cssScale = Math.max(0.25, Math.min(1.5, dispW / Math.max(this.imgW, 1)));

    // Compute guaranteed-visible compass ring geometry first so the inner framing oval always fits cleanly inside it
    const doneLW = Math.max(5, Math.min(11, Math.round(minDim * (isCompact ? 0.014 : 0.013))));
    const idleLW = Math.max(3, Math.round(doneLW * 0.52));
    const fontPx = Math.max(
      11,
      Math.min(Math.round(minDim * 0.036), Math.round((isCompact ? 10.5 : 12) / cssScale)),
    );
    ctx.save();
    ctx.font = `bold ${fontPx}px system-ui, -apple-system, sans-serif`;
    const maxLblW = ctx.measureText("✓ R 50°").width;
    const lblGap = doneLW * 0.5 + Math.max(5, fontPx * 0.38);
    const edgePad = Math.max(8, Math.round(minDim * 0.02));
    const maxR_x = cx - edgePad - lblGap - maxLblW;
    const maxR_y = cy - edgePad - lblGap - fontPx;
    const nomR = minDim * (isCompact ? 0.28 : 0.36);
    const R = Math.max(minDim * 0.18, Math.min(nomR, maxR_x, maxR_y));

    let rx = Math.min(this.imgW * (isCompact ? 0.26 : 0.32), this.imgH * 0.25);
    let ry = Math.min(this.imgH * (isCompact ? 0.31 : 0.35), this.imgW * 0.36);
    if (this.phase === "poses") {
      rx = Math.min(rx, R * 0.68);
      ry = Math.min(ry, R * 0.84);
    }

    // Centered oval framing guide (keeps face inside middle 50% of lens to kill radial distortion!)
    ctx.strokeStyle = lmPx && this._isCenteredInLens(lmPx) ? "rgba(0, 210, 175, 0.78)" : "rgba(255, 195, 65, 0.80)";
    ctx.lineWidth = isCompact ? 2.5 : 3;
    ctx.setLineDash([10, 7]);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.phase === "card_live") {
      // Forehead card placement hint box above brow
      if (lmPx) {
        const lEye = lmPx[263];
        const rEye = lmPx[33];
        const eyeSpan = Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]);
        const cw = eyeSpan * 0.96;
        const ch = cw / CARD_ASPECT;
        const fx = this._mx(0.5 * (lEye[0] + rEye[0]));
        const fy = Math.min(lmPx[105][1], lmPx[334][1]) - ch * 0.54;
        ctx.strokeStyle = "#00e5c0";
        ctx.lineWidth = 2.5;
        ctx.strokeRect(fx - cw * 0.5, fy - ch * 0.5, cw, ch);

        // Draw pupil dots for feedback
        const pIdx = lmPx.length >= 478 ? [468, 473] : [33, 263];
        ctx.fillStyle = "#00f0ff";
        for (const id of pIdx) {
          ctx.beginPath();
          ctx.arc(this._mx(lmPx[id][0]), lmPx[id][1], 4.5, 0, Math.PI * 2);
          ctx.fill();
        }

        const levelOk = pose && Math.abs(pose.yawDeg) < 11 && Math.abs(pose.pitchDeg) < 14;
        const centeredOk = this._isCenteredInLens(lmPx);
        const btn = this._el("btnWcCaptureCard");

        if (!this._capturingCard) {
          if (btn) btn.disabled = !lmPx;
          if (!centeredOk) {
            this._setStatus("Center your face inside the dashed oval (~arm's length from camera).");
          } else if (!levelOk) {
            this._setStatus("Look straight ahead with the card pressed flat against your forehead.");
          } else {
            this._setStatus(
              IS_IOS_OR_MOBILE
                ? "Great alignment! Hold card flat and tap Capture Card (auto-picks sharpest frame)."
                : "Great alignment! Hold card flat and click Capture Card or press Space.",
            );
          }
        }
      } else if (!this._capturingCard) {
        const btn = this._el("btnWcCaptureCard");
        if (btn) btn.disabled = true;
        this._setStatus("Position your face inside the oval (glasses off, hair pulled back).");
      }
    }

    if (this.phase === "poses") {
      // Draw intuitive 8-segment outer compass ring (Up at 12:00, Down at 6:00, R turns on right, L turns on left)
      // sized strictly inside the safe drawable box so all 8 arcs & labels stay 100% visible on mobile & desktop!
      const segs = [
        { id: "pitch_up",   lbl: "UP",   ang: -Math.PI / 2 },
        { id: "yaw_R25",    lbl: "R 22°",ang: -Math.PI / 4 },
        { id: "yaw_R50",    lbl: "R 38°",ang: 0 },
        { id: "profile_R",  lbl: "R 50°",ang: Math.PI / 4 },
        { id: "pitch_down", lbl: "DOWN", ang: Math.PI / 2 },
        { id: "profile_L",  lbl: "L 50°",ang: (3 * Math.PI) / 4 },
        { id: "yaw_L50",    lbl: "L 38°",ang: Math.PI },
        { id: "yaw_L25",    lbl: "L 22°",ang: -(3 * Math.PI) / 4 },
      ];
      const span = (Math.PI * 2) / segs.length;
      const gap = 0.11;

      // Center oval turns solid green once "front" is captured
      if (this.capturedViews.has("front")) {
        ctx.strokeStyle = "#00e5a8";
        ctx.lineWidth = isCompact ? 3 : 4;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.font = `bold ${fontPx}px system-ui, -apple-system, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";

      for (const s of segs) {
        const a0 = s.ang - span * 0.5 + gap * 0.5;
        const a1 = s.ang + span * 0.5 - gap * 0.5;
        const done = this.capturedViews.has(s.id);
        const hold = !done ? (this.poseHoldCounters.get(s.id) || 0) : 0;
        ctx.beginPath();
        ctx.arc(cx, cy, R, a0, a1);
        ctx.lineWidth = done || hold > 0 ? doneLW : idleLW;
        ctx.strokeStyle = done ? "#00e5a8" : hold > 0 ? "#ffd166" : "rgba(180, 200, 220, 0.36)";
        ctx.stroke();

        // Uniformly spaced crisp label with dark halo right outside each arc (guaranteed inside canvas bounds)
        const txt = done ? `✓ ${s.lbl}` : s.lbl;
        const tw = ctx.measureText(txt).width;
        const cosA = Math.cos(s.ang);
        const sinA = Math.sin(s.ang);
        const halfProj = 0.5 * Math.abs(cosA) * tw + 0.5 * Math.abs(sinA) * fontPx;
        const rLbl = R + lblGap + halfProj;
        const lx = Math.max(tw * 0.5 + 4, Math.min(this.imgW - tw * 0.5 - 4, cx + cosA * rLbl));
        const ly = Math.max(fontPx * 0.6 + 4, Math.min(this.imgH - fontPx * 0.6 - 4, cy + sinA * rLbl));
        ctx.lineWidth = Math.max(2.5, fontPx * 0.22);
        ctx.strokeStyle = "rgba(6, 12, 19, 0.85)";
        ctx.strokeText(txt, lx, ly);
        ctx.fillStyle = done ? "#6ee7d2" : hold > 0 ? "#ffd166" : "rgba(225, 236, 248, 0.90)";
        ctx.fillText(txt, lx, ly);
      }

      if (lmPx) {
        // Subtle green landmark dots across brow, nose bridge, and cheeks
        ctx.fillStyle = "rgba(0, 229, 175, 0.72)";
        const showIds = [4, 6, 9, 10, 33, 133, 263, 362, 70, 105, 107, 300, 334, 336, 127, 356, 50, 280];
        for (const id of showIds) {
          ctx.beginPath();
          ctx.arc(this._mx(lmPx[id][0]), lmPx[id][1], 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      const nextTarget = POSE_TARGETS.find((t) => !this.capturedViews.has(t.id));
      if (!lmPx) {
        this._setStatus("Keep your face visible inside the ring.");
      } else if (!this._isNeutralExpression(blend)) {
        this._setStatus("Relax your face (neutral expression - no smiling or raising eyebrows).");
      } else if (nextTarget) {
        const yawStr = pose ? ` (Yaw ${pose.yawDeg.toFixed(0)}°, Pitch ${pose.pitchDeg.toFixed(0)}°)` : "";
        this._setStatus(`Next: ${nextTarget.label}${yawStr}`);
      } else {
        this._setStatus("All 9 poses captured! Reconstructing your 3D face...");
      }
    }

    ctx.restore();
  }

  _snapCardEdgesNow() {
    if (!this.cardFrozenImage || !this.cardCorners) return;
    const prev = this.cardCorners.map((p) => [p[0], p[1]]);
    // 2-pass coarse (14 px) -> tight sub-pixel (5 px) edge snap
    const snap1 = snapCardQuadSubpixel(this.cardFrozenImage, this.cardCorners, 14);
    if (snap1.accepted) {
      const snap2 = snapCardQuadSubpixel(this.cardFrozenImage, snap1.corners, 5);
      const finalSnap = snap2.accepted && snap2.snappedEdges >= snap1.snappedEdges ? snap2 : snap1;
      this.cardCornersBeforeSnap = prev;
      this.cardCorners = finalSnap.corners;
      this._el("btnWcUndoSnap")?.classList.remove("hidden");
      this._setStatus(
        finalSnap.snappedEdges === 4
          ? "Snapped all 4 straight edges (sub-pixel)! Verify the cyan outline & Est. IPD below."
          : `Snapped ${finalSnap.snappedEdges}/4 straight edges - drag any low-contrast corner with the 3× loupe.`,
      );
      this._drawFrozenCardAdjust();
    } else {
      this._setStatus("Card edges had low contrast or were too far from the handles - drag closer first, then click Snap Edges.");
    }
  }

  async _captureCardFrame() {
    if (!this.latestLmPx || this._capturingCard) return;
    this._capturingCard = true;
    const capBtn = this._el("btnWcCaptureCard");
    if (capBtn) capBtn.disabled = true;

    try {
      // Calmest-frame picker (both desktop & mobile): samples up to ~380 ms and locks onto
      // the single sharpest, lowest-motion frame (stops early as soon as motion is calm!)
      this._setStatus("Capturing sharpest frame...");
      const calmThresh = IS_IOS_OR_MOBILE ? 2.4 : 1.5;
      const tBestStart = performance.now();
      let bestVel = this._motionVelocityPx();
      let bestLm = this._averagedLandmarks().map((p) => [p[0], p[1]]);
      let bestImg = this.offCtx.getImageData(0, 0, this.imgW, this.imgH);
      if (bestVel > calmThresh) {
        let prevSeqBest = this._frameSeq;
        while (performance.now() - tBestStart < 380) {
          await new Promise((r) => requestAnimationFrame(r));
          if (!this.modal?.classList.contains("show") || this.phase !== "card_live") return;
          if (this._frameSeq === prevSeqBest || !this.latestLmPx) continue;
          prevSeqBest = this._frameSeq;
          const vel = this._motionVelocityPx();
          if (vel < bestVel) {
            bestVel = vel;
            bestLm = this._averagedLandmarks().map((p) => [p[0], p[1]]);
            bestImg = this.offCtx.getImageData(0, 0, this.imgW, this.imgH);
            if (vel <= calmThresh) break;
          }
        }
      }
      this.offCtx.putImageData(bestImg, 0, 0);
      this.latestLmPx = bestLm;

      // Base full frame (single allocation, overwritten in-place in forehead ROI with denoised pixels)
      const baseLm = bestLm;
      const baseImg = bestImg;

      // Compute tight forehead ROI above eyebrows (<= 480x340 -> < 0.95 MB transient Uint16Array!)
      const lEye = baseLm[263];
      const rEye = baseLm[33];
      const eyeSpan = Math.max(Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]), 40);
      const midX = 0.5 * (lEye[0] + rEye[0]);
      const browY = Math.min(baseLm[105][1], baseLm[334][1]);
      const estW = Math.min(this.imgW * 0.45, eyeSpan * 0.96);
      const estH = estW / CARD_ASPECT;
      const rx0 = Math.max(0, Math.floor(midX - estW * 0.95));
      const ry0 = Math.max(0, Math.floor(browY - estH * 1.65));
      const rx1 = Math.min(this.imgW, Math.ceil(midX + estW * 0.95));
      const ry1 = Math.min(this.imgH, Math.ceil(browY + estH * 0.35));
      const rw = Math.min(480, Math.max(0, rx1 - rx0));
      const rh = Math.min(340, Math.max(0, ry1 - ry0));

      let nAcc = 1;
      if (rw >= 40 && rh >= 30 && this.video && this.video.readyState >= 2) {
        this._setStatus("Hold steady (~0.2s) - denoising forehead card edges...");
        const acc = new Uint16Array(rw * rh * 3);
        const lmAcc = baseLm.map((p) => [p[0], p[1]]);
        const addRoi = (rgba) => {
          for (let i = 0, p = 0, q = 0; i < rw * rh; i++, p += 4, q += 3) {
            acc[q] += rgba[p];
            acc[q + 1] += rgba[p + 1];
            acc[q + 2] += rgba[p + 2];
          }
        };
        // Frame 0 from baseImg crop
        addRoi(this.offCtx.getImageData(rx0, ry0, rw, rh).data);

        // Collect up to 4 more strictly motion-gated steady frames (synced atomically via _frameSeq, max ~280 ms)
        const tStart = performance.now();
        let prevSeq = this._frameSeq;
        const targetFrames = 5;
        while (nAcc < targetFrames && performance.now() - tStart < 280) {
          await new Promise((r) => requestAnimationFrame(r));
          if (!this.modal?.classList.contains("show") || this.phase !== "card_live") return;
          if (this._frameSeq === prevSeq) continue;
          prevSeq = this._frameSeq;
          const curLm = this.latestLmPx;
          if (!curLm) break;
          // Motion gate so movement never blurs card edges (slightly more tolerant for handheld phones)
          const shift = Math.max(
            Math.hypot(curLm[33][0] - baseLm[33][0], curLm[33][1] - baseLm[33][1]),
            Math.hypot(curLm[263][0] - baseLm[263][0], curLm[263][1] - baseLm[263][1]),
            Math.hypot(curLm[4][0] - baseLm[4][0], curLm[4][1] - baseLm[4][1]),
          );
          if (shift > (IS_IOS_OR_MOBILE ? 2.4 : 1.25)) break;
          addRoi(this.offCtx.getImageData(rx0, ry0, rw, rh).data);
          for (let i = 0; i < lmAcc.length; i++) {
            lmAcc[i][0] += curLm[i][0];
            lmAcc[i][1] += curLm[i][1];
          }
          nAcc++;
        }

        if (nAcc > 1) {
          // Write averaged forehead ROI directly back into baseImg (acc freed immediately on return!)
          const dst = baseImg.data;
          for (let y = 0; y < rh; y++) {
            let dp = ((ry0 + y) * this.imgW + rx0) * 4;
            let sp = y * rw * 3;
            for (let x = 0; x < rw; x++, dp += 4, sp += 3) {
              dst[dp] = Math.round(acc[sp] / nAcc);
              dst[dp + 1] = Math.round(acc[sp + 1] / nAcc);
              dst[dp + 2] = Math.round(acc[sp + 2] / nAcc);
            }
          }
          for (let i = 0; i < baseLm.length; i++) {
            baseLm[i][0] = lmAcc[i][0] / nAcc;
            baseLm[i][1] = lmAcc[i][1] / nAcc;
          }
        }
      }

      this._cardCountdownText = null;
      this.cardLmPx = baseLm;
      this.cardFrozenImage = baseImg;
      this.offCtx.putImageData(this.cardFrozenImage, 0, 0);

      const det = detectForeheadCardQuad(this.offCanvas, baseLm, this.imgW, this.imgH);
      this.cardCorners = det.quad;
      this.cardCornersBeforeSnap = null;
      this._el("btnWcUndoSnap")?.classList.add("hidden");

      // Automatically refine detected quad edges with 2-pass coarse -> sub-pixel straight-line snap!
      let autoSnapped = 0;
      if (det.autoDetected) {
        const snap1 = snapCardQuadSubpixel(this.cardFrozenImage, this.cardCorners, 14);
        if (snap1.accepted && snap1.snappedEdges >= 3) {
          const snap2 = snapCardQuadSubpixel(this.cardFrozenImage, snap1.corners, 5);
          const bestSnap = snap2.accepted && snap2.snappedEdges >= snap1.snappedEdges ? snap2 : snap1;
          this.cardCorners = bestSnap.corners;
          autoSnapped = bestSnap.snappedEdges;
        }
      }

      const avgNote = nAcc > 1 ? ` (${nAcc}-frame denoised)` : "";
      this._syncCardBlurButton();
      this._setPhase("card_adjust");
      this._setStatus(
        autoSnapped >= 3
          ? `Auto-snapped ${autoSnapped}/4 straight edges${avgNote}! Verify the rounded outline & Est. IPD below.`
          : det.autoDetected
            ? `Card detected${avgNote}! Drag handles near edges (3× zoom) or click Snap Edges.`
            : `Drag the 4 handles roughly onto the card corners${avgNote}, then click Snap Edges.`,
      );
      this._drawFrozenCardAdjust();
    } finally {
      this._capturingCard = false;
      if (capBtn) capBtn.disabled = false;
    }
  }

  _updateCardMetricsReadout() {
    if (!this.cardCorners) return;
    const m = evaluateCardQuadMetrics(this.cardCorners, this.cardLmPx);
    const rEl = this._el("wcCardRatioPill");
    if (rEl) {
      rEl.textContent = m.ratioOk
        ? `Card Ratio: ${m.ratio.toFixed(2)} ✓ (ISO 1.59)`
        : `Card Ratio: ${m.ratio.toFixed(2)} ⚠ (target ~1.59 - check edges/tilt)`;
      rEl.classList.toggle("ok", m.ratioOk);
      rEl.classList.toggle("warn", !m.ratioOk);
    }
    const iEl = this._el("wcCardIpdPill");
    if (iEl) {
      if (m.estIpdMm !== null) {
        iEl.textContent = m.ipdOk
          ? `Est. IPD: ~${m.estIpdMm.toFixed(1)} mm`
          : `Est. IPD: ~${m.estIpdMm.toFixed(1)} mm ⚠ (check card size)`;
        iEl.classList.toggle("ok", m.ipdOk);
        iEl.classList.toggle("warn", !m.ipdOk);
      } else {
        iEl.textContent = "Est. IPD: -";
        iEl.classList.remove("ok", "warn");
      }
    }
  }

  _syncCardBlurButton() {
    const btn = this._el("btnWcToggleCardBlur");
    if (!btn) return;
    btn.textContent = this.blurCardInterior ? "🔒 Blur Interior: ON" : "🔓 Blur Interior: OFF";
    btn.setAttribute("aria-pressed", String(this.blurCardInterior));
    btn.classList.toggle("active", this.blurCardInterior);
  }

  /**
   * Draw an irreversible frosted mosaic over the interior of `rawQuad` (~4.5 mm crisp border preserved
   * all the way around for exact straight-edge alignment!). Reads directly from `this.cardFrozenImage`
   * without mutating it, so `snapCardQuadSubpixel()` retains full unblurred sub-pixel RGB precision.
   * Zero `ctx.filter` dependency (works identically on iOS Safari, Android, and desktop) and 0 extra canvas RAM.
   */
  _drawBlurredCardInterior(ctx, rawQuad, displayPts, drawLabel = true) {
    if (!this.blurCardInterior || !this.cardFrozenImage || !rawQuad || !displayPts) return;
    const data = this.cardFrozenImage.data;
    const iw = this.cardFrozenImage.width;
    const ih = this.cardFrozenImage.height;

    const bilerp = (q, u, v) => {
      const topX = q[0][0] + (q[1][0] - q[0][0]) * u;
      const topY = q[0][1] + (q[1][1] - q[0][1]) * u;
      const botX = q[3][0] + (q[2][0] - q[3][0]) * u;
      const botY = q[3][1] + (q[2][1] - q[3][1]) * u;
      return [topX + (botX - topX) * v, topY + (botY - topY) * v];
    };

    // Inset slightly (5.5% L/R, 8.0% T/B -> ~4.5 mm clear border) so all 4 straight sides stay razor-sharp
    // while obscuring 100% of card numbers, names, CVV, logos, barcodes, and portrait photos!
    const u0 = 0.055, u1 = 0.945;
    const v0 = 0.080, v1 = 0.920;
    const cols = 10;
    const rows = 6;

    const cTL = bilerp(displayPts, u0, v0);
    const cTR = bilerp(displayPts, u1, v0);
    const cBR = bilerp(displayPts, u1, v1);
    const cBL = bilerp(displayPts, u0, v1);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cTL[0], cTL[1]);
    ctx.lineTo(cTR[0], cTR[1]);
    ctx.lineTo(cBR[0], cBR[1]);
    ctx.lineTo(cBL[0], cBL[1]);
    ctx.closePath();
    ctx.clip();

    // Fill each coarse cell (~7.5 x 7.5 mm) with the average of 4 interior samples -> completely unrecoverable!
    for (let r = 0; r < rows; r++) {
      const rv0 = v0 + (r / rows) * (v1 - v0);
      const rv1 = v0 + ((r + 1) / rows) * (v1 - v0);
      for (let c = 0; c < cols; c++) {
        const cu0 = u0 + (c / cols) * (u1 - u0);
        const cu1 = u0 + ((c + 1) / cols) * (u1 - u0);

        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (const sv of [0.28, 0.72]) {
          for (const su of [0.28, 0.72]) {
            const [rx, ry] = bilerp(rawQuad, cu0 + su * (cu1 - cu0), rv0 + sv * (rv1 - rv0));
            const ix = Math.max(0, Math.min(iw - 1, Math.round(rx)));
            const iy = Math.max(0, Math.min(ih - 1, Math.round(ry)));
            const p = (iy * iw + ix) * 4;
            sr += data[p];
            sg += data[p + 1];
            sb += data[p + 2];
            cnt++;
          }
        }
        const mr = Math.round((sr / cnt) * 0.78 + 18 * 0.22);
        const mg = Math.round((sg / cnt) * 0.78 + 28 * 0.22);
        const mb = Math.round((sb / cnt) * 0.78 + 42 * 0.22);

        const q0 = bilerp(displayPts, cu0 - 0.004, rv0 - 0.004);
        const q1 = bilerp(displayPts, cu1 + 0.004, rv0 - 0.004);
        const q2 = bilerp(displayPts, cu1 + 0.004, rv1 + 0.004);
        const q3 = bilerp(displayPts, cu0 - 0.004, rv1 + 0.004);
        ctx.fillStyle = `rgb(${mr},${mg},${mb})`;
        ctx.beginPath();
        ctx.moveTo(q0[0], q0[1]);
        ctx.lineTo(q1[0], q1[1]);
        ctx.lineTo(q2[0], q2[1]);
        ctx.lineTo(q3[0], q3[1]);
        ctx.closePath();
        ctx.fill();
      }
    }

    if (drawLabel) {
      const mid = bilerp(displayPts, 0.5, 0.5);
      const wPx = Math.hypot(cTR[0] - cTL[0], cTR[1] - cTL[1]);
      const fontPx = Math.max(9, Math.min(14, Math.round(wPx * 0.068)));
      ctx.font = `600 ${fontPx}px system-ui, -apple-system, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const label = "🔒 Interior blurred";
      const tw = ctx.measureText(label).width + 12;
      const th = fontPx + 8;
      ctx.fillStyle = "rgba(8, 16, 28, 0.58)";
      ctx.fillRect(mid[0] - tw * 0.5, mid[1] - th * 0.5, tw, th);
      ctx.fillStyle = "rgba(226, 248, 242, 0.92)";
      ctx.fillText(label, mid[0], mid[1]);
    }
    ctx.restore();
  }

  _drawFrozenCardAdjust() {
    if (!this.cardFrozenImage || !this.cardCorners) return;
    this.offCtx.putImageData(this.cardFrozenImage, 0, 0);
    this._drawMirroredBase();
    this._updateCardMetricsReadout();

    const ctx = this.ctx;
    // Display points (mirrored X) in exact cyclic order matching this.cardCorners[0..3]
    const pts = this.cardCorners.map(([rx, ry]) => [this._mx(rx), ry]);

    // Privacy: obscure card interior right on the display canvas (edges stay 100% sharp for alignment!)
    this._drawBlurredCardInterior(ctx, this.cardCorners, pts, true);

    ctx.save();
    // 1. Faint dashed sharp-corner extension box (shows virtual corner intersections outside the 3.18 mm fillets)
    ctx.strokeStyle = "rgba(0, 240, 208, 0.35)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);

    // 2. Solid ISO/IEC 7810 ID-1 rounded-corner outline (3.18 mm corner radius on 85.60 x 53.98 mm card)
    //    Edge 0->1 and 2->3 are horizontal (85.60 mm); Edge 1->2 and 3->0 are vertical (53.98 mm).
    const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    const [p0, p1, p2, p3] = pts;
    const c0_in  = lerp(p0, p3, CARD_R_FRAC_H);
    const c0_out = lerp(p0, p1, CARD_R_FRAC_W);
    const c1_in  = lerp(p1, p0, CARD_R_FRAC_W);
    const c1_out = lerp(p1, p2, CARD_R_FRAC_H);
    const c2_in  = lerp(p2, p1, CARD_R_FRAC_H);
    const c2_out = lerp(p2, p3, CARD_R_FRAC_W);
    const c3_in  = lerp(p3, p2, CARD_R_FRAC_W);
    const c3_out = lerp(p3, p0, CARD_R_FRAC_H);

    ctx.beginPath();
    ctx.moveTo(c0_out[0], c0_out[1]);
    ctx.lineTo(c1_in[0], c1_in[1]);
    ctx.quadraticCurveTo(p1[0], p1[1], c1_out[0], c1_out[1]);
    ctx.lineTo(c2_in[0], c2_in[1]);
    ctx.quadraticCurveTo(p2[0], p2[1], c2_out[0], c2_out[1]);
    ctx.lineTo(c3_in[0], c3_in[1]);
    ctx.quadraticCurveTo(p3[0], p3[1], c3_out[0], c3_out[1]);
    ctx.lineTo(c0_in[0], c0_in[1]);
    ctx.quadraticCurveTo(p0[0], p0[1], c0_out[0], c0_out[1]);
    ctx.closePath();
    ctx.fillStyle = "rgba(0, 240, 208, 0.11)";
    ctx.fill();
    ctx.strokeStyle = "#00f0d0";
    ctx.lineWidth = 2.6;
    ctx.stroke();

    // 3. Draw 4 open-ring crosshair handles right at the sharp virtual corners so the card edges stay visible!
    const handleR = Math.max(IS_IOS_OR_MOBILE ? 17 : 11, Math.round(Math.min(this.imgW, this.imgH) * (IS_IOS_OR_MOBILE ? 0.030 : 0.016)));
    pts.forEach(([x, y], i) => {
      const active = i === this.dragCornerIdx;
      ctx.beginPath();
      ctx.arc(x, y, handleR, 0, Math.PI * 2);
      ctx.fillStyle = active ? "rgba(255, 209, 102, 0.32)" : "rgba(0, 229, 192, 0.22)";
      ctx.fill();
      ctx.lineWidth = active ? 3 : 2.2;
      ctx.strokeStyle = active ? "#ffd166" : "#00f0d0";
      ctx.stroke();

      // Tiny crisp center dot marking exact virtual corner intersection
      ctx.beginPath();
      ctx.arc(x, y, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#ffd166" : "#ffffff";
      ctx.fill();
    });

    // 4. 3x Mirrored Magnifier Loupe while dragging any corner (0 extra RAM!)
    if (this.dragCornerIdx >= 0 && this.dragCornerIdx < 4) {
      const [rawX, rawY] = this.cardCorners[this.dragCornerIdx];
      const [dispX, dispY] = pts[this.dragCornerIdx];
      const zoom = 3.0;
      const lR = Math.max(58, Math.min(92, Math.round(Math.min(this.imgW, this.imgH) * 0.12)));
      const offset = lR + handleR + 18;
      let lx = Math.max(lR + 10, Math.min(this.imgW - lR - 10, dispX));
      let ly = dispY - offset;
      if (ly < lR + 10) ly = Math.min(this.imgH - lR - 10, dispY + offset);

      ctx.save();
      // Drop shadow & clipped circular loupe
      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.clip();
      ctx.fillStyle = "#060c13";
      ctx.fillRect(lx - lR, ly - lR, lR * 2, lR * 2);

      // Draw 3x zoomed mirrored offCanvas image + zoomed ISO rounded card outline in exact raw space
      ctx.save();
      ctx.translate(lx, ly);
      ctx.scale(-zoom, zoom);
      ctx.translate(-rawX, -rawY);
      ctx.drawImage(this.offCanvas, 0, 0);
      // Keep the card interior obscured inside the 3x magnifier loupe too (outer ~4.5 mm edges stay razor-sharp!)
      this._drawBlurredCardInterior(ctx, this.cardCorners, this.cardCorners, false);

      // Zoomed sharp extension lines & ISO 3.18mm rounded card outline (in raw coords!)
      const [rp0, rp1, rp2, rp3] = this.cardCorners;
      const rc0_in  = lerp(rp0, rp3, CARD_R_FRAC_H);
      const rc0_out = lerp(rp0, rp1, CARD_R_FRAC_W);
      const rc1_in  = lerp(rp1, rp0, CARD_R_FRAC_W);
      const rc1_out = lerp(rp1, rp2, CARD_R_FRAC_H);
      const rc2_in  = lerp(rp2, rp1, CARD_R_FRAC_H);
      const rc2_out = lerp(rp2, rp3, CARD_R_FRAC_W);
      const rc3_in  = lerp(rp3, rp2, CARD_R_FRAC_W);
      const rc3_out = lerp(rp3, rp0, CARD_R_FRAC_H);

      ctx.strokeStyle = "rgba(255, 209, 102, 0.55)";
      ctx.lineWidth = 1.2 / zoom;
      ctx.setLineDash([4 / zoom, 4 / zoom]);
      ctx.beginPath();
      ctx.moveTo(rp0[0], rp0[1]);
      ctx.lineTo(rp1[0], rp1[1]);
      ctx.lineTo(rp2[0], rp2[1]);
      ctx.lineTo(rp3[0], rp3[1]);
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = "#00f0d0";
      ctx.lineWidth = 2.2 / zoom;
      ctx.beginPath();
      ctx.moveTo(rc0_out[0], rc0_out[1]);
      ctx.lineTo(rc1_in[0], rc1_in[1]);
      ctx.quadraticCurveTo(rp1[0], rp1[1], rc1_out[0], rc1_out[1]);
      ctx.lineTo(rc2_in[0], rc2_in[1]);
      ctx.quadraticCurveTo(rp2[0], rp2[1], rc2_out[0], rc2_out[1]);
      ctx.lineTo(rc3_in[0], rc3_in[1]);
      ctx.quadraticCurveTo(rp3[0], rp3[1], rc3_out[0], rc3_out[1]);
      ctx.lineTo(rc0_in[0], rc0_in[1]);
      ctx.quadraticCurveTo(rp0[0], rp0[1], rc0_out[0], rc0_out[1]);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();

      // Crisp screen-space crosshair right at the virtual corner center
      ctx.strokeStyle = "rgba(255, 209, 102, 0.90)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(lx - 14, ly);
      ctx.lineTo(lx + 14, ly);
      ctx.moveTo(lx, ly - 14);
      ctx.lineTo(lx, ly + 14);
      ctx.stroke();
      ctx.restore();

      // Outer loupe bezel ring
      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#ffd166";
      ctx.stroke();
    }
    ctx.restore();
  }

  _confirmCardAndStartPoses() {
    this.skipCardMode = false;
    // Immediately wipe frozen card image & canvas buffers from RAM as soon as the 4 corner coords are confirmed
    this._wipeCanvasBuffers();
    this.capturedViews.clear();
    this.poseHoldCounters.clear();
    this._setPhase("poses");
    this._setStatus("Remove the card, relax your face, and slowly turn to fill the ring!");
  }

  _skipCardAndStartPoses() {
    const ipdEl = this._el("wcKnownIpd");
    const ipdVal = ipdEl ? parseFloat(ipdEl.value) : NaN;
    if (!Number.isFinite(ipdVal) || ipdVal < 48 || ipdVal > 80) {
      alert("To skip the forehead card, please enter your known real IPD (48–80 mm) in the IPD box so your print comes out the right size.");
      ipdEl?.focus();
      return;
    }
    this.skipCardMode = true;
    this.cardCorners = null;
    this.cardLmPx = null;
    this.capturedViews.clear();
    this.poseHoldCounters.clear();
    this._setPhase("poses");
    this._setStatus("Using known IPD scale. Relax your face and slowly turn to fill the ring!");
  }

  _checkPoseAutoCapture(lmPx, pose, blend) {
    if (!this._isCenteredInLens(lmPx) || !this._isNeutralExpression(blend)) return false;
    const maxVel = IS_IOS_OR_MOBILE ? 7.2 : 4.2;
    const reqHold = IS_IOS_OR_MOBILE ? 2 : 3;
    if (this._motionVelocityPx() > maxVel) return false;

    for (const target of POSE_TARGETS) {
      if (this.capturedViews.has(target.id)) continue;
      if (target.check(pose.yawDeg, pose.pitchDeg)) {
        const c = (this.poseHoldCounters.get(target.id) || 0) + 1;
        this.poseHoldCounters.set(target.id, c);
        if (c >= reqHold) {
          this.poseHoldCounters.set(target.id, 0);
          // Snap crisp keyframe!
          const avgLm = this._averagedLandmarks();
          let sil = null;
          if (target.sil && this.segmenter) {
            sil = extractProfileSilhouette(this.segmenter, this.offCanvas, avgLm, this.imgW, this.imgH, pose.yawDeg);
          }
          let rgbB64 = null;
          if (target.rgb) {
            this.thumbCtx.drawImage(this.offCanvas, 0, 0, this.thumbCanvas.width, this.thumbCanvas.height);
            rgbB64 = this.thumbCanvas.toDataURL("image/jpeg", 0.82);
          }
          this.capturedViews.set(target.id, {
            pose_tag: target.id,
            landmarks_2d: avgLm.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
            silhouette_contour: sil,
            rgb_jpeg_b64: rgbB64,
          });
          this._renderPoseChips();

          // Signal caller to paint the completed 100% green ring for 350ms before solving!
          if (this.capturedViews.size >= POSE_TARGETS.length) {
            return true;
          }
        }
        break;
      } else {
        const prevC = this.poseHoldCounters.get(target.id) || 0;
        this.poseHoldCounters.set(target.id, IS_IOS_OR_MOBILE ? Math.max(0, prevC - 1) : 0);
      }
    }
    return false;
  }

  _renderPoseChips() {
    const host = this._el("wcPoseChips");
    if (host) {
      host.innerHTML = POSE_TARGETS.map((t) => {
        const ok = this.capturedViews.has(t.id);
        return `<span class="wc-pose-chip ${ok ? "done" : ""}">${ok ? "✓ " : ""}${t.short}</span>`;
      }).join("");
    }
    const coreDone = POSE_TARGETS.filter((t) => t.core && this.capturedViews.has(t.id)).length;
    const finishBtn = this._el("btnWcFinishSolve");
    if (finishBtn) {
      finishBtn.disabled = coreDone < 3 || this.capturedViews.size < 4;
      finishBtn.textContent =
        this.capturedViews.size >= POSE_TARGETS.length
          ? "Reconstruct 3D Face (9/9)"
          : `Reconstruct Now (${this.capturedViews.size}/${POSE_TARGETS.length} views)`;
    }
  }

  async _finishAndReconstruct() {
    if (this.phase === "solving") return;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    // Turn off webcam & wipe live pixel canvases immediately (privacy indicator LED turns off!)
    this._stopCamera();
    this._wipeCanvasBuffers();
    // On mobile/iOS Safari, immediately free ~45-65 MB of MediaPipe WASM/TFLite RAM BEFORE CAD solving starts!
    if (IS_IOS_OR_MOBILE) {
      this.landmarker = null;
      this.segmenter = null;
      await releaseMediaPipeMemory();
    }
    this._setPhase("solving");

    const progBar = this._el("wcSolveFill");
    const progTxt = this._el("wcSolveStage");
    const setProg = (stage, pct) => {
      if (progTxt) progTxt.textContent = stage;
      if (progBar) progBar.style.width = `${Math.max(4, Math.min(100, pct || 0))}%`;
    };
    setProg("Sending keyframes to local WASM solver...", 6);

    const ipdEl = this._el("wcKnownIpd");
    const ipdRaw = ipdEl ? parseFloat(ipdEl.value) : NaN;
    const knownIpd = Number.isFinite(ipdRaw) && ipdRaw >= 48 && ipdRaw <= 80 ? ipdRaw : null;

    const basisModel = this._selectedBasisModel();
    const payload = {
      img_w: this.imgW,
      img_h: this.imgH,
      device_label: this.deviceLabel,
      basis_model: basisModel,
      card_calibration: {
        card_corners_px: this.skipCardMode ? null : this.cardCorners,
        landmarks_2d: this.skipCardMode ? null : this.cardLmPx,
        extra_card_quads_px: this.extraCardQuads,
        known_ipd_mm: knownIpd,
      },
      views: Array.from(this.capturedViews.values()),
      previous_fits: this.previousFits,
    };

    try {
      const result = await this.api.reconstructWebcamScan(payload, setProg);
      // Clear raw capture buffers from RAM immediately
      this.capturedViews.clear();
      this.cardCorners = null;
      this.cardLmPx = null;
      if (result?.report?.webcam?.fit_params) {
        this.previousFits.push(result.report.webcam.fit_params);
      }
      this.latestResult = result;
      // Stay inside the scanner modal so the user can review scale & average multiple scans before advancing!
      this._renderReviewPanel(result);
      this._setPhase("review");
    } catch (err) {
      console.error("[WebcamScanner] reconstruction failed:", err);
      alert(`Webcam 3D reconstruction failed: ${err.message || err}`);
      if (this.latestResult) {
        this._setPhase("review");
      } else {
        this.close();
      }
    }
  }
}
