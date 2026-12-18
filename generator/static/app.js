import { CADViewer3D } from "./viewer3d.js";
import { StudioApiClient } from "./api_client.js";
import { WebcamFaceScanner } from "./webcam_scanner.js";

const $ = (id) => document.getElementById(id);
const api = new StudioApiClient();

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const IS_MOBILE_OS = /iPad|iPhone|iPod|Android/i.test(navigator.userAgent || "")
  || (navigator.platform === "MacIntel" && (navigator.maxTouchPoints || 0) > 1);
const MAX_SCAN_FILES = IS_MOBILE_OS ? 10 : 25;
const MAX_SINGLE_SCAN_MB = IS_MOBILE_OS ? 75 : 250;
const MAX_SCAN_TOTAL_MB = IS_MOBILE_OS ? 250 : 1024;
const MAX_SCAN_TOTAL_LABEL = IS_MOBILE_OS ? "250 MB" : "1 GB";
const MAX_SINGLE_SCAN_BYTES = MAX_SINGLE_SCAN_MB * 1024 * 1024;
const MAX_SCAN_TOTAL_BYTES = MAX_SCAN_TOTAL_MB * 1024 * 1024;
const ALLOWED_SCAN_EXTS = new Set(["ply", "obj", "stl", "glb", "gltf"]);

const MAGNET_PRESETS = {
  "5x2": { d: 5.30, depth: 2.20 },
  "5x3": { d: 5.30, depth: 3.20 },
  "6x2": { d: 6.30, depth: 2.20 },
  "7x2": { d: 7.30, depth: 2.25 },
};
const PEG_PRESETS = {
  std:        { neck_d: 3.20, neck_len: 1.60, head_d: 4.60, head_len: 1.80, s_neck: 3.00, s_head: 4.60 },
  fdm_strong: { neck_d: 3.80, neck_len: 1.70, head_d: 5.40, head_len: 2.00, s_neck: 3.60, s_head: 5.40 },
  heavy:      { neck_d: 4.40, neck_len: 1.80, head_d: 6.20, head_len: 2.20, s_neck: 4.20, s_head: 6.20 },
};
const MATERIAL_PRESETS = {
  firm_tpu: { label: "Firm TPU (95A)", squeeze_mm: 0.00, temple_squeeze_mm: 0.00, flare_in_mm: 0.00, flare_out_mm: 1.50, edge_round_mm: 3.00, surface_smoothness: 0.60 },
  soft_tpu: { label: "Soft / Foam TPU", squeeze_mm: 0.25, temple_squeeze_mm: 0.25, flare_in_mm: 0.25, flare_out_mm: 1.60, edge_round_mm: 3.25, surface_smoothness: 0.65 },
  silicone: { label: "Silicone (00-30)", squeeze_mm: 0.50, temple_squeeze_mm: 0.50, flare_in_mm: 0.50, flare_out_mm: 1.75, edge_round_mm: 3.50, surface_smoothness: 0.70 },
};

const MODE_DESCRIPTIONS = {
  custom_1piece_tpu:
    "<b>Outputs:</b> 1 seamless watertight STL contoured to your face scan - print in Foaming TPU or 85A–95A TPU, drop in 6 magnets, and snap onto the headset.",
  custom_face:
    "<b>Outputs:</b> Rigid face-fitted FDM Carrier + custom silicone cushion made using the included 2-part ASA mold, plus an optional 1-piece Fit-Check STL.",
  stock_spacer:
    "<b>Outputs:</b> Custom slim straight-Z magnetic spacer that sandwiches cleanly between the headset and Valve's <b>100% unmodified stock facial interface</b>.",
  stock_2piece:
    "<b>Outputs:</b> Generic left-right symmetric Valve stock-shape Carrier + Silicone/TPU Cushions (+ optional 2-part ASA Mold) - zero face scan required.",
};

const LANDMARK_MARKER_IDS = { pupil_L: "m_pL", pupil_R: "m_pR", nose_tip: "m_nose" };

const state = {
  mode: "custom_1piece_tpu",
  printTarget: "fdm",
  pegMode: "pegged",
  fitTolerance: "standard",
  meshQuality: "standard",
  browFastener: "heatset",
  view: "result",
  scanFiles: [],
  scanJobId: null,
  landmarks: null,
  basePitchDeg: 0.0,
  sweetSpot: null,
  activePick: null,
  lastTransform: null,
  activeJobId: null,
  lastAudit: null,
  layerMeta: [],
  undoStack: [],
  redoStack: [],
  lastSnapshot: null,
  lastBuiltSnapshot: null,
  downloadAfterGenerate: false,
  restoringHistory: false,
  livePreviewDirty: false,
  livePreviewSeq: 0,
  livePreviewAbort: null,
  livePreviewTimer: null,
  noseBlockerType: "stock",
  auditOpSeq: 0,
  activeAuditOp: null,
  savedLiveCollapsed: null,
  savedAuditCollapsed: null,
};

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

function takeSnapshot() {
  return JSON.stringify({
    cfg: buildConfigFromUI(),
    landmarks: state.landmarks ? structuredClone(state.landmarks) : null,
  });
}

function updateUndoButtons() {
  $("btnUndo").disabled = state.undoStack.length === 0;
  $("btnRedo").disabled = state.redoStack.length === 0;
}

function syncDownloadDirtyState() {
  const btn = $("btnDownloadZip");
  if (!btn || !state.activeJobId || !state.lastBuiltSnapshot) return;
  const isDirty = Boolean(state.livePreviewDirty) || (takeSnapshot() !== state.lastBuiltSnapshot);
  const hasConflicts = !!(state.lastAudit && state.lastAudit.overall_status !== "pass");
  btn.classList.toggle("stale", isDirty);
  btn.classList.toggle("has-conflicts", !isDirty && hasConflicts);
  if (isDirty) {
    btn.title = "Live preview changes pending - click Apply & Rebuild (or click here to regenerate & download ZIP)";
  } else if (hasConflicts) {
    btn.title = "3D audit has unresolved conflicts/warnings - click to review or export anyway";
  } else {
    btn.title = "Download latest generated ZIP bundle";
  }
}

function commitHistory(label = "Change") {
  if (state.restoringHistory) return;
  const nowSnap = takeSnapshot();
  if (state.lastSnapshot && state.lastSnapshot !== nowSnap) {
    state.undoStack.push({ snap: state.lastSnapshot, label });
    if (state.undoStack.length > 60) state.undoStack.shift();
    state.redoStack = [];
  }
  state.lastSnapshot = nowSnap;
  updateUndoButtons();
  syncDownloadDirtyState();
}

function restoreSnapshot(snapJson) {
  state.restoringHistory = true;
  try {
    const parsed = JSON.parse(snapJson);
    applyConfigToUI(parsed.cfg);
    if (parsed.landmarks) {
      state.landmarks = structuredClone(parsed.landmarks);
      updateFaceTransformPreview();
    }
    state.lastSnapshot = takeSnapshot();
  } finally {
    state.restoringHistory = false;
  }
  updateUndoButtons();
  syncDownloadDirtyState();
  if (state.livePreviewDirty) scheduleLiveCushionPreview(true);
}

function doUndo() {
  if (!state.undoStack.length) return;
  const currentSnap = takeSnapshot();
  const entry = state.undoStack.pop();
  state.redoStack.push({ snap: currentSnap, label: entry.label });
  restoreSnapshot(entry.snap);
  showToast(`↩ Undid: ${entry.label}`);
}

function doRedo() {
  if (!state.redoStack.length) return;
  const currentSnap = takeSnapshot();
  const entry = state.redoStack.pop();
  state.undoStack.push({ snap: currentSnap, label: entry.label });
  restoreSnapshot(entry.snap);
  showToast(`↪ Redid: ${entry.label}`);
}

const viewer = new CADViewer3D($("glCanvas"), {
  onPick: (hit) => {
    if (!state.activePick || !state.landmarks) return;
    const picked = state.activePick;
    state.landmarks[picked] = hit.local.map((v) => Math.round(v * 100) / 100);
    setPickMode(null);
    updateFaceTransformPreview({ solveSweetSpot: true }).then(() => {
      const mid = LANDMARK_MARKER_IDS[picked];
      if (mid) viewer.pulseMarker(mid, 1);
      if ($("optAutoSnugTight")?.checked) runAutoSnugTight(false);
      commitHistory(`Move ${picked.replace("_", " ")}`);
    });
  },
});

// ------------------------------------------------------------ Layer UI helper
function renderLayerPanel() {
  const box = $("layerList");
  box.innerHTML = "";
  for (const lm of state.layerMeta) {
    const row = document.createElement("div");
    row.className = "layer-item";
    const safeColor = /^#[0-9a-fA-F]{3,8}$/.test(lm.colorHex || "") ? lm.colorHex : "#94a3b8";
    row.innerHTML = `
      <label>
        <input type="checkbox" ${lm.visible ? "checked" : ""} />
        <span class="layer-swatch" style="background:${safeColor};"></span>
        <span>${escapeHtml(lm.label)}</span>
      </label>
    `;
    const chk = row.querySelector("input");
    chk.addEventListener("change", async () => {
      lm.visible = chk.checked;
      if (chk.checked && lm.lazyLoad && !viewer.layers.has(lm.id)) {
        const loader = lm.lazyLoad;
        lm.lazyLoad = null;
        try {
          await loader();
        } catch (err) {
          console.error(`Failed lazy-loading layer ${lm.id}:`, err);
          lm.visible = false;
          chk.checked = false;
          return;
        }
      }
      viewer.setLayerVisible(lm.id, lm.visible);
      if (lm.id === "ref_lens_L") viewer.setLayerVisible("ref_ets_L", lm.visible);
      if (lm.id === "ref_lens_R") viewer.setLayerVisible("ref_ets_R", lm.visible);
      if (lm.id === "ref_nose_gasket") syncNoseBlockerVisibility();
    });
    box.appendChild(row);
  }
}

async function addSceneLayer(id, url, label, colorRGB, colorHex, opts = {}) {
  await viewer.loadLayer(id, url, { color: colorRGB, ...opts });
  const existing = state.layerMeta.find((x) => x.id === id);
  const vis = opts.visible !== false;
  if (existing) {
    existing.label = label; existing.colorHex = colorHex; existing.visible = vis; existing.lazyLoad = null;
  } else {
    state.layerMeta.push({ id, label, colorHex, visible: vis, lazyLoad: null });
  }
  if (!opts.deferRender) renderLayerPanel();
}

function registerLazySceneLayer(id, label, colorHex, loaderFn) {
  const existing = state.layerMeta.find((x) => x.id === id);
  if (existing) {
    existing.label = label; existing.colorHex = colorHex; existing.visible = false; existing.lazyLoad = loaderFn;
  } else {
    state.layerMeta.push({ id, label, colorHex, visible: false, lazyLoad: loaderFn });
  }
}

function removeLayersByPrefix(prefix) {
  viewer.clearLayers(prefix);
  state.layerMeta = state.layerMeta.filter((x) => !x.id.startsWith(prefix));
  renderLayerPanel();
}

// Valve CAD lenses (ETS__05 / ETS__06) + nasal eye-tracking pods (ETS__01 / ETS__03)
// are exported at nominal IPD = 70.86 mm (left center X = +35.43 mm)
function updateLensIpdPreview(ipdMm) {
  const ipd = Math.min(72.0, Math.max(58.0, Number(ipdMm) || 64.0));
  const dx = 0.5 * ipd - 35.43;
  const tL = [[1,0,0,dx],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
  const tR = [[1,0,0,-dx],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
  viewer.setLayerTransform("ref_lens_L", tL);
  viewer.setLayerTransform("ref_lens_R", tR);
  viewer.setLayerTransform("ref_ets_L", tL);
  viewer.setLayerTransform("ref_ets_R", tR);
}

function syncNoseBlockerVisibility(forceHide = false) {
  const ngMeta = state.layerMeta.find((x) => x.id === "ref_nose_gasket");
  const show = !forceHide && (ngMeta ? ngMeta.visible : true);
  const isExt = state.noseBlockerType === "extended";
  if (viewer.layers.has("ref_nose_gasket")) viewer.setLayerVisible("ref_nose_gasket", show && !isExt);
  if (viewer.layers.has("ref_nose_gasket_ext")) viewer.setLayerVisible("ref_nose_gasket_ext", show && isExt);
}

function setNoseBlockerType(type) {
  state.noseBlockerType = type === "extended" ? "extended" : "stock";
  document.querySelectorAll("[data-nose-val]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-nose-val") === state.noseBlockerType);
  });
  const ngMeta = state.layerMeta.find((x) => x.id === "ref_nose_gasket");
  if (ngMeta) {
    ngMeta.label = state.noseBlockerType === "extended" ? "Extended Light Blocker" : "Light Blocker";
    renderLayerPanel();
  }
  syncNoseBlockerVisibility(state.view === "align" && !!state.activePick);
}

document.querySelectorAll("[data-nose-val]").forEach((btn) => {
  btn.addEventListener("click", () => setNoseBlockerType(btn.getAttribute("data-nose-val")));
});

async function loadReferenceAssets() {
  try {
    await Promise.all([
      addSceneLayer("ref_headset", api.valveAssetUrl("steam_frame_headset_preview.stl?v=3"), "Steam Frame Headset", [0.22, 0.25, 0.32], "#475569", { alpha: 1.0, visible: true }),
      addSceneLayer("ref_nose_gasket", api.valveAssetUrl("head_strap/NG__02.stl"), "Light Blocker", [0.46, 0.40, 0.62], "#a78bfa", { alpha: 0.78, visible: false }),
      viewer.loadLayer("ref_nose_gasket_ext", api.valveAssetUrl("head_strap/NG__01.stl"), { color: [0.46, 0.40, 0.62], alpha: 0.78, visible: false }),
      addSceneLayer("ref_lens_L", api.valveAssetUrl("core/ETS__05.stl"), "Valve Lens (L)", [0.22, 0.74, 0.97], "#38bdf8", { alpha: 0.42 }),
      addSceneLayer("ref_lens_R", api.valveAssetUrl("core/ETS__06.stl"), "Valve Lens (R)", [0.22, 0.74, 0.97], "#38bdf8", { alpha: 0.42 }),
      viewer.loadLayer("ref_ets_L", api.valveAssetUrl("core/ETS__01.stl"), { color: [0.15, 0.56, 0.78], alpha: 0.62, visible: true }),
      viewer.loadLayer("ref_ets_R", api.valveAssetUrl("core/ETS__03.stl"), { color: [0.15, 0.56, 0.78], alpha: 0.62, visible: true }),
    ]);
    // Ensure consistent layer order in the 3D Scene Layers panel regardless of fetch completion order
    const order = { ref_headset: 0, ref_nose_gasket: 1, ref_lens_L: 2, ref_lens_R: 3 };
    state.layerMeta.sort((a, b) => (order[a.id] ?? 99) - (order[b.id] ?? 99));
    renderLayerPanel();
    syncNoseBlockerVisibility();
    updateLensIpdPreview($("ipdAudit").value);
    viewer.setCameraPreset("iso");
  } catch (e) {
    console.error("Failed to load Valve reference assets:", e);
  }
}

// ------------------------------------------------------------ Collapsible Step-by-Step Accordion
function getVisibleStepCards() {
  return Array.from(document.querySelectorAll("[data-step-card]")).filter((c) => !c.classList.contains("hidden"));
}

function openStepCard(targetCard) {
  const cards = Array.from(document.querySelectorAll("[data-step-card]"));
  for (const c of cards) {
    c.classList.toggle("step-open", c === targetCard);
  }
  // When opening Step 3 (Landmarks & IPD Check) before a generated mesh exists, hide headset shell so face + dots are unobstructed
  if (targetCard && targetCard.id === "secLandmarks" && state.scanJobId && !state.activeJobId) {
    const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
    if (hsMeta && hsMeta.visible) {
      hsMeta.visible = false;
      if (viewer.layers.has("ref_headset")) viewer.setLayerVisible("ref_headset", false);
      renderLayerPanel();
    }
    viewer.setCameraPreset("face");
  }
  // When opening Optional Add-Ons, Hardware, or Generate, pop the Steam Frame headset & Light Blocker back into view
  if (targetCard && (targetCard.id === "secAddons" || targetCard.id === "secHardware" || targetCard.id === "secGenerate")) {
    if (state.activePick) setPickMode(null);
    const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
    if (hsMeta && !hsMeta.visible) {
      hsMeta.visible = true;
      if (viewer.layers.has("ref_headset")) {
        viewer.setLayerVisible("ref_headset", true);
        viewer.setLayerAlpha("ref_headset", 1.0);
      }
      renderLayerPanel();
    }
    syncNoseBlockerVisibility(false);
  }
}

function advanceFromStep(card) {
  if (card.id === "secFaceScan" && !state.scanJobId) {
    showToast("Fuse your face scan first to continue (or click any step header to preview options)");
    return;
  }
  if (card.id === "secLandmarks") {
    if (!state.scanJobId) {
      showToast("Upload and fuse a face scan in Step 2 first");
      openStepCard($("secFaceScan"));
      return;
    }
    if (!$("optLandmarksVerified")?.checked) {
      showToast("Verify your 3 landmark dots & IPD and check the confirmation box first");
      return;
    }
  }
  card.classList.add("step-done");
  const vis = getVisibleStepCards();
  const idx = vis.indexOf(card);
  if (idx >= 0 && idx + 1 < vis.length) {
    openStepCard(vis[idx + 1]);
    vis[idx + 1].scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else {
    card.classList.remove("step-open");
  }
  updateStepSummaryChips();
}

function updateStepSummaryChips() {
  const modeNames = {
    custom_1piece_tpu: "1-Piece TPU",
    custom_face: "Custom 2-Piece",
    stock_spacer: "Custom Spacer",
    stock_2piece: "Stock 2-Piece",
  };
  if ($("chipStepMode")) $("chipStepMode").textContent = modeNames[state.mode] || state.mode;

  const isPhoto = !!$("optPhotogrammetryScale")?.checked;
  if ($("chipStepScan")) {
    if (state.scanJobId) {
      $("chipStepScan").textContent = isPhoto ? "Fused · Photogrammetry" : "Scan fused";
    } else if (state.scanFiles.length) {
      $("chipStepScan").textContent = `${state.scanFiles.length} file(s) selected`;
    } else {
      $("chipStepScan").textContent = isPhoto ? "Photogrammetry (beta)" : "No scan yet";
    }
  }

  const lmChip = $("chipStepLandmarks");
  if (lmChip) {
    const isVerified = !!$("optLandmarksVerified")?.checked;
    if (!state.scanJobId) {
      lmChip.textContent = "Upload scan first";
      lmChip.classList.remove("warn");
    } else if (isVerified && state.lastTransform) {
      lmChip.textContent = `Verified · ${Number(state.lastTransform.measured_ipd_mm).toFixed(1)} mm IPD`;
      lmChip.classList.remove("warn");
    } else if (isVerified) {
      lmChip.textContent = "Verified";
      lmChip.classList.remove("warn");
    } else {
      lmChip.textContent = isPhoto ? "⚠ Set Known IPD" : "⚠ Verify IPD";
      lmChip.classList.add("warn");
    }
  }

  if ($("chipStepAddons")) {
    const amb = $("optEnableAmbilight").checked;
    const picks = [];
    if ($("optAmvrClearance").checked) picks.push("AMVR");
    if ($("optTundraMount").checked) picks.push("Tundra");
    if (amb && $("optLedCradles").checked) picks.push("LED");
    if (amb && $("optWireRouting").checked) picks.push("Wire");
    if (amb && $("optPodMount").checked) picks.push("Pod");
    $("chipStepAddons").textContent = picks.length ? picks.join(" + ") : "None";
  }

  if ($("chipStepHardware")) {
    const mp = $("magnetPreset").value;
    const magLbl = mp === "custom" ? `Ø${Number($("magnetD").value).toFixed(1)}` : `Ø${mp}`;
    const isSpacer = state.mode === "stock_spacer";
    const is1Piece = state.mode === "custom_1piece_tpu";
    const printLbl = state.printTarget === "mjf" ? "MJF" : state.printTarget === "both" ? "FDM+MJF" : "FDM";
    $("chipStepHardware").textContent = isSpacer
      ? `ΔZ ${Number($("spacerDz").value).toFixed(1)} mm · ${magLbl}`
      : is1Piece
        ? `${magLbl} mm`
        : `${magLbl} · ${printLbl}`;
  }
}

document.querySelectorAll("[data-step-card] .section-head").forEach((head) => {
  head.addEventListener("click", () => {
    const card = head.closest("[data-step-card]");
    const wasOpen = card.classList.contains("step-open");
    if (wasOpen) {
      card.classList.remove("step-open");
    } else {
      openStepCard(card);
    }
  });
});

document.querySelectorAll("[data-step-next]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const card = btn.closest("[data-step-card]");
    if (card) advanceFromStep(card);
  });
});

function renumberVisibleSteps() {
  let idx = 1;
  document.querySelectorAll("[data-step-card]").forEach((card) => {
    if (!card.classList.contains("hidden")) {
      const badge = card.querySelector(".step-num");
      if (badge) badge.textContent = String(idx++);
    }
  });
  // If the currently open step just got hidden (e.g., switching to Custom Spacer), keep Step 1 open
  const openCard = document.querySelector("[data-step-card].step-open");
  if (openCard && openCard.classList.contains("hidden")) {
    const vis = getVisibleStepCards();
    if (vis.length) openStepCard(vis[0]);
  }
  updateStepSummaryChips();
}

function syncConditionalControls() {
  const is1Piece = state.mode === "custom_1piece_tpu";
  const isCustom = state.mode === "custom_face" || is1Piece;
  const isSpacer = state.mode === "stock_spacer";
  const is2Piece = state.mode === "custom_face" || state.mode === "stock_2piece";
  const ambEnabled = !!$("optEnableAmbilight")?.checked;
  const hasLed = ambEnabled && !!$("optLedCradles")?.checked;
  const hasPod = ambEnabled && !!$("optPodMount")?.checked;
  const hasTundra = !!$("optTundraMount")?.checked;
  const hasBrowMount = hasPod || hasTundra;

  if ($("ambilightOptionsWrap")) $("ambilightOptionsWrap").classList.toggle("hidden", !ambEnabled);
  $("secFaceScan").classList.toggle("hidden", !isCustom);
  if ($("secLandmarks")) $("secLandmarks").classList.toggle("hidden", !isCustom);
  $("wrapCushionDepth").classList.toggle("hidden", !is2Piece);
  if ($("wrapNoseFlaps")) $("wrapNoseFlaps").classList.toggle("hidden", state.mode !== "custom_1piece_tpu");
  if ($("browMountSharedHint")) $("browMountSharedHint").classList.toggle("hidden", !(hasPod && hasTundra));

  const genBtn = $("btnGenerate");
  if (genBtn) {
    const needsScan = isCustom && !state.scanJobId;
    const needsVerify = isCustom && !!state.scanJobId && !$("optLandmarksVerified")?.checked;
    genBtn.classList.toggle("needs-scan", needsScan || needsVerify);
    genBtn.textContent = needsScan
      ? "Step 2: Prepare Face Scan →"
      : needsVerify
        ? "Step 3: Verify Landmarks & IPD →"
        : "Generate & Run 3D Audit";
  }

  $("spacerControls").classList.toggle("hidden", !isSpacer);
  $("wrapWingZShift").classList.toggle("hidden", !(isSpacer && hasLed));
  if ($("lblFrontMagnet")) {
    $("lblFrontMagnet").textContent = isSpacer ? "Front Magnet Size (6× seats, headset side)" : "Magnet Size (6× seats)";
  }
  $("wrapRearMagnet").classList.toggle("hidden", !isSpacer);
  $("customRearMagnetWrap").classList.toggle("hidden", !isSpacer || $("rearMagnetPreset").value !== "custom");
  $("wrapBrowFastener").classList.toggle("hidden", !hasBrowMount);
  const isPhoto = !!$("optPhotogrammetryScale")?.checked;
  if ($("wrapPhotogrammetryIpd")) {
    $("wrapPhotogrammetryIpd").classList.toggle("hidden", !isPhoto);
  }
  if ($("landmarkStdPrompt")) $("landmarkStdPrompt").classList.toggle("hidden", isPhoto);
  if ($("landmarkPhotoPrompt")) $("landmarkPhotoPrompt").classList.toggle("hidden", !isPhoto);
  if ($("lblIpdCheckStep")) {
    $("lblIpdCheckStep").textContent = isPhoto
      ? "2. Enter your Known IPD above & confirm scale"
      : "2. Confirm Detected IPD matches your face";
  }
  if ($("lblDetectedIpdTitle")) {
    $("lblDetectedIpdTitle").textContent = isPhoto ? "Calibrated IPD" : "Detected IPD";
  }
  if ($("lblDetectedIpdSub")) {
    $("lblDetectedIpdSub").textContent = isPhoto
      ? "Scan rescaled to match your entered Known IPD"
      : "Should match your real IPD within ~1-2 mm";
  }
  if ($("lblLandmarksVerified")) {
    $("lblLandmarksVerified").textContent = isPhoto
      ? "I placed all 3 landmark dots accurately on my face and entered my exact known IPD."
      : "I verified all 3 landmark dots on my face and confirmed the IPD looks right.";
  }

  $("customMagnetWrap").classList.toggle("hidden", $("magnetPreset").value !== "custom");
  if ($("wrapPrintTarget")) $("wrapPrintTarget").classList.toggle("hidden", is1Piece);
  if ($("wrapMjfWall")) $("wrapMjfWall").classList.toggle("hidden", is1Piece || state.printTarget === "fdm");
  $("pegControls").classList.toggle("hidden", !is2Piece);
  $("pegOptionsWrap").classList.toggle("hidden", !is2Piece);
  $("customPegDimsWrap").classList.toggle("hidden", $("pegPreset").value !== "custom");

  const scanNextBtn = $("btnScanContinue");
  if (scanNextBtn) {
    scanNextBtn.disabled = !state.scanJobId;
    scanNextBtn.title = state.scanJobId
      ? "Continue to Landmarks & IPD Check"
      : "Fuse your face scan first to continue (you can still click any step header to inspect options)";
  }
  const lmVerified = !!$("optLandmarksVerified")?.checked;
  if ($("wrapLandmarksVerified")) {
    $("wrapLandmarksVerified").classList.toggle("verified", lmVerified);
  }
  const lmNextBtn = $("btnLandmarksContinue");
  if (lmNextBtn) {
    lmNextBtn.disabled = !state.scanJobId || !lmVerified;
    lmNextBtn.title = !state.scanJobId
      ? "Fuse your face scan in Step 2 first"
      : lmVerified
        ? "Continue to Hardware & Print Outputs"
        : "Verify your 3 landmarks and check the IPD confirmation box above to continue";
  }

  const mqNote = $("meshQualityNote");
  if (mqNote) {
    const isUltra = state.meshQuality === "ultra";
    mqNote.classList.toggle("warn", isUltra);
    mqNote.innerHTML = isUltra
      ? "⚠ <b>Lower-end hardware warning:</b> Ultra-Fine roughly doubles triangle density and uses ~2–3× more RAM &amp; build time in the browser. Use <b>Standard</b> or <b>Fast</b> if your device slows down."
      : "Tip: Use <b>Fast</b> on older laptops or mobile devices; <b>Ultra-Fine</b> uses ~2–3× more RAM &amp; build time.";
  }

  // Extras group (2-Part ASA Mold is always included in Custom 2-Piece mode!)
  const showMold = state.mode === "stock_2piece";
  const showFitRing = state.mode === "custom_face";
  const showBrowText = !hasBrowMount && !isSpacer;
  $("wrapBuildMold").classList.toggle("hidden", !showMold);
  $("wrapFitRing").classList.toggle("hidden", !showFitRing);
  $("wrapBrowText").classList.toggle("hidden", !showBrowText);
  $("extrasGroup").classList.toggle("hidden", !(showMold || showFitRing || showBrowText));

  renumberVisibleSteps();
}

function setSegmented(groupId, val) {
  document.querySelectorAll(`#${groupId} .seg-btn`).forEach((b) => {
    b.classList.toggle("active", b.dataset.val === val);
  });
}

function applyModeUI(mode, applyRecommendedToggles = true) {
  state.mode = mode;
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("modeSummary").innerHTML = MODE_DESCRIPTIONS[mode] || "";

  const isSpacer = mode === "stock_spacer";

  if (applyRecommendedToggles) {
    const is1Piece = mode === "custom_1piece_tpu";
    const mp = isSpacer ? "5x2" : "5x3";
    $("magnetPreset").value = mp;
    $("magnetD").value = MAGNET_PRESETS[mp].d.toFixed(2);
    $("magnetDepth").value = MAGNET_PRESETS[mp].depth.toFixed(2);
    $("wingZShift").value = isSpacer ? "2.0" : "0.0";
    $("valWingShift").textContent = `${Number($("wingZShift").value).toFixed(1)} mm`;
    if (mode === "custom_1piece_tpu" || mode === "custom_face") {
      const sq = is1Piece ? 0.0 : 0.25;
      const tsq = is1Piece ? 0.0 : 0.25;
      const fin = is1Piece ? 0.0 : 0.50;
      const fout = is1Piece ? 1.50 : 1.75;
      $("squeezeMm").value = String(sq); $("valSqueeze").textContent = `${sq.toFixed(2)} mm`;
      $("templeSqueeze").value = String(tsq); $("valTempleSq").textContent = `${tsq.toFixed(2)} mm`;
      $("flareIn").value = String(fin); $("valFlareIn").textContent = `${fin.toFixed(2)} mm`;
      $("flareOut").value = String(fout); $("valFlareOut").textContent = `${fout.toFixed(2)} mm`;
    }
  }

  syncConditionalControls();
  syncTundraPreviewLayer();
  syncPodPreviewLayers();
  updateLiveEditorVisibility();
  syncLiveControlLabels();
}

document.querySelectorAll(".mode-btn").forEach((b) => b.addEventListener("click", () => {
  applyModeUI(b.dataset.mode, true);
  commitHistory(`Switch mode to ${b.textContent.trim().split("\n")[0]}`);
}));
if ($("optEnableAmbilight")) {
  $("optEnableAmbilight").addEventListener("change", () => {
    const on = $("optEnableAmbilight").checked;
    if (on && !$("optLedCradles")?.checked && !$("optWireRouting")?.checked && !$("optPodMount")?.checked) {
      if ($("optLedCradles")) $("optLedCradles").checked = true;
      if ($("optWireRouting")) $("optWireRouting").checked = true;
      if ($("optPodMount")) $("optPodMount").checked = true;
    }
    syncConditionalControls();
    syncPodPreviewLayers();
    commitHistory(on ? "Enable Ambilight add-ons" : "Disable Ambilight add-ons");
  });
}

const POD_AERO_PARTS = [
  { key: "base", file: "pod_base_steamframe_103030_redux_v0_5_xiao.stl?v=aero_v05", label: "Forehead Pod (Steam Aero)", rgb: [0.46, 0.53, 0.64], hex: "#64748b", alpha: 0.78 },
  { key: "lid", file: "pod_lid_logo_vents_redux_v0_5_xiao.stl?v=aero_v05", label: "Pod Aero Lid", rgb: [0.28, 0.36, 0.48], hex: "#475569", alpha: 0.88 },
  { key: "slider", file: "switch_slider_cap_redux_v0_5_xiao.stl?v=aero_v05", label: "Pod Switch Slider", rgb: [0.96, 0.62, 0.08], hex: "#f59e0b", alpha: 0.96 },
];

async function syncPodPreviewLayers() {
  const on = !!($("optEnableAmbilight")?.checked && $("optPodMount")?.checked);
  if (viewer.layers.has("gen_pod_base")) {
    for (const p of POD_AERO_PARTS) {
      const id = `gen_pod_${p.key}`;
      if (viewer.layers.has(id)) {
        viewer.setLayerVisible(id, on);
        const meta = state.layerMeta.find((x) => x.id === id);
        if (meta) meta.visible = on;
      }
    }
    renderLayerPanel();
    return;
  }
  if (on) {
    for (const p of POD_AERO_PARTS) {
      try {
        await addSceneLayer(
          `preview_pod_${p.key}`,
          api.lockedAssetUrl(p.file),
          `${p.label} (Preview)`,
          p.rgb,
          p.hex,
          { alpha: p.alpha },
        );
      } catch (_) {}
    }
  } else {
    removeLayersByPrefix("preview_pod_");
  }
}

async function syncTundraPreviewLayer() {
  const on = !!$("optTundraMount")?.checked;
  if (viewer.layers.has("gen_tundra")) {
    viewer.setLayerVisible("gen_tundra", on);
    const meta = state.layerMeta.find((x) => x.id === "gen_tundra");
    if (meta) { meta.visible = on; renderLayerPanel(); }
    return;
  }
  if (on) {
    try {
      await addSceneLayer(
        "preview_tundra",
        api.lockedAssetUrl("tundra_brow_mount_steamframe.stl"),
        "Tundra Tracker Mount (Preview)",
        [0.0, 0.77, 0.63],
        "#00c5a0",
        { alpha: 0.90 },
      );
    } catch (_) {}
  } else {
    removeLayersByPrefix("preview_tundra");
  }
}

["optLedCradles", "optWireRouting", "optPodMount", "optTundraMount", "optBuildMold", "optFitRing", "optAmvrClearance", "optAutoOrient", "optFlatPrintFace"].forEach((id) => {
  const el = $(id);
  if (!el) return;
  el.addEventListener("change", () => {
    syncConditionalControls();
    if (id === "optTundraMount") syncTundraPreviewLayer();
    if (id === "optPodMount") syncPodPreviewLayers();
    commitHistory("Toggle option");
  });
});
$("pegCount").addEventListener("change", () => commitHistory("Change peg count"));
["magnetD", "magnetDepth", "rearMagnetD", "rearMagnetDepth", "pegNeckD", "pegHeadD", "pegNeckLen", "pegHeadLen", "browText"].forEach((id) => {
  $(id).addEventListener("change", () => commitHistory("Edit value"));
});

document.querySelectorAll("#segPrintTarget .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.printTarget = b.dataset.val;
    setSegmented("segPrintTarget", state.printTarget);
    syncConditionalControls();
    commitHistory(`Print target → ${b.textContent}`);
  });
});
document.querySelectorAll("#segFitTolerance .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.fitTolerance = b.dataset.val;
    setSegmented("segFitTolerance", state.fitTolerance);
    commitHistory(`Fit tolerance → ${b.textContent}`);
  });
});
document.querySelectorAll("#segMeshQuality .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.meshQuality = b.dataset.val;
    setSegmented("segMeshQuality", state.meshQuality);
    syncConditionalControls();
    commitHistory(`Mesh quality → ${b.textContent}`);
  });
});
document.querySelectorAll("#segBrowFastener .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.browFastener = b.dataset.val;
    setSegmented("segBrowFastener", state.browFastener);
    commitHistory(`Brow fastener → ${b.textContent}`);
  });
});
document.querySelectorAll("#segPegMode .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.pegMode = b.dataset.val;
    setSegmented("segPegMode", state.pegMode);
    syncConditionalControls();
    commitHistory(`Attachment → ${b.textContent}`);
  });
});

$("magnetPreset").addEventListener("change", () => {
  const p = MAGNET_PRESETS[$("magnetPreset").value];
  if (p) { $("magnetD").value = p.d.toFixed(2); $("magnetDepth").value = p.depth.toFixed(2); }
  syncConditionalControls();
  commitHistory("Change magnet size");
});
$("rearMagnetPreset").addEventListener("change", () => {
  const p = MAGNET_PRESETS[$("rearMagnetPreset").value];
  if (p) { $("rearMagnetD").value = p.d.toFixed(2); $("rearMagnetDepth").value = p.depth.toFixed(2); }
  syncConditionalControls();
  commitHistory("Change rear magnet size");
});
$("pegPreset").addEventListener("change", () => {
  const p = PEG_PRESETS[$("pegPreset").value];
  if (p) {
    $("pegNeckD").value = p.neck_d.toFixed(2);
    $("pegNeckLen").value = p.neck_len.toFixed(2);
    $("pegHeadD").value = p.head_d.toFixed(2);
    $("pegHeadLen").value = p.head_len.toFixed(2);
  }
  syncConditionalControls();
  commitHistory("Change peg preset");
});

// Sliders live labels + clean 1-step Undo commit on release ('change')
const bindSlider = (id, valId, fmt, onChange = null) => {
  const el = $(id);
  const update = () => {
    $(valId).textContent = fmt(Number(el.value));
    if (onChange) onChange(Number(el.value));
  };
  el.addEventListener("input", update);
  el.addEventListener("change", () => commitHistory(`Adjust ${id}`));
  update();
};
let solvingTightFit = false;
async function runAutoSnugTight(showNotification = true) {
  if (!state.scanJobId || !state.landmarks) return;
  if (!$("optAutoSnugTight") || !$("optAutoSnugTight").checked) return;
  if (solvingTightFit) return;
  solvingTightFit = true;
  const pill = $("liveStatusPill");
  if (pill) {
    pill.textContent = "Solving Tight Fit...";
    pill.className = "live-pill busy";
  }
  try {
    const res = await api.solveTightFit({
      scan_job_id: state.scanJobId,
      landmarks: state.landmarks,
      config: buildConfigFromUI(),
    });
    if (res && Number.isFinite(Number(res.eye_relief_mm))) {
      const erStr = Number(res.eye_relief_mm).toFixed(1);
      $("eyeRelief").value = erStr;
      $("valEyeRelief").textContent = `${erStr} mm`;
      await updateFaceTransformPreview();
      scheduleLiveCushionPreview(true);
      syncDownloadDirtyState();
      if (showNotification) {
        const lc = res.lens_clear_mm != null ? ` (+${Number(res.lens_clear_mm).toFixed(1)} mm lens clear)` : "";
        showToast(`Auto-Snugness: Tight → Eye Relief ${erStr} mm${lc}`);
      }
    }
  } catch (err) {
    console.error("Auto-Snugness Tight failed:", err);
    if (showNotification) showToast(`Auto-Snugness error: ${err.message}`);
  } finally {
    solvingTightFit = false;
  }
}

bindSlider("ipdAudit", "valIpdAudit", (v) => `${v.toFixed(1)} mm`, (v) => { updateLensIpdPreview(v); updateStepSummaryChips(); });
$("ipdAudit").addEventListener("change", () => { if ($("optAutoSnugTight")?.checked) runAutoSnugTight(false); });
bindSlider("eyeRelief", "valEyeRelief", (v) => `${v.toFixed(1)} mm`, () => {
  if (!solvingTightFit && $("optAutoSnugTight")?.checked) $("optAutoSnugTight").checked = false;
  updateFaceTransformPreview();
  scheduleLiveCushionPreview();
});
bindSlider("facePitch", "valFacePitch", (v) => `${v.toFixed(1)}°`, () => { updateFaceTransformPreview(); scheduleLiveCushionPreview(); });
$("facePitch").addEventListener("change", () => { if ($("optAutoSnugTight")?.checked) runAutoSnugTight(false); });
bindSlider("shiftX", "valShiftX", (v) => v.toFixed(1), () => { updateFaceTransformPreview(); scheduleLiveCushionPreview(); });
$("shiftX").addEventListener("change", () => { if ($("optAutoSnugTight")?.checked) runAutoSnugTight(false); });
bindSlider("shiftY", "valShiftY", (v) => v.toFixed(1), () => { updateFaceTransformPreview(); scheduleLiveCushionPreview(); });
$("shiftY").addEventListener("change", () => { if ($("optAutoSnugTight")?.checked) runAutoSnugTight(false); });
bindSlider("shiftZ", "valShiftZ", (v) => v.toFixed(1), () => { updateFaceTransformPreview(); scheduleLiveCushionPreview(); });
if ($("optAutoSnugTight")) {
  $("optAutoSnugTight").addEventListener("change", () => {
    if ($("optAutoSnugTight").checked) {
      runAutoSnugTight(true).then(() => commitHistory("Enable Auto-Snugness: Tight"));
    } else {
      commitHistory("Disable Auto-Snugness: Tight");
    }
  });
}
if ($("optAmvrClearance")) {
  $("optAmvrClearance").addEventListener("change", () => {
    if ($("optAutoSnugTight")?.checked) runAutoSnugTight(true);
  });
}
bindSlider("spacerDz", "valSpacerDz", (v) => `${v.toFixed(1)} mm`, () => updateStepSummaryChips());
bindSlider("wingZShift", "valWingShift", (v) => `${v.toFixed(1)} mm`);
bindSlider("cushionTarget", "valCushTarget", (v) => `${v.toFixed(1)} mm`, () => scheduleLiveCushionPreview());
if ($("mjfWallMm")) bindSlider("mjfWallMm", "valMjfWall", (v) => `${v.toFixed(1)} mm`);

// Live Cushion Tuner controls (single source of truth inside the floating tuner!)
const LIVE_COMFORT_SLIDERS = [
  { id: "surfaceSmoothness", valId: "valSmoothness", fmt: (v) => `${Math.round(v)}%` },
  { id: "symmetryBlend", valId: "valSymmetry", fmt: (v) => `${Math.round(v)}%` },
  { id: "squeezeMm", valId: "valSqueeze", fmt: (v) => `${v.toFixed(2)} mm` },
  { id: "templeSqueeze", valId: "valTempleSq", fmt: (v) => `${v.toFixed(2)} mm` },
  { id: "flareIn", valId: "valFlareIn", fmt: (v) => v.toFixed(2) },
  { id: "flareOut", valId: "valFlareOut", fmt: (v) => v.toFixed(2) },
  { id: "edgeRound", valId: "valEdgeRound", fmt: (v) => v.toFixed(2) },
];

function syncLiveControlLabels() {
  for (const s of LIVE_COMFORT_SLIDERS) {
    const el = $(s.id);
    if (el) $(s.valId).textContent = s.fmt(Number(el.value));
  }
  highlightMatchingMaterialPreset();
}

function setLiveTab(tab) {
  document.querySelectorAll("[data-live-tab]").forEach((b) => b.classList.toggle("active", b.dataset.liveTab === tab));
  $("livePaneCushion").classList.toggle("hidden", tab !== "cushion");
  $("livePanePosition").classList.toggle("hidden", tab !== "position");
}

document.querySelectorAll("[data-live-tab]").forEach((btn) => {
  btn.addEventListener("click", () => setLiveTab(btn.dataset.liveTab));
});

function highlightMatchingMaterialPreset() {
  const sq = Number($("squeezeMm").value);
  const tsq = Number($("templeSqueeze").value);
  const fin = Number($("flareIn").value);
  const fout = Number($("flareOut").value);
  const er = Number($("edgeRound").value);
  const sm = Number($("surfaceSmoothness").value) / 100.0;
  document.querySelectorAll("[data-mat-preset]").forEach((btn) => {
    const mp = MATERIAL_PRESETS[btn.dataset.matPreset];
    const match = mp
      && Math.abs(sq - mp.squeeze_mm) < 0.05
      && Math.abs(tsq - mp.temple_squeeze_mm) < 0.05
      && Math.abs(fin - mp.flare_in_mm) < 0.05
      && Math.abs(fout - mp.flare_out_mm) < 0.05
      && Math.abs(er - mp.edge_round_mm) < 0.05
      && Math.abs(sm - mp.surface_smoothness) < 0.03;
    btn.classList.toggle("active", !!match);
  });
}

function updateLiveEditorVisibility() {
  const isCustom = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
  const hasRenderedResult = !!(state.activeJobId && state.lastAudit);
  $("liveEditorCard").classList.toggle("hidden", !(isCustom && hasRenderedResult));
  $("auditDrawer").classList.toggle("hidden", !hasRenderedResult);
}

function scheduleLiveCushionPreview(immediate = false) {
  const isCustom = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
  if (!isCustom || !state.activeJobId || !state.lastAudit) return;
  if (state.restoringHistory) return;
  state.livePreviewDirty = true;
  $("btnApplyLive").classList.remove("hidden");
  syncDownloadDirtyState();
  clearTimeout(state.livePreviewTimer);
  const pill = $("liveStatusPill");
  pill.textContent = "Updating...";
  pill.className = "live-pill busy";
  state.livePreviewTimer = setTimeout(() => runLiveCushionPreview(), immediate ? 10 : 85);
}

function updateLiveHairWarning(isWarn, pct) {
  const box = $("liveHairWarning");
  const pctEl = $("liveHairPct");
  if (!box) return;
  if (isWarn) {
    if (pctEl) pctEl.textContent = `~${Math.round(Number(pct) || 0)}%`;
    box.classList.remove("hidden");
  } else {
    box.classList.add("hidden");
  }
}

async function runLiveCushionPreview() {
  const isCustom = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
  if (!isCustom || (!state.scanJobId && !state.activeJobId)) return;
  const seq = ++state.livePreviewSeq;
  if (state.livePreviewAbort) state.livePreviewAbort.abort();
  const ctrl = new AbortController();
  state.livePreviewAbort = ctrl;
  const pill = $("liveStatusPill");
  try {
    const { stl: buf, elapsed_ms: ms, hair_warning, hair_coverage_pct } = await api.previewCushion({
      config: buildConfigFromUI(),
      scan_job_id: state.scanJobId,
      job_id: state.activeJobId,
      landmarks: state.landmarks,
    }, ctrl.signal);
    if (seq !== state.livePreviewSeq) return; // Superseded by a newer slider value
    updateLiveHairWarning(hair_warning, hair_coverage_pct);

    const is1Piece = state.mode === "custom_1piece_tpu";
    viewer.setLayerSTLBuffer("gen_live_preview", buf, {
      color: is1Piece ? [0.22, 0.78, 0.65] : [0.95, 0.65, 0.22],
      alpha: 0.94,
      visible: true,
    });
    syncNoseBlockerVisibility(false);
    // Temporarily hide stale generated cushion/gasket while live preview is active
    for (const lm of state.layerMeta) {
      if (lm.id === "gen_gasket_1piece_tpu" || lm.id === "gen_cushion") {
        viewer.setLayerVisible(lm.id, false);
      }
    }
    state.livePreviewDirty = true;
    $("btnApplyLive").classList.remove("hidden");
    syncDownloadDirtyState();
    pill.textContent = `Live · ${Math.round(Number(ms) || 0)} ms`;
    pill.className = "live-pill dirty";
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Live preview failed:", err);
    pill.textContent = "Preview err";
    pill.className = "live-pill";
  }
}

for (const s of LIVE_COMFORT_SLIDERS) {
  const el = $(s.id);
  el.addEventListener("input", () => {
    $(s.valId).textContent = s.fmt(Number(el.value));
    highlightMatchingMaterialPreset();
    scheduleLiveCushionPreview();
  });
  el.addEventListener("change", () => commitHistory(`Adjust ${s.id}`));
}
syncLiveControlLabels();

$("optHairlineGuard").addEventListener("change", (e) => {
  commitHistory(e.target.checked ? "Enable Hairline Guard" : "Disable Hairline Guard");
  scheduleLiveCushionPreview(true);
});
if ($("optNoseFlaps")) {
  $("optNoseFlaps").addEventListener("change", (e) => {
    commitHistory(e.target.checked ? "Enable Integrated Light Blocker" : "Disable Integrated Light Blocker");
    scheduleLiveCushionPreview(true);
  });
}

document.querySelectorAll("[data-mat-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mp = MATERIAL_PRESETS[btn.dataset.matPreset];
    if (!mp) return;
    $("squeezeMm").value = String(mp.squeeze_mm);
    $("templeSqueeze").value = String(mp.temple_squeeze_mm);
    $("flareIn").value = String(mp.flare_in_mm);
    $("flareOut").value = String(mp.flare_out_mm);
    $("edgeRound").value = String(mp.edge_round_mm);
    $("surfaceSmoothness").value = String(Math.round(mp.surface_smoothness * 100));
    syncLiveControlLabels();
    commitHistory(`Preset: ${mp.label}`);
    showToast(`Applied ${mp.label} comfort preset`);
    scheduleLiveCushionPreview(true);
  });
});

$("liveEditorHeader").addEventListener("click", (e) => {
  if (e.target.closest("#btnApplyLive")) return;
  const collapsed = $("liveEditorBody").classList.toggle("collapsed");
  $("liveToggleLbl").textContent = collapsed ? "▲ Tune" : "▼ Hide";
});
$("btnApplyLive").addEventListener("click", (e) => {
  e.stopPropagation();
  runGenerate();
});

// ------------------------------------------------------------ Multi-Scan Upload & Fusion
const dz = $("dropzone");
const fileInput = $("scanFileInput");
// iOS/iPadOS & Android file pickers grey out .ply/.stl/.glb when an accept=".ply,..." filter is set
// because mobile OS UTType/MIME registries rarely map 3D mesh extensions. Only apply accept on desktop!
if (!IS_MOBILE_OS) {
  fileInput.setAttribute("accept", ".ply,.obj,.stl,.glb,.gltf");
} else {
  if ($("dropzoneLimitsLine")) {
    $("dropzoneLimitsLine").innerHTML =
      `Max upload (mobile): <b>up to ${MAX_SCAN_FILES} scans</b> (<b>${MAX_SCAN_TOTAL_LABEL}</b> total, <b>${MAX_SINGLE_SCAN_MB} MB</b>/file)<br><span style="color:#8fd9cc;">Need more? Open on desktop for up to 25 scans (1 GB total, 250 MB/file).</span>`;
  }
  if ($("welcomeLimitsLine")) {
    $("welcomeLimitsLine").innerHTML =
      `<strong style="font-weight:800; color:#ffffff;">Mobile upload limits:</strong> up to <strong style="font-weight:800; color:#ffffff;">${MAX_SCAN_FILES} scans</strong> (<strong style="font-weight:800; color:#ffffff;">${MAX_SINGLE_SCAN_MB} MB</strong> per file, <strong style="font-weight:800; color:#ffffff;">${MAX_SCAN_TOTAL_LABEL}</strong> total) in <code>.ply</code>, <code>.obj</code>, <code>.stl</code>, <code>.glb</code>, or <code>.gltf</code>.<br><span style="color:#8fd9cc; font-weight:600;">Tip: Open on desktop for higher limits (up to 25 scans, 250 MB/file, 1 GB total).</span>`;
  }
}
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dz.classList.remove("dragover");
  hideGlobalDropOverlay();
  setSelectedScans(Array.from(e.dataTransfer.files));
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length > 0) {
    setSelectedScans(Array.from(fileInput.files));
    fileInput.value = "";
  }
});

// Window-wide drag-and-drop: dropping face scan file(s) anywhere in the window loads them into Step 2
let globalDragDepth = 0;
function hasDraggedFiles(e) {
  const types = e.dataTransfer && e.dataTransfer.types;
  if (!types) return false;
  return Array.from(types).includes("Files");
}
function hideGlobalDropOverlay() {
  globalDragDepth = 0;
  if ($("globalDropOverlay")) $("globalDropOverlay").classList.remove("show");
  dz.classList.remove("dragover");
}
window.addEventListener("dragenter", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  globalDragDepth++;
  if ($("globalDropOverlay")) $("globalDropOverlay").classList.add("show");
});
window.addEventListener("dragover", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
});
window.addEventListener("dragleave", (e) => {
  if (!hasDraggedFiles(e)) return;
  globalDragDepth = Math.max(0, globalDragDepth - 1);
  if (globalDragDepth === 0) hideGlobalDropOverlay();
});
window.addEventListener("drop", (e) => {
  if (!hasDraggedFiles(e)) return;
  e.preventDefault();
  hideGlobalDropOverlay();
  const files = Array.from((e.dataTransfer && e.dataTransfer.files) || []);
  if (!files.length) return;
  if ($("welcomeModal") && $("welcomeModal").classList.contains("show")) {
    closeWelcomeModal();
  }
  if (state.mode !== "custom_1piece_tpu" && state.mode !== "custom_face") {
    applyModeUI("custom_1piece_tpu");
  }
  if (isMobileViewport() && $("appLayout")?.dataset.mobileView === "viewer") {
    setMobileView("split");
  }
  if ($("secFaceScan")) {
    openStepCard($("secFaceScan"));
    $("secFaceScan").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  setSelectedScans(files);
  if (state.scanFiles.length > 0) {
    showToast(`Loaded ${state.scanFiles.length} face scan${state.scanFiles.length > 1 ? "s" : ""} - click Prepare Facial Scan(s)`);
  }
});
window.addEventListener("blur", hideGlobalDropOverlay);

function setSelectedScans(files) {
  const valid = [];
  let totalBytes = 0;
  for (const f of files || []) {
    const ext = (f.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED_SCAN_EXTS.has(ext)) {
      alert(`Unsupported file "${f.name}". Please upload .ply, .obj, .stl, .glb, or .gltf face scans.`);
      return;
    }
    const sz = f.size || 0;
    const mobileTip = IS_MOBILE_OS ? " Open on desktop to upload larger scans (up to 250 MB/file, 1 GB total)." : "";
    if (sz > MAX_SINGLE_SCAN_BYTES) {
      alert(`"${f.name}" is ${(sz / (1024 * 1024)).toFixed(0)} MB (max ${MAX_SINGLE_SCAN_MB} MB per individual scan on ${IS_MOBILE_OS ? "mobile" : "desktop"}). Please decimate or export as binary .ply.${mobileTip}`);
      return;
    }
    totalBytes += sz;
    valid.push(f);
  }
  const mobileTip = IS_MOBILE_OS ? " Open on desktop to upload up to 25 scans (1 GB total)." : "";
  if (valid.length > MAX_SCAN_FILES) {
    alert(`Too many scan files (${valid.length}). Please select up to ${MAX_SCAN_FILES} scans at a time.${mobileTip}`);
    return;
  }
  if (totalBytes > MAX_SCAN_TOTAL_BYTES) {
    alert(`Selected scans total ${(totalBytes / (1024 * 1024)).toFixed(0)} MB (max ${MAX_SCAN_TOTAL_LABEL} total). Please select fewer scans.${mobileTip}`);
    return;
  }
  state.scanFiles = valid;
  $("scanFileList").textContent = valid.length
    ? `${valid.length} scan(s): ${valid.map((f) => f.name).join(", ")}`
    : "No scans selected (.ply / .obj / .stl / .glb)";
  $("btnFuseScans").disabled = valid.length === 0;
  updateStepSummaryChips();
}

function setProgress(show, stage, pct) {
  $("progressWrap").classList.toggle("show", show);
  $("progressStage").textContent = stage || "";
  $("progressPct").textContent = `${Math.round(pct || 0)}%`;
  $("progressFill").style.width = `${Math.max(0, Math.min(100, pct || 0))}%`;
}

const webcamScanner = new WebcamFaceScanner(api, {
  onComplete: async ({ scan_job_id, report, all_fits }) => {
    // Forehead card or entered IPD already outputs true millimeters -> keep photogrammetry override off unless uncalibrated
    const photoChk = $("optPhotogrammetryScale");
    if (photoChk && report?.webcam) {
      const calibrated = !!(report.webcam.card_used || report.webcam.known_ipd_mm);
      photoChk.checked = !calibrated;
    }
    if (Array.isArray(all_fits) && all_fits.length) {
      state.webcamFits = all_fits;
    } else if (report?.webcam?.fit_params) {
      if (!Array.isArray(state.webcamFits)) state.webcamFits = [];
      state.webcamFits.push(report.webcam.fit_params);
    }
    state.scanJobId = scan_job_id;
    await applyScanFusionResult(scan_job_id, report);
  },
  onClose: (reason) => {
    if (reason) showToast(reason);
  },
});

$("btnOpenWebcamScanner")?.addEventListener("click", () => {
  state.webcamFits = [];
  webcamScanner.open([]);
});

$("btnAddWebcamScan")?.addEventListener("click", () => {
  const prev = Array.isArray(state.webcamFits) ? state.webcamFits : [];
  webcamScanner.open(prev);
});

$("btnClearWebcamScans")?.addEventListener("click", () => {
  state.webcamFits = [];
  renderWebcamMultiScanChips(null);
  showToast("Cleared saved webcam scans - next scan starts fresh.");
});

function renderWebcamMultiScanChips(rep) {
  const box = $("wcMultiScanBox");
  const chips = $("wcMultiScanChips");
  const addBtn = $("btnAddWebcamScan");
  const clrBtn = $("btnClearWebcamScans");
  if (!box || !chips) return;
  const wc = rep?.webcam;
  if (!wc) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  const fits = Array.isArray(state.webcamFits) ? state.webcamFits : [];
  const ms = wc.multi_scan;
  const outliers = new Set(ms?.outlier_indices || []);
  let html = fits.map((f, i) => {
    const cls = outliers.has(i) ? "wc-avg-chip outlier" : "wc-avg-chip";
    const tip = outliers.has(i) ? "Excluded outlier" : `${f.quality_grade || "ok"}`;
    return `<span class="${cls}" title="${escapeHtml(tip)}">Scan #${i + 1}: ${Number(f.solved_ipd_mm).toFixed(1)} mm</span>`;
  }).join("");
  if (ms && ms.count >= 2) {
    html += `<span class="wc-avg-chip avg">Avg: ${Number(ms.avg_ipd_mm).toFixed(1)} mm (Δ${Number(ms.ipd_spread_mm).toFixed(1)})</span>`;
  }
  chips.innerHTML = html;
  if (addBtn) {
    addBtn.textContent = fits.length >= 1
      ? `➕ Add Scan #${fits.length + 1} to Average`
      : "➕ Add Another Scan to Average";
  }
  if (clrBtn) {
    clrBtn.classList.toggle("hidden", fits.length < 2);
  }
}

$("btnDownloadFaceScan")?.addEventListener("click", async () => {
  if (!state.scanJobId) return;
  try {
    const url = await api.getScanFileUrl(state.scanJobId, "fused_face_native.ply");
    const a = document.createElement("a");
    a.href = url;
    a.download = "steam_frame_webcam_face_scan.ply";
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (err) {
    alert(`Could not download face scan: ${err.message}`);
  }
});

$("btnFuseScans").addEventListener("click", async () => {
  state.webcamFits = [];
  if (!state.scanFiles.length) return;
  $("btnFuseScans").disabled = true;
  setProgress(true, "Loading face scan(s)...", 5);
  try {
    const { scan_job_id, report } = await api.uploadAndFuseScans(
      state.scanFiles,
      {
        unit_mode: $("scanUnitMode").value,
        orientation: $("scanOrientation").value,
        fusion_method: $("scanFusionMethod").value,
      },
      (stage, pct) => setProgress(true, stage, pct),
    );
    state.scanJobId = scan_job_id;
    await applyScanFusionResult(scan_job_id, report);
  } catch (err) {
    alert(`Face scan fusion error: ${err.message}`);
    setProgress(false, "", 0);
  } finally {
    $("btnFuseScans").disabled = false;
  }
});

async function applyScanFusionResult(scanId, rep) {
  setProgress(false, "", 0);
  state.landmarks = structuredClone(rep.landmarks_auto);
  const ss = rep.sweet_spot_auto || null;
  state.sweetSpot = ss;
  state.basePitchDeg = ss && Number.isFinite(Number(ss.base_pitch_deg)) ? Number(ss.base_pitch_deg) : 0.0;
  $("facePitch").value = "0";
  if ($("valFacePitch")) $("valFacePitch").textContent = "0.0°";
  if (ss && Number.isFinite(Number(ss.recommended_eye_relief_mm)) && Number(ss.recommended_eye_relief_mm) > Number($("eyeRelief").value)) {
    $("eyeRelief").value = Number(ss.recommended_eye_relief_mm).toFixed(1);
    if ($("valEyeRelief")) $("valEyeRelief").textContent = `${Number($("eyeRelief").value).toFixed(1)} mm`;
  }
  updateSweetSpotReadout(ss);
  if ($("scanAlignStatus")) $("scanAlignStatus").classList.remove("hidden");
  if ($("landmarksNeedScan")) $("landmarksNeedScan").classList.add("hidden");
  $("fusionStats").classList.remove("hidden");
  if ($("optLandmarksVerified")) $("optLandmarksVerified").checked = false;
  if ($("secLandmarks")) $("secLandmarks").classList.remove("step-done");
  if (rep.webcam) {
    const wc = rep.webcam;
    const ms = wc.multi_scan;
    const cardParts = [];
    if (wc.card_est_ipd_mm != null) cardParts.push(`Card Est ${wc.card_est_ipd_mm} mm`);
    if (wc.card_tilt_deg != null) cardParts.push(`tilt ${wc.card_tilt_deg}°`);
    if (wc.global_scale != null) cardParts.push(`scale ${wc.global_scale}×`);
    const cardSuffix = cardParts.length ? ` | ${cardParts.join(", ")}` : "";
    const avgPrefix = ms && ms.count >= 2
      ? `${ms.inliers}/${ms.count} scans avg (Δ${ms.ipd_spread_mm} mm) • `
      : "";
    $("statIcp").textContent = `${avgPrefix}Webcam 3D (${wc.n_views} views, HFOV ${wc.hfov_solved_deg}°, ${wc.landmark_rms_px}px RMS${cardSuffix})`;
    if (wc.warnings && wc.warnings.length) {
      showToast(`Webcam scan ready - note: ${wc.warnings[0]}`);
    } else if (ms && ms.count >= 2) {
      showToast(`Averaged ${ms.inliers}/${ms.count} webcam scans! IPD ${wc.solved_ipd_mm} mm (spread ${ms.ipd_spread_mm} mm)`);
    } else {
      showToast(`Webcam 3D scan complete! IPD ${wc.solved_ipd_mm} mm (Card Est ${wc.card_est_ipd_mm ?? "-"} mm, scale ${wc.global_scale ?? "-"}×)`);
    }
  } else if (rep.icp && rep.icp.length > 1) {
    const rmses = rep.icp.filter((x) => x.role === "aligned").map((x) => `${x.rmse_mm}mm`);
    $("statIcp").textContent = `${rep.icp.length} scans fused (RMSE ${rmses.join(", ")})`;
  } else {
    $("statIcp").textContent = `1 scan (${rep.scans[0].detected_unit}, ${rep.fused_tris.toLocaleString()} tris)`;
  }
  renderWebcamMultiScanChips(rep);
  if ($("btnDownloadFaceScan")) {
    $("btnDownloadFaceScan").classList.toggle("hidden", !rep.webcam);
  }
  const faceUrl = await api.getScanFileUrl(scanId, "fused_face_preview.ply");
  await addSceneLayer("face_preview", faceUrl, "Fused Face Scan", [0.85, 0.74, 0.68], "#e2b8a3", { pickable: true, alpha: 1.0, format: "ply" });
  // Auto-hide the Steam Frame headset shell after face fusion so the face scan & landmark dots are unobstructed
  const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
  if (hsMeta) hsMeta.visible = false;
  if (viewer.layers.has("ref_headset")) viewer.setLayerVisible("ref_headset", false);
  renderLayerPanel();
  syncConditionalControls();
  setViewTab("align");
  await updateFaceTransformPreview();
  updateLiveEditorVisibility();
  state.lastSnapshot = takeSnapshot();
  viewer.setCameraPreset("face");
  // Mark Step 2 done & auto-advance directly into focused Step 3: Landmarks & IPD Check
  if ($("secFaceScan")) $("secFaceScan").classList.add("step-done");
  if ($("secLandmarks") && !$("secLandmarks").classList.contains("hidden")) {
    openStepCard($("secLandmarks"));
    $("secLandmarks").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  updateStepSummaryChips();
}

async function pollScanFusion(scanId) {
  while (true) {
    const d = await api.getScanStatus(scanId);
    setProgress(true, d.stage, d.progress);
    if (d.status === "error") throw new Error(d.error || "Fusion failed");
    if (d.status === "done") {
      await applyScanFusionResult(scanId, d.report);
      break;
    }
    await new Promise((res) => setTimeout(res, 500));
  }
}

function setPickMode(which) {
  const wasPicking = !!state.activePick;
  state.activePick = which;
  viewer.pickEnabled = !!which;
  $("glCanvas").classList.toggle("picking", !!which);
  document.querySelectorAll(".btn-pick").forEach((b) => b.classList.toggle("active", b.dataset.pick === which));
  const banner = $("pickBanner");
  if (which) {
    if (isMobileViewport() && !wasPicking) {
      state.mobileViewBeforePick = $("appLayout")?.dataset.mobileView || "split";
      setMobileView("viewer");
      requestAnimationFrame(() => viewer.setCameraPreset("face"));
    }
    // Hide EVERY layer except the face scan while editing landmarks so nothing obstructs clicks!
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 1.0);
    for (const lm of state.layerMeta) {
      viewer.setLayerVisible(lm.id, lm.id === "face_preview");
    }
    viewer.setLayerVisible("ref_ets_L", false);
    viewer.setLayerVisible("ref_ets_R", false);
    syncNoseBlockerVisibility(true);
    if (state.lastTransform) {
      viewer.setMarker("m_pL", state.lastTransform.pupil_L_headset, [0.0, 0.9, 1.0], 1.45);
      viewer.setMarker("m_pR", state.lastTransform.pupil_R_headset, [0.2, 0.95, 0.45], 1.45);
      viewer.setMarker("m_nose", state.lastTransform.nose_tip_headset, [1.0, 0.72, 0.15], 1.65);
    }
    const mid = LANDMARK_MARKER_IDS[which];
    if (mid) viewer.pulseMarker(mid, 3); // Breathe 3 times so it's unmistakable which dot you're editing!
    const names = { pupil_L: "Left Pupil (cyan)", pupil_R: "Right Pupil (green)", nose_tip: "Nose Tip (amber)" };
    banner.textContent = isMobileViewport()
      ? `Tap directly on the 3D face to set ${names[which]}`
      : `Click directly on the 3D face scan to set ${names[which]}`;
    banner.classList.add("show");
  } else {
    banner.classList.remove("show");
    // Restore layers cleanly once landmark editing ends!
    const hasGen = state.layerMeta.some((lm) => lm.id.startsWith("gen_") && lm.visible);
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", hasGen ? 0.45 : 1.0);
    for (const lm of state.layerMeta) viewer.setLayerVisible(lm.id, lm.visible);
    const lL = state.layerMeta.find((x) => x.id === "ref_lens_L");
    const lR = state.layerMeta.find((x) => x.id === "ref_lens_R");
    viewer.setLayerVisible("ref_ets_L", lL ? lL.visible : true);
    viewer.setLayerVisible("ref_ets_R", lR ? lR.visible : true);
    syncNoseBlockerVisibility(false);
    if (isMobileViewport() && wasPicking && state.mobileViewBeforePick) {
      setMobileView(state.mobileViewBeforePick);
      state.mobileViewBeforePick = null;
    }
  }
}

document.querySelectorAll(".btn-pick").forEach((b) => {
  b.addEventListener("click", () => {
    const target = b.dataset.pick;
    setPickMode(state.activePick === target ? null : target);
  });
});

function updateSweetSpotReadout(ss) {
  const el = $("statSweetSpot");
  if (!el) return;
  if (!ss || !Number.isFinite(Number(ss.brow_depth_mm)) || !Number.isFinite(Number(ss.cheek_depth_mm))) {
    el.textContent = "Auto-leveled";
    return;
  }
  el.textContent = `${Number(ss.brow_depth_mm).toFixed(1)} / ${Number(ss.cheek_depth_mm).toFixed(1)} mm`;
}

async function updateFaceTransformPreview(opts = {}) {
  if (!state.landmarks) return;
  const usePhotoScale = !!($("optPhotogrammetryScale") && $("optPhotogrammetryScale").checked);
  const knownIpd = usePhotoScale ? Number($("knownIpdMm").value) : null;
  const solveSweetSpot = !!opts.solveSweetSpot;
  try {
    const d = await api.previewFaceTransform({
      scan_job_id: state.scanJobId || null,
      solve_sweet_spot: solveSweetSpot,
      base_pitch_deg: state.basePitchDeg,
      pupil_L: state.landmarks.pupil_L,
      pupil_R: state.landmarks.pupil_R,
      nose_tip: state.landmarks.nose_tip,
      eye_relief_mm: Number($("eyeRelief").value),
      face_pitch_deg: Number($("facePitch").value),
      shift_xyz: [Number($("shiftX").value), Number($("shiftY").value), Number($("shiftZ").value)],
      known_ipd_mm: knownIpd && Number.isFinite(knownIpd) && knownIpd >= 48 && knownIpd <= 82 ? knownIpd : null,
    });
    state.lastTransform = d;
    if (d.sweet_spot) {
      state.sweetSpot = d.sweet_spot;
      state.basePitchDeg = Number(d.sweet_spot.base_pitch_deg || 0.0);
      updateSweetSpotReadout(d.sweet_spot);
    } else if (d.base_pitch_deg != null) {
      state.basePitchDeg = Number(d.base_pitch_deg);
    }
    $("statIpd").textContent = `${d.measured_ipd_mm.toFixed(1)} mm`;
    $("statNose").textContent = `${d.nose_to_lens_plane_mm.toFixed(1)} mm`;
    if ($("statIpdScale")) {
      const sf = Number(d.ipd_scale_factor ?? 1.0);
      $("statIpdScale").textContent = `×${sf.toFixed(3)}`;
    }
    if ($("liveStatIpd")) $("liveStatIpd").textContent = `${d.measured_ipd_mm.toFixed(1)} mm`;
    if ($("liveStatNose")) $("liveStatNose").textContent = `${d.nose_to_lens_plane_mm.toFixed(1)} mm`;
    const clampedIpd = Math.round(Math.min(72, Math.max(58, d.measured_ipd_mm)) * 2) / 2;
    $("ipdAudit").value = clampedIpd.toFixed(1);
    $("valIpdAudit").textContent = `${clampedIpd.toFixed(1)} mm`;
    updateLensIpdPreview(clampedIpd);
    updateStepSummaryChips();
    viewer.setLayerTransform("face_preview", d.transform_4x4);
    viewer.setMarker("m_pL", d.pupil_L_headset, [0.0, 0.9, 1.0], 1.45);
    viewer.setMarker("m_pR", d.pupil_R_headset, [0.2, 0.95, 0.45], 1.45);
    viewer.setMarker("m_nose", d.nose_tip_headset, [1.0, 0.72, 0.15], 1.65);
  } catch (e) {
    console.error(e);
  }
}

// ------------------------------------------------------------ Gather Config & Generate
function buildConfigFromUI() {
  const pegPreset = $("pegPreset").value;
  const pp = PEG_PRESETS[pegPreset] || PEG_PRESETS.std;
  const nd = Math.max(3.2, Number($("pegNeckD").value));
  const hd = Math.max(4.6, Number($("pegHeadD").value));
  const nl = Math.max(1.6, Number($("pegNeckLen").value));
  const hl = Math.max(1.8, Number($("pegHeadLen").value));
  const is1Piece = state.mode === "custom_1piece_tpu";
  const isSpacer = state.mode === "stock_spacer";
  const ambOn = !!$("optEnableAmbilight")?.checked;
  return {
    mode: state.mode,
    enable_led_cradles: ambOn && !!$("optLedCradles")?.checked,
    enable_wire_routing: ambOn && !!$("optWireRouting")?.checked,
    enable_pod_mount: ambOn && !!$("optPodMount")?.checked,
    enable_tundra_mount: !!$("optTundraMount")?.checked,
    enable_amvr_clearance: !!$("optAmvrClearance")?.checked,
    print_target: "fdm",
    fit_tolerance: state.fitTolerance,
    mesh_quality: state.meshQuality,
    brow_fastener: state.browFastener,
    mjf_hollow_wall_mm: $("mjfWallMm") ? Number($("mjfWallMm").value) : 2.0,
    auto_orient_slicer: $("optAutoOrient").checked,
    flat_print_face: $("optFlatPrintFace").checked,
    ipd_mm: Number($("ipdAudit").value),
    photogrammetry_ipd_scale: !!($("optPhotogrammetryScale") && $("optPhotogrammetryScale").checked),
    photogrammetry_known_ipd_mm: Number($("knownIpdMm") ? $("knownIpdMm").value : 64.0),
    magnet_preset: $("magnetPreset").value,
    magnet_d: Number($("magnetD").value),
    magnet_depth: Number($("magnetDepth").value),
    rear_magnet_preset: $("rearMagnetPreset").value,
    rear_magnet_d: Number($("rearMagnetD").value),
    rear_magnet_depth: Number($("rearMagnetDepth").value),
    spacer_dz_mm: Number($("spacerDz").value),
    wing_z_shift_mm: (ambOn && !!$("optLedCradles")?.checked) ? Number($("wingZShift").value) : 0.0,
    peg_mode: is1Piece ? "velcro_pegless" : "pegged",
    peg_preset: pegPreset,
    peg_count: Number($("pegCount").value),
    peg_neck_d: nd,
    peg_neck_len: nl,
    peg_head_d: hd,
    peg_head_len: hl,
    peg_socket_neck_d: pegPreset === "custom" ? Math.max(nd - 0.2, 1.8) : pp.s_neck,
    peg_socket_head_d: pegPreset === "custom" ? hd : pp.s_head,
    eye_relief_mm: Number($("eyeRelief").value),
    base_pitch_deg: state.basePitchDeg,
    face_pitch_deg: Number($("facePitch").value),
    shift_xyz: [Number($("shiftX").value), Number($("shiftY").value), Number($("shiftZ").value)],
    cushion_target_mm: Number($("cushionTarget").value),
    edge_round_mm: Number($("edgeRound").value),
    squeeze_mm: Number($("squeezeMm").value),
    temple_squeeze_mm: Number($("templeSqueeze").value),
    flare_in_mm: Number($("flareIn").value),
    flare_out_mm: Number($("flareOut").value),
    surface_smoothness: Number($("surfaceSmoothness").value) / 100.0,
    symmetry_blend: Number($("symmetryBlend").value) / 100.0,
    hairline_guard: $("optHairlineGuard").checked,
    enable_nose_flaps: state.mode === "custom_1piece_tpu" && !!($("optNoseFlaps") && $("optNoseFlaps").checked),
    nose_blocker_type: state.noseBlockerType || "stock",
    auto_snug_tight: !!($("optAutoSnugTight") && $("optAutoSnugTight").checked),
    brow_text: $("browText").value.replace(/[^\x20-\x7E]/g, "").trim().slice(0, 18),
    build_mold: state.mode === "custom_face" ? true : (state.mode === "stock_2piece" && $("optBuildMold").checked),
    build_fit_check_ring: state.mode === "custom_face" && $("optFitRing").checked,
  };
}

function setAuditBusy(isBusy) {
  const liveCard = $("liveEditorCard");
  const auditDr = $("auditDrawer");
  const liveBody = $("liveEditorBody");
  const auditBody = $("auditBody");
  const btnCancel = $("btnCancelAudit");

  if (isBusy) {
    if (liveBody && state.savedLiveCollapsed === null) {
      state.savedLiveCollapsed = liveBody.classList.contains("collapsed");
      liveBody.classList.add("collapsed");
      if ($("liveToggleLbl")) $("liveToggleLbl").textContent = "▲ Tune";
    }
    if (auditBody && state.savedAuditCollapsed === null) {
      state.savedAuditCollapsed = auditBody.classList.contains("collapsed");
      auditBody.classList.add("collapsed");
      if ($("auditToggleLbl")) $("auditToggleLbl").textContent = "▲ Details";
    }
    if (liveCard) liveCard.classList.add("ui-busy-lock");
    if (auditDr) auditDr.classList.add("ui-busy-lock");
    if ($("btnGenerate")) $("btnGenerate").disabled = true;
    if ($("btnAutoFixAll")) $("btnAutoFixAll").disabled = true;
    if ($("btnApplyLive")) $("btnApplyLive").disabled = true;
    if (btnCancel) btnCancel.classList.remove("hidden");
  } else {
    if (liveCard) liveCard.classList.remove("ui-busy-lock");
    if (auditDr) auditDr.classList.remove("ui-busy-lock");
    if (liveBody && state.savedLiveCollapsed !== null) {
      liveBody.classList.toggle("collapsed", state.savedLiveCollapsed);
      if ($("liveToggleLbl")) $("liveToggleLbl").textContent = state.savedLiveCollapsed ? "▲ Tune" : "▼ Hide";
      state.savedLiveCollapsed = null;
    }
    if (auditBody && state.savedAuditCollapsed !== null) {
      auditBody.classList.toggle("collapsed", state.savedAuditCollapsed);
      if ($("auditToggleLbl")) $("auditToggleLbl").textContent = state.savedAuditCollapsed ? "▲ Details" : "▼ Hide";
      state.savedAuditCollapsed = null;
    }
    if ($("btnGenerate")) $("btnGenerate").disabled = false;
    if ($("btnAutoFixAll")) $("btnAutoFixAll").disabled = false;
    if ($("btnApplyLive")) $("btnApplyLive").disabled = false;
    if (btnCancel) btnCancel.classList.add("hidden");
  }
}

function beginAuditOp(kind) {
  const op = { id: ++state.auditOpSeq, kind, cancelled: false };
  state.activeAuditOp = op;
  setAuditBusy(true);
  return op;
}

function endAuditOp(op) {
  if (state.activeAuditOp && state.activeAuditOp.id === op.id) {
    state.activeAuditOp = null;
    setAuditBusy(false);
    setProgress(false, "", 0);
  }
}

if ($("btnCancelAudit")) {
  $("btnCancelAudit").addEventListener("click", () => {
    if (!state.activeAuditOp) return;
    state.activeAuditOp.cancelled = true;
    state.downloadAfterGenerate = false;
    state.activeAuditOp = null;
    setProgress(false, "", 0);
    setAuditBusy(false);
    showToast("✕ Audit / Auto-Fix cancelled");
  });
}

async function runGenerate(existingOp = null) {
  const isCustomMode = state.mode === "custom_face" || state.mode === "custom_1piece_tpu";
  if (isCustomMode && !state.scanJobId) {
    state.downloadAfterGenerate = false;
    openStepCard($("secFaceScan"));
    showToast("Upload and fuse a face scan in Step 2 first (or choose Custom Spacer).");
    return;
  }
  if (isCustomMode && !$("optLandmarksVerified")?.checked) {
    state.downloadAfterGenerate = false;
    openStepCard($("secLandmarks"));
    if ($("secLandmarks")) $("secLandmarks").scrollIntoView({ behavior: "smooth", block: "nearest" });
    showToast("Verify your 3 landmark dots & IPD in Step 3 and check the confirmation box first.");
    return;
  }
  const validOp = (existingOp && typeof existingOp.id === "number" && "cancelled" in existingOp) ? existingOp : null;
  const op = validOp || beginAuditOp("generate");
  const cfg = buildConfigFromUI();
  setProgress(true, "Starting parametric CAD & 3D collision audit...", 4);
  try {
    const { job_id, manifest, audit } = await api.generateInterface(
      {
        config: cfg,
        scan_job_id: state.scanJobId,
        landmarks: state.landmarks,
      },
      (stage, pct) => {
        if (op.cancelled) return;
        setProgress(true, stage, pct);
      },
    );
    if (op.cancelled) return;
    state.activeJobId = job_id;
    endAuditOp(op);
    await loadJobResultsInto3D(job_id, manifest, audit);
  } catch (err) {
    if (op.cancelled) return;
    state.downloadAfterGenerate = false;
    alert(`Generation error: ${err.message}`);
    endAuditOp(op);
  } finally {
    if (!op.cancelled) endAuditOp(op);
  }
}

$("btnGenerate").addEventListener("click", () => runGenerate());

async function loadJobResultsInto3D(jobId, manifest, audit) {
  state.activeJobId = jobId;
  state.livePreviewDirty = false;
  if (state.livePreviewAbort) state.livePreviewAbort.abort();
  $("btnApplyLive").classList.add("hidden");
  $("liveStatusPill").textContent = "Synced";
  $("liveStatusPill").className = "live-pill";
  api.revokeJobBlobs();
  removeLayersByPrefix("gen_");
  removeLayersByPrefix("preview_tundra");
  removeLayersByPrefix("preview_pod_");
  removeLayersByPrefix("conflict_");
  viewer.clearMarkers();
  setPickMode(null);
  viewer.focusedConflictId = null;

  const jobUrl = (rel, mime = "application/octet-stream") => api.getJobFileUrl(jobId, rel, mime);
  const parts = manifest.parts || {};
  const cfg = manifest.config;
  const met = manifest.metrics || {};
  updateLiveHairWarning(!!met.hair_warning, met.hair_coverage_pct || 0);

  // Load generated meshes sequentially on mobile (prevents parallel STL parse RAM spikes in Safari)
  // and in parallel on desktop for snappy display; lazy-load hidden mold/fit-check layers.
  const taskFns = [];
  const primKey = ["gasket_1piece_tpu", "spacer_fdm", "spacer_mjf", "carrier_fdm", "carrier_mjf"].find((k) => parts[k]);
  if (primKey) {
    const primLabel =
      primKey === "gasket_1piece_tpu" ? "1-Piece TPU Gasket"
      : primKey.includes("spacer") ? "Magnetic Spacer"
      : "Carrier Frame";
    taskFns.push(async () => addSceneLayer(`gen_${primKey}`, await jobUrl(parts[primKey].file),
      primLabel,
      primKey === "gasket_1piece_tpu" ? [0.22, 0.78, 0.65] : [0.26, 0.72, 0.56],
      "#34d399", { alpha: 0.94, format: "stl", deferRender: true }));
  }
  if (parts.cushion_silicone) {
    taskFns.push(async () => addSceneLayer("gen_cushion", await jobUrl(parts.cushion_silicone.file),
      "Silicone Cushion", [0.95, 0.65, 0.22], "#f59e0b", { alpha: 0.88, format: "stl", deferRender: true }));
  }
  if (parts.fit_check_ring) {
    registerLazySceneLayer("gen_fitring", "1-Piece Fit-Check Ring", "#818cf8", async () => {
      await viewer.loadLayer("gen_fitring", await jobUrl(parts.fit_check_ring.file), { color: [0.58, 0.52, 0.94], alpha: 0.85, visible: true, format: "stl" });
    });
  }
  if (parts.mold_halfA) {
    registerLazySceneLayer("gen_moldA", "ASA Mold Half A", "#94a3b8", async () => {
      await viewer.loadLayer("gen_moldA", await jobUrl(parts.mold_halfA.file), { color: [0.64, 0.74, 0.84], alpha: 0.80, visible: true, format: "stl" });
    });
  }
  if (parts.mold_halfB) {
    registerLazySceneLayer("gen_moldB", "ASA Mold Half B", "#64748b", async () => {
      await viewer.loadLayer("gen_moldB", await jobUrl(parts.mold_halfB.file), { color: [0.47, 0.55, 0.69], alpha: 0.80, visible: true, format: "stl" });
    });
  }

  if (cfg.enable_led_cradles) {
    const wdz = Number(cfg.wing_z_shift_mm || 0);
    const M = [[1,0,0,0],[0,1,0,0],[0,0,1,-wdz],[0,0,0,1]];
    taskFns.push(async () => {
      await addSceneLayer("gen_dif_L", api.lockedAssetUrl("diffuser_left_sls_pa12.stl"), "LED Diffuser (L)", [0.91, 0.47, 0.97], "#e879f9", { alpha: 0.88, deferRender: true });
      viewer.setLayerTransform("gen_dif_L", M);
    });
    taskFns.push(async () => {
      await addSceneLayer("gen_dif_R", api.lockedAssetUrl("diffuser_right_sls_pa12.stl"), "LED Diffuser (R)", [0.91, 0.47, 0.97], "#e879f9", { alpha: 0.88, deferRender: true });
      viewer.setLayerTransform("gen_dif_R", M);
    });
  }
  if (cfg.enable_pod_mount) {
    for (const p of POD_AERO_PARTS) {
      taskFns.push(() => addSceneLayer(`gen_pod_${p.key}`, api.lockedAssetUrl(p.file), p.label, p.rgb, p.hex, { alpha: p.alpha, deferRender: true }));
    }
  }
  if (cfg.enable_tundra_mount) {
    taskFns.push(() => addSceneLayer("gen_tundra", api.lockedAssetUrl("tundra_brow_mount_steamframe.stl"),
      "Tundra Tracker Mount", [0.0, 0.77, 0.63], "#00c5a0", { alpha: 0.92, deferRender: true }));
  }

  for (const c of audit.conflicts || []) {
    if (!c.stl_file) continue;
    const isErr = c.severity === "error";
    taskFns.push(async () => addSceneLayer(
      `conflict_${c.id}`,
      await jobUrl(c.stl_file),
      `⚠ ${c.title.slice(0, 26)}`,
      isErr ? [1.0, 0.12, 0.25] : [1.0, 0.58, 0.08],
      isErr ? "#ff1e42" : "#f59e0b",
      { isConflict: true, conflictId: c.id, alpha: 0.95, emissive: 0.75, format: "stl", deferRender: true },
    ));
  }

  if ((cfg.mode === "custom_face" || cfg.mode === "custom_1piece_tpu") && !viewer.layers.has("face_preview")) {
    taskFns.push(async () => {
      try {
        await addSceneLayer("face_preview", await jobUrl("placed_face_preview.ply"), "Placed Face Scan", [0.85, 0.74, 0.68], "#e2b8a3", { alpha: 0.45, format: "ply", deferRender: true });
      } catch (_) {}
    });
  }
  if (isMobileViewport() || IS_MOBILE_OS) {
    for (const fn of taskFns) await fn();
  } else {
    await Promise.all(taskFns.map((fn) => fn()));
  }
  if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 0.45);
  // Restore headset & Light Blocker visibility in 3D Result view once the generated facial cushion pops up
  const hsMetaRes = state.layerMeta.find((x) => x.id === "ref_headset");
  if (hsMetaRes) hsMetaRes.visible = true;
  if (viewer.layers.has("ref_headset")) {
    viewer.setLayerVisible("ref_headset", true);
    viewer.setLayerAlpha("ref_headset", 1.0);
  }
  const ngMetaRes = state.layerMeta.find((x) => x.id === "ref_nose_gasket");
  if (ngMetaRes) ngMetaRes.visible = true;
  syncNoseBlockerVisibility(false);
  renderLayerPanel();

  renderAuditDrawer(jobId, audit);
  updateLiveEditorVisibility();
  const zipUrl = await jobUrl(audit.zip_bundle, "application/zip");
  const zipDownloadName = formatZipDownloadName();
  if ($("exportActions")) $("exportActions").classList.remove("hidden");
  $("btnDownloadZip").href = zipUrl;
  $("btnDownloadZip").setAttribute("download", zipDownloadName);
  $("btnDownloadZip").classList.remove("hidden");
  const slicesUrl = await jobUrl(audit.cross_sections_png, "image/png");
  const resolvedSlicesUrl = api.mode === "flask" ? `${slicesUrl}?t=${Date.now()}` : slicesUrl;
  $("slicesImg").src = resolvedSlicesUrl;
  if ($("btnSlicesFullSize")) $("btnSlicesFullSize").href = resolvedSlicesUrl;
  $("btnShowSlices").classList.remove("hidden");

  state.lastBuiltSnapshot = takeSnapshot();
  syncDownloadDirtyState();

  // Collapse completed setup steps to crisp summary chips once the 3D result is ready
  for (const c of getVisibleStepCards()) {
    c.classList.add("step-done");
    c.classList.remove("step-open");
  }
  updateStepSummaryChips();

  setViewTab("result");

  // On mobile phones, collapse floating drawers & switch to full 3D view BEFORE framing camera
  // so setCameraPreset("iso") reads the full portrait aspect ratio and zooms out cleanly!
  if (isMobileViewport()) {
    if ($("liveEditorBody")) {
      $("liveEditorBody").classList.add("collapsed");
      if ($("liveToggleLbl")) $("liveToggleLbl").textContent = "▲ Tune";
    }
    if ($("auditBody") && audit.overall_status === "pass") {
      $("auditBody").classList.add("collapsed");
      if ($("auditToggleLbl")) $("auditToggleLbl").textContent = "▲ Details";
    }
    setMobileView("viewer");
    requestAnimationFrame(() => viewer.setCameraPreset("iso"));
  } else {
    viewer.setCameraPreset("iso");
  }

  if (state.downloadAfterGenerate) {
    state.downloadAfterGenerate = false;
    openSlicingTipsModal();
  }
}

function inferAutofix(conflict) {
  if (conflict.autofix && conflict.autofix.patch) return conflict.autofix;
  // Smart fallback for pre-existing audit reports without stored autofix metadata
  const curEr = Number($("eyeRelief").value);
  const curDz = Number($("spacerDz").value);
  const curWz = Number($("wingZShift").value);
  const curFo = Number($("flareOut").value);
  const upHalf = (v) => Math.ceil(v * 2) / 2;
  const d = conflict.min_clearance_mm ?? 0;
  if (conflict.id === "face_vs_lenses") {
    const er = Math.min(25, upHalf(curEr + Math.abs(d) + 2.5));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (conflict.id === "face_vs_lenses_tight") {
    const er = Math.min(25, upHalf(curEr + Math.max(1.5, 2.5 - d)));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (conflict.id === "face_vs_amvr") {
    const er = Math.min(25, upHalf(curEr + Math.abs(d) + 1.5));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (conflict.id === "face_vs_led_wings") {
    const er = Math.min(25, upHalf(curEr + Math.abs(d) + 2.0));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (conflict.id === "amvr_rx_inserts") {
    const wz = Math.min(6, upHalf(curWz + 2.0));
    if (state.mode === "stock_spacer") {
      const dz = Math.min(14, upHalf(Math.max(curDz + 1.0, 8.5)));
      return { label: `Auto-Fix (ΔZ→${dz}mm, Wing→${wz}mm)`, patch: { spacer_dz_mm: dz, wing_z_shift_mm: wz } };
    }
    return { label: `Auto-Fix (Inner Flare→0, Wing→${wz}mm)`, patch: { flare_in_mm: 0.0, wing_z_shift_mm: wz } };
  }
  if (conflict.id === "pod_vs_cushion" || conflict.id === "pod_mount_clash" || conflict.id === "tundra_vs_cushion" || conflict.id === "tundra_mount_clash") {
    const fo = Math.max(0, +(curFo - 1.0).toFixed(2));
    return { label: `Auto-Fix (Outer Flare → ${fo} mm)`, patch: { flare_out_mm: fo } };
  }
  if (conflict.id === "magnet_pocket_breach" || conflict.id === "spacer_stock_pull") {
    const dz = Math.min(14, upHalf(Math.max(curDz + 1.5, 8.5)));
    return { label: `Auto-Fix (ΔZ→${dz}mm, Ø5×2)`, patch: { spacer_dz_mm: dz, magnet_preset: "5x2", magnet_d: 5.3, magnet_depth: 2.2 } };
  }
  if (conflict.id === "valve_optics" || conflict.id === "prox_window") {
    const er = Math.min(25, upHalf(curEr + 2.0));
    return { label: `Auto-Fix (Flare→0, Relief→${er}mm)`, patch: { flare_in_mm: 0.0, eye_relief_mm: er } };
  }
  return null;
}

async function runVerifiedAutofix(jobId, conflictIds = null) {
  const op = beginAuditOp("autofix");
  setProgress(true, "⚡ Solving exact 3D collision-free Auto-Fix...", 8);
  showToast("⚡ Solving exact 3D collision-free fix...");
  try {
    const data = await api.autofixJob(jobId, conflictIds);
    if (op.cancelled) return;
    if (!data.patch || Object.keys(data.patch).length === 0) {
      endAuditOp(op);
      showToast("No automatic adjustment needed.");
      return;
    }
    applyConfigToUI(data.patch);
    commitHistory(`Auto-Fix: ${data.summary}`);
    showToast(`⚡ ${data.summary}`);
    if (state.mode === "stock_spacer" || state.scanJobId) {
      await runGenerate(op);
    } else {
      endAuditOp(op);
      showToast(`⚡ Applied (${data.summary}) - click Generate`);
    }
  } catch (err) {
    if (op.cancelled) return;
    endAuditOp(op);
    alert(`Auto-Fix error: ${err.message}`);
  }
}

function renderAuditDrawer(jobId, audit) {
  state.lastAudit = audit;
  const badge = $("auditBadge");
  const st = audit.overall_status;
  const nConf = (audit.conflicts || []).length;
  if (st === "pass") {
    badge.innerHTML = `<span class="dot pass"></span><span>ALL CLEAR • 0 Collision Conflicts (${Number(audit.checks.length) || 0} Checks Passed)</span>`;
  } else if (st === "warn") {
    badge.innerHTML = `<span class="dot warn"></span><span>${Number(audit.warnings) || 0} Warning(s) Detected • Click to Inspect in 3D</span>`;
  } else {
    badge.innerHTML = `<span class="dot fail"></span><span>${Number(audit.errors) || 0} COLLISION CONFLICT(S) DETECTED • Shown in Red!</span>`;
  }

  const fixableAll = (audit.conflicts || []).map((c) => inferAutofix(c)).filter(Boolean);
  $("btnAutoFixAll").classList.toggle("hidden", fixableAll.length === 0);

  const cBox = $("conflictsList");
  cBox.innerHTML = "";
  if (nConf > 0) {
    for (const c of audit.conflicts) {
      const card = document.createElement("div");
      card.className = `conflict-card ${c.severity === "warning" ? "warning" : ""}`;
      const metric = c.volume_mm3 != null ? `${Number(c.volume_mm3).toFixed(2)} mm³` : `${Number(c.min_clearance_mm).toFixed(2)} mm`;
      const fix = inferAutofix(c);
      card.innerHTML = `
        <div class="conflict-title">
          <span>${c.severity === "error" ? "🔴" : "🟠"} ${escapeHtml(c.title)}</span>
          <span>${escapeHtml(metric)}</span>
        </div>
        <div class="conflict-desc">${escapeHtml(c.description)}</div>
        <div class="conflict-foot">
          <div class="conflict-fix">💡 ${escapeHtml(c.fix_hint)}</div>
          ${fix ? `<button type="button" class="btn-autofix" title="${escapeHtml(fix.label)}">⚡ Auto-Fix</button>` : ""}
        </div>
      `;
      card.addEventListener("click", () => {
        document.querySelectorAll(".conflict-card").forEach((el) => el.classList.remove("selected"));
        card.classList.add("selected");
        viewer.focusedConflictId = c.id;
        viewer.requestRender();
        if (c.center) viewer.focusOnPoint(c.center, 85);
      });
      const fixBtn = card.querySelector(".btn-autofix");
      if (fixBtn) {
        fixBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          runVerifiedAutofix(jobId, [c.id]);
        });
      }
      cBox.appendChild(card);
    }
  }

  const chBox = $("checksList");
  chBox.innerHTML = "";
  for (const ch of audit.checks || []) {
    const row = document.createElement("div");
    row.className = "check-row";
    const safeStatus = ["pass", "warn", "fail"].includes(ch.status) ? ch.status : "warn";
    row.innerHTML = `
      <span>${escapeHtml(ch.label)}</span>
      <span style="display:flex; align-items:center; gap:7px;">
        <span style="color:var(--muted);">${escapeHtml(ch.value)}</span>
        <span class="chk-tag ${safeStatus}">${escapeHtml(safeStatus.toUpperCase())}</span>
      </span>
    `;
    chBox.appendChild(row);
  }

  if (st === "pass") {
    $("auditBody").classList.add("collapsed");
    $("auditToggleLbl").textContent = "▲ Details";
  } else {
    $("auditBody").classList.remove("collapsed");
    $("auditToggleLbl").textContent = "▼ Hide";
  }
}

// ------------------------------------------------------------ Scene Focus, Camera & Config Import
function setViewTab(view) {
  state.view = view;
  if (view === "align") {
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 1.0);
    for (const lm of state.layerMeta) {
      if (lm.id.startsWith("gen_")) viewer.setLayerVisible(lm.id, false);
    }
    if (viewer.layers.has("ref_headset")) {
      const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
      const showHs = hsMeta ? hsMeta.visible : false;
      viewer.setLayerVisible("ref_headset", showHs);
      viewer.setLayerAlpha("ref_headset", 0.20);
    }
    syncNoseBlockerVisibility(true);
    if (state.lastTransform) {
      viewer.setMarker("m_pL", state.lastTransform.pupil_L_headset, [0.0, 0.9, 1.0], 1.45);
      viewer.setMarker("m_pR", state.lastTransform.pupil_R_headset, [0.2, 0.95, 0.45], 1.45);
      viewer.setMarker("m_nose", state.lastTransform.nose_tip_headset, [1.0, 0.72, 0.15], 1.65);
    }
  } else {
    setPickMode(null);
    viewer.clearMarkers();
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 0.45);
    if (viewer.layers.has("ref_headset")) viewer.setLayerAlpha("ref_headset", 1.0);
    for (const lm of state.layerMeta) viewer.setLayerVisible(lm.id, lm.visible);
    const lL = state.layerMeta.find((x) => x.id === "ref_lens_L");
    const lR = state.layerMeta.find((x) => x.id === "ref_lens_R");
    viewer.setLayerVisible("ref_ets_L", lL ? lL.visible : true);
    viewer.setLayerVisible("ref_ets_R", lR ? lR.visible : true);
    syncNoseBlockerVisibility(false);
  }
  updateLiveEditorVisibility();
}

function closeCamViewsDropdown() {
  const dd = $("camViewsDropdown");
  const btn = $("btnCamViews");
  if (dd) dd.classList.remove("open");
  if (btn) {
    btn.setAttribute("aria-expanded", "false");
    btn.textContent = "Views ▾";
  }
}
if ($("btnCamViews")) {
  $("btnCamViews").addEventListener("click", (e) => {
    e.stopPropagation();
    const dd = $("camViewsDropdown");
    if (!dd) return;
    const willOpen = !dd.classList.contains("open");
    dd.classList.toggle("open", willOpen);
    $("btnCamViews").setAttribute("aria-expanded", String(willOpen));
    $("btnCamViews").textContent = willOpen ? "Views ▴" : "Views ▾";
  });
  document.addEventListener("click", (e) => {
    const dd = $("camViewsDropdown");
    if (dd && dd.classList.contains("open") && !dd.contains(e.target)) {
      closeCamViewsDropdown();
    }
  });
}
document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => {
  viewer.setCameraPreset(b.dataset.cam);
  closeCamViewsDropdown();
}));
$("chkXrayConflicts").addEventListener("change", (e) => { viewer.xrayConflicts = e.target.checked; viewer.requestRender(); });

$("auditHeader").addEventListener("click", (e) => {
  if (e.target.closest("#btnAutoFixAll")) return;
  const collapsed = $("auditBody").classList.toggle("collapsed");
  $("auditToggleLbl").textContent = collapsed ? "▲ Details" : "▼ Hide";
});

$("btnAutoFixAll").addEventListener("click", (e) => {
  e.stopPropagation();
  if (!state.activeJobId) return;
  runVerifiedAutofix(state.activeJobId, null);
});

$("btnUndo").addEventListener("click", doUndo);
$("btnRedo").addEventListener("click", doRedo);
document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" && e.target.type === "text") return;
  if ((e.ctrlKey || e.metaKey) && !e.altKey) {
    const k = e.key.toLowerCase();
    if (k === "z" && !e.shiftKey) { e.preventDefault(); doUndo(); }
    else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); doRedo(); }
  }
});

$("btnShowSlices").addEventListener("click", () => $("slicesModal").classList.add("show"));
$("btnCloseModal").addEventListener("click", () => $("slicesModal").classList.remove("show"));
$("slicesModal").addEventListener("click", (e) => { if (e.target === $("slicesModal")) $("slicesModal").classList.remove("show"); });

// Grey-out Download ZIP on any live edit & intercept clicks to offer 1-click Regenerate & Download
for (const container of [document.querySelector(".sidebar"), $("liveEditorCard")]) {
  if (!container) continue;
  const onEdit = () => {
    if (container === $("liveEditorCard") && state.activeJobId && state.lastAudit && !state.restoringHistory) {
      state.livePreviewDirty = true;
      $("btnApplyLive").classList.remove("hidden");
      const pill = $("liveStatusPill");
      if (pill && !pill.classList.contains("busy")) {
        pill.textContent = "Rebuild needed";
        pill.className = "live-pill dirty";
      }
    }
    syncDownloadDirtyState();
  };
  container.addEventListener("input", onEdit);
  container.addEventListener("change", onEdit);
}
function formatZipDownloadName() {
  const d = new Date();
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  return `Custom Frame Cushion (${yyyy}-${mm}-${dd}).zip`;
}

function triggerZipFileDownload() {
  const btn = $("btnDownloadZip");
  if (!btn || !btn.href) return;
  const a = document.createElement("a");
  a.href = btn.href;
  a.download = btn.getAttribute("download") || formatZipDownloadName();
  document.body.appendChild(a);
  a.click();
  a.remove();
  showToast("⬇ Downloading ZIP bundle!");
}

function openSlicingTipsModal() {
  const modal = $("slicingTipsModal");
  if (modal) {
    modal.classList.add("show");
  } else {
    triggerZipFileDownload();
  }
}

$("btnDownloadZip").addEventListener("click", (e) => {
  e.preventDefault();
  const btn = $("btnDownloadZip");
  if (btn.classList.contains("stale")) {
    $("staleZipModal").classList.add("show");
  } else if (btn.classList.contains("has-conflicts")) {
    const audit = state.lastAudit || {};
    const confs = audit.conflicts || [];
    const errs = audit.errors || 0;
    const warns = audit.warnings || 0;
    const parts = [];
    if (errs) parts.push(`<b>${errs} collision error${errs > 1 ? "s" : ""}</b>`);
    if (warns) parts.push(`<b>${warns} warning${warns > 1 ? "s" : ""}</b>`);
    const listHtml = confs.length
      ? `<ul style="margin:6px 0 0; padding-left:18px; color:#fde68a;">${confs.map((c) => `<li>${escapeHtml(c.title)}</li>`).join("")}</ul>`
      : "";
    $("conflictZipSummary").innerHTML =
      `This build has ${parts.join(" and ") || "unresolved 3D audit issues"}. You can still export the ZIP as-is, or run Auto-Fix first.${listHtml}`;
    const fixable = confs.some((c) => !!inferAutofix(c));
    $("btnAutofixFromModal").classList.toggle("hidden", !fixable);
    $("conflictZipModal").classList.add("show");
  } else {
    openSlicingTipsModal();
  }
});
$("btnCancelStaleZip").addEventListener("click", () => $("staleZipModal").classList.remove("show"));
$("staleZipModal").addEventListener("click", (e) => {
  if (e.target === $("staleZipModal")) $("staleZipModal").classList.remove("show");
});
$("btnDownloadOldZip").addEventListener("click", () => {
  $("staleZipModal").classList.remove("show");
  openSlicingTipsModal();
});
$("btnRegenAndDownload").addEventListener("click", () => {
  $("staleZipModal").classList.remove("show");
  state.downloadAfterGenerate = true;
  runGenerate();
});
$("btnCancelConflictZip").addEventListener("click", () => $("conflictZipModal").classList.remove("show"));
$("conflictZipModal").addEventListener("click", (e) => {
  if (e.target === $("conflictZipModal")) $("conflictZipModal").classList.remove("show");
});
$("btnDownloadWithConflicts").addEventListener("click", () => {
  $("conflictZipModal").classList.remove("show");
  openSlicingTipsModal();
});
$("btnAutofixFromModal").addEventListener("click", () => {
  $("conflictZipModal").classList.remove("show");
  if (state.activeJobId) runVerifiedAutofix(state.activeJobId, null);
});
if ($("btnCloseSlicingTips")) {
  $("btnCloseSlicingTips").addEventListener("click", () => $("slicingTipsModal").classList.remove("show"));
}
if ($("btnConfirmDownloadZip")) {
  $("btnConfirmDownloadZip").addEventListener("click", () => {
    $("slicingTipsModal").classList.remove("show");
    triggerZipFileDownload();
  });
}

function applyConfigToUI(cfg) {
  if (cfg.mode) applyModeUI(cfg.mode, false);
  const anyAmb = !!(cfg.enable_led_cradles || cfg.enable_wire_routing || cfg.enable_pod_mount);
  if ($("optEnableAmbilight") && !$("optEnableAmbilight").disabled && (cfg.enable_led_cradles != null || cfg.enable_wire_routing != null || cfg.enable_pod_mount != null)) {
    $("optEnableAmbilight").checked = anyAmb;
    if (cfg.enable_led_cradles != null && $("optLedCradles")) $("optLedCradles").checked = cfg.enable_led_cradles;
    if (cfg.enable_wire_routing != null && $("optWireRouting")) $("optWireRouting").checked = cfg.enable_wire_routing;
    if (cfg.enable_pod_mount != null && $("optPodMount")) $("optPodMount").checked = cfg.enable_pod_mount;
  }
  if (cfg.print_target) { state.printTarget = "fdm"; }
  if (cfg.fit_tolerance) { state.fitTolerance = cfg.fit_tolerance; setSegmented("segFitTolerance", cfg.fit_tolerance); }
  if (cfg.mesh_quality) { state.meshQuality = cfg.mesh_quality; setSegmented("segMeshQuality", cfg.mesh_quality); }
  if (cfg.brow_fastener) { state.browFastener = cfg.brow_fastener; setSegmented("segBrowFastener", cfg.brow_fastener); }
  if (cfg.mjf_hollow_wall_mm != null && $("mjfWallMm")) { $("mjfWallMm").value = cfg.mjf_hollow_wall_mm; $("mjfWallMm").dispatchEvent(new Event("input")); }
  if (cfg.auto_orient_slicer != null) $("optAutoOrient").checked = !!cfg.auto_orient_slicer;
  if (cfg.flat_print_face != null) $("optFlatPrintFace").checked = !!cfg.flat_print_face;
  if (cfg.magnet_preset) $("magnetPreset").value = cfg.magnet_preset;
  if (cfg.magnet_d != null) $("magnetD").value = cfg.magnet_d;
  if (cfg.magnet_depth != null) $("magnetDepth").value = cfg.magnet_depth;
  if (cfg.rear_magnet_preset) $("rearMagnetPreset").value = cfg.rear_magnet_preset;
  if (cfg.rear_magnet_d != null) $("rearMagnetD").value = cfg.rear_magnet_d;
  if (cfg.rear_magnet_depth != null) $("rearMagnetDepth").value = cfg.rear_magnet_depth;
  if (cfg.peg_mode) { state.pegMode = "pegged"; }
  if (cfg.peg_preset) $("pegPreset").value = cfg.peg_preset;
  if (cfg.peg_count != null) $("pegCount").value = cfg.peg_count;
  if (cfg.peg_neck_d != null) $("pegNeckD").value = cfg.peg_neck_d;
  if (cfg.peg_head_d != null) $("pegHeadD").value = cfg.peg_head_d;
  if (cfg.ipd_mm != null) { $("ipdAudit").value = cfg.ipd_mm; $("ipdAudit").dispatchEvent(new Event("input")); }
  if (cfg.photogrammetry_ipd_scale != null && $("optPhotogrammetryScale")) {
    $("optPhotogrammetryScale").checked = !!cfg.photogrammetry_ipd_scale;
  }
  if (cfg.photogrammetry_known_ipd_mm != null && $("knownIpdMm")) {
    $("knownIpdMm").value = cfg.photogrammetry_known_ipd_mm;
  }
  if (cfg.spacer_dz_mm != null) { $("spacerDz").value = cfg.spacer_dz_mm; $("spacerDz").dispatchEvent(new Event("input")); }
  if (cfg.wing_z_shift_mm != null) { $("wingZShift").value = cfg.wing_z_shift_mm; $("wingZShift").dispatchEvent(new Event("input")); }
  if (cfg.enable_amvr_clearance != null && $("optAmvrClearance")) $("optAmvrClearance").checked = cfg.enable_amvr_clearance;
  if (cfg.enable_tundra_mount != null && $("optTundraMount")) $("optTundraMount").checked = cfg.enable_tundra_mount;
  if (cfg.eye_relief_mm != null) { $("eyeRelief").value = cfg.eye_relief_mm; $("eyeRelief").dispatchEvent(new Event("input")); }
  if (cfg.base_pitch_deg != null) { state.basePitchDeg = Number(cfg.base_pitch_deg); }
  if (cfg.face_pitch_deg != null) { $("facePitch").value = cfg.face_pitch_deg; $("facePitch").dispatchEvent(new Event("input")); }
  if (cfg.shift_xyz && cfg.shift_xyz.length >= 3) {
    $("shiftX").value = cfg.shift_xyz[0]; $("shiftX").dispatchEvent(new Event("input"));
    $("shiftY").value = cfg.shift_xyz[1]; $("shiftY").dispatchEvent(new Event("input"));
    $("shiftZ").value = cfg.shift_xyz[2]; $("shiftZ").dispatchEvent(new Event("input"));
  }
  if (cfg.cushion_target_mm != null) { $("cushionTarget").value = cfg.cushion_target_mm; $("cushionTarget").dispatchEvent(new Event("input")); }
  if (cfg.edge_round_mm != null) $("edgeRound").value = cfg.edge_round_mm;
  if (cfg.squeeze_mm != null) $("squeezeMm").value = cfg.squeeze_mm;
  if (cfg.temple_squeeze_mm != null) $("templeSqueeze").value = cfg.temple_squeeze_mm;
  if (cfg.flare_in_mm != null) $("flareIn").value = cfg.flare_in_mm;
  if (cfg.flare_out_mm != null) $("flareOut").value = cfg.flare_out_mm;
  if (cfg.surface_smoothness != null) $("surfaceSmoothness").value = Math.round(Number(cfg.surface_smoothness) * 100);
  if (cfg.symmetry_blend != null) $("symmetryBlend").value = Math.round(Number(cfg.symmetry_blend) * 100);
  if (cfg.hairline_guard != null) $("optHairlineGuard").checked = !!cfg.hairline_guard;
  if (cfg.enable_nose_flaps != null && $("optNoseFlaps")) $("optNoseFlaps").checked = !!cfg.enable_nose_flaps;
  if (cfg.nose_blocker_type != null) setNoseBlockerType(cfg.nose_blocker_type);
  if (cfg.auto_snug_tight != null && $("optAutoSnugTight")) $("optAutoSnugTight").checked = !!cfg.auto_snug_tight;
  syncLiveControlLabels();
  if (cfg.build_mold != null) $("optBuildMold").checked = cfg.build_mold;
  if (cfg.build_fit_check_ring != null) $("optFitRing").checked = cfg.build_fit_check_ring;
  if (cfg.brow_text != null) $("browText").value = cfg.brow_text;
  syncConditionalControls();
  syncTundraPreviewLayer();
  syncPodPreviewLayers();
  updateLiveEditorVisibility();
  syncLiveControlLabels();
}

$("btnImportCfg").addEventListener("click", () => $("cfgFileInput").click());
$("cfgFileInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (f.size > 512 * 1024) {
    alert("Config JSON file is too large (max 512 KB).");
    e.target.value = "";
    return;
  }
  try {
    const parsed = JSON.parse(await f.text());
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Expected a JSON configuration object.");
    }
    applyConfigToUI(parsed);
    commitHistory("Load config.json");
    showToast("Loaded config.json");
  } catch (err) {
    alert(`Invalid config.json: ${err.message}`);
  }
});

if ($("btnResetPose")) {
  $("btnResetPose").addEventListener("click", () => {
    const recEr = state.sweetSpot && Number.isFinite(Number(state.sweetSpot.recommended_eye_relief_mm))
      ? Number(state.sweetSpot.recommended_eye_relief_mm) : 16.5;
    $("eyeRelief").value = recEr.toFixed(1);
    $("facePitch").value = "0";
    $("shiftX").value = "0";
    $("shiftY").value = "0";
    $("shiftZ").value = "0";
    syncLiveControlLabels();
    updateFaceTransformPreview({ solveSweetSpot: true });
    scheduleLiveCushionPreview(true);
    commitHistory("Reset face position to sweet spot");
    showToast(`Reset to optical sweet spot (${recEr.toFixed(1)} mm relief, 0.0° pitch)`);
  });
}

// Delayed sharp-corner hover tooltips for Live Cushion Tuner controls
(() => {
  const tipEl = $("uiTooltip");
  if (!tipEl) return;
  let timer = null;
  let activeTarget = null;

  const hideTip = () => {
    clearTimeout(timer);
    timer = null;
    activeTarget = null;
    tipEl.classList.remove("show");
  };

  const showTipFor = (target) => {
    const text = target.getAttribute("data-tip");
    if (!text) return;
    tipEl.textContent = text;
    // Measure off-screen position, then clamp cleanly inside the viewport
    tipEl.style.left = "0px";
    tipEl.style.top = "0px";
    const rect = target.getBoundingClientRect();
    const tw = tipEl.offsetWidth || 240;
    const th = tipEl.offsetHeight || 50;
    const pad = 8;
    let left = rect.left + (rect.width - tw) / 2;
    left = Math.max(pad, Math.min(window.innerWidth - tw - pad, left));
    let top = rect.top - th - 8;
    if (top < pad) top = rect.bottom + 8;
    tipEl.style.left = `${Math.round(left)}px`;
    tipEl.style.top = `${Math.round(top)}px`;
    tipEl.classList.add("show");
  };

  document.addEventListener("pointerover", (e) => {
    if (e.pointerType && e.pointerType !== "mouse") return;
    const el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!el || el === activeTarget) return;
    hideTip();
    activeTarget = el;
    timer = setTimeout(() => {
      if (activeTarget === el) showTipFor(el);
    }, 420);
  });

  document.addEventListener("pointerout", (e) => {
    if (!activeTarget) return;
    const rel = e.relatedTarget;
    if (rel && activeTarget.contains(rel)) return;
    hideTip();
  });

  document.addEventListener("pointerdown", hideTip);
  window.addEventListener("scroll", hideTip, true);
})();

// Android / Photogrammetry Known-IPD Scale Calibration (beta)
if ($("optPhotogrammetryScale")) {
  $("optPhotogrammetryScale").addEventListener("change", () => {
    syncConditionalControls();
    updateStepSummaryChips();
    updateFaceTransformPreview({ solveSweetSpot: true });
    scheduleLiveCushionPreview(true);
    commitHistory($("optPhotogrammetryScale").checked ? "Enable Photogrammetry IPD Scale" : "Disable Photogrammetry IPD Scale");
  });
}
if ($("btnBackToScan")) {
  $("btnBackToScan").addEventListener("click", () => {
    openStepCard($("secFaceScan"));
  });
}
if ($("optLandmarksVerified")) {
  $("optLandmarksVerified").addEventListener("change", () => {
    syncConditionalControls();
    updateStepSummaryChips();
    if ($("optLandmarksVerified").checked && $("secLandmarks")) {
      $("secLandmarks").classList.add("step-done");
    } else if ($("secLandmarks")) {
      $("secLandmarks").classList.remove("step-done");
    }
  });
}
if ($("knownIpdMm")) {
  $("knownIpdMm").addEventListener("input", () => {
    const v = Number($("knownIpdMm").value);
    if (Number.isFinite(v) && v >= 48 && v <= 82) {
      updateFaceTransformPreview();
      scheduleLiveCushionPreview();
    }
  });
  $("knownIpdMm").addEventListener("change", () => {
    const v = Math.min(78, Math.max(50, Number($("knownIpdMm").value) || 64));
    $("knownIpdMm").value = v.toFixed(1);
    updateFaceTransformPreview({ solveSweetSpot: true });
    scheduleLiveCushionPreview(true);
    commitHistory(`Set Known IPD → ${v.toFixed(1)} mm`);
  });
}

// First-visit Welcome / Face-Scan Guide modal
let welcomeShownOnce = false;
function openWelcomeModal() {
  const modal = $("welcomeModal");
  if (!modal) return;
  try {
    if ($("chkSkipWelcome")) $("chkSkipWelcome").checked = localStorage.getItem("sf_skip_welcome") === "1";
  } catch (_) {}
  modal.classList.add("show");
}
function closeWelcomeModal() {
  const modal = $("welcomeModal");
  if (!modal) return;
  try {
    if ($("chkSkipWelcome") && $("chkSkipWelcome").checked) {
      localStorage.setItem("sf_skip_welcome", "1");
    } else {
      localStorage.removeItem("sf_skip_welcome");
    }
  } catch (_) {}
  modal.classList.remove("show");
}
if ($("btnOpenScanGuide")) $("btnOpenScanGuide").addEventListener("click", openWelcomeModal);
if ($("btnCloseWelcome")) $("btnCloseWelcome").addEventListener("click", closeWelcomeModal);
if ($("btnStartStudio")) $("btnStartStudio").addEventListener("click", closeWelcomeModal);

// Init
if ($("btnBootRetry")) {
  $("btnBootRetry").addEventListener("click", () => window.location.reload());
}

api.onInitProgress(({ stage, pct, state: st, mode }) => {
  const badge = $("engineBadge");
  if (badge) {
    if (st === "ready") {
      badge.textContent = mode === "flask" ? "● Local Python" : "● 100% In-Browser";
      badge.title = stage;
    } else if (mode === "browser") {
      badge.textContent = "100% In-Browser";
    }
  }

  const overlay = $("bootOverlay");
  if (overlay) {
    const clampedPct = Math.max(2, Math.min(100, Math.round(pct || 0)));
    if ($("bootStage")) $("bootStage").textContent = stage;
    if ($("bootPct")) $("bootPct").textContent = `${clampedPct}%`;
    // Map 0..100% smoothly from build plate (90% top) up to top of Steam Frame logo (8% top)
    const topPct = 90.0 - (clampedPct / 100.0) * 82.0;
    const hotBottomPct = Math.max(0.0, 100.0 - topPct - 2.6);
    if ($("bootPrintFill")) $("bootPrintFill").style.clipPath = `inset(${topPct.toFixed(2)}% 0 0 0)`;
    if ($("bootPrintHot")) {
      $("bootPrintHot").style.clipPath = `inset(${topPct.toFixed(2)}% 0 ${hotBottomPct.toFixed(2)}% 0)`;
      $("bootPrintHot").style.opacity = clampedPct >= 100 ? "0" : "1";
    }
    if ($("bootPrintGantry")) {
      $("bootPrintGantry").style.top = `${topPct.toFixed(2)}%`;
      $("bootPrintGantry").style.opacity = clampedPct >= 100 ? "0" : "1";
    }
    if ($("bootBadge")) {
      $("bootBadge").innerHTML = mode === "flask" ? "100%<br>LOCAL!" : "100%<br>IN-BROWSER!";
    }
    if (st === "ready") {
      overlay.classList.remove("error");
      overlay.classList.add("done");
      if (!welcomeShownOnce) {
        welcomeShownOnce = true;
        let skip = false;
        try { skip = localStorage.getItem("sf_skip_welcome") === "1"; } catch (_) {}
        if (!skip) openWelcomeModal();
      }
    } else if (st === "error") {
      overlay.classList.add("error");
      if ($("btnBootRetry")) $("btnBootRetry").classList.remove("hidden");
    }
  }
});

// Responsive Mobile Support (<= 900px)
function isMobileViewport() {
  return window.matchMedia && window.matchMedia("(max-width: 900px)").matches;
}

let wasMobileViewport = isMobileViewport();

function setMobileView(mode) {
  const layout = $("appLayout");
  if (!layout) return;
  const next = (mode === "setup" || mode === "viewer") ? mode : "split";
  layout.dataset.mobileView = next;
  document.querySelectorAll("[data-mobile-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-mobile-mode") === next);
  });
  // Always start Split view with 3D Scene Layers collapsed so the compact preview stays unobstructed
  if (next === "split" && isMobileViewport() && $("layersPanel")) {
    $("layersPanel").classList.add("mobile-collapsed");
  }
  if (next !== "setup") {
    requestAnimationFrame(() => viewer.requestRender());
  }
}

document.querySelectorAll("[data-mobile-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setMobileView(btn.getAttribute("data-mobile-mode")));
});
if ($("btnMobileGuide")) {
  $("btnMobileGuide").addEventListener("click", () => openWelcomeModal());
}
if ($("layersHeader") && $("layersPanel")) {
  $("layersHeader").addEventListener("click", () => {
    if (!isMobileViewport()) return;
    $("layersPanel").classList.toggle("mobile-collapsed");
  });
  if (isMobileViewport()) {
    $("layersPanel").classList.add("mobile-collapsed");
  }
}
function syncExportActionsPlacement() {
  const exp = $("exportActions");
  const topBar = document.querySelector(".top-bar");
  const bottomStack = document.querySelector(".bottom-left-stack");
  if (!exp || !topBar || !bottomStack) return;
  if (isMobileViewport()) {
    if (exp.parentElement !== bottomStack) bottomStack.appendChild(exp);
  } else {
    if (exp.parentElement !== topBar) topBar.appendChild(exp);
  }
}

syncExportActionsPlacement();

window.addEventListener("resize", () => {
  const nowMobile = isMobileViewport();
  if ($("layersPanel")) {
    if (!nowMobile) {
      $("layersPanel").classList.remove("mobile-collapsed");
    } else if (!wasMobileViewport) {
      // Crossing from desktop -> mobile (e.g. resizing window or toggling DevTools mobile view)
      $("layersPanel").classList.add("mobile-collapsed");
    }
  }
  wasMobileViewport = nowMobile;
  syncExportActionsPlacement();
  viewer.requestRender();
});

// Default to Fast mesh quality on mobile touch devices to avoid browser WASM RAM pressure
if (IS_MOBILE_OS || (isMobileViewport() && navigator.maxTouchPoints > 0)) {
  state.meshQuality = "fast";
  document.querySelectorAll("#segMeshQuality .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.val === "fast");
  });
}

applyModeUI("custom_1piece_tpu", true);
state.lastSnapshot = takeSnapshot();
updateUndoButtons();
api.detectAndInit().then(async ({ mode }) => {
  if (mode === "browser") {
    if ($("scanFusionMethod")) $("scanFusionMethod").value = "spherical";
    if ($("wrapFusionMethod")) $("wrapFusionMethod").classList.add("hidden");
    if ($("browserFusionNote")) $("browserFusionNote").classList.remove("hidden");
  }
  await loadReferenceAssets();
  const params = new URLSearchParams(window.location.search);
  const scanId = params.get("scan");
  if (scanId && mode === "flask") {
    try {
      state.scanJobId = scanId;
      await pollScanFusion(scanId);
    } catch (e) {
      console.error("Failed to auto-load scan:", e);
    }
  }
  const jobId = params.get("job");
  if (jobId && mode === "flask") {
    try {
      const d = await api.getJob(jobId);
      if (d && d.status === "done" && d.manifest && d.audit) {
        applyConfigToUI(d.manifest.config);
        await loadJobResultsInto3D(jobId, d.manifest, d.audit);
      }
    } catch (e) {
      console.error("Failed to auto-load job:", e);
    }
  }
});
