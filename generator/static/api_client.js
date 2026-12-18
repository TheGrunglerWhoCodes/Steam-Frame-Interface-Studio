/**
 * Dual-Mode API Client for Steam Frame Interface Studio.
 *
 * Automatically selects:
 *   1. Local Flask Backend (`mode = "flask"`) when running on a local Flask server (`127.0.0.1:5050`).
 *   2. 100% Client-Side Browser Pyodide + manifold-3d WASM (`mode = "browser"`) when hosted on
 *      GitHub Pages or any static web host (or forced with `?engine=browser`).
 */

export class StudioApiClient {
  constructor() {
    this.mode = "detecting"; // "flask" | "browser"
    this.worker = null;
    this._rpcSeq = 1;
    this._pending = new Map();
    this._scanBlobUrls = [];
    this._jobBlobUrls = [];
    this._initCallbacks = [];
    this.readyPromise = null;
    this.isReady = false;
    this.initError = null;
    this.siteBaseUrl = new URL("./", window.location.href).href;
  }

  onInitProgress(cb) {
    this._initCallbacks.push(cb);
  }

  _emitInit(stage, pct, state = "loading") {
    for (const cb of this._initCallbacks) {
      try {
        cb({ stage, pct, state, mode: this.mode });
      } catch (_) {}
    }
  }

  async detectAndInit() {
    const params = new URLSearchParams(window.location.search);
    const forceBrowser = params.get("engine") === "browser";
    const forceFlask = params.get("engine") === "flask";
    const isLocalHost = window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost";

    if (!forceBrowser && (forceFlask || isLocalHost)) {
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 1200);
        const r = await fetch("/api/defaults", { signal: ctrl.signal, cache: "no-store" });
        clearTimeout(t);
        if (r.ok) {
          const ct = r.headers.get("content-type") || "";
          if (ct.includes("application/json")) {
            const j = await r.json();
            if (j && j.defaults) {
              this.mode = "flask";
              this.isReady = true;
              this._emitInit("Local Python Engine Ready", 100, "ready");
              return { mode: "flask", defaults: j };
            }
          }
        }
      } catch (_) {
        if (forceFlask) throw new Error("Local Flask backend not reachable.");
      }
    }

    // Fall back to 100% client-side GitHub Pages / Browser Pyodide + manifold-3d WASM!
    this.mode = "browser";
    this._emitInit("Starting browser CAD Web Worker...", 3, "loading");
    this.worker = new Worker(new URL("./pyodide_worker.js?v=6", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev) => this._onWorkerMessage(ev.data);
    this.worker.onerror = (err) => {
      const msg = err?.message || "Browser Web Worker failed to start";
      this.initError = msg;
      this._emitInit(`CAD Engine Error: ${msg}`, 0, "error");
    };

    this.readyPromise = this._rpc("init", { baseUrl: this.siteBaseUrl })
      .then(() => {
        this.isReady = true;
        this._emitInit("Browser WASM Engine Ready • 100% Local", 100, "ready");
        return { mode: "browser" };
      })
      .catch((err) => {
        const raw = err?.message || String(err);
        console.error("[StudioApiClient] Browser CAD engine init failed:", raw);
        const lastLine = raw.trim().split("\n").pop() || raw;
        this.initError = lastLine;
        this._emitInit(`Engine Load Failed: ${lastLine.slice(0, 120)}`, 0, "error");
        throw err;
      });

    return { mode: "browser", readyPromise: this.readyPromise };
  }

  _onWorkerMessage(msg) {
    if (!msg) return;
    if (msg.type === "init_progress") {
      this._emitInit(msg.stage, msg.pct, msg.pct >= 100 ? "ready" : "loading");
      return;
    }
    if (msg.type === "rpc_progress") {
      const entry = this._pending.get(msg.id);
      if (entry && entry.onProgress) entry.onProgress(msg.stage, msg.pct);
      return;
    }
    const entry = this._pending.get(msg.id);
    if (!entry) return;
    this._pending.delete(msg.id);
    if (msg.ok) {
      entry.resolve(msg.result);
    } else {
      entry.reject(new Error(msg.error || "Worker command failed"));
    }
  }

  _rpc(cmd, payload, { transfer = [], onProgress = null } = {}) {
    return new Promise((resolve, reject) => {
      const id = this._rpcSeq++;
      this._pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ id, cmd, payload }, transfer);
    });
  }

  async ensureReady() {
    if (this.mode === "flask" || this.isReady) return;
    if (this.readyPromise) await this.readyPromise;
  }

  valveAssetUrl(relpath) {
    if (this.mode === "flask") return `/api/assets/valve/${relpath}`;
    return new URL(`assets/valve_cad/${relpath}`, this.siteBaseUrl).href;
  }

  lockedAssetUrl(filename) {
    if (this.mode === "flask") return `/api/assets/locked/${filename}`;
    // Strip query string when resolving static path, preserve cache busting
    return new URL(`assets/locked/${filename}`, this.siteBaseUrl).href;
  }

  webcamAssetUrl(filename) {
    if (this.mode === "flask") return `/api/assets/webcam/${filename}`;
    return new URL(`assets/webcam_scanner/${filename}`, this.siteBaseUrl).href;
  }

  revokeJobBlobs() {
    for (const u of this._jobBlobUrls) {
      try {
        URL.revokeObjectURL(u);
      } catch (_) {}
    }
    this._jobBlobUrls = [];
  }

  revokeScanBlobs() {
    for (const u of this._scanBlobUrls) {
      try {
        URL.revokeObjectURL(u);
      } catch (_) {}
    }
    this._scanBlobUrls = [];
  }

  async getScanFileUrl(scanId, relpath) {
    if (this.mode === "flask") {
      return `/api/scans/${scanId}/files/${relpath}?t=${Date.now()}`;
    }
    await this.ensureReady();
    this.revokeScanBlobs();
    const { bytes } = await this._rpc("read_file", { scope: "scans", jobId: scanId, relpath });
    const url = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
    this._scanBlobUrls.push(url);
    return url;
  }

  async getJobFileUrl(jobId, relpath, mime = "application/octet-stream") {
    if (this.mode === "flask") {
      return `/api/jobs/${jobId}/files/${relpath}`;
    }
    await this.ensureReady();
    const { bytes } = await this._rpc("read_file", { scope: "builds", jobId, relpath });
    const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    this._jobBlobUrls.push(url);
    return url;
  }

  async uploadAndFuseScans(files, { unit_mode, orientation, fusion_method }, onProgress) {
    if (this.mode === "flask") {
      const fd = new FormData();
      for (const f of files) fd.append("scans", f);
      fd.append("unit_mode", unit_mode);
      fd.append("orientation", orientation);
      fd.append("fusion_method", fusion_method);
      const res = await fetch("/api/scans/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      const scanId = data.scan_job_id;
      while (true) {
        const r = await fetch(`/api/scans/${scanId}`);
        const d = await r.json();
        if (onProgress) onProgress(d.stage, d.progress);
        if (d.status === "error") throw new Error(d.error || "Fusion failed");
        if (d.status === "done") return { scan_job_id: scanId, report: d.report };
        await new Promise((ok) => setTimeout(ok, 500));
      }
    }

    if (onProgress && !this.isReady) {
      onProgress("Waiting for browser CAD engine to finish loading...", 4);
    }
    await this.ensureReady();
    const isMobileOS = /iPad|iPhone|iPod|Android/i.test(navigator.userAgent || "")
      || (navigator.platform === "MacIntel" && (navigator.maxTouchPoints || 0) > 1);
    // Stream & compress scans 1-by-1 so peak WASM RAM stays at 1 scan even for multi-scan uploads!
    const { scan_job_id } = await this._rpc("begin_scan_batch", {});
    const stagedInfos = [];
    const total = files.length;
    for (let i = 0; i < total; i++) {
      const f = files[i];
      if (onProgress) {
        const pct = Math.round(5 + (i / Math.max(total, 1)) * 35);
        onProgress(`Compressing & cropping scan ${i + 1}/${total} (${f.name})...`, pct);
      }
      const ab = await f.arrayBuffer();
      const info = await this._rpc(
        "ingest_scan",
        {
          scan_job_id,
          index: i,
          name: f.name,
          bytes: ab,
          unit_mode,
          orientation,
          low_mem: isMobileOS,
        },
        { transfer: [ab] },
      );
      stagedInfos.push(info);
    }
    return this._rpc(
      "fuse_scan_batch",
      { scan_job_id, staged_infos: stagedInfos, fusion_method, low_mem: isMobileOS },
      {
        onProgress: onProgress
          ? (stage, pct) => onProgress(stage, Math.round(40 + (pct / 100) * 60))
          : null,
      },
    );
  }

  async reconstructWebcamScan(payload, onProgress) {
    if (this.mode === "flask") {
      if (onProgress) onProgress("Reconstructing 3D face mesh from webcam keyframes...", 25);
      const res = await fetch("/api/scans/webcam", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Webcam reconstruction failed");
      if (onProgress) onProgress("Webcam 3D face scan complete!", 100);
      return data;
    }

    if (onProgress && !this.isReady) {
      onProgress("Waiting for browser CAD engine to finish loading...", 5);
    }
    await this.ensureReady();
    return this._rpc("reconstruct_webcam_scan", payload, { onProgress });
  }

  async getScanStatus(scanId) {
    if (this.mode !== "flask") throw new Error("Scan resume URLs require local Flask mode.");
    const r = await fetch(`/api/scans/${scanId}`);
    if (!r.ok) throw new Error("Scan not found");
    return r.json();
  }

  async previewFaceTransform(payload) {
    if (this.mode === "flask") {
      const res = await fetch("/api/face/preview_transform", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = await res.json();
      if (!res.ok) throw new Error(d.error || "Preview transform failed");
      return d;
    }
    await this.ensureReady();
    return this._rpc("preview_transform", payload);
  }

  async solveTightFit(payload) {
    if (this.mode === "flask") {
      const res = await fetch("/api/face/solve_tight_fit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = await res.json();
      if (!res.ok) throw new Error(d.error || "Auto-Snugness Tight solve failed");
      return d;
    }
    await this.ensureReady();
    return this._rpc("solve_tight_fit", payload);
  }

  async previewCushion(payload, signal = null) {
    if (this.mode === "flask") {
      const res = await fetch("/api/preview/cushion", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`Preview HTTP ${res.status}`);
      const ms = Number(res.headers.get("X-Preview-Ms") || 0);
      const hair_warning = res.headers.get("X-Preview-Hair-Warning") === "1";
      const hair_coverage_pct = Number(res.headers.get("X-Preview-Hair-Pct") || 0);
      const bilateral_hair_pct = Number(res.headers.get("X-Preview-Hair-Bilateral-Pct") || 0);
      const buf = await res.arrayBuffer();
      return { stl: buf, elapsed_ms: ms, hair_warning, hair_coverage_pct, bilateral_hair_pct };
    }
    await this.ensureReady();
    const { stl, meta } = await this._rpc("preview_cushion", payload);
    return {
      stl,
      elapsed_ms: meta?.elapsed_ms || 0,
      hair_warning: !!meta?.hair_warning,
      hair_coverage_pct: Number(meta?.hair_coverage_pct || 0),
      bilateral_hair_pct: Number(meta?.bilateral_hair_pct || 0),
    };
  }

  async generateInterface(payload, onProgress) {
    if (this.mode === "flask") {
      const res = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Generation failed to start");
      const jobId = data.job_id;
      while (true) {
        const r = await fetch(`/api/jobs/${jobId}`);
        const d = await r.json();
        if (onProgress) onProgress(d.stage, d.progress);
        if (d.status === "error") throw new Error(d.error || "Build failed");
        if (d.status === "done") return { job_id: jobId, manifest: d.manifest, audit: d.audit };
        await new Promise((ok) => setTimeout(ok, 650));
      }
    }

    if (onProgress && !this.isReady) {
      onProgress("Waiting for browser CAD engine to finish loading...", 3);
    }
    await this.ensureReady();
    return this._rpc("generate", payload, { onProgress });
  }

  async autofixJob(jobId, conflictIds = null) {
    if (this.mode === "flask") {
      const res = await fetch(`/api/jobs/${jobId}/autofix`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conflict_ids: conflictIds }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Solver failed");
      return data;
    }
    await this.ensureReady();
    return this._rpc("autofix", { job_id: jobId, conflict_ids: conflictIds });
  }

  async getJob(jobId) {
    if (this.mode !== "flask") return null;
    const r = await fetch(`/api/jobs/${jobId}`);
    if (!r.ok) return null;
    return r.json();
  }
}
