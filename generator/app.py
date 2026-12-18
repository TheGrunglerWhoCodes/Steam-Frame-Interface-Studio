#!/usr/bin/env python3
"""Local Flask Web UI Backend for Steam Frame Ambilight Pro Interface Generator.

Run with:
    .venv/bin/python -m generator.app --port 5050
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import traceback
import uuid
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from flask import Flask, Response, jsonify, request, send_from_directory

from . import GEN_ROOT, REPO_ROOT, resolve_valve_cad
from .engine import (
    MAGNET_PRESETS,
    PEG_PRESETS,
    _get_cached_valve_base,
    build_fast_cushion_preview_stl,
    default_config,
    generate_interface,
    sample_sg08_stations,
)
from .face_fusion import compute_headset_transform, estimate_optimal_headset_pitch, fuse_face_scans, place_face_in_headset
from .verify import audit_and_package, solve_tight_eye_relief, solve_verified_autofix
from .webcam_reconstruct import reconstruct_webcam_face


def create_app(jobs_root: Path | None = None, valve_cad_override: Path | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(GEN_ROOT / "static"), static_url_path="/static")
    jobs_dir = Path(jobs_root) if jobs_root else (REPO_ROOT / "outputs" / "generator_jobs")
    scans_dir = jobs_dir / "scans"
    builds_dir = jobs_dir / "builds"
    scans_dir.mkdir(parents=True, exist_ok=True)
    builds_dir.mkdir(parents=True, exist_ok=True)

    scan_jobs: dict[str, dict] = {}
    build_jobs: dict[str, dict] = {}
    lock = threading.Lock()
    vc = resolve_valve_cad(valve_cad_override)

    # Pre-warm SG08 preview stations in background so the very first live-slider drag is ~80 ms!
    def _prewarm_caches():
        try:
            _, sg8, sg7, _ = _get_cached_valve_base(valve_cad_override)
            pc = default_config("custom_1piece_tpu")
            pc["phi_step_body"] = 0.85
            pc["phi_step_tip"] = 0.35
            pc["tip_cosine_pts"] = 8
            pc["n_w"] = 21
            sample_sg08_stations(pc, sg8, sg7, extract_sg07_contour=False)
        except Exception:
            pass

    threading.Thread(target=_prewarm_caches, daemon=True).start()

    @app.route("/")
    def index():
        return send_from_directory(str(GEN_ROOT / "static"), "index.html")

    @app.route("/api/defaults")
    def api_defaults():
        return jsonify(dict(
            defaults={m: default_config(m) for m in ("custom_face", "custom_1piece_tpu", "stock_spacer", "stock_2piece")},
            magnet_presets=MAGNET_PRESETS,
            peg_presets=PEG_PRESETS,
            full_valve_cad_detected=vc["full_cad_dir"] is not None,
        ))

    @app.route("/api/scans/upload", methods=["POST"])
    def api_scans_upload():
        files = request.files.getlist("scans")
        if not files:
            return jsonify(error="No scan files uploaded."), 400
        unit_mode = request.form.get("unit_mode", "auto")
        orientation = request.form.get("orientation", "y_up_z_fwd")
        fusion_method = request.form.get("fusion_method", "poisson")
        scan_id = uuid.uuid4().hex[:10]
        sdir = scans_dir / scan_id
        raw_dir = sdir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = []
        for idx, f in enumerate(files):
            fname = Path(f.filename or f"scan_{idx}.ply").name
            dst = raw_dir / fname
            f.save(str(dst))
            saved_paths.append(dst)

        with lock:
            scan_jobs[scan_id] = dict(status="running", stage="Queued...", progress=2, report=None, error=None)

        def worker():
            try:
                def cb(stage, pct):
                    with lock:
                        scan_jobs[scan_id]["stage"] = stage
                        scan_jobs[scan_id]["progress"] = pct

                rep = fuse_face_scans(saved_paths, sdir, unit_mode=unit_mode, orientation=orientation, fusion_method=fusion_method, progress_cb=cb)
                with lock:
                    scan_jobs[scan_id].update(status="done", stage="Fusion complete", progress=100, report=rep)
            except Exception as e:
                traceback.print_exc()
                with lock:
                    scan_jobs[scan_id].update(status="error", error=str(e))

        threading.Thread(target=worker, daemon=True).start()
        return jsonify(scan_job_id=scan_id)

    @app.route("/api/scans/webcam", methods=["POST"])
    def api_scans_webcam():
        payload = request.get_json(force=True)
        if not payload or not payload.get("views"):
            return jsonify(error="No webcam keyframes received."), 400
        scan_id = uuid.uuid4().hex[:10]
        sdir = scans_dir / scan_id
        sdir.mkdir(parents=True, exist_ok=True)
        try:
            rep = reconstruct_webcam_face(payload, sdir)
            with lock:
                scan_jobs[scan_id] = dict(status="done", stage="Webcam 3D scan complete", progress=100, report=rep, error=None)
            return jsonify(scan_job_id=scan_id, report=rep)
        except Exception as e:
            traceback.print_exc()
            return jsonify(error=str(e)), 400

    @app.route("/api/scans/<scan_id>")
    def api_scan_status(scan_id: str):
        with lock:
            st = scan_jobs.get(scan_id)
        if st is None:
            # Check disk if persisted from earlier session
            rep_p = scans_dir / scan_id / "fusion_report.json"
            if rep_p.exists():
                return jsonify(status="done", stage="Loaded from disk", progress=100, report=json.load(open(rep_p)), error=None)
            return jsonify(error="Scan job not found"), 404
        return jsonify(st)

    @app.route("/api/scans/<scan_id>/files/<path:relpath>")
    def api_scan_files(scan_id: str, relpath: str):
        return send_from_directory(str(scans_dir / scan_id), relpath)

    @app.route("/api/face/preview_transform", methods=["POST"])
    def api_face_preview():
        data = request.get_json(force=True)
        try:
            known_ipd = data.get("known_ipd_mm")
            base_pitch = float(data.get("base_pitch_deg", 0.0))
            sweet_spot = None
            scan_job_id = data.get("scan_job_id")
            if data.get("solve_sweet_spot") and scan_job_id:
                native_ply = scans_dir / scan_job_id / "fused_face_native.ply"
                if native_ply.exists():
                    sweet_spot = estimate_optimal_headset_pitch(
                        native_ply,
                        data["pupil_L"], data["pupil_R"], data["nose_tip"],
                        eye_relief_mm=float(data.get("eye_relief_mm", 16.5)),
                        known_ipd_mm=float(known_ipd) if known_ipd else None,
                        shift_xyz=tuple(float(x) for x in data.get("shift_xyz", [0.0, 0.0, 0.0])),
                    )
                    base_pitch = float(sweet_spot["base_pitch_deg"])
            T, info = compute_headset_transform(
                data["pupil_L"], data["pupil_R"], data["nose_tip"],
                eye_relief_mm=float(data.get("eye_relief_mm", 16.5)),
                face_pitch_deg=float(data.get("face_pitch_deg", 0.0)),
                shift_xyz=tuple(float(x) for x in data.get("shift_xyz", [0.0, 0.0, 0.0])),
                known_ipd_mm=float(known_ipd) if known_ipd else None,
                base_pitch_deg=base_pitch,
            )
            info["transform_4x4"] = T.tolist()
            if sweet_spot is not None:
                info["sweet_spot"] = sweet_spot
            return jsonify(info)
        except Exception as e:
            return jsonify(error=str(e)), 400

    @app.route("/api/face/solve_tight_fit", methods=["POST"])
    def api_solve_tight_fit():
        payload = request.get_json(force=True)
        try:
            scan_job_id = payload.get("scan_job_id")
            if not scan_job_id:
                return jsonify(error="No fused face scan available."), 400
            native_ply = scans_dir / scan_job_id / "fused_face_native.ply"
            if not native_ply.exists():
                return jsonify(error="Fused face mesh not found."), 404
            lm = payload.get("landmarks")
            if not lm and (scans_dir / scan_job_id / "fusion_report.json").exists():
                lm = json.load(open(scans_dir / scan_job_id / "fusion_report.json")).get("landmarks_auto")
            cfg = payload.get("config") or {}
            res = solve_tight_eye_relief(
                native_ply, lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
                cfg, valve_cad_override=valve_cad_override,
            )
            return jsonify(res)
        except Exception as e:
            traceback.print_exc()
            return jsonify(error=str(e)), 400

    @app.route("/api/preview/cushion", methods=["POST"])
    def api_preview_cushion():
        payload = request.get_json(force=True)
        cfg = payload.get("config") or {}
        scan_job_id = payload.get("scan_job_id")
        job_id = payload.get("job_id")
        landmarks = payload.get("landmarks")
        try:
            face_path = None
            T = None
            if scan_job_id:
                sdir = scans_dir / scan_job_id
                native_ply = sdir / "fused_face_native.ply"
                if native_ply.exists():
                    if not landmarks and (sdir / "fusion_report.json").exists():
                        landmarks = json.load(open(sdir / "fusion_report.json")).get("landmarks_auto")
                    if landmarks:
                        known_ipd = cfg.get("photogrammetry_known_ipd_mm") if cfg.get("photogrammetry_ipd_scale") else None
                        T, _ = compute_headset_transform(
                            landmarks["pupil_L"], landmarks["pupil_R"], landmarks["nose_tip"],
                            eye_relief_mm=float(cfg.get("eye_relief_mm", 16.5)),
                            face_pitch_deg=float(cfg.get("face_pitch_deg", 0.0)),
                            shift_xyz=tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])),
                            known_ipd_mm=float(known_ipd) if known_ipd else None,
                            base_pitch_deg=float(cfg.get("base_pitch_deg", 0.0)),
                        )
                        face_path = native_ply
            if face_path is None and job_id:
                cand = builds_dir / job_id / "placed_face.ply"
                if cand.exists():
                    face_path = cand
            if face_path is None:
                return jsonify(error="No face scan available for live cushion preview."), 400
            stl_bytes, meta = build_fast_cushion_preview_stl(
                cfg, face_path, transform_4x4=T, valve_cad_override=valve_cad_override
            )
            return Response(
                stl_bytes,
                mimetype="application/octet-stream",
                headers={
                    "X-Preview-Ms": str(meta["elapsed_ms"]),
                    "X-Preview-Tris": str(meta["tris"]),
                    "X-Preview-Hair-Warning": "1" if meta.get("hair_warning") else "0",
                    "X-Preview-Hair-Pct": str(meta.get("hair_coverage_pct", 0.0)),
                    "X-Preview-Hair-Bilateral-Pct": str(meta.get("bilateral_hair_pct", 0.0)),
                    "Cache-Control": "no-store",
                },
            )
        except Exception as e:
            traceback.print_exc()
            return jsonify(error=str(e)), 500

    @app.route("/api/generate", methods=["POST"])
    def api_generate():
        payload = request.get_json(force=True)
        cfg = payload.get("config") or {}
        scan_job_id = payload.get("scan_job_id")
        landmarks = payload.get("landmarks")
        job_id = uuid.uuid4().hex[:10]
        bdir = builds_dir / job_id
        bdir.mkdir(parents=True, exist_ok=True)

        with lock:
            build_jobs[job_id] = dict(status="running", stage="Starting build...", progress=2, manifest=None, audit=None, error=None)

        def worker(lm=landmarks):
            try:
                def set_prog(stage, pct):
                    with lock:
                        build_jobs[job_id]["stage"] = stage
                        build_jobs[job_id]["progress"] = int(pct)

                placed_face = None
                if cfg.get("mode", "custom_face") in ("custom_face", "custom_1piece_tpu"):
                    if not scan_job_id:
                        raise ValueError(f"{cfg.get('mode')} mode requires a fused face scan.")
                    sdir = scans_dir / scan_job_id
                    fused_ply = sdir / "fused_face_native.ply"
                    if not fused_ply.exists():
                        raise FileNotFoundError(f"Fused face mesh missing for scan {scan_job_id}")
                    if not lm:
                        rep = json.load(open(sdir / "fusion_report.json"))
                        lm = rep["landmarks_auto"]
                    set_prog("Placing fused face scan in Valve headset coordinates...", 6)
                    known_ipd = cfg.get("photogrammetry_known_ipd_mm") if cfg.get("photogrammetry_ipd_scale") else None
                    base_pitch = float(cfg.get("base_pitch_deg", 0.0))
                    placed_face = bdir / "placed_face.ply"
                    place_info = place_face_in_headset(
                        fused_ply, placed_face,
                        lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
                        eye_relief_mm=float(cfg.get("eye_relief_mm", 16.5)),
                        face_pitch_deg=float(cfg.get("face_pitch_deg", 0.0)),
                        shift_xyz=tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])),
                        known_ipd_mm=float(known_ipd) if known_ipd else None,
                        base_pitch_deg=base_pitch,
                    )
                    # Also save lightweight placed preview PLY for fast 3D result viewer overlay
                    prev_ply = sdir / "fused_face_preview.ply"
                    if prev_ply.exists():
                        place_face_in_headset(
                            prev_ply, bdir / "placed_face_preview.ply",
                            lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
                            eye_relief_mm=float(cfg.get("eye_relief_mm", 16.5)),
                            face_pitch_deg=float(cfg.get("face_pitch_deg", 0.0)),
                            shift_xyz=tuple(float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])),
                            known_ipd_mm=float(known_ipd) if known_ipd else None,
                            base_pitch_deg=base_pitch,
                        )
                    with open(bdir / "face_placement.json", "w") as f:
                        json.dump(place_info, f, indent=2)

                manifest = generate_interface(
                    cfg, bdir, placed_face_mesh=placed_face,
                    valve_cad_override=valve_cad_override,
                    progress_cb=lambda s, p: set_prog(s, 8 + int(p * 0.62)),
                )
                audit = audit_and_package(
                    bdir, manifest, valve_cad_override=valve_cad_override,
                    progress_cb=lambda s, p: set_prog(s, 70 + int(p * 0.30)),
                )
                with lock:
                    build_jobs[job_id].update(status="done", stage="Complete!", progress=100, manifest=manifest, audit=audit)
            except Exception as e:
                traceback.print_exc()
                with lock:
                    build_jobs[job_id].update(status="error", error=str(e))

        threading.Thread(target=worker, daemon=True).start()
        return jsonify(job_id=job_id)

    @app.route("/api/jobs/<job_id>")
    def api_job_status(job_id: str):
        with lock:
            st = build_jobs.get(job_id)
        if st is None:
            bdir = builds_dir / job_id
            mp, ap = bdir / "build_manifest.json", bdir / "audit_report.json"
            if mp.exists() and ap.exists():
                return jsonify(
                    status="done", stage="Loaded from disk", progress=100,
                    manifest=json.load(open(mp)), audit=json.load(open(ap)), error=None,
                )
            return jsonify(error="Build job not found"), 404
        return jsonify(st)

    @app.route("/api/jobs/<job_id>/autofix", methods=["POST"])
    def api_job_autofix(job_id: str):
        bdir = builds_dir / job_id
        if not (bdir / "audit_report.json").exists():
            return jsonify(error="Job audit report not found"), 404
        payload = request.get_json(silent=True) or {}
        conflict_ids = payload.get("conflict_ids")
        try:
            res = solve_verified_autofix(bdir, conflict_ids=conflict_ids, valve_cad_override=valve_cad_override)
            return jsonify(res)
        except Exception as e:
            traceback.print_exc()
            return jsonify(error=str(e)), 500

    @app.route("/api/jobs/<job_id>/files/<path:relpath>")
    def api_job_files(job_id: str, relpath: str):
        return send_from_directory(str(builds_dir / job_id), relpath)

    @app.route("/api/assets/valve/<path:relpath>")
    def api_valve_assets(relpath: str):
        # Serve vendored preview, core/, or head_strap/ reference STLs
        parts = Path(relpath).parts
        if len(parts) == 1 and parts[0] == "steam_frame_headset_preview.stl":
            p = GEN_ROOT / "assets" / "valve_cad"
            if (p / parts[0]).exists():
                return send_from_directory(str(p), parts[0])
        if len(parts) == 2 and parts[0] == "core":
            return send_from_directory(str(vc["core"]), parts[1])
        if len(parts) == 2 and parts[0] == "head_strap":
            return send_from_directory(str(vc["head_strap"]), parts[1])
        return jsonify(error="Asset not found"), 404

    @app.route("/api/assets/webcam/<filename>")
    def api_webcam_assets(filename: str):
        wc_dir = GEN_ROOT / "assets" / "webcam_scanner"
        if (wc_dir / filename).is_file():
            return send_from_directory(str(wc_dir), filename)
        return jsonify(error="Webcam asset not found"), 404

    @app.route("/api/assets/locked/<filename>")
    def api_locked_assets(filename: str):
        for folder in (
            GEN_ROOT / "assets" / "locked",
            REPO_ROOT / "outputs" / "cad_rev6_final",
            REPO_ROOT / "outputs" / "cad_rev5_final",
            REPO_ROOT / "outputs" / "redux_v0_5" / "cad_pod_xiao",
            REPO_ROOT / "outputs" / "tundra_brow_mount",
        ):
            if (folder / filename).exists():
                resp = send_from_directory(str(folder), filename)
                resp.headers["Cache-Control"] = "no-cache"
                return resp
        return jsonify(error="Locked asset not found"), 404

    return app


def main():
    parser = argparse.ArgumentParser(description="Steam Frame Ambilight Pro - Local Interface Generator Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--jobs-dir", type=Path, default=None)
    parser.add_argument("--valve-cad", type=Path, default=None)
    args = parser.parse_args()

    app = create_app(jobs_root=args.jobs_dir, valve_cad_override=args.valve_cad)
    print(f"\n=== Steam Frame Interface Studio running at http://{args.host}:{args.port} ===\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
