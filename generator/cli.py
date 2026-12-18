#!/usr/bin/env python3
"""Headless CLI for Steam Frame Ambilight Pro - Custom & Generic Facial Interface Generator.

Examples:
  # 1. Custom face-fitted 2-piece gasket averaging 2 iPhone scans (all hardware features enabled):
  .venv/bin/python -m generator.cli --mode custom_face --scans scan1.ply scan2.ply --out-dir outputs/my_gasket

  # 2. Default 8.0 mm stock-cushion magnetic spacer (Pod Mount ON, LED Cradles & Wire Routing OFF):
  .venv/bin/python -m generator.cli --mode stock_spacer --no-led-cradles --no-wire-routing --pod-mount --out-dir outputs/pod_only_spacer

  # 3. Default stock-shape 2-piece kit, pegless Velcro-ready, custom magnets:
  .venv/bin/python -m generator.cli --mode stock_2piece --peg-mode velcro_pegless --magnet-preset 5x2 --out-dir outputs/stock_velcro
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from .engine import default_config, generate_interface
from .face_fusion import fuse_face_scans, place_face_in_headset
from .verify import audit_and_package


def main():
    p = argparse.ArgumentParser(description="Steam Frame Ambilight Pro - Custom & Generic Facial Interface Generator CLI")
    p.add_argument("--mode", choices=["custom_face", "custom_1piece_tpu", "stock_spacer", "stock_2piece"], default="stock_spacer")
    p.add_argument("--config", type=Path, default=None, help="Optional JSON config file to start from")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for STLs, audit & ZIP")
    p.add_argument("--valve-cad", type=Path, default=None, help="Optional path to full Valve CAD directory")

    # Multi-scan face inputs (custom_face mode)
    p.add_argument("--scans", type=Path, nargs="+", default=None, help="1..N face scans (.ply/.obj/.stl/.glb)")
    p.add_argument("--unit-mode", choices=["auto", "m", "cm", "mm"], default="auto")
    p.add_argument("--orientation", choices=["y_up_z_fwd", "y_up_z_back", "z_up_y_neg_fwd", "z_up_y_pos_fwd"], default="y_up_z_fwd")
    p.add_argument("--eye-relief", type=float, default=None, help="Eye relief in mm (pupil -> lens plane)")
    p.add_argument("--face-pitch", type=float, default=None, help="Face pitch in degrees")
    p.add_argument("--ipd", type=float, default=None, help="IPD in mm for optical audit")

    # 3 Independent Hardware Feature Toggles
    p.add_argument("--led-cradles", dest="enable_led_cradles", action="store_true", default=None)
    p.add_argument("--no-led-cradles", dest="enable_led_cradles", action="store_false")
    p.add_argument("--wire-routing", dest="enable_wire_routing", action="store_true", default=None)
    p.add_argument("--no-wire-routing", dest="enable_wire_routing", action="store_false")
    p.add_argument("--pod-mount", dest="enable_pod_mount", action="store_true", default=None)
    p.add_argument("--no-pod-mount", dest="enable_pod_mount", action="store_false")
    p.add_argument("--tundra-mount", dest="enable_tundra_mount", action="store_true", default=None)
    p.add_argument("--no-tundra-mount", dest="enable_tundra_mount", action="store_false")

    # Print target, magnets, pegs, spacer & extras
    p.add_argument("--print-target", choices=["fdm", "mjf", "both"], default=None)
    p.add_argument("--magnet-preset", choices=["5x2", "5x3", "6x2", "7x2", "custom"], default=None)
    p.add_argument("--magnet-d", type=float, default=None)
    p.add_argument("--magnet-depth", type=float, default=None)
    p.add_argument("--spacer-dz", type=float, default=None)
    p.add_argument("--wing-z-shift", type=float, default=None)
    p.add_argument("--peg-mode", choices=["pegged", "velcro_pegless"], default=None)
    p.add_argument("--peg-preset", choices=["std", "fdm_strong", "heavy", "custom"], default=None)
    p.add_argument("--peg-count", type=int, default=None)
    p.add_argument("--peg-neck-d", type=float, default=None)
    p.add_argument("--peg-head-d", type=float, default=None)
    p.add_argument("--brow-text", type=str, default=None)
    p.add_argument("--mold", dest="build_mold", action="store_true", default=None)
    p.add_argument("--no-mold", dest="build_mold", action="store_false")
    p.add_argument("--fit-ring", dest="build_fit_check_ring", action="store_true", default=None)
    p.add_argument("--no-fit-ring", dest="build_fit_check_ring", action="store_false")
    args = p.parse_args()

    cfg = default_config(args.mode)
    if args.config:
        cfg.update(json.load(open(args.config)))
    cfg["mode"] = args.mode

    overrides = dict(
        enable_led_cradles=args.enable_led_cradles,
        enable_wire_routing=args.enable_wire_routing,
        enable_pod_mount=args.enable_pod_mount,
        enable_tundra_mount=args.enable_tundra_mount,
        print_target=args.print_target,
        magnet_preset=args.magnet_preset,
        magnet_d=args.magnet_d,
        magnet_depth=args.magnet_depth,
        spacer_dz_mm=args.spacer_dz,
        wing_z_shift_mm=args.wing_z_shift,
        peg_mode=args.peg_mode,
        peg_preset=args.peg_preset,
        peg_count=args.peg_count,
        peg_neck_d=args.peg_neck_d,
        peg_head_d=args.peg_head_d,
        eye_relief_mm=args.eye_relief,
        face_pitch_deg=args.face_pitch,
        ipd_mm=args.ipd,
        brow_text=args.brow_text,
        build_mold=args.build_mold,
        build_fit_check_ring=args.build_fit_check_ring,
    )
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    placed_face = None

    if cfg["mode"] in ("custom_face", "custom_1piece_tpu"):
        if not args.scans:
            print(f"ERROR: --mode {cfg['mode']} requires --scans <scan1.ply> [scan2.ply ...]", file=sys.stderr)
            sys.exit(2)
        print(f"[1/3] Fusing {len(args.scans)} face scan(s)...")
        fdir = out_dir / "face_fusion"
        frep = fuse_face_scans(args.scans, fdir, unit_mode=args.unit_mode, orientation=args.orientation,
                               progress_cb=lambda s, pct: print(f"  ({pct:3d}%) {s}"))
        lm = frep["landmarks_auto"]
        ss = frep.get("sweet_spot_auto") or {}
        base_pitch = float(ss.get("base_pitch_deg", 0.0))
        cfg["base_pitch_deg"] = base_pitch
        placed_face = out_dir / "placed_face.ply"
        pinfo = place_face_in_headset(
            frep["fused_mesh"], placed_face,
            lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
            eye_relief_mm=float(cfg["eye_relief_mm"]),
            face_pitch_deg=float(cfg["face_pitch_deg"]),
            shift_xyz=tuple(cfg["shift_xyz"]),
            base_pitch_deg=base_pitch,
        )
        if args.ipd is None:
            cfg["ipd_mm"] = float(min(72.0, max(58.0, pinfo["measured_ipd_mm"])))
        print(f"  Placed face: IPD={pinfo['measured_ipd_mm']} mm, auto_pitch={base_pitch:+.1f} deg, nose_to_lens={pinfo['nose_to_lens_plane_mm']} mm")
        # Also create preview mesh for web UI inspection
        place_face_in_headset(
            frep["preview_mesh"], out_dir / "placed_face_preview.ply",
            lm["pupil_L"], lm["pupil_R"], lm["nose_tip"],
            eye_relief_mm=float(cfg["eye_relief_mm"]),
            face_pitch_deg=float(cfg["face_pitch_deg"]),
            shift_xyz=tuple(cfg["shift_xyz"]),
            base_pitch_deg=base_pitch,
        )

    print(f"[2/3] Generating CAD geometry ({cfg['mode']})...")
    manifest = generate_interface(
        cfg, out_dir, placed_face_mesh=placed_face, valve_cad_override=args.valve_cad,
        progress_cb=lambda s, pct: print(f"  ({pct:3d}%) {s}"),
    )

    print("[3/3] Running real-geometry 3D collision audit & ZIP packaging...")
    audit = audit_and_package(
        out_dir, manifest, valve_cad_override=args.valve_cad,
        progress_cb=lambda s, pct: print(f"  ({pct:3d}%) {s}"),
    )

    print("\n=== BUILD & AUDIT SUMMARY ===")
    print(f"  Status:    {audit['overall_status'].upper()} ({audit['errors']} errors, {audit['warnings']} warnings)")
    for ch in audit["checks"]:
        print(f"  [{ch['status'].upper():4s}] {ch['label']}: {ch['value']}")
    if audit["conflicts"]:
        print("\n  3D Collision Conflicts Exported:")
        for c in audit["conflicts"]:
            print(f"    - [{c['severity'].upper()}] {c['title']} -> {c['stl_file']}")
            print(f"      Fix: {c['fix_hint']}")
    print(f"\n  ZIP Bundle: {out_dir / audit['zip_bundle']}")


if __name__ == "__main__":
    main()
