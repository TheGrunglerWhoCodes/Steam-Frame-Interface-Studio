"""Steam Frame Ambilight Pro - Custom & Generic Facial Interface Generator."""
from __future__ import annotations

from pathlib import Path

GEN_ROOT = Path(__file__).resolve().parent
REPO_ROOT = GEN_ROOT.parent
VENDORED_VALVE_CAD = GEN_ROOT / "assets" / "valve_cad"
VENDORED_LOCKED = GEN_ROOT / "assets" / "locked"


def resolve_valve_cad(override: str | Path | None = None) -> dict[str, Path | None]:
    """Locate Valve CAD assets (vendored turnkey pack + optional full 209-part CAD)."""
    full_dir: Path | None = None
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(VENDORED_VALVE_CAD)

    for c in candidates:
        if (c / "cad" / "head_strap" / "SOFT_GOODS__08.stl").exists():
            full_dir = c / "cad"
            break
        if (c / "head_strap" / "SOFT_GOODS__08.stl").exists() and len(list((c / "head_strap").glob("*.stl"))) > 20:
            full_dir = c
            break

    head_strap = VENDORED_VALVE_CAD / "head_strap"
    core = VENDORED_VALVE_CAD / "core"
    magnets = VENDORED_VALVE_CAD / "magnets.json"
    if not (head_strap / "SOFT_GOODS__08.stl").exists() and full_dir is not None:
        head_strap = full_dir / "head_strap"
        core = full_dir / "core"
        if (full_dir.parent / "work" / "magnets.json").exists():
            magnets = full_dir.parent / "work" / "magnets.json"

    return dict(
        head_strap=head_strap,
        core=core,
        magnets_json=magnets,
        full_cad_dir=full_dir,
    )


def resolve_data_file(filename: str) -> Path:
    """Locate a locked data JSON file across repo data/ or vendored generator/assets/data/."""
    for folder in (
        REPO_ROOT / "data",
        GEN_ROOT / "assets" / "data",
        VENDORED_LOCKED,
    ):
        cand = folder / filename
        if cand.exists():
            return cand
    return REPO_ROOT / "data" / filename


def resolve_locked_asset(filename: str) -> Path | None:
    """Locate a locked accessory STL/SVG/DXF across Rev 6, Pod v0.5, Tundra, or vendored assets."""
    for folder in (
        VENDORED_LOCKED,
        REPO_ROOT / "outputs" / "cad_rev6_final",
        REPO_ROOT / "outputs" / "redux_v0_5" / "cad_pod_xiao",
        REPO_ROOT / "outputs" / "tundra_brow_mount",
        REPO_ROOT / "outputs" / "cad_rev5_final",
    ):
        cand = folder / filename
        if cand.exists():
            return cand
    return None
