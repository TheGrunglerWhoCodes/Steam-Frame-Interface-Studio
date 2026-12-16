#!/usr/bin/env python3
"""Optional Valve Official Steam Frame STEP File Importer.

Extracts per-solid STLs from Valve's official core & head-strap STEP files into
generator/assets/valve_cad/ (for full 209-part collision audits or fresh rebuilds).

Usage:
  .venv/bin/python generator/extract_valve_cad.py \\
    --head-strap /path/to/Valve_Steam_frame_head_strap_*.stp \\
    --core /path/to/Valve_Steam_frame_core_module_*.stp
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.XCAFDoc import XCAFDoc_DocumentTool


def extract_step_file(step_path: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetLayerMode(True)
    reader.SetNameMode(True)
    reader.SetColorMode(False)
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {step_path}")
    if not reader.Transfer(doc):
        raise RuntimeError(f"Failed to transfer STEP document: {step_path}")

    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    lt = XCAFDoc_DocumentTool.LayerTool_s(doc.Main())
    layers = TDF_LabelSequence()
    lt.GetLayerLabels(layers)
    catalog = []
    for li in range(1, layers.Length() + 1):
        lab = layers.Value(li)
        ext = TCollection_ExtendedString()
        lt.GetLayer(lab, ext)
        lname = TCollection_AsciiString(ext).ToCString()
        shs = TDF_LabelSequence()
        lt.GetShapesOfLayer_s(lab, shs)
        k = 0
        for si in range(1, shs.Length() + 1):
            sh = st.GetShape_s(shs.Value(si))
            ex = TopExp_Explorer(sh, TopAbs_SOLID)
            while ex.More():
                so = ex.Current()
                ex.Next()
                k += 1
                safe = lname.replace(" ", "_").replace("/", "_")
                name = f"{safe}__{k:02d}"
                box = Bnd_Box()
                BRepBndLib.Add_s(so, box)
                p0, p1 = box.CornerMin(), box.CornerMax()
                props = GProp_GProps()
                BRepGProp.VolumeProperties_s(so, props)
                c = props.CentreOfMass()
                BRepMesh_IncrementalMesh(so, 0.05, False, 0.2, True)
                writer = StlAPI_Writer()
                writer.ASCIIMode = False
                writer.Write(so, str(out_dir / f"{name}.stl"))
                catalog.append(dict(
                    name=name, layer=lname,
                    bbox=[p0.X(), p0.Y(), p0.Z(), p1.X(), p1.Y(), p1.Z()],
                    volume=props.Mass(), centroid=[c.X(), c.Y(), c.Z()],
                ))
    with open(out_dir / "catalog.json", "w") as f:
        json.dump(catalog, f, indent=1)
    return catalog


def main():
    parser = argparse.ArgumentParser(description="Extract Valve Steam Frame STEP files for the generator")
    parser.add_argument("--head-strap", type=Path, help="Path to Valve_Steam_frame_head_strap_*.stp")
    parser.add_argument("--core", type=Path, help="Path to Valve_Steam_frame_core_module_*.stp")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "valve_cad")
    args = parser.parse_args()
    if args.head_strap:
        cat = extract_step_file(args.head_strap, args.out / "head_strap")
        print(f"Extracted {len(cat)} head-strap solids -> {args.out / 'head_strap'}")
    if args.core:
        cat = extract_step_file(args.core, args.out / "core")
        print(f"Extracted {len(cat)} core solids -> {args.out / 'core'}")


if __name__ == "__main__":
    main()
