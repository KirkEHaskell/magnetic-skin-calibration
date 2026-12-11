"""Load Creality's official Ender-3 STEP assembly with part names, for fit checks.

Source: github.com/Creality3DPrinting/Ender-3 (GPL-3.0), cloned into ender3_repo/.
Coordinates are the STEP's own, in mm:
  +Y up (base rails at Y 0-40, top bar at Y 440-460)
  +Z toward the front (display side); the uprights sit at Z 0-20
  X left/right, centered; the left Z lead screw is at X -145, Z -21

The cq.Assembly importer rejects this file (repeated sub-assembly names), so this reads it
with OCP's XCAF reader directly. Loading takes ~15 s.
"""
from pathlib import Path

import cadquery as cq
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool

STEP = Path(__file__).parent / "ender3_repo" / "Ender-3 Mechanical" / "STP" / "01 MAIN ASM Ender_3.STEP"


def load_parts(skip=()):
    """Return [(path, shape)] for every leaf part, placed in world coordinates.
    path is the list of names from the top assembly down, e.g.
    ['01 MAIN ASM Ender_3', 'ASM X-Axis', 'ASM Printing Head', 'E plate'].
    Any part whose path contains a name in `skip` is left out."""
    doc = TDocStd_Document(TCollection_ExtendedString("ender3"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(STEP)) != IFSelect_RetDone:
        raise IOError(f"could not read {STEP}")
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(label):
        attr = TDataStd_Name()
        return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else "?"

    parts = []

    def walk(label, loc, path):
        ref = label
        if tool.IsReference_s(label):
            loc = loc * tool.GetLocation_s(label)
            ref = TDF_Label()
            tool.GetReferredShape_s(label, ref)
        path = path + [name(ref)]
        if any(s in path for s in skip):
            return
        if tool.IsAssembly_s(ref):
            kids = TDF_LabelSequence()
            tool.GetComponents_s(ref, kids)
            for i in range(1, kids.Length() + 1):
                walk(kids.Value(i), loc, path)
        else:
            parts.append((path, cq.Shape.cast(tool.GetShape_s(ref).Moved(loc))))

    top = TDF_LabelSequence()
    tool.GetFreeShapes(top)
    for i in range(1, top.Length() + 1):
        walk(top.Value(i), TopLoc_Location(), [])
    return parts


def to_assembly(parts, name="ender3", color=(0.6, 0.62, 0.66, 1.0)) -> cq.Assembly:
    """Pack loaded parts into a cq.Assembly (unique names) for export or the OCP viewer."""
    asm = cq.Assembly(name=name)
    for i, (path, shape) in enumerate(parts):
        asm.add(shape, name=f"{i:03d} {path[-1]}", color=cq.Color(*color))
    return asm


if __name__ == "__main__":
    parts = load_parts()
    groups = {}
    for path, _ in parts:
        groups[path[1] if len(path) > 2 else path[-1]] = groups.get(path[1] if len(path) > 2 else path[-1], 0) + 1
    print(f"{len(parts)} parts")
    for g, n in groups.items():
        print(f"  {g}: {n}")
