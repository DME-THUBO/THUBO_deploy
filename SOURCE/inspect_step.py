"""List named solids, bounding boxes and volumes inside a STEP assembly."""
import sys
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document as Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp


def name_of(label):
    n = TDataStd_Name()
    return n.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), n) else '?'


def walk(tool, label, depth, out):
    shape = tool.GetShape_s(label)
    ref = label
    if tool.IsReference_s(label):
        from OCP.TDF import TDF_Label
        ref = TDF_Label()
        tool.GetReferredShape_s(label, ref)
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    b = box.Get() if not box.IsVoid() else (0,) * 6
    out.append((depth, name_of(label), name_of(ref), [round(v, 2) for v in b], round(g.Mass(), 1)))
    kids = TDF_LabelSequence()
    tool.GetComponents_s(ref, kids)
    for i in range(1, kids.Length() + 1):
        walk(tool, kids.Value(i), depth + 1, out)


def main(path, maxdepth=2):
    doc = Document(TCollection_ExtendedString('x'))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    r.ReadFile(path)
    r.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = TDF_LabelSequence()
    tool.GetFreeShapes(free)
    out = []
    for i in range(1, free.Length() + 1):
        walk(tool, free.Value(i), 0, out)
    for d, n, rn, b, v in out:
        if d <= maxdepth:
            print('  ' * d + f'{n} [{rn}] bbox={b} vol={v}')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
