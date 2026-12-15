"""THUBO I39 foot: the I38 foot (reinforced motor joint) with a new sole outline.

The I38 sole is 160 x 88 mm, the same on both sides of the ankle. With the legs 110 mm apart that leaves 22 mm
between the two feet, and 1 degree of error at each hip roll takes 11.6 mm of it. Here the inner side of each
sole is cut back and its inner corners are cut off; the outer side is a little wider.

    python build39.py            # writes ../I39_L6.step/.stl, ../I39_R6.step/.stl, ../I39_pair.step, ../I39_report.json

Foot frame (as I38): x forward, y to the robot's left, the ankle roll axis along x at z = -2, sole plate z -59..-55.
"""
import json
from pathlib import Path
import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = HERE.parent
HIP = 55.                      # a leg's centre line from the middle of the robot, mm
X0, X1 = -60., 100.            # heel and toe from the ankle, as before
Z0, Z1 = -59., -55.            # the 4 mm plate, as before
INNER = 28.                    # sole edge on the side of the other foot, from the leg's centre line (was 44)
OUTER = 48.                    # sole edge on the outside (was 44)
TOE = (45., 18.)               # inner front corner cut off: along x, across
HEEL = (20., 10.)              # inner rear corner cut off
RADIUS = 8.                    # corners, as before
OLD = 44.
SPACER = 2 * (HIP - INNER)     # between the two soles with the legs straight


def points(side):
    """Corners of the sole of one foot in its own frame ('L': the other foot is at -y)."""
    s = -1. if side == 'L' else 1.; yi, yo = s * INNER, -s * OUTER
    return [(X0, yo), (X1, yo), (X1, yi - s * TOE[1]), (X1 - TOE[0], yi), (X0 + HEEL[0], yi), (X0, yi - s * HEEL[1])]


def prism(side, z0, z1):
    return cq.Workplane('XY', origin=(0, 0, z0)).polyline(points(side)).close().extrude(z1 - z0).edges('|Z').fillet(RADIUS).val()


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane('XY', origin=((x0 + x1) / 2, (y0 + y1) / 2, z0)).box(x1 - x0, y1 - y0, z1 - z0, centered=(True, True, False)).val()


def bounds(o):
    t = o.BoundingBox(); return np.round([t.xmin, t.ymin, t.zmin, t.xmax, t.ymax, t.zmax], 3).tolist()


def spin(o, a):
    return o.rotate((0, 0, -2), (1, 0, -2), a)


def build():
    report = dict(inner_mm=INNER, outer_mm=OUTER, toe_cut_mm=TOE, heel_cut_mm=HEEL, gap_between_soles_mm=SPACER, gap_before_mm=2 * (HIP - OLD)); pair = cq.Assembly(name='THUBO_I39')
    for s in 'LR':
        old = cq.Shape.importBrep(str(HERE / f'{s}38.brep'))
        wider = prism(s, Z0, Z1).cut(box(X0 - 1, X1 + 1, -OLD, OLD, Z0 - 1, Z1 + 1))          # the strip the outer side gains
        part = old.intersect(prism(s, -70, 40)).fuse(wider).clean()
        assert part.isValid() and len(part.Solids()) == 1, s
        above = box(-70, 110, -60, 60, Z1 + .001, 40)
        assert abs(part.intersect(above).Volume() - old.intersect(above).Volume()) < .01          # nothing above the plate changed: motor joint, walls, braces
        frame = cq.Shape.importBrep(str(HERE / f'{s}5.brep')); clear = min(part.distance(spin(frame, a)) for a in range(-30, 31, 10))
        flat = part.translate((0, 0, -Z0)); flat.exportStep(str(OUT / f'I39_{s}6.step')); flat.exportStl(str(OUT / f'I39_{s}6.stl'), .025, .10, relative=False)
        part.exportBrep(str(HERE / f'{s}39.brep')); pair.add(part.translate((-50, HIP if s == 'L' else -HIP, 103)), name=f'{s}6_I39', color=cq.Color('steelblue'))
        plate = part.intersect(box(-70, 110, -60, 60, Z0 + 1.9, Z0 + 2.1)).Volume() / .2
        report[s] = dict(bounds=bounds(part), volume_mm3=round(part.Volume()), volume_before_mm3=round(old.Volume()), sole_area_mm2=round(plate), sole_area_before_mm2=round(old.intersect(box(-70, 110, -60, 60, Z0 + 1.9, Z0 + 2.1)).Volume() / .2),
                         ankle_frame_clearance_mm=round(clear, 2))
        print(s, report[s], flush=True)
    pair.export(str(OUT / 'I39_pair.step'))
    spacer = cq.Workplane('XY').box(60, SPACER, 20, centered=(True, True, False)).edges('|Z').fillet(2).faces('>Z').workplane().text(f'{SPACER:.0f}', 12, -.6).val()          # held between the soles while the zero is taken
    spacer.exportStl(str(OUT / f'I39_zero_spacer_{SPACER:.0f}mm.stl'), .05, .2, relative=False); spacer.exportStep(str(OUT / f'I39_zero_spacer_{SPACER:.0f}mm.step'))
    (OUT / 'I39_report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    build()
