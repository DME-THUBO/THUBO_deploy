"""THUBO I40 foot: the I38 foot (reinforced motor joint) with the sole outline that walked best in simulation.

SOURCE/foot_study.py walked about 1500 outlines, each with its own walking tables, under the errors of the real
robot. What it found: little sole towards the other foot (the feet need room: a soft hip lets the lifted foot swing
in), a lot of sole on the outside (the robot is lost when it tips outward; inward the other foot catches it), and the
two inner corners cut off; and a longer heel (the robot tipped over its heel first). The wide outer side and the
heel hang far over the bracket, so they get ribs.

    python build40.py            # writes ../I40_L6.step/.stl, ../I40_R6.step/.stl, ../I40_pair.step, ../I40_report.json

Foot frame (as I38): x forward, y to the robot's left, the ankle roll axis along x at z = -2, sole plate z -59..-55.
"""
import json
from pathlib import Path
import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = HERE.parent
HIP = 55.                      # a leg's centre line from the middle of the robot, mm
X0, X1 = -80., 100.            # heel and toe from the ankle (I38, I39: heel 60)
Z0, Z1 = -59., -55.            # the 4 mm plate, as before
INNER = 28.                    # sole edge on the side of the other foot, from the leg's centre line (I38: 44, I39: 28)
OUTER = 80.                    # sole edge on the outside (I38: 44, I39: 48)
TOE = (45., 18.)               # inner front corner cut off: along x, across
HEEL = (20., 10.)              # inner rear corner cut off
RADIUS = 8.                    # corners, as before
OLD = 44.
BLOCK = 22.                    # the bracket above the plate reaches this far to either side
SPACER = 2 * (HIP - INNER)     # between the two soles with the legs straight
# Ribs on the plate's outer side: (x, outward) of the foot and of the tip, height above the plate at the foot and at the tip, thickness
RIBS = [((-14., 20.), (-14., OUTER - 5.), 11., 2.5, 4.), ((21., 20.), (21., OUTER - 5.), 11., 2.5, 4.), ((56., 20.), (56., OUTER - 5.), 11., 2.5, 4.),
        ((62., 20.), (X1 - 9., OUTER - 9.), 9., 2.5, 4.), ((-20., 20.), (X0 + 9., OUTER - 9.), 9., 2.5, 4.),          # to the two outer corners
        ((-24., 13.), (X0 + 6., 13.), 9., 2.5, 4.), ((-24., -13.), (X0 + 6., -13.), 9., 2.5, 4.)]                     # under the longer heel


def points(side):
    """Corners of the sole of one foot in its own frame ('L': the other foot is at -y)."""
    s = -1. if side == 'L' else 1.; yi, yo = s * INNER, -s * OUTER
    return [(X0, yo), (X1, yo), (X1, yi - s * TOE[1]), (X1 - TOE[0], yi), (X0 + HEEL[0], yi), (X0, yi - s * HEEL[1])]


def prism(side, z0, z1):
    return cq.Workplane('XY', origin=(0, 0, z0)).polyline(points(side)).close().extrude(z1 - z0).edges('|Z').fillet(RADIUS).val()


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane('XY', origin=((x0 + x1) / 2, (y0 + y1) / 2, z0)).box(x1 - x0, y1 - y0, z1 - z0, centered=(True, True, False)).val()


def rib(side, a, b, h0, h1, t):
    """A wall standing on the plate from a to b (x, outward), h0 high at a and h1 at b."""
    o = 1. if side == 'L' else -1.; a = np.array([a[0], o * a[1]]); b = np.array([b[0], o * b[1]]); L = float(np.linalg.norm(b - a))
    wall = cq.Workplane('XZ').polyline([(0, Z1 - .5), (L, Z1 - .5), (L, Z1 + h1), (0, Z1 + h0)]).close().extrude(t / 2, both=True).val()
    return wall.rotate((0, 0, 0), (0, 0, 1), float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))).translate((a[0], a[1], 0))


def bounds(o):
    t = o.BoundingBox(); return np.round([t.xmin, t.ymin, t.zmin, t.xmax, t.ymax, t.zmax], 3).tolist()


def spin(o, a):
    return o.rotate((0, 0, -2), (1, 0, -2), a)


def build():
    report = dict(inner_mm=INNER, outer_mm=OUTER, toe_cut_mm=TOE, heel_cut_mm=HEEL, gap_between_soles_mm=SPACER, gap_before_mm=2 * (HIP - OLD), ribs=len(RIBS)); pair = cq.Assembly(name='THUBO_I40')
    for s in 'LR':
        old = cq.Shape.importBrep(str(HERE / f'{s}38.brep')); above = box(-100, 120, -100, 100, Z1 + .001, 40)
        upper = old.intersect(above); plate = prism(s, Z0, Z1); assert abs(upper.intersect(prism(s, Z1, 40)).Volume() - upper.Volume()) < .01          # the bracket stands wholly on the new plate
        part = plate.fuse(old.intersect(prism(s, -70, 40)))
        for r in RIBS:
            part = part.fuse(rib(s, *r).intersect(prism(s, -70, 40)))
        part = part.clean(); assert part.isValid() and len(part.Solids()) == 1, s
        assert abs(part.intersect(above).cut(old).Volume() - sum(rib(s, *r).intersect(above).cut(old).Volume() for r in RIBS)) < 30          # above the plate: the I38 bracket and the ribs, nothing else (ribs may cross: a few mm3)
        frame = cq.Shape.importBrep(str(HERE / f'{s}5.brep')); clear = min(part.distance(spin(frame, a)) for a in range(-30, 31, 5)); before = min(old.distance(spin(frame, a)) for a in range(-30, 31, 5))
        flat = part.translate((0, 0, -Z0)); flat.exportStep(str(OUT / f'I40_{s}6.step')); flat.exportStl(str(OUT / f'I40_{s}6.stl'), .025, .10, relative=False)
        part.exportBrep(str(HERE / f'{s}40.brep')); pair.add(part.translate((-50, HIP if s == 'L' else -HIP, 103)), name=f'{s}6_I40', color=cq.Color('steelblue'))
        area = lambda o: o.intersect(box(-100, 120, -100, 100, Z0 + 1.9, Z0 + 2.1)).Volume() / .2
        report[s] = dict(bounds=bounds(part), volume_mm3=round(part.Volume()), volume_I38_mm3=round(old.Volume()), sole_area_mm2=round(area(part)), sole_area_I38_mm2=round(area(old)),
                         ankle_frame_clearance_mm=round(clear, 2), ankle_frame_clearance_I38_mm=round(before, 2))
        print(s, report[s], flush=True); assert clear >= before - .01, 'a rib comes closer to the ankle frame than the I38 foot did'
    pair.export(str(OUT / 'I40_pair.step'))
    spacer = cq.Workplane('XY').box(60, SPACER, 20, centered=(True, True, False)).edges('|Z').fillet(2).faces('>Z').workplane().text(f'{SPACER:.0f}', 12, -.6).val()          # held between the soles while the zero is taken
    spacer.exportStl(str(OUT / f'I40_zero_spacer_{SPACER:.0f}mm.stl'), .05, .2, relative=False); spacer.exportStep(str(OUT / f'I40_zero_spacer_{SPACER:.0f}mm.step'))
    (OUT / 'I40_report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    build()
