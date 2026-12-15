"""THUBO I40 foot: the I38 foot (reinforced motor joint) with the sole outline that walked best in simulation.

SOURCE/foot_study.py walked about 1500 outlines, each with its own walking tables, under the errors of the real
robot. What it found: little sole towards the other foot (the feet need room: a soft hip lets the lifted foot swing
in), a lot of sole on the outside (the robot is lost when it tips outward; inward the other foot catches it), and the
two inner corners cut off; and a longer heel (the robot tipped over its heel first). The wide outer side and the
heel hang far over the bracket, so they get ribs (see RIBS: laid out with the strength check SOURCE/foot_fea.py).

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
# Ribs standing on the plate: (x, outward) of one end and of the other, height above the plate at each end, thickness.
# Revision 2 (2026-12-15): the first set (seven ribs, 9 - 11 mm high) let the outer heel corner give 17 mm under 150 N in
# SOURCE/foot_fea.py, the I38 foot 10 mm at its own heel corner. The ankle frame only sweeps over the plate within 35 mm
# of the leg's centre line, so further out the ribs can be 20 mm high: two beams along the foot, walls across it behind
# and in front of the ankle frame, and ribs under heel and toe. 8 mm now, and half the stress of the I38 foot (CHECKS/I35/foot_fea.json).
RIBS = [((-72., 62.), (92., 62.), 20., 20., 3.), ((-72., 40.), (92., 40.), 20., 20., 3.),          # two beams along the outer side
        ((-58., -25.75), (52., -25.75), 10., 10., 3.5),                                              # along the inner edge (the ankle frame swings over it: no higher)
        ((-28., -24.), (-28., 76.), 20., 20., 3.),                                                   # wall across, behind the ankle frame
        ((-26., -13.), (-74., -13.), 20., 5., 3.), ((-26., 13.), (-74., 13.), 20., 5., 3.),          # under the heel
        ((44., 20.), (44., 76.), 20., 20., 4.),                                                      # wall across, in front of the lug
        ((44., 20.), (44., 38.), 20., 20., 8.),                                                      # ... twice as thick where it joins the bracket: the stress there was above the I38 foot's highest
        ((-14., 20.), (-14., 62.), 11., 20., 3.), ((21., 20.), (21., 62.), 11., 20., 3.),            # from the bracket to the beams, low where the ankle frame passes
        ((74., -18.), (74., 76.), 14., 14., 3.),                                                     # wall across the toe
        ((62., 20.), (91., 71.), 14., 6., 3.), ((-28., 20.), (-71., 71.), 14., 6., 3.)]              # to the two outer corners
REVISION = 2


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


def make(side, ribs=None, plate=None):
    """The part of one side in the foot frame, and the I38 part it grows from."""
    old = cq.Shape.importBrep(str(HERE / f'{side}38.brep')); above = box(-100, 120, -100, 100, Z1 + .001, 40); top = Z1 if plate is None else Z0 + plate
    upper = old.intersect(above); assert abs(upper.intersect(prism(side, Z1, 40)).Volume() - upper.Volume()) < .01          # the bracket stands wholly on the new plate
    part = prism(side, Z0, top).fuse(old.intersect(prism(side, -70, 40)))
    for r in (RIBS if ribs is None else ribs):
        part = part.fuse(rib(side, *r).intersect(prism(side, -70, 40)))
    part = part.clean(); assert part.isValid() and len(part.Solids()) == 1, side
    return part, old


def servo():
    """The roll servo's shape, or None: motor.brep (17 MB, from the I38 folder) is not in the repository. Without it the overlap check is skipped."""
    f = HERE / 'motor.brep'; return cq.Shape.importBrep(str(f)) if f.exists() else None


def clearance(side, shape, step=5):
    """Smallest distance to the ankle frame and to the roll servo's case over the roll range (+-30 deg)."""
    frame = cq.Shape.importBrep(str(HERE / f'{side}5.brep')); motor = servo()
    return min(shape.distance(spin(frame, a)) for a in range(-30, 31, step)), (min(shape.distance(spin(motor, a)) for a in range(-30, 31, step)) if motor else None)


def build():
    report = dict(inner_mm=INNER, outer_mm=OUTER, heel_mm=-X0, toe_mm=X1, toe_cut_mm=TOE, heel_cut_mm=HEEL, gap_between_soles_mm=SPACER, gap_before_mm=2 * (HIP - OLD), ribs=len(RIBS) - 1, revision=REVISION); pair = cq.Assembly(name='THUBO_I40')
    for s in 'LR':
        part, old = make(s); clear, _ = clearance(s, part); before, _ = clearance(s, old); body = servo(); motor = max(part.intersect(spin(body, a)).Volume() for a in range(-30, 31, 5)) if body else None
        flat = part.translate((0, 0, -Z0)); flat.exportStep(str(OUT / f'I40_{s}6.step')); flat.exportStl(str(OUT / f'I40_{s}6.stl'), .025, .10, relative=False)
        part.exportBrep(str(HERE / f'{s}40.brep')); pair.add(part.translate((-50, HIP if s == 'L' else -HIP, 103)), name=f'{s}6_I40', color=cq.Color('steelblue'))
        area = lambda o: o.intersect(box(-100, 120, -100, 100, Z0 + 1.9, Z0 + 2.1)).Volume() / .2
        report[s] = dict(bounds=bounds(part), volume_mm3=round(part.Volume()), volume_I38_mm3=round(old.Volume()), sole_area_mm2=round(area(part)), sole_area_I38_mm2=round(area(old)),
                         ankle_frame_clearance_mm=round(clear, 2), ankle_frame_clearance_I38_mm=round(before, 2), overlap_with_roll_servo_mm3=None if motor is None else round(motor, 2))
        print(s, report[s], flush=True); assert clear >= before - .01 and (motor is None or motor < .01), 'a rib comes closer to the ankle frame than the I38 foot did, or runs into the roll servo'
    pair.export(str(OUT / 'I40_pair.step'))
    spacer = cq.Workplane('XY').box(60, SPACER, 20, centered=(True, True, False)).edges('|Z').fillet(2).faces('>Z').workplane().text(f'{SPACER:.0f}', 12, -.6).val()          # held between the soles while the zero is taken
    spacer.exportStl(str(OUT / f'I40_zero_spacer_{SPACER:.0f}mm.stl'), .05, .2, relative=False); spacer.exportStep(str(OUT / f'I40_zero_spacer_{SPACER:.0f}mm.step'))
    (OUT / 'I40_report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    build()
