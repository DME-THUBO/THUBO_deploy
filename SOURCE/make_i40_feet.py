"""Puts the I40 feet (CAD/I40_foot: the sole outline that walked best in SOURCE/foot_study.py) into the I35 model, in place.

    python SOURCE/make_i40_feet.py

For both ankle-roll bodies of MODEL_I35/thubo_i35.xml:
  mesh       the I40 part in the body frame (meshes/L6_I40_foot.stl, R6_I40_foot.stl) in place of the I39 feet
  sole       the contact box: 180 x 108 mm (heel 80, toe 100), 28 mm to the inside and 80 mm to the outside of the leg's centre line
             (a box: the two cut inner corners of the real sole are not in it)
  envelope   the box that stops one leg passing through the other: the same outline, up to the top of the joint plate
  inertial   printed part (CAD shape, mass by the volume ratio to the sliced I38 part) + 2 mm rubber sheet of the new outline
Kinematics, joint ranges and every other body stay as they are. Report: CHECKS/I35/model_i40_feet.json.
The walking tables depend on the foot: build them again afterwards (SOURCE/make_widths.py with THUBO_ZMP_IN_MM=26).
"""
import json, re, sys
from pathlib import Path
import cadquery as cq, numpy as np

FINAL = Path(__file__).resolve().parents[1]; MODEL = FINAL / 'MODEL_I35'; CAD = FINAL / 'CAD' / 'I40_foot' / 'CAD_source'
sys.path.insert(0, str(CAD))
import build40 as b

I38_MASS, I38_VOLUME = .0999, 118072.          # kg and mm3 of the I38 foot as sliced (A1, PLA, 6 walls, 35 % infill): THUBO_I38/mass.json
RUBBER_T, RUBBER = 2., 1.2e-6                  # mm, kg/mm3: the sole sheet, as in build_i30.py
UP = 2.                                        # the part's frame has the ankle axis at z = -2: the body frame has it at 0


def solid(shape, mass):
    """mass (kg), centre of mass (m), inertia about it (kg m2) of a CAD shape of uniform density with the given mass."""
    c = cq.Shape.centerOfMass(shape); I = np.array(cq.Shape.matrixOfInertia(shape)) * mass / shape.Volume()
    return mass, np.array([c.x, c.y, c.z]) * 1e-3, I * 1e-6


def shifted(I, m, d):
    return I + m * (d @ d * np.eye(3) - np.outer(d, d))


def main():
    xml = (MODEL / 'thubo_i35.xml').read_text(encoding='utf8'); mp = json.loads((MODEL / 'mass_properties.json').read_text(encoding='utf8')); report = []
    for s, side in (('L', 'left'), ('R', 'right')):
        body = f'{side}_ankle_roll'; part = cq.Shape.importBrep(str(CAD / f'{s}40.brep')).translate((0, 0, UP)); sheet = b.prism(s, b.Z0 - RUBBER_T, b.Z0).translate((0, 0, UP))
        part.exportStl(str(MODEL / 'meshes' / f'{s}6_I40_foot.stl'), .05, .2, relative=False); (MODEL / 'meshes' / f'{s}6_I39_foot.stl').unlink(missing_ok=True)
        m1, c1, I1 = solid(part, I38_MASS * part.Volume() / I38_VOLUME); m2, c2, I2 = solid(sheet, sheet.Volume() * RUBBER)
        m = m1 + m2; c = (m1 * c1 + m2 * c2) / m; I = shifted(I1, m1, c1 - c) + shifted(I2, m2, c2 - c); assert np.all(np.linalg.eigvalsh(I) > 0)
        old = mp[body]; before = dict(mass_kg=round(old['mass'], 5), com_mm=np.round(np.array(old['com']) * 1e3, 2).tolist()); old.update(mass=float(m), com=c.tolist(), inertia=I.tolist())
        new = f'<inertial mass="{m:.9g}" pos="{c[0]:.9g} {c[1]:.9g} {c[2]:.9g}" fullinertia="{I[0, 0]:.9g} {I[1, 1]:.9g} {I[2, 2]:.9g} {I[0, 1]:.9g} {I[0, 2]:.9g} {I[1, 2]:.9g}"/>'
        xml, n = re.subn(rf'(<body name="{body}"[^>]*>\s*<joint[^>]*/>\s*)<inertial[^>]*/>', lambda k: k.group(1) + new, xml); assert n == 1, body
        out = 1. if s == 'L' else -1.; y = out * (b.OUTER - b.INNER) / 2e3; half = (b.OUTER + b.INNER) / 2e3; x = (b.X0 + b.X1) / 2e3; hx = (b.X1 - b.X0) / 2e3          # the outside of the left foot is +y
        top = (part.BoundingBox().zmax) / 1e3; low = (b.Z1 + UP - 1) / 1e3          # envelope: from just above the plate's bottom, as before, to the top of the joint plate
        xml, n = re.subn(rf'(<geom name="{side}_sole_collision" type="box" )pos="[^"]*" size="[^"]*"', lambda k: k.group(1) + f'pos="{x:g} {y:g} {(b.Z0 + UP - RUBBER_T / 2) / 1e3:g}" size="{hx:g} {half:g} {RUBBER_T / 2e3:g}"', xml); assert n == 1
        xml, n = re.subn(rf'(<geom name="{side}_ankle_roll_envelope" type="box" )pos="[^"]*" size="[^"]*"', lambda k: k.group(1) + f'pos="{x:g} {y:g} {(top + low) / 2:.6g}" size="{hx:g} {half:g} {(top - low) / 2:.6g}"', xml); assert n == 1
        xml, n = re.subn(rf'(<mesh name="{s}6_integrated_frame" file=")[^"]*"', lambda k: k.group(1) + f'{s}6_I40_foot.stl"', xml); assert n == 1
        report.append(dict(body=body, part_mass_kg=round(m1, 5), rubber_mass_kg=round(m2, 5), link_mass_kg=[before['mass_kg'], round(float(m), 5)], link_com_mm=[before['com_mm'], np.round(c * 1e3, 2).tolist()],
                           sole_box_mm=dict(centre_y=round(y * 1e3, 1), width=round(2e3 * half, 1), length=round(2e3 * hx, 1)), basis='CAD shape; mass = I38 sliced mass x volume ratio; rubber 2 mm x 1.2 g/cm3'))
    xml = re.sub(r'<!-- I(39|40) feet[^>]*-->\n', '', xml)          # run again after the part changes: everything here is computed from the CAD
    xml = xml.replace('<mujoco model="THUBO_I35">', '<mujoco model="THUBO_I35">\n<!-- I40 feet (SOURCE/make_i40_feet.py): sole 180 x 108 mm, heel 80 / toe 100, 28 mm inside / 80 mm outside of the leg centre line; 54 mm between the soles with the legs straight. -->', 1)
    assert 'I40 feet' in xml
    (MODEL / 'thubo_i35.xml').write_text(xml, encoding='utf8'); (MODEL / 'mass_properties.json').write_text(json.dumps(mp, indent=1), encoding='utf8')
    import mujoco
    mj = mujoco.MjModel.from_xml_path(str(MODEL / 'thubo_i35.xml')); d = mujoco.MjData(mj); d.qpos[3] = 1; mujoco.mj_forward(mj, d); g = [mj.geom(f'{n}_sole_collision').id for n in ('left', 'right')]
    gap = (d.geom_xpos[g[0]][1] - mj.geom_size[g[0]][1]) - (d.geom_xpos[g[1]][1] + mj.geom_size[g[1]][1])
    out = dict(feet='I40', part_revision=b.REVISION, total_mass_kg=round(float(mj.body_mass.sum()), 4), gap_between_soles_legs_straight_mm=round(1e3 * gap, 1), links=report)
    (FINAL / 'CHECKS' / 'I35' / 'model_i40_feet.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
