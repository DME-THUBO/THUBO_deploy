"""MODEL_I35 = the I33 body with the I35 upper hip frames L1 / R1 (GitHub DME-THUBO/THUBO_rl_mjlab, tag RAINBOW2-I35-L1-R1).

Only the two printed parts change: joint centres, ranges, the other links and the trays are those of I33, so this is derived
from MODEL_I33 instead of a new CAD build. The GitHub model keeps the I33 mass for these links; here the hip-yaw links get the
mass, centre of mass and inertia of the new shape (same effective density as the I33 part: slicer mass / CAD volume).

Run:  python SOURCE/make_i35.py --repo <local clone of the GitHub repository>
Then: THUBO_VARIANT=I35 THUBO_MODEL=<...>/MODEL_I35/thubo_i35.xml python SOURCE/make_widths.py 125 135 145 155
"""
import argparse, json, re, shutil, subprocess
from pathlib import Path
import numpy as np
import trimesh

FINAL = Path(__file__).resolve().parents[1]
SRC, DST, TAG = FINAL / 'MODEL_I33', FINAL / 'MODEL_I35', 'RAINBOW2-I35-L1-R1'
PARTS = {'left_hip_yaw': 'L1_frame', 'right_hip_yaw': 'R1_frame'}


def solid(path, density):
    """mass (kg), centre of mass (m), inertia about the centre of mass (kg m^2) of a mesh in mm with uniform density (kg/m^3)."""
    t = trimesh.load(path, force='mesh'); assert t.is_watertight, path
    return density * t.volume * 1e-9, t.center_mass * 1e-3, density * t.moment_inertia * 1e-15, t.volume * 1e-3


def shifted(I, m, d):
    """Inertia of a body (I about its own centre of mass) about a point d away."""
    return I + m * (d @ d * np.eye(3) - np.outer(d, d))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--repo', required=True); a = ap.parse_args()
    mass_table = json.loads((FINAL / 'CHECKS' / 'I33' / 'mass_table.json').read_text(encoding='utf8'))
    rows = mass_table if isinstance(mass_table, list) else mass_table.get('rows', mass_table.get('items'))
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST); (DST / 'thubo_i33.xml').rename(DST / 'thubo_i35.xml')
    xml = (DST / 'thubo_i35.xml').read_text(encoding='utf8'); mp = json.loads((DST / 'mass_properties.json').read_text(encoding='utf8')); report = []
    for body, part in PARTS.items():
        row = next(r for r in rows if r['item'] == part); density = row['mass_kg'] / (row['volume_cm3'] * 1e-6)      # effective density of the printed I33 part
        (DST / 'meshes' / f'{part}.stl').write_bytes(subprocess.run(['git', '-C', a.repo, 'show', f'{TAG}:models/RAINBOW2/meshes/{part}.stl'], capture_output=True, check=True).stdout)
        m0, c0, I0, v0 = solid(SRC / 'meshes' / f'{part}.stl', density); m1, c1, I1, v1 = solid(DST / 'meshes' / f'{part}.stl', density)
        B = mp[body]; mb, cb, Ib = B['mass'], np.array(B['com']), np.array(B['inertia'])          # whole link (print + motor), inertia about its centre of mass
        m = mb - m0 + m1; c = (mb * cb - m0 * c0 + m1 * c1) / m
        I = shifted(Ib, mb, cb - c) - shifted(I0, m0, c0 - c) + shifted(I1, m1, c1 - c)
        assert np.all(np.linalg.eigvalsh(I) > 0)
        B.update(mass=float(m), com=c.tolist(), inertia=I.tolist())
        new = f'<inertial mass="{m:.9g}" pos="{c[0]:.9g} {c[1]:.9g} {c[2]:.9g}" fullinertia="{I[0, 0]:.9g} {I[1, 1]:.9g} {I[2, 2]:.9g} {I[0, 1]:.9g} {I[0, 2]:.9g} {I[1, 2]:.9g}"/>'
        xml, n = re.subn(rf'(<body name="{body}"[^>]*>\s*<joint[^>]*/>\s*)<inertial[^>]*/>', lambda k: k.group(1) + new, xml); assert n == 1, body
        report.append(dict(body=body, item=part, volume_cm3=[round(v0, 2), round(v1, 2)], part_mass_kg=[round(m0, 5), round(m1, 5)], link_mass_kg=[round(mb, 5), round(float(m), 5)],
                           link_com_mm=[np.round(cb * 1e3, 2).tolist(), np.round(c * 1e3, 2).tolist()], basis='new mesh volume x effective density of the I33 part (slicer mass / CAD volume)'))
    xml = xml.replace('<mujoco model="THUBO_I33">', f'<mujoco model="THUBO_I35">\n<!-- I33 body with the I35 upper hip frames L1/R1 ({TAG}). Kinematics and ranges as I33; hip-yaw link inertia recomputed for the new shape. -->')
    (DST / 'thubo_i35.xml').write_text(xml, encoding='utf8'); (DST / 'mass_properties.json').write_text(json.dumps(mp, indent=1), encoding='utf8')
    chk = FINAL / 'CHECKS' / 'I35'; chk.mkdir(parents=True, exist_ok=True)
    import mujoco
    mj = mujoco.MjModel.from_xml_path(str(DST / 'thubo_i35.xml')); ref = mujoco.MjModel.from_xml_path(str(SRC / 'thubo_i33.xml'))
    same = bool(np.allclose(mj.body_pos, ref.body_pos) and np.allclose(mj.jnt_range, ref.jnt_range) and np.allclose(mj.jnt_axis, ref.jnt_axis))
    out = dict(variant='I35', source=f'MODEL_I33 + L1_frame.stl / R1_frame.stl of GitHub tag {TAG}', kinematics_identical_to_I33=same,
               total_mass_kg=[round(float(ref.body_mass.sum()), 4), round(float(mj.body_mass.sum()), 4)], links=report)
    (chk / 'model_i35.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
