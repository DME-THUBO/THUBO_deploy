"""Checks of the I40 foot: closed meshes, valid STEP, and the distance between the two soles in poses of the robot
(MuJoCo model of the I35 body for the leg kinematics): I38 sole, I39 sole and this one."""
import json
import cadquery as cq, mujoco as mj, numpy as np, trimesh as tr
from build40 import HERE, OUT, points

ROOT = HERE.parents[2]
for s in 'LR':
    m = tr.load_mesh(OUT / f'I40_{s}6.stl'); p = cq.Shape.importBrep(str(HERE / f'{s}40.brep')); st = cq.importers.importStep(str(OUT / f'I40_{s}6.step')).val()
    print(s, 'STL closed', bool(m.is_watertight and m.is_volume), '| STL volume - CAD volume', round(float(m.volume - p.Volume()), 2), 'mm3 | STEP valid', st.isValid(), '| size', np.round(m.bounds[1] - m.bounds[0], 2).tolist())

model = mj.MjModel.from_xml_path(str(ROOT / 'MODEL_I35' / 'thubo_i35.xml')); data = mj.MjData(model)
J = {mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j): model.jnt_qposadr[j] for j in range(1, model.njnt)}
B = {s: model.body(f'{n}_ankle_roll').id for s, n in (('L', 'left'), ('R', 'right'))}


def sole(side, kind):
    """Corners of a sole in the ankle-roll body's frame (mm, from above)."""
    s = -1. if side == 'L' else 1.
    if kind == 'I38':
        return [(-60, -44), (100, -44), (100, 44), (-60, 44)]
    if kind == 'I39':
        yi, yo = s * 28, -s * 48; return [(-60, yo), (100, yo), (100, yi - s * 18), (55, yi), (-40, yi), (-60, yi - s * 10)]
    return points(side)


def soles(q, kind):
    data.qpos[:] = 0; data.qpos[3] = 1
    for n, v in q.items():
        data.qpos[J[n]] = np.deg2rad(v)
    mj.mj_forward(model, data); out = []
    for s in 'LR':
        R = data.xmat[B[s]].reshape(3, 3); o = data.xpos[B[s]] * 1e3; out.append(np.array([(o + R @ np.array([x, y, 0.]))[:2] for x, y in sole(s, kind)]))
    return out


def gap(a, b):
    """Distance between two convex outlines (negative: they overlap by that much)."""
    best = -np.inf
    for poly in (a, b):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]; n = np.array([e[1], -e[0]]) / np.linalg.norm(e); pa, pb = a @ n, b @ n
            best = max(best, pb.min() - pa.max(), pa.min() - pb.max())
    return float(best)


def pose(roll=0., yaw=0., stride=0.):
    """Both legs `roll` degrees inward at the hip (ankle keeps the sole flat), feet turned `yaw` degrees toe-in, the left foot `stride` mm ahead of the right."""
    q = {'left_hip_roll': -roll, 'right_hip_roll': roll, 'left_ankle_roll': roll, 'right_ankle_roll': -roll, 'left_hip_yaw': -yaw, 'right_hip_yaw': yaw}
    if stride:
        a = np.rad2deg(np.arcsin(stride / 2 / 300.)); q.update(left_hip_pitch=-a, left_ankle_pitch=a, right_hip_pitch=a, right_ankle_pitch=-a)          # about: the legs swing as rods
    return q


rows = []
for name, q in [('legs straight (the pose the zero is taken in)', pose()), ('each hip roll 1 deg inward', pose(1)), ('each hip roll 2 deg inward', pose(2)), ('each hip roll 3 deg inward', pose(3)),
                ('each foot turned 10 deg toe-in', pose(yaw=10)), ('each foot turned 10 deg toe-out', pose(yaw=-10)), ('2 deg inward and 10 deg toe-in', pose(2, 10)),
                ('one foot 80 mm ahead, 2 deg inward, 10 deg toe-in', pose(2, 10, 80)), ('one foot 80 mm ahead, 3 deg inward, 15 deg toe-in', pose(3, 15, 80))]:
    g = {k: round(gap(*soles(q, k)), 1) for k in ('I38', 'I39', 'I40')}; rows.append(dict(pose=name, **g)); print(f'{name:55s} I38 {g["I38"]:6.1f}   I39 {g["I39"]:6.1f}   I40 {g["I40"]:6.1f} mm')
rep = json.loads((OUT / 'I40_report.json').read_text()); rep['gap_between_soles'] = rows; (OUT / 'I40_report.json').write_text(json.dumps(rep, indent=1))
