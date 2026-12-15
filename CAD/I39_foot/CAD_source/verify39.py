"""Checks of the I39 foot: closed meshes, valid STEP, and the distance between the two soles in poses of the robot
(MuJoCo model of the I35 body for the leg kinematics), old sole against new sole."""
import json, sys
from pathlib import Path
import cadquery as cq, mujoco as mj, numpy as np, trimesh as tr
from build39 import HEEL, HERE, INNER, OLD, OUT, OUTER, TOE, X0, X1, points

ROOT = HERE.parents[2]
for s in 'LR':
    m = tr.load_mesh(OUT / f'I39_{s}6.stl'); p = cq.Shape.importBrep(str(HERE / f'{s}39.brep')); st = cq.importers.importStep(str(OUT / f'I39_{s}6.step')).val()
    print(s, 'STL closed', bool(m.is_watertight and m.is_volume), '| STL volume - CAD volume', round(float(m.volume - p.Volume()), 2), 'mm3 | STEP valid', st.isValid(), '| size', np.round(m.bounds[1] - m.bounds[0], 2).tolist())

model = mj.MjModel.from_xml_path(str(ROOT / 'MODEL_I35' / 'thubo_i35.xml')); data = mj.MjData(model)
J = {mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j): model.jnt_qposadr[j] for j in range(1, model.njnt)}
G = {s: mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, f'{n}_sole_collision') for s, n in (('L', 'left'), ('R', 'right'))}


def soles(q, new):
    """The two soles seen from above (mm) with the joints at q (name: degrees)."""
    data.qpos[:] = 0; data.qpos[3] = 1
    for n, v in q.items():
        data.qpos[J[n]] = np.deg2rad(v)
    mj.mj_forward(model, data); out = []
    for s in 'LR':
        R = data.geom_xmat[G[s]].reshape(3, 3); origin = data.geom_xpos[G[s]] * 1e3 - R @ np.array([(X0 + X1) / 2, 0, 0])          # the foot's own frame: the old sole's centre is 20 mm ahead of the ankle
        pts = points(s) if new else [(X0, -OLD), (X1, -OLD), (X1, OLD), (X0, OLD)]
        out.append(np.array([(origin + R @ np.array([x, y, 0.]))[:2] for x, y in pts]))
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
    old, new = gap(*soles(q, False)), gap(*soles(q, True)); rows.append(dict(pose=name, old_mm=round(old, 1), new_mm=round(new, 1))); print(f'{name:55s} old {old:6.1f} mm   new {new:6.1f} mm')
rep = json.loads((OUT / 'I39_report.json').read_text()); rep['gap_between_soles'] = rows; (OUT / 'I39_report.json').write_text(json.dumps(rep, indent=1))
