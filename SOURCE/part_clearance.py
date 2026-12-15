"""Does the foot run into the rest of its leg? Smallest distance between the foot part and every other part of the leg
and the pelvis, over the joints' whole range and over the angles the motion tables use. numpy / scipy / mujoco only.

    python SOURCE/part_clearance.py [old_foot.stl]     -> CHECKS/I35/part_clearance.json

Every other part (frames, servos, pelvis parts: the model's own meshes) is turned into a field of distances on a
0.5 mm grid (SOURCE/foot_fea.voxels fills the part, scipy measures the distance to it). Points spread over the
foot's surface (about one per mm2) are carried through the leg's poses and looked up in those fields.
Accuracy: about 0.5 mm, so 'touching' parts (the foot is bolted to the roll servo's horn) read 0, and a real clearance
of 1.5 mm reads 1 - 2 mm. An old foot (an STL in the same frame, e.g. the I38 one from git) is measured the same way:
the comparison is what counts.

Poses: all joints over their whole range (ankle roll and pitch in 5 deg steps, knee in 10, hip joints in 15; twice as
coarse at ankle and knee against the parts above the thigh), and the angles the tables in MOTION_I35 command, widened
by 3 deg.
"""
import json, sys, itertools
from pathlib import Path
import numpy as np, mujoco, trimesh
from scipy import ndimage
sys.path.insert(0, str(Path(__file__).resolve().parent))
import foot_fea

FINAL = Path(__file__).resolve().parents[1]; MODEL = FINAL / 'MODEL_I35'; CHK = FINAL / 'CHECKS' / 'I35'
PITCH, MARGIN = .5, 24.                                   # mm: grid of the distance fields, and how far around a part its field reaches
CHAIN = ['ankle_roll', 'ankle_pitch', 'knee_pitch', 'hip_pitch', 'hip_roll', 'hip_yaw']
RIGID = ('ankle_pitch',)                                  # the foot is bolted to the horn of this body's servo: they touch by design


class Field:
    """Distance (mm) from any point to one mesh, in the mesh's own frame."""
    def __init__(self, V, T):
        full, lo, odd = foot_fea.voxels(V, T, PITCH); pad = int(MARGIN / PITCH); self.odd = odd
        self.d = (ndimage.distance_transform_edt(~np.pad(full, pad)) * PITCH).astype(np.float32); self.lo = lo + (.5 - pad) * PITCH          # centre of voxel 0

    def __call__(self, P):
        i = np.rint((P - self.lo) / PITCH).astype(int); n = np.array(self.d.shape); ok = np.all((i >= 0) & (i < n), axis=1); out = np.full(len(P), MARGIN, np.float32)
        out[ok] = self.d[tuple(i[ok].T)]; return np.maximum(out - .5 * PITCH, 0.)                # the part's surface lies half a voxel outside the outermost centres


def foot_points(stl, per_mm2=1.):
    """Points on the foot's surface in its body frame (mm), most of them where other parts can come: everything above the sole."""
    mesh = trimesh.load(str(stl)); P, _ = trimesh.sample.sample_surface(mesh, int(mesh.area * per_mm2), seed=1); P = np.vstack([P, mesh.vertices])
    return P[P[:, 2] > mesh.bounds[0, 2] + .5]


def study(m, side, feet, tables):
    d = mujoco.MjData(m); jid = {j: m.joint(f'{side}_{j}').id for j in CHAIN}; foot_body = m.body(f'{side}_ankle_roll').id; fields = {}; geoms = {}
    for g in range(m.ngeom):
        b = m.body(m.geom_bodyid[g]).name; part = b.removeprefix(f'{side}_')
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (b == 'pelvis' or (b.startswith(side) and part != 'ankle_roll')):
            continue
        k = int(m.geom_dataid[g])
        if k not in fields:
            V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] * 1e3; T = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]; fields[k] = Field(V, T)
            print(f'  field of {m.mesh(k).name}: grid {fields[k].d.shape}, lines skipped {fields[k].odd}', flush=True)
        geoms.setdefault(part if b != 'pelvis' else 'pelvis', []).append(g)
    lim = {j: np.degrees(m.jnt_range[jid[j]]) for j in CHAIN}; steps = dict(ankle_roll=5, ankle_pitch=5, knee_pitch=10, hip_pitch=15, hip_roll=15, hip_yaw=15)
    grid = lambda j, r, k=1: np.unique(np.r_[np.arange(r[0], r[1] + 1e-6, k * steps[j]), r[1]])
    far = ('hip_roll', 'hip_yaw', 'pelvis')                 # parts the foot only reaches with the leg folded up: ankle and knee in steps twice as coarse
    moving = dict(ankle_pitch=['ankle_roll'], knee_pitch=['ankle_roll', 'ankle_pitch'], hip_pitch=['ankle_roll', 'ankle_pitch', 'knee_pitch'], hip_roll=['ankle_roll', 'ankle_pitch', 'knee_pitch', 'hip_pitch'])
    moving['hip_yaw'] = moving['hip_roll'] + ['hip_roll']; moving['pelvis'] = moving['hip_yaw'] + ['hip_yaw']

    def sweep(P, part, ranges, thin):
        """Smallest distance from the foot's points P to the part's meshes over the box of joint angles `ranges`."""
        js = moving[part]; best = (1e9, None, None, None); Q = P[::thin]
        for q in itertools.product(*[grid(j, ranges[j], 2 if part in far and j in CHAIN[:3] else 1) for j in js]):
            d.qpos[:] = m.qpos0
            for j, v in zip(js, q):
                d.qpos[m.jnt_qposadr[jid[j]]] = np.radians(v)
            mujoco.mj_kinematics(m, d); W = d.xpos[foot_body] * 1e3 + Q @ d.xmat[foot_body].reshape(3, 3).T
            for g in geoms[part]:
                dist = fields[int(m.geom_dataid[g])]((W - d.geom_xpos[g] * 1e3) @ d.geom_xmat[g].reshape(3, 3))
                if part in RIGID:                          # leave out the place where the foot is bolted on: within 30 mm of the horn's axis line and beside the servo
                    dist = dist[(np.abs(Q[:, 1]) > 14) | (Q[:, 2] < -30)] if m.geom(g).name.startswith('motor') else dist
                k = int(np.argmin(dist))
                if dist[k] < best[0]:
                    best = (float(dist[k]), m.geom(g).name, dict(zip(js, map(float, q))), None)
        return best
    used = {j: [min(t[j][0] for t in tables) - 3, max(t[j][1] for t in tables) + 3] for j in CHAIN}; used = {j: [max(used[j][0], lim[j][0]), min(used[j][1], lim[j][1])] for j in CHAIN}
    out = dict(joint_range_deg={j: lim[j].tolist() for j in CHAIN}, walking_range_deg={j: np.round(used[j], 1).tolist() for j in CHAIN}, parts={})
    for part in geoms:
        thin = 1 if part in ('ankle_pitch', 'knee_pitch') else 6 if part == 'hip_pitch' else 25; row = {}
        for name, P in feet.items():
            whole = sweep(P, part, lim, thin); walk = sweep(P, part, used, max(thin // 3, 1)); row[name] = dict(whole_range_mm=round(whole[0], 1), against=whole[1], at_deg=whole[2], walking_mm=round(walk[0], 1), walking_against=walk[1])
        out['parts'][part] = row; print(f'  foot against {part:12s}: ' + ' | '.join(f'{n}: whole range {r["whole_range_mm"]:5.1f} mm ({r["against"]}, {r["at_deg"]}), walking {r["walking_mm"]:5.1f} mm' for n, r in row.items()), flush=True)
    return out


def table_ranges(side):
    rows = []
    for f in sorted((FINAL / 'MOTION_I35').glob('w*/*.npz')):
        z = np.load(f, allow_pickle=True); names = [str(n) for n in z['joint_names']]; q = np.degrees(z['qcmd']); rows.append({j: (float(q[:, names.index(f'{side}_{j}')].min()), float(q[:, names.index(f'{side}_{j}')].max())) for j in CHAIN})
    return rows


if __name__ == '__main__':
    m = mujoco.MjModel.from_xml_path(str(MODEL / 'thubo_i35.xml')); out = {}
    for side, tag in (('left', 'L'), ('right', 'R')):
        feet = {'I40': foot_points(MODEL / 'meshes' / f'{tag}6_I40_foot.stl')}
        for old in sys.argv[1:]:
            if Path(old).stem.startswith(tag):
                feet[Path(old).stem.split('_')[-1]] = foot_points(old)
        print(side, {k: len(v) for k, v in feet.items()}, 'points', flush=True); out[side] = study(m, side, feet, table_ranges(side))
    (CHK / 'part_clearance.json').write_text(json.dumps(out, indent=1), encoding='utf8')
