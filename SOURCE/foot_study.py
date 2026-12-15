"""Which sole outline walks best: many outlines, each with its own walking tables, walked in simulation under the
errors the real robot has (zeros off, heavier trunk, softer servo, slippery floor, pushes).

    python SOURCE/foot_study.py screen                 # the whole grid, short walks       -> CHECKS/I35/foot_study_screen.json
    python SOURCE/foot_study.py refine                 # a finer grid around its best      -> foot_study_refine.json
    python SOURCE/foot_study.py wide                   # outer side 72 - 90 mm            -> foot_study_wide.json
    python SOURCE/foot_study.py final [n]              # the outlines in PICK, the best n of the grids, the feet that exist: six motions, 60 sets of errors each -> foot_study_final.json
    python SOURCE/foot_study.py length                 # heel 60 - 90 mm, toe 100 / 115 mm  -> foot_study_length.json
    python SOURCE/foot_study.py ribs                   # the chosen outline with the weight of its ribs -> foot_study_ribs.json
    python SOURCE/foot_study.py tune                   # inner edge, foot spacing, zmp_in for outer 80 / heel 80 -> foot_study_tune.json

An outline is (inner, outer, cut): the sole edge towards the other foot and the outer edge, both from the leg's centre
line (mm), and how much of the two inner corners is cut off; heel and toe are 60 and 100 mm unless given. With an outline go the
two numbers of the walking tables that depend on it: the foot spacing and how far inside the leg's centre line the
weight is carried in single support (zmp_in).

The model is MODEL_I35 with the foot's contact, collision shape and inertia replaced:
  floor contact   a small sphere at every corner of the outline (a flat rigid sole on a flat floor is carried by its
                  corners; the box of the normal model does the same with four). The rounded corners (R8) are not in it.
  foot to foot    the outline as a convex prism (sole plate + rubber) and a box for the bracket above it
  inertia         the I39 link (I39_LINK) with the plate and rubber of the I39 outline taken out and those of this outline put in
Every outline gets tables planned for its own model (thubo_walk.plan, the settings of make_widths.py) and is then
walked with the servo of the robot's logs, with the IMU feedback at the panel's default gain (0.5).

A walk passes when the robot does not fall, no part of one leg touches the other and nothing but the soles touches
the floor. Two sets of errors, the same for every outline:
  jig    hip roll zero -0.5 .. +1.0 deg towards the other leg (zero taken with a spacer block between the feet)
  hand   hip roll zero 0 .. 3 deg towards the other leg (what the robot showed: under 10 mm between the feet)
and in both: the other zeros off by 0.5 deg (rms), 0.4 - 1.0 kg more on the pelvis and its centre of mass up to
15 mm ahead or behind, floor friction 0.5 - 1.0, servo stiffness 40 - 80 N m/rad, torque limit 1.6 - 2.45 N m,
backlash up to 0.8 deg, and one push of up to 4 N for 0.1 s from any side at any moment of the walk.
Simulation only: nothing here has been on the robot.

Result (2026-12-15), pass rate jig / hand over six motions x 60 sets of errors:
  I38 sole 88 mm (inner 44, outer 44), spacing 125, zmp_in 22        0.57 / 0.19
  I39 (inner 28, outer 48), spacing 125, zmp_in 22                   0.73 / 0.59
  inner 28, outer 80, heel 80, toe 100, spacing 125, zmp_in 26       0.96 / 0.96      -> the I40 foot (CAD/I40_foot)
  the same with the weight of the part's 12 ribs ('ribs', 2026-12-16) 0.96 / 0.94
More outer side than 80 mm, more heel than 80 mm and a longer toe gained nothing; every failure seen was a weak hip
(low torque limit) letting the lifted foot swing in, or the robot tipping outward or over its heel.
"""
import copy, hashlib, itertools, json, os, re, sys, tempfile, time
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):      # one thread per worker: 20 workers with 32 threads each ran out of memory
    os.environ.setdefault(_k, '1')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco as mj
import numpy as np
import thubo_walk as w

FINAL = w.FINAL; BASE = FINAL / 'MODEL_I35'; CHK = FINAL / 'CHECKS' / 'I35'
TMP = Path(os.environ.get('THUBO_TMP', tempfile.gettempdir())) / 'thubo_foot_study'
X0, X1 = -60., 100.                                           # heel and toe from the ankle (mm)
ZB, ZR, ZP = -59., -57., -53.                                 # body frame (mm): bottom of the rubber, bottom and top of the plate
TOP = 22.                                                     # top of the bracket above the plate
PLATE, RUBBER = .0999 / 118072., 1.2e-6                       # kg/mm3: the printed part as sliced (I38), the rubber sheet
CUTS = {'none': ((0., 0.), (0., 0.)), 'mid': ((45., 18.), (20., 10.)), 'big': ((60., 24.), (35., 16.))}      # inner front corner, inner rear corner: along the foot, across
I39 = dict(inner=28., outer=48., cut='mid')
# The foot link (part + rubber) as it was in MODEL_I35 with the I39 feet (commit 4c38a1b): every outline's inertia is built
# from this, whatever feet the model has today. (Reading it from the model went wrong once the model got the I40 feet:
# the runs 'ribs' and foot_loads.py of 2026-12-15 had feet 50 - 80 g too heavy and were repeated.)
I39_LINK = dict(mass=.11955183791215368, com=(.021131038947108986, .006349428339105093, -.044818403132079715),
                inertia=((8.6724602033577e-05, -1.3830342918430368e-06, -1.1975481390661265e-05), (-1.3830342918430368e-06, .00019501733208795443, 8.67795520040894e-06), (-1.1975481390661265e-05, 8.67795520040894e-06, .00019476826115736608)))
PICK = ((30., 72., 'mid', 125., 24.), (30., 72., 'big', 125., 24.), (26., 72., 'mid', 125., 24.), (30., 80., 'mid', 125., 24.), (30., 80., 'mid', 135., 28.), (34., 80., 'mid', 135., 28.),
        (34., 72., 'big', 135., 28.), (30., 64., 'mid', 125., 24.), (30., 60., 'big', 125., 24.), (38., 60., 'big', 125., 24.))
KP, KD, LIFT = 60., 1.68, .025                                # the servo and the swing height the I35 tables are built for
FB = w.Feedback(ankle_d=.025, hip_p=.125)                     # IMU feedback at gain 0.5, the panel's default
G = lambda **k: w.Gait(lift=LIFT, kp_assumed=KP, kd_assumed=KD, **k)
SHORT = {'walk_forward': dict(n_steps=12, step=.03), 'turn_left': dict(n_steps=8, step=0., turn=np.deg2rad(8))}
LONG = {'walk_forward': dict(n_steps=20, step=.03), 'walk_slow_first_trial': dict(n_steps=12, step=.02, t_step=.6), 'step_in_place': dict(n_steps=12, step=0.),
        'turn_left': dict(n_steps=12, step=0., turn=np.deg2rad(8)), 'turn_right': dict(n_steps=12, step=0., turn=-np.deg2rad(8)), 'walk_backward': dict(n_steps=12, step=-.025)}
LEVELS = ('jig', 'hand')
RIBS_G = (0., 8., 39.)                                      # grams that bring the foot link to: the bare plate (162 g, as in 'tune'), the I40 part with its first ribs (170 g), with those of revision 2 (201 g)
FOOT = ('inner', 'outer', 'cut', 'heel', 'toe', 'ribs_g')      # ribs_g: grams of ribs standing on the plate (spread over the outline, 14 mm high)
# inner, outer, cut, foot spacing, zmp_in (mm), and how far inside the inner edge zmp_in has to stay
GRID = {'screen': ((26., 30., 34., 38., 42., 46., 50.), (44., 52., 60.), tuple(CUTS), (115., 125., 135., 145., 155.), (0., 8., 16., 24.), 4.),
        'refine': ((26., 30., 34., 38.), (56., 64., 72.), ('mid', 'big'), (115., 125., 135.), (20., 24., 28., 32.), 2.),     # around the best of the screen, which lay on its edge (outer 60, zmp_in 24)
        'wide': ((26., 30., 34.), (72., 80., 90.), ('mid',), (125., 135.), (20., 24., 28.), 2.)}                         # does a still wider outer side help? (72 was the edge of 'refine')


def outline(side, foot):
    """Corners of the sole in the ankle-roll body's frame (mm, seen from above). 'L': the other foot is at -y."""
    s = -1. if side == 'L' else 1.; yi, yo = s * foot['inner'], -s * foot['outer']; toe, heel = CUTS[foot['cut']]; x0, x1 = -foot.get('heel', -X0), foot.get('toe', X1)      # heel and toe: 60 and 100 mm unless given
    p = [(x0, yo), (x1, yo), (x1, yi - s * toe[1]), (x1 - toe[0], yi), (x0 + heel[0], yi), (x0, yi - s * heel[1])]
    return np.array([q for i, q in enumerate(p) if q != p[i - 1]])


def area(foot):
    p = outline('L', foot); return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 200.)      # cm2


def slab(poly, z0, z1, rho):
    """Mass (kg), first moment (kg m) and inertia about the body origin (kg m2) of a plate with this outline (1 mm cells)."""
    x, y = np.meshgrid(np.arange(-139.5, 160.), np.arange(-99.5, 100.)); inside = np.ones(x.shape, bool); n = len(poly)
    turn = np.sign(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], -1)))      # +1: the corners run anticlockwise
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]; inside &= turn * ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) >= 0
    x, y = x[inside] / 1e3, y[inside] / 1e3; z = np.full(len(x), (z0 + z1) / 2e3); dm = rho * (z1 - z0); m = dm * len(x); zz = z * z + ((z1 - z0) / 1e3) ** 2 / 12
    I = dm * np.array([[np.sum(y * y + zz), -np.sum(x * y), -np.sum(x * z)], [-np.sum(x * y), np.sum(x * x + zz), -np.sum(y * z)], [-np.sum(x * z), -np.sum(y * z), np.sum(x * x + y * y)]])
    return m, dm * np.array([x.sum(), y.sum(), z.sum()]), I


def about_origin(m, c, I):
    return I + m * (c @ c * np.eye(3) - np.outer(c, c))


def model_xml(foot):
    """MODEL_I35 with this foot, as text: no pictures (the drawn meshes carry no mass and touch nothing)."""
    xml = (BASE / 'thubo_i35.xml').read_text(encoding='utf8'); hulls = ''
    xml = re.sub(r'<geom class="vis"[^>]*/>\s*', '', xml); xml = re.sub(r'<mesh name="[^"]*" file="[^"]*"[^>]*/>\s*', '', xml); assert 'file=' not in xml.split('<worldbody>')[0].replace('texture', '')
    for s, side in (('L', 'left'), ('R', 'right')):
        body = f'{side}_ankle_roll'; poly = outline(s, foot); ref = outline(s, I39); mir = np.diag([1., 1. if s == 'L' else -1., 1.]); m0, c0 = I39_LINK['mass'], mir @ np.array(I39_LINK['com']); Io = about_origin(m0, c0, mir @ np.array(I39_LINK['inertia']) @ mir); S = m0 * c0
        for sign, pl in ((-1, ref), (1, poly)):
            for z0, z1, rho in ((ZR, ZP, PLATE), (ZB, ZR, RUBBER)):
                dm, ds, dI = slab(pl, z0, z1, rho); m0 += sign * dm; S = S + sign * ds; Io = Io + sign * dI
        if foot.get('ribs_g'):
            dm, ds, dI = slab(poly, ZP, ZP + 14., 1.); k = foot['ribs_g'] / 1e3 / dm; m0 += k * dm; S = S + k * ds; Io = Io + k * dI
        c = S / m0; I = Io - m0 * (c @ c * np.eye(3) - np.outer(c, c)); assert np.all(np.linalg.eigvalsh(I) > 0), foot
        new = f'<inertial mass="{m0:.9g}" pos="{c[0]:.9g} {c[1]:.9g} {c[2]:.9g}" fullinertia="{I[0, 0]:.9g} {I[1, 1]:.9g} {I[2, 2]:.9g} {I[0, 1]:.9g} {I[0, 2]:.9g} {I[1, 2]:.9g}"/>'
        xml, n = re.subn(rf'(<body name="{body}"[^>]*>\s*<joint[^>]*/>\s*)<inertial[^>]*/>', lambda k: k.group(1) + new, xml); assert n == 1
        dots = ''.join(f'<geom name="{side}_sole_collision{"" if k == 0 else f"_{k}"}" type="sphere" pos="{x / 1e3:g} {y / 1e3:g} {(ZB + 2) / 1e3:g}" size="0.002" mass="0" contype="0" conaffinity="1"/>' for k, (x, y) in enumerate(poly))
        xml, n = re.subn(rf'<geom name="{side}_sole_collision"[^>]*/>', dots, xml); assert n == 1
        bits = 'contype="2" conaffinity="4"' if s == 'L' else 'contype="4" conaffinity="2"'
        env = (f'<geom name="{side}_ankle_roll_envelope" type="mesh" mesh="{side}_sole_hull" mass="0" {bits} rgba="0 0 0 0"/>'
               f'<geom name="{side}_foot_bracket_envelope" type="box" pos="{(X0 + X1) / 2e3:g} 0 {(ZP + TOP) / 2e3:g}" size="{(X1 - X0) / 2e3:g} 0.022 {(TOP - ZP) / 2e3:g}" mass="0" {bits} rgba="0 0 0 0"/>')
        xml, n = re.subn(rf'<geom name="{side}_ankle_roll_envelope"[^>]*/>', env, xml); assert n == 1
        hulls += f'<mesh name="{side}_sole_hull" vertex="{" ".join(f"{x / 1e3:g} {y / 1e3:g} {z / 1e3:g}" for z in (ZB, ZP) for x, y in poly)}"/>'
    xml, n = re.subn('</asset>', hulls + '</asset>', xml); assert n == 1
    return xml


def model_file(foot):
    TMP.mkdir(parents=True, exist_ok=True); p = TMP / (hashlib.md5(json.dumps(foot, sort_keys=True).encode()).hexdigest()[:12] + f'_{os.getpid()}.xml'); p.write_text(model_xml(foot), encoding='utf8'); return p


def scenarios(n, level, seed=0):
    """n sets of errors (the same for every outline)."""
    rng = np.random.default_rng([seed, LEVELS.index(level)]); out = []
    for _ in range(n):
        off = np.clip(rng.normal(0., .5, 12), -1.2, 1.2); lo, hi = (-.5, 1.) if level == 'jig' else (0., 3.); inward = rng.uniform(lo, hi, 2)
        off[w.HR] = -inward[0]; off[6 + w.HR] = inward[1]                                     # left hip roll + and right hip roll - are outward
        a = rng.uniform(0, 2 * np.pi); f = rng.uniform(0., 4.); kp = rng.uniform(40., 80.)
        out.append(dict(off=np.deg2rad(off).tolist(), dm=rng.uniform(.4, 1.), dx=rng.uniform(-.015, .015), mu=rng.uniform(.5, 1.), kp=kp, kd=.028 * kp, cap=rng.uniform(1.6, 2.45),
                        backlash=rng.uniform(0., .8), push=(f * np.cos(a), f * np.sin(a), 0.), when=rng.uniform(0., 1.)))
    return out


CLEAN = dict(off=[0.] * 12, dm=0., dx=0., mu=.8, kp=KP, kd=KD, cap=2.45, backlash=0., push=(0., 0., 0.), when=0.)


def gap_now(m, d, bid, polys):
    """Distance between the two sole outlines seen from above (m; negative: one over the other)."""
    P = [(d.xpos[b][:2] + (d.xmat[b].reshape(3, 3)[:2, :2] @ (pl / 1e3).T).T) for b, pl in zip(bid, polys)]; best = -np.inf
    for poly in P:
        e = np.roll(poly, -1, axis=0) - poly; nrm = np.c_[e[:, 1], -e[:, 0]] / np.linalg.norm(e, axis=1)[:, None]; a, b = P[0] @ nrm.T, P[1] @ nrm.T
        best = max(best, float((b.min(axis=0) - a.max(axis=0)).max()), float((a.min(axis=0) - b.max(axis=0)).max()))
    return best


def walk(m0, ref, sc, polys=None, stand=None, loads=None):
    """One walk of the table `ref` with the errors `sc`. With `stand` = (force vector N, seconds) the robot only stands and is pushed once.
    A dict given as `loads` comes back with the largest floor force on every sole corner and on each whole sole (N), and the largest torque of every joint (N m)."""
    m = copy.copy(m0); pel = m.body('pelvis').id; floor = m.geom('floor').id; m.geom_friction[:, 0] = sc['mu']
    if sc['dm'] or sc['dx']:                                 # as thubo_walk.simulate: the extra mass sits 0.1 m above the pelvis' own centre of mass
        b0 = m.body_mass[pel]; m.body_ipos[pel] = (m.body_ipos[pel] * b0 + sc['dm'] * (m.body_ipos[pel] + [0, 0, .1])) / (b0 + sc['dm']) + [sc['dx'], 0, 0]; m.body_mass[pel] = b0 + sc['dm']
    d = mj.MjData(m); mj.mj_setConst(m, d); t, qref, qcmd, wl = ref['t'], ref['qref'], ref['qcmd'], ref['wl']; dtc = float(t[1] - t[0]); sub = int(round(dtc / m.opt.timestep))
    d.qpos[:] = qref[0]; mj.mj_forward(m, d); lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]; off = np.array(sc['off']); db = np.deg2rad(sc['backlash']) / 2
    feet = [m.body('left_ankle_roll').id, m.body('right_ankle_roll').id]; soles = {g for g in range(m.ngeom) if m.geom_bodyid[g] in feet and m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE}
    g = ref['gait']; pre = 150; n = len(t) if stand is None else 400; t_push = (g['t_settle'] + sc['when'] * g['n_steps'] * g['t_step'], .1, sc['push']) if stand is None else (1., stand[1], stand[0])
    corner = np.zeros(m.ngeom); whole = np.zeros(2); peak = np.zeros(12); f6 = np.zeros(6)
    servo = qcmd[0].copy(); queue = []; u = np.zeros(12); fall = False; tilt_max = 0.; selfc = footc = other = 0; gap = np.inf; x0 = float(d.qpos[0])
    for i in range(pre + n):
        k = 0 if stand is not None else max(i - pre, 0); cmd = qcmd[k].copy(); tt = (i - pre) * dtc
        R = d.xmat[pel].reshape(3, 3); roll = np.arctan2(R[2, 1], R[2, 2]); pitch = np.arcsin(np.clip(-R[2, 0], -1, 1)); gx, gy = d.qvel[3:5]
        for leg, wt in enumerate((wl[k], 1 - wl[k])):
            o = 6 * leg; c = lambda v: float(np.clip(v, -FB.max_offset, FB.max_offset))
            cmd[o + w.AP] += c(wt * (FB.ankle_p * pitch + FB.ankle_d * gy)); cmd[o + w.AR] += c(wt * (FB.ankle_p * roll + FB.ankle_d * gx)); cmd[o + w.HP] += c(FB.hip_p * pitch); cmd[o + w.HR] += c(FB.hip_p * roll)
        cmd = np.clip(np.round(cmd * 4096 / (2 * np.pi)) * 2 * np.pi / 4096, lo, hi) + off * min(1., i / 100.)      # the joint goes to target + zero error (brought in over the first second)
        queue.append((d.time + .02, cmd))
        d.xfrc_applied[pel, :3] = t_push[2] if t_push[0] <= tt < t_push[0] + t_push[1] else 0
        for _ in range(sub):
            while queue and queue[0][0] <= d.time + 1e-9:
                servo = queue.pop(0)[1]
            err = servo - d.qpos[7:]
            if db:
                err = np.sign(err) * np.maximum(np.abs(err) - db, 0)
            want = sc['kp'] * err - sc['kd'] * d.qvel[6:]; cap = np.minimum(sc['cap'], np.maximum(0, 4.903 * (1 - np.minimum(np.abs(d.qvel[6:]) / 7.854, 1)))); cap = np.where(want * d.qvel[6:] < 0, sc['cap'], cap)
            u += (1 - np.exp(-m.opt.timestep / .01)) * (np.clip(want, -cap, cap) - u); u = np.clip(u, -cap, cap); d.ctrl[:] = u; mj.mj_step(m, d)
            now = np.zeros(2)
            for ci in range(d.ncon):
                g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
                if floor in (g1, g2):
                    g = g1 if g2 == floor else g2; other += g not in soles
                    if loads is not None and g in soles and i >= pre:
                        mj.mj_contactForce(m, d, ci, f6); corner[g] = max(corner[g], f6[0]); now[feet.index(m.geom_bodyid[g])] += f6[0]
                else:
                    selfc += 1; footc += m.geom_bodyid[g1] in feet and m.geom_bodyid[g2] in feet
            whole = np.maximum(whole, now); peak = np.maximum(peak, np.abs(u))
        tilt = float(np.arccos(np.clip(d.xmat[pel][8], -1, 1))); tilt_max = max(tilt_max, tilt)
        if polys is not None and i % 2 == 0:
            gap = min(gap, gap_now(m, d, feet, polys))
        if d.qpos[2] < .25 or tilt > np.deg2rad(40):
            fall = True; break
    if loads is not None:
        loads.update(corner={m.geom(g).name: float(corner[g]) for g in sorted(soles)}, corner_xy={m.geom(g).name: (1e3 * m.geom_pos[g][:2]).tolist() for g in sorted(soles)}, sole=whole.tolist(), torque=peak.tolist(), weight=float(9.81 * m.body_mass.sum()))
    return dict(fell=fall, touched=selfc > 0, feet_touched=footc > 0, floor_other=other > 0, ok=not (fall or selfc or other), tilt=float(np.rad2deg(tilt_max)), gap_mm=1e3 * gap, advance=float(d.qpos[0] - x0))


def plans(path, cfg, motions):
    w.MODEL = path; m = mj.MjModel.from_xml_path(str(path)); out = {}
    for name, kw in motions.items():
        out[name] = w.plan(G(width=cfg['width'] / 1e3, zmp_in=cfg['zmp_in'] / 1e3, **kw), m=m, verbose=False)
    return m, out


def screen_job(cfg):
    foot = {k: cfg[k] for k in FOOT if k in cfg}; path = model_file(foot); row = dict(cfg, area_cm2=round(area(foot), 1), gap_straight_mm=110 - 2 * cfg['inner'], gap_stand_mm=cfg['width'] - 2 * cfg['inner'])
    try:
        m, refs = plans(path, cfg, SHORT)
    except ValueError as e:
        path.unlink(missing_ok=True); return dict(row, error=str(e)[:120])
    row['clean_ok'] = all(walk(m, r, CLEAN)['ok'] for r in refs.values())
    for level in LEVELS:
        res = [walk(m, r, sc) for r in refs.values() for sc in scenarios(cfg['n'], level)]
        row[level] = dict(ok=round(float(np.mean([r['ok'] for r in res])), 3), fell=round(float(np.mean([r['fell'] for r in res])), 3), touched=round(float(np.mean([r['touched'] for r in res])), 3), tilt=round(float(np.mean([min(r['tilt'], 40.) for r in res])), 2))
    path.unlink(missing_ok=True); return row


def push_limit(m, ref, direction, payload=.7):
    """Largest push (N, for 0.2 s, on the pelvis) the standing robot takes without falling or putting a leg against the other."""
    sc = dict(CLEAN, dm=payload); lo, hi = 0., 60.
    for _ in range(8):
        f = (lo + hi) / 2; r = walk(m, ref, sc, stand=(np.array(direction, float) * f, .2)); lo, hi = (f, hi) if not r['fell'] else (lo, f)
    return round(lo, 1)


def final_job(cfg):
    foot = {k: cfg[k] for k in FOOT if k in cfg}; path = model_file(foot); polys = [outline('L', foot), outline('R', foot)]
    row = dict(cfg, area_cm2=round(area(foot), 1), gap_straight_mm=110 - 2 * cfg['inner'], gap_stand_mm=cfg['width'] - 2 * cfg['inner'])
    try:
        m, refs = plans(path, cfg, LONG)
    except ValueError as e:
        path.unlink(missing_ok=True); return dict(row, error=str(e)[:120])
    clean = {k: walk(m, r, CLEAN, polys) for k, r in refs.items()}; row['clean_ok'] = all(r['ok'] for r in clean.values()); row['clean_gap_mm'] = round(min(r['gap_mm'] for r in clean.values()), 1)
    row['com_sway_mm'] = round(refs['walk_forward']['report']['com_sway_mm'], 1); row['hip_roll_torque_Nm'] = round(float(np.max(refs['walk_forward']['report']['planned_torque_peak_Nm'][1::6])), 2)
    for level in LEVELS:
        sets = scenarios(cfg['n'], level, seed=1); per = {}
        for k, r in refs.items():
            res = [walk(m, r, sc, polys) for sc in sets]; per[k] = dict(ok=round(float(np.mean([x['ok'] for x in res])), 3), fell=round(float(np.mean([x['fell'] for x in res])), 3), touched=round(float(np.mean([x['touched'] for x in res])), 3),
                                                                 gap_p05_mm=round(float(np.percentile([x['gap_mm'] for x in res], 5)), 1))
        row[level] = dict(ok=round(float(np.mean([v['ok'] for v in per.values()])), 3), fell=round(float(np.mean([v['fell'] for v in per.values()])), 3), touched=round(float(np.mean([v['touched'] for v in per.values()])), 3), motions=per)
    f = refs['walk_forward']; row['stand_push_N'] = dict(to_the_side=push_limit(m, f, (0, 1, 0)), forward=push_limit(m, f, (1, 0, 0)), backward=push_limit(m, f, (-1, 0, 0)))
    path.unlink(missing_ok=True); return row


def score(r):
    return -1. if 'error' in r or not r['clean_ok'] else .5 * (r['jig']['ok'] + r['hand']['ok'])


def show(rows, n=25):
    print(f'{"inner":>5} {"outer":>5} {"cut":>4} {"width":>5} {"zmp_in":>6} | {"gap":>4} {"area":>5} | {"jig ok":>6} {"fell":>5} {"touch":>5} | {"hand ok":>7} {"fell":>5} {"touch":>5}')
    for r in sorted(rows, key=score, reverse=True)[:n]:
        if 'error' in r:
            continue
        print(f'{r["inner"]:5.0f} {r["outer"]:5.0f} {r["cut"]:>4} {r["width"]:5.0f} {r["zmp_in"]:6.0f} | {r["gap_stand_mm"]:4.0f} {r["area_cm2"]:5.1f} | {r["jig"]["ok"]:6.2f} {r["jig"]["fell"]:5.2f} {r["jig"]["touched"]:5.2f} | {r["hand"]["ok"]:7.2f} {r["hand"]["fell"]:5.2f} {r["hand"]["touched"]:5.2f}'
              + ('' if r['clean_ok'] else '   (fails with no errors at all)'))


def run(job, cfgs, out, workers):
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(job, cfgs, chunksize=1)):
            rows.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(cfgs):
                print(f'{i + 1}/{len(cfgs)}  {time.time() - t0:.0f} s', flush=True); out.write_text(json.dumps(rows, indent=1), encoding='utf8')
    return rows


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'screen'; workers = int(os.environ.get('THUBO_WORKERS', '20')); CHK.mkdir(parents=True, exist_ok=True)
    if mode in GRID:
        n = int(os.environ.get('THUBO_N', '12' if mode == 'screen' else '24')); ins, outs, cuts, wds, zs, edge = GRID[mode]
        cfgs = [dict(inner=a, outer=b, cut=c, width=wd, zmp_in=z, n=n) for a, b, c, wd, z in itertools.product(ins, outs, cuts, wds, zs) if wd - 2 * a >= 10 and z <= a - edge]
        print(len(cfgs), 'outline / spacing / zmp_in sets,', 2 * 2 * n, 'walks each', flush=True)
        rows = run(screen_job, cfgs, CHK / f'foot_study_{mode}.json', workers); show(rows, 40)
    elif mode == 'length':                                   # heel and toe of the best outlines: every outline tipped over its heel first (stand push 8 N forward, 5.9 N backward)
        n = int(os.environ.get('THUBO_N', '60'))
        cfgs = [dict(inner=30., outer=b, cut='mid', heel=h, toe=t, width=125., zmp_in=24., n=n, name=f'heel {h:.0f} toe {t:.0f}') for b in (72., 80.) for h in (60., 70., 80., 90.) for t in (100., 115.)]
        rows = run(final_job, cfgs, CHK / 'foot_study_length.json', workers)
        for r in rows:
            print(f'{r["name"]:16s} outer {r["outer"]:.0f} | area {r["area_cm2"]:5.1f} | jig {r["jig"]["ok"]:.2f} hand {r["hand"]["ok"]:.2f} | fell {r["jig"]["fell"]:.2f} {r["hand"]["fell"]:.2f} | stand push', r['stand_push_N'], '| hand:', {k[:9]: v['ok'] for k, v in r['hand']['motions'].items()})
    elif mode == 'tune':                                     # outer 80, heel 80 (where 'wide' and 'length' stop gaining): the inner edge with the two settings of the tables
        n = int(os.environ.get('THUBO_N', '60'))
        cfgs = [dict(inner=a, outer=80., cut='mid', heel=80., toe=100., width=wd, zmp_in=z, n=n, name='tune') for a in (26., 28., 30., 32.) for wd in (120., 125., 130., 135.) for z in (22., 26.) if z <= a - 2]
        rows = run(final_job, cfgs, CHK / 'foot_study_tune.json', workers)
        for r in sorted(rows, key=score, reverse=True):
            print(f'inner {r["inner"]:.0f} width {r["width"]:.0f} zmp_in {r["zmp_in"]:.0f} | gap {r["gap_stand_mm"]:.0f} | jig {r["jig"]["ok"]:.3f} hand {r["hand"]["ok"]:.3f} | fell {r["jig"]["fell"]:.2f} {r["hand"]["fell"]:.2f} touched {r["jig"]["touched"]:.2f} {r["hand"]["touched"]:.2f} | sway {r["com_sway_mm"]} | push', r['stand_push_N'])
    elif mode == 'ribs':                                     # the I40 outline with the weight of its ribs: none (as in 'tune'), the first set, revision 2 (after the strength check)
        n = int(os.environ.get('THUBO_N', '60'))
        cfgs = [dict(inner=28., outer=80., cut='mid', heel=80., toe=100., ribs_g=g, width=wd, zmp_in=26., n=n, name=f'ribs {g:.0f} g') for g in RIBS_G for wd in (125., 130.)]
        rows = run(final_job, cfgs, CHK / 'foot_study_ribs.json', workers)
        for r in rows:
            print(f'{r["name"]:10s} width {r["width"]:.0f} | jig {r["jig"]["ok"]:.3f} hand {r["hand"]["ok"]:.3f} | fell {r["jig"]["fell"]:.2f} {r["hand"]["fell"]:.2f} touched {r["jig"]["touched"]:.2f} {r["hand"]["touched"]:.2f} | push', r['stand_push_N'], '| hand:', {k[:9]: v['ok'] for k, v in r['hand']['motions'].items()})
    elif mode == 'final':
        top = int(sys.argv[2]) if len(sys.argv) > 2 else 12; n = int(os.environ.get('THUBO_N', '60')); seen = []; cfgs = []
        found = [r for g in GRID if (CHK / f'foot_study_{g}.json').exists() for r in json.loads((CHK / f'foot_study_{g}.json').read_text(encoding='utf8'))]
        for r in sorted(found, key=score, reverse=True):
            key = (r['inner'], r['outer'], r['cut'])
            if 'error' not in r and seen.count(key) < 2 and len(cfgs) < top:           # at most two settings of one outline
                seen.append(key); cfgs.append(dict(inner=r['inner'], outer=r['outer'], cut=r['cut'], width=r['width'], zmp_in=r['zmp_in'], n=n, name='screen'))
        for a, b, c, wd, z in PICK:                         # chosen by hand from the three grids (their scores come from few walks each)
            cfgs.append(dict(inner=a, outer=b, cut=c, width=wd, zmp_in=z, n=n, name='pick'))
        for name, a, b, c in (('old 88 mm', 44., 44., 'none'), ('I39', 28., 48., 'mid')):          # the feet that exist, with the tables as they are (zmp_in 22) and with their best setting of the screen
            for wd in (125., 135.):
                cfgs.append(dict(inner=a, outer=b, cut=c, width=wd, zmp_in=22., n=n, name=name))
        rows = run(final_job, cfgs, CHK / 'foot_study_final.json', workers); show(rows, len(rows))
        for r in rows:
            if 'error' not in r:
                print(r['name'], r['inner'], r['outer'], r['cut'], r['width'], r['zmp_in'], '| clean gap', r['clean_gap_mm'], '| sway', r['com_sway_mm'], '| hip roll N m', r['hip_roll_torque_Nm'], '| stand push', r['stand_push_N'],
                      '| hand:', {k: v['ok'] for k, v in r['hand']['motions'].items()})
