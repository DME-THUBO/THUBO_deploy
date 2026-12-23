"""THUBO I35 walking: ZMP/LIPM gait planner + whole-body IK + position-servo simulation.

The planner outputs joint position commands only (100 Hz), i.e. what a FEETECH bus servo accepts.
Nothing here has been run on hardware; the servo model is an assumed surrogate.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from scipy import sparse
from scipy.sparse.linalg import spsolve

FINAL = Path(__file__).resolve().parents[1]
import os
MODEL = Path(os.environ.get('THUBO_MODEL', FINAL / 'MODEL_I35_FOOT88' / 'thubo_i35.xml'))
G = 9.81
JN = ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']
NAMES = [f'{s}_{j}' for s in ('left', 'right') for j in JN]
YAW, HR, HP, KN, AP, AR = range(6)


@dataclass
class Gait:
    dt: float = 0.01          # command period (s)
    height: float = 0.392     # pelvis origin (hip roll axis) above ground (m); straight leg = 0.409
    width: float = 0.125      # lateral distance between ankle centres (m); neutral CAD spacing is 0.142
    step: float = 0.04        # forward advance per step (m)
    side: float = 0.0         # lateral advance per left/right step pair (m)
    turn: float = 0.0         # yaw per step (rad)
    t_step: float = 0.50      # one step (double + single support) (s)
    ds: float = 0.30          # double-support fraction of a step
    lift: float = 0.015       # swing sole clearance (m)
    n_steps: int = 12
    t_settle: float = 1.0
    t_final: float = 1.6
    zmp_x: float = 0.005      # ZMP reference ahead of the ankle point (sole spans -0.060 .. +0.100)
    zmp_in: float = 0.022     # ZMP reference shifted towards the inner sole edge
    jerk_w: float = 2e-6      # CoM jerk weight of the ZMP tracking problem
    filter_iters: int = 2     # multi-body dynamics filter passes
    kp_assumed: float = 80.   # servo stiffness assumed for load compensation (N m/rad)
    kd_assumed: float = 1.5
    ff_gain: float = 1.0      # 0 disables load compensation of the commands


@dataclass
class Plant:
    kp: float = 80.           # servo position stiffness (N m/rad) - assumed, not measured
    kd: float = 1.5
    cap: float = 1.40         # torque cap used as the sustained limit (N m)
    stall: float = 4.903      # data sheet stall torque at 12 V
    w0: float = 7.854         # data sheet no-load speed at 12 V (rad/s)
    voltage: float = 12.0
    delay: float = 0.02       # command latency (s)
    lag: float = 0.01         # torque time constant (s)
    deadband_deg: float = 0.0 # crude backlash surrogate on the position error
    floor_friction: float = 0.8
    mass_scale: float = 1.0
    frictionloss: float = 0.0 # joint dry friction (N m)
    damping: float = 0.03
    armature: float = 0.002
    payload_dx: float = 0.0   # shift of the pelvis centre of mass (m), model error test
    payload_dz: float = 0.0
    payload_dm: float = 0.0   # extra pelvis mass (kg)
    imu_noise_deg: float = 0.0
    gyro_noise: float = 0.0
    push_time: float = -1.0   # external impulse test
    push_force: tuple = (0., 0., 0.)
    push_duration: float = 0.1
    floor_bump: float = 0.0   # unused height offset placeholder


@dataclass
class Feedback:
    ankle_p: float = 0.0      # stance ankle offset per rad of trunk tilt
    ankle_d: float = 0.05     # stance ankle offset per rad/s of trunk rate (gyro damping)
    hip_p: float = 0.25       # hip offset per rad of trunk tilt
    max_offset: float = 0.12  # rad


def smooth5(u):
    u = np.clip(u, 0, 1); return 10 * u**3 - 15 * u**4 + 6 * u**5


def smooth3(u):
    u = np.clip(u, 0, 1); return 3 * u**2 - 2 * u**3


def rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rotvec(R):
    t = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / 2 if t < 1e-6 else v * t / (2 * np.sin(t))


class Kin:
    """Numerical IK of both 6-DOF legs on the MuJoCo model (no closed form: hip axes do not intersect)."""
    def __init__(self, m):
        self.m = m; self.d = mj.MjData(m)
        self.sid = [m.site('left_sole').id, m.site('right_sole').id]
        self.jp = np.zeros((3, m.nv)); self.jr = np.zeros((3, m.nv))
        self.lo = m.jnt_range[1:, 0].copy(); self.hi = m.jnt_range[1:, 1].copy()

    def solve(self, base, yaw, feet, q, tol=1e-8):
        m, d = self.m, self.d
        d.qpos[:3] = base; d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        q = q.copy()
        for it in range(80):
            d.qpos[7:] = q
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
            worst = 0.
            for leg in range(2):
                p = d.site_xpos[self.sid[leg]]; R = d.site_xmat[self.sid[leg]].reshape(3, 3)
                e = np.r_[feet[leg][:3] - p, rotvec(rz(feet[leg][3]) @ R.T)]
                worst = max(worst, np.abs(e).max())
                mj.mj_jacSite(m, d, self.jp, self.jr, self.sid[leg])
                c = slice(6 + 6 * leg, 12 + 6 * leg)
                J = np.vstack([self.jp[:, c], self.jr[:, c]])
                q[6 * leg:6 * leg + 6] += np.linalg.solve(J.T @ J + 1e-7 * np.eye(6), J.T @ e)
            if worst < tol:
                break
        else:
            raise ValueError(f'IK did not converge (error {worst:.2e})')
        if np.any(q < self.lo - 1e-6) or np.any(q > self.hi + 1e-6):
            bad = [(NAMES[i], round(float(np.rad2deg(q[i])), 1)) for i in range(12) if q[i] < self.lo[i] - 1e-6 or q[i] > self.hi[i] + 1e-6]
            raise ValueError(f'reference outside joint range: {bad}')
        return q, d.subtree_com[1].copy()


def solve_com(zmp, zc, dt, jerk_w):
    """CoM trajectory whose LIPM ZMP tracks `zmp` (N,) in least squares with a jerk penalty; rest at both ends."""
    n = len(zmp); k = zc / G / dt**2
    P = sparse.diags([np.full(n - 1, -k), np.full(n, 1 + 2 * k), np.full(n - 1, -k)], [-1, 0, 1], format='lil')
    P[0, :] = 0; P[0, 0] = 1; P[-1, :] = 0; P[-1, -1] = 1
    D3 = sparse.diags([-1., 3., -3., 1.], [0, 1, 2, 3], shape=(n - 3, n)) / dt**3
    big = 1e3
    E = sparse.lil_matrix((4, n)); E[0, 0] = big; E[1, 0] = -big; E[1, 1] = big; E[2, -1] = big; E[3, -2] = -big; E[3, -1] = big
    e = np.array([big * zmp[0], 0, big * zmp[-1], 0])
    P = P.tocsr(); E = E.tocsr()
    A = P.T @ P + jerk_w * (D3.T @ D3) + E.T @ E
    return spsolve(A.tocsc(), P.T @ zmp + E.T @ e)


def footsteps(g):
    """Return list of (swing leg index, from pose, to pose); pose = (x, y, yaw); leg 0 = left."""
    feet = [np.array([0, g.width / 2, 0.]), np.array([0, -g.width / 2, 0.])]
    body = np.zeros(3); out = []
    swing = 1 if g.side <= 0 else 0
    for k in range(g.n_steps):
        if k < g.n_steps - 1:
            body[2] += g.turn
            lateral = g.side if ((swing == 0) == (g.side > 0)) else 0.
            body[:2] += rz(body[2])[:2, :2] @ [g.step, lateral]
        sign = 1 if swing == 0 else -1
        to = np.r_[body[:2] + rz(body[2])[:2, :2] @ [0, sign * g.width / 2], body[2]]
        out.append((swing, feet[swing].copy(), to)); feet[swing] = to; swing = 1 - swing
    return out


def plan(g: Gait, m=None, verbose=True):
    m = m or mj.MjModel.from_xml_path(str(MODEL))
    kin = Kin(m); dt = g.dt
    steps = footsteps(g)
    T = g.t_settle + g.n_steps * g.t_step + g.t_final
    n = int(round(T / dt)) + 1; t = np.arange(n) * dt

    def zpt(pose, leg):
        return pose[:2] + rz(pose[2])[:2, :2] @ [g.zmp_x, -(1 if leg == 0 else -1) * g.zmp_in]
    feet = [np.array([0, g.width / 2, 0.]), np.array([0, -g.width / 2, 0.])]
    foot = np.zeros((n, 2, 4))          # x y z yaw
    zmp = np.zeros((n, 2)); wl = np.full(n, .5); yaw = np.zeros(n)
    centre = lambda f: (zpt(f[0], 0) + zpt(f[1], 1)) / 2
    prev_pt, prev_w = centre(feet), .5
    k0 = int(round(g.t_settle / dt)); nstep = int(round(g.t_step / dt)); nds = int(round(g.ds * g.t_step / dt))
    for i in range(k0):
        zmp[i] = prev_pt
        for leg in range(2):
            foot[i, leg] = [*feet[leg][:2], 0, feet[leg][2]]
    for k, (swing, a, b) in enumerate(steps):
        stance = 1 - swing; pt = zpt(feet[stance], stance); w = 1. if stance == 0 else 0.
        for j in range(nstep):
            i = k0 + k * nstep + j
            if j < nds:
                s = smooth3((j + 1) / nds); zmp[i] = (1 - s) * prev_pt + s * pt; wl[i] = (1 - s) * prev_w + s * w; pose = a; z = 0.
            else:
                u = (j - nds + 1) / (nstep - nds); zmp[i] = pt; wl[i] = w
                pose = a + (b - a) * smooth5((u - .04) / .88); z = g.lift * 64 * u**3 * (1 - u)**3
            foot[i, swing] = [*pose[:2], z, pose[2]]
            foot[i, stance] = [*feet[stance][:2], 0, feet[stance][2]]
        feet[swing] = b; prev_pt, prev_w = pt, w
    i0 = k0 + g.n_steps * nstep; nend = int(round(.5 / dt))
    for i in range(i0, n):
        s = smooth3((i - i0 + 1) / nend); zmp[i] = (1 - s) * prev_pt + s * centre(feet); wl[i] = (1 - s) * prev_w + s * .5
        for leg in range(2):
            foot[i, leg] = [*feet[leg][:2], 0, feet[leg][2]]
    yaw = (foot[:, 0, 3] + foot[:, 1, 3]) / 2

    # CoM height of the standing posture
    q = np.tile([0, 0, -.25, .5, -.25, 0], 2).astype(float)
    base = np.r_[zmp[0], g.height]
    for _ in range(30):
        q, com = kin.solve(base, 0., foot[0], q); base[:2] += zmp[0] - com[:2]
    zc = float(com[2])

    com_ref = np.c_[solve_com(zmp[:, 0], zc, dt, g.jerk_w), solve_com(zmp[:, 1], zc, dt, g.jerk_w)]
    mtot = float(mj.mj_getTotalmass(m))
    d = mj.MjData(m)
    report = dict(com_height_m=zc, mass_kg=mtot, duration_s=float(t[-1]))
    for it in range(g.filter_iters + 1):
        qref = np.zeros((n, m.nq)); com = np.zeros((n, 3)); b = base.copy(); qq = q.copy()
        for i in range(n):
            if i:
                b[:2] += com_ref[i] - com_ref[i - 1]
            for _ in range(12):
                qq, c = kin.solve(b, yaw[i], foot[i], qq); err = com_ref[i] - c[:2]
                if np.abs(err).max() < 2e-6:
                    break
                b[:2] += 1.3 * err
            qref[i, :3] = b; qref[i, 3:7] = [np.cos(yaw[i] / 2), 0, 0, np.sin(yaw[i] / 2)]; qref[i, 7:] = qq; com[i] = c
        vel = np.zeros((n, m.nv)); L = np.zeros((n, 3))
        for i in range(n):
            a, c = max(i - 1, 0), min(i + 1, n - 1)
            mj.mj_differentiatePos(m, vel[i], (c - a) * dt, qref[a], qref[c])
            d.qpos[:] = qref[i]; d.qvel[:] = vel[i]
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d); mj.mj_comVel(m, d); mj.mj_subtreeVel(m, d)
            L[i] = d.subtree_angmom[1]
        acc = np.gradient(vel, dt, axis=0); cdd = np.gradient(np.gradient(com, dt, axis=0), dt, axis=0); Ld = np.gradient(L, dt, axis=0)
        fz = mtot * (cdd[:, 2] + G)
        zmp_mb = np.c_[com[:, 0] - (mtot * com[:, 2] * cdd[:, 0] + Ld[:, 1]) / fz, com[:, 1] - (mtot * com[:, 2] * cdd[:, 1] - Ld[:, 0]) / fz]
        e = zmp - zmp_mb
        report[f'zmp_error_rms_mm_pass{it}'] = float(1000 * np.sqrt(np.mean(e**2)))
        report[f'zmp_error_max_mm_pass{it}'] = float(1000 * np.abs(e).max())
        if it < g.filter_iters:
            e[0] = 0; e[-1] = 0
            com_ref = com_ref + np.c_[solve_com(e[:, 0], zc, dt, g.jerk_w), solve_com(e[:, 1], zc, dt, g.jerk_w)]

    # Load compensation: inverse dynamics with the planned ground reaction split between the soles.
    mi = mj.MjModel.from_xml_path(str(MODEL)); mi.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONSTRAINT
    di = mj.MjData(mi); sid = kin.sid; bid = [mi.body('left_ankle_roll').id, mi.body('right_ankle_roll').id]
    tau = np.zeros((n, 12)); resid = 0.
    for i in range(n):
        di.qpos[:] = qref[i]; di.qvel[:] = vel[i]; di.qacc[:] = acc[i]; mj.mj_inverse(mi, di)
        F = mtot * (cdd[i] + [0, 0, G]); MO = np.cross(com[i], F) + Ld[i]
        w = [wl[i], 1 - wl[i]]; pts = di.site_xpos[sid]
        rest = MO - sum(np.cross(pts[k], w[k] * F) for k in range(2))
        gf = np.zeros(mi.nv)
        for k in range(2):
            mj.mj_applyFT(mi, di, w[k] * F, w[k] * rest, pts[k], bid[k], gf)
        tau[i] = di.qfrc_inverse[6:] - gf[6:]; resid = max(resid, float(np.abs(di.qfrc_inverse[:6] - gf[:6]).max()))
    qcmd = qref[:, 7:] + g.ff_gain * (tau + g.kd_assumed * vel[:, 6:]) / g.kp_assumed
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    report.update(root_wrench_residual=resid, planned_torque_peak_Nm=np.abs(tau).max(axis=0).tolist(),
                  planned_joint_speed_peak_rad_s=np.abs(vel[:, 6:]).max(axis=0).tolist(),
                  joint_min_deg=np.rad2deg(qref[:, 7:].min(axis=0)).tolist(), joint_max_deg=np.rad2deg(qref[:, 7:].max(axis=0)).tolist(),
                  command_in_range=bool(np.all(qcmd >= lo - 1e-9) and np.all(qcmd <= hi + 1e-9)),
                  planned_advance_m=float(qref[-1, 0] - qref[0, 0]), com_sway_mm=float(1000 * (com[:, 1].max() - com[:, 1].min()) / 2))
    if verbose:
        print(json.dumps(report))
    return dict(t=t, qref=qref, qcmd=np.clip(qcmd, lo, hi), tau_ff=tau, wl=wl, foot=foot, zmp=zmp, zmp_mb=zmp_mb, com=com, gait=asdict(g), report=report)


def simulate(ref, p: Plant = Plant(), fb: Feedback = Feedback(), record=False, seed=0):
    m = mj.MjModel.from_xml_path(str(MODEL)); rng = np.random.default_rng(seed)
    m.geom_friction[:, 0] = p.floor_friction
    m.dof_damping[6:] = p.damping; m.dof_armature[6:] = p.armature; m.dof_frictionloss[6:] = p.frictionloss
    pel = m.body('pelvis').id
    if p.payload_dm or p.payload_dx or p.payload_dz:
        m0 = m.body_mass[pel]; m.body_ipos[pel] = (m.body_ipos[pel] * m0 + p.payload_dm * (m.body_ipos[pel] + [0, 0, .1])) / (m0 + p.payload_dm) + [p.payload_dx, 0, p.payload_dz]
        m.body_mass[pel] = m0 + p.payload_dm
    m.body_mass[:] *= p.mass_scale; m.body_inertia[:] *= p.mass_scale
    d = mj.MjData(m); mj.mj_setConst(m, d)
    t, qref, qcmd, wl = ref['t'], ref['qref'], ref['qcmd'], ref['wl']; dtc = float(t[1] - t[0]); n = len(t)
    d.qpos[:] = qref[0]; mj.mj_forward(m, d)
    sub = int(round(dtc / m.opt.timestep)); v = p.voltage / 12
    capnom = p.cap * v; stall = p.stall * v; w0 = p.w0 * v
    sole = [m.geom('left_sole_collision').id, m.geom('right_sole_collision').id]; sid = [m.site('left_sole').id, m.site('right_sole').id]
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    servo = qcmd[0].copy(); queue = []; u = np.zeros(12); db = np.deg2rad(p.deadband_deg) / 2
    peak = np.zeros(12); sq = np.zeros(12); sat = np.zeros(12); fall = None; tilt_max = 0.; selfc = 0; nonfoot = 0
    log = dict(t=[], qpos=[], foot=[], force=[], tau=[], cmd=[])
    steps = (n - 1) * sub
    for it in range(steps):
        tt = d.time
        if it % sub == 0:
            k = min(it // sub, n - 1); cmd = qcmd[k].copy()
            R = d.xmat[pel].reshape(3, 3)
            roll = np.arctan2(R[2, 1], R[2, 2]) + np.deg2rad(p.imu_noise_deg) * rng.standard_normal()
            pitch = np.arcsin(np.clip(-R[2, 0], -1, 1)) + np.deg2rad(p.imu_noise_deg) * rng.standard_normal()
            gx, gy = d.qvel[3:5] + p.gyro_noise * rng.standard_normal(2)
            w = [wl[k], 1 - wl[k]]
            for leg in range(2):
                o = 6 * leg
                cmd[o + AP] += np.clip(w[leg] * (fb.ankle_p * pitch + fb.ankle_d * gy), -fb.max_offset, fb.max_offset)
                cmd[o + AR] += np.clip(w[leg] * (fb.ankle_p * roll + fb.ankle_d * gx), -fb.max_offset, fb.max_offset)
                cmd[o + HP] += np.clip(fb.hip_p * pitch, -fb.max_offset, fb.max_offset)
                cmd[o + HR] += np.clip(fb.hip_p * roll, -fb.max_offset, fb.max_offset)
            cmd = np.round(cmd * 4096 / (2 * np.pi)) * 2 * np.pi / 4096
            queue.append((tt + p.delay, np.clip(cmd, lo, hi)))
        while queue and queue[0][0] <= tt + 1e-9:
            servo = queue.pop(0)[1]
        err = servo - d.qpos[7:]
        if db:
            err = np.sign(err) * np.maximum(np.abs(err) - db, 0)
        want = p.kp * err - p.kd * d.qvel[6:]
        cap = np.minimum(capnom, np.maximum(0, stall * (1 - np.minimum(np.abs(d.qvel[6:]) / w0, 1))))
        cap = np.where(want * d.qvel[6:] < 0, capnom, cap)
        u += (1 - np.exp(-m.opt.timestep / p.lag)) * (np.clip(want, -cap, cap) - u); u = np.clip(u, -cap, cap)
        d.ctrl[:] = u; sat += np.abs(want) > cap + 1e-6
        d.xfrc_applied[pel, :3] = p.push_force if p.push_time <= tt < p.push_time + p.push_duration else 0
        mj.mj_step(m, d)
        peak = np.maximum(peak, np.abs(u)); sq += u * u
        R = d.xmat[pel].reshape(3, 3); tilt = float(np.arccos(np.clip(R[2, 2], -1, 1))); tilt_max = max(tilt_max, tilt)
        forces = np.zeros(2)
        for ci in range(d.ncon):
            co = d.contact[ci]; g1, g2 = co.geom1, co.geom2
            if 0 in (g1, g2):
                hit = [i for i in range(2) if sole[i] in (g1, g2)]
                if hit:
                    f6 = np.zeros(6); mj.mj_contactForce(m, d, ci, f6); forces[hit[0]] += max(0., f6[0])
                else:
                    nonfoot += 1
            else:
                selfc += 1
        if it % sub == 0:
            log['t'].append(d.time); log['foot'].append(d.site_xpos[sid].copy()); log['force'].append(forces)
            if record:
                log['qpos'].append(d.qpos.copy()); log['tau'].append(u.copy()); log['cmd'].append(servo.copy())
        if d.qpos[2] < .25 or tilt > np.deg2rad(40):
            fall = float(d.time); break
    foot = np.array(log['foot']); force = np.array(log['force']); nrec = len(foot)
    air = (foot[:, :, 2] > .003) & (force < .5)
    def episodes(mask):
        e = np.diff(np.r_[False, mask, False].astype(int)); return int(np.sum((np.where(e == -1)[0] - np.where(e == 1)[0]) * dtc >= .10))
    planned = float(qref[-1, 0] - qref[0, 0]); adv = float(d.qpos[0] - qref[0, 0])
    gait = ref['gait']
    res = dict(fell=fall is not None, fall_time_s=fall, duration_s=float(d.time), advance_m=adv, planned_advance_m=planned,
               lateral_drift_m=float(d.qpos[1] - qref[-1, 1]), yaw_drift_deg=float(np.rad2deg(np.arctan2(d.xmat[pel][3], d.xmat[pel][0]) - 2 * np.arctan2(qref[-1, 6], qref[-1, 3]))),
               swing_episodes=[episodes(air[:, 0]), episodes(air[:, 1])], sole_height_max_mm=(1000 * foot[:, :, 2].max(axis=0)).tolist(),
               max_tilt_deg=float(np.rad2deg(tilt_max)), peak_torque_Nm=peak.tolist(), rms_torque_Nm=np.sqrt(sq / (it + 1)).tolist(),
               saturation_fraction_max=float((sat / (it + 1)).max()), self_contact_samples=int(selfc), nonfoot_floor_samples=int(nonfoot),
               mass_kg=float(mj.mj_getTotalmass(m)), mean_speed_m_s=adv / max(float(d.time) - gait['t_settle'] - gait['t_final'], 1e-9))
    need = gait['n_steps'] // 2 - (1 if gait['step'] == 0 else 0)
    res['walk_pass'] = bool(fall is None and min(res['swing_episodes']) >= max(need - 1, 1) and nonfoot == 0 and selfc == 0
                            and (abs(adv - planned) < max(.25 * abs(planned), .03)))
    if record:
        res['log'] = {k: np.array(v) for k, v in log.items()}
    return res


def save_reference(ref, path):
    np.savez_compressed(path, t=ref['t'], qref=ref['qref'], qcmd=ref['qcmd'], tau_ff=ref['tau_ff'], wl=ref['wl'], foot=ref['foot'],
                        zmp=ref['zmp'], zmp_mb=ref['zmp_mb'], com=ref['com'], joint_names=np.array(NAMES), gait=json.dumps(ref['gait']))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    for k, v in asdict(Gait()).items():
        ap.add_argument('--' + k, type=type(v), default=v)
    ap.add_argument('--ankle_p', type=float, default=0.); ap.add_argument('--ankle_d', type=float, default=0.05); ap.add_argument('--hip_p', type=float, default=0.25)
    ap.add_argument('--cap', type=float, default=1.4); ap.add_argument('--kp', type=float, default=80.)
    a = vars(ap.parse_args())
    g = Gait(**{k: a[k] for k in asdict(Gait())})
    ref = plan(g)
    r = simulate(ref, Plant(cap=a['cap'], kp=a['kp']), Feedback(a['ankle_p'], a['ankle_d'], a['hip_p']))
    print(json.dumps(r, indent=1))
