"""Motion sets for wider foot spacing (the real robot's feet touched at 125 mm), each checked in simulation the way
the robot is actually driven: no IMU (open loop) and with the panel's default half load compensation, too.

Writes MOTION/w<mm>/<motion>.npz and CHECKS/width_variants.json.   python make_widths.py 135 145 155
For the I33 hips set THUBO_VARIANT=I33 and THUBO_MODEL=<...>/MODEL_I33/thubo_i33.xml first: output goes to MOTION_I33/w<mm>/ and CHECKS/I33/.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import thubo_walk as w

# 2026-12-15, from the robot's own log (step_in_place through the Orange Pi): the servo 'load' is its position error times a
# constant, 100 % at 11 deg. With the 4.9 N m stall torque that is a stiffness of about 25 N m/rad, not the 80 assumed before,
# so the load compensation of the old tables was a third of what the robot needs: it sagged 6-8 deg and the swing foot caught.
# Servo seen in the robot's own logs (2026-12-15, LOGS on the Orange Pi; see README 15):
#   - moving: command - actual = 0.026..0.03 s x joint speed (the motor's speed-torque line; swing knee 5 deg behind at 3 rad/s)
#   - holding a load: the stance knee and hip roll gave way by 1 deg or less under 0.9 / 1.7 N m (the gears hold most of it),
#     so the static stiffness is 70 N m/rad or more, not the 25 that stall torque / error at full duty would give.
# The tables are built for KP 60 with a 0.028 s speed lead (KD = 0.028 KP): within 2.4 deg of tilt on every servo model
# those logs allow (24..100 N m/rad, with and without gear friction and backlash). Lift 25 mm: at 30 mm the swing knee
# would need more than 80 % of the no-load speed the servo has at the 10.3 V the supply sags to.
# THUBO_KP / THUBO_KD / THUBO_LIFT_MM override (first tables: 80, 1.5, 15).
KP = float(os.environ.get('THUBO_KP', '60')); KD = float(os.environ.get('THUBO_KD', f'{.028 * KP:.3f}')); LIFT = float(os.environ.get('THUBO_LIFT_MM', '25')) / 1000
# THUBO_ZMP_IN_MM: how far inside the leg's centre line the weight is carried on one foot. 22 for the 88 mm sole; 26 for the I40 feet
# (inner edge at 28 mm), the value SOURCE/foot_study.py found best for them.
ZMP_IN = float(os.environ.get('THUBO_ZMP_IN_MM', '22')) / 1000
G = lambda **k: w.Gait(lift=LIFT, kp_assumed=KP, kd_assumed=KD, zmp_in=ZMP_IN, **k)
BASE = {'walk_forward': G(n_steps=20, step=0.03 if LIFT > .02 else 0.04), 'walk_slow_first_trial': G(n_steps=12, step=0.02, t_step=0.6), 'step_in_place': G(n_steps=12, step=0.0),
        'turn_left': G(n_steps=12, step=0.0, turn=np.deg2rad(8)), 'turn_right': G(n_steps=12, step=0.0, turn=-np.deg2rad(8)), 'walk_backward': G(n_steps=12, step=-0.025)}
def sole_boxes():
    """Outline of each sole about its ankle point (m), from the model's sole contact boxes: the I39 / I40 feet are not the same to both sides."""
    import mujoco as mj
    m = mj.MjModel.from_xml_path(str(w.MODEL)); out = []
    for side in ('left', 'right'):
        g = m.geom(f'{side}_sole_collision'); (x, y), (a, b) = g.pos[:2], g.size[:2]; out.append(np.array([[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]]))
    return out


SOLE = sole_boxes()
OPEN = w.Feedback(ankle_d=0., hip_p=0.)
VAR = os.environ.get('THUBO_VARIANT', 'I30')
OUT = w.FINAL / 'MOTION' if VAR == 'I30' else w.FINAL / f'MOTION_{VAR}'
CHK = w.FINAL / 'CHECKS' if VAR == 'I30' else w.FINAL / 'CHECKS' / VAR


def seg_dist(p, a, b):
    ab = b - a; s = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1); return float(np.linalg.norm(p - a - s * ab))


def foot_gap(foot):
    """Smallest planned distance between the two sole outlines (mm). Valid while they do not overlap."""
    best = 1e9
    for i in range(0, len(foot), 2):
        P = [f[:2] + SOLE[k] @ np.array([[np.cos(f[3]), np.sin(f[3])], [-np.sin(f[3]), np.cos(f[3])]]) for k, f in enumerate(foot[i])]
        for a, b in ((0, 1), (1, 0)):
            for p in P[a]:
                best = min(best, min(seg_dist(p, P[b][k], P[b][(k + 1) % 4]) for k in range(4)))
    return 1000 * best


def job(args):
    mm, name = args; g = replace(BASE[name], width=mm / 1000)
    try:
        ref = w.plan(g, verbose=False)
    except ValueError as e:
        return dict(width_mm=mm, motion=name, error=str(e))
    if not (VAR == 'I30' and mm == 125):
        out = OUT / f'w{mm}'; out.mkdir(parents=True, exist_ok=True); w.save_reference(ref, out / f'{name}.npz')
    half = dict(ref, qcmd=ref['qref'][:, 7:] + .5 * (ref['qcmd'] - ref['qref'][:, 7:])); row = dict(width_mm=mm, motion=name, planned_foot_gap_mm=round(foot_gap(ref['foot']), 1),
        hip_roll_deg=[round(float(np.rad2deg(ref['qref'][:, 7 + w.HR].min())), 1), round(float(np.rad2deg(ref['qref'][:, 7 + w.HR].max())), 1)], command_in_range=ref['report']['command_in_range'],
        joint_min_deg=[round(x, 1) for x in ref['report']['joint_min_deg'][:6]], joint_max_deg=[round(x, 1) for x in ref['report']['joint_max_deg'][:6]],
        planned_torque_peak_Nm=[round(x, 2) for x in ref['report']['planned_torque_peak_Nm'][:6]])
    for label, r, fb in (('imu', ref, w.Feedback()), ('open', ref, OPEN), ('open_half_comp', half, OPEN)):
        for cap in (2.45, 1.4):
            s = w.simulate(r, w.Plant(cap=cap, kp=KP, kd=KD), fb)
            row[f'{label}_cap{cap}'] = dict(passed=s['walk_pass'], fell=s['fell'], tilt_deg=round(s['max_tilt_deg'], 2), advance_m=round(s['advance_m'], 3), yaw_deg=round(s['yaw_drift_deg'], 1),
                                            peak_hip_roll_Nm=round(max(s['peak_torque_Nm'][w.HR], s['peak_torque_Nm'][6 + w.HR]), 2), self_contact=s['self_contact_samples'])
    return row


if __name__ == '__main__':
    widths = [int(a) for a in sys.argv[1:]] or [135, 145, 155]
    with ProcessPoolExecutor(int(os.environ.get('THUBO_WORKERS', '10'))) as ex:      # 18 at once ran out of memory once
        rows = list(ex.map(job, [(mm, n) for mm in ([125] if VAR == 'I30' else []) + widths for n in BASE]))
    CHK.mkdir(parents=True, exist_ok=True)
    (CHK / 'width_variants.json').write_text(json.dumps(dict(variant=VAR, model=str(w.MODEL.name), servo_kp_Nm_per_rad=KP, servo_kd_Nms_per_rad=KD, swing_lift_mm=LIFT * 1000, zmp_in_mm=ZMP_IN * 1000,
        note='Simulation only. imu = with IMU feedback (not on the robot yet), open = no feedback (how the robot runs), open_half_comp = open loop with load compensation 0.5 (panel default). cap = sustained torque limit N m.',
        rows=rows), indent=1), encoding='utf8')
    for r in rows:
        if 'error' in r:
            print(f'{r["width_mm"]} {r["motion"]:22s} PLAN FAILED: {r["error"]}', flush=True); continue
        f = lambda k: ('ok' if r[k]['passed'] else 'FELL' if r[k]['fell'] else 'fail') + f' {r[k]["tilt_deg"]:.2f}'
        print(f'{r["width_mm"]} {r["motion"]:22s} gap {r["planned_foot_gap_mm"]:5.1f} mm | imu {f("imu_cap2.45")} / {f("imu_cap1.4")} | open {f("open_cap2.45")} / {f("open_cap1.4")} | open half {f("open_half_comp_cap2.45")} / {f("open_half_comp_cap1.4")}'
              f' | hip roll peak {r["open_cap2.45"]["peak_hip_roll_Nm"]} N m | selfc {r["open_cap2.45"]["self_contact"]} | roll {r["hip_roll_deg"]} hip pitch min {r["joint_min_deg"][2]}', flush=True)
