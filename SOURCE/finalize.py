"""Produce the delivered motions, videos, servo command tables and the robustness record."""
import csv, json, sys
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import thubo_walk as w
import sweep

FINAL = w.FINAL
MOTIONS = {
    'walk_forward': w.Gait(n_steps=20),
    'walk_slow_first_trial': w.Gait(n_steps=12, step=0.02, t_step=0.6),
    'step_in_place': w.Gait(n_steps=12, step=0.0),
    'turn_left': w.Gait(n_steps=12, step=0.0, turn=np.deg2rad(8)),
    'walk_backward': w.Gait(n_steps=12, step=-0.025),
}
ROBUST = [('nominal', {}), ('floor friction 0.4', {'p.floor_friction': .4}), ('floor friction 1.0', {'p.floor_friction': 1.}),
          ('mass -15 %', {'p.mass_scale': .85}), ('mass +15 %', {'p.mass_scale': 1.15}),
          ('no battery (-0.3 kg)', {'p.payload_dm': -.3}), ('payload +0.3 kg', {'p.payload_dm': .3}), ('payload +0.6 kg', {'p.payload_dm': .6}),
          ('pelvis CoM 30 mm back', {'p.payload_dx': -.03}), ('pelvis CoM 30 mm forward', {'p.payload_dx': .03}),
          ('servo stiffness 30', {'p.kp': 30}), ('servo stiffness 50', {'p.kp': 50}), ('servo stiffness 120', {'p.kp': 120}), ('servo stiffness 200', {'p.kp': 200}),
          ('command delay 0 ms', {'p.delay': 0.}), ('command delay 40 ms', {'p.delay': .04}), ('command delay 60 ms', {'p.delay': .06}),
          ('backlash surrogate 0.5 deg', {'p.deadband_deg': .5}), ('backlash surrogate 1 deg', {'p.deadband_deg': 1.}), ('backlash surrogate 2 deg', {'p.deadband_deg': 2.}),
          ('joint friction 0.1 N m', {'p.frictionloss': .1}), ('joint friction 0.25 N m', {'p.frictionloss': .25}),
          ('supply 11.1 V', {'p.voltage': 11.1}), ('supply 10.5 V', {'p.voltage': 10.5}),
          ('no load compensation', {'g.ff_gain': 0.}), ('half load compensation', {'g.ff_gain': .5}),
          ('IMU noise 0.5 deg, gyro 0.05 rad/s', {'p.imu_noise_deg': .5, 'p.gyro_noise': .05}),
          ('soft + backlash + friction', {'p.kp': 50, 'p.deadband_deg': 1., 'p.frictionloss': .1}),
          ('stiff + backlash + heavy', {'p.kp': 160, 'p.deadband_deg': 1., 'p.mass_scale': 1.1}),
          ('push 4 N forward 0.1 s', {'p.push_time': 4.2, 'p.push_force': (4., 0., 0.)}), ('push 4 N backward 0.1 s', {'p.push_time': 4.2, 'p.push_force': (-4., 0., 0.)}),
          ('push 4 N left 0.1 s', {'p.push_time': 4.2, 'p.push_force': (0., 4., 0.)}), ('push 4 N right 0.1 s', {'p.push_time': 4.2, 'p.push_force': (0., -4., 0.)}),
          ('open loop (no IMU)', {'f.ankle_d': 0., 'f.hip_p': 0.}), ('open loop, servo stiffness 200', {'f.ankle_d': 0., 'f.hip_p': 0., 'p.kp': 200})]


def export_commands(ref, stem):
    """Servo table: time, 12 joint angles (deg) and FEETECH counts relative to the neutral (CAD upright) pose."""
    q = ref['qcmd']; counts = np.round(q * 4096 / (2 * np.pi)).astype(int)
    with open(stem.with_suffix('.csv'), 'w', newline='', encoding='utf8') as fh:
        c = csv.writer(fh)
        c.writerow(['time_s'] + [n + '_deg' for n in w.NAMES] + [n + '_count_offset' for n in w.NAMES] + ['left_support_weight'])
        for i in range(len(q)):
            c.writerow([f'{ref["t"][i]:.2f}'] + [f'{v:.3f}' for v in np.rad2deg(q[i])] + list(counts[i]) + [f'{ref["wl"][i]:.3f}'])
    w.save_reference(ref, stem.with_suffix('.npz'))


def main():
    from render_walk import render, still_pose
    (FINAL / 'MOTION').mkdir(exist_ok=True); (FINAL / 'MP4').mkdir(exist_ok=True); (FINAL / 'PREVIEW').mkdir(exist_ok=True)
    summary = {}
    for name, g in MOTIONS.items():
        ref = w.plan(g, verbose=False); export_commands(ref, FINAL / 'MOTION' / name)
        entry = dict(gait=asdict(g), plan=ref['report'])
        for cap in (1.4, 2.45):
            r = w.simulate(ref, w.Plant(cap=cap), w.Feedback(), record=(cap == 2.45))
            log = r.pop('log', None); entry[f'simulation_cap_{cap}_Nm'] = r
            if log is not None:
                render(log['qpos'], g.dt, FINAL / 'MP4' / f'{name}.mp4')
                if name == 'walk_forward':
                    np.savez_compressed(FINAL / 'MOTION' / 'walk_forward_simulated.npz', **log)
                    still_pose(log['qpos'][int(len(log['qpos']) * .45)], FINAL / 'PREVIEW' / 'walk_mid_stride.png', azimuth=120, distance=1.1)
        summary[name] = entry
        s = entry['simulation_cap_2.45_Nm']; s14 = entry['simulation_cap_1.4_Nm']
        print(name, 'pass', s['walk_pass'], s14['walk_pass'], 'adv', round(s['advance_m'], 3), 'yaw', round(s['yaw_drift_deg'], 1), 'tilt', round(s['max_tilt_deg'], 2), round(s14['max_tilt_deg'], 2), flush=True)
    (FINAL / 'CHECKS' / 'motions.json').write_text(json.dumps(summary, indent=1), encoding='utf8')
    cases = [dict({'g.n_steps': 16, 'p.cap': cap, 'label': label}, **c) for label, c in ROBUST for cap in (1.4, 2.45)]
    rows = sweep.execute(cases, procs=20)
    table = []
    for label, c in ROBUST:
        a, b = [r for r in rows if r['label'] == label]
        table.append(dict(case=label, overrides={k: v for k, v in c.items()},
                          cap_1p4=dict(passed=a.get('ok'), fell=a.get('fell'), tilt_deg=a.get('tilt'), advance_m=a.get('adv'), saturation=a.get('sat'), rms_Nm=a.get('rms')),
                          cap_2p45=dict(passed=b.get('ok'), fell=b.get('fell'), tilt_deg=b.get('tilt'), advance_m=b.get('adv'), saturation=b.get('sat'), rms_Nm=b.get('rms'))))
    (FINAL / 'CHECKS' / 'robustness.json').write_text(json.dumps(dict(
        note='16 steps of 40 mm, planned advance 0.60 m. cap = sustained torque limit of the servo surrogate. Simulation only.', cases=table), indent=1), encoding='utf8')
    print('robust pass', sum(bool(t['cap_1p4']['passed']) for t in table), sum(bool(t['cap_2p45']['passed']) for t in table), 'of', len(table),
          'falls', sum(bool(t['cap_1p4']['fell']) for t in table), sum(bool(t['cap_2p45']['fell']) for t in table))


if __name__ == '__main__':
    main()
