"""Score IMU feedback gains on the hard open-loop cases (servo stiffness / backlash / mass / load-compensation errors)."""
import itertools, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sweep

HARD = [{'p.kp': 30}, {'p.kp': 200}, {'p.deadband_deg': 2.0}, {'p.mass_scale': 1.15}, {'g.ff_gain': 0.0}, {'p.payload_dx': -0.03},
        {'p.payload_dm': 0.6}, {'p.kp': 50, 'p.deadband_deg': 1.0, 'p.frictionloss': 0.1}, {}]

if __name__ == '__main__':
    grid = json.loads(sys.argv[1]) if len(sys.argv) > 1 else dict(ankle_p=[-0.5, 0, 0.5, 1.0], ankle_d=[-0.05, 0, 0.05, 0.1], hip_p=[-0.5, 0, 0.5])
    fbs = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    cases = []
    for fb in fbs:
        for h in HARD:
            for cap in (1.4, 2.45):
                cases.append(dict({'g.n_steps': 16, 'p.cap': cap}, **h, **{'f.' + k: v for k, v in fb.items()}))
    with ProcessPoolExecutor(20) as ex:
        rows = list(ex.map(sweep.run, cases, chunksize=4))
    per = len(HARD) * 2; out = []
    for i, fb in enumerate(fbs):
        r = rows[i * per:(i + 1) * per]
        out.append((sum(x.get('ok', False) for x in r), sum(not x.get('fell', True) for x in r), float(np.mean([min(x.get('tilt', 40), 40) for x in r])), fb,
                    ''.join('1' if x.get('ok') else ('f' if x.get('fell', True) else '0') for x in r)))
    for o in sorted(out, key=lambda o: (-o[0], o[2])):
        print(o[0], o[1], round(o[2], 2), json.dumps(o[3]), o[4], flush=True)
