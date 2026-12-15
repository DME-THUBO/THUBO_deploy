"""Loads on the foot part from the walking simulation, for the strength check (SOURCE/foot_fea.py).

    python SOURCE/foot_loads.py        -> CHECKS/I35/foot_loads.json

For the I38 sole and the I40 foot: the six motions, each under the 60 'hand' sets of errors of foot_study.py (heavier
trunk, weak servo, pushes; walks that end in a fall are in it up to the fall). Logged: the largest floor force on each
corner of the sole, on a whole sole, and the largest torque of every joint. MuJoCo's floor contact is soft (10 ms),
so a hard landing on a hard floor is sharper than this: the strength check multiplies these forces.
"""
import json, os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import foot_study as f

FEET = {'I38': dict(foot=dict(inner=44., outer=44., cut='none'), width=125., zmp_in=22.), 'I40': dict(foot=dict(inner=28., outer=80., cut='mid', heel=80., toe=100., ribs_g=39.), width=125., zmp_in=26.)}          # 39 g: the ribs of revision 2


def job(a):
    name, motion = a; c = FEET[name]; path = f.model_file(c['foot']); m, refs = f.plans(path, c, {motion: f.LONG[motion]}); rows = []
    for sc in f.scenarios(60, 'hand', seed=1):
        L = {}; r = f.walk(m, refs[motion], sc, loads=L); rows.append(dict(L, fell=r['fell']))
    path.unlink(missing_ok=True); return name, motion, rows


if __name__ == '__main__':
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(job, [(n, mo) for n in FEET for mo in f.LONG]))
    out = {}
    for name in FEET:
        rows = [r for n, _, rs in res if n == name for r in rs]; names = sorted(rows[0]['corner']); left = [k for k in names if k.startswith('left')]
        # left and right feet mirror each other: corner k of the left foot and corner k of the right foot are the same place on the part
        both = {k: [max(r['corner'][k], r['corner'][k.replace('left', 'right')]) for r in rows] for k in left}
        out[name] = dict(walks=len(rows), fell=float(np.mean([r['fell'] for r in rows])), weight_N=float(np.mean([r['weight'] for r in rows])),
                         corner_xy_mm={k: [round(v, 1) for v in rows[0]['corner_xy'][k]] for k in left},
                         corner_force_N={k: dict(median=round(float(np.median(v)), 1), p95=round(float(np.percentile(v, 95)), 1), max=round(float(np.max(v)), 1)) for k, v in both.items()},
                         sole_force_N=dict(median=round(float(np.median([max(r['sole']) for r in rows])), 1), p95=round(float(np.percentile([max(r['sole']) for r in rows], 95)), 1), max=round(float(max(max(r['sole']) for r in rows)), 1)),
                         torque_Nm={j: dict(median=round(float(np.median([max(r['torque'][i], r['torque'][i + 6]) for r in rows])), 2), max=round(float(max(max(r['torque'][i], r['torque'][i + 6]) for r in rows)), 2)) for i, j in enumerate(f.w.JN)})
        print(name, json.dumps(out[name], indent=1))
    (f.CHK / 'foot_loads.json').write_text(json.dumps(out, indent=1), encoding='utf8')
