"""Parallel parameter sweeps: each case = overrides for Gait / Plant / Feedback (prefixes g., p., f.)."""
import itertools, json, sys
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import thubo_walk as w


def run(case):
    g = {k[2:]: v for k, v in case.items() if k.startswith('g.')}
    p = {k[2:]: v for k, v in case.items() if k.startswith('p.')}
    f = {k[2:]: v for k, v in case.items() if k.startswith('f.')}
    row = dict(case)
    try:
        ref = w.plan(replace(w.Gait(), **g), verbose=False)
    except Exception as e:
        row['error'] = str(e)[:90]; return row
    rep = ref['report']
    row.update(hr_pk=round(max(rep['planned_torque_peak_Nm'][1], rep['planned_torque_peak_Nm'][7]), 2),
               kn_pk=round(max(rep['planned_torque_peak_Nm'][3], rep['planned_torque_peak_Nm'][9]), 2),
               ap_pk=round(max(rep['planned_torque_peak_Nm'][4], rep['planned_torque_peak_Nm'][10]), 2),
               spd=round(max(rep['planned_joint_speed_peak_rad_s']), 1),
               ap_min=round(min(rep['joint_min_deg'][4], rep['joint_min_deg'][10]), 1),
               kn_max=round(max(rep['joint_max_deg'][3], rep['joint_max_deg'][9]), 1),
               hp_min=round(min(rep['joint_min_deg'][2], rep['joint_min_deg'][8]), 1))
    if case.get('plan_only'):
        return row
    r = w.simulate(ref, replace(w.Plant(), **p), replace(w.Feedback(), **f), seed=case.get('seed', 0))
    row.update(ok=r['walk_pass'], fell=r['fell'], adv=round(r['advance_m'], 3), plan=round(r['planned_advance_m'], 3), tilt=round(r['max_tilt_deg'], 1),
               sat=round(r['saturation_fraction_max'], 3), pk=round(max(r['peak_torque_Nm']), 2), rms=round(max(r['rms_torque_Nm']), 2),
               drift=round(r['lateral_drift_m'], 3), selfc=r['self_contact_samples'], lift=round(min(r['sole_height_max_mm']), 1))
    return row


def grid(base, **axes):
    keys = list(axes)
    return [dict(base, **dict(zip(keys, v))) for v in itertools.product(*[axes[k] for k in keys])]


def execute(cases, out=None, procs=10):
    common = {k for k in cases[0] if all(c.get(k) == cases[0][k] for c in cases)} if len(cases) > 1 else set()
    rows = []
    with ProcessPoolExecutor(procs) as pool:
        for r in pool.map(run, cases):
            rows.append(r); print(json.dumps({k: v for k, v in r.items() if k not in common}), flush=True)
    if out:
        with open(out, 'w', encoding='utf8') as fh:
            json.dump(rows, fh, indent=1)
    return rows


if __name__ == '__main__':
    spec = json.loads(open(sys.argv[1], encoding='utf-8-sig').read())
    cases = []
    for block in spec['blocks']:
        cases += grid(block.get('base', {}), **block.get('axes', {}))
    execute(cases, spec.get('out'), spec.get('procs', 10))
