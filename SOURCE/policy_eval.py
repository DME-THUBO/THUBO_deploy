"""Does a learned policy walk the robot as it really is?  Plain MuJoCo, no training simulator, no torch:

  python SOURCE/policy_eval.py POLICY/<name>.npz [--vx 0.15 0.3] [--seconds 6] [--quick]
  python SOURCE/policy_eval.py POLICY/<name>.npz --tune-stop      find the gait phase at which the walk should fade out, and store it in the file

The policy runs through the robot's own sequence (HARDWARE/rl_policy.Walk: stand pose -> policy pose -> walk -> stand)
on the screen simulator of logikTHubo (project model of the I35, servo surrogate fitted to the robot's logs: stiffness
60 N m/rad, torque falling with speed, 20 ms command latency, 4096-count goals; rotor inertia and gear friction as in
the training model), with what the real robot carries on
its trunk: 0.5-1.0 kg more than the model (3.3-3.8 kg against 2.8 kg), centre of mass up to 80 mm higher and 30 mm to
the front or back. Every case must end standing; the table says how far it got, how much it leaned and how close the
soles came (plan view, 160 x 88 mm boxes, negative = one foot over the other), how far a joint target jumps in one
20 ms step (95th percentile and mean), the trunk's roll/pitch rate (rad/s rms) and the battery current the servo model
fitted to the robot's log gives (A, mean). The rotor inertia at the joints is 0.005 kg m2 (logikTHubo.POLICY_ARMATURE)
unless a case says otherwise: with the 0.04 of the first training the simulation hid the shaking the robot showed.
The speed column is what the robot really walked while the command was on, the turn column how far it turned while
stopping. Exit code 0 only when no case falls, the soles stay GAP apart, the trunk rate and mean target change stay
below SHAKE and JUMP, the stop turns the robot less than TURN, no joint moves faster than RATE and the robot walks no
more than FAST above the commanded speed. (Second walk on the robot, 2026-12-15 evening: policy 22750 passed everything
else, ran the joints at 6 rad/s and walked 0.12 m/s for a command of 0.05; the steps crossed and a hip part broke.)
Shaking: the part of the joint targets and of the trunk's rate above 3 Hz must stay below RIPPLE and BUZZ.
Zero-error cases: the joints stand `off` away from where the robot believes them (zero setting by eye is good to a few
degrees): both legs 2 deg inward or outward at the hip, and all twelve joints up to 2 deg off at random.
Without --vx the speeds are the ends and the middle of the range the policy was trained for.

Stopping: the walk ends with one gait cycle in which the policy's steps shrink (rl_policy.Walk). Begun at the wrong
phase the last two steps are unequal and the robot turns up to 20 deg on the spot; --tune-stop tries the phases 0-0.95,
several speeds and stop moments, and writes the phase with the smallest worst turn into the policy file (`fade_phase`).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

FINAL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FINAL), str(FINAL / 'HARDWARE'), str(FINAL / 'SOURCE')]
import mujoco as mj
import logikTHubo as L
import rl_policy

KT, RM, KE, VOLT = 2.08, 5.09, 1.01, 11.1                    # servo current model fitted to the robot's walk log (SOURCE/power_fit.py): N m/A, ohm, V s/rad, pack voltage
GAP, TURN = 3., 8.                                           # mm between the soles at least; deg the robot may turn while it stops
SHAKE, JUMP = 1.5, 4.                                        # limits of this check: trunk roll/pitch rate (rad/s rms) and mean target change per 20 ms (deg); the robot stops a walk at 2.0 and 8
RIPPLE, BUZZ = .4, .2                                        # shaking: part of a joint target above 3 Hz (deg rms, worst joint) and of the trunk's rate above 3 Hz (rad/s rms, worst axis);
                                                             # the dithering policies of the slow stage had 1.0-1.4 and 0.5-0.8
RATE, FAST = 3., .04                                         # rad/s a joint may reach (the servo's top is 7); m/s the robot may walk faster than commanded
HALF = (.08, .044)                                           # sole box half extents (m), as in the training repository's sole_gap


def above(x, dt, lo=3.):
    """rms of the part of each column of x above lo Hz."""
    x = np.asarray(x, float)
    if len(x) < 32:
        return np.zeros(x.shape[1])
    X = np.fft.rfft(x - x.mean(0), axis=0); X[np.fft.rfftfreq(len(x), dt) < lo] = 0; return np.sqrt((np.fft.irfft(X, len(x), axis=0) ** 2).mean(0))


def sole_gap(m, d, feet):
    pos = [d.xpos[b][:2] + d.xmat[b].reshape(3, 3)[:2, :2] @ off for b, off in feet]; yaw = [np.arctan2(d.xmat[b][3], d.xmat[b][0]) for b, _ in feet]
    along = [np.array([np.cos(y), np.sin(y)]) for y in yaw]; across = [np.array([-np.sin(y), np.cos(y)]) for y in yaw]; best = -np.inf
    for ax in along + across:
        reach = sum(HALF[0] * abs(along[k] @ ax) + HALF[1] * abs(across[k] @ ax) for k in range(2)); best = max(best, abs((pos[1] - pos[0]) @ ax) - reach)
    return float(best)


def soles(m):
    """(body id, sole centre in the body frame, plan view) of both feet: the largest box of each ankle-roll body."""
    out = []
    for side in ('left', 'right'):
        b = m.body(f'{side}_ankle_roll').id; g = max((i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX), key=lambda i: m.geom_size[i][0] * m.geom_size[i][1])
        out.append((b, m.geom_pos[g][:2].copy()))
    return out


def run(pol, motions, vx, seconds, dm=0., dx=0., dz=0., cap=None, delay=.02, friction=.8, kp=None, vy=0., wz=0., tweak=None, arm=None, off=None):
    V = L.VARIANTS['I35']; sim = L.LiveSim(motions, model=V['model'], kp=kp or V['kp'], kd=V['kd']); m, d = sim.m, sim.d; sim.p.delay = delay
    pel = sim.pel; m0 = m.body_mass[pel]; m.body_inertia[pel] *= (m0 + dm) / m0; m.body_mass[pel] = m0 + dm; m.body_ipos[pel] += [dx, 0., dz]; m.geom_friction[:, 0] = friction
    if off is not None:                                      # zero error: the joint goes to target + off, the robot reads it back without it
        off = np.asarray(off, float); adv0, sense0 = sim.advance, sim.sense; sim.advance = lambda cmd: adv0(np.asarray(cmd) + off); sim.sense = lambda: (lambda q, *rest: (q - off, *rest))(*sense0())
    sim.reset(); feet = soles(m)
    for _ in range(100):
        sim.step()                                           # 1 s on the stand pose with the load on
    x0 = d.qpos[:2].copy(); yaw0 = sim.sense()[3]
    if cap:
        tweak0, tweak = tweak, lambda s: (setattr(s.p, 'cap', cap), tweak0 and tweak0(s))
    sim.start_policy(pol, (vx, vy, wz), seconds); tweak and tweak(sim); tilt = 0.; gap = np.inf; k = 0; rate = 0.; T = []; Q = []; G = []; amp = []; walk = sim.walk; way = []; yaw_end = None
    if arm is not None:
        m.dof_armature[6:] = arm
    while sim.walk is not None and k < int((seconds + 12) * 100):
        ph = sim.walk.phase; c = sim.step(); k += 1; tilt = max(tilt, sim.tilt)
        if ph == 'walk' and walk.stop_at is None:
            way.append((walk.time, (d.qpos[:2] - x0) @ [np.cos(yaw0), np.sin(yaw0)])); yaw_end = sim.sense()[3]
        if ph == 'walk':
            T.append(c.copy()); Q.append(d.qpos[7:].copy()); G.append(d.qvel[3:6].copy()); i = np.abs(sim.u) / KT; amp.append(float((i * np.minimum((i * RM + KE * np.abs(d.qvel[6:])) / VOLT, 1.)).sum()))
        pass; gap = min(gap, sole_gap(m, d, feet)); rate = max(rate, float(np.abs(d.qvel[6:]).max()))
    for _ in range(50):
        sim.step()
    back = float(np.abs(d.qpos[7:] - (0. if off is None else off) - sim.stand_q[7:]).max()); T, Q = np.array(T), np.array(Q)
    jump = float(np.rad2deg(np.percentile(np.abs(np.diff(T[::2], axis=0)), 95))) if len(T) > 8 else 0.      # how far a joint target moves in one 20 ms policy step (95th percentile)
    buzz = float(np.sqrt((np.diff(Q, 2, axis=0) ** 2).mean()) / 1e-4) if len(Q) > 8 else 0.                    # joint acceleration (rad/s2 rms): the legs buzz when it is high
    rec = np.array(walk.rec); gyro = rec[:, 25:27] if len(rec) else np.zeros((1, 2)); shake = float(np.sqrt((gyro ** 2).mean())); jmean = float(np.rad2deg(np.abs(np.diff(rec[:, 48:], axis=0)).mean())) if len(rec) > 2 else 0.
    way = np.array(way[len(way) // 5:]) if len(way) > 10 else np.zeros((2, 2)); speed = float((way[-1, 1] - way[0, 1]) / max(way[-1, 0] - way[0, 0], 1e-9))
    turn = 0. if yaw_end is None else float(np.rad2deg((sim.sense()[3] - yaw_end + np.pi) % (2 * np.pi) - np.pi))
    ripple = float(np.rad2deg(above(rec[:, 48:], walk.pol.dt).max())) if len(rec) else 0.; hum = float(above(G, .01).max()) if G else 0.
    return dict(ripple=ripple, hum=hum, speed=speed, turn=turn, shake=shake, jmean=jmean, amp=float(np.mean(amp)) if amp else 0., fell=bool(sim.fallen), adv=float(d.qpos[0] - x0[0]), side=float(d.qpos[1] - x0[1]), yaw=float(np.rad2deg(sim.sense()[3] - yaw0)), tilt=tilt, gap=1000 * gap, rate=rate, back=float(np.rad2deg(back)), jump=jump, buzz=buzz, mass=float(m.body_mass.sum()), t=k / 100)


def zero_error(kind, deg=2.):
    """Joint offsets (rad): both hips rolled `deg` inward ('in') or outward ('out'), or all joints up to `deg` off (seed)."""
    o = np.zeros(12)
    if kind in ('in', 'out'):
        o[[L.w.HR, 6 + L.w.HR]] = np.deg2rad(deg) * np.array([1., -1.]) * (-1 if kind == 'in' else 1)   # left hip roll + and right hip roll - move the feet apart
    else:
        o = np.random.default_rng(kind).uniform(-np.deg2rad(deg), np.deg2rad(deg), 12)
    return o


def speeds(pol):
    """Forward speeds worth testing: the ends and the middle of the range the policy was trained for."""
    lo, hi = pol.meta.get('forward_vx') or (.05, .25)
    return [round(lo, 3), round(.5 * (lo + hi), 3), round(hi, 3)]


def cases(quick):
    c = [('하중 0.75 kg, 가운데', dict(dm=.75, dz=.04))]
    if not quick:
        c += [('하중 0.5 kg', dict(dm=.5, dz=.03)), ('하중 1.0 kg, 높이', dict(dm=1., dz=.08)), ('하중 0.75 kg, 앞 3 cm', dict(dm=.75, dx=.03, dz=.04)), ('하중 0.75 kg, 뒤 3 cm', dict(dm=.75, dx=-.03, dz=.04)),
              ('하중 0.75 kg, 토크 2.9 N·m', dict(dm=.75, dz=.04, cap=2.9)), ('하중 1.0 kg, 토크 2.9 N·m', dict(dm=1., dz=.06, cap=2.9)), ('하중 0.75 kg, 토크 4.5 N·m', dict(dm=.75, dz=.04, cap=4.5)), ('하중 0.75 kg, 미끄러운 바닥', dict(dm=.75, dz=.04, friction=.5)), ('하중 0.75 kg, 지연 30 ms', dict(dm=.75, dz=.04, delay=.03)),
              ('하중 0.75 kg, 무른 서보', dict(dm=.75, dz=.04, kp=42.)), ('하중 없음 (모델 그대로)', dict()),
              ('하중 0.75 kg, 영점 2° 안쪽', dict(dm=.75, dz=.04, off=zero_error('in'))), ('하중 0.75 kg, 영점 2° 바깥', dict(dm=.75, dz=.04, off=zero_error('out'))),
              ('하중 0.75 kg, 영점 무작위 2° ①', dict(dm=.75, dz=.04, off=zero_error(1))), ('하중 0.75 kg, 영점 무작위 2° ②', dict(dm=.75, dz=.04, off=zero_error(2))),
              ('하중 0.75 kg, 서보 관성 0.002', dict(dm=.75, dz=.04, arm=.002)), ('하중 0.75 kg, 서보 관성 0.012', dict(dm=.75, dz=.04, arm=.012)), ('하중 0.75 kg, 서보 관성 0.024', dict(dm=.75, dz=.04, arm=.024))]
    return c


def tune_stop(path, pol, motions):
    """Try the fade phases, print the stop turns, store the best in the policy file."""
    best = None; vxs = speeds(pol); T = pol.period; print('위상   멈출 때 돈 각도 (속도 ' + ' / '.join('%.2f' % v for v in vxs) + ' m/s x 멈춘 시각 4가지)                최대   발간격')
    for ph in [None] + [k / 20 for k in range(20)]:
        pol.meta.pop('fade_phase', None)
        if ph is not None:
            pol.meta['fade_phase'] = ph
        out = [run(pol, motions, vx, sec, dm=.75, dz=.04) for vx in vxs for sec in (4 * T, 4.3 * T, 4.6 * T, 4.85 * T)]; worst = max(abs(o['turn']) for o in out); bad = any(o['fell'] or o['gap'] <= GAP for o in out)
        print(f'{"없음" if ph is None else "%.2f" % ph:5s}' + ' '.join('%+5.1f' % o['turn'] for o in out) + f'  {worst:5.1f}°  {min(o["gap"] for o in out):4.0f}mm' + ('  넘어짐/발바닥' if bad else ''))
        if ph is not None and not bad and (best is None or worst < best[0]):
            best = (worst, ph)
    if best is None:
        print('쓸 수 있는 위상이 없습니다.'); return 1
    z = np.load(path, allow_pickle=False); meta = json.loads(str(z['meta'])); meta['fade_phase'] = best[1]; data = {k: z[k] for k in z.files if k != 'meta'}; z.close()
    np.savez_compressed(path, meta=json.dumps(meta, ensure_ascii=False), **data); print(f'fade_phase = {best[1]:.2f} (멈출 때 최대 {best[0]:.1f}°) 를 {Path(path).name} 에 적었습니다.'); return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument('policy'); ap.add_argument('--vx', type=float, nargs='+'); ap.add_argument('--seconds', type=float)
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--json'); ap.add_argument('--tune-stop', action='store_true'); a = ap.parse_args()
    pol = rl_policy.Policy.load(a.policy); motions = L.load_motions(125, 'I35'); rows = []; bad = 0
    a.vx = a.vx or speeds(pol); a.seconds = a.seconds or max(6., 5 * pol.period)
    if a.tune_stop:
        return tune_stop(a.policy, pol, motions)
    print(f'{Path(a.policy).name}: {pol.meta.get("servo")} 서보 학습, {pol.meta.get("iteration")}회'); print(f'{"조건":<26}{"명령":>6}{"속도":>6}{"전진":>8}{"옆":>8}{"방향":>7}{"멈춤":>6}{"기울기":>7}{"발간격":>8}{"관절속도":>8}{"목표변화":>8}{"평균":>5}{"몸통":>6}{"목표떨림":>6}{"몸통떨림":>6}{"전류":>6}  결과')
    for name, kw in cases(a.quick):
        for vx in a.vx:
            r = run(pol, motions, vx, a.seconds, **kw); ok = not r['fell'] and r['gap'] > GAP and r['back'] < 3 and r['shake'] < SHAKE and r['jmean'] < JUMP and abs(r['turn']) < TURN and r['rate'] < RATE and r['speed'] < vx + FAST and r['ripple'] < RIPPLE and r['hum'] < BUZZ; bad += not ok; rows.append(dict(case=name, vx=vx, ok=ok, **r))
            print(f'{name:<26}{vx:>6.2f}{r["speed"]:>6.2f}{r["adv"]:>7.2f}m{r["side"]:>+7.2f}m{r["yaw"]:>+6.0f}°{r["turn"]:>+5.0f}°{r["tilt"]:>6.1f}°{r["gap"]:>6.0f}mm{r["rate"]:>7.1f}{r["jump"]:>7.0f}°{r["jmean"]:>4.1f}°{r["shake"]:>6.2f}{r["ripple"]:>6.2f}°{r["hum"]:>5.2f}{r["amp"]:>5.1f}A  ' + ('넘어짐 %.1f초' % r['t'] if r['fell'] else '발바닥 겹침' if r['gap'] <= 0 else '발바닥 가까움' if r['gap'] <= GAP else '멈추며 돌아섬' if abs(r['turn']) >= TURN else '몸통 떨림' if r['shake'] >= SHAKE else '목표 요동' if r['jmean'] >= JUMP else '관절이 빠름' if r['rate'] >= RATE else '떨림' if r['ripple'] >= RIPPLE or r['hum'] >= BUZZ else '명령보다 빠름' if r['speed'] >= vx + FAST else '기립 복귀 못함' if not ok else '걸음'))
    print(f'{len(rows) - bad} / {len(rows)} 통과')
    if a.json:
        Path(a.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf8')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
