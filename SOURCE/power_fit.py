"""Current and voltage of the real robot during a policy walk: peaks, plots (matplotlib) and the fitted envelopes that the
training rewards use (THUBO_rl_mjlab, src/tasks/velocity/config.py: supply_current, joint_speed_limit).

  python SOURCE/power_fit.py <run_*.csv> <policy_*.npz> [--policy POLICY/<name>.npz] [--out PREVIEW/power_fit.png] [--json CHECKS/I35/power_fit.json]

run_*.csv is the telemetry of robot_core (one servo per 10 ms: load = PWM duty, current, voltage), policy_*.npz the 50 Hz
record of the same walk (joint speeds); both are written to LOGS/ on the Orange Pi. What is fitted:

  servo     I = (|duty| V - ke |w|) / Rm            motor current from duty, supply voltage and joint speed
  supply    V = V_rest - R I_battery                I_battery = sum over the servos of duty * I (what the pack delivers)
  envelope  95th percentile of the servo current in bins of joint speed; lowest servo voltage against battery current
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

FINAL = Path(__file__).resolve().parents[1]


def load(run, rec, policy):
    rows = list(csv.DictReader(open(run, encoding='utf8'))); walk = [r for r in rows if r['phase'] == 'policy_walk']
    if not walk:
        raise SystemExit('이 기록에는 강화학습 보행(policy_walk) 구간이 없습니다.')
    z = np.load(rec); meta = json.loads(str(np.load(policy)['meta'])); names = meta['joints']; t0 = float(walk[0]['time_s'])
    f = lambda rr, k: np.array([float(r[k]) for r in rr])
    T = f(walk, 'time_s') - t0; J = np.array([names.index(r['joint']) for r in walk]); dq = z['obs'][:, 12:24]
    rest = [r for r in rows if r['phase'] in ('policy_in', 'policy_out')]
    return dict(names=names, T=T, J=J, I=f(walk, 'current_mA') / 1000, duty=np.abs(f(walk, 'load')), V=f(walk, 'volt'), W=np.abs([np.interp(T[k], z['t'], dq[:, J[k]]) for k in range(len(T))]),
                v_rest=float(np.median(f(rest, 'volt'))) if rest else float('nan'), i_rest=float(np.mean(f(rest, 'current_mA')) / 1000) if rest else 0.)


def fit(d):
    I, duty, V, W, T, J = (d[k] for k in ('I', 'duty', 'V', 'W', 'T', 'J'))
    x = np.linalg.lstsq(np.c_[duty * V, -W], I, rcond=None)[0]; pred = np.c_[duty * V, -W] @ x; r2 = 1 - ((I - pred) ** 2).sum() / ((I - I.mean()) ** 2).sum()
    g = np.arange(.2, T.max() - .2, .02); per = lambda y: np.array([np.interp(g, T[J == j], y[J == j]) for j in range(12)])      # every servo is read once in 120 ms: interpolate to one time base
    Ij, Vj, Dj = per(I), per(V), per(duty); i_sum = Ij.sum(0); i_bat = (Ij * Dj).sum(0); v_avg = Vj.mean(0); v_low = Vj.min(0)
    r_src = float(((d['v_rest'] - v_avg) * i_bat).sum() / (i_bat ** 2).sum()); r_low = float(((d['v_rest'] - v_low) * i_bat).sum() / (i_bat ** 2).sum())
    edges = np.arange(0, 7.5, 1.); env = [(float(a + .5), float(np.percentile(I[(W >= a) & (W < a + 1)], 95))) for a in edges[:-1] if ((W >= a) & (W < a + 1)).sum() >= 8]
    return dict(rm=float(1 / x[0]), ke=float(x[1] / x[0]), r2=float(r2), v_rest=d['v_rest'], r_source=r_src, r_source_low=r_low, speed_envelope=env,
                peaks=dict(servo_current_A=float(I.max()), servo_current_joint=d['names'][int(J[I.argmax()])], sum_current_A=float(i_sum.max()), battery_current_A=float(i_bat.max()),
                           battery_current_mean_A=float(i_bat.mean()), sum_current_mean_A=float(i_sum.mean()), volt_min=float(V.min()), volt_min_joint=d['names'][int(J[V.argmin()])], volt_mean=float(V.mean()),
                           duty_full_share=float((duty > .98).mean()), speed_max=float(W.max())),
                series=dict(g=g, i_sum=i_sum, i_bat=i_bat, v_avg=v_avg, v_low=v_low))


def plot(d, r, out, title):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
    s, p = r['series'], r['peaks']; fig, ax = plt.subplots(2, 2, figsize=(14, 9)); fig.suptitle(title, fontsize=13)
    a = ax[0, 0]; a.plot(d['T'], d['V'], '.', ms=3, color='#9aa7b8', label='서보별 전압 (10 ms마다 한 개)'); a.plot(s['g'], s['v_avg'], color='#1f5fbf', lw=1.6, label='12개 평균'); a.plot(s['g'], s['v_low'], color='#c0392b', lw=1., label='가장 낮은 서보')
    a.axhline(d['v_rest'], color='k', ls=':', lw=1); a.text(.02, d['v_rest'] + .08, f'쉬는 전압 {d["v_rest"]:.1f} V', fontsize=9); k = int(d['V'].argmin())
    a.annotate(f'최저 {p["volt_min"]:.1f} V\n({p["volt_min_joint"]})', (d['T'][k], d['V'][k]), (d['T'][k] + .3, d['V'][k] - .1), arrowprops=dict(arrowstyle='->'), fontsize=9)
    a.set(xlabel='보행 시간 (s)', ylabel='전압 (V)', title='전압'); a.legend(fontsize=8, loc='upper right'); a.grid(alpha=.3)
    a = ax[0, 1]; a.plot(s['g'], s['i_sum'], color='#e67e22', lw=1.2, label='서보 전류 합'); a.plot(s['g'], s['i_bat'], color='#8e44ad', lw=1.6, label='배터리 전류 (듀티 × 전류의 합)'); a.plot(d['T'], d['I'], '.', ms=3, color='#9aa7b8', label='서보 하나의 전류')
    k = int(s['i_sum'].argmax()); a.annotate(f'합 최대 {p["sum_current_A"]:.1f} A', (s['g'][k], s['i_sum'][k]), (s['g'][k] + .2, s['i_sum'][k] + .3), arrowprops=dict(arrowstyle='->'), fontsize=9)
    k = int(d['I'].argmax()); a.annotate(f'서보 최대 {p["servo_current_A"]:.2f} A\n({p["servo_current_joint"]})', (d['T'][k], d['I'][k]), (d['T'][k] + .3, d['I'][k] + .9), arrowprops=dict(arrowstyle='->'), fontsize=9)
    a.set(xlabel='보행 시간 (s)', ylabel='전류 (A)', title='전류'); a.legend(fontsize=8, loc='upper right'); a.grid(alpha=.3)
    a = ax[1, 0]; sc = a.scatter(d['W'], d['I'], c=d['duty'], s=10, cmap='viridis', vmin=0, vmax=1); fig.colorbar(sc, ax=a, label='듀티 (부하 값)'); w = np.linspace(0, 7, 50)
    for v, c in ((d['V'].mean(), '#c0392b'), (12., '#1f5fbf')):
        a.plot(w, np.clip((v - r['ke'] * w) / r['rm'], 0, None), color=c, lw=1.4, label=f'맞춘 모델, 듀티 100 %, {v:.1f} V')
    if r['speed_envelope']:
        e = np.array(r['speed_envelope']); a.plot(e[:, 0], e[:, 1], 'k--o', ms=4, lw=1.2, label='포락선 (속도 구간별 95 %)')
    a.set(xlabel='관절 속도 (rad/s)', ylabel='서보 전류 (A)', title=f'전류–속도: I = (듀티·V − {r["ke"]:.2f}·ω) / {r["rm"]:.1f} Ω   (R² {r["r2"]:.2f})'); a.legend(fontsize=8); a.grid(alpha=.3)
    a = ax[1, 1]; a.scatter(s['i_bat'], s['v_avg'], s=8, color='#1f5fbf', label='12개 평균 전압'); a.scatter(s['i_bat'], s['v_low'], s=8, color='#c0392b', alpha=.6, label='가장 낮은 서보 전압'); a.scatter([d['i_rest']], [d['v_rest']], color='k', marker='*', s=120, zorder=5, label='서 있을 때')
    i = np.linspace(0, max(s['i_bat'].max() * 1.1, 1), 20); a.plot(i, d['v_rest'] - r['r_source'] * i, color='#1f5fbf', lw=1.4, label=f'평균: V = {d["v_rest"]:.1f} − {r["r_source"]:.2f}·I'); a.plot(i, d['v_rest'] - r['r_source_low'] * i, color='#c0392b', ls='--', lw=1.4, label=f'아래 포락선: V = {d["v_rest"]:.1f} − {r["r_source_low"]:.2f}·I')
    a.axhline(9., color='gray', ls=':'); a.text(.05, 9.05, '보행 중단 기준 9 V', fontsize=8, color='gray'); a.set(xlabel='배터리 전류 (A)', ylabel='전압 (V)', title='전압–전류 (전원 특성)', ylim=(min(5.5, d['V'].min() - .3), d['v_rest'] + .6)); a.legend(fontsize=8); a.grid(alpha=.3)
    fig.tight_layout(); Path(out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument('run'); ap.add_argument('record'); ap.add_argument('--policy'); ap.add_argument('--out'); ap.add_argument('--json'); a = ap.parse_args()
    policy = Path(a.policy) if a.policy else max((FINAL / 'POLICY').glob('*.npz'), key=lambda p: p.stat().st_mtime); d = load(a.run, a.record, policy); r = fit(d); p = r['peaks']
    out = Path(a.out) if a.out else FINAL / 'PREVIEW' / f'power_fit_{Path(a.run).stem}.png'; plot(d, r, out, f'실기 강화학습 보행의 전류·전압 — {Path(a.run).name}')
    print(f'전압: 쉬는 값 {r["v_rest"]:.1f} V → 보행 중 평균 {p["volt_mean"]:.1f} V, 최저 {p["volt_min"]:.1f} V ({p["volt_min_joint"]})')
    print(f'전류: 서보 하나 최대 {p["servo_current_A"]:.2f} A ({p["servo_current_joint"]}), 12개 합 평균 {p["sum_current_mean_A"]:.1f} A · 최대 {p["sum_current_A"]:.1f} A, 배터리 쪽 평균 {p["battery_current_mean_A"]:.1f} A · 최대 {p["battery_current_A"]:.1f} A')
    print(f'듀티 100 % 비율 {100 * p["duty_full_share"]:.0f} %, 관절 속도 최대 {p["speed_max"]:.1f} rad/s')
    print(f'서보 모델: I = (듀티·V − {r["ke"]:.2f}·ω) / {r["rm"]:.2f} Ω  (R² {r["r2"]:.2f})')
    print(f'전원: V = {r["v_rest"]:.1f} − {r["r_source"]:.2f}·I (평균), 아래 포락선 {r["r_source_low"]:.2f} Ω')
    print('속도 구간별 전류 포락선 (rad/s, A):', ', '.join(f'{w:.1f}: {i:.2f}' for w, i in r['speed_envelope'])); print('그림:', out)
    if a.json:
        Path(a.json).write_text(json.dumps({k: v for k, v in r.items() if k != 'series'} | dict(run=Path(a.run).name), ensure_ascii=False, indent=1), encoding='utf8'); print('맞춤 결과:', a.json)


if __name__ == '__main__':
    main()
