"""Overview sheet of the I40 foot: both soles from above (I38 outline against this one), the part, and what the simulation said."""
import json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, mujoco as mj, numpy as np, cadquery as cq
from matplotlib import font_manager
from matplotlib.patches import Polygon
from build40 import BLOCK, HERE, HIP, INNER, OLD, OUT, OUTER, RIBS, SPACER, TOE, HEEL, X0, X1, prism

font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf'); font_manager.fontManager.addfont('C:/Windows/Fonts/malgunbd.ttf'); plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, MUTE, NEW, OLDC, WARN = '#162F46', '#5B6F82', '#118580', '#9AA9B6', '#AC5E16'


def outline(side):
    """The sole of one foot from above, corners rounded, as (forward, to the left) in mm in the foot's own frame."""
    w = cq.Workplane('XY').add(prism(side, 0, 1)).faces('<Z').val().outerWire(); pts = [[(p.x, p.y) for p in (e.positionAt(t) for t in np.linspace(0, 1, 24 if e.geomType() != 'LINE' else 2))] for e in w.Edges()]
    chain = [pts.pop(0)]
    while pts:          # join the edges end to end
        end = np.array(chain[-1][-1]); k, flip = min(((i, f) for i in range(len(pts)) for f in (0, 1)), key=lambda t: np.linalg.norm(np.array(pts[t[0]][-1 if t[1] else 0]) - end)); seg = pts.pop(k); chain.append(seg[::-1] if flip else seg)
    return np.array([p for seg in chain for p in seg])


fig = plt.figure(figsize=(14.5, 8.8), dpi=120); fig.patch.set_facecolor('white')
fig.text(.03, .945, 'THUBO  /  I40', fontsize=26, weight='bold', color=INK); fig.text(.215, .951, '시뮬레이션으로 고른 보행용 발', fontsize=19, weight='bold', color=INK)
fig.text(.97, .953, f'L6 + R6  /  {X1 - X0:.0f} × {INNER + OUTER:.0f} mm', fontsize=13, color=NEW, ha='right')
ax = fig.add_axes([.02, .06, .50, .85]); ax.set_aspect('equal'); ax.axis('off')          # plan view: the robot's front up, its left on the left of the sheet
for s, yc in (('L', HIP), ('R', -HIP)):
    o = outline(s); ax.add_patch(Polygon(np.c_[-(o[:, 1] + yc), o[:, 0]], closed=True, fc='#DDEFED', ec=NEW, lw=2.2, zorder=3)); out = 1. if s == 'L' else -1.
    ax.add_patch(Polygon([(-(y + yc), x) for x, y in ((-60, -OLD), (100, -OLD), (100, OLD), (-60, OLD))], closed=True, fc='none', ec=OLDC, lw=1.4, ls=(0, (5, 4)), zorder=2))
    ax.plot([-yc, -yc], [X0 - 8, X1 + 8], color=MUTE, lw=.8, ls=(0, (8, 3, 2, 3)), zorder=4); ax.plot(-yc, 0, marker='+', ms=14, mew=1.6, color=INK, zorder=5)
    ax.text(-yc - out * 26, X0 - 12, ('왼발 L6' if s == 'L' else '오른발 R6'), ha='center', va='top', fontsize=13, weight='bold', color=INK)
    ax.add_patch(Polygon([(-(yc + y), x) for x, y in ((-26, -BLOCK), (68, -BLOCK), (68, BLOCK), (-26, BLOCK))], closed=True, fc='none', ec=MUTE, lw=.8, ls=':', zorder=4))
    for a, b, *_ in RIBS:
        ax.plot([-(yc + out * a[1]), -(yc + out * b[1])], [a[0], b[0]], color=NEW, lw=3, alpha=.55, solid_capstyle='butt', zorder=4)
def dim(x0, x1, y, text, color=INK, up=4):
    ax.annotate('', (x0, y), (x1, y), arrowprops=dict(arrowstyle='<->', color=color, lw=1.2)); ax.text((x0 + x1) / 2, y + up, text, ha='center', va='bottom' if up > 0 else 'top', fontsize=12, color=color, weight='bold')
gi = HIP - INNER; dim(-gi, gi, 30, f'{2 * gi:.0f} mm', NEW); dim(-(HIP - OLD), HIP - OLD, -52, '기존 22', OLDC, -5)
dim(-HIP, HIP, X1 + 16, '다리 중심 간격 110 mm', MUTE); dim(-HIP - OUTER, -HIP + INNER, X0 - 32, f'바깥 {OUTER:.0f} + 안쪽 {INNER:.0f} = {INNER + OUTER:.0f} mm', INK, -4)
xr = HIP + OUTER + 10; ax.annotate('', (xr, X0), (xr, X1), arrowprops=dict(arrowstyle='<->', color=INK, lw=1.2)); ax.text(xr + 4, (X0 + X1) / 2, f'뒤꿈치 {-X0:.0f} + 발끝 {X1:.0f} = {X1 - X0:.0f} mm', rotation=90, va='center', fontsize=12, color=INK, weight='bold')
ax.text(0, X0 - 58, '점선: 기존 I38 바닥(160 × 88)  ·  + : 발목 축  ·  위가 로봇의 앞\n가는 점선: 위쪽 구조물(변경 없음)  ·  굵은 선: 보강 리브 %d개' % (len(RIBS) - 1) + '', ha='center', va='top', fontsize=10, color=MUTE, linespacing=1.6)
ax.set_xlim(-HIP - OUTER - 14, HIP + OUTER + 30); ax.set_ylim(X0 - 82, X1 + 32)

xml = f'''<mujoco><asset><mesh name="f" file="{(OUT / 'I40_L6.stl').as_posix()}" scale=".001 .001 .001"/></asset><visual><global offwidth="900" offheight="520"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/><quality shadowsize="4096"/></visual>
<worldbody><light pos=".3 -.3 .6" dir="-.3 .3 -.6" diffuse=".5 .5 .5"/><geom type="plane" size="20 20 .1" rgba=".94 .96 .98 1"/><geom type="mesh" mesh="f" rgba=".07 .52 .50 1"/></worldbody></mujoco>'''
m = mj.MjModel.from_xml_string(xml); d = mj.MjData(m); mj.mj_forward(m, d); r = mj.Renderer(m, 520, 900); cam = mj.MjvCamera(); cam.lookat[:] = (.012, .026, .008); cam.distance = .27; cam.azimuth = 58; cam.elevation = -38; r.update_scene(d, cam)
a3 = fig.add_axes([.54, .50, .43, .41]); a3.imshow(r.render()); a3.axis('off'); a3.set_title('왼발 L6 · 넓은 바깥쪽이 앞, 발끝이 왼쪽', fontsize=11, color=MUTE, loc='left')

chk = HERE.parents[2] / 'CHECKS' / 'I35'; fin = json.loads((chk / 'foot_study_final.json').read_text(encoding='utf8')); ribs = json.loads((chk / 'foot_study_ribs.json').read_text(encoding='utf8')); fea = json.loads((chk / 'foot_fea.json').read_text(encoding='utf8'))
pick = lambda rows, **k: next(r for r in rows if all(r[a] == b for a, b in k.items()))
old, i39, new = pick(fin, inner=44., width=125.), pick(fin, inner=28., outer=48., width=125.), pick(ribs, ribs_g=39., width=125.)          # the outline with the weight of the ribs of revision 2
pc = lambda v: f'{100 * v:.0f} %'
worst = lambda part: max(max(c['plate_and_ribs']['peak_MPa'], c['bracket']['peak_MPa']) for c in fea[f'{part} @ 1.5 mm']['cases'].values())
rows = [('보행 통과율 · 영점을 블록으로 잡은 경우', *[pc(r['jig']['ok']) for r in (old, i39, new)]), ('보행 통과율 · 손으로 잡은 수준의 오차', *[pc(r['hand']['ok']) for r in (old, i39, new)]),
        ('그중 넘어진 비율 (손 영점)', *[pc(r['hand']['fell']) for r in (old, i39, new)]), ('서서 버티는 밀림 · 옆 (N, 0.2 s)', *[f'{r["stand_push_N"]["to_the_side"]:.1f}' for r in (old, i39, new)]),
        ('서서 버티는 밀림 · 앞 / 뒤', *[f'{r["stand_push_N"]["forward"]:.1f} / {r["stand_push_N"]["backward"]:.1f}' for r in (old, i39, new)]), ('서 있을 때 발 사이 (발 간격 125 mm)', '37 mm', '69 mm', f'{125 - 2 * INNER:.0f} mm'),
        ('바닥 면적 (한 발)', '140 cm²', '116 cm²', f'{json.loads((OUT / "I40_report.json").read_text())["L"]["sole_area_mm2"] / 100:.0f} cm²'),
        ('모서리 150 N · 최대 응력 (해석)', f'{worst("L38"):.0f} MPa', '–', f'{worst("L40"):.0f} MPa')]
fig.text(.55, .455, '시뮬레이션 비교 (여섯 동작 × 오차 조건 60가지씩)', fontsize=14, weight='bold', color=INK)
for x, t, c in ((.80, '기존 I38', OLDC), (.875, 'I39', MUTE), (.955, 'I40', NEW)):
    fig.text(x, .415, t, fontsize=12, color=c, weight='bold', ha='right')
for i, (n, a, b, c) in enumerate(rows):
    y = .376 - .0385 * i; fig.add_artist(plt.Line2D([.55, .955], [y + .030, y + .030], color='#D1DCE4', lw=1)); fig.text(.55, y, n, fontsize=11.5, color='#38516A')
    fig.text(.80, y, a, fontsize=12, color=OLDC, ha='right'); fig.text(.875, y, b, fontsize=12, color=MUTE, ha='right'); fig.text(.955, y, c, fontsize=12.5, color=NEW, weight='bold', ha='right')
fig.text(.55, .022, '통과 = 넘어지지 않고, 두 다리가 서로 닿지 않고, 발바닥 외에는 바닥에 닿지 않음.\n오차 조건: 영점 오차, 상체 0.4~1.0 kg 추가, 서보 강성·토크 저하, 유격, 바닥 마찰 0.5~1.0, 보행 중 밀림.\n모두 시뮬레이션 값이고 실물로 걸어 본 것은 아닙니다.', fontsize=9.5, color=MUTE, linespacing=1.5)
fig.savefig(OUT / 'I40_overview.png'); print('saved', [(r['jig']['ok'], r['hand']['ok']) for r in (old, i39, new)])
