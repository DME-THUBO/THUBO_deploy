"""Overview sheet of the I39 foot: both soles from above (old outline against new), and the part itself."""
import io, contextlib
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, mujoco as mj, numpy as np, cadquery as cq
from matplotlib import font_manager
from matplotlib.patches import Polygon
from build39 import HEEL, HERE, HIP, INNER, OLD, OUT, OUTER, RADIUS, SPACER, TOE, X0, X1, Z0, Z1, prism

font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf'); font_manager.fontManager.addfont('C:/Windows/Fonts/malgunbd.ttf'); plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, MUTE, NEW, OLDC, WARN = '#162F46', '#5B6F82', '#118580', '#9AA9B6', '#AC5E16'


def outline(side):
    """The sole of one foot from above, corners rounded, as (forward, to the left) in mm in the foot's own frame."""
    face = cq.Workplane('XY').add(prism(side, 0, 1)).faces('<Z').val(); w = face.outerWire(); pts = []
    for e in w.Edges():
        n = 24 if e.geomType() != 'LINE' else 2; seg = [e.positionAt(t) for t in np.linspace(0, 1, n)]; pts.append([(p.x, p.y) for p in seg])
    chain = [pts.pop(0)]
    while pts:          # join the edges end to end
        end = np.array(chain[-1][-1]); k, flip = min(((i, f) for i in range(len(pts)) for f in (0, 1)), key=lambda t: np.linalg.norm(np.array(pts[t[0]][-1 if t[1] else 0]) - end)); seg = pts.pop(k); chain.append(seg[::-1] if flip else seg)
    return np.array([p for seg in chain for p in seg])


fig = plt.figure(figsize=(14.5, 8.6), dpi=120); fig.patch.set_facecolor('white')
fig.text(.03, .945, 'THUBO  /  I39', fontsize=26, weight='bold', color=INK); fig.text(.215, .951, '발바닥 재설계 · 양발 사이 22 → %d mm' % SPACER, fontsize=19, weight='bold', color=INK)
fig.text(.97, .953, 'L6 + R6  /  160 × %d mm' % (INNER + OUTER), fontsize=13, color=NEW, ha='right')
ax = fig.add_axes([.03, .07, .50, .84]); ax.set_aspect('equal'); ax.axis('off')          # plan view: the robot's front up, its left on the left of the sheet
for s, yc in (('L', HIP), ('R', -HIP)):
    o = outline(s); sx = -(o[:, 1] + yc); sy = o[:, 0]; ax.add_patch(Polygon(np.c_[sx, sy], closed=True, fc='#DDEFED', ec=NEW, lw=2.2, zorder=3))
    old = np.array([(-(y + yc), x) for x, y in ((X0, -OLD), (X1, -OLD), (X1, OLD), (X0, OLD))]); ax.add_patch(Polygon(old, closed=True, fc='none', ec=OLDC, lw=1.4, ls=(0, (5, 4)), zorder=2))
    ax.plot([-yc, -yc], [X0 - 8, X1 + 8], color=MUTE, lw=.8, ls=(0, (8, 3, 2, 3)), zorder=4); ax.plot(-yc, 0, marker='+', ms=14, mew=1.6, color=INK, zorder=5)
    ax.text(-yc, X0 - 15, ('왼발 L6' if s == 'L' else '오른발 R6'), ha='center', va='top', fontsize=13, weight='bold', color=INK)
    ax.add_patch(Polygon([(-(yc + y), x) for x, y in ((-26, -22), (68, -22), (68, 22), (-26, 22))], closed=True, fc='none', ec=MUTE, lw=.8, ls=':', zorder=4))
def dim(x0, x1, y, text, color=INK, up=4):
    ax.annotate('', (x0, y), (x1, y), arrowprops=dict(arrowstyle='<->', color=color, lw=1.2)); ax.text((x0 + x1) / 2, y + up, text, ha='center', va='bottom', fontsize=12, color=color, weight='bold')
gi = HIP - INNER; dim(-gi, gi, 28, f'{2 * gi:.0f} mm', NEW); dim(-(HIP - OLD), HIP - OLD, -42, '기존 22 mm', OLDC, -13)
dim(-HIP, HIP, X1 + 18, '다리 중심 간격 110 mm', MUTE); dim(-HIP - OUTER, -HIP + INNER, X0 - 34, f'바깥 {OUTER:.0f} + 안쪽 {INNER:.0f} = {INNER + OUTER:.0f} mm', INK, -13)
ax.annotate('', (HIP + OLD + 12, X0), (HIP + OLD + 12, X1), arrowprops=dict(arrowstyle='<->', color=INK, lw=1.2)); ax.text(HIP + OLD + 16, (X0 + X1) / 2, '160 mm', rotation=90, va='center', fontsize=12, color=INK, weight='bold')
ax.annotate(f'안쪽 앞 모서리\n{TOE[0]:.0f} × {TOE[1]:.0f} mm 절단', (-(HIP - INNER + TOE[1] / 2), X1 - TOE[0] / 2), (-8, X1 + 2), fontsize=10.5, color=WARN, ha='center', arrowprops=dict(arrowstyle='-', color=WARN, lw=1))
ax.text(0, X0 - 62, '점선: 기존 I38 바닥(160 × 88)   ·   + : 발목 축   ·   가는 점선: 위쪽 구조물(변경 없음)   ·   위가 로봇의 앞', ha='center', fontsize=10, color=MUTE)
ax.set_xlim(-HIP - OLD - 22, HIP + OLD + 30); ax.set_ylim(X0 - 70, X1 + 34)

xml = f'''<mujoco><asset><mesh name="f" file="{(OUT / 'I39_L6.stl').as_posix()}" scale=".001 .001 .001"/></asset><visual><global offwidth="900" offheight="560"/><headlight ambient=".45 .45 .45" diffuse=".75 .75 .75"/><quality shadowsize="4096"/></visual>
<worldbody><light pos=".3 -.3 .6" dir="-.3 .3 -.6" diffuse=".5 .5 .5"/><geom type="plane" size="20 20 .1" rgba=".94 .96 .98 1"/><geom type="mesh" mesh="f" rgba=".07 .52 .50 1"/></worldbody></mujoco>'''
m = mj.MjModel.from_xml_string(xml); d = mj.MjData(m); mj.mj_forward(m, d); r = mj.Renderer(m, 560, 900); cam = mj.MjvCamera(); cam.lookat[:] = (.02, .008, .015); cam.distance = .27; cam.azimuth = 125; cam.elevation = -48; r.update_scene(d, cam)
a3 = fig.add_axes([.55, .47, .42, .44]); a3.imshow(r.render()); a3.axis('off'); a3.set_title('왼발 L6 · 발끝이 오른쪽 아래, 잘라낸 안쪽 가장자리가 앞', fontsize=11, color=MUTE, loc='left')
rows = [('양발 사이 (다리 곧게)', '22', f'{SPACER:.0f}'), ('고관절 좌우 각 2° 안쪽', '-2', '30'), ('고관절 좌우 각 3° 안쪽', '-15', '17'), ('양발 10° 안쪽으로 돌아감', '-11', '35'), ('2° 안쪽 + 10° 돌아감', '-35', '12'), ('바닥 면적 (한 발)', '140 cm²', '116 cm²')]
fig.text(.56, .405, '양발 바닥 사이 간격 (mm, 음수 = 겹침)', fontsize=14, weight='bold', color=INK); fig.text(.80, .36, '기존', fontsize=12, color=OLDC, weight='bold', ha='right'); fig.text(.90, .36, 'I39', fontsize=12, color=NEW, weight='bold', ha='right')
for i, (n, a, b) in enumerate(rows):
    y = .315 - .043 * i; fig.add_artist(plt.Line2D([.56, .955], [y + .034, y + .034], color='#D1DCE4', lw=1)); fig.text(.56, y, n, fontsize=12, color='#38516A'); fig.text(.80, y, a, fontsize=12, color=WARN if a.startswith('-') else MUTE, ha='right'); fig.text(.90, y, b, fontsize=12, color=NEW, weight='bold', ha='right')
fig.text(.56, .028, '모터 연결부·세로벽·보강대·4개 볼트 자리·축에서 바닥까지 57 mm는 I38 그대로입니다.\n간격은 모델의 다리 기구학으로 계산한 값이고 실물 검증 전입니다.', fontsize=9.5, color=MUTE, linespacing=1.5)
fig.savefig(OUT / 'I39_overview.png'); print('saved')
