"""Assemble THUBO I30 (I30 pelvis + I26 legs + tray + nameplate + 12 motors) and
derive the MuJoCo model with CAD-based mass properties.

Run:  python SOURCE/build_i30.py [--no-step] [--no-interference]
Lengths in the CAD are mm; the MuJoCo model is SI.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import cadquery as cq
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp

FINAL = Path(__file__).resolve().parents[1]
ROOT = FINAL.parent
SRC_ASM = ROOT / 'THUBO_I30_monocoque_pelvis_A1' / 'THUBO_I30_printed_assembly.step'
SRC_MOTOR = ROOT / '칭화휴보 레인보우' / 'REFERENCES' / 'Motor_Normalized_Before_I24_5mm_Offset.step'
SRC_BOARD = ROOT / '칭화휴보 레인보우' / 'REFERENCES' / 'OrangePi5_OFFICIAL_REFERENCE.stp'
SLICER = ROOT / 'CHECKS' / 'A1.json'

JOINTS = ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']
# Joint centres of the left leg in assembly coordinates (mm): +X front, +Y left, +Z up.
LEFT = np.array([[-50, 55, 494], [0, 39, 451], [0, 71, 376], [0, 71, 276], [0, 71, 176], [0, 71, 101]], float)
AXES = ['0 0 1', '1 0 0', '0 1 0', '0 1 0', '0 1 0', '1 0 0']
# Model limits (deg). Yaw / hip roll / ankle roll keep the I24 CAD sample range; pitch joints use the
# single-joint interference sweep of check_range.py minus >= 15 deg for cables. Not certified hardware limits.
RANGE_DEG = [(-15, 15), (-30, 30), (-60, 45), (0, 100), (-60, 60), (-30, 30)]
BASE = np.array([0, 0, 451.])          # pelvis body origin = hip roll axis height
FOOT_BOTTOM = 44.0                     # printed sole plane (mm)
SOLE_T = 2.0                           # rubber sole thickness (mm)
MOTOR_MASS = 0.0745                    # FEETECH STS3250 data sheet
HORN_HW_MASS = 0.0075                  # metal horn + screws lumped with each motor (estimate)
PLA_EFFECTIVE = 1.075e-6               # kg/mm^3 from slicer body mass / CAD volume (6 walls, 45 % gyroid)
SOLE_MASS = 160 * 88 * SOLE_T * 1.2e-6 # rubber sheet estimate
# Electronics carried by the pelvis: (name, mass kg, centre mm). Positions are assumptions.
PAYLOAD = [('orange_pi5_board_standoffs_heatsink', 0.075, (-6, 0, 562)),
           ('servo_bus_adapter_dcdc', 0.040, (-70, 0, 505)),
           ('wiring', 0.080, (-10, 0, 500)),
           ('battery_3S', 0.300, (-10, 0, 590))]
# Variants. I33 = I30 pelvis with new hip links L1/L2/R1/R2: yaw, roll, pitch, knee and ankle centres of a leg all sit on one
# vertical line (x -50, y +-55), plus a driver tray and a battery tray behind the pelvis. Payload positions are tray centres (assumed).
VARIANTS = {
    'I30': dict(asm=SRC_ASM, left=LEFT, range=RANGE_DEG, payload=PAYLOAD, nparts=15, pelvis=['P0_I30', 'B1_OrangePi5_tray', 'N1_front_nameplate'],
                model_dir='MODEL', xml='thubo_i30.xml', checks='CHECKS', step='THUBO_I30_FULL_ASSEMBLY.step', slicer_extra=None, imu='-0.006 0 0.105', board_z=561.2),
    'I33': dict(asm=ROOT / '골반부품' / 'THUBO_I33_I30_retrofit.step',
                left=np.array([[-50, 55, 494], [-50, 55, 451], [-50, 55, 376], [-50, 55, 276], [-50, 55, 176], [-50, 55, 101]], float),
                range=[(-15, 15), (-30, 30), (-45, 45), (0, 100), (-60, 60), (-30, 30)],     # hip pitch +-45: range checked for the new L2/R2
                payload=[('orange_pi5_board_standoffs_heatsink', 0.075, (-6, 0, 563)), ('servo_driver_board', 0.040, (-111, 0, 553)),
                         ('wiring', 0.080, (-40, 0, 500)), ('battery_3S', 0.300, (-114, 0, 513))],
                nparts=17, pelvis=['P0_I30', 'B1_OrangePi5_M3', 'N1_front_nameplate', 'D1_driver_tray', 'T1_battery_tray'],
                model_dir='MODEL_I33', xml='thubo_i33.xml', checks='CHECKS/I33', step='THUBO_I33_FULL_ASSEMBLY.step',
                slicer_extra=ROOT / '골반부품' / 'A1.json', imu='0 0 0.079', board_z=562.2)}


def rotation(i, right):
    if i == 0:
        return np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)
    if i in (2, 3, 4):
        return np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float) if right else np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    return np.eye(3)


def origin(i, right):
    p = LEFT[i].copy()
    if right:
        p[1] *= -1
    return p


def location(i, right):
    axis = (0, 1, 0) if i == 0 else (0, 0, 1)
    angle = -90 if i == 0 else (-90 if right else 90) if i in (2, 3, 4) else 0
    return cq.Location(cq.Vector(*origin(i, right)), cq.Vector(*axis), angle)


def read_named(path):
    doc = TDocStd_Document(TCollection_ExtendedString('x'))
    r = STEPCAFControl_Reader(); r.SetNameMode(True)
    assert r.ReadFile(str(path)) == 1, path
    r.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = TDF_LabelSequence(); tool.GetFreeShapes(free)
    kids = TDF_LabelSequence(); tool.GetComponents_s(free.Value(1), kids)
    out = {}
    for k in range(1, kids.Length() + 1):
        lab = kids.Value(k); n = TDataStd_Name()
        lab.FindAttribute(TDataStd_Name.GetID_s(), n)
        out[n.Get().ToExtString()] = cq.Shape.cast(tool.GetShape_s(lab))
    return out


def props(shape):
    """volume mm^3, centroid mm, inertia about centroid for unit density (mm^5)."""
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shape.wrapped, g)
    c = g.CentreOfMass(); m = g.MatrixOfInertia()
    I = np.array([[m.Value(a, b) for b in (1, 2, 3)] for a in (1, 2, 3)])
    return g.Mass(), np.array([c.X(), c.Y(), c.Z()]), I


class Lump:
    """Rigid collection of masses expressed in assembly coordinates (kg, mm, kg mm^2)."""
    def __init__(self):
        self.items = []
    def add(self, name, mass, com, I=None):
        self.items.append((name, float(mass), np.array(com, float), np.zeros((3, 3)) if I is None else np.array(I, float)))
    def total(self):
        m = sum(i[1] for i in self.items)
        c = sum(i[1] * i[2] for i in self.items) / m
        I = np.zeros((3, 3))
        for _, mi, ci, Ii in self.items:
            d = ci - c
            I += Ii + mi * (d @ d * np.eye(3) - np.outer(d, d))
        return m, c, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-step', action='store_true')
    ap.add_argument('--no-interference', action='store_true')
    ap.add_argument('--variant', default='I30', choices=list(VARIANTS))
    a = ap.parse_args()
    global LEFT, RANGE_DEG, PAYLOAD
    V = VARIANTS[a.variant]; LEFT, RANGE_DEG, PAYLOAD = V['left'], V['range'], V['payload']
    t0 = time.time()
    for d in ['CAD', V['model_dir'] + '/meshes', V['checks']]:
        (FINAL / d).mkdir(parents=True, exist_ok=True)
    parts = read_named(V['asm'])
    assert len(parts) == V['nparts'], list(parts)
    print('printed parts', len(parts), round(time.time() - t0, 1), flush=True)
    slicer = json.loads(SLICER.read_text(encoding='utf8'))['after']
    extra = {k: v['model_g'] for k, v in json.loads(V['slicer_extra'].read_text(encoding='utf8')).items()} if V['slicer_extra'] else {}
    motor_canon = cq.importers.importStep(str(SRC_MOTOR)).translate((5, 0, 0))
    motor = cq.Compound.makeCompound(motor_canon.solids().vals())
    mv, mc, mI = props(motor)
    print('motor solids', len(motor.Solids()), 'volume', round(mv), 'centroid', mc.round(2), round(time.time() - t0, 1), flush=True)

    def part_mass(name):
        if name in extra:
            return extra[name] / 1000, 'slicer model mass (new part)'
        key = name.replace('L3_frame', 'L34_common_frame').replace('L4_frame', 'L34_common_frame') \
                  .replace('R3_frame', 'R34_common_frame').replace('R4_frame', 'R34_common_frame')
        if key in slicer and name not in ('N1_front_nameplate',):
            return slicer[key]['main_g_each'] / 1000, 'slicer body mass'
        return props(parts[name])[0] * PLA_EFFECTIVE, 'CAD volume x effective density'

    def motor_instance(i, right):
        R = rotation(i, right); o = origin(i, right)
        m = MOTOR_MASS + HORN_HW_MASS
        return m, R @ mc + o, R @ (mI * MOTOR_MASS / mv) @ R.T

    bodies = {}   # body name -> dict(origin, lump, printed=[...], motors=[(i,right)])
    pel = dict(origin=BASE, lump=Lump(), printed=V['pelvis'], motors=[(0, False), (0, True)])
    bodies['pelvis'] = pel
    for right in (False, True):
        s, S = ('right', 'R') if right else ('left', 'L')
        for i in range(6):
            name = f'{S}{i + 1}_frame' if i < 5 else f'{S}6_integrated_frame'
            bodies[f'{s}_{JOINTS[i]}'] = dict(origin=origin(i, right), lump=Lump(), printed=[name],
                                             motors=[(i + 1, right)] if i < 5 else [], joint=i, right=right)
    mass_table = []
    for bname, b in bodies.items():
        for pn in b['printed']:
            v, c, I = props(parts[pn]); m, how = part_mass(pn)
            b['lump'].add(pn, m, c, I * m / v)
            mass_table.append(dict(body=bname, item=pn, mass_kg=round(m, 5), basis=how, volume_cm3=round(v / 1000, 2)))
        for (i, right) in b['motors']:
            m, c, I = motor_instance(i, right)
            b['lump'].add(f'motor_{"R" if right else "L"}{i + 1}', m, c, I)
            mass_table.append(dict(body=bname, item=f'{"R" if right else "L"}{i + 1}_{JOINTS[i]}_motor', mass_kg=m, basis='data sheet 74.5 g + horn/screws estimate'))
        if bname == 'pelvis':
            for n, m, c in PAYLOAD:
                b['lump'].add(n, m, c)
                mass_table.append(dict(body=bname, item=n, mass_kg=m, basis='assumed payload', centre_mm=list(c)))
        if bname.endswith('ankle_roll'):
            b['lump'].add('rubber_sole', SOLE_MASS, (b['origin'][0] + 20, b['origin'][1], FOOT_BOTTOM - SOLE_T / 2))
            mass_table.append(dict(body=bname, item='rubber_sole', mass_kg=round(SOLE_MASS, 4), basis='estimate'))

    # ---------------- meshes (body-local, mm) ----------------
    mesh_dir = FINAL / V['model_dir'] / 'meshes'
    motor_canon_shape = cq.Shape.cast(motor.wrapped)
    motor_canon_shape.exportStl(str(mesh_dir / 'STS3250_motor.stl'), 0.25, 0.5)
    for bname, b in bodies.items():
        for pn in b['printed']:
            parts[pn].translate(cq.Vector(*(-b['origin']))).exportStl(str(mesh_dir / f'{pn}.stl'), 0.12, 0.35)
    print('meshes', round(time.time() - t0, 1), flush=True)

    # ---------------- interference: motors against host and driven prints ----------------
    checks = dict(neutral_motor_vs_print_overlap_mm3={})
    if not a.no_interference:
        big = sorted(motor.Solids(), key=lambda s: -s.Volume())[:4]
        case = cq.Compound.makeCompound(big)
        for bname, b in bodies.items():
            for (i, right) in b['motors']:
                placed = case.moved(location(i, right))
                tag = f'{"R" if right else "L"}{i + 1}'
                host = b['printed'][0]
                child = f'{"R" if right else "L"}{i + 1}_frame' if i < 5 else f'{"R" if right else "L"}6_integrated_frame'
                for pn in {host, child}:
                    try:
                        v = placed.intersect(parts[pn]).Volume()
                    except Exception as e:  # noqa
                        v = f'error {e}'
                    checks['neutral_motor_vs_print_overlap_mm3'][f'{tag}:{pn}'] = v
                print('interference', tag, round(time.time() - t0, 1), flush=True)
    printed_names = list(parts)
    pair = {}
    for x in range(len(printed_names)):
        for y in range(x + 1, len(printed_names)):
            A, B = parts[printed_names[x]], parts[printed_names[y]]
            ba, bb = A.BoundingBox(), B.BoundingBox()
            if ba.xmax < bb.xmin or bb.xmax < ba.xmin or ba.ymax < bb.ymin or bb.ymax < ba.ymin or ba.zmax < bb.zmin or bb.zmax < ba.zmin:
                continue
            v = A.intersect(B).Volume()
            if v > 0.01:
                pair[f'{printed_names[x]}:{printed_names[y]}'] = v
    checks['printed_pairs_over_0.01mm3'] = pair
    print('print-print overlaps', pair, round(time.time() - t0, 1), flush=True)

    # ---------------- MJCF ----------------
    def f(v):
        return ' '.join(f'{x:.9g}' for x in np.atleast_1d(v))
    mp = {}
    xml = [f'<mujoco model="THUBO_{a.variant}">',
           '<compiler angle="radian" meshdir="meshes"/>',
           '<option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" iterations="80"/>',
           '<size njmax="1000" nconmax="200"/>',
           '<visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/></visual>',
           '<default><joint damping="0.03" armature="0.002"/>'
           '<geom friction="0.8 0.01 0.002" solref="0.01 1" solimp="0.95 0.99 0.001" condim="4"/>'
           '<default class="vis"><geom type="mesh" mass="0" contype="0" conaffinity="0"/></default></default>',
           '<asset><texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.88 0.90" rgb2="0.74 0.78 0.82" width="256" height="256"/>'
           '<material name="floor" texture="grid" texrepeat="20 20" reflectance="0.05"/>',
           '<mesh name="motor" file="STS3250_motor.stl" scale=".001 .001 .001"/>']
    for pn in parts:
        xml.append(f'<mesh name="{pn}" file="{pn}.stl" scale=".001 .001 .001"/>')
    xml.append('</asset><worldbody><light pos="1 -2 3" dir="-1 2 -3" diffuse="0.8 0.8 0.8"/><light pos="-1 2 3" dir="1 -2 -3" diffuse="0.35 0.35 0.35"/>'
               '<geom name="floor" type="plane" size="6 6 .1" material="floor" contype="1" conaffinity="0"/>')
    colors = dict(P='0.13 0.42 0.50 1', B='0.25 0.48 0.51 1', N='0.87 0.64 0.18 1', L='0.16 0.50 0.72 1', R='0.90 0.47 0.17 1', D='0.89 0.61 0.19 1', T='0.89 0.39 0.12 1')

    def quat(R):
        q = np.empty(4); import mujoco as mj
        mj.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return q

    def body_xml(bname, parent_origin):
        b = bodies[bname]; m, c, I = b['lump'].total()
        o = b['origin']
        mp[bname] = dict(mass=m, com=((c - o) / 1000).tolist(), inertia=(I * 1e-6).tolist(), origin_mm=o.tolist())
        height0 = (BASE[2] - (FOOT_BOTTOM - SOLE_T)) / 1000
        pos = [0, 0, height0] if bname == 'pelvis' else (o - parent_origin) / 1000
        out = [f'<body name="{bname}" pos="{f(pos)}">']
        if bname == 'pelvis':
            out.append(f'<freejoint name="root"/><site name="imu" pos="{V["imu"]}" size=".004" rgba="1 0 0 1"/>')
        else:
            i = b['joint']; lo, hi = np.deg2rad(RANGE_DEG[i])
            out.append(f'<joint name="{bname}" axis="{AXES[i]}" range="{lo:.6f} {hi:.6f}"/>')
        Ik = I * 1e-6
        out.append(f'<inertial mass="{m:.9g}" pos="{f((c - o) / 1000)}" fullinertia="{f([Ik[0, 0], Ik[1, 1], Ik[2, 2], Ik[0, 1], Ik[0, 2], Ik[1, 2]])}"/>')
        for pn in b['printed']:
            out.append(f'<geom class="vis" name="{pn}" mesh="{pn}" rgba="{colors[pn[0]]}"/>')
        for (i, right) in b['motors']:
            p = (origin(i, right) - o) / 1000
            out.append(f'<geom class="vis" name="motor_{"R" if right else "L"}{i + 1}" mesh="motor" pos="{f(p)}" quat="{f(quat(rotation(i, right)))}" rgba="0.17 0.19 0.22 1"/>')
        side = None if bname == 'pelvis' else ('right' if b['right'] else 'left')
        if side:
            ct, ca = (4, 2) if side == 'right' else (2, 4)
            bb = parts[b['printed'][0]].BoundingBox()
            lo = np.array([bb.xmin, bb.ymin, bb.zmin]); hi = np.array([bb.xmax, bb.ymax, bb.zmax])
            if b['joint'] >= 2:   # thigh, shank, ankle link, foot: coarse left/right self-collision envelopes
                if b['joint'] == 5:
                    lo[2] = FOOT_BOTTOM + 1
                out.append(f'<geom name="{bname}_envelope" type="box" pos="{f(((lo + hi) / 2 - o) / 1000)}" size="{f((hi - lo) / 2000)}" mass="0" contype="{ct}" conaffinity="{ca}" rgba="0 0 0 0"/>')
            if b['joint'] == 5:
                out.append(f'<site name="{side}_sole" pos="0 0 {-(o[2] - (FOOT_BOTTOM - SOLE_T)) / 1000:.6f}" size=".003"/>')
                out.append(f'<geom name="{side}_sole_collision" type="box" pos="{f((np.array([o[0] + 20, o[1], FOOT_BOTTOM - SOLE_T / 2]) - o) / 1000)}" size=".08 .044 {SOLE_T / 2000}" mass="0" contype="0" conaffinity="1" rgba=".12 .12 .12 1"/>')
        return out

    xml += body_xml('pelvis', None)
    for side in ('left', 'right'):
        prev = BASE
        for j in JOINTS:
            xml += body_xml(f'{side}_{j}', prev); prev = bodies[f'{side}_{j}']['origin']
        xml += ['</body>'] * 6
    xml.append('</body></worldbody><actuator>')
    for side in ('left', 'right'):
        for j in JOINTS:
            xml.append(f'<motor name="{side}_{j}_motor" joint="{side}_{j}" ctrllimited="true" ctrlrange="-4.9 4.9"/>')
    xml.append('</actuator><sensor><gyro name="imu_gyro" site="imu"/><accelerometer name="imu_acc" site="imu"/><framequat name="imu_quat" objtype="site" objname="imu"/></sensor></mujoco>')
    model_path = FINAL / V['model_dir'] / V['xml']
    model_path.write_text('\n'.join(xml), encoding='utf8')
    import mujoco as mj
    m = mj.MjModel.from_xml_path(str(model_path))
    total = float(mj.mj_getTotalmass(m))
    d = mj.MjData(m); mj.mj_forward(m, d)
    checks.update(total_mass_kg=total, njoints=int(m.njnt), nu=int(m.nu),
                  neutral_com_m=d.subtree_com[1].tolist(), neutral_sole_z_m=[float(d.site_xpos[m.site(s + '_sole').id][2]) for s in ('left', 'right')])
    a6 = [d.xanchor[m.joint(s + '_ankle_roll').id] for s in ('left', 'right')]
    checks.update(variant=a.variant, neutral_ankle_spacing_m=float(a6[0][1] - a6[1][1]), neutral_com_ahead_of_ankle_m=float(d.subtree_com[1][0] - a6[0][0]))
    (FINAL / V['model_dir'] / 'mass_properties.json').write_text(json.dumps(mp, indent=1), encoding='utf8')
    (FINAL / V['checks'] / 'mass_table.json').write_text(json.dumps(mass_table, indent=1, ensure_ascii=False), encoding='utf8')
    (FINAL / V['checks'] / 'build_checks.json').write_text(json.dumps(checks, indent=1), encoding='utf8')
    print(json.dumps({k: v for k, v in checks.items() if k != 'neutral_motor_vs_print_overlap_mm3'}, indent=1))
    print('max motor overlap', max([v for v in checks['neutral_motor_vs_print_overlap_mm3'].values() if isinstance(v, float)] or [0]))
    for k, v in mp.items():
        print(f'{k:18s} {v["mass"]:.4f} kg  com {np.round(v["com"], 4)}')

    # ---------------- full reference assembly STEP ----------------
    if not a.no_step:
        asm = cq.Assembly(name=V['step'][:-5])
        col = dict(P=(.13, .42, .50), B=(.25, .48, .51), N=(.87, .64, .18), L=(.36, .60, .68), R=(.36, .60, .68), D=(.89, .61, .19), T=(.89, .39, .12))
        for pn, s in parts.items():
            asm.add(s, name=pn, color=cq.Color(*col[pn[0]]))
        msub = cq.Assembly(name='STS3250_REFERENCE')
        for k, s in enumerate(motor.Solids()):
            msub.add(s, name=f'motor_component_{k:02d}', color=cq.Color(.17, .19, .22) if k < 3 else cq.Color(.72, .74, .77))
        for right in (False, True):
            for i in range(6):
                asm.add(msub, name=f'{"R" if right else "L"}{i + 1}_{JOINTS[i]}_MOTOR_REFERENCE', loc=location(i, right))
        if SRC_BOARD.exists():
            board = cq.importers.importStep(str(SRC_BOARD))
            bsub = cq.Assembly(name='OrangePi5_OFFICIAL_REFERENCE')
            for k, s in enumerate(board.solids().vals()):
                bsub.add(s, name=f'board_component_{k:02d}', color=cq.Color(.1, .46, .28) if k == 0 else cq.Color(.65, .67, .7))
            asm.add(bsub, name='OrangePi5_OFFICIAL_REFERENCE', loc=cq.Location(cq.Vector(-5.9039, -.0802, V['board_z']), cq.Vector(1, -1, 0), 180))
            for k, (x, y) in enumerate([(x, y) for x in (-33.945, 21.945) for y in (-46.9275, 46.9275)], 1):
                so = cq.Workplane('XY').workplane(offset=V['board_z'] - 13.2).center(x, y).circle(2.9).circle(1.35).extrude(12)
                asm.add(so, name=f'M2p5x12_STANDOFF_REFERENCE_{k}', color=cq.Color(.75, .65, .36))
        asm.export(str(FINAL / 'CAD' / V['step']))
        print('assembly STEP exported', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
