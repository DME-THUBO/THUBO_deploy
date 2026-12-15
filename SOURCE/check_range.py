"""Single-joint interference sweep on the assembled left leg + pelvis CAD (prints and motor cases).

For each joint the distal sub-assembly is rotated about the joint axis; the first angle with a solid
overlap above 0.5 mm^3 against the proximal sub-assembly is reported. Cables, connectors and screw heads
are not modelled, so the usable range is smaller than the reported free range.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import cadquery as cq
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_i30 as b

AX = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0), (1, 0, 0)]
SWEEP = [(-45, 45), (-45, 45), (-100, 80), (-20, 140), (-80, 80), (-50, 50)]
STEP = 5


def main():
    t0 = time.time()
    parts = b.read_named(b.SRC_ASM)
    motor = cq.importers.importStep(str(b.SRC_MOTOR)).translate((5, 0, 0))
    case = cq.Compound.makeCompound(sorted(motor.solids().vals(), key=lambda s: -s.Volume())[:4])
    # chain[k] = solids rigidly attached to body k (0 = pelvis, k = link driven by joint k-1)
    chain = [[('P0_I30', parts['P0_I30']), ('B1', parts['B1_OrangePi5_tray']), ('N1', parts['N1_front_nameplate']),
              ('motorL1', case.moved(b.location(0, False))), ('motorR1', case.moved(b.location(0, True))),
              ('R1_frame', parts['R1_frame']), ('motorR2', case.moved(b.location(1, True))), ('R2_frame', parts['R2_frame'])]]
    for i in range(6):
        name = f'L{i + 1}_frame' if i < 5 else 'L6_integrated_frame'
        items = [(name, parts[name])]
        if i < 5:
            items.append((f'motorL{i + 2}', case.moved(b.location(i + 1, False))))
        chain.append(items)
    out = {}
    only = [int(sys.argv[1])] if len(sys.argv) > 1 else range(6)
    for j in only:
        prox = [x for k in range(max(j - 1, 0), j + 1) for x in chain[k]]
        dist = [x for k in range(j + 1, min(j + 4, 7)) for x in chain[k]]
        o = b.origin(j, False); a0 = cq.Vector(*o); a1 = cq.Vector(*(o + np.array(AX[j], float)))
        res = {}
        for sign in (-1, 1):
            limit = SWEEP[j][0] if sign < 0 else SWEEP[j][1]; first = None
            for ang in range(sign * STEP, limit + sign, sign * STEP):
                hit = None
                for dn, ds in dist:
                    moved = ds.rotate(a0, a1, ang); bb = moved.BoundingBox()
                    for pn, ps in prox:
                        pb = ps.BoundingBox()
                        if bb.xmax < pb.xmin or pb.xmax < bb.xmin or bb.ymax < pb.ymin or pb.ymax < bb.ymin or bb.zmax < pb.zmin or pb.zmax < bb.zmin:
                            continue
                        v = moved.intersect(ps).Volume()
                        if v > 0.5:
                            hit = (dn, pn, round(v, 1)); break
                    if hit:
                        break
                if hit:
                    first = dict(angle_deg=ang, moving=hit[0], fixed=hit[1], overlap_mm3=hit[2]); break
            res['negative' if sign < 0 else 'positive'] = first or dict(angle_deg=None, note=f'no overlap up to {limit} deg')
            print(b.JOINTS[j], sign, res['negative' if sign < 0 else 'positive'], round(time.time() - t0, 1), flush=True)
        out[b.JOINTS[j]] = res
    (b.FINAL / 'CHECKS' / ('joint_range_sweep.json' if len(sys.argv) < 2 else f'_range_{sys.argv[1]}.json')).write_text(json.dumps(dict(step_deg=STEP, threshold_mm3=0.5, scope='left leg: two proximal bodies against three distal bodies, single joint moved from neutral, prints and motor cases only', result=out), indent=1), encoding='utf8')


if __name__ == '__main__':
    main()
