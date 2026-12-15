"""Strength check of a foot part (I38, I40, ...): linear-elastic finite elements on a voxel grid, numpy / scipy only.

    python SOURCE/foot_fea.py [pitch_mm] [part ...]      # default 2 mm, parts L38 L40   -> CHECKS/I35/foot_fea.json, foot_fea_<part>.png

The part (CAD/I40_foot/CAD_source/<part>.brep, sole down on z = 0) is cut into cubes of `pitch` mm: a cube belongs to
the part when its centre is inside. Every cube is one 8-node element with incompatible modes (Wilson / Taylor), which
bends correctly with two elements through the 4 mm plate. Held: the lug around the ankle roll axis, where the servo's
horn is bolted on. Load cases: FORCE N pushing up on one place of the sole at a time - every corner, the middle of the
outer edge, the middle of the heel.

FORCE = 150 N: the largest force on one corner in the walking simulation (SOURCE/foot_loads.py: 61 N in 360 walks with
errors, falls included) times 2.5, because MuJoCo's floor contact is soft and a hard landing on a hard floor is sharper.
Stress scales with the force: the walking level is 0.4 of what is printed.

What it is not: the print is layered and partly hollow (6 walls, 35 % infill), the model is solid and the same in all
directions; steps of the voxel grid stand in for fillets and sloped ribs. Read the numbers as 'which design, which
place', and compare designs rather than trust one value to 20 %.
Reference strengths of printed PLA used in the report: 45 MPa along the layers, 25 MPa across them (ribs standing on
the plate pull across layers at their foot), about 12 MPa for many repeated loads.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

FINAL = Path(__file__).resolve().parents[1]; CAD = FINAL / 'CAD' / 'I40_foot' / 'CAD_source'; CHK = FINAL / 'CHECKS' / 'I35'
E, NU = 2600., .35                                            # MPa (N/mm2), printed PLA
FORCE = 150.                                                  # N on one place of the sole
AXIS_Z, LUG = 57., ((20., 40.), 10.)                          # ankle roll axis above the sole; the lug is held for x in this range within this radius of the axis
CORNERS = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]


def element(h):
    """Stiffness (24 x 24) of a cube of side h, and the matrices giving the six stresses at its 8 corners from its 24 displacements."""
    lam = E * NU / ((1 + NU) * (1 - 2 * NU)); mu = E / (2 * (1 + NU)); D = np.zeros((6, 6)); D[:3, :3] = lam; D[np.arange(3), np.arange(3)] += 2 * mu; D[np.arange(3, 6), np.arange(3, 6)] = mu
    C = np.array(CORNERS, float)

    def grads(p):
        dN = np.array([[C[i, a] * np.prod([1 + C[i, b] * p[b] for b in range(3) if b != a]) / 8 for a in range(3)] for i in range(8)]) * 2 / h      # 8 x 3
        dM = np.diag(-2 * np.asarray(p)) * 2 / h                                                                                                # mode k = 1 - p_k^2: only its own derivative
        return dN, dM

    def strain(dn):
        """6 x 3n matrix from the n x 3 derivatives of n scalar shape functions."""
        B = np.zeros((6, 3 * len(dn)))
        for i, (dx, dy, dz) in enumerate(dn):
            B[0, 3 * i] = dx; B[1, 3 * i + 1] = dy; B[2, 3 * i + 2] = dz; B[3, 3 * i] = dy; B[3, 3 * i + 1] = dx; B[4, 3 * i + 1] = dz; B[4, 3 * i + 2] = dy; B[5, 3 * i] = dz; B[5, 3 * i + 2] = dx
        return B
    g = 1 / np.sqrt(3); Kuu = np.zeros((24, 24)); Kua = np.zeros((24, 9)); Kaa = np.zeros((9, 9)); w = (h / 2) ** 3
    for p in [(a * g, b * g, c * g) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]:
        dN, dM = grads(p); B, Gm = strain(dN), strain(dM); Kuu += w * B.T @ D @ B; Kua += w * B.T @ D @ Gm; Kaa += w * Gm.T @ D @ Gm
    back = np.linalg.solve(Kaa, Kua.T); S = np.array([D @ (strain(grads(c)[0]) - strain(grads(c)[1]) @ back) for c in CORNERS])
    return Kuu - Kua @ back, S


def surface(part):
    import cadquery as cq
    s = cq.Shape.importBrep(str(CAD / f'{part}.brep')); s = s.translate((0, 0, -s.BoundingBox().zmin)); v, t = s.tessellate(.03)
    return np.array([(p.x, p.y, p.z) for p in v]), np.array(t)


def voxels(V, T, h):
    """Which cubes of the grid lie inside the closed surface (V, T): along every vertical line, between its crossings of the surface."""
    lo = V.min(axis=0); n = np.ceil((V.max(axis=0) - lo) / h - 1e-6).astype(int); off = lo + np.array([.5 + 1.37e-4, .5 + 2.11e-4, .5]) * h; cols = []; zs = []
    for a, b, c in V[T]:
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-12:
            continue
        mn = np.minimum(np.minimum(a, b), c); mx = np.maximum(np.maximum(a, b), c)
        i0, i1 = int(np.ceil((mn[0] - off[0]) / h)), int(np.floor((mx[0] - off[0]) / h)); j0, j1 = int(np.ceil((mn[1] - off[1]) / h)), int(np.floor((mx[1] - off[1]) / h))
        if i1 < i0 or j1 < j0:
            continue
        I, J = np.meshgrid(np.arange(max(i0, 0), min(i1, n[0] - 1) + 1), np.arange(max(j0, 0), min(j1, n[1] - 1) + 1), indexing='ij'); x = off[0] + I * h; y = off[1] + J * h
        u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d; v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d; ok = (u >= 0) & (v >= 0) & (u + v <= 1)
        cols.append((I * n[1] + J)[ok]); zs.append((a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]))[ok])
    cols = np.concatenate(cols); zs = np.concatenate(zs); order = np.lexsort((zs, cols)); cols, zs = cols[order], zs[order]; full = np.zeros(n, bool); zc = off[2] + np.arange(n[2]) * h; odd = 0
    start = np.r_[0, np.flatnonzero(np.diff(cols)) + 1, len(cols)]
    for s, e in zip(start[:-1], start[1:]):
        z = zs[s:e]; z = z[np.r_[True, np.diff(z) > 1e-7]]                # a line through a shared edge meets two triangles at one height
        if len(z) % 2:
            odd += 1; continue
        i, j = divmod(int(cols[s]), int(n[1]))
        for z0, z1 in zip(z[::2], z[1::2]):
            full[i, j, (zc > z0) & (zc < z1)] = True
    return full, lo, odd


class Model:
    def __init__(self, part, h):
        t0 = time.time(); self.part, self.h = part, h; V, T = surface(part); self.full, self.lo, odd = voxels(V, T, h); n = np.array(self.full.shape)
        idx = np.argwhere(self.full); grid = lambda ijk: (ijk[:, 0] * (n[1] + 1) + ijk[:, 1]) * (n[2] + 1) + ijk[:, 2]
        conn = np.stack([grid(idx + (np.array(c) + 1) // 2) for c in CORNERS], axis=1); used, conn = np.unique(conn, return_inverse=True); self.conn = conn.reshape(-1, 8)
        k = used % (n[2] + 1); j = (used // (n[2] + 1)) % (n[1] + 1); i = used // ((n[1] + 1) * (n[2] + 1)); self.xyz = self.lo + np.c_[i, j, k] * h
        Ke, self.S = element(h); dof = (3 * self.conn[:, :, None] + np.arange(3)).reshape(-1, 24); nd = 3 * len(used)
        K = sparse.coo_matrix((np.tile(Ke.ravel(), len(dof)), (np.repeat(dof, 24, axis=1).ravel(), np.tile(dof, (1, 24)).ravel())), shape=(nd, nd)).tocsc(); self.dof = dof
        x, y, z = self.xyz.T; held = (x >= LUG[0][0]) & (x <= LUG[0][1]) & (np.hypot(y, z - AXIS_Z) <= LUG[1]); assert held.sum() > 20, 'no lug found at the ankle axis'
        self.held = held; self.free = np.flatnonzero(~np.repeat(held, 3)); self.lu = splu(K[self.free][:, self.free]); self.volume = float(self.full.sum() * h ** 3)
        print(f'{part}: pitch {h:.3g} mm, {len(idx)} elements, {nd} unknowns, volume {self.volume / 1e3:.1f} cm3 (CAD {mesh_volume(V, T) / 1e3:.1f}), {odd} lines skipped, held nodes {int(held.sum())}, {time.time() - t0:.0f} s', flush=True)

    def push(self, at, radius=10.):
        """FORCE up on the sole around `at` (x, y). Returns the node stresses (von Mises, MPa), the lift of the loaded place (mm) and the largest principal stress."""
        x, y, z = self.xyz.T; patch = np.flatnonzero((z < 1e-6) & (np.hypot(x - at[0], y - at[1]) <= radius)); assert len(patch) >= 3, at
        f = np.zeros(3 * len(self.xyz)); f[3 * patch + 2] = FORCE / len(patch); u = np.zeros_like(f); u[self.free] = self.lu.solve(f[self.free])
        s = np.einsum('cij,ej->eci', self.S, u[self.dof]); acc = np.zeros((len(self.xyz), 6)); cnt = np.bincount(self.conn.ravel(), minlength=len(self.xyz))
        for k in range(6):
            acc[:, k] = np.bincount(self.conn.ravel(), weights=s[:, :, k].ravel(), minlength=len(self.xyz)) / cnt
        sx, sy, sz, txy, tyz, tzx = acc.T; vm = np.sqrt(.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * (txy ** 2 + tyz ** 2 + tzx ** 2))
        return vm, float(u[3 * patch + 2].mean()), acc, patch


def mesh_volume(V, T):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; return float(abs(np.einsum('ij,ij->i', a, np.cross(b, c)).sum()) / 6)


def cases(part):
    """Places on the sole that are pushed: name -> (x, y) in the left foot's frame."""
    sys.path.insert(0, str(CAD))
    if part.endswith('38'):
        return {'outer toe corner': (100., 44.), 'outer heel corner': (-60., 44.), 'inner toe corner': (100., -44.), 'inner heel corner': (-60., -44.), 'outer edge, middle': (20., 44.), 'heel, middle': (-60., 0.)}
    import build40 as b
    p = b.points('L'); return {'outer heel corner': p[0], 'outer toe corner': p[1], 'inner toe corner': p[2], 'inner edge, front': p[3], 'inner edge, rear': p[4], 'inner heel corner': p[5],
                               'outer edge, middle': (38., b.OUTER), 'heel, middle': (b.X0, 30.)}


def check(part, h, picture=True):
    M = Model(part, h); x, y, z = M.xyz.T; rows = {}; worst = None
    near_lug = (x > LUG[0][0] - 8) & (x < LUG[0][1] + 8) & (np.hypot(y, z - AXIS_Z) < LUG[1] + 8)          # the hold is not real there
    for name, at in cases(part).items():
        vm, lift, acc, patch = M.push(at); seen = ~near_lug & (np.hypot(x - at[0], y - at[1]) > 14); low = seen & (z <= 16); k = int(np.flatnonzero(low)[np.argmax(vm[low])]); kb = int(np.flatnonzero(seen & (z > 16))[np.argmax(vm[seen & (z > 16)])])
        rows[name] = dict(at_mm=[round(float(v), 1) for v in at], lift_mm=round(lift, 3), plate_and_ribs=dict(peak_MPa=round(float(vm[k]), 1), where_mm=np.round(M.xyz[k], 1).tolist(), p999_MPa=round(float(np.percentile(vm[low], 99.9)), 1)),
                          bracket=dict(peak_MPa=round(float(vm[kb]), 1), where_mm=np.round(M.xyz[kb], 1).tolist()), across_layers_MPa=round(float(acc[low, 2].max()), 1))          # largest pull across the layers (sigma_zz) in plate and ribs
        print(f'  {name:20s} lift {lift:6.2f} mm | plate+ribs peak {vm[k]:5.1f} MPa at {np.round(M.xyz[k]).astype(int).tolist()} (99.9 %: {np.percentile(vm[low], 99.9):5.1f}) | across layers {acc[low, 2].max():5.1f} | bracket {vm[kb]:5.1f} at {np.round(M.xyz[kb]).astype(int).tolist()}', flush=True)
        if worst is None or vm[k] > worst[0]:
            worst = (float(vm[k]), name, vm, at)
    if picture:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        _, name, vm, at = worst; low = z <= 16; fig, ax = plt.subplots(figsize=(9, 5.6), dpi=110); nx, ny = M.full.shape[0] + 1, M.full.shape[1] + 1; img = np.full((nx, ny), np.nan)
        i = np.round((x - M.lo[0]) / h).astype(int); j = np.round((y - M.lo[1]) / h).astype(int)
        for a, b_, v in zip(i[low], j[low], vm[low]):
            img[a, b_] = v if np.isnan(img[a, b_]) else max(img[a, b_], v)
        im = ax.imshow(img.T, origin='lower', extent=(M.lo[0], M.lo[0] + (nx - 1) * h, M.lo[1], M.lo[1] + (ny - 1) * h), cmap='turbo', vmin=0, vmax=30); ax.plot(*at, 'k^', ms=9); fig.colorbar(im, ax=ax, label='von Mises, MPa (largest through the plate and ribs)')
        ax.set_title(f'{part}: {FORCE:.0f} N up on the {name} (triangle). Seen from above, toe to the right.'); ax.set_xlabel('x, mm (forward)'); ax.set_ylabel('y, mm (left foot: outside is up)'); fig.tight_layout(); fig.savefig(CHK / f'foot_fea_{part}.png'); plt.close(fig)
    return dict(part=part, pitch_mm=h, elements=int(M.full.sum()), volume_cm3=round(M.volume / 1e3, 1), force_N=FORCE, cases=rows)


if __name__ == '__main__':
    args = sys.argv[1:]; h = float(args[0]) if args and args[0].replace('.', '').isdigit() else 2.; parts = [a for a in args if not a.replace('.', '').isdigit()] or ['L38', 'L40']
    out = json.loads((CHK / 'foot_fea.json').read_text(encoding='utf8')) if (CHK / 'foot_fea.json').exists() else {}
    for part in parts:
        out[f'{part} @ {h:.3g} mm'] = check(part, h)
    (CHK / 'foot_fea.json').write_text(json.dumps(out, indent=1), encoding='utf8')
