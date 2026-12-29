"""NumPy sampled I35 self-clearance screen for PHH's 160 x 88 mm feet.

Joint angles are model radians, left hip to ankle then right hip to ankle.
Boxes use millimetres. Like the project's HZW/guard.py and clearance.py this
tests opposite legs and parts separated by at least three joints on a chain.
The test excludes cables, surroundings and mechanical fit at adjacent joints.
"""

import numpy as np


# Independent HZW physical angle limits, additionally intersected with the
# rounded PHH MJCF ranges. Encoder command bounds belong to the controller.
_LO = np.maximum(np.deg2rad([-12.1, -2.8, -45, 0, -30, -30,
                            -15, -30, -45, 0, -30, -30]),
                 [-.261799, -.523599, -.785398, 0, -1.047198, -.523599] * 2)
_HI = np.minimum(np.deg2rad([15, 30, 45, 90, 30, 30,
                            12.1, 2.8, 45, 90, 30, 30]),
                 [.261799, .523599, .785398, 1.745329, 1.047198, .523599] * 2)
_STEP = np.deg2rad(.25)
_MAX_SAMPLES = 1024
_AXES = (2, 0, 1, 1, 1, 0) * 2
_PARENTS = (0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11)
_OFFSETS = np.array([
    [-50, 55, 43], [0, 0, -43], [0, 0, -75], [0, 0, -100], [0, 0, -100], [0, 0, -75],
    [-50, -55, 43], [0, 0, -43], [0, 0, -75], [0, 0, -100], [0, 0, -100], [0, 0, -75],
], dtype=float)

# Local centre and half extents. Enclose the actual transformed PHH STLs
# and MJCF envelopes, including the servo shafts and separate rear trays.
_PELVIS = [
    ((-14, 0, 56.75), (72, 89, 36.25)),
    ((-13, 0, 95.5), (70, 84, 2.5)),
    ((60, 0, 77), (2, 74, 16)),
    ((-111.5, 0, 78.75), (25.5, 46, 18.25)),
    ((-114, 0, 63.5), (28, 72, 24.5)),
    ((-37.5, 55, 46.6), (22.611, 12.361, 18.701)),
    ((-37.5, -55, 46.6), (22.611, 12.361, 18.701)),
]
_LEFT = [
    ((16.25, .75, -25.45), (34.75, 22.75, 60.05)),
    ((3.6, 0, -55.5), (18.701, 12.361, 22.611)),
    ((6.3, 0, -50.036), (28.3, 22, 67.337)),
    ((0, 3.6, -87.5), (12.361, 18.701, 22.611)),
    ((0, 8.05, -62.6), (25, 26.55, 79.9)),
    ((0, 3.6, -112.5), (12.361, 18.701, 22.611)),
    ((0, 8.05, -62.6), (25, 26.55, 79.9)),
    ((0, 3.6, -112.5), (12.361, 18.701, 22.611)),
    ((0, 6.3, -50.1), (22, 28.3, 67.4)),
    ((3.6, 0, -87.5), (18.701, 12.361, 22.611)),
    ((20, 0, -19.85), (80.001, 44.001, 37.151)),
    ((20, 0, -58), (80, 44, 1)),
]
_RIGHT = [((x, -y, z), dims) for (x, y, z), dims in _LEFT]
_CENTERS, _DIMS = np.array(_PELVIS + _LEFT + _RIGHT, dtype=float).transpose(1, 0, 2)
_BODY = np.repeat(np.arange(13), [len(_PELVIS)] + [2] * 12)


def _pairs():
    i, j = np.triu_indices(_BODY.size, k=1)
    first, second = _BODY[i], _BODY[j]
    cross = (first > 0) & (first <= 6) & (second > 6)
    depth = np.array([0] + list(range(1, 7)) * 2)
    keep = cross | (depth[second] - depth[first] >= 3)
    return i[keep], j[keep], np.where(cross[keep], 2., 0.) + 1e-6


_A, _B, _PAD = _pairs()


def _blocked(poses):
    count = len(poses)
    rotation = np.empty((13, count, 3, 3))
    origin = np.zeros((13, count, 3))
    rotation[0] = np.eye(3)
    cosine, sine = np.cos(poses.T), np.sin(poses.T)
    for i, (axis, parent) in enumerate(zip(_AXES, _PARENTS)):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        local = np.zeros((count, 3, 3))
        local[:, axis, axis] = 1.
        local[:, u, u] = local[:, v, v] = cosine[i]
        local[:, v, u], local[:, u, v] = sine[i], -sine[i]
        origin[i + 1] = origin[parent] + rotation[parent] @ _OFFSETS[i]
        rotation[i + 1] = rotation[parent] @ local

    # Broad phase in pelvis axes, then both boxes' face normals. Skipping
    # cross-product axes is conservative (can reject a clear configuration).
    axes = rotation[_BODY]
    centre = (np.einsum('bnij,bj->bni', axes, _CENTERS) + origin[_BODY]).transpose(1, 0, 2)
    radius = np.einsum('bnij,bj->nbi', np.abs(axes), _DIMS)
    overlap = np.ones((count, _A.size), dtype=bool)
    for axis in (1, 2, 0):
        distance = np.abs(centre[:, _A, axis] - centre[:, _B, axis])
        overlap &= distance <= radius[:, _A, axis] + radius[:, _B, axis] + _PAD
    sample, pair = np.nonzero(overlap)
    if not len(pair):
        return False

    def separated(a, b):
        frame = axes[a, sample].transpose(0, 2, 1)
        delta = centre[sample, b] - centre[sample, a]
        distance = np.abs(np.einsum('nij,nj->ni', frame, delta))
        extent = np.einsum('nij,nj->ni', np.abs(frame @ axes[b, sample]), _DIMS[b])
        return (distance > _DIMS[a] + extent + _PAD[pair, None]).any(axis=1)

    a, b = _A[pair], _B[pair]
    return bool(np.any(~(separated(a, b) | separated(b, a))))


def outside_limits(q):
    return (q < _LO) | (q > _HI)


def unsafe_path(*segments):
    """Return True on invalid data, limits, or overlap along any supplied (a,b).

    Samples include both endpoints, with at most 0.25 degrees per joint
    between samples. This is a screening test, not continuous collision proof.
    """
    if not segments:
        return True
    # The streaming path checks a connected sequence of four positions.
    if (len(segments)==3 and all(isinstance(seg,tuple) and len(seg)==2 for seg in segments)
            and segments[0][1] is segments[1][0] and segments[1][1] is segments[2][0]
            and all(isinstance(x,np.ndarray) and x.shape==(12,) and x.dtype==np.float64
                    for segment in segments for x in segment)):
        chain = np.asarray((segments[0][0],segments[1][0],segments[2][0],segments[2][1]))
        if not np.isfinite(chain).all() or outside_limits(chain).any():
            return True
        delta = chain[1:]-chain[:-1]
        steps = np.maximum(1,np.ceil(abs(delta).max(axis=1)/_STEP)).astype(int)
        if steps.sum()+3 > _MAX_SAMPLES:
            return True
        if steps.max()==1:
            return _blocked(chain)
        points = [chain[:1]]
        for i,n in enumerate(steps.tolist()):
            if n>1:
                points.append(chain[i]+np.arange(1,n)[:,None]*(delta[i]/n))
            points.append(chain[i+1:i+2])
        return _blocked(np.concatenate(points))
    samples, total = [], 0
    for segment in segments:
        try:
            endpoints = np.asarray(segment)
            if endpoints.shape != (2, 12) or endpoints.dtype.kind not in 'iuf':
                return True
            endpoints = endpoints.astype(float, copy=False)
        except (ValueError, TypeError, OverflowError):
            return True
        if not np.isfinite(endpoints).all() or outside_limits(endpoints).any():
            return True
        a, b = endpoints
        steps = max(1, int(np.ceil(np.max(np.abs(b - a)) / _STEP)))
        total += steps + 1
        if total > _MAX_SAMPLES:
            return True
        shared = samples and np.array_equal(samples[-1][-1], a)
        points = endpoints if steps == 1 else np.linspace(a, b, steps + 1)
        samples.append(points[1:] if shared else points)
    return _blocked(np.concatenate(samples))
