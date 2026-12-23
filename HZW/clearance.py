"""NumPy version of the upstream sampled I35 box screen for one robot."""
import numpy as np
from .guard import parents, body, dims, centers, offsets, pairs, step, margin
from .parameters import lo, hi

A, B, CROSS = pairs.T
PAD = (CROSS * margin + .000001)[None, :]
AXES = (2, 0, 1, 1, 1, 0) * 2


def blocked(qs):
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 12 or not (0 < len(qs) <= 1024):
        return True
    if not (np.isfinite(qs).all() and (qs >= lo).all() and (qs <= hi).all()):
        return True
    n = len(qs)
    r = np.empty((13,n,3,3))
    p = np.zeros((13,n,3))
    r[0] = np.eye(3)
    c, s = np.cos(qs.T), np.sin(qs.T)
    for i, axis in enumerate(AXES):
        parent = parents[i+1]
        u, v = (axis+1)%3, (axis+2)%3
        local = np.zeros((n,3,3))
        local[:,axis,axis] = 1.
        local[:,u,u] = local[:,v,v] = c[i]
        local[:,v,u] = s[i]
        local[:,u,v] = -s[i]
        p[i+1] = p[parent] + r[parent] @ offsets[i+1]
        r[i+1] = r[parent] @ local
    rb = r[body]
    centre = (np.einsum('bnij,bj->bni',rb,centers) + p[body]).transpose(1,0,2)
    radius = np.einsum('bnij,bj->nbi',np.abs(rb),dims)
    mask = np.ones((n,len(A)),bool)
    for j in (1,2,0):
        mask &= (abs(centre[:,A,j]-centre[:,B,j]) <= radius[:,A,j]+radius[:,B,j]+PAD)
    k, idx = np.nonzero(mask)
    if not len(k):
        return False
    def separate(a,b):
        axes = rb[a,k].transpose(0,2,1)
        dist = np.abs(np.einsum("nij,nj->ni",axes,centre[k,b]-centre[k,a]))
        project = np.einsum("nij,nj->ni",np.abs(axes @ rb[b,k]),dims[b])
        return (dist > dims[a]+PAD[0,idx,None]+project).any(axis=1)
    return bool((~(separate(A[idx],B[idx])|separate(B[idx],A[idx]))).any())


def unsafe_path(*segments):
    paths = []
    for a, b in segments:
        delta = b-a
        if not np.isfinite(delta).all():
            return True
        n = max(1,int(np.ceil(np.max(np.abs(delta))/step)))
        if n > 160:
            return True
        paths.append(a + delta * (np.arange(n+1)[:,None] / n))
    return blocked(np.concatenate(paths))
