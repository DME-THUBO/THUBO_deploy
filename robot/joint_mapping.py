import numpy as np

class JointMapping:
    """device[i] = sign[i] * policy[index[i]] + zero[i]. Mock calibration only."""
    def __init__(self, indices=None, signs=None, zeros=None):
        self.indices = np.asarray(list(range(12)) if indices is None else indices)
        self.signs = np.asarray([1]*12 if signs is None else signs, dtype=np.float32)
        self.zeros = np.asarray([0]*12 if zeros is None else zeros, dtype=np.float32)
        if sorted(self.indices.tolist()) != list(range(12)) or self.signs.shape != (12,) or not np.isin(self.signs, [-1, 1]).all() or self.zeros.shape != (12,) or not np.isfinite(self.zeros).all():
            raise ValueError("Invalid joint mapping")

    def to_device(self, q):
        return np.asarray(q, dtype=np.float32)[self.indices] * self.signs + self.zeros

    def to_policy(self, q, velocity=False):
        out = np.empty(12, dtype=np.float32)
        out[self.indices] = (np.asarray(q) - (0 if velocity else self.zeros)) * self.signs
        return out
