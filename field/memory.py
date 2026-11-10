'''
Denoised stitched memory of partial charges (dstitch).

Stitching keeps, for every voltage bin, the most recent charge increment seen in any earlier charge; under field noise
that single reading carries the noise of one charge. Averaging the previous charges removes noise but mixes old and new
ageing states and ignores which bins each charge covered. dstitch keeps, for every bin, the last K readings of that bin
(from whichever charges covered it) and summarises them at the current charge k with age weights
w_i = 0.5 ** ((k - k_i) / H):
  level   weighted mean of the bin's readings
  trend   weighted linear fit of the readings on the charge index, evaluated at k (the level when < 4 readings)
  slope   slope of that fit (0 when < 4 readings)
  age     charges since the bin was last read
K and H are fixed in advance (K = 20, H = 10 charges), not tuned.
'''
from collections import deque
import numpy as np

K, H = 20, 10.0


class BinMemory:
    def __init__(self, nb, k=K, h=H):
        self.obs = [deque(maxlen=k) for _ in range(nb)]
        self.h = h

    def update(self, step, x):
        for j in np.flatnonzero(np.isfinite(x)):
            self.obs[j].append((step, float(x[j])))

    def features(self, step):
        nb = len(self.obs)
        level, trend, slope, age = (np.full(nb, np.nan) for _ in range(4))
        for j, o in enumerate(self.obs):
            if not o:
                continue
            ks, xs = np.array(o).T
            w = 0.5 ** ((step - ks) / self.h)
            level[j] = np.sum(w * xs) / np.sum(w)
            age[j] = step - ks[-1]
            trend[j], slope[j] = level[j], 0.0
            if len(np.unique(ks)) >= 4:
                b, a = np.polyfit(ks - step, xs, 1, w=np.sqrt(w))
                trend[j], slope[j] = a, b
        return np.r_[level, trend, slope, age]
