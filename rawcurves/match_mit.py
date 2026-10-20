'''
Match the preprocessed MIT files (data/MIT data/<batch>/<batch>_battery-<i>.csv) to the raw cells extracted as
<batch>_cell-<j> (position in the .mat file): for each preprocessed battery, the raw cell of the same batch whose SOH
sequence best matches the preprocessed capacity sequence (median absolute difference over the common cycles, after
subsequence alignment as in check_alignment.py), assigned one-to-one per batch (Hungarian). Writes
data/curves/MIT/mapping.csv.
  python rawcurves/match_mit.py data/curves
'''
import glob
import os
import sys
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'data/curves'
NOMINAL = 1.1


def subseq_match(pre, raw, tol):
    j, diffs = 0, []
    for v in pre:
        k = j
        while k < len(raw) and abs(raw[k] - v) > tol:
            k += 1
        if k < len(raw) and k - j <= 15:
            diffs.append(raw[k] - v)
            j = k + 1
    return len(diffs) / len(pre), (float(np.median(np.abs(diffs))) if diffs else np.inf)


def main():
    from scipy.optimize import linear_sum_assignment
    raw = {}
    for f in glob.glob(os.path.join(ROOT, 'MIT', '*_cell-*.npz')):
        raw[os.path.basename(f)[:-4]] = np.load(f)['soh']
    rows = []
    for batch in sorted({os.path.basename(c).split('_cell')[0] for c in raw}):
        cells = sorted(c for c in raw if c.startswith(batch))
        files = sorted(glob.glob(f'data/MIT data/{batch}/*.csv'))
        names = [os.path.basename(f)[:-4] for f in files]
        share = np.zeros((len(files), len(cells)))
        mad = np.full((len(files), len(cells)), np.inf)
        for i, f in enumerate(files):
            pre = pd.read_csv(f)['capacity'].values / NOMINAL
            for j, c in enumerate(cells):
                share[i, j], mad[i, j] = subseq_match(pre, raw[c], 0.0051 / NOMINAL)
        # one-to-one assignment: maximise the matched share, break ties by the smaller median difference
        cost = -share + 1e-3 * np.minimum(mad, 1.0)
        r, c = linear_sum_assignment(cost)
        for i, j in zip(r, c):
            rows.append({'battery': names[i], 'cell': cells[j], 'matched_share': share[i, j], 'median_abs_diff': mad[i, j]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, 'MIT', 'mapping.csv'), index=False)
    print(df.matched_share.describe().round(3).to_string())
    print('batteries matched >= 95%:', int((df.matched_share >= 0.95).sum()), 'of', len(df),
          '; cells used twice:', int(df.cell.duplicated().sum()))


if __name__ == '__main__':
    main()
