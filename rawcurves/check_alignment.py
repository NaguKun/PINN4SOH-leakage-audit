'''
Check that the curves extracted from the raw data match the preprocessed PINN4SOH data: every preprocessed battery has
a curve file, and the SOH of a cycle agrees with the preprocessed capacity of the same cycle.
  python rawcurves/check_alignment.py data/curves
'''
import glob
import os
import sys
import numpy as np
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'data/curves'
SETS = [('XJTU', 'data/XJTU data', 2.0, 'XJTU')] + [
    ('TJU', f'data/TJU data/{d}', n, f'TJU/{d}') for d, n in
    [('Dataset_1_NCA_battery', 3.5), ('Dataset_2_NCM_battery', 3.5), ('Dataset_3_NCM_NCA_battery', 2.5)]] + [
    ('HUST', 'data/HUST data', 1.1, 'HUST')]


def main():
    rows = []
    for ds, pre_root, nominal, sub in SETS:
        for csv in sorted(glob.glob(os.path.join(pre_root, '*.csv'))):
            name = os.path.basename(csv)[:-4]
            f = os.path.join(ROOT, sub, name.split('_battery')[0] if sub == 'XJTU' else '', name + '.npz')
            pre = pd.read_csv(csv)['capacity'].values / nominal
            if not os.path.exists(f):
                rows.append({'dataset': sub, 'battery': name, 'curve_file': False, 'pre_cycles': len(pre)})
                continue
            d = np.load(f)
            # the preprocessed files drop some cycles, so match the preprocessed SOH sequence as a subsequence of the
            # raw one: each preprocessed cycle is matched to the next raw cycle within the tolerance (capacity in the
            # preprocessed files is rounded to 0.01 Ah, i.e. tol = 0.0051 Ah / nominal)
            raw, tol = d['soh'], 0.0051 / nominal
            j, diffs = 0, []
            for v in pre:
                k = j
                while k < len(raw) and abs(raw[k] - v) > tol:
                    k += 1
                if k < len(raw) and k - j <= 15:
                    diffs.append(raw[k] - v)
                    j = k + 1
            rows.append({'dataset': sub, 'battery': name, 'curve_file': True, 'pre_cycles': len(pre),
                         'curve_cycles': len(raw), 'matched': len(diffs),
                         'median_abs_diff': float(np.median(np.abs(diffs))) if diffs else np.nan,
                         'share_within_0.005': len(diffs) / len(pre)})
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(df.groupby('dataset').agg(batteries=('battery', 'count'), with_curves=('curve_file', 'sum'),
                                    pre_cycles=('pre_cycles', 'sum'), curve_cycles=('curve_cycles', 'sum'),
                                    median_abs_diff=('median_abs_diff', 'median'),
                                    matched_share=('share_within_0.005', 'median')).round(4).to_string())
    bad = df[(~df.curve_file) | (df['share_within_0.005'] < 0.9)]
    if len(bad):
        print('\nbatteries to inspect:\n', bad.head(20).to_string(index=False))
    df.to_csv(os.path.join(ROOT, 'alignment.csv'), index=False)


if __name__ == '__main__':
    main()
