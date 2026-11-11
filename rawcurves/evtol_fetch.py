'''
Fetch the CMU eVTOL battery dataset (Bills et al., Sci Data 2023; KiltHub DOI 10.1184/R1/14226830, CC BY 4.0) on
Kaggle and print the segment structure of one cell (inputs only: current, voltage, duration per segment; no capacity).

  python rawcurves/evtol_fetch.py --dest /kaggle/working/evtol
'''
import argparse
import json
import os
import time
import urllib.request
import numpy as np
import pandas as pd

API = 'https://api.figshare.com/v2/articles/14226830'


def get(url, path):
    for k in range(10):
        try:
            urllib.request.urlretrieve(url, path)
            return
        except Exception as e:
            print(f'  retry {k} {url}: {e}', flush=True)
            time.sleep(30 * (k + 1))
    raise RuntimeError(url)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default='/kaggle/working/evtol')
    args = ap.parse_args()
    os.makedirs(args.dest, exist_ok=True)
    files = json.load(urllib.request.urlopen(API, timeout=60))['files']
    for f in files:
        p = os.path.join(args.dest, f['name'])
        if not os.path.exists(p) or os.path.getsize(p) != f['size']:
            get(f['download_url'], p)
        print(f['name'], round(f['size'] / 1e6, 1), 'MB', flush=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 200)
    d = pd.read_csv(os.path.join(args.dest, 'VAH01.csv'))
    print(d.dtypes, d.shape)
    print('median dt (s):', np.median(np.diff(d.time_s.values[:20000])))
    seg = (d[['cycleNumber', 'Ns']].diff().abs().sum(axis=1) > 0).cumsum()
    g = d.groupby(seg).agg(cyc=('cycleNumber', 'first'), Ns=('Ns', 'first'), n=('time_s', 'size'),
                           dur=('time_s', lambda t: t.iloc[-1] - t.iloc[0]), i_med=('I_mA', 'median'),
                           i_min=('I_mA', 'min'), i_max=('I_mA', 'max'), v0=('Ecell_V', 'first'), v1=('Ecell_V', 'last'),
                           T=('Temperature__C', 'mean'))
    print('\n=== VAH01 segments, first 40 and around a capacity test (low-current long discharge)')
    print(g.head(40).round(2).to_string())
    slow = g[(g.i_med < 0) & (g.i_med > -1000) & (g.dur > 3600)]
    print('\nlong low-current discharge segments (candidate capacity tests):', len(slow))
    if len(slow):
        k = slow.index[min(1, len(slow) - 1)]
        print(g.loc[k - 6:k + 6].round(2).to_string())
    print('\nNs value counts:', d.Ns.value_counts().head(20).to_dict())


if __name__ == '__main__':
    main()
