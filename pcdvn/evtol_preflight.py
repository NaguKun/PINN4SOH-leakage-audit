'''
CMU eVTOL stitching confirmation, step 1: INPUTS-ONLY pre-flight (no label is read, computed or printed; the
extraction it reads, rawcurves/evtol_extract.py without --labels, contains none).

Rule fixed before this was run (task brief + research_notes/paper1/rwth_stitch_prereg.md P0):
  sample candidates = detected C/5 test discharges with >= 1 usable operational charge before them, the last one
                      ending <= 7 days before the test start; of several tests with no operational charge between
                      them only the first is kept (label-free superset of the samples).
  grids (NASA stitch_nasa.make_grid, leave-one-cell-out from the training cells' usable operational charges only):
                      raw axis lo = median start voltage, hi = min(median end-of-CC voltage, 4.19 V), 5 mV steps;
                      IR axis the same on V - I_cc R, R = causal running median (previous 200 charges) of the ohmic
                      jump (V_first - V_rest) / I_cc, valid 0.002 < R < 0.2 Ohm.
  memory              per increment, the most recent usable operational charge that covers it.
  extension           share of the grid increments covered by the memory but not by the last usable charge.
  P0 informative      share of samples with extension >= 0.20 is >= 0.50 (raw axis, primary). Else UNINFORMATIVE.
Also reported: distribution of charge start voltages within cells over life (quantiles, life terciles, drift).

  python pcdvn/evtol_preflight.py --data /kaggle/tmp/evtol --out results/evtol_stitch_preflight
'''
import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch_nasa as sn                      # make_grid, increments (unchanged)

RECENCY = 7 * 86400
R_LO, R_HI, R_WIN = 0.002, 0.2, 200
P0_EXT, P0_SHARE = 0.20, 0.50


def running_r(c):
    '''Causal per-charge resistance: median of the valid ohmic jumps of the previous R_WIN charges.'''
    r = (c['vfirst'] - c['vrest']) / c['i']
    r = np.where((r > R_LO) & (r < R_HI), r, np.nan)
    s = pd.Series(r).shift(1).rolling(R_WIN, min_periods=1).median().values
    fb = np.nanmedian(r[:20]) if np.isfinite(r[:20]).any() else 0.02
    return np.where(np.isfinite(s), s, fb), r


def load_cells(data):
    '''Usable operational charges per cell (time-sorted) with CC traces, and the detected test start times.'''
    cells = {}
    for f in sorted(glob.glob(os.path.join(data, 'VAH*.npz'))):
        d = dict(np.load(f))
        name = os.path.basename(f)[:-4]
        n = len(d['ch_t0'])
        starts = np.searchsorted(d['idx'], np.arange(n + 1))
        u = np.flatnonzero(d['ch_usable'])
        u = u[np.argsort(d['ch_t0'][u], kind='stable')]
        c = {k: d['ch_' + k][u].astype(float) for k in ['t0', 't1', 'i', 'vfirst', 'vrest', 'rest_s', 'vccend',
                                                        'vmax', 'qcc', 'qtot', 'temp']}
        c['v'] = [d['v'][starts[k]:starts[k + 1]].astype(float) for k in u]
        c['q'] = [d['q'][starts[k]:starts[k + 1]].astype(float) for k in u]
        c['R'], c['r_raw'] = running_r(c)
        c['tests'] = np.sort(d['test_t0'].astype(float))
        c['n_ex'] = len(d['ex_t0'])
        c['n_ex_test'] = int((d['ex_why'] == 1).sum())
        c['ex_t0'] = d['ex_t0']
        c['labels'] = {k: d[k] for k in ['test_cap_ah', 'test_vend', 'test_imed', 'test_prev_vmax'] if k in d}
        cells[name] = c
    return cells


def samples(cells):
    '''Label-free sample candidates: (cell, test number, test start, index of the last usable charge).'''
    rows = []
    for name, c in cells.items():
        prev_k = None
        for j, t in enumerate(c['tests']):
            k = int(np.searchsorted(c['t1'], t)) - 1          # charges ending before the test start
            if k < 0 or t - c['t1'][k] > RECENCY:
                continue
            if prev_k is not None and k == prev_k:            # no operational charge since the previous kept test
                continue
            prev_k = k
            rows.append({'cell': name, 'j': j, 't_test': t, 'k': k})
    return pd.DataFrame(rows)


def grid_raw(cells, names):
    return sn.make_grid(np.concatenate([cells[n]['vfirst'] for n in names]),
                        np.concatenate([cells[n]['vccend'] for n in names]))


def grid_ir(cells, names):
    return sn.make_grid(np.concatenate([cells[n]['vfirst'] - cells[n]['i'] * cells[n]['R'] for n in names]),
                        np.concatenate([cells[n]['vccend'] - cells[n]['i'] * cells[n]['R'] for n in names]))


def incs(c, grid, ir):
    '''Increments of every usable charge of a cell on `grid` (raw or IR axis).'''
    out = np.full((len(c['t0']), len(grid) - 1), np.nan)
    for k in range(len(c['t0'])):
        v = c['v'][k] - (c['i'][k] * c['R'][k] if ir else 0.0)
        if len(v) >= 2:
            out[k] = sn.increments(v, c['q'][k], grid)
    return out


def memory_states(inc, t, ks):
    '''Stitched memory (values, last-seen time) after charge k for every k in ks (ascending).'''
    mem = np.full(inc.shape[1], np.nan)
    seen = np.full(inc.shape[1], np.nan)
    out, kk = {}, 0
    for k in range(inc.shape[0]):
        ok = np.isfinite(inc[k])
        mem[ok] = inc[k][ok]
        seen[ok] = t[k]
        while kk < len(ks) and ks[kk] == k:
            out[k] = (mem.copy(), seen.copy())
            kk += 1
    return out


def extension(cells, S, gfun, ir):
    ext, lastcov, memcov = np.full(len(S), np.nan), np.full(len(S), np.nan), np.full(len(S), np.nan)
    names = sorted(cells)
    for name in S.cell.unique():
        g = gfun(cells, [n for n in names if n != name])
        if g is None:
            continue
        rows = np.flatnonzero(S.cell.values == name)
        inc = incs(cells[name], g, ir)
        ks = sorted(set(S.k.values[rows]))
        ms = memory_states(inc, cells[name]['t1'], ks)
        for r in rows:
            k = S.k.values[r]
            last, mem = np.isfinite(inc[k]), np.isfinite(ms[k][0])
            ext[r], lastcov[r], memcov[r] = (mem & ~last).mean(), last.mean(), mem.mean()
    return ext, lastcov, memcov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/kaggle/tmp/evtol')
    ap.add_argument('--out', default='results/evtol_stitch_preflight')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cells = load_cells(a.data)
    assert not any(c['labels'] for c in cells.values()), 'pre-flight must run on a label-free extraction'
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 100)
    # start-voltage distribution within cells over life (inputs only)
    cr = []
    for name, c in cells.items():
        v0, n = c['vfirst'], len(c['vfirst'])
        ter = [np.median(x) if len(x) else np.nan for x in np.array_split(v0, 3)] if n else [np.nan] * 3
        rho = pd.Series(v0).corr(pd.Series(np.arange(n)), method='spearman') if n > 2 else np.nan
        dv = np.abs(np.diff(v0))
        cr.append({'cell': name, 'n_usable': n, 'n_excluded': c['n_ex'], 'n_excl_adjacent_test': c['n_ex_test'],
                   'n_tests': len(c['tests']), 'v0_p05': np.percentile(v0, 5) if n else np.nan,
                   'v0_p10': np.percentile(v0, 10) if n else np.nan, 'v0_p50': np.median(v0) if n else np.nan,
                   'v0_p90': np.percentile(v0, 90) if n else np.nan, 'v0_p95': np.percentile(v0, 95) if n else np.nan,
                   'v0_iqr': np.subtract(*np.percentile(v0, [75, 25])) if n else np.nan,
                   'v0_early': ter[0], 'v0_mid': ter[1], 'v0_late': ter[2], 'v0_spearman_vs_index': rho,
                   'v0_median_abs_step': np.median(dv) if len(dv) else np.nan,
                   'vrest_p50': np.nanmedian(c['vrest']) if n else np.nan,
                   'rest_s_p50': np.nanmedian(c['rest_s']) if n else np.nan,
                   'vccend_p50': np.median(c['vccend']) if n else np.nan, 'i_p50': np.median(c['i']) if n else np.nan,
                   'temp_p50': np.nanmedian(c['temp']) if n else np.nan,
                   'R_raw_p50': np.nanmedian(c['r_raw']) if n else np.nan,
                   'R_valid_share': np.isfinite(c['r_raw']).mean() if n else np.nan})
    cr = pd.DataFrame(cr)
    S = samples(cells)
    S = S[S.cell.isin(cr.cell[cr.n_usable > 0])].reset_index(drop=True)
    for ax, gf, ir in (('raw', grid_raw, False), ('ir', grid_ir, True)):
        e, l, m = extension(cells, S, gf, ir)
        S[f'ext_{ax}'], S[f'lastcov_{ax}'], S[f'memcov_{ax}'] = e, l, m
    S['last_v0'] = [cells[c]['vfirst'][k] for c, k in zip(S.cell, S.k)]
    S['days_since_last'] = [(t - cells[c]['t1'][k]) / 86400 for c, t, k in zip(S.cell, S.t_test, S.k)]
    S['n_charges_before'] = S.k + 1
    g_all = grid_raw(cells, sorted(cells))
    gi_all = grid_ir(cells, sorted(cells))
    print('=== cells (inputs only; usable operational charges)')
    print(cr.round(3).to_string(index=False))
    print(f'\nall-cell grids: raw {g_all[0]:.3f}-{g_all[-1]:.3f} V ({len(g_all) - 1} increments), '
          f'IR {gi_all[0]:.3f}-{gi_all[-1]:.3f} V' if g_all is not None and gi_all is not None else 'grid missing')
    by = S.groupby('cell').agg(n=('j', 'size'), ext_raw=('ext_raw', 'mean'), ext_ir=('ext_ir', 'mean'),
                               share20_raw=('ext_raw', lambda x: (x >= P0_EXT).mean()),
                               lastcov_raw=('lastcov_raw', 'mean'), memcov_raw=('memcov_raw', 'mean'))
    print('\n=== samples per cell (inputs only)')
    print(by.round(3).to_string())
    res = {'n_cells': int(S.cell.nunique()), 'n_samples': int(len(S))}
    for ax in ('raw', 'ir'):
        x = S[f'ext_{ax}'].dropna()
        res[f'P0_share_{ax}'] = float((x >= P0_EXT).mean()) if len(x) else np.nan
        res[f'ext_mean_{ax}'] = float(x.mean()) if len(x) else np.nan
        res[f'ext_median_{ax}'] = float(x.median()) if len(x) else np.nan
        res[f'ext_any_{ax}'] = float((x > 0).mean()) if len(x) else np.nan
        res[f'lastcov_mean_{ax}'] = float(S[f'lastcov_{ax}'].mean())
        res[f'memcov_mean_{ax}'] = float(S[f'memcov_{ax}'].mean())
    res['within_cell_v0_iqr_median'] = float(cr.v0_iqr.median())
    res['within_cell_v0_p90_p10_median'] = float((cr.v0_p90 - cr.v0_p10).median())
    res['grid_raw_all'] = [float(g_all[0]), float(g_all[-1])] if g_all is not None else None
    res['P0_pass'] = bool(res['P0_share_raw'] >= P0_SHARE)
    res['verdict_step1'] = 'INFORMATIVE' if res['P0_pass'] else 'UNINFORMATIVE'
    print('\n=== P0 (inputs only): share of samples where the memory covers >= 20 % of the grid beyond the last charge')
    print(json.dumps(res, indent=1))
    cr.to_csv(os.path.join(a.out, 'preflight_cells.csv'), index=False)
    S.to_csv(os.path.join(a.out, 'preflight_samples.csv'), index=False)
    json.dump(res, open(os.path.join(a.out, 'preflight.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
