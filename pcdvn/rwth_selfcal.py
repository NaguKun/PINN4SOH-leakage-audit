'''
Stage SC: pre-registered test of self-calibrating stitching (pcdvn/selfcal.py) on the RWTH home-storage field data
(Figgener et al. 2024). Pre-registration: research_notes/paper1/selfcal_prereg.md (fixed before this file was run on the
field data); thresholds below are copied from it. Input: the output of rawcurves/rwth_extract.py (kernel
pinn4soh-rwth-extract, rwth.zip), exactly as pcdvn/rwth_stitch.py.

Samples, labels, reference test, sample filter, raw / IR axes, self-referenced estimators, one-coefficient maps, time /
thr trends, carry, metric and statistics are those of pcdvn/rwth_stitch.py (imported, not modified). Added: a third
voltage axis 'sc', the self-calibrated axis U = V - eta(I/C_nom, T_housing) of pcdvn/selfcal.py, fitted per system,
label-free and causally from overlapping operational charges (prior / ridge centre: the IR axis of rwth_stitch.py), with
its own grid, reference curve and usable flags built by the same rules as the raw and IR axes; and the estimators
current-sc, hist-sc, hist-w-sc, stitch-sc and the one-coefficient maps stitch-sc-lin, hist-w-sc-lin.

  python pcdvn/rwth_selfcal.py --data /kaggle/tmp/rwth --out results/rwth_selfcal
'''
import argparse
import glob
import json
import os
import sys
import time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rwth_stitch as rs                                              # noqa: E402
import selfcal as sc                                                  # noqa: E402

# pre-registered thresholds (selfcal_prereg.md section 6)
H1_MAX, H1_WINS = 0.85, 2 / 3
H2_MAX = 0.85
T_MAX = 1.00
C0_WINS = 2 / 3
WIN_EST = ['current', 'hist', 'hist-w', 'stitch']
AXES = {'raw': '', 'ir': '-ir', 'sc': '-sc'}
METHODS = ([e + suf for suf in AXES.values() for e in WIN_EST] +
           ['stitch-lin', 'hist-w-lin', 'stitch-sc-lin', 'hist-w-sc-lin', 'time', 'thr', 'carry', 'nofade'])


def traces(s):
    '''Operational charges of a system in the order of rwth_stitch.load_system (re-derived and checked).'''
    d = s['d']
    seg = pd.DataFrame({k[4:]: d[k] for k in d if k.startswith('seg_')})
    off = d['ch_off']
    excl = np.zeros(len(seg), bool)
    for w in s['win']:
        excl |= (seg.t1.values > w['t_cut']) & (seg.t0.values < w['t_test'] + rs.AFTER)
    op = np.flatnonzero(~excl)
    op = op[np.argsort(seg.t1.values[op], kind='stable')]
    assert np.array_equal(seg.t1.values[op].astype(float), s['t1']), 'charge order differs from rwth_stitch'
    tr = []
    for j in op:
        a, z = off[j], off[j + 1]
        T = d['ch_temp'][a:z].astype(float) if 'ch_temp' in d else None
        tr.append({'v': d['ch_v'][a:z].astype(float), 'x': d['ch_i'][a:z].astype(float) / s['c_nom'],
                   'q': d['ch_q'][a:z].astype(float), 'T': T})
    if any(p['T'] is None or not np.isfinite(p['T']).any() for p in tr):
        allT = np.concatenate([p['T'] for p in tr if p['T'] is not None]) if any(p['T'] is not None for p in tr) else []
        med = np.nanmedian(allT) if len(allT) and np.isfinite(allT).any() else sc.T_REF
        for p in tr:
            if p['T'] is None or not np.isfinite(p['T']).any():
                p['T'] = np.full(len(p['v']), med)
    rr = rs.r_running(seg.r_jump.values[op].astype(float))
    return tr, seg.t0.values[op].astype(float), rr


def add_axis(s, ax, vv, qq):
    '''Grid, increments, latest-cover index, reference and usable flags of one axis (the rules of load_system).'''
    before0 = s['t1'] <= s['win'][0]['t_cut']
    has = np.array([x is not None for x in vv])
    v0 = np.array([x[0] for x, b in zip(vv, before0) if x is not None and b])
    v1 = np.array([x.max() for x, b in zip(vv, before0) if x is not None and b])
    grid, why = rs.make_grid(v0, v1)
    s[f'grid_{ax}'] = grid
    if grid is None:
        s['note'][ax] = why
        return
    inc = np.full((len(vv), len(grid) - 1), np.nan)
    for j in np.flatnonzero(has):
        inc[j] = rs.increments(vv[j], qq[j], grid)
    s[f'inc_{ax}'] = inc
    ff = np.where(np.isfinite(inc), np.arange(len(vv))[:, None], -1)
    s[f'ff_{ax}'] = np.maximum.accumulate(ff, axis=0)
    k0 = np.searchsorted(s['t1'], s['win'][0]['t_cut'], side='right') - 1
    s[f'ref_{ax}'] = rs.memory(s, ax, k0)[0]
    ref = s[f'ref_{ax}']
    cov = np.isfinite(inc) & np.isfinite(ref)[None, :]
    share = np.where(cov, ref[None, :], 0).sum(1) / np.nansum(ref) if np.nansum(ref) > 0 else np.zeros(len(vv))
    s[f'usable_{ax}'] = (cov.sum(1) >= 2) & (share >= rs.MIN_SHARE)


def load_one(spec):
    path, tests = spec
    t0 = time.time()
    s = rs.load_system(path, tests)
    tr, t_start, rr = traces(s)
    theta, fits = sc.calibrate(tr, t_start, s['t1'], rr, s['c_nom'])
    u = [sc.corrected_v(p, th) for p, th in zip(tr, theta)]
    add_axis(s, 'sc', u, [p['q'] for p in tr])
    summ = sc.summarize(fits)
    summ.update({'sid': s['sid'], 'n_charges': len(tr), 'share_corrected': float(np.mean([x is not None for x in u])),
                 'seconds': round(time.time() - t0, 1),
                 'sc_lo': float(s['grid_sc'][0]) if s.get('grid_sc') is not None else np.nan,
                 'sc_hi': float(s['grid_sc'][-1]) if s.get('grid_sc') is not None else np.nan,
                 'note_sc': s['note'].get('sc', '')})
    s['fits'] = fits
    s['d'] = {k: v for k, v in s['d'].items() if not k.startswith('ch_')}     # traces are no longer needed
    print(f'  system {s["sid"]}: {summ}', flush=True)
    return s, summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='results/rwth')
    ap.add_argument('--out', default='results/rwth_selfcal')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--boot', type=int, default=10000)
    args = ap.parse_args()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 60)
    os.makedirs(args.out, exist_ok=True)
    if not os.path.isdir(args.data):
        z = glob.glob('/kaggle/input/**/rwth.zip', recursive=True)
        dirs = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/systems.csv', recursive=True)]
        if z:
            import zipfile
            zipfile.ZipFile(z[0]).extractall(args.data)
        elif dirs:
            args.data = dirs[0]
        else:
            sys.exit(f'no data: {args.data} does not exist and no rwth.zip / systems.csv under /kaggle/input')
    if not os.path.exists(os.path.join(args.data, 'tests.csv')):
        hit = glob.glob(os.path.join(args.data, '**', 'tests.csv'), recursive=True)
        args.data = os.path.dirname(hit[0])
    t_start = time.time()
    tests = pd.read_csv(os.path.join(args.data, 'tests.csv'))
    meta = pd.read_csv(os.path.join(args.data, 'systems.csv'))
    specs = [(os.path.join(args.data, f'sys{sid:02d}.npz'), tests) for sid in rs.SET_P + rs.SET_L
             if os.path.exists(os.path.join(args.data, f'sys{sid:02d}.npz'))]
    specs.sort(key=lambda x: -os.path.getsize(x[0]))
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(args.jobs) as pool:
            res = pool.map(load_one, specs, chunksize=1)
    else:
        res = [load_one(sp) for sp in specs]
    SYS = {s['sid']: s for s, _ in res}
    rs.SYS.update(SYS)
    cal = pd.DataFrame([x for _, x in res]).sort_values('sid')
    cal['set'] = np.where(cal.sid.isin(rs.SET_P), 'P', 'L')
    cal.to_csv(os.path.join(args.out, 'calibration.csv'), index=False)
    json.dump([{'sid': sid, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}}
               for sid, s in SYS.items() for f in s['fits']], open(os.path.join(args.out, 'fits.json'), 'w'),
              default=float)
    print(f'\nloaded and calibrated {len(SYS)} systems in {time.time() - t_start:.0f} s')
    print('\n=== self-calibration (label-free): fitted blocks, median theta (a V/C, b V/C^2, k 1/K), out-of-sample pair '
          'mismatch of the fit vs the IR axis and the raw axis')
    print(cal.round(4).to_string(index=False), flush=True)
    # C0 (label-free mechanism check), set P
    cp = cal[(cal.set == 'P') & cal.oos_sc_ir.notna()]
    c0_wins = int((cp.oos_sc_ir < 1).sum())
    c0_need = int(np.ceil(C0_WINS * len(cp) - 1e-9))
    c0 = bool(len(cp) and c0_wins >= c0_need)
    print(f'C0 (label-free): out-of-sample mismatch sc < IR in {c0_wins}/{len(cp)} P systems (>= {c0_need}) -> '
          f'{"PASS" if c0 else "FAIL"}; median ratio sc/IR {cp.oos_sc_ir.median():.3f}, sc/raw '
          f'{cp.oos_sc_raw.median():.3f}', flush=True)

    # ---------------- inputs only: per test, all three axes (as rwth_stitch.main)
    rows = []
    for sid, s in SYS.items():
        for w in s['win']:
            rr, diag = rs.ratios_at(s, 'raw', w['t_cut'])
            out = {'sid': sid, 'set': 'P' if sid in rs.SET_P else 'L', 'test': w['test'],
                   'date': pd.to_datetime(w['t_test'], unit='s').strftime('%Y-%m-%d'), **diag, **rr}
            for ax in ('ir', 'sc'):
                ra, dg = rs.ratios_at(s, ax, w['t_cut'])
                out.update({f'{k}-{ax}': v for k, v in ra.items()})
                if ax == 'sc':
                    out.update({'ext_frac_sc': dg.get('ext_frac', np.nan), 'mem_span_d_sc': dg.get('mem_span_d', np.nan)})
            rows.append(out)
    S = pd.DataFrame(rows)
    if 'last_age_h' not in S:
        S['last_age_h'] = np.nan
    S['filter_ok'] = S.last_age_h.notna() & (S.last_age_h * 3600 <= rs.MAX_AGE)
    pre = S[(S.test > 0) & S.filter_ok]
    print('\n=== informativeness (inputs only; reported): share of later tests whose memory extends the last usable '
          f'charge by >= {rs.P0_EXT:.0%} of the grid, raw and sc axes')
    print(pre.groupby('set').agg(raw=('ext_frac', lambda x: float((x >= rs.P0_EXT).mean())),
                                 sc=('ext_frac_sc', lambda x: float((x >= rs.P0_EXT).mean()))).round(3).to_string())

    # ---------------- labels, reference, samples (as rwth_stitch.main)
    labs = []
    for sid, s in SYS.items():
        for w in s['win']:
            cap, why = rs.label(s, w, s['grid_raw'][-1] if s['grid_raw'] is not None else None)
            labs.append({'sid': sid, 'test': w['test'], 'cap': cap, 'status': why})
    S = S.merge(pd.DataFrame(labs), on=['sid', 'test'])
    print('\n=== label validity (counts)')
    print(S.groupby(['set', 'status']).size().to_string())
    S['ok'] = S.cap.notna() & S.filter_ok
    ref = S[S.ok].sort_values('test').groupby('sid').first()
    S['ref_test'] = S.sid.map(ref.test)
    S['y'] = S.cap / S.sid.map(ref.cap)
    S['is_sample'] = S.ok & S.ref_test.notna() & (S.test > S.ref_test)

    def efc(sid, t):
        s = SYS[sid]
        return float(s['ah_chg'][s['day'] * 86400 < t].sum()) / s['c_nom']
    cut_of = {(sid, w['test']): w['t_cut'] for sid, s in SYS.items() for w in s['win']}
    D = []
    for sid, g in S.groupby('sid'):
        if g.ref_test.isna().all():
            continue
        rt = int(g.ref_test.iloc[0])
        r0 = g[g.test == rt].iloc[0]
        t_ref = cut_of[(sid, rt)]
        prev_y = 1.0
        for _, r in g.sort_values('test').iterrows():
            if not r.is_sample:
                continue
            row = {'sid': sid, 'set': r.set, 'test': r.test, 'date': r.date, 'y': r.y,
                   'dt_y': (cut_of[(sid, r.test)] - t_ref) / 86400 / 365.25,
                   'defc': efc(sid, cut_of[(sid, r.test)]) - efc(sid, t_ref), 'carry': prev_y, 'nofade': 1.0}
            for e in [m for m in METHODS if any(m == x + suf for suf in AXES.values() for x in WIN_EST)]:
                row[e] = r[e] / r0[e] if np.isfinite(r[e]) and np.isfinite(r0[e]) and r0[e] > 0 else np.nan
            D.append(row)
            prev_y = r.y
    D = pd.DataFrame(D)
    n_p = D[D.set == 'P'].sid.nunique()
    print(f'\nsamples: {len(D)} later tests in {D.sid.nunique()} systems; set P {int((D.set == "P").sum())} samples in '
          f'{n_p} systems', flush=True)
    g0 = bool(n_p >= rs.G0_SYS and (D.set == 'P').sum() >= rs.G0_N)

    # ---------------- LOSO one-coefficient maps and trends (as rwth_stitch.main)
    for e, base in (('stitch-lin', 'stitch'), ('hist-w-lin', 'hist-w'), ('stitch-sc-lin', 'stitch-sc'),
                    ('hist-w-sc-lin', 'hist-w-sc')):
        D[e] = np.nan
        D['_x'] = D[base] - 1
        D['_t'] = D.y - 1
        for sid in D.sid.unique():
            st = D.set[D.sid == sid].iloc[0]
            beta = rs.loso_slope(D[D.set == st], '_x', '_t', sid)
            m = D.sid == sid
            D.loc[m, e] = 1 + beta * D.loc[m, '_x']
    D['_t'] = 1 - D.y
    for e, x in (('time', 'dt_y'), ('thr', 'defc')):
        D[e] = np.nan
        for sid in D.sid.unique():
            st = D.set[D.sid == sid].iloc[0]
            alpha = rs.loso_slope(D[D.set == st], x, '_t', sid)
            m = D.sid == sid
            D.loc[m, e] = 1 - alpha * D.loc[m, x]
    D = D.drop(columns=['_x', '_t'])
    D.to_csv(os.path.join(args.out, 'predictions.csv'), index=False)
    S.drop(columns=['cap', 'y']).to_csv(os.path.join(args.out, 'samples.csv'), index=False)

    # ---------------- errors and ratios
    long = D.melt(id_vars=['sid', 'set', 'test', 'y'], value_vars=METHODS, var_name='method', value_name='p')
    long['se'] = (long.p - long.y) ** 2
    sr = long.groupby(['set', 'sid', 'method']).agg(rmse=('se', lambda x: np.sqrt(x.mean()) * 100),
                                                    n=('p', lambda x: int(x.notna().sum()))).reset_index()
    sr.loc[sr.n == 0, 'rmse'] = np.nan
    sr.to_csv(os.path.join(args.out, 'systems_rmse.csv'), index=False)
    tab = sr.pivot_table(index=['set', 'sid'], columns='method', values='rmse').reindex(columns=METHODS)
    tab['n'] = D.groupby(['set', 'sid']).size()
    print('\n=== per-system RMSE x100 (pp of the first-test capacity)')
    print(tab.round(2).to_string())
    print('-- mean over systems')
    print(tab.groupby('set').mean().round(2).to_string())
    pairs = [('stitch-sc', 'hist-w-sc'), ('stitch-sc', 'stitch'), ('stitch-sc', 'time'),
             ('stitch-sc', 'hist-sc'), ('stitch-sc', 'current-sc'), ('stitch-sc', 'stitch-ir'),
             ('stitch-sc', 'hist-w'), ('hist-w-sc', 'hist-w'), ('hist-w-sc', 'hist-w-ir'), ('stitch-ir', 'hist-w-ir'),
             ('stitch', 'hist-w'), ('hist-w-sc', 'time'), ('hist-sc', 'time'), ('current-sc', 'time'),
             ('stitch-sc-lin', 'time'), ('hist-w-sc-lin', 'time'), ('stitch-sc-lin', 'hist-w-sc-lin'),
             ('time', 'nofade'), ('stitch-sc', 'nofade')]
    rr = []
    for st in ('P', 'L'):
        sub = D[D.set == st]
        for num, den in pairs:
            rr.append({**rs.pair(sub, num, den, args.boot), 'set': st})
    rr = pd.DataFrame(rr)
    rr.to_csv(os.path.join(args.out, 'ratios.csv'), index=False)
    print('\n=== ratios: geometric mean over systems of per-system RMSE ratios, 95% bootstrap CI over systems')
    print(rr.round(3).to_string(index=False))

    def get(num, den, st='P'):
        return rr[(rr.num == num) & (rr.den == den) & (rr.set == st)].iloc[0].to_dict()
    h1, h2, tt = get('stitch-sc', 'hist-w-sc'), get('stitch-sc', 'stitch'), get('stitch-sc', 'time')
    need = int(np.ceil(H1_WINS * h1['n_sys'] - 1e-9))
    v = {'G0': g0, 'C0': c0,
         'H1': bool(h1['n_sys'] > 0 and h1['ratio'] <= H1_MAX and h1['hi'] < 1 and h1['better'] >= need),
         'H2': bool(h2['n_sys'] > 0 and h2['ratio'] <= H2_MAX and h2['hi'] < 1),
         'T': bool(tt['n_sys'] > 0 and tt['ratio'] <= T_MAX and tt['hi'] < 1)}
    if not g0:
        verdict = 'INSUFFICIENT'
    elif v['H1'] and v['H2']:
        verdict = 'POSITIVE'
    elif v['H1'] or v['H2']:
        verdict = 'PARTIAL (' + ('H1' if v['H1'] else 'H2') + ' only)'
    else:
        verdict = 'NULL'
    ok = lambda b: 'PASS' if b else 'FAIL'                                  # noqa: E731
    mean_p = tab.loc['P'].mean() if 'P' in tab.index.get_level_values(0) else pd.Series(dtype=float)
    print('\n=== GO / NO-GO (pre-registered: research_notes/paper1/selfcal_prereg.md)')
    print(f'  G0 sufficiency: set P {n_p} systems, {int((D.set == "P").sum())} samples -> {ok(g0)}')
    print(f'  C0 mechanism (label-free): {c0_wins}/{len(cp)} systems -> {ok(c0)}')
    print(f'  H1 primary  P {rs.fmt(h1)} (<= {H1_MAX}, CI hi < 1, wins >= {need}) -> {ok(v["H1"])}')
    print(f'  H2          P {rs.fmt(h2)} (<= {H2_MAX}, CI hi < 1) -> {ok(v["H2"])}')
    print(f'  T  field    P {rs.fmt(tt)} (<= {T_MAX}, CI hi < 1) -> {ok(v["T"])}')
    for num, den in (('hist-w-sc', 'time'), ('hist-sc', 'time'), ('current-sc', 'time'), ('stitch-sc-lin', 'time'),
                     ('hist-w-sc-lin', 'time'), ('stitch-sc', 'stitch-ir'), ('hist-w-sc', 'hist-w')):
        print(f'  reported: P {rs.fmt(get(num, den))}')
    for num, den in (('stitch-sc', 'hist-w-sc'), ('stitch-sc', 'stitch'), ('stitch-sc', 'time')):
        print(f'  reported: L (LFP) {rs.fmt(get(num, den, "L"))}')
    print('  absolute (mean over P systems, pp): ' + ', '.join(f'{m} {mean_p.get(m, np.nan):.1f}' for m in METHODS))
    print(f'  VERDICT: {verdict}; field usefulness (T): {ok(v["T"])}', v)
    json.dump({'verdict': verdict, 'gates': v, 'H1': h1, 'H2': h2, 'T': tt, 'C0_wins': c0_wins, 'C0_n': len(cp),
               'n_samples': len(D), 'n_systems_P': n_p, 'mean_rmse_P': mean_p.to_dict()},
              open(os.path.join(args.out, 'verdict.json'), 'w'), indent=1, default=str)
    print(f'done in {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':
    main()
