'''
Stage PI11: second clean-dataset (third overall) test of the frozen rest-anchored estimators on WMG first-life LG M50
(research_notes/paper1/pi11_prereg.md incl. amendment A1: run although the 150-candidate size bar is not met, always labelled
"underpowered by the pre-specified size bar"). Thin copy of pcdvn/pi4_third.py (frozen, not edited); differences: per-sample
conditions (a cell that changes condition mid-life carries the condition of each sample's own history window), LCO folds that
hold out every cell having a sample of the held-out condition (strict: such a cell is never in a training set of that fold;
only the samples of the held-out condition are scored), the size gate split into condition / cell count (hard) and candidate
count (flag), and the verdict flag.
Stage PI4T: third-dataset test of the frozen rest-anchored estimators (research_notes/paper1/pi4_third_prereg.md).
PRIMARY pi4-dlc (pcdvn/pi3.py, frozen), SECONDARY pi2-com (= pi3 arm pi2-repro: the pi2-com committee on the pi2
features without guards, which reproduced kshift.run_fold pi2-com exactly, pi3_prereg.md A0). Baselines = the five
kit_stitch GB estimators (+ thr, carry reported). Data = the KIT-format extraction of rawcurves/far_extract_kit.py.
This file adds only: hash checks, the inputs-only feasibility (prereg §1-§2), folds (LCO = leave-one-group-out,
ID = 5-fold by cell; pi2_confirm.fold_specs), evaluation and the gate (prereg §5-§6). Nothing in the frozen files
is edited.

  python pcdvn/pi11_third.py --data /kaggle/tmp/wmgkit --out results/pi11_third --jobs 4
'''
import argparse
import hashlib
import json
import os
import sys
import time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pi3 as P3                                                      # noqa: E402
import pi2_confirm as PC                                              # noqa: E402
import kit_stitch as ks                                               # noqa: E402
import kshift as K                                                    # noqa: E402
from kshift_eval import cond_table, gmean, ratio                      # noqa: E402

FROZEN = {'pi3.py': '3cf6f8a4b22e6b75', 'kshift.py': '7d90de0b8ae20569', 'kit_stitch.py': '40b6ac9e38f0e7b9',
          'kshift_eval.py': '094fb7d6c41dd7f9', 'pi2_confirm.py': 'f7fb56d868bdc745'}
BASE = ['current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
RUN_ARMS = ['pi4-dlc', 'pi2-repro']
PRIMARY, SECONDARY = 'pi4-dlc', 'pi2-com'
GATE_MAX, ID_MAX = 0.85, 1.05
F_SHARE, F_N, F_COND, F_CELLS, F_REF = 0.70, 150, 6, 12, 15


def cu_conditions(data):
    '''cu.csv sorted by time per cell with the per-test condition (inputs only: the cond column is a rate pair).'''
    cu = pd.read_csv(os.path.join(data, 'cu.csv'))
    return cu.sort_values(['cell', 't']).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- feasibility
def feasibility(data):
    '''Inputs only (prereg §1, §3): rests, CV termination, sample candidates per condition, size, reference charges.'''
    cells = pd.read_csv(os.path.join(data, 'cells.csv'))
    cu = cu_conditions(data)
    reg_all, cand, ref = [], [], {}
    for _, c in cells.iterrows():
        d = dict(np.load(os.path.join(data, f'{c.cell}.npz')))
        cond = d['cond']
        r = np.flatnonzero(cond == 1)
        r = r[np.argsort(d['t1'][r], kind='stable')]
        f1 = (d['rest_s'][r] >= 240) & (d['post_s'][r] >= 240)
        f2 = (d['i_end'][r] <= 0.3) & (np.abs(d['v_end'][r] - c.v_cv) <= 0.03)
        ok = f1 & f2 & np.isfinite(d['r30'][r])
        reg_all.append(pd.DataFrame({'cell': c.cell, 'f1': f1, 'f2': f2, 'ok': ok, 'rest_s': d['rest_s'][r],
                                     'post_s': d['post_s'][r], 'i_end': d['i_end'][r]}))
        u = cu[cu.cell == c.cell].reset_index(drop=True)
        t1 = d['t1'][r]
        for j in range(1, len(u)):
            k = int(np.searchsorted(t1, u.t[j], side='left')) - 1
            if k < 0 or t1[k] < u.t[j] - ks.WINDOW or abs(d['temp'][r][k] - c.temp) > 8:
                continue
            cand.append({'cell': c.cell, 'group': u.cond[j], 'j': j, 'ok': bool(ok[k]), 'f1f2': bool(f1[k] and f2[k])})
        q2 = np.flatnonzero((cond == 2) & (d['q_total'] > 1.0))
        ref[c.cell] = int(sum(np.isfinite(d['q_ircw'][n]).sum() >= 10 for n in q2))
    reg = pd.concat(reg_all)
    cand = pd.DataFrame(cand)
    per_g = cand.groupby('group').size()
    # label-free group restriction (prereg §3 / pi4_third §1): conditions with F1 and F2 share at the candidates < 0.70 or < 2 candidates
    drop = sorted(g for g, d in cand.groupby('group') if d.f1f2.mean() < F_SHARE or len(d) < 2)
    kc = cand[~cand.group.isin(drop)]
    per_cell = kc.groupby('cell').size()
    per_gk = kc.groupby('group').size()
    n_cells = int((per_cell >= 1).sum())
    res = {'F1_share': float(reg.f1.mean()), 'F2_share': float(reg.f2.mean()), 'F3_share': float(kc.ok.mean()),
           'n_candidates_all': int(len(cand)), 'n_candidates': int(len(kc)), 'n_cells': n_cells,
           'n_cond_ge2': int((per_gk >= 2).sum()), 'dropped_conditions': drop,
           'F5_cells': int(sum(v >= 3 for v in ref.values())), 'n_regular': int(len(reg)),
           'rest_pre_s_q': reg.rest_s.quantile([.05, .5, .95]).round(0).tolist(),
           'rest_post_s_q': reg.post_s.quantile([.05, .5, .95]).round(0).tolist(),
           'i_end_q': reg.i_end.quantile([.05, .5, .95]).round(3).tolist(),
           'candidates_per_group': per_gk.to_dict(), 'checkup_charges_per_cell': ref}
    g = {'F1': res['F1_share'] >= F_SHARE, 'F2': res['F2_share'] >= F_SHARE, 'F3': res['F3_share'] >= F_SHARE,
         'size_cond_cells': res['n_cond_ge2'] >= F_COND and n_cells >= F_CELLS,
         'F5': res['F5_cells'] >= min(F_REF, n_cells)}
    res['gates'] = g
    res['pass'] = bool(all(g.values()))
    res['underpowered'] = bool(res['n_candidates'] < F_N)       # amendment A1: size bar of 150 candidates not met -> flag, not stop
    print('\n=== FEASIBILITY on the extraction (inputs only, prereg §1; amendment A1)')
    print(json.dumps(res, indent=1, default=str))
    print(reg.groupby('cell').agg(n=('ok', 'size'), f1=('f1', 'mean'), f2=('f2', 'mean'), ok=('ok', 'mean'),
                                  rest_pre=('rest_s', 'median'), rest_post=('post_s', 'median'),
                                  i_end=('i_end', 'median')).round(3).to_string())
    print(f'FEASIBILITY {"PASS" if res["pass"] else "FAIL -> UNINFORMATIVE"} {g}; candidates {res["n_candidates"]} vs bar {F_N}: '
          f'{"UNDERPOWERED by the pre-specified size bar" if res["underpowered"] else "bar met"}', flush=True)
    return res


def lco_specs(S):
    '''LCO over the sample conditions. Strict holdout: a cell with any sample of condition L is a test cell of fold L and is never in
    its training set (a cell may be a test cell in several folds; only samples of condition L are scored in fold L).'''
    cells = sorted(S.cell.unique())
    has = S.groupby('cond_id').cell.apply(lambda c: sorted(set(c)))
    return [('LCO', L, te, sorted(set(cells) - set(te))) for L, te in has.items()]


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/kaggle/tmp/wmgkit')
    ap.add_argument('--out', default='results/pi11_third')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--feas_only', action='store_true')
    ap.add_argument('--limit_folds', type=int, default=0, help='smoke test: run only this many folds')
    args = ap.parse_args()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 400)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    for f, h in FROZEN.items():
        got = hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()[:16]
        assert got == h, f'{f} differs from the frozen version ({got} != {h})'
    me = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    adp = os.path.join(HERE, '..', 'rawcurves', 'wmg_extract_kit.py')
    print('frozen code hashes verified:', FROZEN, '| pi11_third.py sha256', me, '| wmg_extract_kit.py sha256',
          hashlib.sha256(open(adp, 'rb').read()).hexdigest() if os.path.exists(adp) else 'n/a', flush=True)
    feas = feasibility(args.data)
    json.dump(feas, open(os.path.join(args.out, 'feasibility.json'), 'w'), indent=1, default=str)
    cu = pd.read_csv(os.path.join(args.data, 'cu.csv'))
    synthetic = bool(cu.synthetic.astype(int).any())
    if args.feas_only or (not feas['pass'] and not synthetic):
        print('stop: feasibility only' if args.feas_only else 'stop: UNINFORMATIVE')
        return
    print(f'\nlabels: {"SYNTHETIC placeholder (dry run, numbers meaningless)" if synthetic else "REAL"}', flush=True)

    S, K.GRID = ks.load(args.data)
    K.S = S.reset_index(drop=True)
    K.A = dict(ks.A)
    PC.load_extras_evtol(args.data)          # check-up charges = cond 2 with q_total > 1 (3-Ah units), any current
    cu = cu_conditions(args.data)          # sample condition = the test's own history window (cu.csv `cond`); j = rank of the test in time
    cmap = {(c, j): x for c, g in cu.groupby('cell') for j, x in enumerate(g.cond.values)}
    K.S['cond_id'] = [cmap[(c, j)] for c, j in zip(K.S.cell.values, K.S.j.values)]
    K.S['stratum'] = K.S.cond_id.str.split('_').str[0]       # charge-rate family (reported only)
    keep = ~K.S.cond_id.isin(feas['dropped_conditions']).values
    if not keep.all():                                       # label-free restriction (prereg §3); removes nothing in the scan
        K.A = {k: v[keep] for k, v in K.A.items()}
        K.S = K.S[keep].reset_index(drop=True)
    print(f'{len(K.S)} samples, {K.S.cell.nunique()} cells, {K.S.cond_id.nunique()} conditions; samples per '
          f'condition: {K.S.cond_id.value_counts().sort_index().to_dict()}; load {time.time() - t0:.0f} s', flush=True)
    specs = [(sp, f, te, tr, RUN_ARMS) for sp, f, te, tr in PC.fold_specs(K.S, {c: 'x' for c in K.S.cell.unique()})
             if sp == 'ID' and len(te) and len(tr)] + [(sp, f, te, tr, RUN_ARMS) for sp, f, te, tr in lco_specs(K.S)
                                                      if len(te) and len(tr)]
    if args.limit_folds:
        specs = specs[:args.limit_folds]
    for s in specs:
        print('fold', s[0], s[1], 'test', s[2], 'train', len(s[3]), flush=True)
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(args.jobs) as pool:
            res = pool.map(P3.run_fold, specs, chunksize=1)
    else:
        res = [P3.run_fold(s) for s in specs]
    infos = [r[1] for r in res]
    for i in infos:
        print('fold', {k: v for k, v in i.items() if k != 'phys_finite'}, flush=True)
    pred = pd.concat([r[0] for r in res], ignore_index=True).rename(columns={'pi2-repro': SECONDARY})
    pred['cond'] = pred.cond_id
    pred = pred[(pred.split != 'LCO') | (pred.fold == pred.cond_id)].reset_index(drop=True)   # LCO: score only the held-out condition
    pred.to_csv(os.path.join(args.out, 'predictions.csv'), index=False)
    json.dump({'pi11_third_sha256': me, 'folds': infos}, open(os.path.join(args.out, 'folds.json'), 'w'), indent=1,
              default=str)

    arms = [PRIMARY, SECONDARY]
    extra = ['thr', 'carry']
    methods = BASE + arms
    cr, ct = cond_table(pred, methods + extra)
    cr.to_csv(os.path.join(args.out, 'cells_rmse.csv'), index=False)
    ct.reset_index().to_csv(os.path.join(args.out, 'conditions.csv'), index=False)
    splits = [s for s in ('LCO', 'ID') if s in ct.index.get_level_values(0)]
    gm = pd.DataFrame({s: {m: gmean(ct.loc[s][m]) for m in ct.columns} for s in splits})
    pooled = pd.DataFrame({s: {m: float(np.sqrt(np.mean((pred[pred.split == s][m] - pred[pred.split == s].y) ** 2))
                                        * 100) for m in methods + extra} for s in splits})
    cellm = cr.groupby(['split', 'method']).rmse.mean().unstack('split')
    print('\n=== geometric mean over conditions of per-condition RMSE (SOH x100)')
    print(gm.round(3).to_string())
    print('\n=== pooled RMSE over all test samples (SOH x100)')
    print(pooled.round(3).to_string())
    print('\n=== mean per-cell RMSE (SOH x100)')
    print(cellm.round(3).to_string())
    gm.to_csv(os.path.join(args.out, 'gmean_rmse.csv'))
    pooled.to_csv(os.path.join(args.out, 'pooled_rmse.csv'))
    best = {s: min(BASE, key=lambda m: gm.loc[m, s]) for s in splits}
    print('best baseline per split (this run, favours the baselines):', best)
    strata = sorted(set(pred.stratum))
    rows = []
    for a in arms + BASE:
        for s in splits:
            rows.append({'arm': a, 'split': s, 'stratum': 'all', **ratio(ct, s, a, best[s], args.boot),
                         'pooled': pooled.loc[a, s], 'pooled_best': pooled.loc[best[s], s]})
            for st in strata:
                rows.append({'arm': a, 'split': s, 'stratum': st, **ratio(ct, s, a, best[s], args.boot, st)})
    rt = pd.DataFrame(rows)
    rt.to_csv(os.path.join(args.out, 'ratios.csv'), index=False)
    print('\n=== ratio to the best baseline (geometric mean over conditions, 95% bootstrap CI over conditions)')
    print(rt[rt.stratum == 'all'].round(3).to_string(index=False))
    print('\n=== by charge-rate family, reported, not gated')
    print(rt[rt.stratum != 'all'][['arm', 'split', 'stratum', 'ratio', 'lo', 'hi', 'better', 'n_cond']]
          .round(3).to_string(index=False))
    fold = cr[cr.method.isin(arms + [best.get('LCO', 'hist')])].groupby(['split', 'fold', 'method']).rmse.mean() \
        .unstack('method').round(3)
    print('\n=== per fold: mean per-cell RMSE')
    print(fold.to_string())
    verdicts = {}
    for a in arms:
        w = {s: rt[(rt.arm == a) & (rt.split == s) & (rt.stratum == 'all')].iloc[0].to_dict() for s in splits}
        g = {'LCO': bool(w['LCO']['ratio'] <= GATE_MAX and w['LCO']['hi'] < 1),
             'LCO_pooled': bool(pooled.loc[a, 'LCO'] <= pooled.loc[best['LCO'], 'LCO']),
             'ID': bool(w['ID']['ratio'] <= ID_MAX)}
        v = ('CONFIRMED' if all(g.values()) else
             ('PARTIAL-ID' if g['LCO'] and g['LCO_pooled'] else 'NOT CONFIRMED'))
        if synthetic:
            v = 'DRYRUN (synthetic labels)'
        verdicts[a] = {'verdict': v, 'gates': g, 'ratios': w, 'underpowered_by_prespecified_size_bar': feas['underpowered']}
        print(f'\n=== GATE (prereg §6) {a}{" (PRIMARY)" if a == PRIMARY else " (secondary)"}: LCO '
              f'{w["LCO"]["ratio"]:.3f} [{w["LCO"]["lo"]:.3f}, {w["LCO"]["hi"]:.3f}] better {w["LCO"]["better"]}/'
              f'{w["LCO"]["n_cond"]} sign p {w["LCO"]["sign_p"]:.2g}; pooled LCO {pooled.loc[a, "LCO"]:.3f} vs '
              f'{pooled.loc[best["LCO"], "LCO"]:.3f}; ID {w["ID"]["ratio"]:.3f} [{w["ID"]["lo"]:.3f}, '
              f'{w["ID"]["hi"]:.3f}] -> {g} -> VERDICT {v}{" [UNDERPOWERED by the pre-specified size bar]" if feas["underpowered"] else ""}')
    json.dump({'verdict': verdicts[PRIMARY]['verdict'], 'underpowered_by_prespecified_size_bar': feas['underpowered'],
               'primary': PRIMARY, 'by_arm': verdicts,
               'best_baseline': best, 'pooled_rmse': pooled.to_dict(), 'gmean_rmse': gm.to_dict(),
               'feasibility': feas, 'n_samples': int(len(K.S)), 'n_cells': int(K.S.cell.nunique()),
               'synthetic': synthetic, 'folds': infos},
              open(os.path.join(args.out, 'verdict.json'), 'w'), indent=1, default=str)
    print(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
