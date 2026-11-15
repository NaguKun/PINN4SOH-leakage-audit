'''
Offline evaluation of Stage PI10 (research_notes/paper1/pi10_prereg.md sections 3-4): dev freeze rule and the final
winner rule / gates / KEY TEST (LODO). Imports pi10 (CFG, constants) and shrink (frozen table code).

  python pcdvn/pi10_eval.py dev --long <long.csv ...> --out results/pi10/dev
  python pcdvn/pi10_eval.py final --long <long.csv ...> --lodo <long.csv ...> --out results/pi10
'''
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shrink as SH                                                   # noqa: E402
from pi10 import CFG, DEV_CFGS, KEY, XCOLS                            # noqa: E402


def wide(paths):
    L = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    L['arm'] = L.cfg.map(lambda c: CFG[c]['arm'])
    assert not L.duplicated(KEY + ['arm']).any(), 'duplicate (fold, sample, arm)'
    return L.pivot(index=KEY + ['y'], columns='arm', values='pred').reset_index()


def eval_dev(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args(argv)
    pd.set_option('display.width', 250)
    os.makedirs(a.out, exist_ok=True)
    L = pd.concat([pd.read_csv(p) for p in a.long], ignore_index=True)
    ref = pd.read_csv('results/shrink/dev/predictions.csv')
    ref = ref[['split', 'fold', 'cell', 'j', 'y', 'hours', 'cond_id', 'stratum', 'temp_set', 'rate'] + SH.BASE + ['ridge+com']]
    ref = ref.rename(columns={'ridge+com': 'pi4-dlc'})
    W = L.pivot(index=KEY, columns='cfg', values='pred').reset_index()
    cfgs = [c for c in DEV_CFGS if c in W]
    m = ref.merge(W, on=KEY, how='left', indicator=True)
    d = m.assign(_miss=m[cfgs].isna().all(axis=1)).groupby('split')._miss.mean()
    print('share of dev rows without any arm prediction by split:', d.round(3).to_dict())
    yy = L.drop_duplicates(KEY).merge(ref[KEY + ['y']], on=KEY, suffixes=('_l', '_r'))
    print('label identity vs saved dev rows: max |diff| %.2e (%d rows)' % ((yy.y_l - yy.y_r).abs().max(), len(yy)))
    rt, gm, pl, _, _ = SH.table(m, SH.BASE + cfgs + ['pi4-dlc'], SH.BEST_KIT, a.boot)
    r = rt.pivot(index='arm', columns='split', values='ratio')
    p = rt.pivot(index='arm', columns='split', values='pooled_ratio')
    sel = pd.DataFrame({'r_ID': r.ID, 'r_LTO': r.LTO, 'r_LRO': r.LRO, 'score': np.sqrt(r.LRO * r.LTO), 'p_ID': p.ID,
                        'p_LTO': p.LTO, 'p_LRO': p.LRO}).loc[cfgs + ['pi4-dlc']]
    sel['eligible'] = sel.r_ID <= 1.05
    print(sel.round(3).to_string())
    froz = {}
    for arm in ('W1', 'C1', 'N1'):
        c = [x for x in cfgs if CFG[x]['arm'] == arm]
        if not c:
            continue
        s = sel.loc[c]
        pool_ = s[s.eligible] if s.eligible.any() else None
        if pool_ is None:
            froz[arm] = {'cfg': s.r_ID.idxmin(), 'rule': 'none eligible, lowest dev ID ratio'}
        else:
            top = pool_.score.min()
            froz[arm] = {'cfg': [x for x in c if x in pool_.index and pool_.loc[x, 'score'] <= top + 0.01][0],
                         'rule': 'lowest dev score among ID <= 1.05 (ties within 0.01 -> first listed)'}
    print('FROZEN', froz)
    json.dump({'frozen': froz, 'table': sel.round(4).reset_index().to_dict('records')},
              open(os.path.join(a.out, 'frozen.json'), 'w'), indent=1, default=str)
    rt.to_csv(os.path.join(a.out, 'dev_ratios.csv'), index=False)
    sel.to_csv(os.path.join(a.out, 'dev_table.csv'))


SAVED = {'kit': 'results/shrink/kit_confirm/predictions_eval.csv', 'evtol': 'results/shrink/evtol/predictions_eval.csv',
         'far': 'results/shrink/far/predictions_eval.csv'}
OUTER = {'kit': ['rawdata/kaggle_out/shr_conf_id/outer.csv', 'rawdata/kaggle_out/shr_conf_shift/outer.csv'],
         'evtol': ['rawdata/kaggle_out/shr_evtol/outer.csv'], 'far': ['rawdata/kaggle_out/shr_far/outer.csv']}
UNSEEN = {'kit': ('LTO', 'LRO'), 'evtol': ('LCO',), 'far': ('LCO',)}
STRATA = {'kit': ('cyclic', 'profile'), 'evtol': ('rate', 'temp', 'cv', 'mission', 'baseline'), 'far': None}
ARMS = ['W1', 'C1', 'N1']


def build(ds, W, LW):
    p = pd.read_csv(SAVED[ds])
    keep = KEY + ['y', 'hours', 'cond_id', 'stratum', 'temp_set', 'rate'] + SH.BASE + [c for c in ('thr', 'carry', 'cond', 'pi4-dlc') if c in p]
    p = p[[c for c in keep if c in p.columns]].copy()
    if ds != 'kit':
        p['cond_id'] = p['cond']
    n0 = len(p)
    cols = [c for c in ARMS + ['D0'] if c in W]
    p = p.merge(W[KEY + cols], on=KEY, how='left')
    assert len(p) == n0 and p[cols].notna().all().all(), f'{ds}: arm predictions missing for saved rows'
    lo = LW[LW.fold == ds][['cell', 'j'] + [c for c in LW.columns if c.startswith('lodo-')]]
    p = p.merge(lo, on=['cell', 'j'], how='left')
    lc = [c for c in p.columns if c.startswith('lodo-')]
    assert len(p) == n0 and p[lc].notna().all().all(), f'{ds}: lodo predictions missing'
    old = pd.read_csv('results/pool/pred_%s.csv' % ds)[['cell', 'j', 'lodo']].rename(columns={'lodo': 'pool-lodo'})
    p = p.merge(old, on=['cell', 'j'], how='left')
    return p


def diag(paths):
    rows = []
    for p in paths:
        for r in json.load(open(os.path.join(os.path.dirname(p), 'folds.json')))['folds']:
            rows.append(r)
    return pd.DataFrame(rows)


def feature_check(ds, xt_paths):
    xt = pd.concat([pd.read_csv(f) for f in xt_paths if os.path.exists(f)])
    o = pd.concat([pd.read_csv(p) for p in OUTER[ds]])
    m = o.merge(xt, on=KEY, suffixes=('_o', ''))
    cols = [c for c in XCOLS if c + '_o' in m]
    return {'rows_compared': int(len(m)), 'max_abs_diff': float(max(np.nanmax(np.abs(m[c + '_o'] - m[c])) for c in cols)) if len(m) else None,
            'nan_mismatch': int(sum((m[c + '_o'].isna() != m[c].isna()).sum() for c in cols))}


def evaluate(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True, help='long.csv of the fold runs (kit / evtol / far)')
    ap.add_argument('--lodo', nargs='+', required=True, help='long.csv of the lodo runs')
    ap.add_argument('--out', default='results/pi10')
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args(argv)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    os.makedirs(a.out, exist_ok=True)
    W = wide(a.long)
    LL = pd.concat([pd.read_csv(p) for p in a.lodo], ignore_index=True)
    LL['arm'] = 'lodo-' + LL.cfg.map(lambda c: CFG[c]['arm'])
    LW = LL.pivot(index=['fold', 'cell', 'j'], columns='arm', values='pred').reset_index()
    tabs, res = {}, {}
    for ds in ('kit', 'evtol', 'far'):
        p = build(ds, W, LW)
        p.to_csv(os.path.join(a.out, f'pred_{ds}.csv'), index=False)
        lc = [c for c in p.columns if c.startswith('lodo-')]
        meths = SH.BASE + [c for c in ARMS + ['D0', 'pi4-dlc'] if c in p] + lc + ['pool-lodo']
        strata = STRATA[ds] if STRATA[ds] is not None else tuple(sorted(p.stratum.dropna().unique()))
        rt, gm, pl, cr, best = SH.table(p, meths, SH.BEST_KIT if ds == 'kit' else None, a.boot, strata)
        rt.to_csv(os.path.join(a.out, f'ratios_{ds}.csv'), index=False)
        gm.to_csv(os.path.join(a.out, f'gmean_rmse_{ds}.csv'))
        pl.to_csv(os.path.join(a.out, f'pooled_rmse_{ds}.csv'))
        print(f'\n===== {ds}: best baseline per split {best}')
        print('geometric mean RMSE\n', gm.round(3).to_string(), '\npooled RMSE\n', pl.round(3).to_string())
        allr = rt[rt.stratum == 'all']
        print(allr[allr.arm.isin(meths[len(SH.BASE):] + list(set(best.values())))].round(3).to_string(index=False))
        print(rt[(rt.stratum != 'all') & rt.arm.isin(ARMS + ['pi4-dlc'])][['arm', 'split', 'stratum', 'ratio', 'lo', 'hi', 'better', 'n_cond']]
              .round(3).to_string(index=False))
        tabs[ds] = allr.set_index(['arm', 'split'])
        res[ds] = {'best': best}
        pub = pd.read_csv(f'results/shrink/{"kit_confirm" if ds == "kit" else ds}/ratios.csv')
        pub = pub[(pub.stratum == 'all')]
        ref_arm = 'ridge+com' if 'ridge+com' in set(pub.arm) else 'pi4-dlc'
        pr = pub[pub.arm == ref_arm].set_index('split').ratio
        mine = allr[allr.arm == 'pi4-dlc'].set_index('split').ratio
        res[ds]['reproduction_published_ratio_maxdiff'] = float((pr.reindex(mine.index) - mine).abs().max())
        res[ds]['D0_vs_published_maxabs'] = float((p.D0 - p['pi4-dlc']).abs().max()) if 'D0' in p and 'pi4-dlc' in p else None
        lo = p['lodo-W1'] if 'lodo-W1' in p else None
        if 'lodo-D0' in p:
            res[ds]['lodo0_vs_saved_maxabs'] = float((p['lodo-D0'] - p['pool-lodo']).abs().max())
    arms = [m for m in ARMS if all(m in t.index.get_level_values(0) for t in tabs.values())]
    score = {}
    for arm in arms + ['D0', 'pi4-dlc']:
        u = {ds: float(np.exp(np.mean([np.log(tabs[ds].loc[(arm, s), 'ratio']) for s in UNSEEN[ds]]))) for ds in tabs}
        i = {ds: float(tabs[ds].loc[(arm, 'ID'), 'ratio']) for ds in tabs}
        score[arm] = {'U': u, 'ID': i, 'score': float(np.exp(np.mean(np.log(list(u.values()))))), 'eligible': all(v <= 1.05 for v in i.values())}
    print('\nSCORES (geometric mean over datasets of the unseen-condition ratio; eligible = ID ratio <= 1.05 everywhere)')
    for arm, s in score.items():
        print(f"{arm:10s} score {s['score']:.3f}  U {({k: round(v, 3) for k, v in s['U'].items()})}  ID {({k: round(v, 3) for k, v in s['ID'].items()})}  eligible {s['eligible']}")
    cand = [m for m in arms if score[m]['eligible']]
    level = 1 if cand else 2
    cand = cand or arms
    win = min(cand, key=lambda m: score[m]['score'])
    print(f'\nWINNER (prereg section 4): {win} (level {level}: {"eligible" if level == 1 else "no arm eligible, lowest score reported"})')
    gates, allgates = {}, {}
    for arm in arms:
        gates[arm] = {}
        for ds in tabs:
            t = tabs[ds]
            g = {s: bool(t.loc[(arm, s), 'ratio'] <= 0.85 and t.loc[(arm, s), 'hi'] < 1) for s in UNSEEN[ds]}
            g['ID'] = bool(t.loc[(arm, 'ID'), 'ratio'] <= 1.05)
            g['pooled<=best'] = bool((t.xs(arm, level='arm').pooled_ratio <= 1.0).all())
            gates[arm][ds] = {'gates': g, 'verdict': 'PASS' if all(g.values()) else 'FAIL'}
        allgates[arm] = 'PASS' if all(v['verdict'] == 'PASS' for v in gates[arm].values()) else 'FAIL'
        print(arm, {ds: (v['verdict'], v['gates']) for ds, v in gates[arm].items()}, '-> OVERALL', allgates[arm])
    print('\nratio arm / per-dataset pi4-dlc (RMSE geometric-mean ratio; <1 = adaptation helps), by split')
    rel = {}
    for ds in tabs:
        for arm in arms + ['D0']:
            for s in sorted({k[1] for k in tabs[ds].index}):
                rel[f'{ds}|{arm}|{s}'] = float(tabs[ds].loc[(arm, s), 'ratio'] / tabs[ds].loc[('pi4-dlc', s), 'ratio'])
    print(pd.Series(rel).round(3).to_string())
    print('\nKEY TEST: LODO ratios vs the in-dataset best baseline (ID-style / unseen) and vs pool-com LODO (saved)')
    lodo = {}
    for ds in tabs:
        for m in [c for c in tabs[ds].index.get_level_values(0).unique() if c.startswith('lodo-')] + ['pool-lodo', 'pi4-dlc']:
            lodo[f'{ds}|{m}'] = {s: round(float(tabs[ds].loc[(m, s), 'ratio']), 3) for s in sorted({k[1] for k in tabs[ds].index})}
    print(pd.DataFrame(lodo).T.to_string())
    lsc = {}
    for m in [x for x in ('lodo-W1', 'lodo-C1', 'lodo-N1', 'lodo-D0', 'pool-lodo')]:
        if all(m in t.index.get_level_values(0) for t in tabs.values()):
            u = {ds: float(np.exp(np.mean([np.log(tabs[ds].loc[(m, s), 'ratio']) for s in UNSEEN[ds]]))) for ds in tabs}
            lsc[m] = {'U': u, 'score': float(np.exp(np.mean(np.log(list(u.values()))))),
                      'improve_vs_pool_lodo': {ds: u[ds] / float(np.exp(np.mean([np.log(tabs[ds].loc[('pool-lodo', s), 'ratio']) for s in UNSEEN[ds]]))) for ds in tabs}}
    print('LODO unseen score', json.dumps(lsc, default=lambda v: round(v, 3)))
    fc = {ds: feature_check(ds, [os.path.join(os.path.dirname(p), 'xtest.csv') for p in a.long]) for ds in tabs}
    print('\nfeature reproduction vs shrink dumps', json.dumps(fc))
    print('\nreproduction', json.dumps(res, default=str))
    dg = diag(a.long + a.lodo)
    dg.to_csv(os.path.join(a.out, 'fit_info.csv'), index=False)
    cols = [c for c in ('ess_frac', 'auc', 'clip_share', 'seconds') if c in dg]
    print('\nfit diagnostics (mean by dataset, split, cfg)\n', dg.groupby(['dataset', 'split', 'cfg'])[cols].mean().round(3).to_string())
    json.dump({'winner': win, 'level': level, 'scores': score, 'gates': gates, 'overall': allgates, 'rel_to_pi4dlc': rel, 'lodo': lodo,
               'lodo_scores': lsc, 'best': {ds: r['best'] for ds, r in res.items()}, 'reproduction': res, 'feature_check': fc},
              open(os.path.join(a.out, 'verdict.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'dev': eval_dev, 'final': evaluate}.get(cmd, lambda _: print(__doc__))(sys.argv[2:])
