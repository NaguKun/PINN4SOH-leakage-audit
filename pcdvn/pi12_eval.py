'''
Stage PI12 offline evaluation (research_notes/paper1/pi12_prereg.md §3-§4).

  python pcdvn/pi12_eval.py dev --long rawdata/kaggle_out/pi12_dev*/long.csv --out results/pi12/dev
  python pcdvn/pi12_eval.py heldout --long rawdata/kaggle_out/pi12_ho/heldout_long.csv --frozen results/pi12/frozen.json \
         --out results/pi12
DEV: merges the fitted configurations with the saved baselines / pi4-dlc (results/shrink), applies F (cross-dataset fitted
stacking) and G (causal isotonic), computes the ratio table, J and the winner; LODO reported. HELD-OUT: builds the frozen
winner's predictions, checks the rows against the saved held-out files and computes the pooled gate.
'''
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kshift_eval import cond_table, gmean, ratio                      # noqa: E402
import pi12 as P12                                                    # noqa: E402

BASE = ['current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
KEY = ['split', 'fold', 'cell', 'j']
ROOT = os.path.join(HERE, '..')
SAVED_DEV = {'kit': 'results/shrink/kit_confirm/predictions.csv', 'evtol': 'results/shrink/evtol/predictions.csv'}
SAVED_HO = {'farasis': 'results/pi4_third/predictions.csv', 'wmg': 'results/pi11_third/predictions.csv'}
BEST_KIT = {'ID': 'hist', 'LTO': 'stitch-ir', 'LRO': 'stitch-ir'}
ID_MAX = 1.05


def saved(path, ds):
    s = pd.read_csv(os.path.join(ROOT, path))
    if ds == 'evtol':
        s['cond_id'] = s['cond']
    if 'ridge+com' in s and 'pi4-dlc' not in s:
        s['pi4-dlc'] = s['ridge+com']
    return s


def merge_long(paths):
    out = None
    for p in paths:
        d = pd.read_csv(p)
        if out is None:
            out = d
            continue
        new = [c for c in d.columns if c not in out.columns]
        m = out.merge(d[['dataset'] + KEY + new], on=['dataset'] + KEY, how='outer', indicator=True)
        assert (m._merge == 'both').all(), f'{p}: rows differ'
        out = m.drop(columns='_merge')
    return out


def attach(sv, L, cols):
    m = sv.merge(L[KEY + ['y'] + cols].rename(columns={'y': 'y_l'}), on=KEY, how='left')
    assert len(m) == len(sv)
    miss = int(m[cols[0]].isna().sum())
    dy = float((m.y - m.y_l).abs().max())
    assert miss == 0 and dy < 1e-12, f'rows do not match: missing {miss}, max |y diff| {dy}'
    return m.drop(columns='y_l')


def stack_cols(df, ab):
    w = P12.stack_w(df.d_norm.values, ab)
    return {'F1': w * df.D0.values + (1 - w) * df['stitch-ir'].values,
            'F2': w * df.D0.values + (1 - w) * (df['stitch-ir'].values + df['hist'].values) / 2}


def frames_for(df, base):
    b = df['stitch-ir'].values if base == 'F1' else (df['stitch-ir'].values + df['hist'].values) / 2
    return pd.DataFrame({'y': df.y.values, 'p': df.D0.values, 'b': b, 'd_norm': df.d_norm.values, 'cell': df.cell.values,
                         'split': df.split.values, 'fold': df.fold.values})


def ds_table(pred, methods, best, boot):
    cr, ct = cond_table(pred, methods)
    splits = [s for s in ('ID', 'LTO', 'LRO', 'LCO') if s in ct.index.get_level_values(0)]
    gm = pd.DataFrame({s: {m: gmean(ct.loc[s][m]) for m in ct.columns} for s in splits})
    if best is None:
        best = {s: min(BASE, key=lambda m: gm.loc[m, s]) for s in splits}
    rows = []
    for m in methods:
        for s in splits:
            g = pred[pred.split == s]
            pl = float(np.sqrt(np.mean((g[m] - g.y) ** 2)) * 100)
            pb = float(np.sqrt(np.mean((g[best[s]] - g.y) ** 2)) * 100)
            rows.append({'arm': m, 'split': s, **ratio(ct, s, m, best[s], boot), 'pooled': pl, 'pooled_best': pb,
                         'pooled_ratio': pl / pb})
    return pd.DataFrame(rows), best, ct


def dev(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    L = merge_long(a.long)
    fitted = [c for c in P12.FIT_CFGS if c in L]
    print('fitted configurations present:', fitted)
    preds, info = {}, {}
    for ds in ('kit', 'evtol'):
        sv = saved(SAVED_DEV[ds], ds)
        Ld = L[(L.dataset == ds) & (L.split != 'LODO')]
        m = attach(sv, Ld, fitted + ['d_norm'])
        rep = float((m.D0 - m['pi4-dlc']).abs().max())
        info[f'{ds}_D0_vs_saved_pi4dlc_maxabs'] = rep
        print(f'{ds}: {len(m)} rows; D0 vs saved pi4-dlc max |diff| {rep:.2e}', flush=True)
        m['G1'] = P12.causal_iso(m, 'D0')
        m['G2'] = P12.causal_iso(m, 'stitch-ir')
        preds[ds] = m
    ab = {}
    for f in ('F1', 'F2'):
        ab[f] = {'kit': P12.stack_fit([frames_for(preds['kit'], f)]), 'evtol': P12.stack_fit([frames_for(preds['evtol'], f)]),
                 'both': P12.stack_fit([frames_for(preds['kit'], f), frames_for(preds['evtol'], f)])}
    for ds, other in (('kit', 'evtol'), ('evtol', 'kit')):           # cross-dataset fitted parameters (prereg §2 F)
        for f in ('F1', 'F2'):
            preds[ds][f] = stack_cols(preds[ds], ab[f][other])[f]
    info['stack_params'] = ab
    print('stacking parameters (alpha, beta):', json.dumps(ab))
    cfgs = [c for c in P12.CFGS if all(c in preds[d] for d in preds)]
    methods = BASE + ['pi4-dlc', 'D0'] + cfgs
    tabs, bests = {}, {}
    for ds in preds:
        rt, best, _ = ds_table(preds[ds], methods, BEST_KIT if ds == 'kit' else None, a.boot)
        rt.insert(0, 'dataset', ds)
        tabs[ds], bests[ds] = rt, best
        preds[ds].to_csv(os.path.join(a.out, f'predictions_{ds}.csv'), index=False)
    rt = pd.concat(tabs.values(), ignore_index=True)
    rt.to_csv(os.path.join(a.out, 'ratios.csv'), index=False)
    print('best baselines:', bests)
    r = lambda ds, s: rt[(rt.dataset == ds) & (rt.split == s)].set_index('arm')['ratio']
    pr = lambda ds, s: rt[(rt.dataset == ds) & (rt.split == s)].set_index('arm')['pooled_ratio']
    T = pd.DataFrame({'kit_ID': r('kit', 'ID'), 'kit_LTO': r('kit', 'LTO'), 'kit_LRO': r('kit', 'LRO'),
                      'ev_ID': r('evtol', 'ID'), 'ev_LCO': r('evtol', 'LCO'),
                      'p_kit_LTO': pr('kit', 'LTO'), 'p_kit_LRO': pr('kit', 'LRO'), 'p_ev_LCO': pr('evtol', 'LCO'),
                      'p_kit_ID': pr('kit', 'ID'), 'p_ev_ID': pr('evtol', 'ID')})
    T['U_kit'] = np.sqrt(T.kit_LTO * T.kit_LRO)
    T['U_ev'] = T.ev_LCO
    T['J'] = np.sqrt(T.U_kit * T.U_ev) * np.maximum(1.0, np.maximum(T.kit_ID, T.ev_ID) / ID_MAX)
    T = T.loc[[m for m in ['pi4-dlc', 'D0'] + cfgs + BASE if m in T.index]]
    T.to_csv(os.path.join(a.out, 'dev_table.csv'))
    print('\n=== DEV table (ratios vs best baselines; J = sqrt(U_kit U_ev) x max(1, max ID / 1.05))')
    print(T.round(3).to_string())
    cand = T.loc[cfgs]
    top = cand.J.min()
    tie = [c for c in cfgs if cand.loc[c, 'J'] <= top + 0.005]
    win = tie[0]
    ref = float(T.loc['pi4-dlc', 'J'])
    print(f'\nWINNER {win}: J {cand.loc[win, "J"]:.4f} (pi4-dlc J {ref:.4f}; beats pi4-dlc on DEV: {cand.loc[win, "J"] < ref})')
    # LODO (reported only)
    lrows = []
    for ds in ('kit', 'evtol'):
        Ld = L[(L.dataset == ds) & (L.split == 'LODO')]
        if not len(Ld):
            continue
        sv = saved(SAVED_DEV[ds], ds)
        lc = [c for c in fitted if c in Ld]
        m = sv.merge(Ld[['cell', 'j'] + lc].rename(columns={c: 'L_' + c for c in lc}), on=['cell', 'j'], how='left')
        assert len(m) == len(sv) and m['L_' + lc[0]].notna().all()
        if 'L_D0' in m:
            m['L_G1'] = P12.causal_iso(m, 'L_D0')
        lm = [c for c in m.columns if c.startswith('L_')]
        lt, _, _ = ds_table(m, BASE + lm, BEST_KIT if ds == 'kit' else None, 2000)
        for c in lm:
            q = lt[lt.arm == c].set_index('split').ratio
            lrows.append({'cfg': c[2:], 'target': ds, 'ID': q.get('ID'),
                          'unseen': float(np.sqrt(q.LTO * q.LRO)) if ds == 'kit' else q.get('LCO')})
    if lrows:
        LT = pd.DataFrame(lrows).pivot(index='cfg', columns='target', values=['ID', 'unseen'])
        LT.to_csv(os.path.join(a.out, 'lodo_table.csv'))
        print('\n=== LODO (train the other DEV dataset; ratios vs the target in-dataset best baseline; reported only)')
        print(LT.round(3).to_string())
    fz = {'winner': win, 'J': float(cand.loc[win, 'J']), 'J_pi4dlc': ref, 'tie_set': tie,
          'stack_params_both': ab[win]['both'] if win in ab else None, 'best_baselines_dev': bests, 'info': info}
    json.dump(fz, open(os.path.join(a.out, 'winner.json'), 'w'), indent=1, default=str)


def gate_eval(dfs, arm, boot=10000):
    '''Pooled gate (prereg §4) with the kshift_eval functions; returns a dict.'''
    out, lrs = {'per_dataset': {}}, []
    for d, df in dfs.items():
        rt, best, ct = ds_table(df, list(dict.fromkeys(BASE + [arm, 'pi4-dlc', 'pi2-com'])), None, boot)
        t = ct.loc['LCO']
        lr = np.log((t[arm] / t[best['LCO']]).values.astype(float))
        lrs.append(lr)
        w = rt[rt.arm == arm].set_index('split')
        out['per_dataset'][d] = {'best': best, 'LCO': w.loc['LCO'].to_dict(), 'ID': w.loc['ID'].to_dict()}
    R = float(np.exp(np.concatenate(lrs).mean()))
    rng = np.random.default_rng(0)
    parts = [lr[rng.integers(0, len(lr), (boot, len(lr)))] for lr in lrs]
    bs = np.exp(np.concatenate(parts, 1).mean(1))
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    P = out['per_dataset']
    g = {'R<=0.85_and_CIhi<1': bool(R <= 0.85 and hi < 1),
         'pooled_LCO<=best_both': bool(all(P[d]['LCO']['pooled'] <= P[d]['LCO']['pooled_best'] for d in P)),
         'ID<=1.05_both': bool(all(P[d]['ID']['ratio'] <= ID_MAX for d in P))}
    out.update({'arm': arm, 'R': R, 'lo': lo, 'hi': hi, 'gates': g, 'verdict': 'PASS' if all(g.values()) else 'FAIL'})
    return out


def heldout(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True)
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fz = json.load(open(a.frozen))
    win = fz['winner']
    L = pd.concat([pd.read_csv(p) for p in a.long], ignore_index=True)
    fitted = [c for c in P12.FIT_CFGS if c in L]
    dfs, rows = {}, []
    for ds, path in SAVED_HO.items():
        sv = pd.read_csv(os.path.join(ROOT, path))
        m = attach(sv, L[L.dataset == ds], fitted + (['d_norm'] if 'd_norm' in L else []))
        if 'D0' in m:
            print(f'{ds}: D0 vs saved pi4-dlc max |diff| {float((m.D0 - m["pi4-dlc"]).abs().max()):.2e}', flush=True)
        if win in fitted:
            m['pi12'] = m[win]
        elif win in ('G1', 'G2'):
            m['pi12'] = P12.causal_iso(m, 'D0' if win == 'G1' else 'stitch-ir')
        else:
            m['pi12'] = stack_cols(m, fz['stack_params_both'])[win]
        m.insert(0, 'dataset', ds)
        dfs[ds] = m
        rows.append(m[['dataset'] + KEY + ['y', 'pi12', 'cond_id']])
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(a.out, 'heldout_pred.csv'), index=False)
    res = {'pi12': gate_eval(dfs, 'pi12'), 'pi4-dlc': gate_eval(dfs, 'pi4-dlc'), 'pi2-com': gate_eval(dfs, 'pi2-com')}
    res['improvement_over_pi4dlc'] = bool(res['pi12']['verdict'] == 'PASS' and res['pi12']['R'] < res['pi4-dlc']['R'])
    res['winner'] = win
    for k in ('pi12', 'pi4-dlc', 'pi2-com'):
        r = res[k]
        print(f"{k}: R {r['R']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] gates {r['gates']} -> {r['verdict']}")
        for d, p in r['per_dataset'].items():
            print(f"   {d}: LCO {p['LCO']['ratio']:.4f} [{p['LCO']['lo']:.3f}, {p['LCO']['hi']:.3f}] better "
                  f"{p['LCO']['better']}/{p['LCO']['n_cond']}, pooled {p['LCO']['pooled']:.3f} vs {p['LCO']['pooled_best']:.3f}; "
                  f"ID {p['ID']['ratio']:.4f}, pooled {p['ID']['pooled']:.3f} vs {p['ID']['pooled_best']:.3f}; best {p['best']}")
    print('IMPROVEMENT CLAIM:', res['improvement_over_pi4dlc'])
    json.dump(res, open(os.path.join(a.out, 'eval_gate.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'dev': dev, 'heldout': heldout}.get(cmd, lambda _: print(__doc__))(sys.argv[2:])
