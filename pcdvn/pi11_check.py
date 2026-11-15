'''
Stage PI11 independent recompute (research_notes/paper1/pi11_prereg.md §10): recomputes the headline ratios, bootstrap CIs, sign
tests, pooled RMSE, best baselines and the gate from predictions.csv ONLY (own code, no import of the evaluation modules) and compares
them with verdict.json / ratios.csv of pcdvn/pi11_third.py. Also checks the baseline definitions that need no model fit (carry = previous
label of the same cell; mean = mean label of the training samples of the fold; strict-holdout fold composition) and, with --data,
refits the five GB baselines (thr, current, hist, stitch, stitch-ir) of every ID fold with the frozen kit_stitch functions and compares them
with the stored predictions.

  python pcdvn/pi11_check.py --pred results/pi11_third/predictions.csv --res results/pi11_third [--data /kaggle/tmp/wmgkit]
'''
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE = ['current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
ARMS = {'pi4-dlc': 'PRIMARY', 'pi2-com': 'secondary'}
GATE_MAX, ID_MAX = 0.85, 1.05


def cond_rmse(pred, m):
    '''per-(split, condition) mean over (fold, cell) of the per-cell RMSE (SOH x100).'''
    d = pred[['split', 'fold', 'cell', 'cond_id']].copy()
    d['se'] = (pred[m] - pred.y) ** 2
    cell = d.groupby(['split', 'fold', 'cell', 'cond_id']).se.mean()
    return (np.sqrt(cell) * 100).groupby(['split', 'cond_id']).mean()


def gm(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.exp(np.log(v).mean()))


def ratio(num, den, boot=10000):
    r = (num / den).values
    r = r[np.isfinite(r) & (r > 0)]
    lr = np.log(r)
    idx = np.random.default_rng(0).integers(0, len(r), (boot, len(r)))
    bs = np.exp(lr[idx].mean(1))
    k, n = int((r < 1).sum()), int((r != 1).sum())
    return {'ratio': float(np.exp(lr.mean())), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)),
            'better': k, 'n_cond': len(r), 'sign_p': float(binomtest(k, n).pvalue) if n else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', default='results/pi11_third/predictions.csv')
    ap.add_argument('--res', default='results/pi11_third')
    ap.add_argument('--data', default='')
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    pred = pd.read_csv(a.pred)
    ver = json.load(open(os.path.join(a.res, 'verdict.json')))
    rt = pd.read_csv(os.path.join(a.res, 'ratios.csv'))
    out, bad = {}, []

    def close(x, y, tol=1e-9):
        return bool(abs(x - y) <= tol * max(1.0, abs(y)))

    methods = BASE + list(ARMS)
    tab = {m: cond_rmse(pred, m) for m in methods}
    best, gmean, pooled = {}, {}, {}
    for s in ('LCO', 'ID'):
        gmean[s] = {m: gm(tab[m].loc[s].values) for m in methods}
        best[s] = min(BASE, key=lambda m: gmean[s][m])
        sub = pred[pred.split == s]
        pooled[s] = {m: float(np.sqrt(np.mean((sub[m] - sub.y) ** 2)) * 100) for m in methods}
    out['best_baseline'] = best
    print('best baseline', best, '| verdict.json', ver['best_baseline'])
    if best != ver['best_baseline']:
        bad.append('best baseline differs')
    gate = {}
    for arm in ARMS:
        w = {s: ratio(tab[arm].loc[s], tab[best[s]].loc[s], a.boot) for s in ('LCO', 'ID')}
        g = {'LCO': bool(w['LCO']['ratio'] <= GATE_MAX and w['LCO']['hi'] < 1),
             'LCO_pooled': bool(pooled['LCO'][arm] <= pooled['LCO'][best['LCO']]), 'ID': bool(w['ID']['ratio'] <= ID_MAX)}
        v = 'CONFIRMED' if all(g.values()) else ('PARTIAL-ID' if g['LCO'] and g['LCO_pooled'] else 'NOT CONFIRMED')
        gate[arm] = {'ratios': w, 'gates': g, 'verdict': v, 'pooled': {s: pooled[s][arm] for s in w},
                     'pooled_best': {s: pooled[s][best[s]] for s in w}}
        for s in ('LCO', 'ID'):
            row = rt[(rt.arm == arm) & (rt.split == s) & (rt.stratum == 'all')].iloc[0]
            for k in ('ratio', 'lo', 'hi'):
                ok = close(w[s][k], float(row[k]))
                print(f'{arm} {s} {k}: recompute {w[s][k]:.6f} vs pi11_third {float(row[k]):.6f} {"OK" if ok else "DIFF"}')
                if not ok:
                    bad.append(f'{arm} {s} {k}')
            ok = close(pooled[s][arm], float(row['pooled'])) and close(pooled[s][best[s]], float(row['pooled_best']))
            if not ok:
                bad.append(f'{arm} {s} pooled')
        vj = ver['by_arm'][arm]['verdict']
        if vj != v and not ver.get('synthetic'):
            bad.append(f'{arm} verdict {vj} != {v}')
        print(f'{arm}: LCO {w["LCO"]["ratio"]:.3f} [{w["LCO"]["lo"]:.3f}, {w["LCO"]["hi"]:.3f}] better {w["LCO"]["better"]}/'
              f'{w["LCO"]["n_cond"]} p {w["LCO"]["sign_p"]:.2g}; pooled LCO {pooled["LCO"][arm]:.3f} vs {pooled["LCO"][best["LCO"]]:.3f}; '
              f'ID {w["ID"]["ratio"]:.3f} [{w["ID"]["lo"]:.3f}, {w["ID"]["hi"]:.3f}]; pooled ID {pooled["ID"][arm]:.3f} vs '
              f'{pooled["ID"][best["ID"]]:.3f} -> {g} -> {v}')
    out['gate'] = gate

    # baseline definitions that need no fit -------------------------------------------------------------------------------------
    idr = pred[pred.split == 'ID'].drop_duplicates(['cell', 'j'])
    ylab = {(c, j): y for c, j, y in zip(idr.cell, idr.j, idr.y)}
    n_c, d_c = 0, 0.0
    for c, j, cr in zip(pred.cell, pred.j, pred.carry):
        if (c, j - 1) in ylab:
            n_c += 1
            d_c = max(d_c, abs(ylab[(c, j - 1)] - cr))
    print(f'carry: {n_c} samples with a labelled predecessor, max |carry - previous label| = {d_c:.2e}')
    if d_c > 1e-6:
        bad.append('carry definition')
    cells = sorted(idr.cell.unique())
    n_m, d_m = 0, 0.0
    cond_cells = {L: sorted(set(idr.cell[idr.cond_id == L])) for L in idr.cond_id.unique()}
    for (s, f), g in pred.groupby(['split', 'fold']):
        te = sorted(set(g.cell)) if s == 'ID' else cond_cells[f]
        if s == 'LCO':
            assert sorted(set(g.cell)) <= te and set(g.cond_id) == {f}
        tr = idr[~idr.cell.isin(te)]
        if len(tr) and 'mean' in g:
            n_m += 1
            d_m = max(d_m, float(np.abs(g['mean'] - tr.y.mean()).max()))
    print(f'mean baseline: {n_m} folds, max |mean - training-sample mean label| = {d_m:.2e} (strict holdout: LCO training excludes '
          f'every cell with a sample of the held-out condition)')
    if d_m > 1e-9:
        bad.append('mean definition / fold composition')
    out['carry_maxdiff'], out['mean_maxdiff'] = d_c, d_m

    if a.data:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import kit_stitch as ks
        S, grid = ks.load(a.data)
        S = S.reset_index(drop=True)
        have = set(zip(pred.cell, pred.j))
        keep = np.array([(c, j) in have for c, j in zip(S.cell, S.j)])
        ks.A = {k: v[keep] for k, v in ks.A.items()}
        S = S[keep].reset_index(drop=True)
        ks.S = S
        y = S.y.values
        pk = pred[pred.split == 'ID'].set_index(['cell', 'j'])
        worst = {}
        for f, g in pred[pred.split == 'ID'].groupby('fold'):
            te = S.cell.isin(set(g.cell)).values
            tr_cells = sorted(S.cell[~te].unique())
            grids = {ax: ks.fold_grid(tr_cells, grid, ax) for ax in ks.AXES}
            X, _ = ks.features(grids)
            idx = pd.MultiIndex.from_arrays([S.cell[te], S.j[te]])
            for m in ('thr', 'current', 'hist', 'stitch', 'stitch-ir'):
                p = ks.fit_gb(X[m][~te], y[~te], X[m][te])
                d = float(np.nanmax(np.abs(p - pk.loc[idx, m].values)))
                worst[m] = max(worst.get(m, 0.0), d)
        print('GB baselines refit on the 5 ID folds, max |refit - stored|:', {k: f'{v:.2e}' for k, v in worst.items()})
        if max(worst.values()) > 1e-6:
            bad.append('GB baseline refit')
        out['gb_refit_maxdiff'] = worst
    out['agree'] = not bad
    out['disagreements'] = bad
    json.dump(out, open(os.path.join(a.res, 'check.json'), 'w'), indent=1, default=str)
    print('CHECK', 'AGREES' if not bad else f'DISAGREES: {bad}')


if __name__ == '__main__':
    main()
