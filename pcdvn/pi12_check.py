'''
Stage PI12: independent recompute of the pooled Farasis + WMG gate (research_notes/paper1/pi12_prereg.md §4) with numpy / pandas
only (no import of the pipeline modules). Inputs: the saved held-out prediction files (baselines, pi4-dlc, pi2-com) and, for the
winner, the pi12 held-out prediction file (merged on split, fold, cell, j; y must agree).

  python pcdvn/pi12_check.py --mode ref --out results/pi12/ref                         (gate values of pi4-dlc / pi2-com)
  python pcdvn/pi12_check.py --mode heldout --win results/pi12/heldout_pred.csv --arm pi12 --out results/pi12
'''
import argparse
import json
import os
import numpy as np
import pandas as pd

BASE = ['current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
KEY = ['split', 'fold', 'cell', 'j']
DS = {'farasis': 'results/pi4_third/predictions.csv', 'wmg': 'results/pi11_third/predictions.csv'}
GATE_R, ID_MAX, BOOT = 0.85, 1.05, 10000


def cond_rmse(df, m):
    '''Per (split, cond_id): mean over (fold, cell) of the per-cell RMSE (SOH x 100).'''
    e = (df[m] - df.y) ** 2
    cell = e.groupby([df.split, df.fold, df.cell, df.cond_id]).mean().pow(0.5).mul(100)
    return cell.groupby(level=['split', 'cond_id']).mean()


def gmean(v):
    v = np.asarray(v, float)
    return float(np.exp(np.mean(np.log(v))))


def per_dataset(df, arms):
    out = {}
    cr = {m: cond_rmse(df, m) for m in BASE + arms}
    for s in ('LCO', 'ID'):
        gm = {m: gmean(cr[m].loc[s].values) for m in BASE}
        best = min(BASE, key=lambda m: gm[m])
        g = df[df.split == s]
        pooled = {m: float(np.sqrt(np.mean((g[m] - g.y) ** 2)) * 100) for m in BASE + arms}
        out[s] = {'best': best, 'gm_best': gm[best], 'pooled': pooled,
                  'ratios': {m: (cr[m].loc[s] / cr[best].loc[s]) for m in arms}}
    return out


def boot_ci(lr_by_ds, boot=BOOT, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for lr in lr_by_ds:                                    # Farasis first, then WMG (prereg §4)
        idx = rng.integers(0, len(lr), (boot, len(lr)))
        parts.append(lr[idx])
    tot = np.concatenate(parts, 1)
    bs = np.exp(tot.mean(1))
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def gate(dfs, arms):
    res = {}
    pdat = {d: per_dataset(df, arms) for d, df in dfs.items()}
    for a in arms:
        lr = [np.log(pdat[d]['LCO']['ratios'][a].values.astype(float)) for d in dfs]
        R = float(np.exp(np.concatenate(lr).mean()))
        lo, hi = boot_ci(lr)
        per = {}
        for d in dfs:
            P = pdat[d]
            per[d] = {'lco_best': P['LCO']['best'], 'id_best': P['ID']['best'],
                      'lco_ratio': gmean(P['LCO']['ratios'][a].values), 'n_cond_lco': int(len(P['LCO']['ratios'][a])),
                      'lco_better': int((P['LCO']['ratios'][a].values < 1).sum()),
                      'id_ratio': gmean(P['ID']['ratios'][a].values),
                      'lco_pooled': P['LCO']['pooled'][a], 'lco_pooled_best': P['LCO']['pooled'][P['LCO']['best']],
                      'id_pooled': P['ID']['pooled'][a], 'id_pooled_best': P['ID']['pooled'][P['ID']['best']]}
        g = {'R<=0.85_and_CIhi<1': bool(R <= GATE_R and hi < 1),
             'pooled_LCO<=best_both': bool(all(per[d]['lco_pooled'] <= per[d]['lco_pooled_best'] for d in dfs)),
             'ID<=1.05_both': bool(all(per[d]['id_ratio'] <= ID_MAX for d in dfs))}
        res[a] = {'R': R, 'lo': lo, 'hi': hi, 'n_cond': int(sum(len(x) for x in lr)),
                  'better': int(sum((x < 0).sum() for x in lr)), 'gates': g,
                  'verdict': 'PASS' if all(g.values()) else 'FAIL', 'per_dataset': per}
    return res, pdat


def load_saved():
    return {d: pd.read_csv(p) for d, p in DS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['ref', 'heldout'], required=True)
    ap.add_argument('--win', nargs='*', default=[], help='pi12 held-out prediction file(s) (columns KEY + y + dataset + arm)')
    ap.add_argument('--arm', default='pi12')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dfs = load_saved()
    arms = ['pi4-dlc', 'pi2-com']
    if a.mode == 'heldout':
        W = pd.concat([pd.read_csv(p) for p in a.win], ignore_index=True)
        for d in dfs:
            w = W[W.dataset == d][KEY + ['y', a.arm]].rename(columns={'y': 'y_win'})
            m = dfs[d].merge(w, on=KEY, how='left')
            assert len(m) == len(dfs[d]), d
            miss = int(m[a.arm].isna().sum())
            dy = float((m.y - m.y_win).abs().max())
            print(f'{d}: merged {len(m)} rows, winner missing {miss}, max |y diff| {dy:.2e}', flush=True)
            assert miss == 0 and dy < 1e-12, f'{d}: held-out rows do not match the saved rows'
            dfs[d] = m.drop(columns='y_win')
        arms = [a.arm] + arms
    res, pdat = gate(dfs, arms)
    rows = []
    for d in dfs:
        for s in ('LCO', 'ID'):
            for m in arms:
                r = pdat[d][s]['ratios'][m]
                for c, v in r.items():
                    rows.append({'dataset': d, 'split': s, 'cond_id': c, 'arm': m, 'ratio': float(v),
                                 'best_baseline': pdat[d][s]['best']})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'ratios.csv'), index=False)
    pl = [{'dataset': d, 'split': s, 'method': m, 'pooled_rmse': v} for d in dfs for s in ('LCO', 'ID')
          for m, v in pdat[d][s]['pooled'].items()]
    pd.DataFrame(pl).to_csv(os.path.join(a.out, 'pooled_rmse.csv'), index=False)
    for m in arms:
        r = res[m]
        print(f"{m}: R {r['R']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] better {r['better']}/{r['n_cond']} gates {r['gates']} -> "
              f"{r['verdict']}")
        for d, p in r['per_dataset'].items():
            print(f"   {d}: LCO {p['lco_ratio']:.4f} ({p['lco_better']}/{p['n_cond_lco']}, best {p['lco_best']}), pooled LCO "
                  f"{p['lco_pooled']:.3f} vs {p['lco_pooled_best']:.3f}; ID {p['id_ratio']:.4f} (best {p['id_best']}), pooled ID "
                  f"{p['id_pooled']:.3f} vs {p['id_pooled_best']:.3f}")
    out = {'mode': a.mode, 'arms': res}
    if a.mode == 'heldout':
        w, ref = res[a.arm], res['pi4-dlc']
        out['improvement_over_pi4dlc'] = bool(w['verdict'] == 'PASS' and w['R'] < ref['R'])
        print('IMPROVEMENT CLAIM (gate PASS and R < pi4-dlc R):', out['improvement_over_pi4dlc'])
    json.dump(out, open(os.path.join(a.out, 'verdict.json' if a.mode == 'heldout' else 'ref_gate.json'), 'w'), indent=1,
              default=str)


if __name__ == '__main__':
    main()
