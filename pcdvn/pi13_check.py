'''
Stage PI13: independent recompute (numpy / pandas only; no import of the pipeline modules) of
  (1) the two frozen candidates' held-out predictions from the saved components (heldout_long.csv), with an independent
      implementation of the combinators of prereg §2 (isotonic by explicit pool-adjacent-violators on every prefix), compared with
      the evaluation's heldout_pred.csv;
  (2) the pooled Farasis + WMG gate (prereg §4 = pi12 §4) for TOP1, E5, G1 (recomputed), pi4-dlc, pi2-com.

  python pcdvn/pi13_check.py --long rawdata/kaggle_out/pi13_ho/heldout_long.csv --pred results/pi13/heldout_pred.csv \
         --frozen results/pi13/frozen.json --out results/pi13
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
R_G1, R_PI4 = 0.911, 0.919


# ----------------------------------------------------------------------------------------------- combinators (independent)
def pava_dec(x):
    '''Non-increasing least-squares fit (equal weights) by pool-adjacent-violators.'''
    blocks = []                                                     # [sum, count]
    for v in x:
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            s, c = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += c
    out = []
    for s, c in blocks:
        out += [s / c] * c
    return np.array(out)


def seq_post(p, thr, rate, lvl):
    n = len(p)
    if lvl == 'p0':
        return p.copy()
    iso = np.array([pava_dec(p[:i + 1])[-1] for i in range(n)])
    if lvl == 'p1':
        return iso
    if lvl in ('p2', 'p3'):
        x = p if lvl == 'p2' else iso
        e = np.empty(n)
        e[0] = x[0]
        for i in range(1, n):
            e[i] = 0.5 * x[i] + 0.5 * e[i - 1]
        return e
    if lvl == 'p4':
        s, v, out = p[0], 1.0, [p[0]]
        for i in range(1, n):
            pm = v + 0.1
            k = pm / (pm + 1.0)
            s = s + k * (p[i] - s)
            v = (1 - k) * pm
            out.append(s)
        return np.array(out)
    if lvl == 'p5':
        r = np.empty(n)
        r[0] = p[0]
        for i in range(1, n):
            dt = thr[i] - thr[i - 1]
            dt = 0.0 if not np.isfinite(dt) else max(dt, 0.0)
            r[i] = max(p[i], r[i - 1] - rate[i] * dt)
        return np.array([pava_dec(r[:i + 1])[-1] for i in range(n)])
    if lvl == 'p6':
        return iso + np.clip(p - iso, -0.005, 0.005)
    raise ValueError(lvl)


def candidate(m, cfg):
    v, c = cfg['V'], cfg['C']
    col = lambda k: m[f'{v}|{c}|{k}'].to_numpy(float)
    C = {k: col(k) for k in ('gp', 'mlpA', 'mlpB', 'gb', 'et', 'knn')}
    M = cfg['M']
    table = {'M1': [('gp', 1 / 3), ('mlpA', 1 / 3), ('gb', 1 / 3)], 'M4': [(k, 0.25) for k in ('gp', 'mlpA', 'gb', 'et')],
             'M5': [(k, 0.2) for k in ('gp', 'mlpA', 'gb', 'et', 'knn')], 'M7': [('gp', 0.5), ('mlpA', 0.5)],
             'M8': [('gp', 0.5), ('gb', 0.5)], 'M9': [('mlpA', 0.5), ('gb', 0.5)],
             'M10': [('gp', 0.5), ('mlpA', 0.25), ('gb', 0.25)], 'M11': [('gb', 0.5), ('et', 0.5)],
             'M2': [('gp', 1 / 3), ('mlpA', 1 / 6), ('mlpB', 1 / 6), ('gb', 1 / 3)]}
    if M == 'M3':
        corr = np.median(np.vstack([C['gp'], C['mlpA'], C['gb']]), 0)
    elif M == 'M6':
        corr = np.median(np.vstack([C[k] for k in ('gp', 'mlpA', 'gb', 'et', 'knn')]), 0)
    else:
        corr = sum(w * C[k] for k, w in table[M])
    K = cfg['K']
    if K == 'k1':
        corr = np.clip(corr, -m[f'{v}|rq95'].to_numpy(float), m[f'{v}|rq95'].to_numpy(float))
    elif K == 'k2':
        corr = np.clip(corr, -m[f'{v}|rq80'].to_numpy(float), m[f'{v}|rq80'].to_numpy(float))
    elif K == 'k3':
        corr = corr * 0.75
    ridge = col('ridge')
    comp = (lambda w: ridge * np.exp(w * corr)) if v == 'V12' else (lambda w: ridge + w * corr)
    S = cfg['S']
    if S == 's0':
        p = comp(1.0)
    elif S == 's1':
        p = 0.5 * comp(1.0) + 0.5 * m['pi2-com'].to_numpy(float)
    elif S in ('s2', 's3'):
        w = np.minimum(1.0, (2.0 / m[f'{v}|dnorm'].to_numpy(float)) ** 2)
        p = comp(w) if S == 's2' else w * comp(1.0) + (1 - w) * m['stitch-ir'].to_numpy(float)
    elif S == 's4':
        p = (comp(1.0) + m['pi2-com'].to_numpy(float) + m['stitch-ir'].to_numpy(float)) / 3
    out = np.empty(len(m))
    for _, g in m.assign(_p=p).groupby(['split', 'fold', 'cell']):
        g = g.sort_values('j')
        out[g.index.to_numpy()] = seq_post(g._p.to_numpy(), g.x_thr.to_numpy(float), g.rate95.to_numpy(float), cfg['P'])
    return out


# ----------------------------------------------------------------------------------------------- gate (as pi12_check)
def cond_rmse(df, m):
    e = (df[m] - df.y) ** 2
    cell = e.groupby([df.split, df.fold, df.cell, df.cond_id, df.stratum]).mean().pow(0.5).mul(100)
    return cell.groupby(level=[0, 3, 4]).mean()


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
        out[s] = {'best': best, 'pooled': pooled, 'ratios': {m: (cr[m].loc[s] / cr[best].loc[s]) for m in arms}}
    return out


def gate(dfs, arms):
    res = {}
    pdat = {d: per_dataset(df, arms) for d, df in dfs.items()}
    for a in arms:
        lr = [np.log(pdat[d]['LCO']['ratios'][a].values.astype(float)) for d in dfs]
        R = float(np.exp(np.concatenate(lr).mean()))
        rng = np.random.default_rng(0)
        bs = np.exp(np.concatenate([x[rng.integers(0, len(x), (BOOT, len(x)))] for x in lr], 1).mean(1))
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True)
    ap.add_argument('--pred', required=True)
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--synthetic', action='store_true', help='pipeline test: labels replaced as in pi13_eval --synthetic')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fz = json.load(open(a.frozen))
    L = pd.concat([pd.read_csv(p) for p in a.long], ignore_index=True)
    W = pd.read_csv(a.pred)
    dfs = {}
    for d, path in DS.items():
        sv = pd.read_csv(path)
        lc = [c for c in L.columns if '|' in c] + ['x_thr', 'rate95']
        m = sv.merge(L[L.dataset == d][KEY + ['y'] + lc].rename(columns={'y': 'y_l'}), on=KEY, how='left')
        assert len(m) == len(sv) and m[lc].notna().all().all(), d
        assert float((m.y - m.y_l).abs().max()) == 0.0, d
        if a.synthetic:
            m['y'] = m['stitch-ir'].to_numpy() + 0.01 * np.random.default_rng(7).standard_normal(len(m))
        m['G1'] = candidate(m, dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p1'))
        m['TOP1'] = candidate(m, fz['configs'][fz['TOP1']])
        m['E5'] = np.mean([candidate(m, fz['configs'][n]) for n in fz['E5']], 0)
        w = W[W.dataset == d][KEY + ['y', 'TOP1', 'E5', 'G1']].rename(columns={c: 'w_' + c for c in ('y', 'TOP1', 'E5', 'G1')})
        mm = m.merge(w, on=KEY, how='left')
        assert len(mm) == len(m)
        for c in ('TOP1', 'E5', 'G1'):
            print(f'{d}: {c} independent recompute vs evaluation max |diff| {float((mm[c] - mm["w_" + c]).abs().max()):.2e}',
                  flush=True)
            assert float((mm[c] - mm['w_' + c]).abs().max()) < 1e-9, f'{d} {c} differs'
        print(f'{d}: y vs evaluation file max |diff| {float((mm.y - mm.w_y).abs().max()):.2e}; saved pi4-dlc vs V00 c0 M1 p0 '
              f'max |diff| {float(np.abs(candidate(m, dict(V="V00", C="c0", M="M1", K="k0", S="s0", P="p0")) - m["pi4-dlc"]).max()):.2e}')
        dfs[d] = m
    arms = ['TOP1', 'E5', 'G1', 'pi4-dlc', 'pi2-com']
    res, pdat = gate(dfs, arms)
    rows = []
    for d in dfs:
        for s in ('LCO', 'ID'):
            for m in arms:
                for c, v in pdat[d][s]['ratios'][m].items():
                    rows.append({'dataset': d, 'split': s, 'cond_id': c[0], 'stratum': c[1], 'arm': m, 'ratio': float(v),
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
    out = {'synthetic': a.synthetic, 'frozen': fz, 'arms': res}
    for k in ('TOP1', 'E5'):
        out[f'improvement_claim_{k}'] = bool(res[k]['verdict'] == 'PASS' and res[k]['R'] < R_G1 and res[k]['R'] < R_PI4)
        print(f'IMPROVEMENT CLAIM {k} (gate PASS and R < 0.911 (G1) and R < 0.919 (pi4-dlc)):', out[f'improvement_claim_{k}'])
    json.dump(out, open(os.path.join(a.out, 'verdict.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
