'''
Uncertainty quantification on top of the leak-free harness.

For every (group, model) the seeds form a deep ensemble: mean mu and standard deviation sigma over seeds, on the
validation batteries (held out from training) and on the test batteries. Intervals at nominal coverage 1 - a:
  gauss      mu +- z_{1-a/2} sigma                      (ensemble spread, uncalibrated)
  conformal  mu +- q, q = conformal quantile of |y - mu| on the validation batteries
  norm-conf  mu +- q sigma, q = conformal quantile of |y - mu| / sigma on the validation batteries
  *-pooled   the same conformal methods with one quantile computed from the validation batteries of all groups of
             the dataset (6 XJTU batches, 3 TJU batches) instead of the group's own 1-3 validation batteries
  quantile   raw 5-95% band of gradient-boosting quantile models (gbmq)
  cqr        conformalized quantile regression of that band (Romano et al., 2019)
Validation batteries are never used for training (only for early stopping), and the test batteries are unseen, so
split conformal is valid if batteries are exchangeable; cycles of one battery are not independent, so we also report
coverage per battery and in the first 20% of life (conditional coverage).

  python pcdvn/uq.py results/pcdvn_v2 [alpha]
'''
import glob
import os
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import norm

ORDER = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'XJTU-R3', 'XJTU-RW', 'XJTU-satellite', 'TJU-0', 'TJU-1', 'TJU-2',
         'HUST', 'MIT']


def load(root):
    '''{(group, model): list of npz dicts (one per seed)}; only files that contain validation predictions.'''
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(root, '*.npz'))):
        group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
        d = dict(np.load(path))
        if 'val_pred' in d:
            runs[(group, model)].append(d)
    return runs


def conformal_q(scores, a):
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - a)) / n)
    return np.quantile(scores, level, method='higher')


def intervals(seeds, a):
    """Returns test arrays and, per method, the (lower, upper) interval at each test cycle."""
    mu = np.mean([d['pred'] for d in seeds], 0)
    sd = np.std([d['pred'] for d in seeds], 0, ddof=1) if len(seeds) > 1 else np.zeros_like(mu)
    vmu = np.mean([d['val_pred'] for d in seeds], 0)
    vsd = np.std([d['val_pred'] for d in seeds], 0, ddof=1) if len(seeds) > 1 else np.zeros_like(vmu)
    vy = seeds[0]['val_y']
    eps = 1e-6
    q = conformal_q(np.abs(vy - vmu), a)
    out = {'conformal': (mu - q, mu + q)}
    if len(seeds) > 1 and sd.max() > 1e-9:   # ensembles of a deterministic model (e.g. gradient boosting) have no spread
        z = norm.ppf(1 - a / 2)
        out['gauss'] = (mu - z * sd, mu + z * sd)
        qn = conformal_q(np.abs(vy - vmu) / (vsd + eps), a)
        out['norm-conf'] = (mu - qn * (sd + eps), mu + qn * (sd + eps))
    if 'lo' in seeds[0]:                     # quantile models: raw 5-95% band and conformalized quantile regression
        lo, hi = np.mean([d['lo'] for d in seeds], 0), np.mean([d['hi'] for d in seeds], 0)
        vlo, vhi = np.mean([d['val_lo'] for d in seeds], 0), np.mean([d['val_hi'] for d in seeds], 0)
        out['quantile'] = (lo, hi)
        qc = conformal_q(np.maximum(vlo - vy, vy - vhi), a)
        out['cqr'] = (lo - qc, hi + qc)
    return mu, seeds[0]['y'], seeds[0]['battery'], seeds[0]['frac'], out


def metrics(mu, y, battery, frac, band):
    lower, upper = band
    inside = (y >= lower) & (y <= upper)
    per_battery = [inside[battery == b].mean() for b in np.unique(battery)]
    early = frac <= 0.2
    return {'coverage': inside.mean(), 'coverage@20': inside[early].mean(), 'width': float(np.mean(upper - lower)),
            'battery_cov_min': min(per_battery), 'battery_cov_median': float(np.median(per_battery)),
            'n_batteries': len(per_battery), 'n_cycles': len(y), 'RMSE': float(np.sqrt(np.mean((y - mu) ** 2)))}


def ensemble(seeds):
    mu = np.mean([d['pred'] for d in seeds], 0)
    vmu = np.mean([d['val_pred'] for d in seeds], 0)
    spread = len(seeds) > 1 and np.std([d['pred'] for d in seeds], 0).max() > 1e-9
    sd = np.std([d['pred'] for d in seeds], 0, ddof=1) if spread else None
    vsd = np.std([d['val_pred'] for d in seeds], 0, ddof=1) if spread else None
    return mu, sd, vmu, vsd


def main(root, a):
    runs = load(root)
    rows = []
    for (group, model), seeds in runs.items():
        mu, y, battery, frac, bands = intervals(seeds, a)
        for method, band in bands.items():
            rows.append({'group': group, 'model': model, 'method': method, 'seeds': len(seeds),
                         **metrics(mu, y, battery, frac, band)})
    # calibration pooled over the groups of a dataset (scores of all validation batteries of the dataset)
    eps = 1e-6
    by_dataset = defaultdict(list)
    for (group, model), seeds in runs.items():
        by_dataset[(group.split('-')[0], model)].append((group, seeds))
    for (ds, model), members in by_dataset.items():
        if len(members) < 2:
            continue
        ens = {g: ensemble(seeds) for g, seeds in members}
        abs_scores = np.concatenate([np.abs(seeds[0]['val_y'] - ens[g][2]) for g, seeds in members])
        q_abs = conformal_q(abs_scores, a)
        has_sd = all(ens[g][1] is not None for g, _ in members)
        if has_sd:
            q_norm = conformal_q(np.concatenate([np.abs(seeds[0]['val_y'] - ens[g][2]) / (ens[g][3] + eps)
                                                 for g, seeds in members]), a)
        for g, seeds in members:
            mu, sd, _, _ = ens[g]
            d0 = seeds[0]
            bands = {'conformal-pooled': (mu - q_abs, mu + q_abs)}
            if has_sd:
                bands['norm-conf-pooled'] = (mu - q_norm * (sd + eps), mu + q_norm * (sd + eps))
            for method, band in bands.items():
                rows.append({'group': g, 'model': model, 'method': method, 'seeds': len(seeds),
                             **metrics(mu, d0['y'], d0['battery'], d0['frac'], band)})
    df = pd.DataFrame(rows)
    df['dataset'] = df.group.str.split('-').str[0]
    out = os.path.join(root, f'uq_alpha{a}.csv')
    df.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 300)
    # cycle-weighted coverage per dataset, and the share of groups that reach the nominal level
    agg = []
    for (ds, model, method), g in df.groupby(['dataset', 'model', 'method']):
        w = g.n_cycles / g.n_cycles.sum()
        agg.append({'dataset': ds, 'model': model, 'method': method,
                    'coverage': (g.coverage * w).sum(), 'coverage@20': g['coverage@20'].mean(),
                    'width(x1e-3)': 1000 * (g.width * w).sum(), 'battery_cov_min': g.battery_cov_min.min(),
                    'groups >= nominal-0.02': f'{int((g.coverage >= 1 - a - 0.02).sum())}/{len(g)}'})
    agg = pd.DataFrame(agg)
    print(f'nominal coverage {1 - a:.2f}; results in {out}\n')
    print(agg.round(3).to_string(index=False))
    return df


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/pcdvn_v2', float(sys.argv[2]) if len(sys.argv) > 2 else 0.1)
