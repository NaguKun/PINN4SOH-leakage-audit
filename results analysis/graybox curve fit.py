'''
Diagnostic for the gray-box F: fit the degradation laws directly to each battery's capacity curve
and check which exponents the data supports and whether they are identifiable.

    power : SOH = a - k1 * s^z                  (single power law, z free)
    ncm   : SOH = a - k1 * s^0.5 - k2 * s^p     (GrayBoxF 'ncm' preset)
    free  : SOH = a - k1 * s^z   - k2 * s^p     (two free exponents)

s = cycle / last cycle in (0,1]; exponents do not depend on this scaling.
Run from the repository root: python "results analysis/graybox curve fit.py"
'''
import os
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from dataloader.dataloader import DF

warnings.filterwarnings('ignore')

# dataset -> list of (folder, nominal capacity)
DATASETS = {
    'XJTU': [('data/XJTU data', 2.0)],
    'HUST': [('data/HUST data', 1.1)],
    'TJU-NCA': [('data/TJU data/Dataset_1_NCA_battery', 3.5)],
    'TJU-NCM': [('data/TJU data/Dataset_2_NCM_battery', 3.5)],
    'TJU-NCM_NCA': [('data/TJU data/Dataset_3_NCM_NCA_battery', 2.5)],
    'MIT': [(f'data/MIT data/{b}', 1.1) for b in ['2017-05-12', '2017-06-30', '2018-04-12']],
}


def power(s, a, k1, z):
    return a - k1 * s ** z


def ncm(s, a, k1, k2, p):
    return a - k1 * s ** 0.5 - k2 * s ** p


def free(s, a, k1, z, k2, p):
    return a - k1 * s ** z - k2 * s ** p


# (function, bounds, list of initial guesses)
MODELS = {
    'power': (power, ([0.5, 0, 0.1], [1.5, 2, 5]), [[1, 0.1, 0.5], [1, 0.1, 1], [1, 0.1, 2]]),
    'ncm': (ncm, ([0.5, 0, 0, 1], [1.5, 2, 2, 8]), [[1, 0.05, 0.05, 1.5], [1, 0.05, 0.05, 3], [1, 0.05, 0.05, 6]]),
    'free': (free, ([0.5, 0, 0.1, 0, 1], [1.5, 2, 1, 2, 8]),
             [[1, 0.05, 0.5, 0.05, 1.5], [1, 0.05, 0.5, 0.05, 3], [1, 0.05, 0.3, 0.05, 6]]),
}


def load_curve(path, nominal, cleaner):
    df = pd.read_csv(path)
    df.insert(df.shape[1] - 1, 'cycle index', np.arange(df.shape[0]))
    df = cleaner.delete_3_sigma(df)
    n = df['cycle index'].values.astype(float)
    return (n + 1) / (n.max() + 1), df['capacity'].values / nominal


def fit(func, bounds, inits, s, y):
    best = None
    for p0 in inits:
        try:
            popt, pcov = curve_fit(func, s, y, p0=p0, bounds=bounds, maxfev=20000)
        except RuntimeError:
            continue
        rss = np.sum((func(s, *popt) - y) ** 2)
        if best is None or rss < best[2]:
            best = (popt, pcov, rss)
    return best


def main():
    cleaner = DF(argparse.Namespace(normalization_method='min-max'))
    rows = []
    files = [(name, root, nominal, f) for name, folders in DATASETS.items()
             for root, nominal in folders for f in sorted(os.listdir(root))]
    for name, root, nominal, f in files:
        s, y = load_curve(os.path.join(root, f), nominal, cleaner)
        row = {'dataset': name, 'battery': f[:-4], 'n': len(s)}
        for m, (func, bounds, inits) in MODELS.items():
            res = fit(func, bounds, inits, s, y)
            if res is None:
                continue
            popt, pcov, rss = res
            row[f'{m}_rmse'] = np.sqrt(rss / len(s))
            row[f'{m}_aic'] = len(s) * np.log(rss / len(s)) + 2 * len(popt)
            names = func.__code__.co_varnames[1:func.__code__.co_argcount]
            std = np.sqrt(np.abs(np.diag(pcov)))
            for v, val, sd in zip(names, popt, std):
                if v in ('z', 'p'):
                    row[f'{m}_{v}'] = val
                    row[f'{m}_{v}_relstd'] = sd / max(abs(val), 1e-8)
                    row[f'{m}_{v}_atbound'] = bool(np.isclose(val, bounds[0][names.index(v)], atol=1e-3)
                                                   or np.isclose(val, bounds[1][names.index(v)], atol=1e-3))
                if v == 'k2':
                    row[f'{m}_k2'] = val
        rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs('results/graybox_pilot', exist_ok=True)
    df.to_csv('results/graybox_pilot/curve_fit.csv', index=False)

    for name, g in df.groupby('dataset'):
        print(f'\n===== {name} ({len(g)} batteries) =====')
        for m in MODELS:
            print(f'{m:6s} RMSE median {g[f"{m}_rmse"].median():.4f}')
        best = g[[f'{m}_aic' for m in MODELS]].idxmin(axis=1).str.replace('_aic', '')
        print('best model by AIC:', best.value_counts().to_dict())
        print(f'power z : median {g.power_z.median():.2f}  IQR [{g.power_z.quantile(.25):.2f}, '
              f'{g.power_z.quantile(.75):.2f}]  at bound {g.power_z_atbound.mean():.0%}')
        for m in ('ncm', 'free'):
            print(f'{m:5s} p : median {g[f"{m}_p"].median():.2f}  IQR [{g[f"{m}_p"].quantile(.25):.2f}, '
                  f'{g[f"{m}_p"].quantile(.75):.2f}]  at bound {g[f"{m}_p_atbound"].mean():.0%}  '
                  f'median rel.std {g[f"{m}_p_relstd"].median():.2f}  k2~0 {(g[f"{m}_k2"] < 1e-3).mean():.0%}')
        print(f'free  z : median {g.free_z.median():.2f}  IQR [{g.free_z.quantile(.25):.2f}, '
              f'{g.free_z.quantile(.75):.2f}]  at bound {g.free_z_atbound.mean():.0%}')


if __name__ == '__main__':
    main()
