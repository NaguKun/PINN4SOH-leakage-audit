'''
Leakage probe: a model-agnostic regressor (gradient boosting) trained on the same splits as the benchmark,
with three input sets — cycle index only, the 16 charging features only, and both — under each protocol.
If the cycle index alone predicts test SOH well under P0, the per-battery normalization leaks the lifetime.
Run from the repository root: python "results analysis/leakage probe.py"
'''
import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

sys.argv = sys.argv[:1]  # main_graybox's imports parse no arguments, keep argv clean
from main_graybox import LOADERS, XJTU_BATCHES, TJU_BATCHES

PROTOCOLS = {'P0': ('per_battery', 'per_battery'), 'P1': ('global', 'per_battery'), 'P2': ('global', 'train'),
             'P3': ('global', 'causal'), 'P4': ('global', 'dual')}
# the cycle index is always the last column; the features (16, or 32 for P4) come before it
INPUTS = {'t only': slice(-1, None), 'features only': slice(0, -1), 'features + t': slice(0, None)}
GROUPS = [('XJTU', b) for b in XJTU_BATCHES] + [('TJU', b) for b in TJU_BATCHES] + [('HUST', None), ('MIT', None)]


def tensors(loader):
    x1, _, y1, _ = loader.dataset.tensors
    return x1.numpy(), y1.numpy().ravel()


def main():
    rows = []
    for data, batch in GROUPS:
        for protocol, (cycle_norm, feature_norm) in PROTOCOLS.items():
            args = argparse.Namespace(data=data, batch=batch, batch_size=4096, normalization_method='min-max',
                                      cycle_norm=cycle_norm, feature_norm=feature_norm, cycle_scale=None,
                                      baseline_cycles=10,
                                      log_dir=None, save_folder=None)
            loaders = LOADERS[data](args)
            x_tr, y_tr = tensors(loaders['train'])
            x_te, y_te = tensors(loaders['test'])
            name = f'{data}-{batch}' if batch is not None else data
            for inp, cols in INPUTS.items():
                model = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(x_tr[:, cols], y_tr)
                rmse = float(np.sqrt(np.mean((model.predict(x_te[:, cols]) - y_te) ** 2)))
                rows.append({'data': name, 'protocol': protocol, 'input': inp, 'RMSE': rmse})
            print(name, protocol, 'done', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs('results/benchmark', exist_ok=True)
    df.to_csv('results/benchmark/leakage_probe.csv', index=False)
    pd.set_option('display.width', 200)
    print(df.pivot_table(index='data', columns=['input', 'protocol'], values='RMSE').round(4).to_string())


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
