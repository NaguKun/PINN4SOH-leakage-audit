'''
Summarize run_benchmark.py results: the last [Test] line of each logging.txt is the test score of the
best-validation model. Run from the repository root:
    python "results analysis/benchmark summary.py" results/benchmark
'''
import os
import re
import sys
import pandas as pd

PROTOCOL = {('per_battery', 'per_battery'): 'P0', ('global', 'per_battery'): 'P1', ('global', 'train'): 'P2',
            ('global', 'causal'): 'P3', ('global', 'dual'): 'P4', ('per_battery', 'train'): 'P5'}
FOLDER = re.compile(r'^(?P<data>XJTU-[^-]+|TJU-\d|HUST|MIT)-(?P<model>(?:mlp|graybox)(?:-[\w.]+)*)-c_(?P<c>\w+?)-f_(?P<f>\w+)$')
TEST = re.compile(r'\[Test\] MSE: ([\d.e-]+), MAE: ([\d.e-]+), MAPE: ([\d.e-]+), RMSE: ([\d.e-]+)')
PHYS = re.compile(r'\[Physics\] (\{.*\})')


def main(root):
    rows = []
    for folder in sorted(os.listdir(root)):
        m = FOLDER.match(folder)
        if m is None:
            continue
        for exp in sorted(os.listdir(os.path.join(root, folder))):
            path = os.path.join(root, folder, exp, 'logging.txt')
            if not os.path.exists(path):
                continue
            text = open(path).read()
            tests = TEST.findall(text)
            if not tests:
                continue
            mse, mae, mape, rmse = map(float, tests[-1])
            row = {'data': m['data'], 'model': m['model'], 'protocol': PROTOCOL[(m['c'], m['f'])],
                   'experiment': exp, 'MAE': mae, 'MAPE': mape, 'RMSE': rmse}
            phys = PHYS.findall(text)
            if phys:
                row.update(eval(phys[-1]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(root, 'all_runs.csv'), index=False)

    summary = df.groupby(['data', 'model', 'protocol'])['RMSE'].agg(['mean', 'std', 'count']).reset_index()
    summary.to_csv(os.path.join(root, 'summary.csv'), index=False)
    table = summary.pivot_table(index='data', columns=['model', 'protocol'], values='mean')
    pd.set_option('display.width', 200)
    print('Mean test RMSE\n', table.round(4))
    for model in df.model.unique():
        t = table[model]
        if 'P0' in t:
            print(f'\n{model}: RMSE ratio vs P0 (original protocol)\n', t.div(t['P0'], axis=0).round(2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/benchmark')
