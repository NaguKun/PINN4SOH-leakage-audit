'''
Leakage benchmark: every (dataset, model, protocol) runs main_graybox.py with repeated experiments,
several jobs in parallel. Protocols:
    P0  original:          cycle per_battery, features per_battery
    P1  no cycle leak:     cycle global,      features per_battery
    P2  no leak:           cycle global,      features train
    P3  causal relative:   cycle global,      features relative to the battery's first observed cycles
    P4  dual view:         cycle global,      features train + causal relative
    P5  missing cell:      cycle per_battery, features train (completes the 2x2 design with P0, P1, P2)
Usage: python run_benchmark.py --models mlp graybox --save_folder results/benchmark [main_graybox.py args]
'''
import argparse
import itertools
import os
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

PROTOCOLS = {
    'P0': ('per_battery', 'per_battery'),
    'P1': ('global', 'per_battery'),
    'P2': ('global', 'train'),
    'P3': ('global', 'causal'),
    'P4': ('global', 'dual'),
    'P5': ('per_battery', 'train'),
}
# Per-dataset hyperparameters of the original scripts (main_XJTU.py, main_TJU.py, main_HUST.py, main_MIT.py),
# for the options that main_graybox.py shares with them; selected with --orig_hp (default off)
ORIG_HP = {
    'XJTU': ['--batch_size', '256', '--early_stop', '20', '--lr_F', '0.001', '--alpha', '0.7', '--beta', '0.2'],
    'TJU': ['--batch_size', '512', '--early_stop', '20', '--lr_F', '0.001', '--alpha', '1', '--beta', '0.05'],
    'HUST': ['--batch_size', '512', '--early_stop', '20', '--lr_F', '0.0005', '--alpha', '0.5', '--beta', '0.2'],
    'MIT': ['--batch_size', '512', '--early_stop', '10', '--lr_F', '0.001', '--alpha', '1', '--beta', '0.02'],
}
XJTU_BATCHES = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
TJU_BATCHES = ['0', '1', '2']


def jobs(args):
    targets = []
    if 'XJTU' in args.datasets:
        targets += [('XJTU', b) for b in XJTU_BATCHES if not args.batches or b in args.batches]
    if 'TJU' in args.datasets:
        targets += [('TJU', b) for b in TJU_BATCHES if not args.batches or b in args.batches]
    for data in ('HUST', 'MIT'):
        if data in args.datasets:
            targets.append((data, None))
    for (data, batch), model, protocol in itertools.product(targets, args.models, args.protocols):
        cycle_norm, feature_norm = PROTOCOLS[protocol]
        # pikan: USTC-AI4EEE/PIKAN model classes unchanged, full upstream alpha x beta grid (main_pikan.py)
        script = ['main_pikan.py'] if model == 'pikan' else ['main_graybox.py', '--F_type', model]
        base = [sys.executable] + script + ['--data', data,
                '--cycle_norm', cycle_norm, '--feature_norm', feature_norm, '--save_folder', args.save_folder]
        if batch is not None:
            base += ['--batch', batch]
        if args.orig_hp:
            base += ORIG_HP[data]
        if args.split_seeds:
            # one job per seed, so a single (group, protocol) still uses every worker
            for seed in range(args.seed_offset, args.seed_offset + args.experiments):
                yield (f'{data}-{batch}-{model}-{protocol}-seed{seed}',
                       base + ['--experiments', '1', '--seed_offset', str(seed)] + args.extra)
        else:
            yield (f'{data}-{batch}-{model}-{protocol}',
                   base + ['--experiments', str(args.experiments), '--seed_offset', str(args.seed_offset)] + args.extra)


N_GPUS = int(os.environ.get('BENCH_GPUS', '0'))   # set by the Kaggle GPU kernel; jobs are spread over the GPUs


def run(job):
    name, cmd = job
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if N_GPUS > 0:
        env['CUDA_VISIBLE_DEVICES'] = str(zlib.crc32(name.encode()) % N_GPUS)
    tag = '-'.join(a.lstrip('-') for a in cmd[cmd.index('--save_folder') + 2:])  # extra args, e.g. p_init-2
    log = os.path.join('benchmark_logs', name + (f'-{tag}' if tag else '') + '.out')
    with open(log, 'w') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'[{"ok" if code == 0 else "FAILED " + str(code)}] {name}', flush=True)
    return name, code


def main():
    parser = argparse.ArgumentParser('Leakage benchmark')
    parser.add_argument('--datasets', nargs='+', default=['XJTU', 'HUST'], choices=['XJTU', 'HUST', 'TJU', 'MIT'])
    parser.add_argument('--models', nargs='+', default=['mlp', 'graybox'], choices=['mlp', 'graybox', 'pikan'])
    parser.add_argument('--protocols', nargs='+', default=['P0', 'P1', 'P2'], choices=list(PROTOCOLS))
    parser.add_argument('--experiments', type=int, default=10)
    parser.add_argument('--batches', nargs='+', default=None, help='restrict XJTU/TJU to these batches')
    parser.add_argument('--seed_offset', type=int, default=0, help='first seed; experiments use seeds offset..offset+n-1')
    parser.add_argument('--split_seeds', action='store_true', help='one job per seed (parallel within a group)')
    parser.add_argument('--orig_hp', action='store_true', help='per-dataset hyperparameters of the original scripts')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--save_folder', type=str, default='results/benchmark')
    # unknown arguments are passed to main_graybox.py, e.g. --epochs 2 for a smoke test
    args, extra = parser.parse_known_args()
    args.extra = extra

    os.makedirs('benchmark_logs', exist_ok=True)
    job_list = list(jobs(args))
    print(f'{len(job_list)} jobs on {args.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, job_list))
    failed = [name for name, code in results if code != 0]
    print(f'done, {len(failed)} failed: {failed}', flush=True)


if __name__ == '__main__':
    main()
