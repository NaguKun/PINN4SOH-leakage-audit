'''
Run the PC-DVN harness over groups x models x seeds in parallel; existing results are skipped.
  python pcdvn/run.py --groups XJTU --models all --seeds 5 --workers 8 --out results/pcdvn
'''
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from harness import XJTU_BATCHES, NEURAL, CLASSIC

GROUPS = {'XJTU': [('XJTU', b) for b in XJTU_BATCHES], 'TJU': [('TJU', b) for b in '012'],
          'HUST': [('HUST', None)], 'MIT': [('MIT', None)]}


def run(job):
    (data, batch), model, seed, out, extra, pool, onehot, gpu = job
    if pool == 'group':
        group, tag = (f'{data}-{batch}' if batch is not None else data), model
    else:
        # the first group of the pooled unit is used to detect finished jobs
        group = {'XJTU': 'XJTU-2C', 'TJU': 'TJU-0'}.get(data, 'XJTU-2C') if pool == 'dataset' else 'XJTU-2C'
        tag = f'{model}@{pool}' + ('+oh' if onehot else '')
    if '--source' in extra and extra[extra.index('--source') + 1] == 'curves':   # same naming as harness.py
        if '--curve_window' in extra:
            lo, hi = (float(v) for v in extra[extra.index('--curve_window') + 1].split(','))
            tag += f'#curves[{lo:g},{hi:g}]'
        else:
            tag += '#curves'
        tag += '+noscalar' if '--no_scalars' in extra else ''
    if os.path.exists(os.path.join(out, f'{group}-{tag}-seed{seed}.json')):
        return group, tag, seed, 0
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), 'harness.py'), '--model', model, '--pool', pool,
           '--seed', str(seed), '--out', out] + (['--data', data] if data is not None else []) \
        + (['--batch', batch] if batch is not None else []) + (['--onehot'] if onehot else []) + extra
    model = tag
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if gpu is not None:                       # spread workers over the available GPUs (e.g. Kaggle T4 x2)
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    with open(os.path.join(out, 'logs', f'{group}-{model}-seed{seed}.out'), 'w') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'[{"ok" if code == 0 else "FAILED"}] {group} {model} seed{seed}', flush=True)
    return group, model, seed, code


def main():
    ap = argparse.ArgumentParser('PC-DVN grid')
    ap.add_argument('--groups', nargs='+', default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument('--models', nargs='+', default=['all'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', default='results/pcdvn')
    ap.add_argument('--pool', default='group', choices=['group', 'dataset', 'all'])
    ap.add_argument('--onehot', action='store_true')
    ap.add_argument('--batches', nargs='+', default=None, help='only these batches, e.g. 2C 3C R2.5 0 1')
    args, extra = ap.parse_known_args()   # unknown arguments go to harness.py
    models = CLASSIC + NEURAL if args.models == ['all'] else args.models
    if args.models == ['all'] and 'curves' not in extra:
        models = [m for m in models if m != 'cnn']   # the CNN needs --source curves
    if args.pool == 'group':
        targets = [t for g in args.groups for t in GROUPS[g] if args.batches is None or t[1] is None or t[1] in args.batches]
    elif args.pool == 'dataset':
        targets = [(g, None) for g in args.groups if len(GROUPS[g]) > 1]   # HUST and MIT are single groups
    else:
        targets = [(None, None)]
    # largest datasets first so the long jobs start early
    size = {'HUST': 0, 'MIT': 1, 'TJU': 2, 'XJTU': 3, None: 0}
    jobs = sorted(itertools.product(targets, models, range(args.seeds), [args.out], [extra], [args.pool], [args.onehot]),
                  key=lambda j: (size[j[0][0]], j[1] in CLASSIC))
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except ImportError:
        n_gpu = 0
    jobs = [j + ((i % n_gpu) if n_gpu > 1 else None,) for i, j in enumerate(jobs)]
    print(f'{len(jobs)} jobs on {args.workers} workers, {n_gpu} GPU(s)', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, jobs))
    failed = [r[:3] for r in results if r[3] != 0]
    print(f'done, {len(failed)} failed: {failed}', flush=True)


if __name__ == '__main__':
    main()
