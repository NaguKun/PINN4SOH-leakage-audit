'''
Run pcdvn/partial.py over groups x models x seeds in parallel, spreading jobs over the available GPUs.
  python pcdvn/run_partial.py --groups XJTU:2C XJTU:3C TJU:0 --models dq gbmw wcnn wtrans --seeds 5 --out results/partial
'''
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor


def run(job):
    group, model, seed, out, gpu, extra = job
    data, batch = group.split(':') if ':' in group else (group, None)
    name = f'{data}-{batch}-{model}-seed{seed}' if batch else f'{data}-{model}-seed{seed}'
    if os.path.exists(os.path.join(out, name + '.json')):
        return name, 0
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), 'partial.py'), '--data', data,
           '--model', model, '--seed', str(seed), '--out', out] + (['--batch', batch] if batch else []) + extra
    with open(os.path.join(out, 'logs', name + '.out'), 'w') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'[{"ok" if code == 0 else "FAILED"}] {name}', flush=True)
    return name, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', required=True)
    ap.add_argument('--models', nargs='+', default=['dq', 'gbmw', 'wcnn', 'wtrans'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='results/partial')
    args, extra = ap.parse_known_args()
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except ImportError:
        n_gpu = 0
    combos = list(itertools.product(args.groups, args.models, range(args.seeds)))
    combos.sort(key=lambda c: (c[1] in ('dq', 'gbmw'), not c[0].startswith('TJU')))   # long neural TJU jobs first
    jobs = [(g, m, s, args.out, (i % n_gpu) if n_gpu > 1 else None, extra) for i, (g, m, s) in enumerate(combos)]
    print(f'{len(jobs)} jobs on {args.workers} workers, {n_gpu} GPU(s)', flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(run, jobs))
    failed = [n for n, c in res if c != 0]
    print(f'done, {len(failed)} failed: {failed}', flush=True)


if __name__ == '__main__':
    main()
