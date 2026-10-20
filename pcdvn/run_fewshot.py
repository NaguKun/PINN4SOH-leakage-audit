'''
Run pcdvn/fewshot.py for several targets on the available GPUs: one pretraining per target (leave-source-out), then
the label-scarce evaluation of every group of that target. Jobs are spread over GPUs; a target's evaluations start
when its pretraining is done.
  python pcdvn/run_fewshot.py --targets XJTU TJU HUST MIT --corpus data/curves /kaggle/tmp/bl_curves --out results/fewshot
Extra arguments are passed to both stages (e.g. --steps 30000, --ft_steps 800).
'''
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from fewshot import GROUPS

PRE_ARGS = {'--steps', '--batch', '--lr', '--max_cycles'}


def split_extra(extra):
    pre, ev, i = [], [], 0
    while i < len(extra):
        j = i + 1
        while j < len(extra) and not extra[j].startswith('--'):
            j += 1
        (pre if extra[i] in PRE_ARGS else ev).extend(extra[i:j])
        i = j
    return pre, ev


def call(cmd, gpu, log):
    env = dict(os.environ)
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, 'w') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'[{"ok" if code == 0 else "FAILED"}] {os.path.basename(log)}', flush=True)
    return code


def target_jobs(target, gpu, args, pre, ev):
    script = os.path.join(os.path.dirname(__file__), 'fewshot.py')
    codes = []
    if not os.path.exists(os.path.join(args.out, f'ccp-wo{target}.pt')):
        codes.append(call([sys.executable, script, 'pretrain', '--target', target, '--corpus', *args.corpus,
                           '--out', args.out] + pre, gpu, os.path.join(args.out, 'logs', f'pretrain-{target}.out')))
    for g in GROUPS[target]:
        codes.append(call([sys.executable, script, 'eval', '--target', target, '--group', str(g), '--curves',
                           args.curves, '--out', args.out] + ev, gpu,
                          os.path.join(args.out, 'logs', f'eval-{target}-{g}.out')))
    return max(codes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', nargs='+', default=list(GROUPS))
    ap.add_argument('--corpus', nargs='+', default=['data/curves'])
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--out', default='results/fewshot')
    ap.add_argument('--per_gpu', type=int, default=2)
    ap.add_argument('--hours', type=float, default=11.0, help='no new evaluation setting starts after this budget')
    args, extra = ap.parse_known_args()
    os.environ['FEWSHOT_DEADLINE'] = str(time.time() + 3600 * args.hours)
    pre, ev = split_extra(extra)
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except ImportError:
        n_gpu = 0
    gpus = [i % n_gpu if n_gpu else None for i in range(len(args.targets))]
    with ThreadPoolExecutor(max(1, n_gpu) * args.per_gpu) as ex:
        codes = list(ex.map(lambda tg: target_jobs(tg[0], tg[1], args, pre, ev), zip(args.targets, gpus)))
    sys.exit(max(codes))


if __name__ == '__main__':
    main()
