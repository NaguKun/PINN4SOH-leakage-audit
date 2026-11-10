'''
Run pcdvn/stitch.py over groups x scenarios x seeds in parallel (CPU).
  python pcdvn/run_stitch.py --groups XJTU:2C bl:CALCE --scenarios random topup --seeds 3 --out results/stitch
  python pcdvn/run_stitch.py --script kstitch.py --scenarios noisy --seeds 3 --out results/kstitch
'''
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

GROUPS = ['XJTU:2C', 'XJTU:3C', 'XJTU:R2.5', 'TJU:0', 'TJU:1', 'HUST', 'MIT'] + \
         [f'bl:{d}' for d in ['CALCE', 'HNEI', 'ISU_ILCC', 'MICH', 'MICH_EXP', 'SDU', 'Stanford', 'Stanford_2', 'UL_PUR']]


def run(job):
    group, scenario, seed, out, extra, script = job
    tag = f'{group.replace(":", "-")}-{scenario}-seed{seed}'
    if os.path.exists(os.path.join(out, tag + '.csv')):
        return tag, 0
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with open(os.path.join(out, 'logs', tag + '.out'), 'w') as f:
        code = subprocess.call([sys.executable, os.path.join(os.path.dirname(__file__), script), '--group', group,
                                '--scenario', scenario, '--seed', str(seed), '--out', out] + extra,
                               stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f'[{"ok" if code == 0 else "FAILED"}] {tag}', flush=True)
    return tag, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='+', default=GROUPS)
    ap.add_argument('--scenarios', nargs='+', default=['random'])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--out', default='results/stitch')
    ap.add_argument('--script', default='stitch.py', help='stitch.py or kstitch.py (same arguments)')
    args, extra = ap.parse_known_args()
    jobs = [(g, s, k, args.out, extra, args.script) for g, s, k in itertools.product(args.groups, args.scenarios, range(args.seeds))]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(run, jobs))
    failed = [t for t, c in res if c]
    print(f'done, {len(failed)} failed: {failed}', flush=True)


if __name__ == '__main__':
    main()
