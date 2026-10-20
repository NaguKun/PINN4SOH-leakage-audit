'''
Merge pcdvn/fewshot.py evaluation folders that ran different methods on the same settings (same labeled draws) into
one folder, so that pcdvn/fewshot_analysis.py can compare them.
  python pcdvn/fewshot_merge.py results/fewshot_a_merged results/fewshot_a results/fewshot_a_gb results/fewshot_a_ctl
'''
import glob
import json
import os
import sys
import numpy as np


def main(dst, srcs):
    os.makedirs(os.path.join(dst, 'eval'), exist_ok=True)
    tags = sorted({os.path.basename(f)[:-5] for s in srcs for f in glob.glob(os.path.join(s, 'eval', '*.json'))})
    for tag in tags:
        res, arr = None, {}
        for s in srcs:
            f = os.path.join(s, 'eval', tag + '.json')
            if not os.path.exists(f):
                continue
            r = json.load(open(f))
            if res is None:
                res = r
            else:
                assert r['labeled'] == res['labeled'], (tag, s)
                res.update({k: v for k, v in r.items() if '|' in k})
            arr.update(dict(np.load(f[:-5] + '.npz')))
        with open(os.path.join(dst, 'eval', tag + '.json'), 'w') as f:
            json.dump(res, f)
        np.savez_compressed(os.path.join(dst, 'eval', tag + '.npz'), **arr)
    print(f'{len(tags)} settings merged into {dst}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
