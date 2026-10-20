'''
Extract REAL partial charges and reference capacities from the NASA Randomized Battery Usage data set
(Bole, Kulkarni and Daigle, PHM 2014; 28 18650 cells, RW1-RW28).

Per cell, in time order:
  charges     every field charge (with the rest voltage just before it, when the previous step is a rest, and the
              first voltage of the step, from which the ohmic jump V_first - V_rest = I R is measured): the random-walk charge steps of parts 1 and 3 (5 min at a random current of 0.75-4.5 A,
              ending earlier at 4.2 V) and the charges after random-walk discharge of parts 2 and 4-7 (charge to full from
              the state of charge the random discharges left). Kept: the constant-current part (|I| within 5% of its
              median), as time, voltage and accumulated charge (Ah), with the mean current.
  references  the 2 A reference discharges (3.2 V cut-off) performed every 1500 random-walk steps: capacity in Ah and
              the time at which they start. Reference charges and pulsed profiles are not used as inputs.
Output: <out>/<cell>.npz with flat arrays of charge samples (step index, t, V, Q) and per-step metadata.
  python rawcurves/extract_nasa_rw.py "rawdata/nasa_rw/11. Randomized Battery Usage Data Set" data/nasa_rw
'''
import glob
import os
import sys
import numpy as np
import scipy.io

FIELD_CHARGES = ('charge (random walk)', 'charge (after random walk discharge)')


def extract(path):
    d = scipy.io.loadmat(path, simplify_cells=True)['data']
    steps = d['step']
    s_idx, s_t, s_v, s_q, meta, refs = [], [], [], [], [], []
    prev = None
    for s in steps:
        com = s['comment']
        before, prev = prev, s
        t = np.atleast_1d(s['time']).astype(float)
        if com == 'reference discharge':
            rt = np.atleast_1d(s['relativeTime']).astype(float)
            cap = float(np.trapz(np.atleast_1d(s['current']).astype(float), rt) / 3600.0)
            if cap > 0.2:
                refs.append((t[0], cap))
            continue
        if com not in FIELD_CHARGES:
            continue
        i = -np.atleast_1d(s['current']).astype(float)            # charging current is negative in the files
        v = np.atleast_1d(s['voltage']).astype(float)
        if len(i) < 5 or np.median(i) <= 0.1:
            continue
        med = np.median(i[i >= 0.9 * np.max(i)])                   # CC current: the plateau near the maximum
        cc = np.abs(i - med) <= 0.05 * med
        start = int(np.argmax(cc))                                 # skip a short ramp before the plateau
        stop = np.flatnonzero(~cc[start:])                         # end at the first sample that leaves the CC band
        end = start + (stop[0] if len(stop) else len(i) - start)
        if end - start < 5:
            continue
        i, v, t = i[start:], v[start:], t[start:]
        end -= start
        tt, vv, ii = t[:end], v[:end], i[:end]
        q = np.concatenate([[0.0], np.cumsum(0.5 * (ii[1:] + ii[:-1]) * np.diff(tt)) / 3600.0])
        k = len(meta)
        s_idx.append(np.full(end, k)); s_t.append(tt); s_v.append(vv); s_q.append(q)
        # voltage at the end of a rest right before this charge (for the ohmic jump at its start); NaN otherwise
        vrest = float(np.atleast_1d(before['voltage'])[-1]) if before is not None and before['type'] == 'R' else np.nan
        vfirst = float(np.atleast_1d(s['voltage'])[0])
        meta.append((tt[0], med, vv[0], vv[-1], q[-1], vrest, vfirst))
    meta = np.array(meta)
    refs = np.array(refs)
    return {'idx': np.concatenate(s_idx).astype(np.int32), 't': np.concatenate(s_t), 'v': np.concatenate(s_v).astype(np.float32),
            'q': np.concatenate(s_q).astype(np.float32), 'step_t': meta[:, 0], 'step_i': meta[:, 1].astype(np.float32),
            'step_v0': meta[:, 2].astype(np.float32), 'step_v1': meta[:, 3].astype(np.float32),
            'step_q': meta[:, 4].astype(np.float32), 'step_vrest': meta[:, 5], 'step_vfirst': meta[:, 6], 'ref_t': refs[:, 0], 'ref_cap': refs[:, 1],
            'procedure': str(d['procedure'])}


def main(root, out):
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(root, '**', 'Matlab', '*.mat'), recursive=True)):
        cell = os.path.basename(path)[:-4]
        r = extract(path)
        np.savez_compressed(os.path.join(out, cell + '.npz'), **r)
        print(f"{cell:5s} {r['procedure'][:55]:55s} charges {len(r['step_t']):6d} median dV "
              f"{np.median(r['step_v1'] - r['step_v0']):.3f} V, I {np.median(r['step_i']):.2f} A; references "
              f"{len(r['ref_t'])} ({r['ref_cap'][0]:.3f} -> {r['ref_cap'][-1]:.3f} Ah)", flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
