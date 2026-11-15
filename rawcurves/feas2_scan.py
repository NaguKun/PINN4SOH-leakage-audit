'''
Stage PI11, step 1: INPUTS-ONLY structure / feasibility scan of candidate datasets (standalone Kaggle kernel with internet; never run
on the Mac). Only time, voltage, current, temperature are read. No capacity column is loaded (usecols), no discharge duration or
throughput is written (discharge segments are stored with start time, median current, start / end voltage and a >= 1800 s flag only).
Output per cell: charge segments (rest before / after, CC current, end current / voltage, R30), discharge segments (as above),
and a printed run-length dump of the first segments of a few cells. F1-F5 are evaluated from these tables afterwards.

  python feas2_scan.py --dataset nextbms --work /tmp/nx --out /kaggle/working/feas_nextbms
'''
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import numpy as np
import pandas as pd

MERGE_GAP = 30.0
MIN_CHG = 900.0
MIN_DIS = 600.0
PRE_MAX = 7200.0
NX = 'https://zenodo.org/api/records/22301764/files/4_Ageing.7z/content'
NX_NOM = 58.0


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    for k in range(8):
        try:
            tmp = path + '.part'
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=600) as r, open(tmp, 'wb') as f:
                while True:
                    b = r.read(1 << 24)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, path)
            return path
        except Exception as e:                                        # noqa: BLE001
            print(f'  retry {k} {url}: {e}', flush=True)
            time.sleep(30 * (k + 1))
    raise RuntimeError(url)


def runs_of(mask, t):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    runs = [[s, e] for s, e in zip(idx[::2], idx[1::2])]
    merged = []
    for s, e in runs:
        if merged and t[s] - t[merged[-1][1] - 1] <= MERGE_GAP:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def segments(t, i, v, temp, thr):
    '''Charge (I > thr) and discharge (I < -thr) segments with rests before / after (contiguous |I| <= thr, <= PRE_MAX).'''
    n = len(t)
    rest = np.abs(i) <= thr
    chg = [r for r in runs_of(i > thr, t) if t[r[1] - 1] - t[r[0]] >= MIN_CHG]
    dis = [r for r in runs_of(i < -thr, t) if t[r[1] - 1] - t[r[0]] >= MIN_DIS]
    rows_c, rows_d = [], []
    for kind, lst, rows in (('C', chg, rows_c), ('D', dis, rows_d)):
        for s, e in lst:
            k = s
            while k - 1 >= 0 and rest[k - 1] and t[s - 1] - t[k - 1] <= PRE_MAX:
                k -= 1
            pre = float(t[s - 1] - t[k]) if k < s else 0.0
            m = e
            while m < n and rest[m] and t[m] - t[e - 1] <= PRE_MAX:
                m += 1
            post = float(t[m - 1] - t[e - 1]) if m > e else 0.0
            dt = t[s:e] - t[s]
            early = (dt >= 30) & (dt <= 300)
            icc = float(np.median(i[s:e][early])) if early.sum() >= 2 else float(np.median(i[s:min(e, s + 4)]))
            d = {'kind': kind, 't0': float(t[s]), 'rest_pre': pre, 'rest_post': post, 'i_cc': icc,
                 'i_end': float(i[e - 1]), 'v_start': float(v[s]), 'v_end': float(v[e - 1]),
                 'at_start': k == 0, 'at_end': m >= n,
                 'gap_pre': float(t[s] - t[s - 1]) if s > 0 else np.nan,        # logging gap right before the segment (s)
                 'gap_post': float(t[e] - t[e - 1]) if e < n else np.nan}
            if kind == 'C':
                k30 = s + int(np.searchsorted(dt, 30.0))
                d['t1'] = float(t[e - 1])
                d['dur'] = float(t[e - 1] - t[s])
                d['v_max'] = float(np.max(v[s:e]))
                d['r30'] = (float(v[k30]) - float(v[s - 1])) / icc if (k < s and k30 < e and icc > 0) else np.nan
                d['temp'] = float(np.nanmean(temp[s:e])) if temp is not None else np.nan
            else:
                d['long'] = bool(t[e - 1] - t[s] >= 1800)    # flag only: no duration / throughput is stored for discharges
            rows.append(d)
    return pd.DataFrame(rows_c), pd.DataFrame(rows_d)


def dump_runs(c, d, nom, n=60, skip=0):
    '''Run-length dump (chronological): C / D segment with C-rate; charge durations and rests only (no discharge duration).'''
    a = c.assign(kind='C')[['t0', 'kind', 'i_cc', 'dur', 'rest_pre', 'rest_post', 'v_start', 'v_end']]
    b = d.assign(kind='D', dur=np.nan)[['t0', 'kind', 'i_cc', 'dur', 'rest_pre', 'rest_post', 'v_start', 'v_end']]
    x = pd.concat([a, b]).sort_values('t0').iloc[skip:skip + n]
    for _, r in x.iterrows():
        print(f"   {r.kind} t0={r.t0:9.0f} I={r.i_cc / nom:6.3f}C dur={r.dur:7.0f} pre={r.rest_pre:6.0f} post={r.rest_post:6.0f} "
              f"v {r.v_start:.3f}->{r.v_end:.3f}", flush=True)


# ------------------------------------------------------------------------------------------------ NEXTBMS (TNO / AIT)
def read_nx(path):
    with open(path, newline='', encoding='utf8') as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        first = next(rd)
    col = {}
    for j, h in enumerate(head):
        hl = h.lower()
        if hl == 'time':
            col['t'] = j
        elif hl.startswith('voltage'):
            col['v'] = j
        elif hl.startswith('current'):
            col['i'] = j
        elif hl.startswith('cell temp'):
            col['T'] = j
    use = sorted(col.values())
    d = pd.read_csv(path, usecols=use, skiprows=[1], dtype=np.float64, encoding='utf8', engine='c')
    names = {j: k for k, j in col.items()}
    d = d.rename(columns={d.columns[use.index(j)]: names[j] for j in use})
    t = np.cumsum(d['t'].values)               # first data row (absolute timestamp) dropped; t = 0 at the second row
    v = d['v'].values
    i = d['i'].values
    temp = d['T'].values if 'T' in d else None
    ok = (v > 0) & (v < 5)                     # documented single-sample spikes outside the physical window
    return head, first[0], t[ok], i[ok], v[ok], (temp[ok] if temp is not None else None)


def scan_nx_file(path, out, state):
    cell = os.path.basename(os.path.dirname(path))
    t0 = time.time()
    head, ts0, t, i, v, temp = read_nx(path)
    thr = 0.002 * float(np.nanpercentile(np.abs(i), 99.9))
    c, d = segments(t, i, v, temp, thr)
    c['cell'] = cell
    d['cell'] = cell
    c.to_csv(os.path.join(out, f'charges_{cell}.csv.gz'), index=False)
    d.to_csv(os.path.join(out, f'discharges_{cell}.csv.gz'), index=False)
    info = {'cell': cell, 'rows': int(len(t)), 'days': float(t[-1] / 86400), 'thr_A': thr, 'header': head, 'first_ts': ts0,
            'p999_abs_I': float(np.nanpercentile(np.abs(i), 99.9)), 'n_charges': int(len(c)), 'n_dis': int(len(d)),
            'tmean': float(np.nanmean(temp)) if temp is not None else np.nan}
    with open(os.path.join(out, 'cells_info.jsonl'), 'a') as fh:
        fh.write(json.dumps(info, default=str) + '\n')
    print(f'cell {cell}: {info["rows"]} rows {info["days"]:.0f} d, {len(c)} charges, {len(d)} discharges, thr {thr:.3f} A, '
          f'header {head} ({time.time() - t0:.0f} s)', flush=True)
    state['n'] += 1
    if state['n'] <= 3:
        print(f'--- run dump {cell} (first 70 segments) ---', flush=True)
        dump_runs(c, d, NX_NOM, 70)
        if len(c) > 400:
            print(f'--- run dump {cell} (segments 1000-1060) ---', flush=True)
            dump_runs(c, d, NX_NOM, 60, 1000)


def run_nextbms(work, out):
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    arc = fetch(NX, os.path.join(work, '4_Ageing.7z'))
    print('archive', os.path.getsize(arc), 'bytes', flush=True)
    dst = os.path.join(work, 'ex')
    os.makedirs(dst, exist_ok=True)
    excl = ['-xr!Overview*', '-xr!OCPDis*', '-xr!*.png', '-xr!*EIS*', '-xr!*Calendar*', '-xr!*impedance*']
    exe = shutil.which('7z') or shutil.which('7zz') or shutil.which('7za')
    if exe is None:
        subprocess.call('apt-get install -y p7zip-full > /dev/null 2>&1', shell=True)
        exe = shutil.which('7z') or shutil.which('7za')
    if exe is not None:
        print('extractor', exe, flush=True)
        proc = subprocess.Popen([exe, 'x', '-y', '-bso0', '-bsp0', f'-o{dst}', arc] + excl)
        alive = lambda: proc.poll() is None            # noqa: E731
    else:
        subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'py7zr'])
        import py7zr
        flag = {'done': False}

        def job():
            with py7zr.SevenZipFile(arc) as z:
                names = [n for n in z.getnames() if not re.search(r'Overview|OCPDis|\.png$|EIS|Calendar|impedance', n)]
                print('py7zr members', len(names), flush=True)
                z.extract(path=dst, targets=names)
            flag['done'] = True
        th = threading.Thread(target=job, daemon=True)
        th.start()
        alive = lambda: not flag['done']               # noqa: E731
    done, state, t_wait = set(), {'n': 0}, time.time()
    while True:
        files = sorted(glob.glob(os.path.join(dst, '**', '*'), recursive=True), key=lambda p: os.path.getmtime(p))
        files = [f for f in files if os.path.isfile(f)]
        running = alive()
        cand = [f for f in files if f not in done]
        for k, f in enumerate(cand):
            last = (k == len(cand) - 1)
            if running and last:
                break                                   # the newest file may still be written
            b = os.path.basename(f)
            if b.lower().endswith('.md') or b.lower().startswith('dataoverview'):
                print(f'##### DOC {os.path.relpath(f, dst)} #####\n' + open(f, encoding='utf8', errors='ignore').read()[:12000], flush=True)
            elif re.fullmatch(r'Cell_\d+\.csv', b) and 'Cyclic' in f:
                try:
                    scan_nx_file(f, out, state)
                except Exception as e:                  # noqa: BLE001
                    print(f'ERROR {f}: {e}', flush=True)
            else:
                print('skipped file', os.path.relpath(f, dst), os.path.getsize(f), flush=True)
            done.add(f)
            try:
                if not b.lower().endswith('.md'):
                    os.remove(f)
            except OSError:
                pass
        if not running and not [f for f in files if f not in done]:
            break
        time.sleep(5)
    print('tree:', sorted(os.path.relpath(f, dst) for f in done)[:80], flush=True)

# ------------------------------------------------------------------------------------------------ WMG first-life (LG M50, Mendeley)
WMG_API = 'https://data.mendeley.com/public-api/datasets/rvhjw633df'
WMG_NOM = 5.0
WMG_COLS = ['Step', 'Status', 'Prog Time', 'Cycle', 'Procedure', 'Voltage', 'Current', 'LogTemp001']   # AhAccu / AhPrev / WhAccu never read


def wmg_files():
    d = json.load(urllib.request.urlopen(urllib.request.Request(WMG_API, headers={'User-Agent': 'Mozilla/5.0'}), timeout=120))
    out = []
    for f in d['files']:
        n = f['filename']
        if not n.lower().endswith('.csv') or '2nd' in n.lower() or '0C_0C' in n:
            continue
        m = re.match(r'(?i)^cell\s*0*(\d+)', n)
        if not m:
            continue
        rpt = bool(re.search(r'(?i)_RPTx?_', n))
        k = re.search(r'(\d+)cyc_25degC', n)
        out.append({'cell': int(m.group(1)), 'name': n, 'rpt': rpt, 'rpt_cyc': int(k.group(1)) if (rpt and k) else -1,
                    'url': f['content_details']['download_url'], 'size': f['size']})
    return pd.DataFrame(out)


def wmg_read(path):
    """Header row located by name (the file header is 14-16 lines in different variants); columns mapped by normalised name
    (lower case, no spaces); AhAccu / AhPrev / WhAccu are never selected. Raises ValueError if no usable header."""
    with open(path, encoding='utf8', errors='ignore') as fh:
        head = [fh.readline() for _ in range(40)]
    hi = None
    for k, l in enumerate(head):
        ln = l.lower().replace(' ', '')
        if 'voltage' in ln and 'current' in ln and 'progtime' in ln:
            hi = k
            break
    if hi is None:
        raise ValueError('no header row with Prog Time / Voltage / Current in the first 40 lines')
    meta = {}
    for l in head[:hi]:
        a = l.rstrip('\n').split(',', 1)
        if len(a) == 2 and a[0].strip():
            meta[a[0].strip()] = a[1].strip(', ')
    names = [c.strip().lower().replace(' ', '') for c in head[hi].rstrip('\n').split(',')]
    want = {'step': 'Step', 'status': 'Status', 'progtime': 'Prog Time', 'cycle': 'Cycle', 'procedure': 'Procedure',
            'voltage': 'Voltage', 'current': 'Current', 'logtemp001': 'LogTemp001'}
    pos = {want[n]: j for j, n in enumerate(names) if n in want}
    miss = [v for v in ('Prog Time', 'Voltage', 'Current', 'Status') if v not in pos]
    if miss:
        raise ValueError(f'missing columns {miss}; header {names}')
    cols = sorted(pos, key=lambda c: pos[c])
    skip = hi + 1 + (1 if head[hi + 1].lstrip().startswith('[') else 0)
    d = pd.read_csv(path, skiprows=skip, header=None, usecols=[pos[c] for c in cols], names=cols, encoding='utf8',
                    engine='python' if False else 'c', on_bad_lines='skip', low_memory=False)
    for c in ('Prog Time', 'Voltage', 'Current', 'Step', 'Cycle', 'LogTemp001'):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    if 'LogTemp001' not in d:
        d['LogTemp001'] = np.nan
    if 'Procedure' not in d:
        d['Procedure'] = ''
    d = d.dropna(subset=['Prog Time', 'Voltage', 'Current'])
    start = pd.NaT
    for key in ('Start Time', 'StartTime'):
        if key in meta:
            start = pd.to_datetime(meta[key], format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
            if pd.isna(start):
                start = pd.to_datetime(meta[key], errors='coerce')
    return meta, start, d


def run_wmg(work, out):
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    fl = wmg_files()
    print('files', len(fl), 'rpt', int(fl.rpt.sum()), 'cells', sorted(fl.cell.unique()), 'MB', fl['size'].sum() // 10**6, flush=True)
    fl.drop(columns=['url']).to_csv(os.path.join(out, 'file_list.csv'), index=False)
    summ = []
    for cell, g in fl.groupby('cell'):
        t0w = time.time()
        parts, fsum = [], []
        for _, r in g.iterrows():
            p = fetch(r['url'], os.path.join(work, 'cur.csv'))
            try:
                meta, start, d = wmg_read(p)
            except Exception as e:                                                  # noqa: BLE001
                print(f'  ERROR {r["name"]}: {e}', flush=True)
                os.remove(p)
                continue
            os.remove(p)
            if pd.isna(start) or not len(d):
                print(f'  skip {r["name"]}: start {start} rows {len(d)}', flush=True)
                continue
            st = d['Status'].astype(str).str.upper()
            sgn = 1.0
            cha = d.loc[st.str.startswith('CHA'), 'Current']
            if len(cha) and float(cha.median()) < 0:
                sgn = -1.0
            t_abs = start.timestamp() + np.maximum.accumulate(d['Prog Time'].values)
            dt = np.diff(t_abs)
            fsum.append({'cell': cell, 'name': r['name'], 'rpt': r['rpt'], 'rpt_cyc': r['rpt_cyc'], 'start': start,
                         'end': pd.Timestamp(t_abs[-1], unit='s'), 'rows': int(len(d)), 'dt_med': float(np.median(dt)) if len(dt) else np.nan,
                         'dt_p99': float(np.percentile(dt, 99)) if len(dt) else np.nan, 'sign': sgn,
                         'statuses': dict(st.value_counts().head(8)),
                         'med_I_by_status': {k: round(float(v), 3) for k, v in (d['Current'] * sgn).groupby(st).median().items()},
                         'v_min': float(d['Voltage'].min()), 'v_max': float(d['Voltage'].max()),
                         'program': meta.get('Program', ''), 'temp_med': float(np.nanmedian(d['LogTemp001'])),
                         'procedures': list(pd.unique(d['Procedure'].astype(str)))[:6]})
            parts.append((t_abs, d['Current'].values * sgn, d['Voltage'].values, d['LogTemp001'].values, len(fsum) - 1))
        fs = pd.DataFrame(fsum).sort_values('start').reset_index(drop=True)
        # stitch in start-time order; a file that starts before the previous one ended (duplicates) is excluded and listed
        fs['overlap'] = False
        order = list(fs.index)
        keep, prev_end = [], -1e18
        for k in order:
            s0 = fs.loc[k, 'start'].timestamp()
            if s0 < prev_end - 60:
                fs.loc[k, 'overlap'] = True
                continue
            keep.append(k)
            prev_end = fs.loc[k, 'end'].timestamp()
        # parts are indexed by position in fsum (unsorted), recover by name order
        idx_of = {fsum[j]['name'] + str(fsum[j]['start']): j for j in range(len(fsum))}
        t = np.concatenate([parts[idx_of[fs.loc[k, 'name'] + str(fs.loc[k, 'start'])]][0] for k in keep])
        i = np.concatenate([parts[idx_of[fs.loc[k, 'name'] + str(fs.loc[k, 'start'])]][1] for k in keep])
        v = np.concatenate([parts[idx_of[fs.loc[k, 'name'] + str(fs.loc[k, 'start'])]][2] for k in keep])
        tm = np.concatenate([parts[idx_of[fs.loc[k, 'name'] + str(fs.loc[k, 'start'])]][3] for k in keep])
        fstart = np.array([fs.loc[k, 'start'].timestamp() for k in keep])
        o = np.argsort(t, kind='stable')
        t, i, v, tm = t[o], i[o], v[o], tm[o]
        thr = 0.002 * float(np.nanpercentile(np.abs(i), 99.9))
        c, dd = segments(t, i, v, tm, thr)
        for tab in (c, dd):
            if len(tab):
                fi = np.clip(np.searchsorted(fstart, tab['t0'].values, side='right') - 1, 0, len(keep) - 1)
                tab['file'] = [fs.loc[keep[j], 'name'] for j in fi]
                tab['file_rpt'] = [bool(fs.loc[keep[j], 'rpt']) for j in fi]
                tab['rpt_cyc'] = [int(fs.loc[keep[j], 'rpt_cyc']) for j in fi]
                tab['cell'] = cell
        c.to_csv(os.path.join(out, f'charges_cell{cell}.csv.gz'), index=False)
        dd.to_csv(os.path.join(out, f'discharges_cell{cell}.csv.gz'), index=False)
        fs.drop(columns=[]).to_csv(os.path.join(out, f'files_cell{cell}.csv'), index=False)
        print(f'cell {cell}: {len(g)} files ({len(keep)} stitched, {int(fs["overlap"].sum())} overlap), '
              f'{len(t)} rows, thr {thr:.3f} A, {len(c)} charges, {len(dd)} discharges ({time.time() - t0w:.0f} s)', flush=True)
        print('   file sample:', fs[['name', 'rows', 'dt_med', 'sign', 'program']].head(3).to_dict('records'), flush=True)
        print('   statuses:', fs.iloc[0]['statuses'], 'med I by status', fs.iloc[0]['med_I_by_status'], flush=True)
        if cell in (5, 12):
            print(f'--- run dump cell {cell}, first 50 segments of the stitched series ---', flush=True)
            dump_runs(c, dd, WMG_NOM, 50)
            rp = c[c.file_rpt]
            if len(rp):
                t_first = float(rp.t0.iloc[min(2, len(rp) - 1)])
                print(f'--- run dump cell {cell}, around the 3rd RPT charge ---', flush=True)
                cc = c[(c.t0 >= t_first - 40000) & (c.t0 <= t_first + 60000)]
                ddd = dd[(dd.t0 >= t_first - 40000) & (dd.t0 <= t_first + 60000)]
                dump_runs(cc, ddd, WMG_NOM, 40)
        summ.append(fs.assign(cell=cell))
    pd.concat(summ).to_csv(os.path.join(out, 'files_all.csv'), index=False)

# ------------------------------------------------------------------------------------------------ BIT (Lu et al. 2022, Mendeley kw34hhw7xg) peek
BIT_API = 'https://data.mendeley.com/public-api/datasets/kw34hhw7xg'
CAP_PAT = re.compile(r'(容量|capacity|\bAh\b|\(Ah\)|能量|energy|\bWh\b|\(Wh\)|比容量)', re.I)


def pick_cols(cols):
    out = {}
    for c in cols:
        cs = str(c)
        if CAP_PAT.search(cs):
            continue
        low = cs.lower()
        if 't' not in out and re.search(r'(测试时间|test.?time|^time|时间)', low) and not re.search(r'(date|日期|step|工步)', low):
            out['t'] = c
        elif 'i' not in out and re.search(r'(电流|current)', low):
            out['i'] = c
        elif 'v' not in out and re.search(r'(电压|voltage)', low):
            out['v'] = c
        elif 'step' not in out and re.search(r'(工步类型|step.?type|状态|status)', low):
            out['step'] = c
        elif 'cyc' not in out and re.search(r'(循环|cycle)', low):
            out['cyc'] = c
        elif 'T' not in out and re.search(r'(温度|temp)', low):
            out['T'] = c
    return out


def peek_xlsx(path, nom, label):
    xl = pd.ExcelFile(path)
    print(f'## {label}: sheets {xl.sheet_names}', flush=True)
    for sh in xl.sheet_names:
        hdr = pd.read_excel(path, sheet_name=sh, nrows=0)
        print(f'   sheet {sh!r} columns: {list(hdr.columns)}', flush=True)
    sh = max(xl.sheet_names, key=lambda x: len(pd.read_excel(path, sheet_name=x, nrows=0).columns))
    cols = pick_cols(list(pd.read_excel(path, sheet_name=sh, nrows=0).columns))
    print('   chosen columns (capacity / energy columns are excluded by name):', cols, flush=True)
    d = pd.read_excel(path, sheet_name=sh, usecols=list(cols.values()))
    d.columns = [k for k, v in cols.items() if v in d.columns] if len(d.columns) == len(cols) else d.columns
    print('   rows', len(d), 'dtypes', {c: str(d[c].dtype) for c in d.columns}, flush=True)
    tcol = d['t']
    print('   time column first value:', tcol.iloc[0], '| second:', tcol.iloc[1], flush=True)
    if tcol.dtype == object:
        try:
            tt = pd.to_timedelta(tcol.astype(str)).dt.total_seconds().values
        except Exception:                                                       # noqa: BLE001
            tt = pd.to_datetime(tcol).astype('int64').values / 1e9
    elif np.issubdtype(tcol.dtype, np.datetime64):
        tt = tcol.astype('int64').values / 1e9
    else:
        tt = tcol.values.astype(float)
    tt = tt - tt[0]
    # unit guess: if the median step is > 3600 the column is probably in ms or days -> report only
    print('   median dt', float(np.median(np.diff(tt))), 's; span', float(tt[-1]), flush=True)
    i = d['i'].values.astype(float)
    v = d['v'].values.astype(float)
    if 'step' in d:
        print('   step types:', dict(d['step'].astype(str).value_counts().head(8)), flush=True)
        stt = d['step'].astype(str)
        print('   median current by step type:', {k: round(float(x), 3) for k, x in pd.Series(i).groupby(stt.values).median().items()}, flush=True)
    thr = 0.002 * float(np.nanpercentile(np.abs(i), 99.9))
    c, dd = segments(tt, i, v, None, thr)
    print(f'   thr {thr:.4f} A, {len(c)} charges, {len(dd)} discharges; p99.9|I| {float(np.nanpercentile(np.abs(i), 99.9)):.3f}', flush=True)
    dump_runs(c, dd, nom, 40)


def run_bitpeek(work, out):
    os.makedirs(work, exist_ok=True)
    d = json.load(urllib.request.urlopen(urllib.request.Request(BIT_API, headers={'User-Agent': 'Mozilla/5.0'}), timeout=120))
    fs = [f for f in d['files'] if f['filename'].endswith('.xlsx')]
    print('xlsx files', len(fs), 'MB', sum(f['size'] for f in fs) // 10**6, flush=True)
    fs.sort(key=lambda f: f['size'])
    first = [f for f in fs if 'first20' in f['filename']]
    cyc = [f for f in fs if 'first20' not in f['filename']]
    pick = [first[0], first[len(first) // 2], cyc[0], cyc[len(cyc) // 2]]
    for f in pick:
        p = fetch(f['content_details']['download_url'], os.path.join(work, 'cur.xlsx'))
        try:
            peek_xlsx(p, 2.4, f['filename'] + f' ({f["size"] // 10**6} MB)')
        except Exception as e:                                                  # noqa: BLE001
            print('   ERROR', f['filename'], repr(e), flush=True)
        os.remove(p)

def bit_one(args):
    """One BIT xlsx: only time / current / voltage / temperature / cycle index columns are read; charge + discharge segment tables out."""
    f, work, out = args
    name = f['filename']
    try:
        p = fetch(f['content_details']['download_url'], os.path.join(work, re.sub(r'\W', '_', name)))
        xl = pd.ExcelFile(p)
        sh = xl.sheet_names[0]
        cols = pick_cols(list(pd.read_excel(p, sheet_name=sh, nrows=0).columns))
        d = pd.read_excel(p, sheet_name=sh, usecols=list(cols.values()))
        os.remove(p)
        inv = {v: k for k, v in cols.items()}
        d = d.rename(columns=inv)
        tc = d['t']
        if tc.dtype == object:
            x = pd.to_timedelta(tc.astype(str), errors='coerce').dt.total_seconds().values
        else:
            x = tc.values.astype(float)
        ok = np.isfinite(x)
        x = x[ok]
        wraps = np.r_[0, np.cumsum(np.diff(x) < -43200)] * 86400.0
        t = x + wraps
        i = d['i'].values.astype(float)[ok]
        v = d['v'].values.astype(float)[ok]
        temp = pd.to_numeric(d['T'], errors='coerce').values[ok] if 'T' in d else None
        thr = 0.002 * float(np.nanpercentile(np.abs(i), 99.9))
        c, dd = segments(t, i, v, temp, thr)
        for tab in (c, dd):
            if len(tab):
                tab['file'] = name
        safe = re.sub(r'\W', '_', name)
        c.to_csv(os.path.join(out, 'charges_' + safe + '.csv.gz'), index=False)
        dd.to_csv(os.path.join(out, 'discharges_' + safe + '.csv.gz'), index=False)
        return {'file': name, 'rows': int(len(t)), 'n_charges': int(len(c)), 'thr': thr, 'cols': cols, 'span_h': float(t[-1] - t[0]) / 3600,
                'dt_med': float(np.median(np.diff(t)))}
    except Exception as e:                                                      # noqa: BLE001
        return {'file': name, 'error': repr(e)[:300]}


def run_bitscan(work, out):
    import multiprocessing as mp
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    d = json.load(urllib.request.urlopen(urllib.request.Request(BIT_API, headers={'User-Agent': 'Mozilla/5.0'}), timeout=120))
    fs = [f for f in d['files'] if f['filename'].endswith('.xlsx')]
    print('xlsx files', len(fs), flush=True)
    rd = [f for f in d['files'] if f['filename'].lower() == 'readme.txt']
    if rd:
        p = fetch(rd[0]['content_details']['download_url'], os.path.join(work, 'readme.txt'))
        open(os.path.join(out, 'readme.txt'), 'w').write(open(p, encoding='utf8', errors='ignore').read())
    n = max(2, (os.cpu_count() or 2))
    res = []
    with mp.Pool(n) as pool:
        for r in pool.imap_unordered(bit_one, [(f, work, out) for f in fs]):
            res.append(r)
            print(len(res), {k: r[k] for k in r if k != 'cols'}, flush=True)
    pd.DataFrame(res).to_csv(os.path.join(out, 'files_summary.csv'), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['nextbms', 'wmg', 'bitpeek', 'bitscan'])
    ap.add_argument('--work', default='/tmp/feas2')
    ap.add_argument('--out', default='/kaggle/working/feas2')
    a = ap.parse_args()
    t0 = time.time()
    if a.dataset == 'nextbms':
        run_nextbms(a.work, a.out)
    elif a.dataset == 'wmg':
        run_wmg(a.work, a.out)
    elif a.dataset == 'bitpeek':
        run_bitpeek(a.work, a.out)
    elif a.dataset == 'bitscan':
        run_bitscan(a.work, a.out)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
