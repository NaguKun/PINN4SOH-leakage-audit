'''
Fetch and extract the RWTH home-storage field data (Figgener et al., Nature Energy 2024; Zenodo 12091223, CC BY 4.0)
for the stitching validation (research_notes/paper1/rwth_stitch_prereg.md). Runs on a Kaggle CPU kernel with internet.

Per system (default: the 17 systems with >= 2 capacity tests): the archive Data_ID_NN.zip is downloaded to --tmp
(HTTP Range resume, retries, md5 from the Zenodo API; the next archive is prefetched while the current one is
processed), its monthly 1 s CSVs are streamed out of the zip one at a time and reduced to 10 s blocks (mean voltage,
current, housing temperature; Ah integrated from the 1 s rows), the archive is deleted, and from the block series:
  - operational charge segments: blocks with I > I_ON = 0.02 C_nom, joined across interruptions of <= 300 s without a
    data gap, kept if >= 0.03 C_nom Ah and >= 600 s. Stored as 10 s traces (time, per-cell voltage = V / cells in
    series, current, cumulative Ah, temperature) and per-charge scalars, including the rest before the charge
    (|I| <= I_REST = max(0.1 A, 0.003 C_nom); a ramp of <= 600 s with small charging current may separate it from
    the charge start): its duration, its last 30 s voltage and the ohmic jump
    R = (V 20-30 s into the charge - V_rest) / I (per-cell volts per pack ampere; only after a rest >= 300 s).
  - capacity-test windows [t_test - 36 h, t_test + 72 h] as 10 s blocks (the label is computed by the analysis;
    the extraction never computes or prints a capacity).
  - daily throughput (charged / discharged Ah, valid seconds).
Capacity-test start times come from Capacity_Tests.xlsx (Excel serial days, same clock as the data; the clock has no
daylight-saving shifts). The workbooks are read with the standard library (no openpyxl needed).

A structure summary (inputs only, no capacities) is printed first for the first month of the first system and then
per system; assumptions that are violated stop the run with a message starting "ASSUMPTION VIOLATED".

  python rawcurves/rwth_extract.py --out results/rwth                       # Kaggle (template zips results/rwth)
  python rawcurves/rwth_extract.py --src /path/with/zips --out /tmp/rwth    # local archives, no download
'''
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pandas as pd

RECORD = 'https://zenodo.org/api/records/12091223'
HEADER = ['Time', 'P_in_W', 'V_in_V', 'I_in_A', 'T_Bat_in_C', 'T_Room_in_C', 'Interpolated']
TFMT = '%d-%b-%Y %H:%M:%S'
BLOCK = 10                     # s
MERGE = 300                    # s, interruptions joined inside one charge
MIN_DUR = 600                  # s
I_ON, Q_MIN, I_REST_C = 0.02, 0.03, 0.003     # x C_nom
REST_MIN = 300                 # s
RAMP = 600                     # s of 0 < I <= I_ON allowed between a rest and the charge start
WIN = (-36 * 3600, 72 * 3600)  # test window relative to the test start
MONTH = re.compile(r'(\d{4})_(\d{2})_System_ID_(\d{2})\.csv$')


def fail(msg):
    print(f'ASSUMPTION VIOLATED: {msg}', flush=True)
    sys.exit(2)


# ----------------------------------------------------------------------------------------------- download
def get_json(url):
    for k in range(10):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except (urllib.error.URLError, OSError) as e:
            print(f'  {url}: {e}; retry', flush=True)
            time.sleep(20 * (k + 1))
    fail(f'cannot read {url}')


def download(url, dest, size=None, md5=None):
    '''Resumable download (HTTP Range from the size of dest.part), verified by size and md5.'''
    if os.path.exists(dest):
        return dest
    part = dest + '.part'
    t0 = time.time()
    for k in range(40):
        pos = os.path.getsize(part) if os.path.exists(part) else 0
        if size is not None and pos >= size:
            break
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={pos}-'} if pos else {})
            with urllib.request.urlopen(req, timeout=300) as r:
                if pos and r.status != 206:          # server ignored the range: start again
                    pos = 0
                with open(part, 'ab' if pos else 'wb') as f:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
            if size is None or os.path.getsize(part) >= size:
                break
        except (urllib.error.URLError, OSError) as e:
            wait = min(300, 15 * (k + 1))
            print(f'  {os.path.basename(dest)}: {e} at {pos / 1e9:.2f} GB; retry in {wait} s', flush=True)
            time.sleep(wait)
    got = os.path.getsize(part) if os.path.exists(part) else 0
    if size is not None and got != size:
        fail(f'{os.path.basename(dest)}: downloaded {got} bytes, expected {size}')
    if md5:
        h = hashlib.md5()
        with open(part, 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''):
                h.update(b)
        if h.hexdigest() != md5:
            fail(f'{os.path.basename(dest)}: md5 {h.hexdigest()} != {md5}')
    os.replace(part, dest)
    print(f'  downloaded {os.path.basename(dest)} {got / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min '
          f'({got / 1e6 / max(1.0, time.time() - t0):.0f} MB/s)', flush=True)
    return dest


# ----------------------------------------------------------------------------------------------- metadata
def read_xlsx(data):
    '''First sheet of an xlsx as a DataFrame (standard library only; shared and inline strings, numbers).'''
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    z = zipfile.ZipFile(io.BytesIO(data))
    ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        ss = [''.join(t.text or '' for t in si.iter(ns + 't'))
              for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(ns + 'si')]
    sheet = sorted(n for n in z.namelist() if re.match(r'xl/worksheets/sheet\d+\.xml$', n))[0]
    rows = []
    for row in ET.fromstring(z.read(sheet)).iter(ns + 'row'):
        vals = {}
        for c in row.findall(ns + 'c'):
            col = re.match(r'[A-Z]+', c.get('r')).group(0)
            v, t = c.find(ns + 'v'), c.get('t')
            if t == 's':
                val = ss[int(v.text)]
            elif t == 'inlineStr':
                val = ''.join(x.text or '' for x in c.iter(ns + 't'))
            elif v is None:
                val = None
            else:
                try:
                    val = float(v.text)
                except ValueError:
                    val = v.text
            vals[col] = val
        rows.append(vals)
    cols = sorted({k for r in rows for k in r}, key=lambda s: (len(s), s))
    head = [rows[0].get(c) for c in cols]
    return pd.DataFrame([[r.get(c) for c in cols] for r in rows[1:]], columns=head)


def metadata(meta_zip):
    z = zipfile.ZipFile(meta_zip)
    names = {os.path.basename(n): n for n in z.namelist()}
    for need in ('Capacity_Tests.xlsx', 'Metadata_Systems.xlsx'):
        if need not in names:
            fail(f'{need} not in {meta_zip}: {sorted(names)}')
    tests = read_xlsx(z.read(names['Capacity_Tests.xlsx']))
    systems = read_xlsx(z.read(names['Metadata_Systems.xlsx']))
    if list(tests.columns[:2]) != ['Start Time', 'ID']:
        fail(f'Capacity_Tests.xlsx columns {list(tests.columns)} (expected Start Time, ID)')
    need = ['ID', 'Capacity_nominal_in_Ah', 'Cell_number_in_series', 'Chemistry']
    if any(c not in systems.columns for c in need):
        fail(f'Metadata_Systems.xlsx lacks {need}: {list(systems.columns)}')
    tests = tests.dropna(subset=['Start Time', 'ID'])
    serial = tests['Start Time'].astype(float).values
    if not ((serial > 40000) & (serial < 46000)).all():
        fail('Capacity test start times are not Excel serial dates of 2009-2025')
    tests = pd.DataFrame({'system': tests.ID.astype(int).values,
                          't_test': np.round((serial - 25569.0) * 86400).astype(np.int64)})
    tests = tests.sort_values(['system', 't_test']).reset_index(drop=True)
    tests['test'] = tests.groupby('system').cumcount()
    tests['date'] = pd.to_datetime(tests.t_test, unit='s').dt.strftime('%Y-%m-%d %H:%M')
    systems = systems.rename(columns={'ID': 'system', 'Capacity_nominal_in_Ah': 'c_nom',
                                      'Cell_number_in_series': 'n_series', 'Chemistry': 'chemistry'})
    systems['system'] = systems.system.astype(int)
    return tests, systems


# ----------------------------------------------------------------------------------------------- one month
def read_month(fobj, name, verbose):
    '''One monthly CSV -> (t [int64 s], V, I, T_bat, interpolated) with NaN for missing values.'''
    import pyarrow as pa
    import pyarrow.csv as pc
    raw = fobj.read()
    first = raw[:raw.find(b'\n')].decode('latin1').strip().strip('﻿')
    head = [h.strip().strip('"') for h in first.split(',')]
    if head != HEADER:
        fail(f'{name}: header {head} != {HEADER}')
    types = {'Time': pa.string(), 'Interpolated': pa.float32()}
    types.update({c: pa.float64() for c in HEADER[1:6]})
    tab = pc.read_csv(io.BytesIO(raw), convert_options=pc.ConvertOptions(
        column_types=types, include_columns=['Time', 'V_in_V', 'I_in_A', 'T_Bat_in_C', 'Interpolated'],
        null_values=['', 'NaN', 'nan', 'NA']))
    ts = tab.column('Time')
    try:
        import pyarrow.compute as pcp
        t = pcp.strptime(ts, format=TFMT, unit='s').cast(pa.int64()).to_numpy(zero_copy_only=False)
    except Exception:                                         # pragma: no cover - locale/format fallback
        t = pd.to_datetime(ts.to_pandas(), format=TFMT).values.astype('datetime64[s]').astype(np.int64)
    col = {c: tab.column(c).to_numpy(zero_copy_only=False).astype(float) for c in
           ('V_in_V', 'I_in_A', 'T_Bat_in_C', 'Interpolated')}
    if verbose:
        lines = raw[:600].decode('latin1').splitlines()[:4]
        print(f'  first rows of {name}:', *lines, sep='\n    ')
    return t, col['V_in_V'], col['I_in_A'], col['T_Bat_in_C'], col['Interpolated']


def to_blocks(t, v, i, temp):
    '''10 s blocks of one month: start time, valid seconds, mean V, mean I, mean T, Ah (net, charged, discharged).'''
    ok = np.isfinite(v) & np.isfinite(i)
    b = t // BLOCK
    cut = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
    n = np.add.reduceat(ok.astype(np.int32), cut)
    vs = np.add.reduceat(np.where(ok, v, 0.0), cut)
    i0 = np.where(ok, i, 0.0)
    is_ = np.add.reduceat(i0, cut)
    okt = ok & np.isfinite(temp)
    nt = np.add.reduceat(okt.astype(np.int32), cut)
    ts = np.add.reduceat(np.where(okt, temp, 0.0), cut)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = {'tb': b[cut] * BLOCK, 'n': n.astype(np.int16), 'v': (vs / n).astype(np.float32),
               'i': (is_ / n).astype(np.float32), 'temp': (ts / nt).astype(np.float32),
               'ah': (is_ / 3600).astype(np.float32),
               'ahp': (np.add.reduceat(np.clip(i0, 0, None), cut) / 3600).astype(np.float32),
               'ahn': (np.add.reduceat(np.clip(i0, None, 0), cut) / 3600).astype(np.float32)}
    return out


# ----------------------------------------------------------------------------------------------- one system
def runs(mask):
    '''[start, end) index pairs of the True runs of a boolean array.'''
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def segments(B, c_nom, n_series):
    tb, n, v, i = B['tb'], B['n'], B['v'], B['i']
    i_on, i_rest = I_ON * c_nom, max(0.1, I_REST_C * c_nom)
    valid = n >= 5
    gap = np.r_[True, np.diff(tb) > BLOCK]          # a missing block before this one
    chg = valid & (i > i_on)
    s, e = runs(chg)
    # join runs separated by <= MERGE s of valid, gap-free blocks
    segs = []
    for a, z in zip(s, e):
        if segs:
            pa_, pz = segs[-1]
            if (tb[a] - tb[pz - 1] <= MERGE + BLOCK and valid[pz:a].all() and not gap[pz:a + 1].any()):
                segs[-1] = (pa_, z)
                continue
        segs.append((a, z))
    rows, trace = [], {k: [] for k in ('t', 'v', 'i', 'q', 'temp')}
    for a, z in segs:
        if gap[a + 1:z].any() or not valid[a:z].all():
            # split at gaps/invalid blocks: keep the longest clean piece
            bad = np.flatnonzero(gap[a + 1:z] | ~valid[a + 1:z]) + a + 1
            cuts = np.r_[a, bad, z]
            k = np.argmax(np.diff(cuts))
            a, z = int(cuts[k]), int(cuts[k + 1])
            while a < z and not valid[a]:
                a += 1
            if z - a < 2:
                continue
        ah = float(B['ah'][a:z].sum())
        dur = tb[z - 1] + BLOCK - tb[a]
        if ah < Q_MIN * c_nom or dur < MIN_DUR:
            continue
        # rest before the charge, allowing a ramp of <= RAMP s of small charging current (PV in the morning)
        k = a - 1
        while k >= 0 and a - 1 - k < RAMP // BLOCK and valid[k] and i_rest < i[k] <= i_on and not gap[k + 1]:
            k -= 1
        r_end = k + 1                                     # first block after the rest
        while k >= 0 and valid[k] and abs(i[k]) <= i_rest and not gap[k + 1]:
            k -= 1
        rest_s = (r_end - 1 - k) * BLOCK
        v_rest = float(np.mean(v[max(k + 1, r_end - 3):r_end])) / n_series if rest_s > 0 else np.nan
        r_jump = np.nan
        if rest_s >= REST_MIN and z - a >= 4 and i[a + 2] > i_on:
            r_jump = (float(v[a + 2]) / n_series - v_rest) / float(i[a + 2])
        prev = 1 if rest_s >= REST_MIN else (-1 if a > 0 and valid[a - 1] and i[a - 1] < -i_on else 0)
        q = np.cumsum(B['ah'][a:z]) - B['ah'][a:z] / 2               # Ah at the block centres
        vc = v[a:z] / n_series
        rows.append({'t0': int(tb[a]), 't1': int(tb[z - 1] + BLOCK), 'ah': ah, 'dur': int(dur),
                     'i_mean': float(i[a:z].mean()), 'i_max': float(i[a:z].max()),
                     'i_cv': float(i[a:z].std() / max(1e-9, i[a:z].mean())), 'v0': float(vc[0]),
                     'v1': float(vc.max()), 'temp': float(np.nanmean(B['temp'][a:z])) if np.isfinite(
                         B['temp'][a:z]).any() else np.nan,
                     'rest_s': int(rest_s), 'v_rest': v_rest, 'r_jump': r_jump, 'prev': prev, 'nb': z - a})
        trace['t'].append(tb[a:z] + BLOCK // 2)
        trace['v'].append(vc.astype(np.float32))
        trace['i'].append(i[a:z])
        trace['q'].append(q.astype(np.float32))
        trace['temp'].append(B['temp'][a:z])
    return pd.DataFrame(rows), trace


def process_system(sid, path, meta, tests, out, first):
    c_nom, n_series = float(meta.c_nom), int(meta.n_series)
    t_start = time.time()
    with zipfile.ZipFile(path) as z:
        members = sorted((m.group(1) + m.group(2), n) for n in z.namelist() if (m := MONTH.search(n)))
        bad = [n for _, n in members if MONTH.search(n).group(3) != f'{sid:02d}']
        if bad:
            fail(f'system {sid}: members of another ID {bad[:3]}')
        if not members:
            fail(f'system {sid}: no monthly CSV in {os.path.basename(path)}: {z.namelist()[:5]}')
        if any(z.getinfo(n).compress_type not in (0, 8) for _, n in members):
            fail(f'system {sid}: compression other than stored/deflate (e.g. deflate64); add inflate64 support')
        parts, nrows, n_ok, n_int, dt1, sign = [], 0, 0, 0, 0, []
        for j, (ym, name) in enumerate(members):
            with z.open(name) as f:
                t, v, i, temp, interp = read_month(f, name, first and j == 0)
            if len(t) == 0:
                continue
            if (np.diff(t) < 0).any():
                o = np.argsort(t, kind='stable')
                t, v, i, temp, interp = t[o], v[o], i[o], temp[o], interp[o]
            dup = np.r_[False, np.diff(t) == 0]
            if dup.any():
                t, v, i, temp, interp = t[~dup], v[~dup], i[~dup], temp[~dup], interp[~dup]
            d = np.diff(t)
            nrows += len(t)
            dt1 += int((d == 1).sum())
            n_ok += int((np.isfinite(v) & np.isfinite(i)).sum())
            n_int += int(np.nansum(interp))
            hour = (t % 86400) // 3600
            noon, eve = i[(hour >= 10) & (hour < 13)], i[(hour >= 20) & (hour < 23)]
            if np.isfinite(noon).sum() > 3600 and np.isfinite(eve).sum() > 3600:
                sign.append((np.nanmean(noon) > 0, np.nanmean(eve) < 0))
            if first and j == 0:
                vc = v[np.isfinite(v)] / n_series
                print(f'  structure of {name}: {len(t)} rows, 1 s steps {np.mean(d == 1):.4f}, steps > 1 s '
                      f'{int((d > 1).sum())} (max {d.max() if len(d) else 0} s), valid V&I '
                      f'{np.mean(np.isfinite(v) & np.isfinite(i)):.4f}, interpolated {np.nanmean(interp):.4f}, '
                      f'cell V median {np.median(vc):.3f} [{np.percentile(vc, 1):.3f}, {np.percentile(vc, 99):.3f}], '
                      f'|I| > 0 share {np.nanmean(np.abs(i) > 0):.3f}, I range [{np.nanmin(i):.1f}, {np.nanmax(i):.1f}] A',
                      flush=True)
            parts.append(to_blocks(t, v, i, temp))
    B = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(B['tb'], kind='stable')
    B = {k: x[o] for k, x in B.items()}
    keep = np.r_[True, np.diff(B['tb']) > 0]
    B = {k: x[keep] for k, x in B.items()}
    if nrows == 0 or dt1 / max(1, nrows - len(members)) < 0.5:
        fail(f'system {sid}: fewer than half of the row steps are 1 s ({dt1}/{nrows})')
    vc_all = B['v'][B['n'] >= 5] / n_series
    med_v = float(np.nanmedian(vc_all))
    if not 2.0 <= med_v <= 4.6:
        fail(f'system {sid}: median cell voltage {med_v:.2f} V outside 2.0-4.6 V (cells in series {n_series}?)')
    seg, trace = segments(B, c_nom, n_series)
    if len(seg) == 0:
        fail(f'system {sid}: no charge segment found')
    # daily throughput
    day = B['tb'] // 86400
    ud, inv = np.unique(day, return_inverse=True)
    daily = pd.DataFrame({'day': ud, 'ah_chg': np.bincount(inv, B['ahp']), 'ah_dis': -np.bincount(inv, B['ahn']),
                          'valid_s': np.bincount(inv, B['n'].astype(float))})
    # test windows (10 s blocks; the label is computed in the analysis)
    tw = {}
    tsum = []
    for _, r in tests[tests.system == sid].iterrows():
        m = (B['tb'] >= r.t_test + WIN[0]) & (B['tb'] < r.t_test + WIN[1])
        for k in ('tb', 'n', 'v', 'i', 'temp', 'ah'):
            tw[f'test{r.test}_{k}'] = B[k][m]
        cov = float(B['n'][m].sum()) / (WIN[1] - WIN[0])
        big = m & (np.abs(B['i']) >= 0.1 * c_nom) & (B['n'] >= 5)
        if big.any():
            jb = np.flatnonzero(big)
            first_big = (B['tb'][jb[0]] - r.t_test) / 3600
            dis = np.flatnonzero(m & (B['i'] <= -0.1 * c_nom) & (B['n'] >= 5))
            dis_start = (B['tb'][dis[0]] - r.t_test) / 3600 if len(dis) else np.nan
            tsum.append(f'test {r.test} ({r.date}): window coverage {cov:.2f}; first |I| >= 0.1 C at '
                        f'{first_big:+.1f} h ({"charge" if B["i"][jb[0]] > 0 else "discharge"}); first discharge '
                        f'block >= 0.1 C at {dis_start:+.1f} h; median |I| of such discharge blocks '
                        f'{np.median(-B["i"][dis]) / c_nom if len(dis) else np.nan:.2f} C')
        else:
            tsum.append(f'test {r.test} ({r.date}): window coverage {cov:.2f}; NO block with |I| >= 0.1 C')
    lens = np.array([len(x) for x in trace['t']])
    np.savez_compressed(
        os.path.join(out, f'sys{sid:02d}.npz'),
        **{f'seg_{k}': seg[k].values for k in seg.columns},
        ch_off=np.r_[0, np.cumsum(lens)], ch_t=np.concatenate(trace['t']).astype(np.int64),
        **{f'ch_{k}': np.concatenate(trace[k]).astype(np.float32) for k in ('v', 'i', 'q', 'temp')},
        **{f'day_{k}': daily[k].values for k in daily.columns}, **tw,
        c_nom=c_nom, n_series=n_series, system=sid)
    yrs = (B['tb'][-1] - B['tb'][0]) / 86400 / 365.25
    rest = seg.rest_s >= REST_MIN
    sgn = np.mean([a and b for a, b in sign]) if sign else np.nan
    print(f'system {sid:02d} ({meta.chemistry}, {c_nom:g} Ah, {n_series}s): {len(members)} months, {nrows / 1e6:.1f} M rows, '
          f'valid V&I {n_ok / max(1, nrows):.3f}, interpolated {n_int / max(1, nrows):.3f}, span {yrs:.1f} y; '
          f'months with noon I > 0 and evening I < 0: {sgn:.2f}', flush=True)
    print(f'  charges {len(seg)} ({len(seg) / max(yrs, 1e-9):.0f}/y), Ah/C_nom median {np.median(seg.ah) / c_nom:.2f} '
          f'[p10 {np.percentile(seg.ah, 10) / c_nom:.2f}, p90 {np.percentile(seg.ah, 90) / c_nom:.2f}], cell V start '
          f'median {seg.v0.median():.3f} (IQR {seg.v0.quantile(.75) - seg.v0.quantile(.25):.3f}), end median '
          f'{seg.v1.median():.3f} (IQR {seg.v1.quantile(.75) - seg.v1.quantile(.25):.3f}), current CV median '
          f'{seg.i_cv.median():.2f}; rest >= {REST_MIN} s before {rest.mean():.2f}, after a discharge '
          f'{(seg.prev == -1).mean():.2f}; ohmic jumps {np.isfinite(seg.r_jump).sum()} (median '
          f'{np.nanmedian(seg.r_jump) * 1e3 if np.isfinite(seg.r_jump).any() else np.nan:.2f} mV/A per cell)',
          flush=True)
    for line in tsum:
        print('  ' + line)
    print(f'  {time.time() - t_start:.0f} s', flush=True)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/rwth')
    ap.add_argument('--tmp', default='/kaggle/tmp/rwth_dl')
    ap.add_argument('--src', default=None, help='directory with Data_ID_NN.zip and Metadata_and_Code.zip (no download)')
    ap.add_argument('--systems', default=None, help='comma-separated IDs (default: systems with >= 2 tests)')
    ap.add_argument('--keep-zips', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    files = {}
    if args.src:
        root = args.src
        for f in os.listdir(root):
            if f.endswith('.zip'):
                files[f] = {'url': None, 'size': os.path.getsize(os.path.join(root, f)), 'md5': None}
    else:
        root = args.tmp
        os.makedirs(root, exist_ok=True)
        rec = get_json(RECORD)
        print(f'record {rec.get("id")}: {rec["metadata"]["title"]} | license {rec["metadata"].get("license")} | '
              f'{len(rec["files"])} files, {sum(f["size"] for f in rec["files"]) / 1e9:.1f} GB', flush=True)
        for f in rec['files']:
            ck = f.get('checksum', '')
            files[f['key']] = {'url': f['links']['self'], 'size': f['size'],
                               'md5': ck[4:] if ck.startswith('md5:') else None}
    print('files:', ', '.join(f'{k} {v["size"] / 1e9:.2f} GB' for k, v in sorted(files.items())), flush=True)
    if 'Metadata_and_Code.zip' not in files:
        fail(f'Metadata_and_Code.zip not found among {sorted(files)}')

    def fetch(key):
        p = os.path.join(root, key)
        if files[key]['url'] is None:
            return p
        return download(files[key]['url'], p, files[key]['size'], files[key]['md5'])

    tests, systems = metadata(fetch('Metadata_and_Code.zip'))
    n_t = tests.groupby('system').size()
    print(f'capacity tests: {len(tests)} (start time and system only; no capacity values are released) in '
          f'{len(n_t)} systems; per system {n_t.to_dict()}', flush=True)
    if len(tests) != 60:
        print(f'  NOTE: {len(tests)} tests, the paper states 60', flush=True)
    sel = [int(s) for s in args.systems.split(',')] if args.systems else sorted(n_t[n_t >= 2].index)
    systems.to_csv(os.path.join(args.out, 'systems.csv'), index=False)
    tests.to_csv(os.path.join(args.out, 'tests.csv'), index=False)
    print(systems[['system', 'c_nom', 'n_series', 'chemistry']].to_string(index=False))
    keys = [f'Data_ID_{s:02d}.zip' for s in sel]
    missing = [k for k in keys if k not in files]
    if missing:
        fail(f'archives not found: {missing}')
    todo = [(s, k) for s, k in zip(sel, keys) if not os.path.exists(os.path.join(args.out, f'sys{s:02d}.npz'))]
    print(f'systems to process: {[s for s, _ in todo]} ({sum(files[k]["size"] for _, k in todo) / 1e9:.1f} GB)',
          flush=True)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:        # prefetch the next archive while processing
        fut = pool.submit(fetch, todo[0][1]) if todo else None
        for j, (sid, key) in enumerate(todo):
            path = fut.result()
            fut = pool.submit(fetch, todo[j + 1][1]) if j + 1 < len(todo) else None
            meta = systems[systems.system == sid].iloc[0]
            process_system(sid, path, meta, tests, args.out, first=(j == 0))
            if files[key]['url'] is not None and not args.keep_zips:
                os.remove(path)
    print(f'done in {(time.time() - t0) / 60:.1f} min; outputs in {args.out}:',
          sorted(os.listdir(args.out)), flush=True)


if __name__ == '__main__':
    main()
