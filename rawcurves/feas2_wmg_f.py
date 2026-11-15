'''PI11: F1-F5 + size bar for the WMG scan tables (inputs only; derived tables from feas2_scan.py --dataset wmg; light, runs on the Mac).
No capacity column exists in the tables; discharge tables hold start time, median current, voltages and a >= 1800 s flag only.
  python rawcurves/feas2_wmg_f.py <dir with charges_cell*.csv.gz, discharges_cell*.csv.gz, files_cell*.csv> [out.json]'''
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

NOM = 5.0
WINDOW = 7 * 86400


def load(d):
    ch, di, fl = [], [], []
    for f in sorted(glob.glob(os.path.join(d, 'charges_cell*.csv.gz'))):
        ch.append(pd.read_csv(f))
    for f in sorted(glob.glob(os.path.join(d, 'discharges_cell*.csv.gz'))):
        di.append(pd.read_csv(f))
    for f in sorted(glob.glob(os.path.join(d, 'files_cell*.csv'))):
        fl.append(pd.read_csv(f))
    return pd.concat(ch), pd.concat(di), pd.concat(fl)


def main(d, outp=None, drop_cells=()):
    ch, di, fl = load(d)
    ch = ch[~ch.cell.isin(drop_cells)]
    reg = ch[~ch.file_rpt].copy()
    reg['crate'] = reg.i_cc / NOM
    reg = reg[reg.crate > 0.15]
    res = {'n_cells': int(ch.cell.nunique()), 'n_regular': int(len(reg))}
    reg['cv_v'] = reg.groupby('cell').v_end.transform('median')
    interior = ~(reg.at_start | reg.at_end)
    reg['f1'] = (reg.rest_pre >= 240) & (reg.rest_post >= 240) & (reg.gap_pre.fillna(0) < 60) & (reg.gap_post.fillna(0) < 60)
    reg['f2'] = (reg.i_end <= NOM / 10) & ((reg.v_end - reg.cv_v).abs() <= 0.03)
    reg['ok'] = reg.f1 & reg.f2 & np.isfinite(reg.r30)
    for nm, m in (('all', np.ones(len(reg), bool)), ('interior', interior.values)):
        r = reg[m]
        res[f'F1_{nm}'] = float(r.f1.mean())
        res[f'F2_{nm}'] = float(r.f2.mean())
        res[f'F1F2_{nm}'] = float((r.f1 & r.f2).mean())
    res['rest_pre_q'] = reg.rest_pre.quantile([.05, .5, .95]).round(0).tolist()
    res['rest_post_q'] = reg.rest_post.quantile([.05, .5, .95]).round(0).tolist()
    res['i_end_med'] = float(reg.i_end.median())
    # discharge rate per regular charge: median |I| of the nearest regular discharges in the same cell (no capacity involved)
    rd = di[~di.file_rpt].copy()
    rd['drate'] = -rd.i_cc / NOM
    rd = rd[rd.drate > 0.15]
    # label events: RPT files with rpt_cyc >= 1 (first-life RPTs; the initial RPT with 0 cycles is j = 0)
    ev = fl[fl.rpt & (fl.rpt_cyc >= 1) & (~fl.get('overlap', False).astype(bool))].copy()
    ev['start'] = pd.to_datetime(ev.start).astype('int64') / 1e9
    reg = reg.sort_values(['cell', 't0'])
    cands = []
    for _, e in ev.iterrows():
        r = reg[(reg.cell == e.cell) & (reg.t1 < e.start)]
        if not len(r):
            continue
        last = r.iloc[-1]
        if e.start - last.t1 > WINDOW:
            continue
        hist = r.iloc[-10:]
        dh = rd[(rd.cell == e.cell) & (rd.t0 < e.start)].iloc[-10:]
        cond = f'{round(float(hist.crate.median()) * 10) / 10:.1f}C_{(round(float(dh.drate.median()) * 10) / 10 if len(dh) else float("nan")):.1f}C'
        cands.append({'cell': int(e.cell), 'rpt_cyc': int(e.rpt_cyc), 'cond': cond, 'ok': bool(last.ok), 'f1f2': bool(last.f1 and last.f2)})
    cd = pd.DataFrame(cands)
    res['F3_share'] = float(cd.ok.mean()) if len(cd) else float('nan')
    res['n_events_total'] = int(len(ev))
    res['F4_candidates'] = int(len(cd))
    res['F4_per_cond'] = cd.groupby('cond').size().to_dict() if len(cd) else {}
    res['F4_cells_per_cond'] = cd.groupby('cond').cell.nunique().to_dict() if len(cd) else {}
    # per-condition F1 and F2 of the regular charges, by the same condition label (cell-level condition = per-candidate cond; charges by cell/time)
    pc = {}
    if len(cd):
        for cond, g in cd.groupby('cond'):
            cells = set(g.cell)
            rr = reg[reg.cell.isin(cells)]
            pc[cond] = {'cells': sorted(int(c) for c in cells), 'n_cand': int(len(g)), 'F1F2_cell_charges': float((rr.f1 & rr.f2).mean()),
                        'F1F2_at_candidates': float(g.f1f2.mean())}
    res['per_condition'] = pc
    keep = [c for c, v in pc.items() if v['F1F2_at_candidates'] >= 0.70 and v['n_cand'] >= 2]
    kc = cd[cd.cond.isin(keep)]
    res['restricted'] = {'conditions_kept': keep, 'n_conditions': len(keep), 'n_cells': int(kc.cell.nunique()), 'n_candidates': int(len(kc)),
                         'F3_share': float(kc.ok.mean()) if len(kc) else float('nan')}
    ref = ch[ch.file_rpt & (ch.v_start < 3.5) & (ch.dur > 3600)].groupby('cell').size()
    res['F5_cells_ref3'] = int((ref >= 3).sum())
    res['F5_ref_charges_per_cell'] = {int(k): int(v) for k, v in ref.items()}
    res['F1F2_overall_gate'] = (res['F1F2_all'] >= 0.70)
    res['BAR_PASS'] = bool(len(keep) >= 6 and res['restricted']['n_cells'] >= 12 and res['restricted']['n_candidates'] >= 150
                           and res['restricted']['F3_share'] >= 0.70 and res['F5_cells_ref3'] >= min(15, res['n_cells']))
    print(json.dumps(res, indent=1, default=str))
    if outp:
        json.dump(res, open(outp, 'w'), indent=1, default=str)
        cd.to_csv(os.path.splitext(outp)[0] + '_candidates.csv', index=False)
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
