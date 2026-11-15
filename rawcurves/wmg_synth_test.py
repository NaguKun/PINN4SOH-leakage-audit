'''
Stage PI11 local smoke test with SYNTHETIC data only (no external data, no WMG value): writes WMG-format CSV files of
simulated cells (header, Status strings, CC-CV charge / rest / CC discharge cycling blocks and RPT files with the structure
seen in the file listing: C/3 charge, C/10 discharge, C/10 charge, 1C discharge, 1C charge) so that rawcurves/wmg_extract_kit.py
and pcdvn/pi11_third.py can be executed end to end on the Mac. The numbers are simulator numbers, meaningless for the study.

  python rawcurves/wmg_synth_test.py --dest /tmp/wmg_synth/csv
'''
import argparse
import datetime as dt
import os
import numpy as np

HDR = ['Battery Name,LG M50', 'Program,synthetic', 'Start Time,{start}', 'End Time,{end}'] + ['Comment,'] * 8
COLS = 'Step,Status,Step Time,Prog Time,Cycle,Cycle Level,Procedure,Voltage,Current,AhAccu,AhPrev,WhAccu,Watt,LogTemp001'
UNITS = '[],[],[s],[s],[],[],[],[V],[A],[Ah],[Ah],[Wh],[W],[degC]'
R_OHM, DT = 0.03, 10.0


def ocv(s):
    s = np.clip(s, 0, 1)
    return 2.55 + 1.5 * s + 0.15 * np.tanh((s - 0.05) * 15)


class Sim:
    def __init__(self, q0, rng):
        self.q, self.soc, self.t, self.rows, self.rng = q0, 0.0, 0.0, [], rng

    def v(self, i):
        return float(ocv(self.soc)) + i * R_OHM

    def log(self, status, i):
        self.rows.append((status, self.t, self.v(i), i, 25.0 + 3 * abs(i) / 5 + self.rng.normal(0, 0.05)))

    def rest(self, dur):
        for _ in range(int(dur / DT)):
            self.t += DT
            self.log('PAU', 0.0)

    def cc(self, i, vlim, dis):
        while True:
            self.t += DT
            self.soc += (-abs(i) if dis else abs(i)) * DT / 3600.0 / self.q
            sgn = -1 if dis else 1
            self.log('DCH' if dis else 'CHA', sgn * abs(i))
            if (dis and self.rows[-1][2] <= vlim) or ((not dis) and self.rows[-1][2] >= vlim) or self.soc <= -0.05 or self.soc >= 1.2:
                return

    def cv(self, vlim, iend, i0):
        i = i0
        while i > iend:
            self.t += DT
            i *= np.exp(-DT / 1500.0)
            self.soc += i * DT / 3600.0 / self.q
            self.rows.append(('CHA', self.t, vlim, i, 25.0))

    def charge(self, i, iend=0.25):
        self.cc(i, 4.2, False)
        self.cv(4.2, iend, i)

    def discharge(self, i):
        self.cc(i, 2.5, True)

    def topup(self):
        self.soc = min(self.soc, 1.0)
        self.t += DT
        self.rows.append(('CHA', self.t, 4.2, 0.2, 25.0))
        for k in range(120):
            self.t += DT
            self.rows.append(('CHA', self.t, 4.2, 0.2 * np.exp(-k / 40.0) + 0.05, 25.0))


def write(path, start, sim):
    end = start + dt.timedelta(seconds=sim.t)
    with open(path, 'w') as f:
        for h in HDR:
            f.write(h.format(start=start.strftime('%m/%d/%Y %I:%M:%S %p'), end=end.strftime('%m/%d/%Y %I:%M:%S %p')) + '\n')
        f.write(COLS + '\n' + UNITS + '\n')
        for k, (st, t, v, i, T) in enumerate(sim.rows):
            f.write(f'{k},{st},{t:.1f},{t:.1f},1,1,x,{v:.4f},{i:.5f},0,0,0,0,{T:.2f}\n')


def rpt(sim):
    sim.rest(600)
    sim.charge(1.67)
    sim.rest(3600)
    sim.topup()
    sim.rest(3600)
    sim.discharge(0.5)                 # C/10 test discharge
    sim.rest(3600)
    sim.discharge(0.2)
    sim.rest(3600)
    sim.charge(0.5)                    # C/10 charge
    sim.rest(3600)
    sim.topup()
    sim.rest(3600)
    sim.discharge(5.0)                 # 1C
    sim.rest(3600)
    sim.discharge(0.2)
    sim.rest(3600)
    sim.charge(5.0)
    sim.rest(3600)
    sim.topup()
    sim.rest(3600)


def cell(dest, n, plan, rng, n_rpt=6, per=8):
    start = dt.datetime(2021, 3, 5, 3, 10, 8)
    q0 = 5.0 * rng.uniform(0.97, 1.0)
    sim = Sim(q0, rng)
    cyc = 0
    for b in range(n_rpt):
        s = Sim(sim.q, rng)
        s.soc = 0.0
        rpt(s)
        write(os.path.join(dest, f'Cell{n:03d}_RPT_x_{cyc}cyc_25degC.csv'), start, s)
        start += dt.timedelta(seconds=s.t + 3 * 3600)
        if b == n_rpt - 1:
            break
        c, d = plan[min(b, len(plan) - 1)]
        s = Sim(sim.q, rng)
        s.soc = 1.0
        s.rest(1800)
        for _ in range(per):
            s.discharge(d * 5.0)
            s.rest(1800)
            s.charge(c * 5.0)
            s.rest(1800)
            cyc += 1
            s.q *= 0.998
        write(os.path.join(dest, f'cell {n}_cyc {cyc - per + 1} to {cyc}_x.csv'), start, s)
        sim.q = s.q
        start += dt.timedelta(seconds=s.t + 6 * 3600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default='/tmp/wmg_synth/csv')
    ap.add_argument('--cells', type=int, default=14)
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    conds = [(0.5, 0.3), (0.5, 1.0), (0.7, 0.3), (0.7, 1.0), (0.7, 0.5), (0.5, 2.0), (0.7, 1.5)]
    rng = np.random.default_rng(1)
    for n in range(1, a.cells + 1):
        cd = conds[(n - 1) % 7]
        plan = [cd] * 6
        if n in (3, 4):
            plan = [conds[(n - 1) % 7]] * 3 + [conds[(n + 2) % 7]] * 3       # mid-life condition change
        cell(a.dest, n, plan, rng)
        print('cell', n, plan[0], plan[-1], flush=True)


if __name__ == '__main__':
    main()
