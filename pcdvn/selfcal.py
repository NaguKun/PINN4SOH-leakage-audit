'''
Self-calibrating stitching (paper 1 method upgrade; GRAYBOX_NOTES.md section 29): a label-free, causal correction of the
voltage axis of partial charges, identified from overlapping charges of the same battery.

Idea. Two charges of one battery that are close in time (ageing negligible) but recorded at different current or
temperature must hold the same charge between the same two equilibrium voltages. Their disagreement on the voltage range
they share identifies the condition-dependent distortion of the measured voltage without any label.

Model (per battery, per-cell volts):
    U(t) = V(t) - eta(x(t), T(t)),    eta(x, T) = x (a + b |x|) exp(k (T_REF - T)),    x = I / C_nom (C-rate)
a: linear overpotential (ohmic + the average polarisation of a charge), b: its growth with current (charge-transfer
non-linearity), k: Arrhenius-like temperature factor (only fitted when the temperature varies). The memory, the history
controls and their reference curves are then computed on U exactly as on the measured V.

Fit. theta = (a, b, k) minimises
    J(theta) = mean_pairs rho( log( dQ_c(theta) / dQ_d(theta) ) ) + LAM sum_i ((theta_i - theta0_i) / SCALE_i)^2
dQ_c: charge of charge c between the lower and the upper end of the range that c and d share on the corrected axis
(the running maximum of U, as the stitched memory uses), required >= MIN_OVL wide; rho: pseudo-Huber (DELTA);
pairs: every charge with up to K_NEIGH preceding charges ending within DT_PAIR (at most MAX_PAIRS per fit, seeded
subsample) whose ranges overlap on the theta0 axis; this pair set is fixed during the fit, and a pair whose overlap a
candidate theta destroys counts with the penalty rho(E_MISS) (otherwise the fit could lower the mean mismatch by
removing difficult overlaps, a degeneracy seen in development on NASA RW9); theta0 = (R C_nom, 0, 0) is the ohmic-drop axis of stitch-IR (R = the caller's causal running ohmic-jump
estimate; 0 if unknown), so the ridge shrinks towards stitch-IR and the fit can only move away from it where the
overlaps demand it. Nelder-Mead inside BOUNDS, started from the previous fit.
Causality. A fit is made after every REFIT-th charge on the most recent N_FIT charges ending within DT_FIT before it;
every charge is corrected with the latest fit made before the charge starts; charges before the first fit have no
corrected axis (like stitch-IR before enough ohmic jumps). If the fit window has no condition diversity (interquartile
range of the C-rate over the window's samples < DIV_X and of the temperature < DIV_T) the fit is skipped and
theta = theta0 (nothing is identifiable); k is fitted only if the temperature IQR >= DIV_T, else k = 0.
Diagnostic (label-free): each fit is scored out of sample on the pairs whose later charge is one of the next REFIT charges
(the charges that will use it), against theta0 (stitch-IR) and the raw axis (theta = 0).

Labels are never used. The caller provides per-charge traces (v per cell, x C-rate, q Ah, optional T), start/end times
and the running ohmic resistance.
'''
import numpy as np

T_REF = 25.0
BOUNDS = np.array([[0.0, 0.6], [0.0, 0.6], [0.0, 0.08]])    # a (V/C), b (V/C^2), k (1/K)
SCALE = np.array([0.1, 0.1, 0.03])
LAM = 1e-4
DELTA = 0.1
MIN_OVL = 0.015          # V per cell
E_MISS = 1.0             # log-ratio charged for a pair whose overlap disappears
K_NEIGH = 20
DT_PAIR = 7 * 86400.0
N_FIT, DT_FIT, REFIT = 300, 90 * 86400.0, 50
MIN_PAIRS, MAX_PAIRS = 30, 1500
DIV_X, DIV_T = 0.05, 3.0
MAXITER = 120
OFF = 10.0               # per-charge offset that makes the concatenated envelopes globally monotone


def eta(theta, x, T=None):
    a, b, k = theta
    f = 1.0 if (T is None or k == 0) else np.exp(k * (T_REF - T))
    return x * (a + b * np.abs(x)) * f


class Window:
    '''Concatenated traces of a set of charges, for fast evaluation of the pair loss.'''

    def __init__(self, tr, idx):
        self.idx = np.asarray(idx)
        parts = [tr[j] for j in self.idx]
        n = np.array([len(p['v']) for p in parts])
        self.seg = np.repeat(np.arange(len(parts)), n)
        self.first = np.r_[0, np.cumsum(n)[:-1]]
        self.last = np.cumsum(n) - 1
        self.v = np.concatenate([p['v'] for p in parts]).astype(float)
        self.x = np.concatenate([np.broadcast_to(p['x'], len(p['v'])) for p in parts]).astype(float)
        self.q = np.concatenate([p['q'] - p['q'][0] for p in parts]).astype(float)
        hasT = all(p.get('T') is not None for p in parts)
        self.T = np.concatenate([np.broadcast_to(p['T'], len(p['v'])) for p in parts]).astype(float) if hasT else None
        if self.T is not None and not np.isfinite(self.T).all():
            med = np.nanmedian(self.T) if np.isfinite(self.T).any() else T_REF
            self.T = np.where(np.isfinite(self.T), self.T, med)

    def envelope(self, theta):
        '''Running maximum of U per charge (globally monotone via per-charge offsets); per-charge range.'''
        w = self.v - eta(theta, self.x, self.T) + OFF * self.seg
        w = np.maximum.accumulate(w)
        lo = w[self.first] - OFF * np.arange(len(self.first))
        hi = w[self.last] - OFF * np.arange(len(self.first))
        return w, lo, hi

    def pair_err(self, theta, pc, pd):
        '''log ratio of the charge on the common corrected range for pairs (local indices); NaN if no valid overlap.'''
        w, lo, hi = self.envelope(theta)
        a, z = np.maximum(lo[pc], lo[pd]), np.minimum(hi[pc], hi[pd])
        ok = z - a >= MIN_OVL
        e = np.full(len(pc), np.nan)
        if not ok.any():
            return e
        c, d, a, z = pc[ok], pd[ok], a[ok], z[ok]
        qc = np.interp(z + OFF * c, w, self.q) - np.interp(a + OFF * c, w, self.q)
        qd = np.interp(z + OFF * d, w, self.q) - np.interp(a + OFF * d, w, self.q)
        good = (qc > 0) & (qd > 0)
        r = np.full(len(c), np.nan)
        r[good] = np.log(qc[good] / qd[good])
        e[ok] = r
        return e


def rho(e):
    return DELTA ** 2 * (np.sqrt(1 + (e / DELTA) ** 2) - 1)


def candidate_pairs(t_end, idx, lo_raw, hi_raw):
    '''Pairs (later j, earlier i) among charges idx (sorted by end time): up to K_NEIGH predecessors within DT_PAIR whose
    raw ranges come within 0.1 V of overlapping MIN_OVL (a loose pre-filter; the corrected overlap decides).'''
    out = []
    for jj in range(1, len(idx)):
        j = idx[jj]
        for ii in range(max(0, jj - K_NEIGH), jj):
            i = idx[ii]
            if t_end[j] - t_end[i] > DT_PAIR:
                continue
            if min(hi_raw[i], hi_raw[j]) - max(lo_raw[i], lo_raw[j]) >= MIN_OVL - 0.1:
                out.append((ii, jj))
    return np.array(out, dtype=int).reshape(-1, 2)


def pair_loss(e):
    '''Mean pseudo-Huber mismatch over a fixed pair set; pairs without a valid overlap count as E_MISS.'''
    return float(np.where(np.isfinite(e), rho(np.nan_to_num(e)), rho(E_MISS)).mean())


def objective(win, pc, pd, theta0, free):
    def f(xf):
        th = theta0.copy()
        th[free] = xf
        return pair_loss(win.pair_err(th, pc, pd)) + LAM * float((((th - theta0) / SCALE) ** 2).sum())
    return f


def valid_at(win, pcs, theta):
    '''The pairs (rows of pcs: earlier, later) that overlap on the axis theta.'''
    if not len(pcs):
        return pcs
    return pcs[np.isfinite(win.pair_err(theta, pcs[:, 1], pcs[:, 0]))]


def loss_at(win, pc, pd, theta):
    return pair_loss(win.pair_err(theta, pc, pd)), len(pc)


def calibrate(tr, t_start, t_end, r_ohm, c_nom, seed=0, refit=REFIT, n_fit=N_FIT, maxiter=MAXITER):
    '''Causal self-calibration of one battery.
    tr: list of dicts per charge (sorted by end time) with v (per-cell V), x (C-rate, scalar or array), q (Ah, cumulative),
        optional T (degC, scalar or array). t_start, t_end: per-charge times (s). r_ohm: per-charge causal ohmic
        resistance (per-cell V per pack A; NaN where unknown).
    Returns (theta per charge, n x 3, and the list of fits). Assignment (causal): every charge first gets its own theta0
    (the stitch-IR axis; undefined where r_ohm is NaN); at each fit time the charges until the next fit get the new fit;
    in a block whose window has no condition diversity they keep their own theta0; after a failed fit (too few pairs)
    they keep the previous block's fitted theta, if any.'''
    from scipy.optimize import minimize
    n = len(tr)
    t_end, t_start = np.asarray(t_end, float), np.asarray(t_start, float)
    lo_raw = np.array([np.max(p['v'][:1]) if len(p['v']) else np.nan for p in tr])
    hi_raw = np.array([np.max(p['v']) if len(p['v']) else np.nan for p in tr])
    r_raw = np.asarray(r_ohm, float)
    r_ohm = np.nan_to_num(r_raw, nan=0.0)
    theta_of = np.full((n, 3), np.nan)
    ok0 = np.isfinite(r_raw)
    theta_of[ok0] = np.c_[r_raw[ok0] * c_nom, np.zeros((ok0.sum(), 2))]
    fits = []
    prev = cur = None
    rng = np.random.default_rng(seed)
    m = refit - 1
    while m < n:
        # window: the most recent n_fit charges ending within DT_FIT before the end of charge m
        a = max(0, m - n_fit + 1)
        idx = np.arange(a, m + 1)
        idx = idx[t_end[idx] >= t_end[m] - DT_FIT]
        theta0 = np.array([r_ohm[m] * c_nom, 0.0, 0.0])
        rec = {'m': int(m), 't': float(t_end[m]), 'n_win': int(len(idx)), 'theta0': theta0.copy()}
        win = Window(tr, idx) if len(idx) >= 2 else None
        pcs = candidate_pairs(t_end, idx, lo_raw, hi_raw) if win is not None else np.zeros((0, 2), int)
        if win is not None:
            pcs = valid_at(win, pcs, theta0)
        if len(pcs) > MAX_PAIRS:
            pcs = pcs[np.sort(rng.choice(len(pcs), MAX_PAIRS, replace=False))]
        div_x = float(np.subtract(*np.percentile(win.x, [75, 25]))) if win is not None else 0.0
        div_t = float(np.subtract(*np.percentile(win.T, [75, 25]))) if (win is not None and win.T is not None) else 0.0
        free = [0, 1] + ([2] if div_t >= DIV_T else [])
        rec.update({'n_pairs': int(len(pcs)), 'div_x': div_x, 'div_t': div_t})
        theta = None
        if win is not None and len(pcs) >= MIN_PAIRS:
            pc, pd = pcs[:, 1], pcs[:, 0]
            if div_x >= DIV_X or div_t >= DIV_T:
                f = objective(win, pc, pd, theta0, free)
                start = (prev if prev is not None else theta0).copy()
                start = np.clip(start, BOUNDS[:, 0], BOUNDS[:, 1])
                x0 = start[free]
                simplex = np.vstack([x0, x0 + np.diag(SCALE[free] * 0.5)])
                simplex = np.clip(simplex, BOUNDS[free, 0], BOUNDS[free, 1])
                res = minimize(f, x0, method='Nelder-Mead', bounds=BOUNDS[free].tolist(),
                               options={'maxiter': maxiter, 'xatol': 1e-3, 'fatol': 1e-7, 'initial_simplex': simplex})
                theta = theta0.copy()
                theta[free] = np.clip(res.x, BOUNDS[free, 0], BOUNDS[free, 1])
                rec.update({'status': 'fit', 'nfev': int(res.nfev), 'J': float(res.fun), 'J0': f(theta0[free])})
                prev = theta.copy()
                cur = theta.copy()
            else:
                theta = theta0.copy()
                rec['status'] = 'no diversity (theta0)'
                cur = None
        else:
            rec['status'] = 'too few pairs'
        nxt = np.arange(m + 1, min(n, m + 1 + refit))
        if cur is not None:
            # the charges until the next fit that start after this one use the latest fitted theta
            theta_of[nxt[t_start[nxt] >= t_end[m]]] = cur
        if theta is not None:
            rec['theta'] = theta.copy()
            # out-of-sample label-free score on the pairs whose later charge is one of the next charges
            if len(nxt):
                oi = np.arange(max(0, nxt[0] - K_NEIGH), nxt[-1] + 1)
                ow = Window(tr, oi)
                op = candidate_pairs(t_end, oi, lo_raw, hi_raw)
                op = op[oi[op[:, 1]] >= nxt[0]] if len(op) else op
                op = valid_at(ow, op, theta0)
                if len(op):
                    pc, pd = op[:, 1], op[:, 0]
                    for nm, th in (('oos_sc', theta), ('oos_ir', theta0), ('oos_raw', np.zeros(3))):
                        rec[nm], rec[nm + '_n'] = loss_at(ow, pc, pd, th)
        fits.append(rec)
        m += refit
    return theta_of, fits


def corrected_v(p, theta):
    '''Corrected voltage trace of one charge (None if theta is undefined).'''
    if theta is None or not np.isfinite(theta).all():
        return None
    return p['v'] - eta(theta, np.broadcast_to(p['x'], len(p['v'])).astype(float),
                        None if p.get('T') is None else np.broadcast_to(p['T'], len(p['v'])).astype(float))


def summarize(fits):
    '''Label-free summary of one battery's fits: share fitted, median theta, pooled out-of-sample loss ratios.'''
    fs = [f for f in fits if 'theta' in f]
    out = {'n_fits': len(fits), 'n_theta': len(fs), 'n_fitted': sum(f.get('status') == 'fit' for f in fits)}
    if fs:
        th = np.array([f['theta'] for f in fs])
        out.update({'a_med': float(np.median(th[:, 0])), 'b_med': float(np.median(th[:, 1])),
                    'k_med': float(np.median(th[:, 2])), 'a0_med': float(np.median([f['theta0'][0] for f in fs]))})
    for nm in ('oos_sc', 'oos_ir', 'oos_raw'):
        v = [(f[nm], f[nm + '_n']) for f in fs if np.isfinite(f.get(nm, np.nan)) and f.get(nm + '_n', 0) > 0]
        out[nm] = float(sum(a * b for a, b in v) / sum(b for _, b in v)) if v else np.nan
    out['oos_sc_ir'] = out['oos_sc'] / out['oos_ir'] if out['oos_ir'] else np.nan
    out['oos_sc_raw'] = out['oos_sc'] / out['oos_raw'] if out['oos_raw'] else np.nan
    return out


# ----------------------------------------------------------------------------------------------- synthetic smoke test
def _synthetic(n=400, seed=1, true=(0.12, 0.08, 0.03), varying=True):
    '''Partial charges of a slowly ageing cell with a known overpotential (for the smoke test only).'''
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 401)
    ocv = 3.4 + 0.6 * s + 0.08 * np.tanh((s - 0.3) / 0.05) + 0.05 * np.tanh((s - 0.7) / 0.04)
    tr, t0, t1 = [], [], []
    t = 0.0
    for c in range(n):
        cap = 1.0 - 0.1 * c / n
        s0 = rng.uniform(0.05, 0.6)
        s1 = min(0.98, s0 + rng.uniform(0.2, 0.5))
        dur = int(rng.uniform(60, 240))
        base = rng.uniform(0.1, 0.6)
        x = base * (1 + 0.6 * np.sin(np.linspace(0, rng.uniform(2, 9), dur))) if varying else np.full(dur, base)
        x = np.clip(x, 0.03, None)
        dq = x / x.sum() * (s1 - s0) * cap
        q = np.cumsum(dq)
        ss = s0 + q / cap
        T = 25 + 10 * np.sin(2 * np.pi * c / 200) + rng.normal(0, 0.5)
        v = np.interp(ss, s, ocv) + eta(np.array(true), x, T) + rng.normal(0, 0.002, dur)
        tr.append({'v': v, 'x': x, 'q': q, 'T': np.full(dur, T)})
        t0.append(t)
        t += dur * 10
        t1.append(t)
        t += 3 * 3600
    return tr, np.array(t0), np.array(t1)


if __name__ == '__main__':
    import time
    tr, t0, t1 = _synthetic(n=200)
    t_ = time.time()
    th, fits = calibrate(tr, t0, t1, np.full(len(tr), 0.10), 1.0, refit=50, maxiter=80)
    print(f'synthetic: {time.time() - t_:.1f} s; true (0.12, 0.08, 0.03)')
    for f in fits:
        print({k: (np.round(v, 4) if isinstance(v, (float, np.ndarray)) else v) for k, v in f.items()})
    print(summarize(fits))
