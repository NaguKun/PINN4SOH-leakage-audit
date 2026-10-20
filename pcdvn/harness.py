'''
Leakage-free, prefix-causal evaluation harness and the Prefix-Causal Dual-View Network (PC-DVN) prototype.

Task: estimate the SOH of an unseen test battery at cycle t from its history x_1..x_t only.
Protocol (identical for every model):
  * battery-level train / validation / test split (test batteries as in PINN4SOH; every 5th training battery,
    in sorted order, is a validation battery used for early stopping);
  * features clipped to the training 0.1-99.9 percentiles and standardized with training mean / std;
  * cycle index divided by the largest training cycle index; SOH = capacity / nominal capacity;
    neural models regress the SOH standardized with the training mean / std and map predictions back;
  * no per-battery whole-life statistic anywhere (no per-battery min-max, no per-battery 3-sigma filter).

Models:
  cycle      gradient boosting on the cycle index only
  ridge,gbm  ridge / gradient boosting on [z_t, t]
  gbmq       gradient boosting median + 5% / 95% quantile models (for conformalized quantile regression)
  qc         gradient boosting on the total charged capacity of the cycle and the cycle index only (--source curves);
             a near-direct capacity measurement, used to check how much of a curve model's accuracy it explains
  abs        A0/A4: MLP on [z_t, t]                       (absolute-state branch only)
  gru_abs    GRU over the last W absolute feature vectors   (temporal baseline)
  traj       A3: GRU over battery-relative history          (trajectory branch only)
  concat     both branches, concatenated
  fixed      A1: both branches, fixed 0.5 / 0.5 fusion
  gate       A2: both branches, per-dimension reliability gate alpha(z_a, z_r, e_t)
  cnn        1D-CNN over the charging curve Q(V) and dQ/dV (with --source curves), concatenated with the MLP branch

--source curves replaces the 16 summary features by per-cycle charging curves extracted from the raw data
(rawcurves/extract.py): z = [Q(V) on 32 voltage points, total charged capacity, CC charge time], and the CNN sees the
full 128-point Q(V) and dQ/dV, standardized per voltage point with training statistics.

Pooling (--pool dataset|all) trains one model on the training batteries of several groups and reports each group's
test batteries separately; result files are then named <group>-<model>@<pool>[+oh]-seed<k>.

Run from the repository root:
  python pcdvn/harness.py --data XJTU --batch 2C --model gate --seed 0 --out results/pcdvn
  python pcdvn/harness.py --pool all --onehot --model gru_abs --seed 0 --out results/pcdvn
'''
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

XJTU_BATCHES = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
HUST_TEST = ['1-4', '1-8', '2-4', '2-8', '3-4', '3-8', '4-4', '4-8', '5-4', '5-7', '6-4', '6-8',
             '7-4', '7-8', '8-4', '8-8', '9-4', '9-8', '10-4', '10-8']
NEURAL = ['abs', 'gru_abs', 'traj', 'concat', 'fixed', 'gate', 'cnn']
CLASSIC = ['cycle', 'ridge', 'gbm', 'gbmq', 'qc']
PREFIXES = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


# ----------------------------------------------------------------------------------------------- data
def battery_split(data, batch):
    '''Test batteries exactly as in the PINN4SOH scripts (TJU with sorted listings). Returns paths, nominal capacity.'''
    if data == 'XJTU':
        root = 'data/XJTU data'
        files = sorted(f for f in os.listdir(root) if batch in f)
        test = [f for f in files if '4' in f or '8' in f]
        return ([os.path.join(root, f) for f in files if f not in test], [os.path.join(root, f) for f in test], 2.0)
    if data == 'HUST':
        root = 'data/HUST data'
        files = sorted(os.listdir(root))
        return ([os.path.join(root, f) for f in files if f[:-4] not in HUST_TEST],
                [os.path.join(root, f) for f in files if f[:-4] in HUST_TEST], 1.1)
    if data == 'MIT':
        train, test = [], []
        for b in ['2017-05-12', '2017-06-30', '2018-04-12']:
            root = os.path.join('data/MIT data', b)
            for f in sorted(os.listdir(root)):
                (test if int(f.split('-')[-1].split('.')[0]) % 5 == 0 else train).append(os.path.join(root, f))
        return train, test, 1.1
    if data == 'TJU':
        root = 'data/TJU data'
        b = int(batch)
        broot = os.path.join(root, sorted(os.listdir(root))[b])
        mod = [(5, 9), (4, 8), (5, 9)][b]
        files = sorted(os.listdir(broot))
        test = [f for i, f in enumerate(files) if (i + 1) % 10 in mod]
        return ([os.path.join(broot, f) for f in files if f not in test], [os.path.join(broot, f) for f in test],
                [3.5, 3.5, 2.5][b])
    raise ValueError(data)


_MIT_MAP = {}


def curve_file(path, curves_root):
    '''Extracted curve file for the battery whose preprocessed file is `path` (see rawcurves/).'''
    name = os.path.basename(path)[:-4]
    if 'XJTU' in path:
        return os.path.join(curves_root, 'XJTU', name.split('_battery')[0], name + '.npz')
    if 'TJU' in path:
        return os.path.join(curves_root, 'TJU', os.path.basename(os.path.dirname(path)), name + '.npz')
    if 'HUST' in path:
        return os.path.join(curves_root, 'HUST', name + '.npz')
    if 'MIT' in path:                         # preprocessed MIT files are matched to raw cells by capacity
        if not _MIT_MAP:
            m = pd.read_csv(os.path.join(curves_root, 'MIT', 'mapping.csv'))
            _MIT_MAP.update(dict(zip(m.battery, m.cell)))
        return os.path.join(curves_root, 'MIT', _MIT_MAP[name] + '.npz')
    raise ValueError(path)


def read_curves(path, curves_root, window=None, scalars=True):
    '''
    Curve features of the battery whose preprocessed file is `path`: z, cycle (n,), SOH (n,), Q(V) (n, points), qc (n,).
    window: (v_lo, v_hi) keeps only that voltage window of Q(V), re-referenced to its lower end (partial charging);
    scalars: append the total charged capacity and the CC charge time to z.
    '''
    d = dict(np.load(curve_file(path, curves_root)))
    # label sanity filter for raw-data artifacts (incomplete cycles with near-zero discharge capacity, cycles with two
    # discharges): keep 0.5 < SOH < 1.1 within 0.03 of the 11-cycle rolling median; acts on labels only
    soh = d['soh'].astype(np.float64)
    med = pd.Series(soh).rolling(11, center=True, min_periods=1).median().values
    ok = (soh > 0.5) & (soh < 1.1) & (np.abs(soh - med) < 0.03)
    d = {k: (v[ok] if k != 'v_grid' and len(v) == len(soh) else v) for k, v in d.items()}
    qv = d['qv'].astype(np.float64)
    if window is not None:
        keep = (d['v_grid'] >= window[0]) & (d['v_grid'] <= window[1])
        if keep.sum() < 8:
            raise ValueError(f'window {window} has {keep.sum()} grid points for {name}; grid {d["v_grid"][[0, -1]]}')
        qv = qv[:, keep] - qv[:, keep][:, :1]
    step = max(1, qv.shape[1] // 32)
    parts = [qv[:, ::step]] + ([d['qc'][:, None], d['tcc'][:, None]] if scalars else [])
    return np.concatenate(parts, 1), d['cycle'].astype(np.float64) - 1, d['soh'].astype(np.float64), qv, \
        d['qc'].astype(np.float64)


def read_battery(path, nominal):
    '''Raw features (n, 16), cycle index (n,), SOH (n,). Rows with non-finite values are dropped (row-local).'''
    df = pd.read_csv(path)
    df.insert(df.shape[1] - 1, 'cycle index', np.arange(len(df)))
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    x = df.iloc[:, :16].values.astype(np.float64)
    return x, df['cycle index'].values.astype(np.float64), df['capacity'].values / nominal


class Prepared:
    """
    Per-battery arrays after train-only clipping / standardization, plus causal history windows.
    groups: list of (data, batch). With several groups the training batteries of all of them are pooled (one model),
    validation batteries are the union of each group's validation batteries, and test batteries keep their group label.
    onehot: append a one-hot group indicator to the absolute inputs (z and the absolute history window).
    """

    def __init__(self, groups, window, onehot=False, source='features', curves_root='data/curves',
                 curve_window=None, curve_scalars=True):
        self.source = source
        self.groups = [f'{d}-{b}' if b is not None else d for d, b in groups]
        paths = {'fit': [], 'val': [], 'test': []}
        for gi, (data, batch) in enumerate(groups):
            train_paths, test_paths, nominal = battery_split(data, batch)
            val_paths = [p for i, p in enumerate(train_paths) if i % 5 == 4]
            paths['fit'] += [(p, nominal, gi) for p in train_paths if p not in val_paths]
            paths['val'] += [(p, nominal, gi) for p in val_paths]
            paths['test'] += [(p, nominal, gi) for p in test_paths]
        if source == 'curves':
            raw = {p: read_curves(p, curves_root, curve_window, curve_scalars) for name in paths for p, _, _ in paths[name]}
        else:
            raw = {p: read_battery(p, nominal) + (None, None) for name in paths for p, nominal, _ in paths[name]}
        fit_paths = [p for p, _, _ in paths['fit']]
        x_fit = np.concatenate([raw[p][0] for p in fit_paths])
        self.lo, self.hi = np.percentile(x_fit, 0.1, axis=0), np.percentile(x_fit, 99.9, axis=0)
        clipped = np.clip(x_fit, self.lo, self.hi)
        self.mu, self.sd = clipped.mean(0), clipped.std(0) + 1e-8
        self.t_scale = max(raw[p][1].max() for p in fit_paths)
        y_fit = np.concatenate([raw[p][2] for p in fit_paths])
        self.y_mu, self.y_sd = float(y_fit.mean()), float(y_fit.std() + 1e-8)
        if source == 'curves':                # per-voltage-point statistics of Q(V) and dQ/dV on training batteries
            q_fit = np.concatenate([raw[p][3] for p in fit_paths])
            g_fit = np.gradient(q_fit, axis=1)
            self.q_mu, self.q_sd = q_fit.mean(0), q_fit.std(0) + 1e-8
            self.g_mu, self.g_sd = g_fit.mean(0), g_fit.std(0) + 1e-8
        self.window = window
        self.n_onehot = len(groups) if (onehot and len(groups) > 1) else 0
        self.sets = {name: [self._battery(p, gi, *raw[p]) for p, _, gi in paths[name]] for name in paths}

    def _battery(self, path, gi, x, t, y, qv=None, qc=None):
        z = (np.clip(x, self.lo, self.hi) - self.mu) / self.sd
        if qv is not None:
            curve = np.stack([(qv - self.q_mu) / self.q_sd, (np.gradient(qv, axis=1) - self.g_mu) / self.g_sd], 1)
        else:
            curve = np.zeros((len(z), 1, 1))
        n, w = len(z), self.window
        # causal baseline: mean of the first min(k, 10) observed cycles
        csum = np.cumsum(z, axis=0)
        k = np.arange(1, n + 1)[:, None]
        base = np.where(k <= 10, csum / k, csum[min(9, n - 1)] / min(10, n))
        # history windows: rows k-w+1..k, left-padded with the first cycle (no future cycle is used)
        idx = np.clip(np.arange(n)[:, None] + np.arange(-w + 1, 1)[None, :], 0, None)
        zw = z[idx]                                                    # (n, w, 16)
        dz = np.concatenate([np.zeros_like(zw[:, :1]), np.diff(zw, axis=1)], axis=1)
        rel = zw - base[:, None, :]
        if self.n_onehot:
            oh = np.zeros((n, self.n_onehot))
            oh[:, gi] = 1
            z = np.concatenate([z, oh], 1)
            zw = np.concatenate([zw, np.repeat(oh[:, None, :], w, 1)], 2)
        tn = (t / self.t_scale)[:, None]
        return {'path': path, 'group': gi, 'z': z.astype(np.float32), 't': tn.astype(np.float32),
                'y': y.astype(np.float32), 'zw': zw.astype(np.float32),
                'traj': np.concatenate([rel, dz], axis=2).astype(np.float32), 'frac': (np.arange(n) + 1) / n,
                'curve': curve.astype(np.float32),
                'qc': (qc if qc is not None else np.zeros(n))[:, None].astype(np.float32)}

    def stack(self, name, group=None):
        bs = [b for b in self.sets[name] if group is None or b['group'] == group]
        out = {k: np.concatenate([b[k] for b in bs]) for k in ['z', 't', 'y', 'zw', 'traj', 'frac', 'curve', 'qc']}
        out['battery'] = np.concatenate([np.full(len(b['y']), i) for i, b in enumerate(bs)])
        out['weight'] = np.concatenate([np.full(len(b['y']), 1.0 / len(b['y'])) for b in bs]).astype(np.float32)
        return out


# --------------------------------------------------------------------------------------------- models
def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


class PCDVN(nn.Module):
    def __init__(self, kind, n_abs=16, n_traj=32, d=32):
        super().__init__()
        self.kind = kind
        if kind in ('abs', 'concat', 'fixed', 'gate', 'cnn'):
            self.abs_enc = mlp(n_abs + 1, d)
        if kind == 'cnn':
            self.cnn = nn.Sequential(nn.Conv1d(2, 16, 7, stride=2, padding=3), nn.GELU(),
                                     nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.GELU(),
                                     nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.GELU(),
                                     nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(128, d))
        if kind in ('traj', 'concat', 'fixed', 'gate'):
            self.traj_gru = nn.GRU(n_traj, d, batch_first=True)
            self.traj_proj = nn.Linear(d + 1, d)
        if kind == 'gru_abs':
            self.abs_gru = nn.GRU(n_abs, d, batch_first=True)
            self.abs_proj = nn.Linear(d + 1, d)
        if kind == 'gate':
            self.gate = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.Linear(d, d))
        self.head = mlp(2 * d if kind in ('concat', 'cnn') else d, 1)
        self.last_alpha = None

    def forward(self, z, t, zw, traj, curve=None):
        if self.kind == 'cnn':
            return self.head(torch.cat([self.cnn(curve), self.abs_enc(torch.cat([z, t], 1))], 1))
        if self.kind == 'gru_abs':
            return self.head(self.abs_proj(torch.cat([self.abs_gru(zw)[1][-1], t], 1)))
        a = self.abs_enc(torch.cat([z, t], 1)) if hasattr(self, 'abs_enc') else None
        r = self.traj_proj(torch.cat([self.traj_gru(traj)[1][-1], t], 1)) if hasattr(self, 'traj_gru') else None
        if self.kind == 'abs':
            h = a
        elif self.kind == 'traj':
            h = r
        elif self.kind == 'concat':
            h = torch.cat([a, r], 1)
        elif self.kind == 'fixed':
            h = 0.5 * a + 0.5 * r
        else:
            alpha = torch.sigmoid(self.gate(torch.cat([a, r, t], 1)))
            self.last_alpha = alpha.detach()
            h = alpha * a + (1 - alpha) * r
        return self.head(h)


def to_tensors(s, device):
    return [torch.from_numpy(s[k]).to(device) for k in ('z', 't', 'zw', 'traj', 'y', 'weight', 'curve')]


def predict(model, s, device, y_mu, y_sd, batch=4096):
    model.eval()
    preds, alphas = [], []
    z, t, zw, traj, _, _, curve = to_tensors(s, device)
    with torch.no_grad():
        for i in range(0, len(z), batch):
            sl = slice(i, i + batch)
            preds.append(y_mu + y_sd * model(z[sl], t[sl], zw[sl], traj[sl], curve[sl]).squeeze(1).cpu().numpy())
            if model.last_alpha is not None:
                alphas.append(model.last_alpha.mean(1).cpu().numpy())
    return np.concatenate(preds), (np.concatenate(alphas) if alphas else None)


def battery_rmse(pred, s):
    '''Mean over validation batteries of each battery's RMSE (the battery is the unit).'''
    err = (pred - s['y']) ** 2
    return float(np.mean([np.sqrt(err[s['battery'] == b].mean()) for b in np.unique(s['battery'])]))


def train_neural(kind, prep, seed, device, epochs=200, patience=20, batch=256, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    fit, val = prep.stack('fit'), prep.stack('val')
    model = PCDVN(kind, n_abs=fit['z'].shape[1], n_traj=fit['traj'].shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    z, t, zw, traj, y, w, curve = to_tensors(fit, device)
    y = (y - prep.y_mu) / prep.y_sd                   # standardized target
    w = w / w.mean()                                  # every battery has the same total weight
    best, best_state, wait, n = np.inf, None, 0, len(y)
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(n, device=device).split(batch):
            loss = (w[idx] * (model(z[idx], t[idx], zw[idx], traj[idx], curve[idx]).squeeze(1) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = battery_rmse(predict(model, val, device, prep.y_mu, prep.y_sd)[0], val)
        if score < best:
            best, best_state, wait = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait > patience:
                break
    model.load_state_dict(best_state)
    return model, best, epoch + 1


def train_classic(kind, prep, seed):
    '''Returns s -> (prediction, extra arrays); gbmq also returns the 5% / 95% quantile predictions.'''
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    fit = prep.stack('fit')
    cols = {'cycle': lambda s: s['t'], 'qc': lambda s: np.concatenate([s['qc'], s['t']], 1)}.get(
        kind, lambda s: np.concatenate([s['z'], s['t']], 1))
    if kind == 'gbmq':
        models = {q: HistGradientBoostingRegressor(loss='quantile', quantile=q, max_iter=300, random_state=seed)
                  .fit(cols(fit), fit['y'], sample_weight=fit['weight']) for q in (0.05, 0.5, 0.95)}
        return lambda s: (models[0.5].predict(cols(s)),
                          {'lo': models[0.05].predict(cols(s)), 'hi': models[0.95].predict(cols(s))})
    model = Ridge(alpha=1.0) if kind == 'ridge' else HistGradientBoostingRegressor(max_iter=300, random_state=seed)
    model.fit(cols(fit), fit['y'], sample_weight=fit['weight'])
    return lambda s: (model.predict(cols(s)), {})


# ------------------------------------------------------------------------------------------ evaluation
def evaluate(pred, s):
    err = pred - s['y']
    res = {'RMSE': float(np.sqrt(np.mean(err ** 2))), 'MAE': float(np.mean(np.abs(err))),
           'battery_RMSE': battery_rmse(pred, s)}
    for f in PREFIXES:
        m = s['frac'] <= f
        res[f'RMSE@{int(f * 100)}'] = float(np.sqrt(np.mean(err[m] ** 2)))
    return res


def save(out, name, res, pred, s, val_pred, val, alpha, extra=None, val_extra=None):
    with open(os.path.join(out, name + '.json'), 'w') as f:
        json.dump(res, f)
    more = {k: v for k, v in (extra or {}).items()}
    more.update({f'val_{k}': v for k, v in (val_extra or {}).items()})
    np.savez_compressed(os.path.join(out, name + '.npz'), pred=pred, y=s['y'], battery=s['battery'], frac=s['frac'],
                        val_pred=val_pred, val_y=val['y'], val_battery=val['battery'], val_frac=val['frac'],
                        **({'alpha': alpha} if alpha is not None else {}), **more)


def pool_groups(pool, data, batch):
    if pool == 'group':
        return [(data, batch)]
    if pool == 'dataset':
        return {'XJTU': [('XJTU', b) for b in XJTU_BATCHES], 'TJU': [('TJU', b) for b in '012'],
                'HUST': [('HUST', None)], 'MIT': [('MIT', None)]}[data]
    return ([('XJTU', b) for b in XJTU_BATCHES] + [('TJU', b) for b in '012'] + [('HUST', None), ('MIT', None)])


def main():
    ap = argparse.ArgumentParser('PC-DVN harness')
    ap.add_argument('--data', default=None, choices=['XJTU', 'TJU', 'HUST', 'MIT'])
    ap.add_argument('--batch', default=None)
    ap.add_argument('--pool', default='group', choices=['group', 'dataset', 'all'],
                    help='train on one group, on all groups of the dataset, or on all 11 groups (one model)')
    ap.add_argument('--onehot', action='store_true', help='append a group one-hot to the absolute inputs when pooling')
    ap.add_argument('--model', required=True, choices=CLASSIC + NEURAL)
    ap.add_argument('--source', default='features', choices=['features', 'curves'],
                    help='16 summary features (default) or charging curves extracted from the raw data')
    ap.add_argument('--curves', default='data/curves', help='root of the extracted curves (rawcurves/extract.py)')
    ap.add_argument('--curve_window', default=None, help='voltage window lo,hi of Q(V) to keep, e.g. 3.9,4.1 (partial charge)')
    ap.add_argument('--no_scalars', action='store_true', help='drop total charged capacity and CC charge time from z')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--window', type=int, default=30)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--out', default='results/pcdvn')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    start = time.time()
    if args.model == 'cnn' and args.source != 'curves':
        ap.error('the cnn model needs --source curves')
    if args.model == 'qc' and args.source != 'curves':
        ap.error('the qc model needs --source curves')
    cw = tuple(float(v) for v in args.curve_window.split(',')) if args.curve_window else None
    prep = Prepared(pool_groups(args.pool, args.data, args.batch), args.window, onehot=args.onehot,
                    source=args.source, curves_root=args.curves, curve_window=cw, curve_scalars=not args.no_scalars)
    info, alpha_of = {}, None
    if args.model in CLASSIC:
        f = train_classic(args.model, prep, args.seed)
        predict_set = lambda s: f(s)
    else:
        model, val_score, epochs = train_neural(args.model, prep, args.seed, device, epochs=args.epochs)
        predict_set = lambda s: predict(model, s, device, prep.y_mu, prep.y_sd)
        info = {'val_battery_RMSE': val_score, 'epochs': epochs,
                'params': sum(p.numel() for p in model.parameters())}
    tag = args.model if args.pool == 'group' else f'{args.model}@{args.pool}' + ('+oh' if prep.n_onehot else '')
    if args.source == 'curves':
        tag += '#curves' + ('' if cw is None else f'[{cw[0]:g},{cw[1]:g}]') + ('+noscalar' if args.no_scalars else '')
    os.makedirs(args.out, exist_ok=True)
    for gi, group in enumerate(prep.groups):
        test, val = prep.stack('test', gi), prep.stack('val', gi)
        pred, alpha = predict_set(test)
        val_pred, val_alpha = predict_set(val)
        extra, val_extra = (alpha, val_alpha) if isinstance(alpha, dict) else ({}, {})
        alpha = None if isinstance(alpha, dict) else alpha
        res = {'group': group, 'model': tag, 'seed': args.seed, **evaluate(pred, test), **info,
               'seconds': round(time.time() - start, 1), 'device': device}
        if alpha is not None:
            for f_lo, f_hi in [(0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0)]:
                m = (test['frac'] > f_lo) & (test['frac'] <= f_hi)
                res[f'alpha@{int(f_lo * 100)}-{int(f_hi * 100)}'] = float(alpha[m].mean())
        save(args.out, f'{group}-{tag}-seed{args.seed}', res, pred, test, val_pred, val, alpha, extra, val_extra)
        print(json.dumps(res))


if __name__ == '__main__':
    main()
