'''
SOH estimation from a PARTIAL constant-current charge (a voltage window of the Q(V) curve), leak-free.

The full CC charge makes SOH nearly trivial (charged capacity ~ discharged capacity), so every input here is a voltage
window [v_a, v_b] of one cycle's Q(V) curve, re-referenced to its lower end: Q_rel(V) = Q(V) - Q(v_a), plus dQ/dV and the
cycle index. No total charged capacity, no CC time, no full-curve information.

Models
  dq        gradient boosting on [dQ_window, t]                         (charge accumulated in the window: proxy baseline)
  gbmw      gradient boosting on [Q_rel at 16 points, dQ_window, t], trained separately for each evaluation window
  gbmh      gbmw plus the causal mean of the same window features over the battery's previous 10 cycles (history of
            partial charges; uses no future cycle)
  wcnn      one 1D-CNN for all windows: trained on random windows (masked), evaluated on every evaluation window
  wtrans    one Transformer over voltage tokens [Q_rel, dQ/dV, V] with a padding mask, trained on random windows
Evaluation windows: widths 0.05 / 0.1 / 0.2 / 0.3 V at the low / middle / high end of the group's voltage grid.
Splits and label filter as in harness.py (battery-level train / validation / test).

  python pcdvn/partial.py --data XJTU --batch 2C --model wcnn --seed 0 --out results/partial
'''
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from harness import battery_split, read_curves, curve_file

WIDTHS = [0.05, 0.1, 0.2, 0.3]
POSITIONS = ['low', 'mid', 'high']


def load(data, batch, curves_root):
    train, test, _ = battery_split(data, batch)
    val = [p for i, p in enumerate(train) if i % 5 == 4]
    fit = [p for p in train if p not in val]
    out = {}
    for name, paths in [('fit', fit), ('val', val), ('test', test)]:
        bs = []
        for p in paths:
            _, cyc, soh, qv, _ = read_curves(p, curves_root, window=None, scalars=False)
            bs.append({'qv': qv, 'soh': soh, 'cycle': cyc, 'frac': (np.arange(len(soh)) + 1) / len(soh)})
        out[name] = bs
    grid = np.load(curve_file(test[0], curves_root))['v_grid'].astype(np.float64)
    return out, grid


def eval_windows(grid):
    '''(name, i0, i1) index windows: each width at the low end, centred, and at the high end of the grid.'''
    lo, hi, step = grid[0], grid[-1], grid[1] - grid[0]
    wins = []
    for w in WIDTHS:
        if w > hi - lo:
            continue
        n = int(round(w / step))
        starts = {'low': 0, 'mid': (len(grid) - n) // 2, 'high': len(grid) - 1 - n}
        for pos in POSITIONS:
            i0 = starts[pos]
            wins.append((f'{w:g}V-{pos}', i0, i0 + n))
    return wins


def stack(bs):
    return {'qv': np.concatenate([b['qv'] for b in bs]), 'soh': np.concatenate([b['soh'] for b in bs]),
            't': np.concatenate([b['cycle'] for b in bs]), 'frac': np.concatenate([b['frac'] for b in bs]),
            'battery': np.concatenate([np.full(len(b['soh']), i) for i, b in enumerate(bs)]),
            'weight': np.concatenate([np.full(len(b['soh']), 1.0 / len(b['soh'])) for b in bs])}


def window_features(qv, i0, i1, n_points=16):
    q = qv[:, i0:i1 + 1] - qv[:, i0:i0 + 1]
    idx = np.linspace(0, q.shape[1] - 1, n_points).round().astype(int)
    return q[:, idx], q[:, -1:]


# ----------------------------------------------------------------------------------------------- neural
class WCNN(nn.Module):
    '''Input channels: Q_rel (masked), dQ/dV (masked), mask. Masked global pooling, then [features, t] -> SOH.'''

    def __init__(self, d=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(3, 32, 5, padding=2), nn.GELU(), nn.Conv1d(32, 64, 5, padding=2), nn.GELU(),
                                  nn.Conv1d(64, d, 5, padding=2), nn.GELU())
        self.head = nn.Sequential(nn.Linear(2 * d + 2, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, mask, t):
        h = self.conv(x)
        m = mask.unsqueeze(1)
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        mx = (h + (m - 1) * 1e4).max(2).values
        width = mask.sum(1, keepdim=True) / mask.shape[1]
        return self.head(torch.cat([mean, mx, t, width], 1))


class WTrans(nn.Module):
    '''Tokens = grid points [Q_rel, dQ/dV, V]; key padding mask outside the window; mean pooling; [pooled, t] -> SOH.'''

    def __init__(self, d=64, layers=3, heads=4):
        super().__init__()
        self.inp = nn.Linear(3, d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.Linear(d + 2, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, mask, t):
        tok = self.inp(x.transpose(1, 2))                       # (B, L, 3) -> (B, L, d)
        h = self.enc(tok, src_key_padding_mask=~mask.bool())
        m = mask.unsqueeze(2)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        width = mask.sum(1, keepdim=True) / mask.shape[1]
        return self.head(torch.cat([pooled, t, width], 1))


def build_input(qv, g_mu, g_sd, i0, i1, vpos):
    '''qv (B, L) tensor, window index tensors i0, i1 (B,) -> x (B, 3, L), mask (B, L).'''
    L = qv.shape[1]
    ar = torch.arange(L, device=qv.device).unsqueeze(0)
    mask = ((ar >= i0.unsqueeze(1)) & (ar <= i1.unsqueeze(1))).float()
    q0 = qv.gather(1, i0.unsqueeze(1))
    qrel = (qv - q0) * mask / 0.1                               # SOH-scale units
    dq = torch.diff(qv, dim=1, prepend=qv[:, :1])
    dq = (dq - g_mu) / g_sd * mask
    return torch.stack([qrel, dq, vpos.expand_as(qv) * mask], 1), mask


def random_windows(n, L, step, device, wmin=0.04, wmax=0.35):
    width = torch.empty(n, device=device).uniform_(wmin, wmax)
    nw = (width / step).round().long().clamp(min=4, max=L - 1)
    i0 = (torch.rand(n, device=device) * (L - nw).float()).long()
    return i0, i0 + nw


def train_neural(kind, data, grid, wins, seed, device, epochs=150, patience=20, batch=512, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    fit, val = stack(data['fit']), stack(data['val'])
    step, L = grid[1] - grid[0], len(grid)
    t_scale = fit['t'].max()
    y_mu, y_sd = fit['soh'].mean(), fit['soh'].std() + 1e-8
    dq_fit = np.diff(fit['qv'], axis=1, prepend=fit['qv'][:, :1])
    g_mu = torch.tensor(dq_fit.mean(), device=device, dtype=torch.float32)
    g_sd = torch.tensor(dq_fit.std() + 1e-8, device=device, dtype=torch.float32)
    vpos = torch.tensor((grid - grid[0]) / (grid[-1] - grid[0]), device=device, dtype=torch.float32).unsqueeze(0)
    T = lambda a: torch.tensor(a, device=device, dtype=torch.float32)
    q, y, t, w = T(fit['qv']), T((fit['soh'] - y_mu) / y_sd), T(fit['t'] / t_scale)[:, None], T(fit['weight'])
    w = w / w.mean()
    model = (WCNN() if kind == 'wcnn' else WTrans()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def predict(s, i0, i1):
        model.eval()
        qs, ts = T(s['qv']), T(s['t'] / t_scale)[:, None]
        out = []
        with torch.no_grad():
            for k in range(0, len(qs), 1024):          # attention over 128 tokens: keep prediction batches small
                sl = slice(k, k + 1024)
                n = len(qs[sl])
                x, m = build_input(qs[sl], g_mu, g_sd, torch.full((n,), i0, device=device),
                                   torch.full((n,), i1, device=device), vpos)
                out.append(model(x, m, ts[sl]).squeeze(1).cpu().numpy())
        return y_mu + y_sd * np.concatenate(out)

    def val_score():
        errs = []
        for _, i0, i1 in wins:
            p = predict(val, i0, i1)
            errs.append(np.mean([np.sqrt(np.mean((p - val['soh'])[val['battery'] == b] ** 2))
                                 for b in np.unique(val['battery'])]))
        return float(np.mean(errs))

    best, best_state, wait = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(y), device=device).split(batch):
            i0, i1 = random_windows(len(idx), L, step, device)
            x, m = build_input(q[idx], g_mu, g_sd, i0, i1, vpos)
            loss = (w[idx] * (model(x, m, t[idx]).squeeze(1) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = val_score()
        if score < best:
            best, best_state, wait = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait > patience:
                break
    model.load_state_dict(best_state)
    return predict, best, epoch + 1


def causal_mean(x, battery, k=10):
    '''Mean of each row over the same battery's current and previous k-1 rows (rows are in cycle order).'''
    import pandas as pd
    return pd.DataFrame(x).groupby(battery).rolling(k, min_periods=1).mean().reset_index(level=0, drop=True) \
        .sort_index().values


def train_gbm(kind, data, wins, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    fit = stack(data['fit'])
    t_scale = fit['t'].max()

    def features(s, i0, i1):
        qf, dq = window_features(s['qv'], i0, i1)
        if kind == 'dq':
            parts = [dq]
        else:
            parts = [qf, dq]
            if kind == 'gbmh':
                parts.append(causal_mean(np.concatenate([qf, dq], 1), s['battery']))
        return np.concatenate(parts + [s['t'][:, None] / t_scale], 1)

    models = {name: HistGradientBoostingRegressor(max_iter=300, random_state=seed)
              .fit(features(fit, i0, i1), fit['soh'], sample_weight=fit['weight']) for name, i0, i1 in wins}
    return lambda s, i0, i1, name: models[name].predict(features(s, i0, i1))


def main():
    ap = argparse.ArgumentParser('partial-charge SOH')
    ap.add_argument('--data', required=True, choices=['XJTU', 'TJU', 'HUST', 'MIT'])
    ap.add_argument('--batch', default=None)
    ap.add_argument('--model', required=True, choices=['dq', 'gbmw', 'gbmh', 'wcnn', 'wtrans'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--out', default='results/partial')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    start = time.time()
    data, grid = load(args.data, args.batch, args.curves)
    wins = eval_windows(grid)
    test = stack(data['test'])
    group = f'{args.data}-{args.batch}' if args.batch is not None else args.data
    info = {}
    if args.model in ('dq', 'gbmw', 'gbmh'):
        f = train_gbm(args.model, data, wins, args.seed)
        preds = {name: f(test, i0, i1, name) for name, i0, i1 in wins}
    else:
        f, val_score, epochs = train_neural(args.model, data, grid, wins, args.seed, device, epochs=args.epochs)
        preds = {name: f(test, i0, i1) for name, i0, i1 in wins}
        info = {'val_mean_battery_RMSE': val_score, 'epochs': epochs}
    res = {'group': group, 'model': args.model, 'seed': args.seed, 'device': device,
           'seconds': round(time.time() - start, 1), 'grid': [float(grid[0]), float(grid[-1])], **info}
    for name, p in preds.items():
        res[f'RMSE[{name}]'] = float(np.sqrt(np.mean((p - test['soh']) ** 2)))
    os.makedirs(args.out, exist_ok=True)
    tag = f'{group}-{args.model}-seed{args.seed}'
    with open(os.path.join(args.out, tag + '.json'), 'w') as fh:
        json.dump(res, fh)
    np.savez_compressed(os.path.join(args.out, tag + '.npz'), y=test['soh'], battery=test['battery'], frac=test['frac'],
                        windows=np.array([w[0] for w in wins]), **{f'pred_{w[0]}': preds[w[0]] for w in wins})
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}))


if __name__ == '__main__':
    main()
