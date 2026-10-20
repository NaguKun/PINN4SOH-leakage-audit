'''
Label-scarce SOH estimation from a PARTIAL constant-current charge, with charge-curve completion pretraining (CCP).

Pretext task (no SOH labels): from a random voltage window [v_a, v_b] of one cycle's CC-charge curve Q(V), reconstruct
the whole curve Q(v) - Q(v_a) on the cell's voltage grid. A full charge from empty is a near-label (the charged capacity
tracks the discharge capacity), so completing the curve from a window is an SOH-like target that needs no capacity test.
Voltage enters as a continuous (absolute) coordinate, so cells of different chemistries and voltage ranges share one
model. Pretraining uses every curve source except the target source (leave-source-out; aliases in SOURCES).

Downstream, for a target group with N labeled training batteries (random draws), every method sees only a voltage
window of each cycle plus the cycle index:
  dq         gradient boosting on [charge in the window, t]                       (proxy baseline, as in partial.py)
  gbmw       gradient boosting on [Q_rel at 16 points, window charge, t], one model per evaluation window
  ridgew     ridge regression on the same features (a low-variance baseline for very few labels)
  ccp-lin    linear regression of SOH on [completed full-grid charge, t] from the frozen pretrained model
  ccp-probe  ridge on [pretrained window embedding, completed charge, t] (frozen encoder)
  ccp-gb     gradient boosting on the gbmw features plus the frozen model's completed charge and the first 16
             principal components of its window embedding (PCA fitted on the unlabeled training curves)
  rand-gb    ccp-gb with a randomly initialised network (are the gains just extra random features?)
  tgt-gb     ccp-gb with a network pretrained by completion on the target's unlabeled training curves only
             (is the external corpus needed?)
  ccp-ft     pretrained encoder + head fine-tuned on the labeled batteries, with the completion loss kept on the
             (unlabeled) curves of all training batteries
  tssl       same as ccp-ft from a random initialisation (target-only self-supervision: is the external corpus needed?)
  scratch    same network trained on the labels only (no completion loss, random init)
Splits as in harness.py; test batteries are never used for fitting, model selection or self-supervision.

  python pcdvn/fewshot.py pretrain --target TJU --corpus /kaggle/tmp/bl_curves data/curves/XJTU --out results/fewshot
  python pcdvn/fewshot.py eval --target XJTU --group 2C --out results/fewshot
'''
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from harness import battery_split, read_curves, curve_file
from partial import eval_windows, window_features

SOURCES = {'XJTU': ['xjtu'], 'TJU': ['tju', 'tongji'], 'HUST': ['hust'], 'MIT': ['mit', 'matr']}
GROUPS = {'XJTU': ['2C', '3C', 'R2.5'], 'TJU': ['0', '1'], 'HUST': [None], 'MIT': [None]}
V0, VS = 3.4, 0.5                          # voltage coordinate (v - V0) / VS
QS = 0.1                                    # charge scale (fractions of nominal capacity)


# ----------------------------------------------------------------------------------------------------------- corpus
NOT_LI_ION = ['zn-', 'zn_', 'na-', 'na_', 'naion', 'znion']


def source_of(path, root):
    '''<root folder>/<first sub-folder>, e.g. bl_curves/MATR or XJTU/2C (aliases are matched against this name).'''
    return os.path.basename(os.path.normpath(root)) + '/' + os.path.relpath(path, root).split(os.sep)[0]


def clean_curves(qv, max_cycles):
    '''Label-free cleaning: monotone curves whose full-grid charge is within 0.03 of its 11-cycle rolling median.'''
    import pandas as pd
    ext = qv[:, -1] - qv[:, 0]
    med = pd.Series(ext).rolling(11, center=True, min_periods=1).median().values
    ok = (np.abs(ext - med) < 0.03) & (np.diff(qv, axis=1).min(1) > -0.01) & (ext > 0.05) & np.isfinite(qv).all(1)
    idx = np.flatnonzero(ok)
    if len(idx) > max_cycles:
        idx = idx[np.linspace(0, len(idx) - 1, max_cycles).round().astype(int)]
    return qv[idx]


def load_corpus(roots, target, max_cycles=300):
    '''All cells of all sources except the target source: list of (source, v_grid (G,), qv (n, G)).'''
    bad = SOURCES[target]
    cells = []
    for root in roots:
        for f in sorted(glob.glob(os.path.join(root, '**', '*.npz'), recursive=True)):
            src = source_of(f, root)
            if any(b in src.lower() for b in bad + NOT_LI_ION):
                continue
            d = np.load(f)
            if 'qv' not in d or len(d['qv']) < 10:
                continue
            qv = clean_curves(d['qv'].astype(np.float64), max_cycles)
            if len(qv) >= 5:
                cells.append((src, d['v_grid'].astype(np.float64), qv))
    return cells


# ------------------------------------------------------------------------------------------------------------ model
class Fourier(nn.Module):
    def __init__(self, d, n=16):
        super().__init__()
        self.register_buffer('f', 2.0 ** torch.arange(n).float() * np.pi / 8)
        self.lin = nn.Linear(2 * n + 1, d)

    def forward(self, v):                                          # (B, L) -> (B, L, d)
        a = v.unsqueeze(-1) * self.f
        return self.lin(torch.cat([v.unsqueeze(-1), a.sin(), a.cos()], -1))


class CCP(nn.Module):
    '''Window encoder (tokens = grid points [Q_rel, asinh dQ/dV] + Fourier(v), CLS token) and a cross-attention decoder
    that predicts Q(v) - Q(v_a) at query voltages; SOH head on [CLS, completed full-grid charge, t].'''

    def __init__(self, d=128, layers=4, dec_layers=2, heads=4):
        super().__init__()
        self.vemb = Fourier(d)
        self.inp = nn.Linear(2, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True,
                                                                    norm_first=True), layers)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 2 * d, 0.1, batch_first=True,
                                                                    norm_first=True), dec_layers)
        self.qemb = Fourier(d)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.head = nn.Sequential(nn.Linear(d + 2, 64), nn.GELU(), nn.Linear(64, 1))

    def encode(self, v, q, mask):
        '''v, q (B, L) on the cell grid, mask (B, L) bool window. Returns memory (B, 1+L, d), padding mask.'''
        vn = (v - V0) / VS
        q0 = (q * mask).masked_fill(~mask, 1e9).min(1, keepdim=True).values
        qrel = ((q - q0) / QS) * mask
        dq = torch.diff(q, dim=1, prepend=q[:, :1]) / torch.diff(v, dim=1, prepend=v[:, :1] - (v[:, 1:2] - v[:, :1]))
        x = torch.stack([qrel, torch.asinh(dq) * mask], -1)
        tok = self.inp(x) + self.vemb(vn)
        tok = torch.cat([self.cls.expand(len(v), -1, -1), tok], 1)
        pad = torch.cat([torch.zeros(len(v), 1, dtype=torch.bool, device=v.device), ~mask], 1)
        return self.enc(tok, src_key_padding_mask=pad), pad

    def complete(self, mem, pad, vq):
        h = self.dec(self.qemb((vq - V0) / VS), mem, memory_key_padding_mask=pad)
        return self.out(h).squeeze(-1)                             # (Q(v) - Q(v_a)) / QS at vq

    def forward(self, v, q, mask, t):
        mem, pad = self.encode(v, q, mask)
        comp = self.complete(mem, pad, v)
        full = (comp[:, -1] - comp[:, 0]).unsqueeze(1)             # completed full-grid charge / QS
        soh = 0.9 + 0.1 * self.head(torch.cat([mem[:, 0], full, t], 1)).squeeze(1)
        return soh, comp, mem[:, 0], full.squeeze(1)


def random_mask(v, wmin=0.04, wmax=0.35):
    '''One random window per row of the voltage grids v (B, L): bool mask (B, L).'''
    B, L = v.shape
    step = (v[:, -1] - v[:, 0]) / (L - 1)
    width = torch.empty(B, device=v.device).uniform_(wmin, wmax)
    nw = (width / step).round().long().clamp(min=4, max=L - 1)
    i0 = (torch.rand(B, device=v.device) * (L - nw).float()).long()
    ar = torch.arange(L, device=v.device).unsqueeze(0)
    return (ar >= i0.unsqueeze(1)) & (ar <= (i0 + nw).unsqueeze(1))


def fixed_mask(n, L, i0, i1, device):
    ar = torch.arange(L, device=device).unsqueeze(0).expand(n, -1)
    return (ar >= i0) & (ar <= i1)


def completion_loss(model, v, q, mask):
    mem, pad = model.encode(v, q, mask)
    comp = model.complete(mem, pad, v)
    q0 = (q * mask).masked_fill(~mask, 1e9).min(1, keepdim=True).values
    return ((comp - (q - q0) / QS) ** 2).mean()


# --------------------------------------------------------------------------------------------------------- pretrain
def pretrain(args):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cells = load_corpus(args.corpus, args.target, args.max_cycles)
    srcs = sorted({c[0] for c in cells})
    print(f'corpus without {args.target}: {len(cells)} cells, {sum(len(c[2]) for c in cells)} curves, sources {srcs}',
          flush=True)
    hold = rng.random(len(cells)) < 0.05
    def pack(sel):
        V = np.concatenate([np.repeat(c[1][None], len(c[2]), 0) for c, s in zip(cells, sel) if s])
        Q = np.concatenate([c[2] for c, s in zip(cells, sel) if s])
        return torch.tensor(V, dtype=torch.float32, device=dev), torch.tensor(Q, dtype=torch.float32, device=dev)
    V, Q = pack(~hold)
    Vh, Qh = pack(hold)
    model = CCP().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == 'cuda')
    gen = torch.Generator(device='cpu').manual_seed(1)
    log, start = [], time.time()
    for step in range(args.steps):
        model.train()
        idx = torch.randint(len(V), (args.batch,), generator=gen).to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            loss = completion_loss(model, V[idx], Q[idx], random_mask(V[idx]))
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (step + 1) % 1000 == 0 or step + 1 == args.steps:
            model.eval()
            torch.manual_seed(123)
            with torch.no_grad():
                hl = np.mean([completion_loss(model, Vh[k:k + 2048], Qh[k:k + 2048], random_mask(Vh[k:k + 2048])).item()
                              for k in range(0, len(Vh), 2048)])
            log.append({'step': step + 1, 'train': loss.item(), 'heldout_cells': float(hl)})
            print(f'step {step + 1} train {loss.item():.4f} held-out cells {hl:.4f} ({time.time() - start:.0f}s)',
                  flush=True)
    os.makedirs(args.out, exist_ok=True)
    torch.save({'model': model.state_dict(), 'sources': srcs, 'log': log, 'cells': len(cells)},
               os.path.join(args.out, f'ccp-wo{args.target}.pt'))


# ------------------------------------------------------------------------------------------------------------- eval
def load_group(target, group, curves_root):
    train, test, _ = battery_split(target, group)
    def read(paths):
        out = []
        for p in paths:
            _, cyc, soh, qv, _ = read_curves(p, curves_root, window=None, scalars=False)
            out.append({'qv': qv, 'soh': soh, 'cycle': cyc})
        return out
    grid = np.load(curve_file(test[0], curves_root))['v_grid'].astype(np.float64)
    return read(train), read(test), grid


def stack(bs, t_scale):
    return {'qv': np.concatenate([b['qv'] for b in bs]), 'soh': np.concatenate([b['soh'] for b in bs]),
            't': np.concatenate([b['cycle'] for b in bs]) / t_scale,
            'battery': np.concatenate([np.full(len(b['soh']), i) for i, b in enumerate(bs)]),
            'weight': np.concatenate([np.full(len(b['soh']), 1.0 / len(b['soh'])) for b in bs])}


def classic(kind, lab, test, wins, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    preds = {}
    for name, i0, i1 in wins:
        def feat(s):
            qf, dq = window_features(s['qv'], i0, i1)
            return np.concatenate(([dq] if kind == 'dq' else [qf, dq]) + [s['t'][:, None]], 1)
        if kind == 'ridgew':
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
        else:
            m = HistGradientBoostingRegressor(max_iter=300, random_state=seed)
        m.fit(feat(lab), lab['soh'], **{'ridgecv__sample_weight' if kind == 'ridgew' else 'sample_weight': lab['weight']})
        preds[name] = m.predict(feat(test))
    return preds


def embed(model, s, grid, i0, i1, dev, bs=2048):
    model.eval()
    out_e, out_f = [], []
    v = torch.tensor(grid, dtype=torch.float32, device=dev).unsqueeze(0)
    with torch.no_grad():
        for k in range(0, len(s['qv']), bs):
            q = torch.tensor(s['qv'][k:k + bs], dtype=torch.float32, device=dev)
            n = len(q)
            vv = v.expand(n, -1)
            mem, pad = model.encode(vv, q, fixed_mask(n, len(grid), i0, i1, dev))
            comp = model.complete(mem, pad, vv)
            out_e.append(mem[:, 0].float().cpu().numpy())
            out_f.append((comp[:, -1] - comp[:, 0]).float().cpu().numpy())
    return np.concatenate(out_e), np.concatenate(out_f)


def probe(kind, model, lab, test, grid, wins, dev):
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    preds = {}
    for name, i0, i1 in wins:
        (el, fl), (et, ft) = embed(model, lab, grid, i0, i1, dev), embed(model, test, grid, i0, i1, dev)
        if kind == 'ccp-lin':
            xl, xt = np.c_[fl, lab['t']], np.c_[ft, test['t']]
            m = LinearRegression()
            m.fit(xl, lab['soh'], sample_weight=lab['weight'])
        else:
            xl, xt = np.c_[el, fl, lab['t']], np.c_[et, ft, test['t']]
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
            m.fit(xl, lab['soh'], ridgecv__sample_weight=lab['weight'])
        preds[name] = m.predict(xt)
    return preds


def pretrain_target(unl, grid, dev, steps, seed=0, batch=512, lr=5e-4):
    '''Completion pretraining on the unlabeled training curves of the target group only.'''
    torch.manual_seed(seed)
    model = CCP().to(dev)
    Q = torch.tensor(unl['qv'], dtype=torch.float32, device=dev)
    v = torch.tensor(grid, dtype=torch.float32, device=dev).unsqueeze(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    for _ in range(steps):
        model.train()
        idx = torch.randint(len(Q), (batch,), device=dev)
        vb = v.expand(batch, -1)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            loss = completion_loss(model, vb, Q[idx], random_mask(vb))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model.state_dict()


def hybrid(model, lab, unl, test, grid, wins, dev, seed, n_pc=16):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingRegressor
    preds = {}
    for name, i0, i1 in wins:
        (el, fl), (eu, _), (et, ft) = (embed(model, s, grid, i0, i1, dev) for s in (lab, unl, test))
        pca = PCA(n_pc, random_state=0).fit(eu)
        def feat(s, e, f):
            qf, dq = window_features(s['qv'], i0, i1)
            return np.concatenate([qf, dq, s['t'][:, None], f[:, None], pca.transform(e)], 1)
        m = HistGradientBoostingRegressor(max_iter=300, random_state=seed)
        m.fit(feat(lab, el, fl), lab['soh'], sample_weight=lab['weight'])
        preds[name] = m.predict(feat(test, et, ft))
    return preds


def finetune(model, lab, unl, test, grid, wins, dev, seed, lam, steps, lr, batch=256):
    torch.manual_seed(seed)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    v = T(grid).unsqueeze(0)
    ql, yl, tl, wl = T(lab['qv']), T(lab['soh']), T(lab['t'])[:, None], T(lab['weight'] / lab['weight'].mean())
    qu = T(unl['qv'])
    opt = torch.optim.AdamW([{'params': model.head.parameters(), 'lr': 3e-3},
                             {'params': [p for n, p in model.named_parameters() if not n.startswith('head')], 'lr': lr}],
                            weight_decay=1e-2)
    for step in range(steps):
        model.train()
        idx = torch.randint(len(ql), (batch,), device=dev)
        vb = v.expand(batch, -1)
        soh, _, _, _ = model(vb, ql[idx], random_mask(vb), tl[idx])
        loss = (wl[idx] * (soh - yl[idx]) ** 2).mean() / 1e-4      # SOH error in units of 0.01
        if lam > 0:
            ju = torch.randint(len(qu), (batch,), device=dev)
            loss = loss + lam * completion_loss(model, vb, qu[ju], random_mask(vb))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    preds = {}
    qt, tt = T(test['qv']), T(test['t'])[:, None]
    with torch.no_grad():
        for name, i0, i1 in wins:
            out = []
            for k in range(0, len(qt), 2048):
                n = len(qt[k:k + 2048])
                out.append(model(v.expand(n, -1), qt[k:k + 2048], fixed_mask(n, len(grid), i0, i1, dev),
                                 tt[k:k + 2048])[0].cpu().numpy())
            preds[name] = np.concatenate(out)
    return preds


def evaluate(args):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    group = None if args.group in (None, 'None') else args.group
    train, test_b, grid = load_group(args.target, group, args.curves)
    wins = eval_windows(grid)
    ck = torch.load(os.path.join(args.ckpt or args.out, f'ccp-wo{args.target}.pt'), map_location=dev)
    gname = f'{args.target}-{group}' if group else args.target
    os.makedirs(os.path.join(args.out, 'eval'), exist_ok=True)
    ns = [n for n in args.n_labeled if n < len(train)] + [len(train)]
    tgt_state = None
    for n in ns:
        for draw in range(1 if n == len(train) else args.draws):
            tag = f'{gname}-n{n}-d{draw}'
            path = os.path.join(args.out, 'eval', tag + '.json')
            if os.path.exists(path):
                continue
            if time.time() > float(os.environ.get('FEWSHOT_DEADLINE', 'inf')):
                print('deadline reached, skipping the remaining settings', flush=True)
                return
            rng = np.random.default_rng(1000 * n + draw)
            pick = sorted(rng.choice(len(train), n, replace=False))
            labeled = [train[i] for i in pick]
            t_scale = max(b['cycle'].max() for b in labeled) + 1
            lab, unl, test = stack(labeled, t_scale), stack(train, t_scale), stack(test_b, t_scale)
            res = {'group': gname, 'n_labeled': n, 'draw': draw, 'labeled': [int(i) for i in pick],
                   'n_train': len(train), 'n_test': len(test_b), 'windows': [w[0] for w in wins]}
            preds, start = {}, time.time()
            for m in args.methods:
                t0 = time.time()
                if m in ('dq', 'gbmw', 'ridgew'):
                    preds[m] = classic(m, lab, test, wins, draw)
                elif m in ('ccp-lin', 'ccp-probe'):
                    model = CCP().to(dev)
                    model.load_state_dict(ck['model'])
                    preds[m] = probe(m, model, lab, test, grid, wins, dev)
                elif m in ('ccp-gb', 'rand-gb', 'tgt-gb'):
                    torch.manual_seed(0)
                    model = CCP().to(dev)
                    if m == 'ccp-gb':
                        model.load_state_dict(ck['model'])
                    elif m == 'tgt-gb':
                        if tgt_state is None:          # unlabeled curves of all training batteries: same for every N
                            tgt_state = pretrain_target(unl, grid, dev, args.tgt_steps)
                        model.load_state_dict(tgt_state)
                    preds[m] = hybrid(model, lab, unl, test, grid, wins, dev, draw)
                else:
                    model = CCP().to(dev)
                    if m == 'ccp-ft':
                        model.load_state_dict(ck['model'])
                    preds[m] = finetune(model, lab, unl, test, grid, wins, dev, draw,
                                        lam=0.0 if m == 'scratch' else args.lam, steps=args.ft_steps,
                                        lr=1e-4 if m == 'ccp-ft' else 3e-4)
                for w, p in preds[m].items():
                    err = p - test['soh']
                    res[f'{m}|RMSE[{w}]'] = float(np.sqrt(np.mean(err ** 2)))
                    res[f'{m}|bRMSE[{w}]'] = float(np.mean([np.sqrt(np.mean(err[test['battery'] == b] ** 2))
                                                            for b in np.unique(test['battery'])]))
                res[f'{m}|seconds'] = round(time.time() - t0, 1)
            with open(path, 'w') as f:
                json.dump(res, f)
            np.savez_compressed(os.path.join(args.out, 'eval', tag + '.npz'), y=test['soh'], battery=test['battery'],
                                **{f'{m}|{w}': p for m, d in preds.items() for w, p in d.items()})
            summ = {m: np.mean([res[f'{m}|RMSE[{w[0]}]'] for w in wins]) for m in args.methods}
            print(tag, f'({time.time() - start:.0f}s)', ' '.join(f'{m}={v:.4f}' for m, v in summ.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['pretrain', 'eval'])
    ap.add_argument('--target', required=True, choices=list(SOURCES))
    ap.add_argument('--group', default=None)
    ap.add_argument('--corpus', nargs='+', default=['data/curves'])
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--out', default='results/fewshot')
    ap.add_argument('--max_cycles', type=int, default=300)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--n_labeled', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--methods', nargs='+',
                    default=['dq', 'gbmw', 'ridgew', 'ccp-lin', 'ccp-probe', 'ccp-ft', 'tssl', 'scratch'])
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--tgt_steps', type=int, default=10000)
    ap.add_argument('--ckpt', default=None, help='folder with ccp-wo<target>.pt (default: --out)')
    ap.add_argument('--ft_steps', type=int, default=800)
    args = ap.parse_args()
    pretrain(args) if args.stage == 'pretrain' else evaluate(args)


if __name__ == '__main__':
    main()
