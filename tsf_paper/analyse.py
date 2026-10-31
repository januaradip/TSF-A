"""
Analysis of X1-X4, X5a, X7, X8 on the official splits 1-3 (units locked so that several sessions share the work).

Configurations (sequence features [N, T, D]; SVM and logistic regression use mean + std over time):
  X1  hoof_g, hoof, mbh_g, mbh, sdmd (3x3), tsf (blend), tsffull, tsfA (= sdmd + mean C per cell, proposed)
  X2  hoofA, mbhA   (the reliability channel C appended to HOOF 3x3 / MBH 3x3)
  X3  smed, sgau            smoothing only (temporal median / Gaussian of the warped flows)
      sdmd_chat             sdmd + E[C | magnitude] (C replaced by its best prediction from the magnitude alone)
      sdmd_cshuf            sdmd + C of another clip (random permutation within train and within test)
      fbA                   sdmd + forward-backward confidence per cell
      tsfA_fb               sdmd + C + forward-backward confidence
  X4  (split 1)  tsfA_k{1,2}_s{0.25,0.5,1.0}, tsfA_ad (adaptive floor), sdmd_/tsfA_ on grids 1x1, 2x2, 4x4 and the
      pyramid (1x1 + 2x2 + 3x3), sdmd_mean / tsfA_mean (mean pooling only)
  X11 (kind x11, logistic regression)  frozen R(2+1)D-18 Kinetics embedding alone and fused with the descriptors
  X12 (kind x12, RBF-SVM; stored beside the svm units)  combinations without new extraction: smoothing + C,
      HOOF/MBH + C + C_fb, magnitude and shuffled controls for MBH/HOOF, MBH + SDMD (+ C)
Classifiers: RBF-SVM (C 10, main), logistic regression, BiLSTM (3 seeds; X1 + X2 only).
SVM and logistic regression are trained on train + val; the BiLSTM uses val for early stopping.
"""
import glob, json, math, os, time

import numpy as np

from . import common as K

X1 = ['hoof_g', 'hoof', 'mbh_g', 'mbh', 'sdmd', 'tsf', 'tsffull', 'tsfA']
X2 = ['hoofA', 'mbhA']
X3 = ['smed', 'sgau', 'sdmd_chat', 'sdmd_cshuf', 'fbA', 'tsfA_fb']
X4 = ([f'tsfA_k{k}_s{s}' for k in (1, 2) for s in K.CFG['SIGMAS']] + ['tsfA_ad']
      + [f'{d}_{g}' for g in ('1x1', '2x2', '4x4', 'pyr') for d in ('sdmd', 'tsfA')] + ['sdmd_mean', 'tsfA_mean'])
X12 = ['sgauA', 'sgauA_fb', 'hoofA_fb', 'mbhA_fb', 'hoof_chat', 'mbh_chat', 'mbh_cshuf', 'mbh_sdmd', 'mbh_sdmdA',
       'mbh_sdmdA_fb']
COMPOSE = {'sgauA': ['sgau', 'C'], 'sgauA_fb': ['sgau', 'C', 'cfb'], 'hoofA_fb': ['hoof', 'C', 'cfb'],
           'mbhA_fb': ['mbh', 'C', 'cfb'], 'hoof_chat': ['hoof', 'chat'], 'mbh_chat': ['mbh', 'chat'],
           'mbh_cshuf': ['mbh', 'cshuf'], 'mbh_sdmd': ['mbh', 'sdmd_3x3'], 'mbh_sdmdA': ['mbh', 'sdmd_3x3', 'C'],
           'mbh_sdmdA_fb': ['mbh', 'sdmd_3x3', 'C', 'cfb']}
X14 = ['sdmd_noent', 'sdmd_nomag', 'sdmd_nohist', 'sdmd_histonly', 'tsfA_noent']      # SDMD component ablation (SVM)
X15 = ['hoof', 'mbh', 'sdmd', 'tsfA', 'mbhA', 'tsfA_fb', 'mbh_sdmd', 'mbh_sdmdA_fb']      # SVM tuned per descriptor
SDMD_PARTS = {'noent': [0, 1] + list(range(3, 11)), 'nomag': list(range(2, 11)), 'nohist': [0, 1, 2],
              'histonly': list(range(3, 11))}       # per cell: [mean |F|, std |F|, entropy, 8-bin histogram]
X11 = (['deep', 'deep__sdmd', 'deep__tsfA', 'deep__tsfA_fb', 'deep__sdmd_cshuf', 'deep__mbh', 'deep__mbhA', 'deep__mbh_sdmdA_fb']
       + ['late__sdmd', 'late__tsfA', 'late__tsfA_fb', 'late__sdmd_cshuf', 'late__mbh', 'late__mbhA'])
LABEL = {'hoof_g': 'HOOF (global)', 'hoof': 'HOOF 3x3', 'mbh_g': 'MBH (global)', 'mbh': 'MBH 3x3', 'sdmd': 'SDMD',
         'tsf': 'TSF blend', 'tsffull': 'TSF full', 'tsfA': 'TSF-A (proposed)', 'hoofA': 'HOOF 3x3 + C',
         'mbhA': 'MBH 3x3 + C', 'smed': 'Temporal median', 'sgau': 'Temporal Gaussian', 'sdmd_chat': 'SDMD + E[C|mag]',
         'sdmd_cshuf': 'SDMD + shuffled C', 'fbA': 'SDMD + C_fb', 'tsfA_fb': 'SDMD + C + C_fb',
         'sgauA': 'Temporal Gaussian + C', 'sgauA_fb': 'Temporal Gaussian + C + C_fb', 'hoofA_fb': 'HOOF 3x3 + C + C_fb',
         'mbhA_fb': 'MBH 3x3 + C + C_fb', 'hoof_chat': 'HOOF 3x3 + E[C|mag]', 'mbh_chat': 'MBH 3x3 + E[C|mag]',
         'mbh_cshuf': 'MBH 3x3 + shuffled C', 'mbh_sdmd': 'MBH 3x3 + SDMD', 'mbh_sdmdA': 'MBH 3x3 + SDMD + C',
         'mbh_sdmdA_fb': 'MBH 3x3 + SDMD + C + C_fb', 'sdmd_noent': 'SDMD without entropy',
         'sdmd_nomag': 'SDMD without magnitude statistics', 'sdmd_nohist': 'SDMD without direction histogram',
         'sdmd_histonly': 'SDMD direction histogram only', 'tsfA_noent': 'TSF-A without entropy'}
for _n in X11:
    _h = _n.split('__')[1:]
    LABEL[_n] = ('R(2+1)D' + ''.join(' + ' + LABEL.get(p, p) for p in _h) if _n.startswith('deep')
                 else f'R(2+1)D, late fusion with {LABEL.get(_h[0], _h[0])}')
C_MAIN = f'c_k2_s{K.CFG["SIGMA"]}'
CLFS = ('svm', 'lr', 'lstm')


# =============================================================================== features
class Feats:
    """Lazy, memory-mapped access to the consolidated cache of one dataset x backbone."""

    def __init__(self, work, ds, bb):
        self.dir = os.path.join(work, 'cache', ds, bb)
        idx = os.path.join(self.dir, 'index.json')
        if not os.path.exists(idx):
            raise FileNotFoundError(f'{ds}/{bb}: cache missing; run LANGKAH = "check" after extract')
        self.clips = json.load(open(idx))['clips']
        self.row = {v[:-4] if v.endswith('.avi') else v: i for i, v in enumerate(self.clips)}
        self.row.update({v: i for i, v in enumerate(self.clips)})
        self._a = {}

    def __getitem__(self, k):
        if k not in self._a:
            self._a[k] = np.load(os.path.join(self.dir, f'{k}.npy'), mmap_mode='r')
        return self._a[k]


def _cat(*a):
    return np.concatenate([np.asarray(x, np.float32) for x in a], -1)


def build(F, name, rows, ctx):
    """Sequence features [n, T, D] of configuration name for the given rows."""
    g = lambda k: np.asarray(F[k][rows], np.float32)
    C = lambda: g(C_MAIN)
    if name in COMPOSE:
        def part(c):
            if c == 'C':
                return C()
            if c == 'chat':
                return (g('maghist') * ctx['c_of_mag'][None, None, None]).sum(-1)
            if c == 'cshuf':
                return np.asarray(F[C_MAIN][ctx['perm'][rows]], np.float32)
            return g(c)
        return _cat(*[part(c) for c in COMPOSE[name]])
    if name in X14:
        d, part = name.split('_', 1)
        x = g('sdmd_3x3')
        x = x.reshape(x.shape[0], x.shape[1], 9, 11)[..., SDMD_PARTS[part]].reshape(x.shape[0], x.shape[1], -1)
        return _cat(x, C()) if d == 'tsfA' else x
    if name == 'sdmd':
        return g('sdmd_3x3')
    if name in ('hoof_g', 'hoof', 'mbh_g', 'mbh', 'tsf', 'tsffull', 'smed', 'sgau'):
        return g(name)
    if name == 'tsfA':
        return _cat(g('sdmd_3x3'), C())
    if name == 'hoofA':
        return _cat(g('hoof'), C())
    if name == 'mbhA':
        return _cat(g('mbh'), C())
    if name == 'fbA':
        return _cat(g('sdmd_3x3'), g('cfb'))
    if name == 'tsfA_fb':
        return _cat(g('sdmd_3x3'), C(), g('cfb'))
    if name == 'sdmd_chat':
        mh = g('maghist')                                      # [n, T, 9, nb]
        return _cat(g('sdmd_3x3'), (mh * ctx['c_of_mag'][None, None, None]).sum(-1))
    if name == 'sdmd_cshuf':
        return _cat(g('sdmd_3x3'), np.asarray(F[C_MAIN][ctx['perm'][rows]], np.float32))
    if name.startswith('tsfA_k'):
        k, s = name[6:].split('_s')
        return _cat(g('sdmd_3x3'), g(f'c_k{k}_s{s}'))
    if name == 'tsfA_ad':
        return _cat(g('sdmd_3x3'), g('c_ad'))
    if name in ('sdmd_mean', 'tsfA_mean'):
        return build(F, name[:-5], rows, ctx)
    d, gr = name.split('_')
    if gr == 'pyr':
        sd = _cat(g('sdmd_1x1'), g('sdmd_2x2'), g('sdmd_3x3'))
        return sd if d == 'sdmd' else _cat(sd, g('c_g1x1'), g('c_g2x2'), C())
    return g(f'sdmd_{gr}') if d == 'sdmd' else _cat(g(f'sdmd_{gr}'), g(f'c_g{gr}'))


def pool(X, name):
    m = X.mean(1)
    return m if name.endswith('_mean') else np.concatenate([m, X.std(1)], 1)


# =============================================================================== classifiers
def svm(Xtr, ytr, Xte):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    s = StandardScaler().fit(Xtr)
    return SVC(C=K.CFG['SVM_C'], kernel='rbf', gamma='scale', cache_size=2000).fit(s.transform(Xtr), ytr).predict(s.transform(Xte))


def svm_tuned(Xtr, ytr, Xte, seed=0, n_sub=4000):
    """RBF-SVM with C and gamma chosen by 3-fold stratified CV on (a stratified subsample of) the training clips.
    Grid: C in {1, 10, 100} x gamma in {0.25, 1, 4} / D (gamma 'scale' after standardisation = 1 / D)."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    s = StandardScaler().fit(Xtr)
    A, B = s.transform(Xtr), s.transform(Xte)
    D = A.shape[1]
    if len(A) > n_sub:
        sub, _ = train_test_split(np.arange(len(A)), train_size=n_sub, stratify=ytr, random_state=seed)
    else:
        sub = np.arange(len(A))
    grid = [(c, f) for c in (1.0, 10.0, 100.0) for f in (0.25, 1.0, 4.0)]
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    score = {}
    for c, f in grid:
        acc = []
        for tr, va in skf.split(A[sub], ytr[sub]):
            m = SVC(C=c, kernel='rbf', gamma=f / D, cache_size=2000).fit(A[sub][tr], ytr[sub][tr])
            acc.append((m.predict(A[sub][va]) == ytr[sub][va]).mean())
        score[(c, f)] = float(np.mean(acc))
    best = max(grid, key=lambda k: (round(score[k], 4), k == (10.0, 1.0)))
    m = SVC(C=best[0], kernel='rbf', gamma=best[1] / D, cache_size=2000).fit(A, ytr)
    return m.predict(B), best, score[best], score[(10.0, 1.0)]


def logreg(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(Xtr)
    return LogisticRegression(C=K.CFG['LR_C'], max_iter=2000).fit(s.transform(Xtr), ytr).predict(s.transform(Xte))


def lr_proba(Xtr, ytr, Xs):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=K.CFG['LR_C'], max_iter=2000).fit(s.transform(Xtr), ytr)
    return [m.predict_proba(s.transform(X)) for X in Xs]


def late_fusion(Dtr, Htr, ytr, Dva, Hva, yva, Dte, Hte):
    """Two logistic regressions (deep, descriptor) trained on train; weight w of the log-probabilities chosen on val."""
    pdv, pdt = lr_proba(Dtr, ytr, [Dva, Dte])
    phv, pht = lr_proba(Htr, ytr, [Hva, Hte])
    L = lambda p: np.log(np.clip(p, 1e-8, 1))
    ws = np.round(np.linspace(0, 1, 11), 2)
    acc = [((w * L(pdv) + (1 - w) * L(phv)).argmax(1) == yva).mean() for w in ws]
    w = ws[int(np.argmax(acc))]
    return (w * L(pdt) + (1 - w) * L(pht)).argmax(1), float(w)


def bilstm(Xtr, ytr, Xva, yva, Xte, seed, n_cls):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    T = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    tr, va, te = T(Xtr), T(Xva), T(Xte)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(Xtr.shape[-1], 128, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_cls))

        def forward(self, x):
            o, _ = self.rnn(x)
            return self.head(o.mean(1))
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.tensor(ytr, device=dev)
    best, state, wait = -1, None, 0
    for ep in range(60):
        net.train()
        perm = torch.randperm(len(y), device=dev)
        for s in range(0, len(y), 64):
            i = perm[s:s + 64]
            loss = nn.functional.cross_entropy(net(tr[i]), y[i], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            acc = (net(va).argmax(1).cpu().numpy() == yva).mean()
        if acc > best:
            best, wait, state = acc, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 10:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return torch.softmax(net(te), 1).cpu().numpy()


# =============================================================================== units
def _split_rows(F, prot, s):
    cid = {c: i for i, c in enumerate(prot['classes'])}
    sp = prot['splits'][str(s)]
    out = {}
    for part in ('train', 'val', 'test'):
        items = [(v, c) for v, c in sp[part] if v in F.row]
        out[part] = (np.array([F.row[v] for v, _ in items], int), np.array([cid[c] for _, c in items], int),
                     [v for v, _ in items])
    return out


def _ctx(F, parts):
    """Training-only quantities: E[C | magnitude bin] and the permutation of C for the shuffled control."""
    tr = np.concatenate([parts['train'][0], parts['val'][0]])
    jh = np.asarray(F['jh'][np.sort(tr)], np.float64).sum(0)            # [nb, C_BINS]
    centres = (np.arange(K.CFG['C_BINS']) + 0.5) / K.CFG['C_BINS']
    c_of_mag = (jh * centres).sum(1) / np.maximum(jh.sum(1), 1)
    rng = np.random.default_rng(0)
    perm = np.arange(len(F.clips))
    for part in ('train', 'val', 'test'):
        r = parts[part][0]
        perm[r] = r[rng.permutation(len(r))]
    return dict(c_of_mag=c_of_mag.astype(np.float32), perm=perm)


def unit_configs(kind, s):
    if kind == 'x11':
        return X11
    if kind == 'x12':
        return X12
    if kind == 'x14':
        return X14
    if kind == 'x15':
        return X15
    if kind == 'svm':
        return X1 + X2 + X3 + (X4 if s == 1 else [])
    return X1 + X2


def run_unit(work, ds, bb, s, kind, prot):
    d = os.path.join(work, 'units', f'{ds}_{bb}_s{s}_{kind}')
    if K.done(d) or not K.claim(d):
        return K.done(d)
    try:
        F = Feats(work, ds, bb)
        parts = _split_rows(F, prot, s)
        ctx = _ctx(F, parts)
        if kind == 'x11':
            from .deep import Deep
            D = Deep(work, ds)
        n_cls = len(prot['classes'])
        rte, yte, cte = parts['test']
        K.save(os.path.join(d, 'test.npz'), dict(clips=np.array(cte), y=yte))
        trr = np.concatenate([parts['train'][0], parts['val'][0]])
        ytr = np.concatenate([parts['train'][1], parts['val'][1]])
        for name in unit_configs(kind, s):
            p = os.path.join(d, f'{name}.npz')
            if os.path.exists(p):
                continue
            t0 = time.time()
            if kind == 'x11' and name.startswith('late__'):
                h = name[6:]
                (r0, y0, c0), (r1, y1, c1) = parts['train'], parts['val']
                pred, w = late_fusion(D.get(c0), pool(build(F, h, r0, ctx), h), y0, D.get(c1), pool(build(F, h, r1, ctx), h), y1,
                                      D.get(cte), pool(build(F, h, rte, ctx), h))
                K.save(p, dict(pred=pred.astype(np.int16), w=np.float32(w)))
            elif kind == 'x11':
                ctr = parts['train'][2] + parts['val'][2]
                hand = name.split('__')[1:]
                Xtr = np.concatenate([D.get(ctr)] + [pool(build(F, h, trr, ctx), h) for h in hand], 1)
                Xte = np.concatenate([D.get(cte)] + [pool(build(F, h, rte, ctx), h) for h in hand], 1)
                K.save(p, dict(pred=logreg(Xtr, ytr, Xte).astype(np.int16)))
            elif kind == 'x15':
                Xtr, Xte = pool(build(F, name, trr, ctx), name), pool(build(F, name, rte, ctx), name)
                pred, best, cv, cv_default = svm_tuned(Xtr, ytr, Xte)
                K.save(p, dict(pred=pred.astype(np.int16), C=np.float32(best[0]), gamma_factor=np.float32(best[1]),
                               cv_acc=np.float32(cv), cv_acc_default=np.float32(cv_default)))
            elif kind in ('svm', 'lr', 'x12', 'x14'):
                Xtr, Xte = pool(build(F, name, trr, ctx), name), pool(build(F, name, rte, ctx), name)
                pred = (logreg if kind == 'lr' else svm)(Xtr, ytr, Xte)
                K.save(p, dict(pred=pred.astype(np.int16)))
            else:
                Xtr, Xva, Xte = (build(F, name, parts[q][0], ctx) for q in ('train', 'val', 'test'))
                pr = np.mean([bilstm(Xtr, parts['train'][1], Xva, parts['val'][1], Xte, sd, n_cls)
                              for sd in K.CFG['SEEDS']], 0)
                K.save(p, dict(pred=pr.argmax(1).astype(np.int16), prob=pr.astype(np.float16)))
            K.heartbeat(d)
            acc = (np.load(p)['pred'] == yte).mean() * 100
            K.log(f'  {ds} {bb} split {s} {kind} {name}: {acc:.2f} % ({time.time() - t0:.0f} s)')
        K.release(d)
        return True
    except BaseException:
        K.release(d, done=False)
        raise


def run_proto(work, ds, bb, prot):
    """X7: official split 1 vs clip-level random 70/30 (and, for UCF101, a group-disjoint random 70/30)."""
    import re
    d = os.path.join(work, 'units', f'{ds}_{bb}_proto')
    if K.done(d) or not K.claim(d):
        return K.done(d)
    try:
        F = Feats(work, ds, bb)
        parts = _split_rows(F, prot, 1)
        rows = np.concatenate([parts[q][0] for q in ('train', 'val', 'test')])
        ys = np.concatenate([parts[q][1] for q in ('train', 'val', 'test')])
        clips = sum((parts[q][2] for q in ('train', 'val', 'test')), [])
        ctx = _ctx(F, parts)
        rng = np.random.default_rng(0)
        schemes = {}
        te = np.zeros(len(rows), bool)
        for c in np.unique(ys):
            i = np.where(ys == c)[0]
            te[rng.choice(i, int(round(0.3 * len(i))), replace=False)] = True
        schemes['clip_random'] = te
        if ds == 'ucf101':
            grp = np.array([int(re.search(r'_g(\d\d)_', v).group(1)) for v in clips])
            gs = rng.permutation(np.unique(grp))
            schemes['group_random'] = np.isin(grp, gs[:int(round(0.3 * len(gs)))])
        res = {}
        for sch, te in schemes.items():
            for name in ('sdmd', 'tsfA'):
                X = pool(build(F, name, rows, ctx), name)
                pred = svm(X[~te], ys[~te], X[te])
                res[f'{sch}__{name}'] = float((pred == ys[te]).mean() * 100)
                K.log(f'  {ds} {bb} protocol {sch} {name}: {res[f"{sch}__{name}"]:.2f} %')
                K.heartbeat(d)
        K.save_json(os.path.join(d, 'protocol.json'), res)
        K.release(d)
        return True
    except BaseException:
        K.release(d, done=False)
        raise


def analyse(work, datasets, backbones, prots, kinds=CLFS, reverse=False):
    units = [(ds, bb, s, kind) for kind in kinds for ds in datasets for bb in backbones for s in K.SPLITS]
    if reverse:
        units = units[::-1]
    pending = []
    for ds, bb, s, kind in units:
        if not os.path.exists(os.path.join(work, 'cache', ds, bb, 'index.json')):
            K.log(f'[skip] {ds} {bb}: no cache yet (run check)'); continue
        if kind == 'x11' and not os.path.exists(os.path.join(work, 'cache', ds, 'deep_r2p1d', 'index.json')):
            K.log(f'[skip] {ds} x11: no deep cache yet (run LANGKAH = "deep")'); continue
        if not run_unit(work, ds, bb, s, kind, prots[ds]):
            pending.append(f'{ds}_{bb}_s{s}_{kind}')
    for ds in datasets:
        for bb in backbones:
            if os.path.exists(os.path.join(work, 'cache', ds, bb, 'index.json')):
                if not run_proto(work, ds, bb, prots[ds]):
                    pending.append(f'{ds}_{bb}_proto')
    if pending:
        K.log(f'units in progress in other sessions: {pending}; run analyse again later (then summary runs)')
        return None
    return summarise(work, datasets, backbones, prots, ('svm', 'lr', 'lstm', 'x11'))


# =============================================================================== statistics
def mcnemar(a_ok, b_ok):
    from scipy.stats import binomtest
    b = int(np.sum(a_ok & ~b_ok)); c = int(np.sum(~a_ok & b_ok))
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def boot(a_ok, b_ok, n=None, seed=0, groups=None):
    """Paired bootstrap of the accuracy difference (points). groups: cluster id of every test clip (source video);
    when given, whole clusters are resampled, so clips of one source video and repeated test clips stay together."""
    rng = np.random.default_rng(seed)
    a, b = a_ok.astype(float), b_ok.astype(float)
    if groups is not None:
        _, inv = np.unique(np.asarray(groups), return_inverse=True)
        sa, sb, sn = np.bincount(inv, a), np.bincount(inv, b), np.bincount(inv).astype(float)
        G = len(sn)
        d = []
        for _ in range(n or K.CFG['BOOT']):
            k = rng.integers(0, G, G)
            d.append((sa[k].sum() - sb[k].sum()) / sn[k].sum())
        d = np.array(d)
        return 100 * (a.mean() - b.mean()), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)
    N = len(a)
    d = np.array([a[i].mean() - b[i].mean() for i in (rng.integers(0, N, N) for _ in range(n or K.CFG['BOOT']))])
    return 100 * (a.mean() - b.mean()), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)


COMPARISONS = ([(c, 'sdmd', 'X1') for c in X1 if c != 'sdmd'] + [('tsfA', 'tsf', 'X1'), ('tsfA', 'tsffull', 'X1')]
               + [('hoofA', 'hoof', 'X2'), ('mbhA', 'mbh', 'X2')]
               + [(c, 'sdmd', 'X3') for c in X3] + [('tsfA', c, 'X3') for c in ('sdmd_chat', 'sdmd_cshuf', 'fbA')]
               + [('tsfA_fb', 'tsfA', 'X3')]
               + [('sgauA', 'sgau', 'X12'), ('sgauA_fb', 'sgau', 'X12'), ('sgauA', 'tsfA', 'X12'),
                  ('hoofA_fb', 'hoof', 'X12'), ('mbhA_fb', 'mbh', 'X12'), ('hoofA', 'hoof_chat', 'X12'),
                  ('mbhA', 'mbh_chat', 'X12'), ('mbhA', 'mbh_cshuf', 'X12'), ('mbh_sdmd', 'mbh', 'X12'),
                  ('mbh_sdmdA', 'mbh_sdmd', 'X12'), ('mbh_sdmdA_fb', 'mbh_sdmd', 'X12')]
               + [(c, 'deep', 'X11') for c in X11 if c != 'deep']
               + [('deep__tsfA', 'deep__sdmd', 'X11'), ('deep__tsfA', 'deep__sdmd_cshuf', 'X11'),
                  ('deep__tsfA_fb', 'deep__sdmd', 'X11'), ('deep__mbhA', 'deep__mbh', 'X11'),
                  ('late__tsfA', 'late__sdmd', 'X11'), ('late__tsfA', 'late__sdmd_cshuf', 'X11'),
                  ('late__tsfA_fb', 'late__sdmd', 'X11'), ('late__mbhA', 'late__mbh', 'X11')])


def _load_unit(work, ds, bb, s, kind):
    d = os.path.join(work, 'units', f'{ds}_{bb}_s{s}_{kind}')
    if not K.done(d):
        return None
    t = np.load(os.path.join(d, 'test.npz'))
    dirs = [d]
    if kind == 'svm':                                         # X12 (SVM) predictions live beside the svm unit
        d12 = os.path.join(work, 'units', f'{ds}_{bb}_s{s}_x12')
        if K.done(d12) and np.array_equal(np.load(os.path.join(d12, 'test.npz'))['y'], t['y']):
            dirs.append(d12)
    preds = {os.path.basename(p)[:-4]: np.load(p)['pred'] for dd in dirs for p in glob.glob(os.path.join(dd, '*.npz'))
             if not p.endswith('test.npz')}
    return dict(clips=list(t['clips']), y=t['y'], pred=preds)


def summarise(work, datasets, backbones, prots, kinds=CLFS):
    import pandas as pd
    R, Cmp = [], []
    U = {}
    for ds in datasets:
        for bb in backbones:
            for kind in kinds:
                for s in K.SPLITS:
                    u = _load_unit(work, ds, bb, s, kind)
                    if u is None:
                        continue
                    U[(ds, bb, kind, s)] = u
                    nc = len(prots[ds]['classes'])
                    for name, p in u['pred'].items():
                        R.append(dict(dataset=ds, backbone=bb, classifier=kind, split=s, config=name,
                                      acc=float((p == u['y']).mean() * 100), macro_f1=_mf1(u['y'], p, nc), n_test=len(p)))
                    fam = {}
                    for a, b, f in COMPARISONS:
                        if a in u['pred'] and b in u['pred']:
                            pv = mcnemar(u['pred'][a] == u['y'], u['pred'][b] == u['y'])
                            fam.setdefault(f, []).append((a, b, pv))
                    for f, lst in fam.items():
                        adj = holm([x[2] for x in lst])
                        for (a, b, pv), pa in zip(lst, adj):
                            Cmp.append(dict(dataset=ds, backbone=bb, classifier=kind, split=s, family=f, a=a, b=b,
                                            p_mcnemar=pv, p_holm=pa))
    R = pd.DataFrame(R)
    out = os.path.join(work, 'results')
    os.makedirs(out, exist_ok=True)
    R.to_csv(os.path.join(out, 'results.csv'), index=False)
    pd.DataFrame(Cmp).to_csv(os.path.join(out, 'mcnemar.csv'), index=False)
    # pooled bootstrap over the 3 splits
    B = []
    for ds in datasets:
        for bb in backbones:
            for kind in kinds:
                us = [U.get((ds, bb, kind, s)) for s in K.SPLITS]
                us = [u for u in us if u]
                if not us:
                    continue
                for a, b, f in COMPARISONS:
                    if all(a in u['pred'] and b in u['pred'] for u in us):
                        ao = np.concatenate([u['pred'][a] == u['y'] for u in us])
                        bo = np.concatenate([u['pred'][b] == u['y'] for u in us])
                        gr = np.concatenate([[K.source_id(ds, c) for c in u['clips']] for u in us])
                        d, lo, hi = boot(ao, bo, groups=gr)
                        B.append(dict(dataset=ds, backbone=bb, classifier=kind, family=f, a=a, b=b, diff=d, ci_low=lo,
                                      ci_high=hi, n=len(ao), splits=len(us)))
    B = pd.DataFrame(B)
    B.to_csv(os.path.join(out, 'bootstrap.csv'), index=False)
    tert = _tertiles(work, datasets, backbones, U)
    pc = _perclass(work, datasets, backbones, U, prots)
    proto = _protocol(work, datasets, backbones, R)
    rep = _report(R, B, tert, proto, datasets, backbones)
    open(os.path.join(work, 'report.md'), 'w').write(rep)
    K.log(f'summary: {out}/results.csv, bootstrap.csv, mcnemar.csv, tertiles.csv, perclass.csv, protocol.csv; {work}/report.md')
    return rep


def _mf1(y, p, n):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        if tp + fn == 0:
            continue
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) * 100


def _tertiles(work, datasets, backbones, U):
    """X5a: TSF-A - SDMD (SVM) per tertile of camera motion and of flow inconsistency, test clips of 3 splits pooled."""
    import pandas as pd
    rows = []
    for ds in datasets:
        for bb in backbones:
            us = [(s, U.get((ds, bb, 'svm', s))) for s in K.SPLITS]
            us = [(s, u) for s, u in us if u and 'tsfA' in u['pred'] and 'sdmd' in u['pred']]
            if not us:
                continue
            F = Feats(work, ds, bb)
            cam, inc, a, b, g = [], [], [], [], []
            for s, u in us:
                g += [K.source_id(ds, c) for c in u['clips']]
                r = np.array([F.row[v] for v in u['clips']])
                gl = np.asarray(F['glob'][r], np.float32)              # [n, T, 4]
                cam.append(np.sqrt(gl[..., 0] ** 2 + gl[..., 1] ** 2).mean(1))
                inc.append(1 - gl[..., 3].mean(1))
                a.append(u['pred']['tsfA'] == u['y']); b.append(u['pred']['sdmd'] == u['y'])
            cam, inc, a, b = (np.concatenate(x) for x in (cam, inc, a, b))
            g = np.asarray(g)
            for idx_name, x in (('camera_motion', cam), ('flow_inconsistency', inc)):
                q = np.quantile(x, [1 / 3, 2 / 3])
                t = np.digitize(x, q)
                for k, lab in enumerate(('low', 'mid', 'high')):
                    m = t == k
                    d, lo, hi = boot(a[m], b[m], groups=g[m])
                    rows.append(dict(dataset=ds, backbone=bb, index=idx_name, tertile=lab, n=int(m.sum()),
                                     range_low=float(x[m].min()), range_high=float(x[m].max()),
                                     acc_sdmd=float(b[m].mean() * 100), acc_tsfA=float(a[m].mean() * 100),
                                     diff=d, ci_low=lo, ci_high=hi))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(work, 'results', 'tertiles.csv'), index=False)
    return T


def _perclass(work, datasets, backbones, U, prots):
    import pandas as pd
    rows = []
    for ds in datasets:
        cls = prots[ds]['classes']
        for bb in backbones:
            us = [U.get((ds, bb, 'svm', s)) for s in K.SPLITS]
            us = [u for u in us if u and 'tsfA' in u['pred']]
            if not us:
                continue
            y = np.concatenate([u['y'] for u in us])
            a = np.concatenate([u['pred']['tsfA'] for u in us]); b = np.concatenate([u['pred']['sdmd'] for u in us])
            for c in range(len(cls)):
                m = y == c
                if m.any():
                    rows.append(dict(dataset=ds, backbone=bb, cls=cls[c], n=int(m.sum()), acc_sdmd=float((b[m] == c).mean() * 100),
                                     acc_tsfA=float((a[m] == c).mean() * 100)))
    P = pd.DataFrame(rows)
    if len(P):
        P['diff'] = P.acc_tsfA - P.acc_sdmd
    P.to_csv(os.path.join(work, 'results', 'perclass.csv'), index=False)
    return P


def _protocol(work, datasets, backbones, R):
    import pandas as pd
    rows = []
    for ds in datasets:
        for bb in backbones:
            p = os.path.join(work, 'units', f'{ds}_{bb}_proto', 'protocol.json')
            if not os.path.exists(p):
                continue
            res = json.load(open(p))
            for name in ('sdmd', 'tsfA'):
                off = R[(R.dataset == ds) & (R.backbone == bb) & (R.classifier == 'svm') & (R.split == 1) & (R.config == name)]
                if len(off):
                    rows.append(dict(dataset=ds, backbone=bb, config=name, scheme='official_split1', acc=float(off.acc.iloc[0])))
                for k, v in res.items():
                    sch, n = k.split('__')
                    if n == name:
                        rows.append(dict(dataset=ds, backbone=bb, config=name, scheme=sch, acc=v))
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(work, 'results', 'protocol.csv'), index=False)
    return P


def _report(R, B, T, P, datasets, backbones):
    rep = ['# TSF-A paper: results on UCF101 and HMDB51 (official splits 1-3)\n']
    if R.empty:
        return '\n'.join(rep + ['No results yet.'])
    S = R.groupby(['dataset', 'backbone', 'classifier', 'config']).acc.agg(['mean', 'std', 'count']).reset_index()
    for clf in ('svm', 'lr', 'lstm'):
        s = S[(S.classifier == clf) & S.config.isin(X1 + X2)]
        if s.empty:
            continue
        rep += [f'\n## Accuracy (%), {clf.upper()}, mean ± sd over splits\n',
                '| Config | ' + ' | '.join(f'{d} {b}' for d in datasets for b in backbones) + ' |',
                '|---|' + '---|' * (len(datasets) * len(backbones))]
        for c in X1 + X2:
            cells = []
            for d in datasets:
                for b in backbones:
                    r = s[(s.dataset == d) & (s.backbone == b) & (s.config == c)]
                    cells.append(f'{r["mean"].iloc[0]:.2f} ± {0 if np.isnan(r["std"].iloc[0]) else r["std"].iloc[0]:.2f}' if len(r) else '-')
            rep.append(f'| {LABEL.get(c, c)} | ' + ' | '.join(cells) + ' |')
    for title, clf, cfgs in (('X12 combinations, SVM', 'svm', X12 + ['sgau', 'hoof', 'mbh', 'tsfA']),
                             ('X11 deep features (R(2+1)D-18, Kinetics-400), logistic regression', 'x11', X11)):
        s = S[(S.classifier == clf) & S.config.isin(cfgs)]
        if s.empty or (clf == 'svm' and not s.config.isin(X12).any()):
            continue
        rep += [f'\n## Accuracy (%), {title}, mean ± sd over splits\n',
                '| Config | ' + ' | '.join(f'{d} {b}' for d in datasets for b in backbones) + ' |',
                '|---|' + '---|' * (len(datasets) * len(backbones))]
        for c in cfgs:
            cells = []
            for d in datasets:
                for b in backbones:
                    r = s[(s.dataset == d) & (s.backbone == b) & (s.config == c)]
                    cells.append(f'{r["mean"].iloc[0]:.2f} ± {0 if np.isnan(r["std"].iloc[0]) else r["std"].iloc[0]:.2f}' if len(r) else '-')
            rep.append(f'| {LABEL.get(c, c)} | ' + ' | '.join(cells) + ' |')
    if len(B) and (B.classifier == 'x11').any():
        rep += ['\n## Paired bootstrap, 3 splits pooled (A - B, points, 95 % CI), X11 (logistic regression)\n',
                '| A | B | ' + ' | '.join(f'{d} {b}' for d in datasets for b in backbones) + ' |',
                '|---|---|' + '---|' * (len(datasets) * len(backbones))]
        for (a_, b_), g in B[B.classifier == 'x11'].groupby(['a', 'b'], sort=False):
            cells = []
            for d in datasets:
                for b in backbones:
                    r = g[(g.dataset == d) & (g.backbone == b)]
                    cells.append(f'{r["diff"].iloc[0]:+.2f} [{r.ci_low.iloc[0]:+.2f}, {r.ci_high.iloc[0]:+.2f}]' if len(r) else '-')
            rep.append(f'| {LABEL.get(a_, a_)} | {LABEL.get(b_, b_)} | ' + ' | '.join(cells) + ' |')
    if len(B):
        rep += ['\n## Paired bootstrap, 3 splits pooled (A - B, points, 95 % CI), SVM\n',
                '| Family | A | B | ' + ' | '.join(f'{d} {b}' for d in datasets for b in backbones) + ' |',
                '|---|---|---|' + '---|' * (len(datasets) * len(backbones))]
        bs = B[B.classifier == 'svm']
        for (f, a, b_), g in bs.groupby(['family', 'a', 'b'], sort=False):
            cells = []
            for d in datasets:
                for b in backbones:
                    r = g[(g.dataset == d) & (g.backbone == b)]
                    cells.append(f'{r["diff"].iloc[0]:+.2f} [{r.ci_low.iloc[0]:+.2f}, {r.ci_high.iloc[0]:+.2f}]' if len(r) else '-')
            rep.append(f'| {f} | {LABEL.get(a, a)} | {LABEL.get(b_, b_)} | ' + ' | '.join(cells) + ' |')
        rep.append('\n## Decisions (rule: SVM, mean difference >= 1 point and CI > 0 in BOTH datasets, at least one backbone)\n')
        for a in ('tsfA', 'tsf', 'tsffull', 'hoofA', 'mbhA'):
            base = 'sdmd' if a in ('tsfA', 'tsf', 'tsffull') else a[:-1]
            ok_bb = []
            for b in backbones:
                g = bs[(bs.a == a) & (bs.b == base) & (bs.backbone == b)]
                if len(g) == len(datasets) and ((g['diff'] >= K.CFG['GATE']) & (g.ci_low > 0)).all():
                    ok_bb.append(b)
            rep.append(f'- {LABEL.get(a, a)} vs {LABEL.get(base, base)}: ' + (f'**SUPPORTED** ({", ".join(ok_bb)})' if ok_bb else '**not supported**'))
        bx = B[B.classifier == 'x11']
        for a_, b_ in (('deep__tsfA', 'deep__sdmd'), ('deep__tsfA', 'deep'), ('deep__mbhA', 'deep__mbh'),
                       ('late__tsfA', 'late__sdmd'), ('late__tsfA', 'deep'), ('late__mbhA', 'late__mbh')):
            g = bx[(bx.a == a_) & (bx.b == b_)]
            if len(g):
                ok_bb = [b for b in backbones if len(g[g.backbone == b]) == len(datasets) and (g[g.backbone == b].ci_low > 0).all()]
                rep.append(f'- X11 {LABEL[a_]} vs {LABEL.get(b_, b_)} (CI > 0 in both datasets): '
                           + (f'**yes** ({", ".join(ok_bb)})' if ok_bb else '**no**') + '; '
                           + ', '.join(f'{r.dataset} {r.backbone} {r["diff"]:+.2f}' for _, r in g.iterrows()))
        g = bs[(bs.a == 'tsfA') & (bs.b == 'sdmd_chat')]
        if len(g):
            rep.append('- C carries information beyond magnitude (TSF-A > SDMD + E[C|mag], CI > 0): '
                       + ', '.join(f'{r.dataset} {r.backbone} {r["diff"]:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]' for _, r in g.iterrows()))
    if len(T):
        rep += ['\n## TSF-A - SDMD by tertile (SVM, 3 splits pooled)\n', '| Dataset | Backbone | Index | Tertile | n | Diff [CI] |',
                '|---|---|---|---|---|---|']
        for r in T.itertuples():
            rep.append(f'| {r.dataset} | {r.backbone} | {r.index} | {r.tertile} | {r.n} | {r.diff:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] |')
    if len(P):
        rep += ['\n## Protocol (split 1, SVM)\n', '| Dataset | Backbone | Config | Scheme | Acc |', '|---|---|---|---|---|']
        for r in P.itertuples():
            rep.append(f'| {r.dataset} | {r.backbone} | {r.config} | {r.scheme} | {r.acc:.2f} |')
    return '\n'.join(rep) + '\n'
