"""
X13: is the temporal-stability confidence C a measure of flow reliability? Validation against ground-truth flow
(MPI Sintel training set, clean and final passes, 23 sequences, 1041 frames).

Setting identical to the descriptors of the paper: frames resized to 240 x 320, Farneback (CPU) and RAFT-large
(GPU), C with J = {-2, -1, 1, 2} and sigma_f = 0.5 px, C_fb from the backward flow. The ground-truth flow is
resized by area averaging and scaled to the same resolution.

Per frame (every frame t with flows t-2 .. t+2) we keep, on a regular sub-grid of pixels (every 4th row and column):
    C, C_k1, C_fb, |F| (estimated magnitude), EPE = |F - F_gt|, |F_gt|, occlusion, invalid
and the 3 x 3 cell means of C, C_fb, |F| and EPE (the quantities the descriptor sees).

Analyses (results/sintel_*.csv, report section):
    pixel AUROC of C (and C_fb, C x C_fb, -|F|) for "bad" pixels (EPE > 1 px) and for occluded pixels
    magnitude-stratified AUROC (10 deciles of |F|, weighted mean): does C rank errors among pixels of equal magnitude?
    sequence-grouped logistic model: log|F|  vs  log|F| + C  vs  log|F| + C + C_fb  (AUROC, leave-sequences-out),
        with a bootstrap over sequences for the gain of adding C
    sparsification curves (mean EPE of the most confident pixels) and AUSE against the oracle
    cell level: Spearman and partial Spearman (controlling the mean magnitude) between cell-mean C and cell-mean EPE
Decision rule fixed before the run: C is a reliability measure if, on the final pass and for both estimators,
    (i) AUROC(C, EPE > 1 px) >= 0.70 and (ii) adding C to log|F| raises the grouped AUROC by >= 0.02 with CI > 0.
"""
import glob, json, os, time, zipfile

import numpy as np

from . import common as K
from . import motion as M

URL = 'http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip'
ZIP = 'MPI-Sintel-complete.zip'
MIN_ZIP = 5e9
PASSES = ('clean', 'final')
MIN_FLO = 1000             # flow files of the complete training set: 1041
STEP = 4                      # pixel sub-grid
BAD = 1.0                     # px at 240 x 320 (about 3 px at the native 436 x 1024)


# =============================================================================== data
def _read_flo(p):
    with open(p, 'rb') as f:
        if np.fromfile(f, np.float32, 1)[0] != 202021.25:
            raise ValueError(f'{p}: not a .flo file')
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, 2 * w * h).reshape(h, w, 2)


def fetch(work, roots=()):
    """Training part of MPI Sintel on the local disk; returns its folder (with clean/, final/, flow/, occlusions/)."""
    local = '/content/sintel' if os.path.isdir('/content') else os.path.join(work, 'sintel_local')
    tr = os.path.join(local, 'training')
    if os.path.isdir(os.path.join(tr, 'flow')) and len(glob.glob(os.path.join(tr, 'flow', '*', '*.flo'))) >= MIN_FLO:
        return tr
    for r in list(roots) + [os.path.join(work, 'downloads', 'sintel')]:
        for p in glob.glob(os.path.join(r, '**', 'training', 'flow'), recursive=True):
            if len(glob.glob(os.path.join(p, '*', '*.flo'))) >= MIN_FLO:
                K.log(f'Sintel found in {os.path.dirname(p)}')
                return os.path.dirname(p)
    z = None
    for r in list(roots) + [os.path.join(work, 'downloads', 'sintel')]:
        for p in glob.glob(os.path.join(r, '**', ZIP), recursive=True):
            if os.path.getsize(p) > MIN_ZIP:
                z = p
    if z is None:
        dst = os.path.join(work, 'downloads', 'sintel', ZIP)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) <= MIN_ZIP:
            os.remove(dst)
        tmp = '/content/' + ZIP if os.path.isdir('/content') else dst + '.part'
        K.log(f'downloading MPI Sintel (5.3 GB) from {URL}')
        K._sh(f'wget -q -c -O "{tmp}" "{URL}"')
        if os.path.getsize(tmp) <= MIN_ZIP:
            raise SystemExit('Unduhan MPI Sintel gagal (file terlalu kecil). Unduh MPI-Sintel-complete.zip dari '
                             'http://sintel.is.tue.mpg.de/downloads lalu taruh di ' + os.path.dirname(dst))
        if tmp != dst:
            K._sh(f'cp "{tmp}" "{dst}"')          # keep a copy on Drive for later sessions
        z = tmp
    K.log(f'unpacking {z}')
    os.makedirs(local, exist_ok=True)
    with zipfile.ZipFile(z) as f:
        names = [n for n in f.namelist() if n.startswith('training/') and
                 any(n.startswith(f'training/{d}/') for d in ('clean', 'final', 'flow', 'occlusions', 'invalid'))]
        f.extractall(local, names)
    return tr


def _frames(tr, pss, seq):
    import cv2
    ps = sorted(glob.glob(os.path.join(tr, pss, seq, 'frame_*.png')))
    return [cv2.resize(cv2.imread(p), (K.CFG['W'], K.CFG['H']), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy() for p in ps]


def _gt(tr, seq, t):
    """Ground truth of the pair (t, t+1), frames numbered from 1: flow [2, H, W] at 240 x 320, occlusion, invalid."""
    import cv2
    f = _read_flo(os.path.join(tr, 'flow', seq, f'frame_{t:04d}.flo'))
    h, w = f.shape[:2]
    g = cv2.resize(f, (K.CFG['W'], K.CFG['H']), interpolation=cv2.INTER_AREA)
    g[..., 0] *= K.CFG['W'] / w
    g[..., 1] *= K.CFG['H'] / h

    def mask(d):
        p = os.path.join(tr, d, seq, f'frame_{t:04d}.png')
        if not os.path.exists(p):
            return np.zeros((K.CFG['H'], K.CFG['W']), bool)
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        return cv2.resize(m, (K.CFG['W'], K.CFG['H']), interpolation=cv2.INTER_AREA) > 0.5
    return g.transpose(2, 0, 1), mask('occlusions'), mask('invalid')


# =============================================================================== per sequence
def run_seq(tr, bbname, bb, pss, seq, out):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    fr = _frames(tr, pss, seq)
    n = len(fr)
    fw = bb(fr[:-1], fr[1:])                       # flow t -> t+1, index t-1 (frames from 1)
    bw = bb(fr[1:], fr[:-1])                       # flow t+1 -> t
    Fw = torch.from_numpy(fw).to(dev)
    Bw = torch.from_numpy(bw).to(dev)
    cells, R = M.grids(K.CFG['H'], K.CFG['W'])['3x3']
    cells = torch.from_numpy(cells).to(dev)
    sub = (slice(None), slice(STEP // 2, None, STEP), slice(STEP // 2, None, STEP))
    rows, cellrows = [], []
    for i in range(2, len(fw) - 2):                # flow index i = pair (i+1, i+2) in frame numbers
        Fc = Fw[i:i + 1]
        neigh = {j: Fw[i + j:i + j + 1] for j in (-2, -1, 1, 2)}
        C2 = M.confidence(Fc, M.warp_neighbours(Fc, neigh, (-2, -1, 1, 2)))
        C1 = M.confidence(Fc, M.warp_neighbours(Fc, neigh, (-1, 1)))
        Cfb = M.fb_confidence(Fc, Bw[i:i + 1])
        g, occ, inv = _gt(tr, seq, i + 1)
        G = torch.from_numpy(g).to(dev)[None]
        epe = (Fc - G).norm(dim=1)
        mag = Fc.norm(dim=1)
        gmag = G.norm(dim=1)
        cm = lambda x: M.cell_mean(x, cells, R)[0].cpu().numpy()
        cellrows.append(np.stack([cm(C2), cm(Cfb), cm(mag), cm(epe), cm(gmag)], 1))       # [9, 5]
        pick = lambda x: x[sub].reshape(-1).float().cpu().numpy()
        rows.append(np.stack([pick(C2), pick(C1), pick(Cfb), pick(mag), pick(epe), pick(gmag),
                              occ[STEP // 2::STEP, STEP // 2::STEP].reshape(-1).astype(np.float32),
                              inv[STEP // 2::STEP, STEP // 2::STEP].reshape(-1).astype(np.float32),
                              np.full(pick(C2).shape, i + 1, np.float32)], 1))
    K.save(out, dict(px=np.concatenate(rows).astype(np.float32), cell=np.stack(cellrows).astype(np.float32),
                     n_frames=np.int32(n)))


COLS = ['C', 'C_k1', 'C_fb', 'mag', 'epe', 'gmag', 'occ', 'inv', 'frame']


def run(work, roots=(), backbones=('farneback', 'raft')):
    """Resumable per (backbone, pass, sequence); one unit lock for the whole experiment."""
    d = os.path.join(work, 'sintel', 'unit')
    if K.done(d):
        return True
    if not K.claim(d):
        K.log('X13 Sintel is being computed by another session')
        return False
    try:
        tr = fetch(work, roots)
        seqs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(tr, 'flow', '*')))
        K.log(f'Sintel: {len(seqs)} sequences')
        for b in backbones:
            bb = K.make_backbone(b)
            for pss in PASSES:
                for seq in seqs:
                    out = os.path.join(work, 'sintel', b, pss, f'{seq}.npz')
                    if os.path.exists(out):
                        continue
                    t0 = time.time()
                    run_seq(tr, b, bb, pss, seq, out)
                    K.heartbeat(d)
                    K.log(f'  sintel {b} {pss} {seq}: {time.time() - t0:.0f} s')
        K.release(d)
        return True
    except BaseException:
        K.release(d, done=False)
        raise


# =============================================================================== analysis
def _auc(score, y):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    return float(roc_auc_score(y, score))


def _strat_auc(score, y, mag, nb=10):
    q = np.quantile(mag, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, mag, side='right') - 1, 0, nb - 1)
    aucs, w = [], []
    for k in range(nb):
        m = b == k
        a = _auc(score[m], y[m])
        if not np.isnan(a):
            aucs.append(a); w.append(m.sum())
    return float(np.average(aucs, weights=w)) if aucs else np.nan


def _sparsification(score, epe, fr=np.linspace(0, 0.9, 19)):
    o = np.argsort(-score)                 # most confident first
    e = epe[o]
    cs = np.cumsum(e)
    n = len(e)
    return np.array([cs[int(round(n * (1 - f))) - 1] / int(round(n * (1 - f))) for f in fr])


def _partial_spearman(x, y, z):
    from scipy.stats import rankdata, pearsonr
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(pearsonr(res(rx), res(ry))[0])


def _load(work, b, pss):
    px, cell, grp = [], [], []
    for p in sorted(glob.glob(os.path.join(work, 'sintel', b, pss, '*.npz'))):
        z = np.load(p)
        px.append(z['px']); cell.append(z['cell'].reshape(-1, 5))
        grp += [os.path.basename(p)[:-4]] * len(z['px'])
    if not px:
        return None
    return np.concatenate(px), np.concatenate(cell), np.array(grp)


def analyse(work, backbones=('farneback', 'raft')):
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rows, curves, cells = [], [], []
    for b in backbones:
        for pss in PASSES:
            L = _load(work, b, pss)
            if L is None:
                continue
            P, Ce, G = L
            v = P[:, COLS.index('inv')] < 0.5
            P, G = P[v], G[v]
            c, c1, cfb, mag, epe, occ = (P[:, COLS.index(k)] for k in ('C', 'C_k1', 'C_fb', 'mag', 'epe', 'occ'))
            bad = epe > BAD
            scores = {'C': c, 'C (k=1)': c1, 'C_fb': cfb, 'C x C_fb': c * cfb, '-|F| (magnitude only)': -mag}
            for name, s in scores.items():
                rows.append(dict(backbone=b, pass_=pss, score=name, pixels=len(s), bad_rate=float(bad.mean()),
                                 auroc_bad=_auc(s, ~bad), auroc_bad_strat=_strat_auc(s, ~bad, mag),
                                 auroc_occ=_auc(s, occ < 0.5), spearman_epe=float(spearmanr(s, epe)[0]),
                                 mean_epe=float(epe.mean())))
            fr = np.linspace(0, 0.9, 19)
            orc = _sparsification(-epe, epe, fr)
            for name in ('C', 'C_fb', 'C x C_fb', '-|F| (magnitude only)'):
                sp = _sparsification(scores[name], epe, fr)
                for f, a, o in zip(fr, sp, orc):
                    curves.append(dict(backbone=b, pass_=pss, score=name, removed=f, mean_epe=a, oracle=o))
            # sequence-grouped logistic models: does C add to the magnitude?
            seqs = np.unique(G)
            rng = np.random.default_rng(0)
            nf = max(2, min(5, len(seqs)))
            fold = {s: i % nf for i, s in enumerate(rng.permutation(seqs))}
            fi = np.array([fold[s] for s in G])
            lm = np.log(mag + 0.05)
            feats = {'log|F|': [lm], 'log|F| + C': [lm, c], 'log|F| + C + C_fb': [lm, c, cfb], 'log|F| + C_fb': [lm, cfb]}
            prob = {}
            for name, cols in feats.items():
                X = np.stack(cols + [lm ** 2], 1)
                pr = np.zeros(len(X))
                for k in range(nf):
                    tr_, te_ = fi != k, fi == k
                    sub = np.where(tr_)[0]
                    if not te_.any() or len(sub) == 0:
                        continue
                    sub = rng.choice(sub, min(len(sub), 400000), replace=False)
                    if bad[sub].all() or not bad[sub].any():
                        pr[te_] = bad[sub].mean(); continue
                    m = LogisticRegression(max_iter=1000).fit(X[sub], bad[sub])
                    pr[te_] = m.predict_proba(X[te_])[:, 1]
                prob[name] = pr
                rows.append(dict(backbone=b, pass_=pss, score=f'grouped logistic: {name}', pixels=len(X),
                                 bad_rate=float(bad.mean()), auroc_bad=_auc(pr, bad)))
            # bootstrap over sequences of the AUROC gain of adding C (and C + C_fb) to the magnitude
            idx = {s: np.where(G == s)[0] for s in seqs}
            gains = {('log|F| + C', 'log|F|'): [], ('log|F| + C + C_fb', 'log|F|'): [], ('log|F| + C + C_fb', 'log|F| + C_fb'): []}
            for _ in range(300):
                pick = np.concatenate([idx[s] for s in rng.choice(seqs, len(seqs), replace=True)])
                pick = pick[rng.integers(0, len(pick), min(len(pick), 300000))]
                for (a, bb_) in gains:
                    gains[(a, bb_)].append(_auc(prob[a][pick], bad[pick]) - _auc(prob[bb_][pick], bad[pick]))
            for (a, bb_), g in gains.items():
                g = [x for x in g if not np.isnan(x)] or [np.nan]
                full = _auc(prob[a], bad) - _auc(prob[bb_], bad)
                rows.append(dict(backbone=b, pass_=pss, score=f'gain: [{a}] - [{bb_}]', auroc_bad=float(full),
                                 ci_low=float(np.percentile(g, 2.5)), ci_high=float(np.percentile(g, 97.5))))
            # cell level (what the descriptor sees)
            cc, cf, cmag, cepe = Ce[:, 0], Ce[:, 1], Ce[:, 2], Ce[:, 3]
            cells.append(dict(backbone=b, pass_=pss, cells=len(cc), spearman_C_epe=float(spearmanr(cc, cepe)[0]),
                              partial_C_epe_given_mag=_partial_spearman(cc, cepe, cmag),
                              spearman_Cfb_epe=float(spearmanr(cf, cepe)[0]),
                              partial_Cfb_epe_given_mag=_partial_spearman(cf, cepe, cmag),
                              spearman_mag_epe=float(spearmanr(cmag, cepe)[0])))
            K.log(f'  sintel {b} {pss}: AUROC(C, EPE > {BAD:g} px) = {_auc(c, ~bad):.3f}')
    out = os.path.join(work, 'results')
    os.makedirs(out, exist_ok=True)
    R, Cu, Cl = pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(cells)
    R.to_csv(os.path.join(out, 'sintel_auroc.csv'), index=False)
    Cu.to_csv(os.path.join(out, 'sintel_sparsification.csv'), index=False)
    Cl.to_csv(os.path.join(out, 'sintel_cells.csv'), index=False)
    return R, Cu, Cl


def decision(R):
    """Rule fixed before the run (final pass, both estimators)."""
    out = {}
    for b in sorted(R.backbone.unique()):
        r = R[(R.backbone == b) & (R.pass_ == 'final')]
        if r.empty:
            continue
        a = r[r.score == 'C'].auroc_bad.iloc[0]
        g = r[r.score == 'gain: [log|F| + C] - [log|F|]'].iloc[0]
        out[b] = dict(auroc=float(a), gain=float(g.auroc_bad), lo=float(g.ci_low), hi=float(g.ci_high),
                      ok=bool(a >= 0.70 and g.auroc_bad >= 0.02 and g.ci_low > 0))
    return out


def figure(work, Cu, R):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if Cu is None or Cu.empty:
        return
    bbs = sorted(Cu.backbone.unique())
    fig, axs = plt.subplots(1, len(bbs) + 1, figsize=(3.4 * (len(bbs) + 1), 2.8))
    col = {'C': '#1f6fd1', 'C_fb': '#2e9e5b', 'C x C_fb': '#7a4fc4', '-|F| (magnitude only)': '#999999'}
    for ax, b in zip(axs, bbs):
        d = Cu[(Cu.backbone == b) & (Cu.pass_ == 'final')]
        for name, g in d.groupby('score'):
            ax.plot(100 * g.removed, g.mean_epe, label=name, color=col.get(name), lw=1.6)
        o = d[d.score == 'C']
        ax.plot(100 * o.removed, o.oracle, 'k--', lw=1, label='oracle (by true error)')
        ax.set_title(f'Sintel final, {"Farnebäck" if b == "farneback" else "RAFT"}', fontsize=9)
        ax.set_xlabel('Least confident pixels removed (%)', fontsize=8)
        ax.set_ylabel('Mean EPE of the rest (px)', fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].legend(fontsize=6.5, frameon=False)
    ax = axs[-1]
    d = R[(R.pass_ == 'final') & R.score.isin(['C', 'C_fb', 'C x C_fb', '-|F| (magnitude only)'])]
    names = ['C', 'C_fb', 'C x C_fb', '-|F| (magnitude only)']
    x = np.arange(len(names))
    for k, b in enumerate(bbs):
        v = [d[(d.backbone == b) & (d.score == n)].auroc_bad_strat.mean() for n in names]
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, label='Farnebäck' if b == 'farneback' else 'RAFT',
               color=['#8fb3e0', '#1f4e8c'][k % 2])
    ax.axhline(0.5, color='k', lw=0.6, ls=':')
    ax.set_xticks(x); ax.set_xticklabels(['C', 'C_fb', 'C·C_fb', '−|F|'], fontsize=7)
    ax.set_ylabel('AUROC within magnitude deciles', fontsize=8); ax.set_ylim(0.4, 1.0)
    ax.tick_params(labelsize=7); ax.legend(fontsize=7, frameon=False)
    ax.set_title('Errors at equal magnitude (EPE > 1 px)', fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.join(work, 'figures'), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(work, 'figures', f'fig11_sintel.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
