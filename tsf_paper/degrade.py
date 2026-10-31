"""
X5b: controlled degradation. Hypothesis: the reliability channel helps more when the flow is noisier.

Subset of official split 1: at most 30 training and 12 test clips per class (seed 0). The frames are degraded BEFORE
the flow (training and test in the same condition), the flow is Farneback (CPU, the cheapest estimator), and the
classifier is the RBF-SVM. Conditions:
  clean | noise5, noise15 (Gaussian, sigma in grey levels) | jpeg30, jpeg10 (JPEG quality) |
  shake2, shake6 (random integer translation of every frame, +-px) | drop10, drop30 (fraction of frames removed)
"""
import glob, hashlib, json, os, random, time

import numpy as np

from . import common as K
from . import extract as E

CONDS = ['clean', 'noise5', 'noise15', 'jpeg30', 'jpeg10', 'shake2', 'shake6', 'drop10', 'drop30']
KEYS = ['sdmd_3x3', 'tsf', 'tsffull', 'c_k2_s0.5', 'glob']


def _rng(clip, cond):
    return np.random.default_rng(int(hashlib.md5(f'{clip}|{cond}'.encode()).hexdigest()[:8], 16))


def transform(cond, clip):
    import cv2
    if cond == 'clean':
        return None
    kind, lvl = cond.rstrip('0123456789'), int(cond[len(cond.rstrip('0123456789')):])
    rng = _rng(clip, cond)

    def f(fr):
        if kind == 'noise':
            return [np.clip(x.astype(np.float32) + rng.normal(0, lvl, x.shape), 0, 255).astype(np.uint8) for x in fr]
        if kind == 'jpeg':
            q = [int(cv2.IMWRITE_JPEG_QUALITY), lvl]
            return [cv2.imdecode(cv2.imencode('.jpg', x[:, :, ::-1], q)[1], cv2.IMREAD_COLOR)[:, :, ::-1].copy() for x in fr]
        if kind == 'shake':
            out = []
            for x in fr:
                dx, dy = rng.integers(-lvl, lvl + 1, 2)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                out.append(cv2.warpAffine(x, M, (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REFLECT))
            return out
        if kind == 'drop':
            keep = np.sort(rng.choice(len(fr), max(2, int(round(len(fr) * (1 - lvl / 100)))), replace=False))
            return [fr[i] for i in keep]
        raise ValueError(cond)
    return f


def subset(prot):
    rng = random.Random(K.CFG['SEED'])
    sp = prot['splits']['1']
    out = {}
    for part, n in (('train', K.CFG['DEG_N_TRAIN']), ('test', K.CFG['DEG_N_TEST'])):
        items = sp['train'] + sp['val'] if part == 'train' else sp['test']
        by = {}
        for v, c in items:
            by.setdefault(c, []).append(v)
        out[part] = [(v, c) for c in sorted(by) for v in sorted(rng.sample(sorted(by[c]), min(n, len(by[c]))))]
    return out


def run(work, datasets, prots, vids, conds=CONDS, reverse=False):
    from . import analyse as A
    bb = None
    pending = []
    units = [(ds, c) for ds in datasets for c in conds]
    for ds, cond in (units[::-1] if reverse else units):
        d = os.path.join(work, 'deg', 'units', f'{ds}_{cond}')
        if K.done(d):
            continue
        if not K.claim(d):
            pending.append(f'{ds}_{cond}'); continue
        try:
            sub = subset(prots[ds])
            fd = os.path.join(work, 'deg', 'feats', ds, cond)
            if bb is None:
                bb = K.make_backbone('farneback')
            t0 = time.time()
            for v, _ in sub['train'] + sub['test']:
                p = os.path.join(fd, v[:-4] + '.npz')
                if os.path.exists(p):
                    continue
                fr = E.read_frames(vids[ds][v], transform(cond, v))
                out = E.clip_features(fr, bb, keys=KEYS)
                if out is not None:
                    K.save(p, out)
                K.heartbeat(d)
            res = {}
            cid = {c: i for i, c in enumerate(prots[ds]['classes'])}

            def load(items, name):
                X, y = [], []
                for v, c in items:
                    p = os.path.join(fd, v[:-4] + '.npz')
                    if not os.path.exists(p):
                        continue
                    z = np.load(p)
                    a = z['sdmd_3x3'].astype(np.float32)
                    if name == 'tsfA':
                        a = np.concatenate([a, z['c_k2_s0.5'].astype(np.float32)], -1)
                    elif name in ('tsf', 'tsffull'):
                        a = z[name].astype(np.float32)
                    X.append(a); y.append(cid[c])
                return np.stack(X), np.array(y)
            preds = {}
            for name in ('sdmd', 'tsf', 'tsffull', 'tsfA'):
                Xtr, ytr = load(sub['train'], name); Xte, yte = load(sub['test'], name)
                preds[name] = A.svm(A.pool(Xtr, name), ytr, A.pool(Xte, name))
            for name, p in preds.items():
                res[name] = float((p == yte).mean() * 100)
            for name in ('tsf', 'tsffull', 'tsfA'):
                dif, lo, hi = A.boot(preds[name] == yte, preds['sdmd'] == yte)
                res[f'{name}_minus_sdmd'] = [dif, lo, hi]
            res['n_test'] = int(len(yte)); res['seconds'] = time.time() - t0
            K.save_json(os.path.join(d, 'result.json'), res)
            K.log(f'  degradation {ds} {cond}: SDMD {res["sdmd"]:.1f}, TSF-A {res["tsfA"]:.1f} '
                  f'({res["tsfA_minus_sdmd"][0]:+.1f} [{res["tsfA_minus_sdmd"][1]:+.1f}, {res["tsfA_minus_sdmd"][2]:+.1f}])')
            K.release(d)
        except BaseException:
            K.release(d, done=False)
            raise
    if pending:
        K.log(f'degradation units in progress elsewhere: {pending}; run degrade again later')
        return None
    return summarise(work, datasets, conds)


def summarise(work, datasets, conds=CONDS):
    import pandas as pd
    rows = []
    for ds in datasets:
        for c in conds:
            p = os.path.join(work, 'deg', 'units', f'{ds}_{c}', 'result.json')
            if not os.path.exists(p):
                continue
            r = json.load(open(p))
            for name in ('tsf', 'tsffull', 'tsfA'):
                d, lo, hi = r[f'{name}_minus_sdmd']
                rows.append(dict(dataset=ds, condition=c, config=name, acc=r[name], acc_sdmd=r['sdmd'], diff=d,
                                 ci_low=lo, ci_high=hi, n_test=r['n_test']))
    D = pd.DataFrame(rows)
    os.makedirs(os.path.join(work, 'results'), exist_ok=True)
    D.to_csv(os.path.join(work, 'results', 'degradation.csv'), index=False)
    return D
