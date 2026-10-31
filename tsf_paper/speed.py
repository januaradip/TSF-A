"""
X9: cost of every stage on the same machine (ms per flow pair / per frame position), and descriptor sizes.
Stages: video decoding + resize, flow (Farneback CPU, RAFT GPU), confidence (warping + C), SDMD, TSF blend,
HOOF, MBH, and classifier inference (RBF-SVM per clip). n clips sampled at random from split 1 of each dataset.
"""
import os, random, time

import numpy as np

from . import common as K
from . import extract as E
from . import motion as M


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def run(work, datasets, prots, vids, backbones, n=40, out='speed.csv'):
    import torch, json
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = []
    for ds in datasets:
        clips = [v for v, _ in prots[ds]['splits']['1']['test']]
        sample = random.Random(0).sample(clips, min(n, len(clips)))
        frames = []
        t0 = time.time()
        for v in sample:
            frames.append(E.read_frames(vids[ds][v]))
        n_frames = sum(len(f) for f in frames)
        rows.append(dict(dataset=ds, stage='decode + resize', device='cpu', ms=1000 * (time.time() - t0) / n_frames, unit='per frame'))
        for b in backbones:
            bb = K.make_backbone(b)
            npairs, tf = 0, 0.0
            f5s = []
            for fr in frames:
                cs = E.positions(len(fr))
                A, B = E.pairs(fr, cs)
                _sync(); t = time.time()
                fl = bb(A, B)
                _sync(); tf += time.time() - t
                npairs += len(A)
                S = len(cs)
                f5s.append((torch.from_numpy(fl[:5 * S].reshape(S, 5, 2, K.CFG['H'], K.CFG['W'])).to(dev),
                            torch.from_numpy(fl[5 * S:]).to(dev)))
            rows.append(dict(dataset=ds, stage=f'flow {b}', device='gpu' if b == 'raft' and dev == 'cuda' else 'cpu',
                             ms=1000 * tf / npairs, unit='per flow pair'))
            cm = E._cells(dev)
            c3, R3 = cm['3x3']
            one_ = lambda S: torch.ones(S, K.CFG['H'], K.CFG['W'], device=dev)
            stages = {
                'SDMD 3x3': lambda f5, bw: M.sdmd_multi(f5[:, 2], one_(len(f5)), c3.reshape(1, -1), [R3]),
                'confidence C (warp + C)': lambda f5, bw: M.confidence(f5[:, 2], M.warp_neighbours(
                    f5[:, 2], {j: f5[:, 2 + j] for j in (-2, -1, 1, 2)}, (-2, -1, 1, 2))),
                'TSF-A channel (C + cell means)': lambda f5, bw: M.cell_mean(M.confidence(f5[:, 2], M.warp_neighbours(
                    f5[:, 2], {j: f5[:, 2 + j] for j in (-2, -1, 1, 2)}, (-2, -1, 1, 2))), c3, R3),
                'TSF blend + SDMD': lambda f5, bw: M.sdmd_multi(M.blend(f5[:, 2], *(lambda w: (w, M.confidence(f5[:, 2], w)))(
                    M.warp_neighbours(f5[:, 2], {j: f5[:, 2 + j] for j in (-2, -1, 1, 2)}, (-2, -1, 1, 2)))),
                    one_(len(f5)), c3.reshape(1, -1), [R3]),
                'HOOF 3x3': lambda f5, bw: M.hoof(f5[:, 2], c3, R3),
                'MBH 3x3': lambda f5, bw: M.mbh(f5[:, 2], c3, R3),
                'forward-backward C': lambda f5, bw: M.fb_confidence(f5[:, 2], bw),
            }
            npos = sum(len(f5) for f5, _ in f5s)
            for name, fn in stages.items():
                fn(*f5s[0])
                _sync(); t = time.time()
                for f5, bw in f5s:
                    fn(f5, bw)
                _sync()
                rows.append(dict(dataset=ds, stage=name, device=dev, ms=1000 * (time.time() - t) / npos, unit='per position', backbone=b))
            del bb
    try:
        from . import analyse as A
        for ds in datasets:
            for b in backbones:
                F = A.Feats(work, ds, b)
                parts = A._split_rows(F, prots[ds], 1)
                ctx = A._ctx(F, parts)
                for name in ('sdmd', 'tsfA'):
                    tr = parts['train'][0][:2000]
                    Xtr = A.pool(A.build(F, name, tr, ctx), name)
                    from sklearn.svm import SVC
                    from sklearn.preprocessing import StandardScaler
                    s = StandardScaler().fit(Xtr)
                    m = SVC(C=K.CFG['SVM_C'], gamma='scale').fit(s.transform(Xtr), parts['train'][1][:2000])
                    Xte = s.transform(A.pool(A.build(F, name, parts['test'][0][:500], ctx), name))
                    t = time.time(); m.predict(Xte)
                    rows.append(dict(dataset=ds, stage=f'SVM inference ({name}, {Xtr.shape[1]} dims)', device='cpu',
                                     ms=1000 * (time.time() - t) / len(Xte), unit='per clip', backbone=b))
                break
    except FileNotFoundError:
        K.log('speed: cache not ready, SVM timing skipped')
    import pandas as pd
    D = pd.DataFrame(rows)
    D['gpu'] = (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
    D['cpu_threads'] = os.cpu_count()
    os.makedirs(os.path.join(work, 'results'), exist_ok=True)
    D.to_csv(os.path.join(work, 'results', out), index=False)
    dims = dict(SDMD=99 * 2, **{'TSF-A': 108 * 2}, HOOF=72 * 2, MBH=144 * 2)
    K.save_json(os.path.join(work, 'results', 'dims.json'), dims)
    K.log(D.to_string(index=False))
    return D
