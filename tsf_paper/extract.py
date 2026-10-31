"""
Per-clip extraction: flows and EVERY descriptor variant of the paper in one pass (X1-X5a need no re-extraction).

Sampling: T = 25 positions c spaced evenly over the clip; at every position the forward flows F_{c+j},
j = -2..2, and the backward flow B_c (c+1 -> c) are computed at 240 x 320.

Stored keys (per position, float16 unless noted):
  sdmd_1x1, sdmd_2x2, sdmd_3x3, sdmd_4x4   SDMD of the raw flow on 4 grids
  tsf      SDMD 3x3 of the TSF-blended flow (k = 2, sigma_floor 0.5)            (earlier manuscript)
  tsffull  blended flow, pixels weighted by C                                   (earlier manuscript, full)
  c_k{k}_s{s}   mean C per 3x3 cell, k in {1, 2}, sigma_floor in {0.25, 0.5, 1.0}  (TSF-A = sdmd_3x3 + c_k2_s0.5)
  c_ad     mean C per 3x3 cell with a clip-adaptive floor (75th percentile of moving-pixel magnitude)
  c_g1x1, c_g2x2, c_g4x4   mean C (k 2, s 0.5) on the other grids (TSF-A on those grids)
  cfb      mean forward-backward confidence per 3x3 cell (control)
  smed     SDMD 3x3 of the temporal median of the warped neighbours and F_t (smoothing-only control)
  sgau     SDMD 3x3 of a Gaussian-weighted temporal average of the warped flows (smoothing-only control)
  hoof_g, hoof, mbh_g, mbh   HOOF / MBH, global and 3x3
  maghist  [9, 24] fraction of the pixels of every 3x3 cell in every magnitude bin (for the E[C | magnitude] control)
  glob     [4] median u, median v of the frame (camera motion), mean |F|, mean C
  jh       [24, 20] int32 per clip: joint histogram of magnitude bin and C bin (k 2, s 0.5)
"""
import glob, os, time

import numpy as np

from . import common as K
from . import motion as M

GRIDS = ['1x1', '2x2', '3x3', '4x4']
_CACHE = {}


def read_frames(path, transform=None):
    import cv2
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(im, (K.CFG['W'], K.CFG['H']), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy())
    cap.release()
    if transform is not None:
        fr = transform(fr)
    return fr


def positions(n):
    T = K.CFG['T']
    if n < 6:
        return np.zeros(T, int)
    return np.linspace(2, n - 4, T).round().astype(int)


def pairs(fr, cs):
    """Frames for the 5 forward flows of every position and the backward flow: (A, B) lists, order [S*5 fwd, S bwd]."""
    n = len(fr)
    idx = lambda k: int(np.clip(k, 0, n - 1))
    A = [fr[idx(c + j)] for c in cs for j in range(-2, 3)] + [fr[idx(c + 1)] for c in cs]
    B = [fr[idx(c + j + 1)] for c in cs for j in range(-2, 3)] + [fr[idx(c)] for c in cs]
    return A, B


def _cells(dev):
    import torch
    if dev not in _CACHE:
        g = M.grids(K.CFG['H'], K.CFG['W'])
        _CACHE[dev] = {k: (torch.from_numpy(g[k][0]).to(dev), g[k][1]) for k in GRIDS}
    return _CACHE[dev]


def describe(f5, bw, keys=None):
    """f5 [S, 5, 2, H, W] forward flows (j = -2..2), bw [S, 2, H, W] backward flows -> {key: numpy}."""
    import torch
    dev = f5.device
    cm = _cells(dev)
    c3, R3 = cm['3x3']
    S = f5.shape[0]
    Fc = f5[:, 2]
    nb = {j: f5[:, 2 + j] for j in (-2, -1, 1, 2)}
    one = torch.ones(S, K.CFG['H'], K.CFG['W'], device=dev)
    stack = torch.stack([cm[g][0].reshape(-1) for g in GRIDS])
    want = lambda k: keys is None or k in keys
    out = {}
    sds = M.sdmd_multi(Fc, one, stack, [cm[g][1] for g in GRIDS])
    for g, a in zip(GRIDS, sds):
        out[f'sdmd_{g}'] = a
    sd3 = lambda fl, w: M.sdmd_multi(fl, w, c3.reshape(1, -1), [R3])[0]
    w2 = M.warp_neighbours(Fc, nb, (-2, -1, 1, 2))
    w1 = w2[:, 1:3]
    C = None
    for k, wk in ((1, w1), (2, w2)):
        for s in K.CFG['SIGMAS']:
            Ck = M.confidence(Fc, wk, s)
            out[f'c_k{k}_s{s}'] = M.cell_mean(Ck, c3, R3)
            if k == 2 and s == K.CFG['SIGMA']:
                C = Ck
    bl = M.blend(Fc, w2, C)
    out['tsf'] = sd3(bl, one)
    out['tsffull'] = sd3(bl, C)
    for g in ('1x1', '2x2', '4x4'):
        out[f'c_g{g}'] = M.cell_mean(C, *cm[g])
    mag = Fc.norm(dim=1)
    mv = mag[mag > K.CFG['SIGMA']]
    q = torch.quantile(mv.float()[:500000], 0.75) if mv.numel() > 100 else torch.tensor(K.CFG['SIGMA'], device=dev)
    out['c_ad'] = M.cell_mean(M.confidence(Fc, w2, torch.maximum(q, torch.tensor(K.CFG['SIGMA'], device=dev))), c3, R3)
    out['cfb'] = M.cell_mean(M.fb_confidence(Fc, bw), c3, R3)
    allw = torch.cat([Fc[:, None], w2], 1)
    out['smed'] = sd3(allw.median(dim=1).values, one)
    gw = torch.tensor([1.0, 0.6, 0.14], device=dev)
    wts = torch.stack([gw[2], gw[1], gw[1], gw[2]])
    out['sgau'] = sd3((Fc + (w2 * wts[None, :, None, None, None]).sum(1)) / (1 + wts.sum()), one)
    g1 = torch.zeros_like(c3)
    out['hoof_g'] = M.hoof(Fc, g1, 1); out['hoof'] = M.hoof(Fc, c3, R3)
    out['mbh_g'] = M.mbh(Fc, g1, 1); out['mbh'] = M.mbh(Fc, c3, R3)
    out['maghist'] = M.cell_hist(mag, K.CFG['MAG_EDGES'], c3, R3)
    med = Fc.reshape(S, 2, -1).median(-1).values
    out['glob'] = torch.stack([med[:, 0], med[:, 1], mag.reshape(S, -1).mean(-1), C.reshape(S, -1).mean(-1)], 1)
    res = {k: v.float().cpu().numpy().astype(np.float16) for k, v in out.items() if want(k)}
    if want('jh'):
        nbm = len(K.CFG['MAG_EDGES']) - 1
        e = torch.as_tensor(K.CFG['MAG_EDGES'][1:-1], device=dev, dtype=mag.dtype)
        bm = torch.bucketize(mag.reshape(-1), e)
        bc = (C.reshape(-1) * K.CFG['C_BINS']).long().clamp(0, K.CFG['C_BINS'] - 1)
        jh = torch.bincount(bm * K.CFG['C_BINS'] + bc, minlength=nbm * K.CFG['C_BINS'])
        res['jh'] = jh.view(nbm, K.CFG['C_BINS']).cpu().numpy().astype(np.int32)
    return res


def clip_features(fr, bb, keys=None):
    """All descriptors of one clip (list of frames) with backbone object bb; None if the clip is too short."""
    import torch
    if len(fr) < 2:
        return None
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cs = positions(len(fr))
    A, B = pairs(fr, cs)
    fl = bb(A, B)
    S = len(cs)
    f5 = torch.from_numpy(fl[:5 * S].reshape(S, 5, 2, K.CFG['H'], K.CFG['W'])).to(dev)
    bw = torch.from_numpy(fl[5 * S:]).to(dev)
    return describe(f5, bw, keys)


def extract(ds, work, prot, vids, backbone_names, shard=None, reverse=False):
    clips = K.all_clips(prot)
    if shard:
        clips = clips[shard[0]::shard[1]]
    if reverse:
        clips = clips[::-1]
    bbs = {}
    t0, new, flows = time.time(), 0, 0
    for i, v in enumerate(clips):
        todo = [b for b in backbone_names if not os.path.exists(os.path.join(work, 'feats', ds, b, v[:-4] + '.npz'))]
        if not todo:
            continue
        try:
            fr = read_frames(vids[v])
        except Exception as e:
            K.log(f'  {v}: unreadable ({e})'); continue
        if len(fr) < 2:
            K.log(f'  {v}: {len(fr)} frames, skipped'); continue
        for b in todo:
            if b not in bbs:
                bbs[b] = K.make_backbone(b)
            out = clip_features(fr, bbs[b])
            try:
                K.save(os.path.join(work, 'feats', ds, b, v[:-4] + '.npz'), out)
            except OSError as e:
                if getattr(e, 'errno', None) == 107:
                    raise SystemExit('Google Drive terputus (Errno 107). Restart session dan jalankan ulang langkah yang sama; '
                                     'klip yang sudah selesai dilewati.')
                raise
            flows += 6 * K.CFG['T']
        new += 1
        if new % 25 == 0:
            el = time.time() - t0
            K.log(f'  {ds}: {i + 1}/{len(clips)} clips of this shard, {el / new:.2f} s per clip, '
                  f'{1000 * el / max(flows, 1):.1f} ms per flow (all backbones)')
    st = {b: len(glob.glob(os.path.join(work, 'feats', ds, b, '*.npz'))) for b in backbone_names}
    K.log(f'{ds}: features {st} of {len(K.all_clips(prot))} clips')
    return st


def check(ds, work, prot, backbone_names, n_verify=20, vids=None):
    """Open every feature file (damaged ones removed), build the consolidated cache [N, T, D] per key, and recompute
    n_verify random clips to confirm the stored features are reproducible."""
    import json
    clips = K.all_clips(prot)
    report = {}
    for b in backbone_names:
        d = os.path.join(work, 'feats', ds, b)
        for p in glob.glob(os.path.join(d, '*.tmp.npz')):
            os.remove(p)
        ok, bad = [], []
        data = {}
        for v in clips:
            p = os.path.join(d, v[:-4] + '.npz')
            if not os.path.exists(p):
                continue
            try:
                z = np.load(p)
                for k in z.files:
                    data.setdefault(k, []).append(z[k])
                ok.append(v)
            except Exception:
                bad.append(v); os.remove(p)
                for k in list(data):
                    if len(data[k]) > len(ok):
                        data[k].pop()
        missing = [v for v in clips if v not in ok]
        report[b] = dict(ok=len(ok), damaged=len(bad), missing=len(missing))
        K.log(f'{ds} {b}: {len(ok)} ok, {len(bad)} damaged (removed), {len(missing)} missing')
        if missing:
            K.log(f'  missing clips, e.g. {missing[:5]}: run extract again before analyse')
            continue
        cd = os.path.join(work, 'cache', ds, b)
        os.makedirs(cd, exist_ok=True)
        for k, arrs in data.items():
            np.save(os.path.join(cd, f'{k}.npy'), np.stack(arrs))
        K.save_json(os.path.join(cd, 'index.json'), dict(clips=ok))
        if vids and n_verify:
            import random
            rng = random.Random(1)
            sample = rng.sample(ok, min(n_verify, len(ok)))
            bbo = K.make_backbone(b)
            worst, means = 0.0, []
            for v in sample:
                z = np.load(os.path.join(d, v[:-4] + '.npz'))
                new = clip_features(read_frames(vids[v]), bbo, keys=['sdmd_3x3', 'c_k2_s0.5', 'tsf'])
                for k in new:
                    dif = np.abs(new[k].astype(np.float32) - z[k].astype(np.float32))
                    worst = max(worst, float(dif.max())); means.append(float(dif.mean()))
            mean = float(np.mean(means))
            ok = worst < 0.05 or (b == 'raft' and mean < 0.005)          # GPU RAFT is not bit-exact
            report[b].update(verify_max_abs_diff=worst, verify_mean_abs_diff=mean, verify_ok=ok)
            K.log(f'  re-computation of {len(sample)} clips: max |difference| {worst:.4f}, mean {mean:.5f} '
                  + ('(reproducible)' if ok else '(DIFFERENT: check the code version and the stored files)'))
    K.save_json(os.path.join(work, 'results', f'check_{ds}.json'), report)
    return report
