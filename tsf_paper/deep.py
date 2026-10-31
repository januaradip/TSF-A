"""
X11: clip embeddings of a Kinetics-400 pre-trained video network (frozen), to test whether the reliability channel adds
information on top of deep features.

Model: R(2+1)D-18 (torchvision, KINETICS400_V1), penultimate layer (512-d).
Sampling: N_WIN windows of 16 consecutive frames spread evenly over the clip, standard transform of the weights
(resize 128 x 171, centre crop 112); the embedding of the clip is the mean over the windows.

    feats/<ds>/deep_r2p1d/<clip>.npz      per clip (resumable, shardable)
    cache/<ds>/deep_r2p1d/emb.npy         [N, 512] float32 + index.json (written once every clip is present)
"""
import glob, os, time

import numpy as np

from . import common as K

MODEL = 'r2p1d'
N_WIN, T_WIN = 4, 16


def _net():
    import torch
    from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
    w = R2Plus1D_18_Weights.KINETICS400_V1
    net = r2plus1d_18(weights=w)
    net.fc = torch.nn.Identity()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return net.eval().to(dev), w.transforms(), dev


def _windows(n):
    starts = np.linspace(0, max(n - T_WIN, 0), N_WIN).round().astype(int)
    return [np.clip(s + np.arange(T_WIN), 0, n - 1) for s in starts]


def embed(fr, net, tf, dev):
    import torch
    x = np.stack([np.stack([fr[i] for i in w]) for w in _windows(len(fr))])         # [W, T, H, W, 3] uint8
    x = torch.from_numpy(x).permute(0, 1, 4, 2, 3).contiguous()                       # [W, T, 3, H, W]
    x = tf(x).to(dev)                                                                 # [W, 3, T, 112, 112]
    with torch.no_grad(), torch.autocast('cuda', enabled=dev == 'cuda'):
        e = net(x).float().mean(0)
    return e.cpu().numpy()


def run(work, datasets, prots, vids, shard=None, reverse=False):
    from .extract import read_frames
    net = None
    for ds in datasets:
        out = os.path.join(work, 'feats', ds, f'deep_{MODEL}')
        os.makedirs(out, exist_ok=True)
        clips = K.all_clips(prots[ds])
        todo = clips[shard[0]::shard[1]] if shard else clips
        if reverse:
            todo = todo[::-1]
        t0, new = time.time(), 0
        for i, v in enumerate(todo):
            p = os.path.join(out, v[:-4] + '.npz')
            if os.path.exists(p):
                continue
            if net is None:
                net, tf, dev = _net()
                K.log(f'deep: R(2+1)D-18 (Kinetics-400) on {dev}')
            try:
                fr = read_frames(vids[ds][v])
            except Exception as e:
                K.log(f'  {v}: unreadable ({e})'); continue
            try:
                e = embed(fr, net, tf, dev).astype(np.float16) if len(fr) >= 2 else None
            except Exception as ex:
                K.log(f'  {v}: embedding failed ({ex})'); e = None
            if e is None:                                     # keep the cache complete; such clips get a zero vector
                e = np.zeros(512, np.float16)
            try:
                K.save(p, dict(emb=e))
            except OSError as e:
                if getattr(e, 'errno', None) == 107:
                    raise SystemExit('Google Drive terputus (Errno 107). Restart session dan jalankan ulang langkah yang sama.')
                raise
            new += 1
            if new % 200 == 0:
                K.log(f'  {ds}: {i + 1}/{len(todo)} clips of this shard, {(time.time() - t0) / new:.2f} s per clip')
        consolidate(work, ds, prots[ds])


def consolidate(work, ds, prot):
    d = os.path.join(work, 'feats', ds, f'deep_{MODEL}')
    clips = K.all_clips(prot)
    have = [v for v in clips if os.path.exists(os.path.join(d, v[:-4] + '.npz'))]
    K.log(f'{ds} deep: {len(have)}/{len(clips)} clips')
    if len(have) < len(clips):
        K.log(f'  {len(clips) - len(have)} clips missing (other sessions may still be running): run deep again afterwards')
        return False
    cd = os.path.join(work, 'cache', ds, f'deep_{MODEL}')
    if os.path.exists(os.path.join(cd, 'index.json')):
        return True
    lk = os.path.join(work, 'cache', ds, f'deep_{MODEL}_lock')
    if not K.claim(lk):
        K.log(f'{ds} deep: cache being written by another session'); return False
    E = []
    for v in clips:
        try:
            E.append(np.load(os.path.join(d, v[:-4] + '.npz'))['emb'].astype(np.float32))
        except Exception:
            os.remove(os.path.join(d, v[:-4] + '.npz'))
            K.release(lk, done=False)
            K.log(f'  {v}: damaged file removed; run deep again'); return False
    os.makedirs(cd, exist_ok=True)
    np.save(os.path.join(cd, 'emb.npy'), np.stack(E))
    K.save_json(os.path.join(cd, 'index.json'), dict(clips=clips, model='r2plus1d_18 KINETICS400_V1', windows=N_WIN, frames=T_WIN))
    K.release(lk)
    K.log(f'{ds} deep: cache written ({len(clips)} x {E[0].shape[0]})')
    return True


def ready(work, ds):
    return os.path.exists(os.path.join(work, 'cache', ds, f'deep_{MODEL}', 'index.json'))


class Deep:
    def __init__(self, work, ds):
        cd = os.path.join(work, 'cache', ds, f'deep_{MODEL}')
        if not os.path.exists(os.path.join(cd, 'index.json')):
            raise FileNotFoundError(f'{ds}: deep cache missing (run LANGKAH = "deep")')
        import json
        clips = json.load(open(os.path.join(cd, 'index.json')))['clips']
        self.row = {v: i for i, v in enumerate(clips)}
        self.emb = np.load(os.path.join(cd, 'emb.npy'))

    def get(self, clip_names):
        return self.emb[[self.row[v] for v in clip_names]]
