"""
Optical flow, temporal-stability confidence and motion descriptors for the TSF-A paper (torch, batched; GPU or CPU).

Temporal-stability confidence (TSF), neighbours j in J_k = {-k..k} \\ {0}:
    the neighbouring flows F_{t+j} are sampled at p + j F_t(p) (bilinear, border replicate);
    d_t(p) = mean_j || F_t(p) - F_{t+j}(p + j F_t(p)) ||,   sigma_t(p) = max(||F_t(p)||, sigma_floor)
    C_t(p) = exp(-d_t(p) / (sigma_t(p) + 1e-3))
Three ways of using C (compared in the paper):
    blend   (TSF of the earlier manuscript)  F~ = C F + (1 - C) median_j F_{t+j}(.), SDMD of F~
    full    blend + every pixel weighted by C in the histograms
    TSF-A   (proposed) SDMD of the raw flow + mean C of every grid cell appended as a reliability channel
Forward-backward confidence (control): C_fb(p) = exp(-|| F_t(p) + B_t(p + F_t(p)) || / (max(||F_t(p)||, 0.5) + 1e-3))

SDMD of a region: mean and std of the magnitude, entropy of the direction histogram, 8-bin direction histogram
weighted by magnitude (normalised) -> 11 values per region. HOOF (Chaudhry et al., 2009): 8-bin histogram of the
direction folded about the vertical axis, magnitude-weighted. MBH (Dalal et al., 2006): 8-bin orientation histograms
of the gradients of u and v (16 values per region).
"""
import math, os

import numpy as np

BINS = 8
SIGMA_FLOOR, EPS = 0.5, 1e-3


def _t():
    import torch
    import torch.nn.functional as F
    return torch, F


# =============================================================================== grids (cell maps)
def grids(H, W):
    """name -> (cell index map [H, W] int64, number of cells). Every map is a partition of the crop."""
    yy, xx = np.mgrid[0:H, 0:W]
    fy, fx = (yy + 0.5) / H, (xx + 0.5) / W

    def regular(r, c):
        return (np.minimum((fy * r).astype(int), r - 1) * c + np.minimum((fx * c).astype(int), c - 1)), r * c

    out = {'1x1': regular(1, 1), '3x3': regular(3, 3), '2x2': regular(2, 2), '4x4': regular(4, 4)}
    # anatomical: head (top 15 %), left arm / torso / right arm (15-55 %), left / right leg (55-100 %)
    a = np.zeros((H, W), int)
    mid = (fy >= 0.15) & (fy < 0.55)
    a[mid & (fx < 0.3)] = 1
    a[mid & (fx >= 0.3) & (fx < 0.7)] = 2
    a[mid & (fx >= 0.7)] = 3
    low = fy >= 0.55
    a[low & (fx < 0.5)] = 4
    a[low & (fx >= 0.5)] = 5
    out['anat'] = (a, 6)
    # upper-dense: 4 x 3 cells on the upper 60 % (hands and shelf interaction), 1 x 2 on the legs
    u = np.zeros((H, W), int)
    up = fy < 0.6
    r = np.minimum((fy / 0.6 * 4).astype(int), 3)
    c = np.minimum((fx * 3).astype(int), 2)
    u[up] = (r * 3 + c)[up]
    u[~up] = 12 + np.minimum((fx * 2).astype(int), 1)[~up]
    out['upper'] = (u, 14)
    return out


# =============================================================================== flow backbones
class Farneback:
    """OpenCV Farneback; pairs computed in parallel threads (OpenCV releases the GIL)."""
    name = 'farneback'

    def __init__(self, threads=None):
        self.threads = threads or max(1, os.cpu_count() or 1)

    @staticmethod
    def _one(xy):
        import cv2
        x, y = xy
        g1 = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY); g2 = cv2.cvtColor(y, cv2.COLOR_RGB2GRAY)
        return cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0).transpose(2, 0, 1)

    def __call__(self, a, b):
        """a, b: lists of HxWx3 uint8 RGB -> (N, 2, H, W) float32."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.threads) as ex:
            out = list(ex.map(self._one, zip(a, b)))
        return np.stack(out).astype(np.float32)


class RAFT:
    """torchvision RAFT-large (C+T+S+K+H weights), 12 refinement iterations."""
    name = 'raft'

    def __init__(self, batch=48, iters=12, pretrained=True):
        torch, _ = _t()
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        w = Raft_Large_Weights.DEFAULT if pretrained else None
        self.model = raft_large(weights=w, progress=False).to(self.dev).eval()
        self.batch, self.iters = batch, iters

    def __call__(self, a, b):
        torch, _ = _t()
        out = []
        with torch.no_grad():
            for s in range(0, len(a), self.batch):
                x = torch.from_numpy(np.stack(a[s:s + self.batch])).permute(0, 3, 1, 2).float().to(self.dev)
                y = torch.from_numpy(np.stack(b[s:s + self.batch])).permute(0, 3, 1, 2).float().to(self.dev)
                x, y = x / 127.5 - 1, y / 127.5 - 1
                out.append(self.model(x, y, num_flow_updates=self.iters)[-1].float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


# =============================================================================== TSF and confidences
def _sample(field, flow, j):
    """field [B, 2, H, W] sampled at p + j * flow(p) (bilinear, border replicate)."""
    torch, F = _t()
    B, _, H, W = flow.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=flow.device, dtype=flow.dtype),
                            torch.arange(W, device=flow.device, dtype=flow.dtype), indexing='ij')
    x = xs[None] + j * flow[:, 0]; y = ys[None] + j * flow[:, 1]
    g = torch.stack([2 * x / max(W - 1, 1) - 1, 2 * y / max(H - 1, 1) - 1], -1)
    return F.grid_sample(field, g, mode='bilinear', padding_mode='border', align_corners=True)


def tsf(Fc, neigh, floor=None):
    """Fc [B, 2, H, W]; neigh [B, 4, 2, H, W] for j = -2, -1, +1, +2. Returns (blended flow, confidence [B, H, W]).
    floor: lower bound of sigma (default SIGMA_FLOOR px; a tensor [B, 1, 1] gives a per-sample floor)."""
    torch, _ = _t()
    js = (-2, -1, 1, 2)
    warped = torch.stack([_sample(neigh[:, k], Fc, j) for k, j in enumerate(js)], 1)      # [B, 4, 2, H, W]
    d = (Fc[:, None] - warped).norm(dim=2).mean(1)
    fl = SIGMA_FLOOR if floor is None else floor
    sigma = torch.maximum(Fc.norm(dim=1), torch.as_tensor(fl, device=Fc.device, dtype=Fc.dtype))
    C = torch.exp(-d / (sigma + EPS))
    med = warped.median(dim=1).values
    return C[:, None] * Fc + (1 - C[:, None]) * med, C


def fb_confidence(Fc, Bw):
    torch, _ = _t()
    err = (Fc + _sample(Bw, Fc, 1)).norm(dim=1)
    return torch.exp(-err / (Fc.norm(dim=1).clamp(min=SIGMA_FLOOR) + EPS))


# =============================================================================== descriptors
def _region_hist(val, weight, cells, R, nbin):
    """Normalised histograms [B, R, nbin] of integer bins `val` [B, P] with weights [B, P] per region."""
    torch, _ = _t()
    B = val.shape[0]
    idx = (torch.arange(B, device=val.device)[:, None] * R + cells[None]) * nbin + val
    h = torch.zeros(B * R * nbin, device=val.device).scatter_add_(0, idx.reshape(-1), weight.reshape(-1))
    h = h.view(B, R, nbin)
    return h / h.sum(-1, keepdim=True).clamp(min=1e-12)


def sdmd(flow, weight, cells, R):
    """flow [B, 2, H, W], weight [B, H, W], cells [H, W] long -> [B, R * 11]."""
    return sdmd_multi(flow, weight, cells.reshape(1, -1), [R])[0]


def sdmd_multi(flow, weight, cell_stack, Rs):
    """SDMD for several grids at once. cell_stack [G, H*W] (cell index of every pixel in grid g), Rs = cells per
    grid. Returns a list of [B, R_g * 11]."""
    torch, _ = _t()
    B = flow.shape[0]
    G = cell_stack.shape[0]
    off = torch.tensor(np.cumsum([0] + list(Rs[:-1])), device=flow.device)
    Rt = int(sum(Rs))
    c = (cell_stack + off[:, None]).reshape(-1)                                   # [G * P]
    mag = flow.norm(dim=1).reshape(B, -1)
    ang = torch.atan2(flow[:, 1], flow[:, 0]).reshape(B, -1)
    b = ((ang + math.pi) / (2 * math.pi) * BINS).long().clamp(0, BINS - 1)
    w = weight.reshape(B, -1)
    rep = lambda x: x.repeat(1, G)                                                 # [B, G * P]
    w, mag, b = rep(w), rep(mag), rep(b)
    base = torch.arange(B, device=flow.device)[:, None] * Rt + c[None]
    gidx = base.reshape(-1)
    z = lambda: torch.zeros(B * Rt, device=flow.device)
    sw = z().scatter_add_(0, gidx, w.reshape(-1)).view(B, Rt)
    s1 = z().scatter_add_(0, gidx, (w * mag).reshape(-1)).view(B, Rt)
    s2 = z().scatter_add_(0, gidx, (w * mag * mag).reshape(-1)).view(B, Rt)
    h = torch.zeros(B * Rt * BINS, device=flow.device).scatter_add_(
        0, (base * BINS + b).reshape(-1), (w * mag).reshape(-1)).view(B, Rt, BINS)
    h = h / h.sum(-1, keepdim=True).clamp(min=1e-12)
    mu = s1 / sw.clamp(min=1e-12)
    sd = (s2 / sw.clamp(min=1e-12) - mu * mu).clamp(min=0).sqrt()
    ent = -(h * h.clamp(min=1e-12).log()).sum(-1) / math.log(BINS)
    empty = sw <= 1e-12
    mu, sd, ent = mu.masked_fill(empty, 0), sd.masked_fill(empty, 0), ent.masked_fill(empty, 0)
    full = torch.cat([mu[..., None], sd[..., None], ent[..., None], h], -1)          # [B, Rt, 11]
    out, s = [], 0
    for R in Rs:
        out.append(full[:, s:s + R].reshape(B, -1))
        s += R
    return out


def hoof(flow, cells, R):
    torch, _ = _t()
    B = flow.shape[0]
    mag = flow.norm(dim=1).reshape(B, -1)
    ang = torch.atan2(flow[:, 1], flow[:, 0].abs()).reshape(B, -1)              # folded: [-pi/2, pi/2]
    b = ((ang + math.pi / 2) / math.pi * BINS).long().clamp(0, BINS - 1)
    return _region_hist(b, mag, cells.reshape(-1), R, BINS).reshape(B, -1)


def mbh(flow, cells, R):
    torch, F = _t()
    B = flow.shape[0]
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=flow.device)[None, None] / 8
    ky = kx.transpose(2, 3)
    out = []
    for ch in (0, 1):
        f = F.pad(flow[:, ch:ch + 1], (1, 1, 1, 1), mode='replicate')
        gx, gy = F.conv2d(f, kx), F.conv2d(f, ky)
        m = torch.sqrt(gx ** 2 + gy ** 2).reshape(B, -1)
        a = torch.atan2(gy, gx).reshape(B, -1)
        b = ((a + math.pi) / (2 * math.pi) * BINS).long().clamp(0, BINS - 1)
        out.append(_region_hist(b, m, cells.reshape(-1), R, BINS))
    return torch.cat(out, -1).reshape(B, -1)



# =============================================================================== additions for the paper
def warp_neighbours(Fc, neigh, js):
    """neigh {j: [B, 2, H, W]} -> stacked [B, len(js), 2, H, W] of F_{t+j} sampled at p + j F_t(p)."""
    torch, _ = _t()
    return torch.stack([_sample(neigh[j], Fc, j) for j in js], 1)


def confidence(Fc, warped, floor=SIGMA_FLOOR):
    """C [B, H, W] from the warped neighbours [B, K, 2, H, W]; floor: float or tensor broadcastable to [B, H, W]."""
    torch, _ = _t()
    d = (Fc[:, None] - warped).norm(dim=2).mean(1)
    sigma = torch.maximum(Fc.norm(dim=1), torch.as_tensor(floor, device=Fc.device, dtype=Fc.dtype))
    return torch.exp(-d / (sigma + EPS))


def blend(Fc, warped, C):
    return C[:, None] * Fc + (1 - C[:, None]) * warped.median(dim=1).values


def cell_mean(val, cells, R):
    """val [B, H, W], cells [H, W] long -> [B, R] mean of val in every cell."""
    torch, _ = _t()
    B = val.shape[0]
    idx = (torch.arange(B, device=val.device)[:, None] * R + cells.reshape(1, -1)).reshape(-1)
    s = torch.zeros(B * R, device=val.device).scatter_add_(0, idx, val.reshape(-1).float())
    n = torch.bincount(cells.reshape(-1), minlength=R).float().clamp(min=1)
    return s.view(B, R) / n


def cell_hist(val, edges, cells, R):
    """Fraction of the pixels of every cell in every bin of val: [B, R, len(edges) - 1]."""
    torch, _ = _t()
    nb = len(edges) - 1
    e = torch.as_tensor(edges[1:-1], device=val.device, dtype=val.dtype)
    b = torch.bucketize(val.reshape(val.shape[0], -1), e)
    w = torch.ones_like(b, dtype=torch.float32)
    return _region_hist(b, w, cells.reshape(-1), R, nb)


def flow_to_rgb(f, maxmag=None):
    """[2, H, W] numpy flow -> HxWx3 uint8 (Middlebury-style HSV coding)."""
    import cv2
    u, v = f[0], f[1]
    mag, ang = cv2.cartToPolar(u.astype(np.float32), v.astype(np.float32))
    m = maxmag or max(np.percentile(mag, 99), 1e-6)
    hsv = np.zeros(u.shape + (3,), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / m * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
