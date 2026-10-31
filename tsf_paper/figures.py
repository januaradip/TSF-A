"""
Every figure and LaTeX table of the paper, generated from the results of the other steps.
Figures: PDF (vector) + PNG (300 dpi), IEEE single column 3.5 in or double column 7.16 in.
Colour: baselines grey, the proposed TSF-A one accent (blue), the earlier TSF variants orange, controls aqua;
differences on a diverging orange - neutral - blue scale.
"""
import glob, json, os

import numpy as np

from . import common as K

ACCENT, OLD, CTRL = '#2a78d6', '#eb6834', '#1baf7a'
GREY, INK, INK2, GRID = '#8c8b86', '#0b0b0b', '#52514e', '#e4e3df'
ONE, TWO = 3.5, 7.16
DSN = {'ucf101': 'UCF101', 'hmdb51': 'HMDB51'}
BBN = {'farneback': 'Farneb\u00e4ck', 'raft': 'RAFT'}
X1 = ['hoof_g', 'hoof', 'mbh_g', 'mbh', 'sdmd', 'tsf', 'tsffull', 'tsfA']
LAB = {'hoof_g': 'HOOF (global)', 'hoof': 'HOOF 3\u00d73', 'mbh_g': 'MBH (global)', 'mbh': 'MBH 3\u00d73', 'sdmd': 'SDMD',
       'tsf': 'TSF blend', 'tsffull': 'TSF full', 'tsfA': 'TSF-A (ours)', 'hoofA': 'HOOF 3\u00d73 + C', 'mbhA': 'MBH 3\u00d73 + C',
       'smed': 'Temporal median', 'sgau': 'Temporal Gaussian', 'sdmd_chat': 'SDMD + E[C|mag]', 'sdmd_cshuf': 'SDMD + shuffled C',
       'fbA': 'SDMD + C$_{fb}$', 'tsfA_fb': 'SDMD + C + C$_{fb}$'}
from .analyse import LABEL as _AL
for _k, _v in _AL.items():
    LAB.setdefault(_k, _v.replace('C_fb', 'C$_{fb}$').replace('3x3', '3\u00d73').replace(' (proposed)', ''))
TLAB = {k: v.replace('$_{fb}$', '$_{\\mathrm{fb}}$').replace('\u00d7', '$\\times$').replace('\u00e4', '\\"a') for k, v in LAB.items()}


def colour(c):
    return ACCENT if c.startswith('tsfA') else OLD if c in ('tsf', 'tsffull') else CTRL if c in (
        'smed', 'sgau', 'sdmd_chat', 'sdmd_cshuf', 'fbA') else GREY


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
                         'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                         'text.color': INK, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
    return plt


def _save(fig, out, name):
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out, 'figures', f'{name}.{ext}'), bbox_inches='tight', pad_inches=0.02)
    import matplotlib.pyplot as plt
    plt.close(fig)
    K.log(f'  figure {name}')


def _div_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('div', [OLD, '#f0efec', ACCENT])


def _csv(work, name):
    import pandas as pd
    p = os.path.join(work, 'results', name)
    return pd.read_csv(p) if os.path.exists(p) else None


# =============================================================================== Fig. 1 overview
def fig1(work, out):
    plt = _style()
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(TWO, 2.15))
    ax.set_xlim(0, 100); ax.set_ylim(0, 32); ax.axis('off')

    def box(x, y, w, h, txt, fc='none', ec=INK2, lw=0.8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=6, linespacing=1.15, weight='bold' if bold else 'normal', color=INK)

    def arrow(x0, y0, x1, y1, c=INK2):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=c, mutation_scale=7))
    box(0.5, 12, 9, 8, 'Frames\n$I_{t-2}\\ldots I_{t+3}$')
    box(12, 12, 15.5, 8, 'Optical flow\n$F_{t+j},\\ j=-2..2$\nFarneb\u00e4ck/RAFT')
    box(29.5, 12, 15.5, 8, 'Warp neighbors\n$F_{t+j}(p+jF_t(p))$\n$d_t$: mean deviation')
    box(46.6, 12, 15.4, 8, 'Confidence\n$C_t=\\exp(-d_t/s_t)$\n$s_t=\\max(\\|F_t\\|,\\sigma_\\mathrm{f})+\\epsilon$')
    arrow(9.8, 16, 11.7, 16); arrow(27.8, 16, 29.2, 16); arrow(45.3, 16, 46.5, 16)
    box(65, 23, 21, 8.5, 'Blend with median\n$\\tilde F=CF+(1-C)\\,\\mathrm{med}$\n\u2192 SDMD (TSF blend)', ec=OLD)
    box(65, 14, 21, 6.5, 'Blend + pixel weight $C$\n\u2192 SDMD (TSF full)', ec=OLD)
    box(65, 1.5, 21, 10, 'SDMD of raw $F_t$\n\u2295 mean $C$ per cell\n(TSF-A: reliability\nchannel)', fc='#e3eefb', ec=ACCENT, lw=1.3, bold=True)
    for y in (27.2, 17.2, 6.5):
        arrow(62.6, 16, 64.7, y, ACCENT if y < 10 else OLD)
    for y in (27.2, 17.2, 6.5):
        arrow(86.3, y, 88.2, 16, INK2)
    box(88.5, 10, 11.3, 12, 'Pool over\n25\npositions\n\u2192 SVM,\nLR, BiLSTM')
    _save(fig, out, 'fig1_overview')


# =============================================================================== Fig. 2 qualitative
def fig2(work, out, prots, vids, backbone='raft'):
    import torch
    from . import extract as E, motion as M, analyse as A
    plt = _style()
    if not vids:
        K.log('  fig2 skipped: videos not available in this session (run fetch first)'); return
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if backbone == 'raft' and dev != 'cuda':
        backbone = 'farneback'
    picks = []
    for ds in [d for d in K.DATASETS if d in prots]:
        try:
            F = A.Feats(work, ds, backbone)
        except FileNotFoundError:
            continue
        test = [v for v, _ in prots[ds]['splits']['1']['test'] if v in F.row]
        gl = np.asarray(F['glob'][[F.row[v] for v in test]], np.float32)
        cam = np.sqrt(gl[..., 0] ** 2 + gl[..., 1] ** 2).mean(1)
        mot = gl[..., 2].mean(1)
        ok = mot > np.quantile(mot, 0.4)
        if ds == 'ucf101':
            i_hi = np.argmax(np.where(ok, cam, -1)); i_lo = np.argmin(np.where(ok, cam, 1e9))
            picks += [(ds, test[i_hi], 'strong camera motion'), (ds, test[i_lo], 'static camera')]
        else:
            i = np.argsort(np.where(ok, cam, 1e9))[len(test) // 2]
            picks.append((ds, test[i], 'typical clip'))
    if not picks:
        K.log('  fig2 skipped: no cache'); return
    bb = K.make_backbone(backbone)
    cm = E._cells(dev); c3, R3 = cm['3x3']
    fig, axs = plt.subplots(len(picks), 5, figsize=(TWO, 1.25 * len(picks) + 0.25))
    axs = np.atleast_2d(axs)
    titles = ['Frame $I_t$', 'Flow $F_t$', 'Confidence $C_t$', 'TSF blend $\\tilde F_t$', 'TSF-A channel (mean $C$)']
    for r, (ds, v, why) in enumerate(picks):
        fr = E.read_frames(vids[ds][v])
        c = len(fr) // 2
        A_, B_ = E.pairs(fr, [c])
        fl = bb(A_, B_)
        f5 = torch.from_numpy(fl[:5].reshape(1, 5, 2, K.CFG['H'], K.CFG['W'])).to(dev)
        Fc = f5[:, 2]
        w = M.warp_neighbours(Fc, {j: f5[:, 2 + j] for j in (-2, -1, 1, 2)}, (-2, -1, 1, 2))
        C = M.confidence(Fc, w, K.CFG['SIGMA'])
        bl = M.blend(Fc, w, C)
        cmean = M.cell_mean(C, c3, R3)[0].cpu().numpy().reshape(3, 3)
        f_np = Fc[0].cpu().numpy(); mm = max(np.percentile(np.linalg.norm(f_np, axis=0), 99), 1e-3)
        panels = [fr[c], M.flow_to_rgb(f_np, mm), C[0].cpu().numpy(), M.flow_to_rgb(bl[0].cpu().numpy(), mm), cmean]
        for k, p in enumerate(panels):
            ax = axs[r, k]; ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(k == 4); s.set_color(GRID)
            if k == 2:
                im = ax.imshow(p, cmap='Blues', vmin=0, vmax=1)
            elif k == 4:
                ax.imshow(p, cmap='Blues', vmin=0, vmax=1, extent=(0, 3, 3, 0))
                for i in range(3):
                    for j in range(3):
                        ax.text(j + 0.5, i + 0.5, f'{p[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                                color='white' if p[i, j] > 0.6 else INK)
                ax.set_aspect(K.CFG['H'] / K.CFG['W'] * 1.0)
            else:
                ax.imshow(p)
            if r == 0:
                ax.set_title(titles[k], fontsize=7)
        name = v[:-4].replace('v_', '')
        name = name if len(name) <= 24 else name[:23] + '\u2026'
        axs[r, 0].set_ylabel(f'{DSN[ds]}\n{why}', fontsize=6.5)
        axs[r, 1].text(0.02, 0.04, name, transform=axs[r, 1].transAxes, fontsize=5.5, color='white')
    cax = axs[-1, 2].inset_axes([0.1, -0.16, 0.8, 0.07])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1); cb.outline.set_linewidth(0.4)
    _save(fig, out, 'fig2_qualitative')


# =============================================================================== Fig. 3 confidence vs magnitude
def _spearman_from_table(t):
    """Spearman rho of two binned variables from their contingency table t [a, b] (mid-ranks of the bins)."""
    t = np.asarray(t, float); n = t.sum()
    ra = np.cumsum(t.sum(1)) - t.sum(1) / 2; rb = np.cumsum(t.sum(0)) - t.sum(0) / 2
    ma = (t.sum(1) * ra).sum() / n; mb = (t.sum(0) * rb).sum() / n
    cov = (t * np.outer(ra - ma, rb - mb)).sum() / n
    va = (t.sum(1) * (ra - ma) ** 2).sum() / n; vb = (t.sum(0) * (rb - mb) ** 2).sum() / n
    return cov / np.sqrt(va * vb)


def fig3(work, out, prots):
    plt = _style()
    from . import analyse as A
    from matplotlib.colors import LogNorm
    panels = []
    for ds in K.DATASETS:
        for bb in K.BACKBONES:
            try:
                F = A.Feats(work, ds, bb)
            except FileNotFoundError:
                continue
            panels.append((ds, bb, np.asarray(F['jh'], np.float64).sum(0)))
    if not panels:
        K.log('  fig3 skipped: no cache'); return
    edges = np.array(K.CFG['MAG_EDGES'][:-1] + [64.0]); mids = np.sqrt(np.maximum(edges[:-1], 0.02) * edges[1:])
    fig, axs = plt.subplots(1, len(panels), figsize=(TWO, 1.75), sharey=True)
    axs = np.atleast_1d(axs)
    stats = {}
    for ax, (ds, bb, jh) in zip(axs, panels):
        dens = jh / jh.sum(1, keepdims=True).clip(1)
        cb = np.linspace(0, 1, K.CFG['C_BINS'] + 1)
        im = ax.pcolormesh(np.r_[0.02, edges[1:]], cb, dens.T + 1e-6, cmap='Blues', norm=LogNorm(1e-3, 1), shading='flat')
        ec = (jh * ((np.arange(K.CFG['C_BINS']) + 0.5) / K.CFG['C_BINS'])).sum(1) / jh.sum(1).clip(1)
        ec = np.where(jh.sum(1) >= 50, ec, np.nan)            # no line where a magnitude bin is (almost) empty
        ax.plot(mids, ec, color=OLD, lw=1.2, label='E[C | magnitude]')
        ax.axvline(K.CFG['SIGMA'], color=INK2, lw=0.5, ls=':')
        ax.set_xscale('log'); ax.set_xlim(0.03, 40)
        rho = _spearman_from_table(jh)
        stats[f'{ds}_{bb}'] = dict(spearman=float(rho))
        ax.set_title(f'{DSN[ds]}, {BBN[bb]}\nSpearman $\\rho$ = {rho:+.2f}')
        ax.set_xlabel('Flow magnitude (px)')
    axs[0].set_ylabel('Confidence C')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.45, -0.3), frameon=False)
    cbar = fig.colorbar(im, ax=list(axs), fraction=0.02, pad=0.01)
    cbar.set_label('P(C | magnitude)', fontsize=6.5); cbar.ax.tick_params(labelsize=6); cbar.outline.set_linewidth(0.4)
    K.save_json(os.path.join(out, 'results', 'fig3_stats.json'), stats)
    _save(fig, out, 'fig3_confidence_magnitude')


# =============================================================================== Fig. 4 main results
def fig4(work, out):
    plt = _style()
    R = _csv(work, 'results.csv')
    if R is None:
        K.log('  fig4 skipped: no results'); return
    R = R[(R.classifier == 'svm') & R.config.isin(X1)]
    S = R.groupby(['dataset', 'backbone', 'config']).acc.agg(['mean', 'std']).reset_index()
    dss = [d for d in K.DATASETS if d in set(S.dataset)]
    fig, axs = plt.subplots(1, len(dss), figsize=(TWO, 2.0), sharey=True)
    axs = np.atleast_1d(axs)
    y = np.arange(len(X1))
    for ax, ds in zip(axs, dss):
        for k, (bb, mk, off) in enumerate((('farneback', 'o', -0.16), ('raft', 's', 0.16))):
            s = S[(S.dataset == ds) & (S.backbone == bb)].set_index('config')
            for i, c in enumerate(X1):
                if c not in s.index:
                    continue
                m, sd = s.loc[c, 'mean'], s.loc[c, 'std']
                col = colour(c)
                ax.errorbar(m, i + off, xerr=0 if np.isnan(sd) else sd, fmt=mk, ms=4.2, color=col, mfc=col if bb == 'raft' else 'white',
                            mew=0.9, elinewidth=0.7, capsize=0)
        base = S[(S.dataset == ds) & (S.config == 'sdmd')]['mean']
        for b in base:
            ax.axvline(b, color=GRID, lw=0.6, zorder=0)
        ax.set_yticks(y); labs = ax.set_yticklabels([LAB[c] for c in X1]); ax.invert_yaxis()
        ax.set_title(DSN[ds]); ax.set_xlabel('Top-1 accuracy (%), mean \u00b1 sd over 3 splits')
        ax.grid(axis='x', color=GRID, lw=0.4)
        if len(labs) > X1.index('tsfA'): labs[X1.index('tsfA')].set_weight('bold')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, label='Farneb\u00e4ck'),
                        Line2D([], [], marker='s', ls='', mfc=INK2, mec=INK2, label='RAFT')],
               loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    _save(fig, out, 'fig4_main_results')


# =============================================================================== Fig. 5 mechanism forest plot
ROWS5 = [('smed', 'sdmd'), ('sgau', 'sdmd'), ('tsf', 'sdmd'), ('tsffull', 'sdmd'), ('sdmd_chat', 'sdmd'),
         ('sdmd_cshuf', 'sdmd'), ('fbA', 'sdmd'), ('tsfA', 'sdmd'), ('tsfA_fb', 'sdmd')]


def fig5(work, out):
    plt = _style()
    B = _csv(work, 'bootstrap.csv')
    if B is None:
        K.log('  fig5 skipped'); return
    B = B[B.classifier == 'svm']
    dss = [d for d in K.DATASETS if d in set(B.dataset)]
    fig, axs = plt.subplots(1, len(dss), figsize=(TWO, 2.2), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dss):
        for i, (a, b) in enumerate(ROWS5):
            for bb, mk, off in (('farneback', 'o', -0.16), ('raft', 's', 0.16)):
                r = B[(B.dataset == ds) & (B.backbone == bb) & (B.a == a) & (B.b == b)]
                if r.empty:
                    continue
                r = r.iloc[0]; col = colour(a)
                ax.errorbar(r['diff'], i + off, xerr=[[r['diff'] - r.ci_low], [r.ci_high - r['diff']]], fmt=mk, ms=4,
                            color=col, mfc=col if bb == 'raft' else 'white', mew=0.9, elinewidth=0.8, capsize=1.5)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(len(ROWS5))); labs = ax.set_yticklabels([LAB[a] for a, _ in ROWS5]); ax.invert_yaxis()
        ax.set_title(DSN[ds]); ax.set_xlabel('Difference vs SDMD (points, 95 % CI)')
        ax.grid(axis='x', color=GRID, lw=0.4)
        if len(labs) > len(ROWS5) - 2: labs[[a for a, _ in ROWS5].index('tsfA')].set_weight('bold')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, label='Farneb\u00e4ck'),
                        Line2D([], [], marker='s', ls='', mfc=INK2, mec=INK2, label='RAFT')],
               loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    _save(fig, out, 'fig5_mechanism')


# =============================================================================== Fig. 6 sensitivity
def fig6(work, out):
    plt = _style()
    R = _csv(work, 'results.csv')
    if R is None:
        K.log('  fig6 skipped'); return
    R = R[(R.classifier == 'svm') & (R.split == 1)]
    pan = [(d, b) for d in K.DATASETS for b in K.BACKBONES if len(R[(R.dataset == d) & (R.backbone == b) & R.config.str.startswith('tsfA_k')])]
    if not pan:
        K.log('  fig6 skipped: no X4 results'); return
    fig = plt.figure(figsize=(TWO, 3.3))
    gs = fig.add_gridspec(2, len(pan), height_ratios=[1, 1.15], hspace=0.75, wspace=0.35)
    cm = _div_cmap()
    sig = K.CFG['SIGMAS']
    vmax = 0.5
    mats = []
    for d, b in pan:
        r = R[(R.dataset == d) & (R.backbone == b)].set_index('config').acc
        m = np.array([[r.get(f'tsfA_k{k}_s{s}', np.nan) - r.get('sdmd', np.nan) for s in sig] for k in K.CFG['KS']])
        mats.append(m); vmax = max(vmax, np.nanmax(np.abs(m)))
    for i, ((d, b), m) in enumerate(zip(pan, mats)):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(m, cmap=cm, vmin=-vmax, vmax=vmax, aspect='auto')
        for a in range(m.shape[0]):
            for c in range(m.shape[1]):
                ax.text(c, a, f'{m[a, c]:+.1f}', ha='center', va='center', fontsize=6.5,
                        color='white' if abs(m[a, c]) > 0.6 * vmax else INK)
        ax.set_xticks(range(len(sig))); ax.set_xticklabels([str(s) for s in sig])
        ax.set_yticks(range(len(K.CFG['KS']))); ax.set_yticklabels([f'k={k}' for k in K.CFG['KS']])
        ax.set_xlabel('$\\sigma_{floor}$ (px)'); ax.set_title(f'{DSN[d]}, {BBN[b]}', fontsize=7)
        for s_ in ax.spines.values():
            s_.set_visible(False)
    cb = fig.colorbar(im, ax=[fig.axes[i] for i in range(len(pan))], fraction=0.015, pad=0.01)
    cb.set_label('TSF-A $-$ SDMD (points)', fontsize=6.5); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
    grids = ['1x1', '2x2', '3x3', '4x4', 'pyr']
    gl = ['1\u00d71', '2\u00d72', '3\u00d73', '4\u00d74', 'Pyramid']
    dss = [d for d in K.DATASETS if d in {p[0] for p in pan}]
    for i, d in enumerate(dss):
        ax = fig.add_subplot(gs[1, 2 * i:2 * i + 2] if len(pan) == 4 else gs[1, i])
        for b, ls in (('farneback', '--'), ('raft', '-')):
            r = R[(R.dataset == d) & (R.backbone == b)].set_index('config').acc
            if r.empty:
                continue
            for desc, col in (('sdmd', GREY), ('tsfA', ACCENT)):
                ys = [r.get(desc if g == '3x3' else f'{desc}_{g}', np.nan) for g in grids]
                ax.plot(range(len(grids)), ys, ls, marker='o', ms=3, lw=1.2, color=col,
                        label=f'{"TSF-A" if desc == "tsfA" else "SDMD"}, {BBN[b]}')
        ax.set_xticks(range(len(grids))); ax.set_xticklabels(gl)
        if i == 0:
            ax.set_ylabel('Accuracy (%)')
        ax.set_title(f'{DSN[d]}: spatial grid (split 1)'); ax.grid(axis='y', color=GRID, lw=0.4)
        if i == len(dss) - 1:
            fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, -0.07), fontsize=6.5)
    _save(fig, out, 'fig6_sensitivity')


# =============================================================================== Fig. 7 when does TSF help
def fig7(work, out):
    plt = _style()
    T = _csv(work, 'tertiles.csv'); D = _csv(work, 'degradation.csv')
    if T is None and D is None:
        K.log('  fig7 skipped'); return
    fig, axs = plt.subplots(1, 2, figsize=(TWO, 2.1), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.3))
    ax = axs[0]
    if T is not None:
        t = T[T['index'] == 'camera_motion']
        keys = [(d, b) for d in K.DATASETS for b in K.BACKBONES if len(t[(t.dataset == d) & (t.backbone == b)])]
        w = 0.8 / max(len(keys), 1)
        shades = [0.45, 1.0, 0.45, 1.0]
        for i, (d, b) in enumerate(keys):
            r = t[(t.dataset == d) & (t.backbone == b)].set_index('tertile').reindex(['low', 'mid', 'high'])
            x = np.arange(3) + (i - (len(keys) - 1) / 2) * w
            ax.errorbar(x, r['diff'], yerr=[r['diff'] - r.ci_low, r.ci_high - r['diff']], fmt='o' if d == 'ucf101' else 's', ms=3.5,
                        color=ACCENT, alpha=shades[i % 4], mfc=ACCENT if b == 'raft' else 'white', elinewidth=0.7, capsize=1.2,
                        label=f'{DSN[d]}, {BBN[b]}')
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(range(3)); ax.set_xticklabels(['Low', 'Middle', 'High'])
        ax.set_xlabel('Camera-motion tertile (test clips)'); ax.set_ylabel('TSF-A $-$ SDMD (points)')
        ax.set_title('(a) Natural flow noise')
        ax.legend(frameon=False, fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.3))
        ax.grid(axis='y', color=GRID, lw=0.4)
    ax = axs[1]
    if D is not None:
        conds = ['clean', 'noise5', 'noise15', 'jpeg30', 'jpeg10', 'shake2', 'shake6', 'drop10', 'drop30']
        cl = ['Clean', 'Noise\n\u03c3=5', 'Noise\n\u03c3=15', 'JPEG\nq=30', 'JPEG\nq=10', 'Shake\n2 px', 'Shake\n6 px', 'Drop\n10 %', 'Drop\n30 %']
        for d, mk, off in (('ucf101', 'o', -0.12), ('hmdb51', 's', 0.12)):
            r = D[(D.dataset == d) & (D.config == 'tsfA')].set_index('condition').reindex(conds)
            if r['diff'].isna().all():
                continue
            ax.errorbar(np.arange(len(conds)) + off, r['diff'], yerr=[r['diff'] - r.ci_low, r.ci_high - r['diff']], fmt=mk, ms=3.5,
                        color=ACCENT, mfc=ACCENT if d == 'ucf101' else 'white', elinewidth=0.7, capsize=1.2, label=DSN[d])
            r2 = D[(D.dataset == d) & (D.config == 'tsf')].set_index('condition').reindex(conds)
            ax.plot(np.arange(len(conds)) + off, r2['diff'], mk, ms=3, color=OLD, mfc='none', mew=0.8,
                    label=f'{DSN[d]}, TSF blend')
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(range(len(conds))); ax.set_xticklabels(cl, fontsize=6)
        ax.set_ylabel('Difference vs SDMD (points)'); ax.set_title('(b) Controlled degradation (Farneb\u00e4ck, split 1 subset)')
        ax.legend(frameon=False, fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.3)); ax.grid(axis='y', color=GRID, lw=0.4)
    _save(fig, out, 'fig7_when_tsf_helps')


# =============================================================================== Fig. 8 per class
def fig8(work, out):
    plt = _style()
    P = _csv(work, 'perclass.csv')
    if P is None or P.empty:
        K.log('  fig8 skipped'); return
    dss = [d for d in K.DATASETS if d in set(P.dataset)]
    fig, axs = plt.subplots(1, len(dss), figsize=(TWO, 3.0))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dss):
        bb = 'raft' if len(P[(P.dataset == ds) & (P.backbone == 'raft')]) else 'farneback'
        p = P[(P.dataset == ds) & (P.backbone == bb)].sort_values('diff')
        sel = pd_concat(p.head(8), p.tail(8))
        y = np.arange(len(sel))
        ax.barh(y, sel['diff'], color=[ACCENT if v > 0 else OLD for v in sel['diff']], height=0.7, edgecolor='white', lw=0.6)
        ax.set_yticks(y); ax.set_yticklabels([c.replace('_', ' ') for c in sel.cls], fontsize=6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(f'{DSN[ds]} ({BBN[bb]}): 8 largest losses and gains'); ax.set_xlabel('TSF-A $-$ SDMD, class accuracy (points)')
        ax.grid(axis='x', color=GRID, lw=0.4)
    fig.tight_layout()
    _save(fig, out, 'fig8_per_class')


def pd_concat(a, b):
    import pandas as pd
    return pd.concat([a, b]).drop_duplicates('cls')


# =============================================================================== Fig. 9 accuracy vs cost
def fig9(work, out):
    plt = _style()
    S = _csv(work, 'speed.csv'); R = _csv(work, 'results.csv')
    if S is None or R is None:
        K.log('  fig9 skipped'); return
    R = R[(R.classifier == 'svm') & R.config.isin(['hoof', 'mbh', 'sdmd', 'tsf', 'tsffull', 'tsfA'])]
    acc = R.groupby(['dataset', 'backbone', 'config']).acc.mean()
    desc = {'hoof': ['HOOF 3x3'], 'mbh': ['MBH 3x3'], 'sdmd': ['SDMD 3x3'], 'tsf': ['TSF blend + SDMD'],
            'tsffull': ['TSF blend + SDMD'], 'tsfA': ['SDMD 3x3', 'TSF-A channel (C + cell means)']}
    dss = [d for d in K.DATASETS if d in set(R.dataset)]
    fig, axs = plt.subplots(1, len(dss), figsize=(TWO, 2.2), gridspec_kw=dict(wspace=0.3))
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dss):
        s = S[S.dataset == ds]
        ax.set_xscale('log')
        ylo, yhi = acc.loc[ds].min(), acc.loc[ds].max(); gap = max(yhi - ylo, 1.0) * 0.08
        allx = []
        for bb, mk in (('farneback', 'o'), ('raft', 's')):
            fl = s[s.stage == f'flow {bb}'].ms
            if fl.empty:
                continue
            pts = []
            for c, parts in desc.items():
                if (ds, bb, c) not in acc.index:
                    continue
                cost = fl.iloc[0] + s[(s.stage.isin(parts)) & (s.backbone == bb)].ms.sum()
                col = colour(c); y0 = acc[(ds, bb, c)]
                ax.plot(cost, y0, mk, ms=4.5, color=col, mfc=col if bb == 'raft' else 'white', mew=0.9, zorder=3)
                pts.append([y0, y0, cost, c]); allx.append(cost)
            if not pts:
                continue
            pts.sort(key=lambda p: p[0])                  # labels in a column right of the group, pushed apart vertically
            for i in range(1, len(pts)):
                pts[i][1] = max(pts[i][1], pts[i - 1][1] + gap)
            sh = (pts[-1][1] - pts[-1][0]) / 2
            for p in pts:
                p[1] -= sh
            left = bb == 'farneback'
            xl = min(p[2] for p in pts) / 1.6 if left else max(p[2] for p in pts) * 1.6
            for y0, yl, x0, c in pts:
                ax.annotate(LAB[c].replace(' (ours)', ''), (x0, y0), xytext=(xl, yl), textcoords='data', fontsize=5.5, va='center',
                            ha='right' if left else 'left', color=INK if c == 'tsfA' else INK2,
                            weight='bold' if c == 'tsfA' else 'normal',
                            arrowprops=dict(arrowstyle='-', lw=0.4, color=GRID, shrinkA=0, shrinkB=2.5))
        if allx:
            ax.set_xlim(min(allx) / 8, max(allx) * 8)
        ax.set_ylim(ylo - 2 * gap, yhi + 2 * gap)
        ax.set_xlabel('ms per frame (flow + descriptor)'); ax.set_ylabel('Accuracy (%)')
        ax.set_title(DSN[ds]); ax.grid(color=GRID, lw=0.4)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, label='Farneb\u00e4ck'),
                        Line2D([], [], marker='s', ls='', mfc=INK2, mec=INK2, label='RAFT')],
               loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    _save(fig, out, 'fig9_accuracy_cost')


# =============================================================================== Fig. 10 protocol
def fig10(work, out):
    plt = _style()
    P = _csv(work, 'protocol.csv')
    if P is None or P.empty:
        K.log('  fig10 skipped'); return
    schemes = ['official_split1', 'group_random', 'clip_random']
    sl = {'official_split1': 'Official split 1', 'group_random': 'Random 70/30,\ngroup-disjoint', 'clip_random': 'Random 70/30,\nclip-level'}
    dss = [d for d in K.DATASETS if d in set(P.dataset)]
    fig, axs = plt.subplots(1, len(dss), figsize=(TWO, 1.8), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, ds in zip(axs, dss):
        p = P[(P.dataset == ds)]
        sc = [s for s in schemes if s in set(p.scheme)]
        x = np.arange(len(sc)); w = 0.18
        k = 0
        for bb in K.BACKBONES:
            for c, col in (('sdmd', GREY), ('tsfA', ACCENT)):
                r = p[(p.backbone == bb) & (p.config == c)].set_index('scheme').reindex(sc).acc
                if r.isna().all():
                    continue
                ax.bar(x + (k - 1.5) * w, r, w * 0.92, color=col, alpha=1.0 if bb == 'raft' else 0.55,
                       label=f'{"TSF-A" if c == "tsfA" else "SDMD"}, {BBN[bb]}', edgecolor='white', lw=0.5)
                k += 1
        ax.set_xticks(x); ax.set_xticklabels([sl[s] for s in sc], fontsize=6.5); ax.set_title(DSN[ds])
        ax.grid(axis='y', color=GRID, lw=0.4)
    axs[0].set_ylabel('Accuracy (%)')
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=6.5, ncol=4, loc='lower center', bbox_to_anchor=(0.5, -0.2))
    _save(fig, out, 'fig10_protocol')


# =============================================================================== tables
def _pm(m, s, bold=False, mark=''):
    t = f'{m:.2f}' + (f' $\\pm$ {s:.2f}' if not np.isnan(s) else '')
    return (f'\\textbf{{{t}}}' if bold else t) + mark


def tables(work, out, prots):
    import pandas as pd
    R = _csv(work, 'results.csv'); B = _csv(work, 'bootstrap.csv')
    td = os.path.join(out, 'tables'); os.makedirs(td, exist_ok=True)
    # Table I: data and protocol
    rows = []
    for ds in K.DATASETS:
        if ds not in prots:
            continue
        for s, sp in prots[ds]['splits'].items():
            rows.append(f'{DSN[ds]} & {s} & {len(prots[ds]["classes"])} & {len(sp["train"]) + len(sp["val"])} & {len(sp["val"])} & {len(sp["test"])} \\\\')
    open(os.path.join(td, 'tab1_protocol.tex'), 'w').write(
        '\\begin{table}[t]\\centering\\caption{Datasets and official splits (clips found and used).}\\label{tab:protocol}\n'
        '\\begin{tabular}{lccccc}\\toprule\nDataset & Split & Classes & Train (incl. val) & Val (BiLSTM) & Test \\\\\\midrule\n'
        + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\end{table}\n')
    if R is None:
        K.log('  tables: results missing'); return
    S = R.groupby(['dataset', 'backbone', 'classifier', 'config']).acc.agg(['mean', 'std']).reset_index()
    cols = [(d, b) for d in K.DATASETS for b in K.BACKBONES if len(S[(S.dataset == d) & (S.backbone == b)])]
    sigset = set()
    if B is not None:
        for r in B.itertuples():
            if r.b == 'sdmd' and r.ci_low > 0:
                sigset.add((r.dataset, r.backbone, r.classifier, r.a))
    lines = []
    for clf, cname in (('svm', 'RBF-SVM'), ('lr', 'Logistic regression'), ('lstm', 'BiLSTM')):
        s = S[S.classifier == clf]
        if s.empty:
            continue
        lines.append(f'\\multicolumn{{{1 + len(cols)}}}{{l}}{{\\textit{{{cname}}}}} \\\\')
        for c in X1 + ['hoofA', 'mbhA']:
            cells = []
            for d, b in cols:
                r = s[(s.dataset == d) & (s.backbone == b) & (s.config == c)]
                if r.empty:
                    cells.append('--'); continue
                best = r['mean'].iloc[0] >= s[(s.dataset == d) & (s.backbone == b) & s.config.isin(X1)]['mean'].max() - 1e-9
                cells.append(_pm(r['mean'].iloc[0], r['std'].iloc[0], best, '$^\\dagger$' if (d, b, clf, c) in sigset else ''))
            lines.append(f'{TLAB[c]} & ' + ' & '.join(cells) + ' \\\\')
        lines.append('\\midrule')
    hdr = ' & '.join(f'{DSN[d]} {BBN[b].replace(chr(228), chr(92) + chr(34) + "a")}' for d, b in cols)
    open(os.path.join(td, 'tab2_main.tex'), 'w').write(
        '\\begin{table*}[t]\\centering\\caption{Top-1 accuracy (\\%, mean $\\pm$ sd over the three official splits). '
        'Bold: best descriptor per column; $^\\dagger$: better than SDMD with a paired-bootstrap 95\\% CI above zero (3 splits pooled).}'
        '\\label{tab:main}\n\\begin{tabular}{l' + 'c' * len(cols) + '}\\toprule\nDescriptor & ' + hdr + ' \\\\\\midrule\n'
        + '\n'.join(lines[:-1]) + '\n\\bottomrule\\end{tabular}\\end{table*}\n')
    if B is not None:
        b = B[B.classifier == 'svm']
        fam = {'X2': 'tab3_confidence_other_descriptors', 'X3': 'tab4_mechanism', 'X12': 'tab7_combinations',
               'X11': 'tab8_deep_features'}
        for f, name in fam.items():
            g = (B[B.classifier == 'x11'] if f == 'X11' else b)
            g = g[g.family == f]
            if g.empty:
                continue
            ls = []
            for (a, bb_), gg in g.groupby(['a', 'b'], sort=False):
                cells = []
                for d, bk in cols:
                    r = gg[(gg.dataset == d) & (gg.backbone == bk)]
                    cells.append('--' if r.empty else (f'{r["diff"].iloc[0]:+.2f} [{r.ci_low.iloc[0]:+.2f}, {r.ci_high.iloc[0]:+.2f}]'
                                                       if not (r.ci_low.iloc[0] > 0) else
                                                       f'\\textbf{{{r["diff"].iloc[0]:+.2f}}} [{r.ci_low.iloc[0]:+.2f}, {r.ci_high.iloc[0]:+.2f}]'))
                ls.append(f'{TLAB.get(a, a)} $-$ {TLAB.get(bb_, bb_)} & ' + ' & '.join(cells) + ' \\\\')
            cap = {'X2': 'Reliability channel added to other descriptors', 'X3': 'Mechanism and controls',
                   'X12': 'Combinations of smoothing, reliability channels and descriptors',
                   'X11': 'Complementarity with a frozen R(2+1)D-18 (Kinetics-400) embedding, logistic regression'}[f]
            cap += (': accuracy difference (points) with paired-bootstrap 95\\% CI, 3 splits pooled'
                    + ('' if f == 'X11' else ', RBF-SVM') + '. Bold: CI above zero.')
            open(os.path.join(td, f'{name}.tex'), 'w').write(
                f'\\begin{{table*}}[t]\\centering\\caption{{{cap}}}\\label{{tab:{f.lower()}}}\n\\begin{{tabular}}{{l' + 'c' * len(cols)
                + '}\\toprule\nComparison & ' + hdr + ' \\\\\\midrule\n' + '\n'.join(ls) + '\n\\bottomrule\\end{tabular}\\end{table*}\n')
    T = _csv(work, 'tertiles.csv'); D = _csv(work, 'degradation.csv')
    ls = []
    if T is not None:
        for r in T[T['index'] == 'camera_motion'].itertuples():
            ls.append(f'{DSN[r.dataset]} & {BBN[r.backbone].replace(chr(228), chr(92) + chr(34) + "a")} & camera motion: {r.tertile} & {r.n} & '
                      f'{r.acc_sdmd:.2f} & {r.acc_tsfA:.2f} & {r.diff:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] \\\\')
    if D is not None:
        for r in D[D.config == 'tsfA'].itertuples():
            ls.append(f'{DSN[r.dataset]} & Farneb\\"ack & {r.condition} & {r.n_test} & {r.acc_sdmd:.2f} & {r.acc:.2f} & '
                      f'{r.diff:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}] \\\\')
    if ls:
        open(os.path.join(td, 'tab5_when_tsf_helps.tex'), 'w').write(
            '\\begin{table}[t]\\centering\\footnotesize\\caption{When does the reliability channel help? TSF-A $-$ SDMD (RBF-SVM).}'
            '\\label{tab:when}\n\\begin{tabular}{llllccc}\\toprule\nDataset & Flow & Condition & $n$ & SDMD & TSF-A & Diff. [95\\% CI] \\\\\\midrule\n'
            + '\n'.join(ls) + '\n\\bottomrule\\end{tabular}\\end{table}\n')
    Sp = _csv(work, 'speed.csv')
    if Sp is not None:
        ls = [f'{DSN.get(r.dataset, r.dataset)} & {r.stage} & {r.device} & {r.ms:.2f} & {r.unit} \\\\' for r in Sp.itertuples()]
        open(os.path.join(td, 'tab6_efficiency.tex'), 'w').write(
            '\\begin{table}[t]\\centering\\footnotesize\\caption{Cost of every stage (240$\\times$320).}\\label{tab:speed}\n'
            '\\begin{tabular}{lllrl}\\toprule\nDataset & Stage & Device & ms & Unit \\\\\\midrule\n' + '\n'.join(ls)
            + '\n\\bottomrule\\end{tabular}\\end{table}\n')
    K.log(f'  tables in {td}')


def run(work, prots, vids=None, only=None):
    out = work
    steps = dict(fig1=lambda: fig1(work, out), fig2=lambda: fig2(work, out, prots, vids), fig3=lambda: fig3(work, out, prots),
                 fig4=lambda: fig4(work, out), fig5=lambda: fig5(work, out), fig6=lambda: fig6(work, out),
                 fig7=lambda: fig7(work, out), fig8=lambda: fig8(work, out), fig9=lambda: fig9(work, out),
                 fig10=lambda: fig10(work, out), tables=lambda: tables(work, out, prots))
    for k, f in steps.items():
        if only and k not in only:
            continue
        try:
            f()
        except Exception as e:
            import traceback
            K.log(f'  {k} FAILED: {type(e).__name__}: {e}')
            traceback.print_exc()
