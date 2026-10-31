"""
Complementary experiments requested by the manuscript reviews (October 2026). Nothing here changes the results
that are already in the paper; every experiment is new and resumable.

  X13  Sintel: C against ground-truth flow error (module sintel.py)                                  GPU
  X14  SDMD component ablation (without entropy / magnitude statistics / direction histogram), RBF-SVM,
       official splits 1-3, both datasets and estimators (from the cached descriptors)               CPU
  X15  RBF-SVM tuned per descriptor (C x gamma by 3-fold CV on the training clips), splits 1-3          CPU
  X5c  controlled degradation with stored per-clip predictions -> direct paired tests TSF-A vs TSF blend /
       TSF full under every condition (re-uses the degraded descriptors of X5b; SVM and logistic regression) CPU

Decision rules fixed before the run:
  X14  the entropy term is kept if removing it lowers SDMD by >= 0.5 point with CI > 0 in at least two of the four
       dataset-estimator combinations; otherwise the paper states that it is not needed.
  X15  the main conclusion holds under tuning if tuned TSF-A - tuned SDMD >= 1 point with CI > 0 on both datasets
       for at least one estimator (same rule as the main comparison).
  X5c  'a filter is better under shake' holds if TSF blend - TSF-A > 0 with CI > 0 under both shake levels on UCF101.
"""
import glob, json, os, time, zipfile

import numpy as np

from . import analyse as A
from . import common as K

CMP14 = [('sdmd_noent', 'sdmd'), ('sdmd_nomag', 'sdmd'), ('sdmd_nohist', 'sdmd'), ('sdmd_histonly', 'sdmd'),
         ('tsfA_noent', 'sdmd_noent'), ('tsfA', 'sdmd')]
CMP15 = [('tsfA', 'sdmd'), ('mbhA', 'mbh'), ('tsfA_fb', 'sdmd'), ('mbh_sdmd', 'mbh'), ('mbh_sdmdA_fb', 'mbh_sdmd'),
         ('sdmd', 'hoof')]
DEG_CMP = [('tsfA', 'sdmd'), ('tsf', 'sdmd'), ('tsffull', 'sdmd'), ('tsf', 'tsfA'), ('tsffull', 'tsfA')]


# =============================================================================== units
def run_units(work, datasets, backbones, prots, kinds, reverse=False):
    units = [(ds, bb, s, k) for k in kinds for ds in datasets for bb in backbones for s in K.SPLITS]
    pending = []
    for ds, bb, s, k in (units[::-1] if reverse else units):
        if not os.path.exists(os.path.join(work, 'cache', ds, bb, 'index.json')):
            K.log(f'[skip] {ds} {bb}: no descriptor cache'); continue
        if not A.run_unit(work, ds, bb, s, k, prots[ds]):
            pending.append(f'{ds}_{bb}_s{s}_{k}')
    if pending:
        K.log(f'units of other sessions still running: {pending}')
    return not pending


def units_done(work, datasets, backbones, kinds):
    return all(K.done(os.path.join(work, 'units', f'{ds}_{bb}_s{s}_{k}'))
               for k in kinds for ds in datasets for bb in backbones for s in K.SPLITS)


# =============================================================================== X5c
def deg_paired(work, datasets, prots, vids=None, reverse=False):
    from . import degrade as G
    from . import extract as E
    units = [(ds, c) for ds in datasets for c in G.CONDS]
    pending, bb = [], None
    for ds, cond in (units[::-1] if reverse else units):
        d = os.path.join(work, 'deg', 'paired', f'{ds}_{cond}')
        if K.done(d):
            continue
        if not K.claim(d):
            pending.append(f'{ds}_{cond}'); continue
        try:
            sub = G.subset(prots[ds])
            fd = os.path.join(work, 'deg', 'feats', ds, cond)
            missing = [v for v, _ in sub['train'] + sub['test'] if not os.path.exists(os.path.join(fd, v[:-4] + '.npz'))]
            if missing and vids == 'fetch':
                vids = {}
            if missing and isinstance(vids, dict) and ds not in vids and getattr(K, '_ROOTS', None) is not None:
                K.log(f'  X5c {ds}: {len(missing)} degraded clips must be recomputed; fetching the videos')
                vids[ds] = K.fetch(ds, work, K._ROOTS)[1]
            if missing and not (vids and ds in vids):
                K.log(f'  X5c {ds} {cond}: {len(missing)} degraded clips have no stored descriptor; left to the GPU session')
                K.release(d, done=False); pending.append(f'{ds}_{cond}'); continue
            if missing:
                if bb is None:
                    bb = K.make_backbone('farneback')
                for v in missing:
                    out = E.clip_features(E.read_frames(vids[ds][v], G.transform(cond, v)), bb, keys=G.KEYS)
                    if out is not None:
                        K.save(os.path.join(fd, v[:-4] + '.npz'), out)
                    K.heartbeat(d)
            cid = {c: i for i, c in enumerate(prots[ds]['classes'])}

            def load(items, name):
                X, y, cl = [], [], []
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
                    X.append(a); y.append(cid[c]); cl.append(v)
                return np.stack(X), np.array(y), cl
            res = {}
            for name in ('sdmd', 'tsf', 'tsffull', 'tsfA'):
                Xtr, ytr, _ = load(sub['train'], name)
                Xte, yte, cte = load(sub['test'], name)
                res[f'svm__{name}'] = A.svm(A.pool(Xtr, name), ytr, A.pool(Xte, name)).astype(np.int16)
                res[f'lr__{name}'] = A.logreg(A.pool(Xtr, name), ytr, A.pool(Xte, name)).astype(np.int16)
            K.save(os.path.join(d, 'preds.npz'), dict(y=yte, clips=np.array(cte), n_missing=np.int32(len(missing)), **res))
            K.log(f'  X5c {ds} {cond}: SVM SDMD {(res["svm__sdmd"] == yte).mean() * 100:.1f}, TSF-A '
                  f'{(res["svm__tsfA"] == yte).mean() * 100:.1f}, blend {(res["svm__tsf"] == yte).mean() * 100:.1f}')
            K.release(d)
        except BaseException:
            K.release(d, done=False)
            raise
    if pending:
        K.log(f'X5c units of other sessions still running: {pending}')
    return not pending


def deg_done(work, datasets):
    from . import degrade as G
    return all(K.done(os.path.join(work, 'deg', 'paired', f'{ds}_{c}')) for ds in datasets for c in G.CONDS)


# =============================================================================== summaries
def _pooled(work, datasets, backbones, kind):
    """{(ds, bb): dict(y, pred{name: array})} pooled over splits 1-3, test clips in the same order for every config."""
    out = {}
    for ds in datasets:
        for bb in backbones:
            ys, P, G = [], {}, []
            ok = True
            for s in K.SPLITS:
                u = A._load_unit(work, ds, bb, s, kind)
                base = A._load_unit(work, ds, bb, s, 'svm')
                if u is None or base is None:
                    ok = False; break
                ys.append(u['y'])
                G += [K.source_id(ds, c) for c in u['clips']]
                for n, p in u['pred'].items():
                    P.setdefault(n, []).append(p)
                if kind == 'x14':
                    for n in ('sdmd', 'tsfA'):
                        P.setdefault(n, []).append(base['pred'][n])
            if ok:
                out[(ds, bb)] = dict(y=np.concatenate(ys), groups=np.array(G), pred={n: np.concatenate(v) for n, v in P.items() if len(v) == 3})
    return out


def summarise(work, datasets, backbones, prots):
    import pandas as pd
    res = os.path.join(work, 'results')
    os.makedirs(res, exist_ok=True)
    out = {}
    # X14 and X15
    for kind, cmps in (('x14', CMP14), ('x15', CMP15)):
        rows = []
        for (ds, bb), u in _pooled(work, datasets, backbones, kind).items():
            y = u['y']
            for n, p in u['pred'].items():
                rows.append(dict(kind=kind, dataset=ds, backbone=bb, config=n, label=A.LABEL.get(n, n),
                                 acc=float((p == y).mean() * 100), comparison='', diff=np.nan, ci_low=np.nan, ci_high=np.nan))
            for a, b in cmps:
                if a in u['pred'] and b in u['pred']:
                    d, lo, hi = A.boot(u['pred'][a] == y, u['pred'][b] == y, groups=u['groups'])
                    rows.append(dict(kind=kind, dataset=ds, backbone=bb, config=a, label=A.LABEL.get(a, a), acc=np.nan,
                                     comparison=f'{a} - {b}', diff=d, ci_low=lo, ci_high=hi))
        if kind == 'x15':
            for ds in datasets:
                for bb in backbones:
                    for s in K.SPLITS:
                        dd = os.path.join(work, 'units', f'{ds}_{bb}_s{s}_x15')
                        for p in glob.glob(os.path.join(dd, '*.npz')):
                            if p.endswith('test.npz'):
                                continue
                            z = np.load(p)
                            rows.append(dict(kind='x15_params', dataset=ds, backbone=bb, config=os.path.basename(p)[:-4],
                                             split=s, C=float(z['C']), gamma_factor=float(z['gamma_factor']),
                                             cv_acc=float(z['cv_acc']) * 100, cv_acc_default=float(z['cv_acc_default']) * 100))
        D = pd.DataFrame(rows)
        D.to_csv(os.path.join(res, f'{kind}_results.csv'), index=False)
        out[kind] = D
    # X5c
    from . import degrade as G
    rows = []
    for ds in datasets:
        for c in G.CONDS:
            p = os.path.join(work, 'deg', 'paired', f'{ds}_{c}', 'preds.npz')
            if not os.path.exists(p):
                continue
            z = np.load(p)
            y = z['y']
            for clf in ('svm', 'lr'):
                for a, b in DEG_CMP:
                    pa, pb = z[f'{clf}__{a}'], z[f'{clf}__{b}']
                    d, lo, hi = A.boot(pa == y, pb == y)
                    rows.append(dict(dataset=ds, condition=c, classifier=clf, comparison=f'{a} - {b}', acc_a=float((pa == y).mean() * 100),
                                     acc_b=float((pb == y).mean() * 100), diff=d, ci_low=lo, ci_high=hi,
                                     mcnemar_p=A.mcnemar(pa == y, pb == y), n_test=int(len(y)), n_missing=int(z['n_missing'])))
    out['x5c'] = pd.DataFrame(rows)
    out['x5c'].to_csv(os.path.join(res, 'degradation_paired.csv'), index=False)
    # X13
    from . import sintel as S
    if glob.glob(os.path.join(work, 'sintel', '*', '*', '*.npz')):
        R, Cu, Cl = S.analyse(work)
        S.figure(work, Cu, R)
        out['x13'] = (R, Cu, Cl)
    rep = report(out)
    open(os.path.join(work, 'report_extra.md'), 'w').write(rep)
    return rep


def _f(x, nd=2):
    return '-' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:+.{nd}f}'


def report(out):
    L = ['# Complementary experiments X13, X14, X15, X5c\n']
    dn = lambda ds, bb: f'{"UCF101" if ds == "ucf101" else "HMDB51"} / {"Farneback" if bb == "farneback" else "RAFT"}'
    if 'x13' in out:
        from . import sintel as S
        R, Cu, Cl = out['x13']
        L += ['## X13 Sintel: C against ground-truth flow error (240 x 320, EPE > 1 px = bad pixel)\n',
              '| Estimator | Pass | Score | AUROC bad | AUROC within magnitude deciles | AUROC occluded | Spearman with EPE |',
              '|---|---|---|---|---|---|---|']
        for r in R[~R.score.str.startswith(('grouped', 'gain'))].itertuples():
            L.append(f'| {r.backbone} | {r.pass_} | {r.score} | {r.auroc_bad:.3f} | {r.auroc_bad_strat:.3f} | '
                     f'{r.auroc_occ:.3f} | {r.spearman_epe:+.3f} |')
        L += ['\n**Grouped logistic models (leave-sequences-out AUROC) and gains (bootstrap over sequences)**\n',
              '| Estimator | Pass | Model / gain | AUROC or gain | 95 % CI |', '|---|---|---|---|---|']
        for r in R[R.score.str.startswith(('grouped', 'gain'))].itertuples():
            ci = f'[{r.ci_low:+.3f}, {r.ci_high:+.3f}]' if r.score.startswith('gain') else ''
            L.append(f'| {r.backbone} | {r.pass_} | {r.score} | {r.auroc_bad:.3f} | {ci} |')
        L += ['\n**Cell level (3 x 3 cell means, what the descriptor sees)**\n',
              '| Estimator | Pass | Cells | rho(C, EPE) | partial rho(C, EPE given magnitude) | rho(C_fb, EPE) | partial rho(C_fb) | rho(magnitude, EPE) |',
              '|---|---|---|---|---|---|---|---|']
        for r in Cl.itertuples():
            L.append(f'| {r.backbone} | {r.pass_} | {r.cells} | {r.spearman_C_epe:+.3f} | {r.partial_C_epe_given_mag:+.3f} | '
                     f'{r.spearman_Cfb_epe:+.3f} | {r.partial_Cfb_epe_given_mag:+.3f} | {r.spearman_mag_epe:+.3f} |')
        dec = S.decision(R)
        L += ['\n**Decision (rule fixed before the run; final pass)**: '] + [
            f'- {b}: AUROC {v["auroc"]:.3f}, gain of C over magnitude {v["gain"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}] -> '
            + ('**C VALIDATED as a reliability measure**' if v['ok'] else '**not validated**') for b, v in dec.items()]
    for kind, title in (('x14', 'X14 SDMD component ablation (RBF-SVM, splits 1-3 pooled)'),
                        ('x15', 'X15 RBF-SVM tuned per descriptor (C x gamma, 3-fold CV on training)')):
        D = out.get(kind)
        if D is None or D.empty:
            continue
        L += [f'\n## {title}\n', '| Dataset / flow | Configuration | Accuracy (%) |', '|---|---|---|']
        for r in D[(D.kind == kind) & (D.comparison == '')].itertuples():
            L.append(f'| {dn(r.dataset, r.backbone)} | {r.label} | {r.acc:.2f} |')
        L += ['\n| Dataset / flow | Comparison | Difference | 95 % CI |', '|---|---|---|---|']
        for r in D[(D.kind == kind) & (D.comparison != '')].itertuples():
            L.append(f'| {dn(r.dataset, r.backbone)} | {r.comparison} | {_f(r.diff)} | [{_f(r.ci_low)}, {_f(r.ci_high)}] |')
        if kind == 'x14':
            c = D[D.comparison == 'sdmd_noent - sdmd']
            n = int(((c['diff'] <= -0.5) & (c.ci_high < 0)).sum())
            L.append(f'\n**Decision X14**: removing the entropy lowers SDMD significantly by >= 0.5 point in {n} of {len(c)} '
                     f'combinations -> ' + ('**entropy kept**' if n >= (2 if len(c) >= 4 else 1) else '**entropy not needed (state in the paper)**'))
        else:
            P = D[D.kind == 'x15_params']
            if not P.empty:
                g = P.groupby(['config']).agg(C=('C', lambda x: ', '.join(f'{v:g}' for v in sorted(set(x)))),
                                              gamma=('gamma_factor', lambda x: ', '.join(f'{v:g}' for v in sorted(set(x)))),
                                              cv=('cv_acc', 'mean'), cv0=('cv_acc_default', 'mean'))
                L += ['\n| Configuration | chosen C | chosen gamma factor | CV acc tuned | CV acc default |', '|---|---|---|---|---|']
                for n_, r in g.iterrows():
                    L.append(f'| {A.LABEL.get(n_, n_)} | {r.C} | {r.gamma} | {r.cv:.1f} | {r.cv0:.1f} |')
            c = D[D.comparison == 'tsfA - sdmd']
            ok = {}
            for r in c.itertuples():
                ok.setdefault(r.backbone, {})[r.dataset] = r.diff >= 1 and r.ci_low > 0
            win = [b for b, v in ok.items() if len(v) == 2 and all(v.values())]
            L.append('\n**Decision X15**: ' + (f'tuned TSF-A - tuned SDMD meets the rule with {", ".join(win)} -> **main conclusion holds under tuning**'
                                               if win else '**the rule is not met under tuning** (report in the paper)'))
    D = out.get('x5c')
    if D is not None and not D.empty:
        L += ['\n## X5c Controlled degradation, direct paired comparisons (subset of split 1, Farneback)\n',
              '| Dataset | Condition | Classifier | Comparison | A (%) | B (%) | A - B | 95 % CI | McNemar p |',
              '|---|---|---|---|---|---|---|---|---|']
        for r in D.itertuples():
            L.append(f'| {r.dataset} | {r.condition} | {r.classifier} | {r.comparison} | {r.acc_a:.1f} | {r.acc_b:.1f} | '
                     f'{r.diff:+.2f} | [{r.ci_low:+.2f}, {r.ci_high:+.2f}] | {r.mcnemar_p:.3g} |')
        s = D[(D.dataset == 'ucf101') & (D.classifier == 'svm') & (D.comparison == 'tsf - tsfA') & D.condition.str.startswith('shake')]
        ok = len(s) == 2 and bool((s.ci_low > 0).all())
        L.append('\n**Decision X5c**: TSF blend - TSF-A under shake (UCF101, SVM): '
                 + '; '.join(f'{r.condition} {r.diff:+.2f} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]' for r in s.itertuples())
                 + (' -> **filter better under shake confirmed**' if ok else ' -> **not confirmed by a direct test**'))
        if int(D.n_missing.max()) > 0:
            L.append(f'\nNote: up to {int(D.n_missing.max())} degraded clips per condition had no stored descriptor and were skipped.')
    return '\n'.join(L) + '\n'


def pack(work):
    z = os.path.join(work, 'hasil_tsf_extra.zip')
    files = (glob.glob(os.path.join(work, 'results', 'x1[45]_results.csv')) + glob.glob(os.path.join(work, 'results', 'sintel_*.csv'))
             + glob.glob(os.path.join(work, 'results', 'degradation_paired.csv')) + glob.glob(os.path.join(work, 'figures', 'fig11_sintel.*'))
             + [os.path.join(work, 'report_extra.md')]
             + glob.glob(os.path.join(work, 'units', '*_x1[45]', '*.npz')) + glob.glob(os.path.join(work, 'deg', 'paired', '*', 'preds.npz')))
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in files:
            if os.path.isfile(p):
                f.write(p, os.path.relpath(p, work))
    K.log(f'{len(files)} files -> {z}')
    return z


# =============================================================================== orchestration (2 sessions)
WAIT, MAX_WAIT = 180, 20 * 3600


def auto(role, work, datasets, backbones, prots, vids, roots=()):
    """role 1 (GPU): X13 Sintel -> X5c -> X15 -> X14 -> wait -> summary + zip.  role 2 (CPU): X15, X14, X5c reversed."""
    from . import sintel as S
    rev = role == 2
    K._ROOTS = list(roots) if role == 1 else None
    vids = dict(vids or {})
    if role == 1:
        K.log('=== X13: Sintel (C against ground-truth flow error) ===')
        S.run(work, roots, backbones)
    K.log('=== X5c: degradation, per-clip predictions ===')
    deg_paired(work, datasets, prots, vids if role == 1 else None, reverse=rev)
    K.log('=== X15: RBF-SVM tuned per descriptor ===')
    run_units(work, datasets, backbones, prots, ['x15'], reverse=rev)
    K.log('=== X14: SDMD component ablation ===')
    run_units(work, datasets, backbones, prots, ['x14'], reverse=rev)
    if role == 2:
        deg_paired(work, datasets, prots, None, reverse=False)
        K.log('peran 2 SELESAI. Sesi ini boleh ditutup; notebook 1 menyusun laporan dan zip.')
        return None
    t0 = time.time()
    while True:
        S.run(work, roots, backbones)
        deg_paired(work, datasets, prots, vids)
        run_units(work, datasets, backbones, prots, ['x15', 'x14'])
        ready = (K.done(os.path.join(work, 'sintel', 'unit')) and deg_done(work, datasets)
                 and units_done(work, datasets, backbones, ['x14', 'x15']))
        if ready:
            break
        if time.time() - t0 > MAX_WAIT:
            raise SystemExit('menunggu sesi lain terlalu lama; jalankan ulang notebook ini nanti')
        K.log(f'menunggu bagian sesi lain; cek lagi {WAIT // 60} menit lagi')
        time.sleep(WAIT)
    rep = summarise(work, datasets, backbones, prots)
    pack(work)
    return rep


# =============================================================================== audit (review round 3, CPU session)
def audit(work, datasets, backbones, prots, vids):
    """(1) X9b: descriptor stages timed on the CPU (Farneback flow), results/speed_cpu.csv.
    (2) every bootstrap CI recomputed with whole source videos resampled (UCF101 groups, HMDB51 source files);
        the earlier i.i.d. CIs are kept as results/bootstrap_iid.csv. (3) report + hasil_tsf_audit.zip."""
    import shutil
    from . import analyse as A, speed as SP
    res = os.path.join(work, 'results')
    if not os.path.exists(os.path.join(res, 'speed_cpu.csv')):
        K.log('=== X9b: descriptor stages on the CPU ===')
        import torch
        torch.set_num_threads(os.cpu_count() or 1)
        SP.run(work, datasets, prots, vids, ['farneback'], out='speed_cpu.csv')
    K.log('=== bootstrap per source video (all comparisons) ===')
    if os.path.exists(os.path.join(res, 'bootstrap.csv')) and not os.path.exists(os.path.join(res, 'bootstrap_iid.csv')):
        shutil.copy(os.path.join(res, 'bootstrap.csv'), os.path.join(res, 'bootstrap_iid.csv'))
    A.summarise(work, datasets, backbones, prots, ('svm', 'lr', 'lstm', 'x11'))
    rep = summarise(work, datasets, backbones, prots)
    z = os.path.join(work, 'hasil_tsf_audit.zip')
    files = glob.glob(os.path.join(res, '*.csv')) + glob.glob(os.path.join(res, '*.json')) + \
        [os.path.join(work, 'report.md'), os.path.join(work, 'report_extra.md')]
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for p in files:
            if os.path.isfile(p):
                f.write(p, os.path.relpath(p, work))
    K.log(f'{len(files)} files -> {z}')
    return rep


def tertiles(work, datasets, backbones):
    """X5a again with the bootstrap over whole source videos; writes results/tertiles.csv (old file kept as tertiles_iid.csv)
    and packs hasil_tsf_tertiles.zip. Needs only the stored predictions and the feature cache, no videos."""
    import shutil, zipfile
    res = os.path.join(work, 'results')
    old = os.path.join(res, 'tertiles.csv')
    if os.path.exists(old) and not os.path.exists(os.path.join(res, 'tertiles_iid.csv')):
        shutil.copy(old, os.path.join(res, 'tertiles_iid.csv'))
    U = {}
    for ds in datasets:
        for bb in backbones:
            for s in K.SPLITS:
                u = A._load_unit(work, ds, bb, s, 'svm')
                if u is not None:
                    U[(ds, bb, 'svm', s)] = u
    K.log(f'tertiles: {len(U)} SVM units')
    T = A._tertiles(work, datasets, backbones, U)
    print(T.round(2).to_string(index=False))
    out = os.path.join(work, 'hasil_tsf_tertiles.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('tertiles.csv', 'tertiles_iid.csv'):
            p = os.path.join(res, f)
            if os.path.exists(p):
                z.write(p, f'results/{f}')
    K.log(f'-> {out}')
    return out
