#!/usr/bin/env python
"""
TSF-A paper: full evaluation on UCF101 and HMDB51 (official splits 1-3, 240 x 320, 25 positions).

    python run_paper.py --work WORK --step fetch                     # find / download videos and splits 1-3
    python run_paper.py --work WORK --step extract --backbones raft --shard 0/4   # descriptors (resumable)
    python run_paper.py --work WORK --step check                     # verify files, build cache, re-computation test
    python run_paper.py --work WORK --step analyse [--kinds svm lr lstm] [--reverse]
    python run_paper.py --work WORK --step deep [--shard 0/2]        # X11: R(2+1)D-18 clip embeddings (GPU)
    python run_paper.py --work WORK --step analyse --kinds x11 x12   # X11 (deep + descriptors), X12 (combinations)
    python run_paper.py --work WORK --step degrade [--reverse]       # X5b
    python run_paper.py --work WORK --step speed                     # X9
    python run_paper.py --work WORK --step figures                   # all figures and LaTeX tables
    python run_paper.py --work WORK --step extra --role 1|2           # X13 Sintel, X14, X15, X5c (reviews)
    python run_paper.py --work WORK --step status                    # progress of every step
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    from tsf_paper import common as K
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', required=True)
    ap.add_argument('--roots', nargs='*', default=[])
    ap.add_argument('--datasets', nargs='*', default=K.DATASETS)
    ap.add_argument('--backbones', nargs='*', default=K.BACKBONES)
    ap.add_argument('--step', required=True, choices=['fetch', 'extract', 'check', 'deep', 'auto', 'extra', 'audit', 'tertiles', 'analyse', 'degrade', 'speed', 'figures', 'status'])
    ap.add_argument('--shard')
    ap.add_argument('--reverse', action='store_true')
    ap.add_argument('--kinds', nargs='*', default=['svm', 'lr', 'lstm'])
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--role', type=int, choices=[1, 2, 3, 4])
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    need_videos = a.step in ('fetch', 'extract', 'check', 'deep', 'degrade', 'speed', 'figures', 'audit') or (a.step == 'auto' and a.role in (1, 2))
    prots, vids = {}, {}
    for ds in a.datasets:
        p = os.path.join(a.work, f'protocol_{ds}.json')
        if need_videos or not os.path.exists(p):
            try:
                splits, v = K.fetch(ds, a.work, a.roots)
            except Exception as e:
                if a.step in ('figures', 'status') and os.path.exists(p):
                    K.log(f'{ds}: videos not available here ({e}); continuing without them')
                    prots[ds] = json.load(open(p)); continue
                raise
            vids[ds] = v
            prots[ds] = K.protocol(ds, a.work, splits, v)
        else:
            prots[ds] = json.load(open(p))
        sp = prots[ds]['splits']
        K.log(f'{ds}: {len(prots[ds]["classes"])} classes; ' + '; '.join(
            f'split {s}: train {len(x["train"])}, val {len(x["val"])}, test {len(x["test"])}' for s, x in sp.items()))
    sh = tuple(int(x) for x in a.shard.split('/')) if a.shard else None
    if a.step == 'extract':
        from tsf_paper import extract as E
        for ds in a.datasets:
            E.extract(ds, a.work, prots[ds], vids[ds], a.backbones, sh, a.reverse)
    elif a.step == 'check':
        from tsf_paper import extract as E
        for ds in a.datasets:
            E.check(ds, a.work, prots[ds], a.backbones, vids=vids.get(ds))
    elif a.step == 'auto':
        from tsf_paper import auto as Au
        Au.run(a.role, a.work, a.datasets, a.backbones, prots, vids)
    elif a.step == 'audit':
        from tsf_paper import extra as X
        print(X.audit(a.work, a.datasets, a.backbones, prots, vids))
    elif a.step == 'extra':
        from tsf_paper import extra as X
        r = X.auto(a.role or 1, a.work, a.datasets, a.backbones, prots, vids, a.roots)
        if r:
            print(r)
    elif a.step == 'deep':
        from tsf_paper import deep as Dp
        Dp.run(a.work, a.datasets, prots, vids, sh, a.reverse)
    elif a.step == 'tertiles':
        from tsf_paper import extra as X
        X.tertiles(a.work, a.datasets, a.backbones)
    elif a.step == 'analyse':
        from tsf_paper import analyse as A
        r = A.analyse(a.work, a.datasets, a.backbones, prots, a.kinds, a.reverse)
        if r:
            print(r)
    elif a.step == 'degrade':
        from tsf_paper import degrade as G
        r = G.run(a.work, a.datasets, prots, vids, reverse=a.reverse)
        if r is not None:
            print(r.to_string(index=False))
    elif a.step == 'speed':
        from tsf_paper import speed as S
        S.run(a.work, a.datasets, prots, vids, a.backbones)
    elif a.step == 'figures':
        from tsf_paper import figures as Fg
        Fg.run(a.work, prots, vids or None, a.only)
    elif a.step == 'status':
        status(a.work, a.datasets, a.backbones, prots, a.kinds)


def status(work, datasets, backbones, prots, kinds):
    import time
    from tsf_paper import common as K, analyse as A, degrade as G
    print('=== Ekstraksi (feats) ===')
    for ds in datasets:
        n = len(K.all_clips(prots[ds]))
        for b in backbones:
            fs = glob.glob(os.path.join(work, 'feats', ds, b, '*.npz'))
            fs = [f for f in fs if not f.endswith('.tmp.npz')]
            last = max((os.path.getmtime(f) for f in fs), default=0)
            ago = f'file terakhir {(time.time() - last) / 60:.0f} mnt lalu' if last else 'belum ada'
            cache = 'cache OK' if os.path.exists(os.path.join(work, 'cache', ds, b, 'index.json')) else 'cache belum (jalankan check)'
            print(f'{ds:7} {b:9} {len(fs):5d}/{n} [{"#" * int(30 * len(fs) / max(n, 1)):<30}] {ago}; {cache}')
    print('\n=== Fitur deep R(2+1)D-18 (X11) ===')
    for ds in datasets:
        n = len(K.all_clips(prots[ds]))
        fs = [f for f in glob.glob(os.path.join(work, 'feats', ds, 'deep_r2p1d', '*.npz')) if not f.endswith('.tmp.npz')]
        cache = 'cache OK' if os.path.exists(os.path.join(work, 'cache', ds, 'deep_r2p1d', 'index.json')) else 'cache belum'
        print(f'{ds:7} {len(fs):5d}/{n} [{"#" * int(30 * len(fs) / max(n, 1)):<30}] {cache}')
    print('\n=== Analisis (unit) ===')
    tot = don = 0
    for kind in kinds:
        for ds in datasets:
            for b in backbones:
                for s in K.SPLITS:
                    d = os.path.join(work, 'units', f'{ds}_{b}_s{s}_{kind}')
                    tot += 1
                    st = 'SELESAI' if K.done(d) else ('jalan' if os.path.exists(f'{d}/LOCK') else 'belum')
                    don += st == 'SELESAI'
                    n = len([f for f in glob.glob(f'{d}/*.npz') if not f.endswith('test.npz')])
                    if st != 'SELESAI':
                        print(f'  {ds} {b} split {s} {kind}: {st} ({n}/{len(A.unit_configs(kind, s))} konfigurasi)')
    print(f'  {don}/{tot} unit selesai')
    print('\n=== Degradasi (X5b) ===')
    dd = [c for ds in datasets for c in G.CONDS if K.done(os.path.join(work, 'deg', 'units', f'{ds}_{c}'))]
    print(f'  {len(dd)}/{len(datasets) * len(G.CONDS)} kondisi selesai')
    print('\n=== Hasil ===')
    for f in ('results/results.csv', 'results/bootstrap.csv', 'results/degradation.csv', 'results/speed.csv', 'report.md'):
        print(f'  {"ada  " if os.path.exists(os.path.join(work, f)) else "BELUM"} {f}')
    print(f'  gambar: {len(glob.glob(os.path.join(work, "figures", "*.pdf")))} pdf; tabel: {len(glob.glob(os.path.join(work, "tables", "*.tex")))} tex')


if __name__ == '__main__':
    main()
