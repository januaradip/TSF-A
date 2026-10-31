"""
Shared settings, data discovery (official splits 1-3 of UCF101 and HMDB51), protocol, locks and atomic saves.

Work folder layout (WORK, e.g. MyDrive/TSF_paper):
    downloads/<ds>/            archives (re-used from MyDrive/TSF_bench/downloads when present)
    protocol_<ds>.json         classes, splits 1-3 (train / val / test clip lists)
    feats/<ds>/<backbone>/<clip>.npz      per-clip descriptors (all variants, float16)
    cache/<ds>/<backbone>/<key>.npy       consolidated arrays [N, T, D] (step check)
    units/...                  predictions of every analysis unit (resumable, locked)
    deg/...                    degradation experiment (X5b)
    results/, tables/, figures/, report.md
"""
import glob, json, os, random, re, socket, subprocess, time, zipfile

import numpy as np

CFG = dict(H=240, W=320, T=25, JS=(-2, -1, 1, 2), KS=(1, 2), SIGMAS=(0.25, 0.5, 1.0), SIGMA=0.5,
           MAG_EDGES=[0.0] + list(np.geomspace(0.05, 32.0, 23)) + [1e9], C_BINS=20,
           SVM_C=10.0, LR_C=1.0, SEEDS=(0, 1, 2), BOOT=2000, GATE=1.0, VAL_FRAC=0.15, SEED=0,
           DEG_N_TRAIN=30, DEG_N_TEST=12, RAFT_BATCH=48, RAFT_ITERS=12,
           MIN_VIDEOS={'ucf101': 13000, 'hmdb51': 6000}, HMDB_MIN_CLASSES=51)
DATASETS = ['ucf101', 'hmdb51']
BACKBONES = ['farneback', 'raft']
SPLITS = [1, 2, 3]
URLS = {
    'ucf101': ['https://www.crcv.ucf.edu/data/UCF101/UCF101.rar',
               'https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip'],
    'hmdb51': ['http://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/hmdb51_org.rar',
               'http://serre-lab.clps.brown.edu/wp-content/uploads/2013/10/test_train_splits.rar'],
}
MIN_ARCHIVE = {'UCF101.rar': 5e9, 'hmdb51_org.rar': 1.5e9, 'test_train_splits.rar': 1e5,
               'UCF101TrainTestSplits-RecognitionTask.zip': 5e4}
DSN_ = {'ucf101': 'UCF101', 'hmdb51': 'HMDB51'}
UCF_RE = re.compile(r'v_.+_g\d\d_c\d\d\.avi$')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save(path, arrays):
    """Atomic npz save (a killed session leaves only a .tmp.npz)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    json.dump(obj, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)


# =============================================================================== locks shared by Colab sessions
STALE = 3 * 3600


def claim(d):
    """True if this session may work on unit folder d (no DONE, no fresh LOCK of another session)."""
    os.makedirs(d, exist_ok=True)
    if os.path.exists(f'{d}/DONE.json'):
        return False
    lk = f'{d}/LOCK'
    me = f'{socket.gethostname()}:{os.getpid()}'
    if os.path.exists(lk):
        try:
            owner = open(lk).read().strip()
        except OSError:
            owner = ''
        if owner != me and time.time() - os.path.getmtime(lk) < STALE:
            return False
    open(lk, 'w').write(me)
    time.sleep(1.0)
    try:
        return open(lk).read().strip() == me
    except OSError:
        return False


def heartbeat(d):
    try:
        os.utime(f'{d}/LOCK')
    except OSError:
        pass


def release(d, done=True, info=None):
    if done:
        save_json(f'{d}/DONE.json', dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), **(info or {})))
    try:
        os.remove(f'{d}/LOCK')
    except OSError:
        pass


def done(d):
    return os.path.exists(f'{d}/DONE.json')


# =============================================================================== data discovery / download
def _sh(cmd):
    log('$ ' + cmd)
    subprocess.run(cmd, shell=True, check=True)


def discover(ds, roots):
    """Videos and the 3 official splits below the given folders -> ({1: {train, test}, 2: ..., 3: ...}, {clip: path})."""
    roots = [r for r in roots if r and os.path.isdir(r)]
    vids = {}
    for r in roots:
        for p in glob.glob(os.path.join(r, '**', '*.avi'), recursive=True):
            vids.setdefault(os.path.basename(p), p)
    splits = {}
    if ds == 'ucf101':
        vids = {k: v for k, v in vids.items() if UCF_RE.match(k)}
        for s in SPLITS:
            tr = [p for r in roots for p in glob.glob(os.path.join(r, '**', f'trainlist0{s}.txt'), recursive=True)]
            te = [p for r in roots for p in glob.glob(os.path.join(r, '**', f'testlist0{s}.txt'), recursive=True)]
            if not tr or not te:
                return None
            cls = lambda line: line.split('/')[0]
            splits[s] = dict(train=[(os.path.basename(l.split()[0]), cls(l)) for l in open(tr[0]).read().split('\n') if l.strip()],
                             test=[(os.path.basename(l.strip()), cls(l)) for l in open(te[0]).read().split('\n') if l.strip()])
        if len(vids) < CFG['MIN_VIDEOS']['ucf101']:
            return None
        return splits, vids
    vids = {k: v for k, v in vids.items() if not UCF_RE.match(k)}
    for s in SPLITS:
        files = [p for r in roots for p in glob.glob(os.path.join(r, '**', f'*_test_split{s}.txt'), recursive=True)]
        if len({os.path.basename(f) for f in files}) < CFG['HMDB_MIN_CLASSES']:
            return None
        tr, te = [], []
        for f in sorted({os.path.basename(f): f for f in files}.values()):
            c = re.sub(rf'_test_split{s}\.txt$', '', os.path.basename(f))
            for l in open(f).read().split('\n'):
                p = l.split()
                if len(p) == 2:
                    (tr if p[1] == '1' else te if p[1] == '2' else []).append((p[0], c))
        splits[s] = dict(train=tr, test=te)
    # names with special characters ([ ] ! ; # & ...) are sometimes changed when the videos are copied (Drive, Windows):
    # match the split-file name to the video file by its letters and digits only
    norm = lambda n: re.sub(r'[^a-z0-9]', '', n.lower())
    by_norm = {}
    for k, p in vids.items():
        by_norm.setdefault(norm(k), []).append(p)
    fixed = 0
    for sp in splits.values():
        for part in sp.values():
            for v, _ in part:
                if v not in vids and len(by_norm.get(norm(v), [])) == 1:
                    vids[v] = by_norm[norm(v)][0]; fixed += 1
    if fixed:
        log(f'hmdb51: {fixed} split entries matched to renamed video files (special characters)')
    if len(vids) < CFG['MIN_VIDEOS']['hmdb51']:
        return None
    return splits, vids


def local_dir(ds, work):
    return f'/content/tsfdata/{ds}' if os.path.isdir('/content') else os.path.join(work, 'data', ds)


def _find_archive(name, ds, work, roots):
    cands = [os.path.join(r, 'downloads', ds, name) for r in [work] + list(roots)]
    for r in roots:                                       # archive anywhere below a root folder (e.g. a pilot folder)
        if r and os.path.isdir(r):
            cands += glob.glob(os.path.join(r, '**', name), recursive=True)
    return next((p for p in cands if os.path.exists(p) and os.path.getsize(p) > MIN_ARCHIVE.get(name, 1e5)), None)


def _extract(ds, archives, local):
    if subprocess.run('which unrar', shell=True, capture_output=True).returncode != 0:
        _sh('apt-get -qq install -y unrar > /dev/null')
    for p in archives:
        if p.endswith('.rar'):
            _sh(f'unrar x -o+ -inul "{p}" "{local}/"')
        elif p.endswith('.zip'):
            zipfile.ZipFile(p).extractall(local)
    for p in glob.glob(os.path.join(local, '**', '*.rar'), recursive=True):      # HMDB51: one rar per class
        _sh(f'unrar x -o+ -inul "{p}" "{os.path.dirname(p)}/"')
    found = discover(ds, [local])
    if not found:
        raise RuntimeError(f'{ds}: videos or split files 1-3 not found after extraction in {local}')
    log(f'{ds}: {len(found[1])} videos and splits 1-3 ready')
    return found


def _copy_local(ds, roots, local, found):
    """Videos found in a Drive folder: copy them (and the split files) to the local disk once per session."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    splits, vids = found
    need = {v for sp in splits.values() for part in sp.values() for v, _ in part}
    vids = {k: p for k, p in vids.items() if k in need}
    os.makedirs(os.path.join(local, 'videos'), exist_ok=True); os.makedirs(os.path.join(local, 'splits'), exist_ok=True)
    pats = ['trainlist0*.txt', 'testlist0*.txt', 'classInd.txt'] if ds == 'ucf101' else ['*_test_split[123].txt']
    for r in roots:
        if r and os.path.isdir(r):
            for pat in pats:
                for p in glob.glob(os.path.join(r, '**', pat), recursive=True):
                    shutil.copy(p, os.path.join(local, 'splits', os.path.basename(p)))
    log(f'{ds}: copying {len(vids)} videos from Drive to the local disk ...')
    def cp(item):
        k, p = item
        q = os.path.join(local, 'videos', k)
        if not (os.path.exists(q) and os.path.getsize(q) == os.path.getsize(p)):
            shutil.copy(p, q)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(cp, vids.items()))
    out = discover(ds, [local])
    if not out:
        raise RuntimeError(f'{ds}: copy to {local} incomplete')
    log(f'{ds}: {len(out[1])} videos and splits 1-3 ready (copied from Drive)')
    return out


def fetch(ds, work, roots=()):
    """Order: (1) already on the local disk, (2) archives on Drive -> unpack, (3) videos in a Drive folder -> copy,
    (4) download (UCF101 server; the old HMDB51 server often returns a web page instead of the file)."""
    local = local_dir(ds, work)
    found = discover(ds, [local])
    if found:
        log(f'{ds}: {len(found[1])} videos and splits 1-3 found')
        return found
    os.makedirs(local, exist_ok=True)
    names = [os.path.basename(u) for u in URLS[ds]]
    archives = [_find_archive(n, ds, work, roots) for n in names]
    if all(archives):
        return _extract(ds, archives, local)
    found = discover(ds, list(roots))
    if found:
        return _copy_local(ds, roots, local, found) if os.path.isdir('/content') else found
    for i, (u, n) in enumerate(zip(URLS[ds], names)):
        if archives[i]:
            continue
        hit = os.path.join(work, 'downloads', ds, n)
        os.makedirs(os.path.dirname(hit), exist_ok=True)
        try:
            _sh(f'wget -q --show-progress --no-check-certificate -c -O "{hit}.part" "{u}" && mv "{hit}.part" "{hit}"')
        except subprocess.CalledProcessError:
            pass
        if not os.path.exists(hit) or os.path.getsize(hit) < MIN_ARCHIVE.get(n, 1e5):
            for p in (hit, hit + '.part'):
                if os.path.exists(p):
                    os.remove(p)                          # an HTML error page saved as .rar
            raise RuntimeError(
                f'{ds}: download of {n} failed (the server returned a web page instead of the file).\n'
                f'  Solution 1: add to ROOTS the Drive folder that already holds the {DSN_[ds]} videos (.avi) and split files 1-3\n'
                f'              (the pilot used /content/drive/MyDrive/SDMD_Research).\n'
                f'  Solution 2: put {", ".join(names)} in {os.path.join(work, "downloads", ds)}/ and run fetch again.')
        archives[i] = hit
    return _extract(ds, archives, local)


def protocol(ds, work, splits, vids):
    """Per split: train / val / test lists of (clip, class) for clips that exist. Validation (BiLSTM early stopping
    only): UCF101 groups 23-25 of the training groups, HMDB51 15 % of the training clips (seed 0)."""
    p = os.path.join(work, f'protocol_{ds}.json')
    if os.path.exists(p):
        old = json.load(open(p))
        n_old = sum(len(x['train']) + len(x['val']) + len(x['test']) for x in old['splits'].values())
        n_new = sum(len([1 for v, _ in sp[part] if v in vids]) for sp in splits.values() for part in ('train', 'test'))
        feats = glob.glob(os.path.join(work, 'feats', ds, '*', '*.npz'))
        if n_new <= n_old or feats:
            if n_new > n_old:
                log(f'{ds}: {n_new - n_old} more clips are available now, but features already exist: protocol kept')
            return old
        log(f'{ds}: protocol rebuilt ({n_new - n_old} more clips available than in the saved protocol)')
    rng = random.Random(CFG['SEED'])
    out = {'classes': sorted({c for s in splits.values() for _, c in s['train']}), 'splits': {}}
    for s, sp in splits.items():
        tr = [(v, c) for v, c in sp['train'] if v in vids]
        te = [(v, c) for v, c in sp['test'] if v in vids]
        if ds == 'ucf101':
            g = lambda v: int(re.search(r'_g(\d\d)_', v).group(1))
            va = [x for x in tr if g(x[0]) >= 23]
            tr = [x for x in tr if g(x[0]) < 23]
            if not va:                                    # split whose training groups do not include 23-25
                gs = sorted({g(v) for v, _ in tr})[-3:]
                va = [x for x in tr if g(x[0]) in gs]
                tr = [x for x in tr if g(x[0]) not in gs]
        else:
            t = sorted(tr); rng.shuffle(t)
            k = int(round(CFG['VAL_FRAC'] * len(t)))
            va, tr = t[:k], t[k:]
        out['splits'][str(s)] = dict(train=sorted(tr), val=sorted(va), test=sorted(te))
    save_json(p, out)
    return out


def all_clips(prot):
    return sorted({v for sp in prot['splits'].values() for part in ('train', 'val', 'test') for v, _ in sp[part]})


def make_backbone(name):
    from . import motion as M
    return M.Farneback() if name == 'farneback' else M.RAFT(batch=CFG['RAFT_BATCH'], iters=CFG['RAFT_ITERS'])


def source_id(ds, clip):
    """Source video of a clip (cluster of the bootstrap): UCF101 group (v_<class>_gNN), HMDB51 file name without the
    trailing clip index. Clips cut from one source video are resampled together."""
    v = os.path.basename(str(clip))
    v = v[:-4] if v.endswith('.avi') else v
    if ds == 'ucf101':
        m = re.match(r'(v_.+_g\d\d)_c\d\d$', v)
        return m.group(1) if m else v
    return re.sub(r'_\d+$', '', v)
