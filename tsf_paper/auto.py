"""
Four fixed roles that together finish every remaining step of the paper ("Run all", nothing to edit).

  role 1  GPU   deep 0/2 -> fill deep -> X11 -> degrade -> speed -> wait for everything -> summary -> figures -> zip
  role 2  GPU   deep 1/2 -> fill deep -> X11 (reverse) -> degrade (reverse)
  role 3  CPU   X12 -> (wait for the deep cache) -> X11
  role 4  CPU   X12 (reverse) -> (wait for the deep cache) -> X11 (reverse)

Every step is resumable and locked, so a role may be restarted at any time, and finished work is skipped.
"""
import glob, os, time, zipfile

from . import common as K

WAIT = 180            # seconds between checks while waiting for other sessions
MAX_WAIT = 20 * 3600


def _units_done(work, datasets, backbones, kind):
    return all(K.done(os.path.join(work, 'units', f'{ds}_{bb}_s{s}_{kind}'))
               for ds in datasets for bb in backbones for s in K.SPLITS)


def _deg_done(work, datasets):
    from .degrade import CONDS
    return all(K.done(os.path.join(work, 'deg', 'units', f'{ds}_{c}')) for ds in datasets for c in CONDS)


def _speed_done(work):
    return os.path.exists(os.path.join(work, 'results', 'speed.csv'))


def _wait(what, cond):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > MAX_WAIT:
            raise SystemExit(f'menunggu "{what}" lebih dari {MAX_WAIT / 3600:.0f} jam; cek sesi lain lalu jalankan ulang notebook ini')
        K.log(f'menunggu: {what} (dikerjakan sesi lain); cek lagi {WAIT // 60} menit lagi')
        time.sleep(WAIT)


def _status(work, datasets, backbones):
    from .deep import ready
    K.log('STATUS: deep ' + ', '.join(f'{ds} {"OK" if ready(work, ds) else "belum"}' for ds in datasets)
          + ' | ' + ', '.join(f'{k} {"OK" if _units_done(work, datasets, backbones, k) else "belum"}'
                              for k in ('svm', 'lr', 'lstm', 'x11', 'x12'))
          + f' | degrade {"OK" if _deg_done(work, datasets) else "belum"} | speed {"OK" if _speed_done(work) else "belum"}')


def run(role, work, datasets, backbones, prots, vids):
    from . import analyse as A, deep as Dp
    _status(work, datasets, backbones)
    deep_ready = lambda: all(Dp.ready(work, ds) for ds in datasets)

    if role in (1, 2):
        K.log(f'=== peran {role}: fitur deep R(2+1)D-18, shard {role - 1}/2 ===')
        Dp.run(work, datasets, prots, vids, (role - 1, 2), reverse=False)
        K.log('=== membantu sisa fitur deep (klip yang belum ada) ===')
        Dp.run(work, datasets, prots, vids, None, reverse=(role == 1))
        _wait('cache fitur deep', lambda: deep_ready() or all([Dp.consolidate(work, ds, prots[ds]) for ds in datasets]))
        K.log('=== X11: fitur deep + deskriptor ===')
        A.analyse(work, datasets, backbones, prots, ['x11'], reverse=(role == 2))
        K.log('=== X5b: degradasi ===')
        from . import degrade as G
        G.run(work, datasets, prots, vids, reverse=(role == 2))
        if role == 1 and not _speed_done(work):
            K.log('=== X9: kecepatan ===')
            from . import speed as S
            S.run(work, datasets, prots, vids, backbones)
    else:
        K.log(f'=== peran {role}: X12 kombinasi ===')
        A.analyse(work, datasets, backbones, prots, ['x12'], reverse=(role == 4))
        _wait('cache fitur deep (sesi GPU 1 dan 2)', deep_ready)
        K.log('=== X11: fitur deep + deskriptor ===')
        A.analyse(work, datasets, backbones, prots, ['x11'], reverse=(role == 4))

    if role != 1:
        _status(work, datasets, backbones)
        K.log(f'peran {role} SELESAI. Sesi ini boleh ditutup; notebook 1 menyusun ringkasan, gambar dan zip.')
        return

    def all_done():
        return (all(_units_done(work, datasets, backbones, k) for k in ('svm', 'lr', 'lstm', 'x11', 'x12'))
                and _deg_done(work, datasets) and _speed_done(work))
    _wait('semua unit analisis, degradasi dan kecepatan', all_done)
    _status(work, datasets, backbones)
    K.log('=== ringkasan: results.csv, bootstrap.csv, report.md ===')
    A.analyse(work, datasets, backbones, prots, ['svm', 'lr', 'lstm', 'x11', 'x12'])
    from . import degrade as G
    G.summarise(work, datasets)
    K.log('=== gambar dan tabel ===')
    from . import figures as Fg
    Fg.run(work, prots, vids or None, None)
    out = make_zip(work)
    K.log(f'SEMUA SELESAI. Kirim file ini: {out}')
    return out


def make_zip(work):
    out = os.path.join(work, 'hasil_tsf_paper.zip')
    files = (glob.glob(f'{work}/results/*') + glob.glob(f'{work}/tables/*') + glob.glob(f'{work}/figures/*')
             + glob.glob(f'{work}/report.md') + glob.glob(f'{work}/protocol_*.json')
             + glob.glob(f'{work}/units/**/*.json', recursive=True) + glob.glob(f'{work}/deg/units/**/*.json', recursive=True)
             + glob.glob(f'{work}/cache/*/deep_r2p1d/index.json'))
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if os.path.isfile(f):
                z.write(f, os.path.relpath(f, work))
    K.log(f'zip: {len(files)} file -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)')
    return out
