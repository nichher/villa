"""lockbench.py ROOT TOOLS OUT PAR WORKERS SCROLL JOB JOBS : Ceres and the direct solver with the merger lock (RULES_LOCK.md); one share of the start points. Resumes: every finished run is one line in OUT/runs.jsonl"""
import os, sys, re, io, json, time, random, subprocess, hashlib, threading, shutil, urllib.request, urllib.parse
os.environ.setdefault('W', '/workspace')
import multiprocessing, numpy as np, concurrent.futures as cf
from pathlib import Path
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from PIL import Image
import trace as TR, trace9 as T9, geom, follow

Image.MAX_IMAGE_PIXELS = None
ROOT, TOOLS, OUT = map(Path, sys.argv[1:4]); PAR = int(sys.argv[4]); (OUT / 'surf').mkdir(parents=True, exist_ok=True); S3 = TR.S3
SCROLL, JOB, JOBS = sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
SC = {k: v for k, v in {'0211': ('20250821151803', 9.362), '0841': ('20250821151531', 9.366)}.items() if k == SCROLL}
SEG = {'0211': {'lines123': '20261028201525-crop1711-lines123-v9'}, '0841': {'w00': '20260220213127-w00', 'grown1': '20260220214732-auto_grown_20260220144552896', 'grown2': '20260221022814-auto_grown_20260220174252405'}}[SCROLL]
BAND, INNER = 3600, 1100          # height of the box that is read; seeds keep this distance from its sides (50 rounds reach 1000 voxels)
key = lambda s: f'PHerc{s}/representations/predictions/surfaces/{SC[s][0]}-surface-20260413222639-surface-m7-L0-th0.2'
JE = {'LD_PRELOAD': '/usr/lib/x86_64-linux-gnu/libjemalloc.so.2'}; DI = {'local_solver': 'direct'}
LK = {'merger_lock_enable': True}
PROG = {'ceres+lock': ('new', {}, LK), 'direct+lock': ('new', {}, {**DI, **LK}), 'ceres': ('new', {}, {}), 'direct': ('new', {}, DI), 'before: direct': ('prev', {}, DI), 'before: ceres+lock': ('prev', {}, LK)}
say = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
def web(u):
    for a in range(8):
        try: return urllib.request.urlopen(u, timeout=60).read()
        except OSError: time.sleep(1.6 ** a)
    raise RuntimeError('net')
g = lambda k: web(S3 + urllib.parse.quote(k))

def mesh(seg):
    """a published text surface of PHerc1447 in the voxels of the 8.64 um scan"""
    f = ROOT / f'{seg}.npz'
    if not f.exists():
        import tifffile
        x = web(S3 + '?' + urllib.parse.urlencode({'list-type': 2, 'max-keys': 1000, 'prefix': f'PHerc{SCROLL}/segments/{SEG[seg]}/mesh/'})).decode()
        b = [k[:-5] for k in re.findall('<Key>([^<]+)</Key>', x) if k.endswith('/x.tif') and f'-on-{SC[SCROLL][0]}-' in k][0]
        np.savez_compressed(f, X=np.stack([tifffile.imread(io.BytesIO(g(f'{b}{a}.tif'))) for a in 'xyz'], -1).astype('f4'))
    X = np.load(f)['X'].astype(float); return X, (X > 0).all(-1)

def fine(X, v):
    """the surface every 4 voxels, normals, and which points are not at its rim"""
    P, ok = follow.up(X, v); n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); l = np.linalg.norm(n, axis=-1); ok &= np.isfinite(l) & (l > 1e-6)
    return P[ok], n[ok] / l[ok][:, None], binary_erosion(ok, iterations=2)[ok]

def prepare():
    ME = {s: mesh(s) for s in SEG}; allz = np.concatenate([X[v][:, 2] for X, v in ME.values()]); box = {}
    for s in SC:
        sh = json.loads(g(key(s) + '.zarr/0/.zarray'))['shape']; mid = int(np.median(allz)); lo = min(max(mid - BAND // 2, 0), sh[0] - 1 - BAND)
        box[s] = [[lo, lo + BAND], [0, sh[1] - 1], [0, sh[2] - 1]]
        for t in range(6):
            try: T9.fetch(key(s), box[s], ROOT / s); break
            except Exception as e: say('fetch again', s, repr(e)[:80]); time.sleep(20)
    M = {s: TR.Mask(ROOT / s / 'v.zarr') for s in SC}; f = OUT / 'seeds.json'
    if f.exists(): return json.load(open(f)), box, M, ME
    S = []; r = np.random.default_rng(20261228)
    for s in SC:                                       # 30 random voxels of the surface prediction, no quality filter
        (a, b), (c, d), (e, h) = box[s]; n = 0
        while n < 30:
            q = np.stack([r.integers(a + INNER, b - INNER, 4000), r.integers(INNER, d - INNER, 4000), r.integers(INNER, h - INNER, 4000)], 1)
            for p in q[M[s].at(q)][:30 - n]: S.append(dict(s=s, zyx=p.tolist(), kind='random')); n += 1
    a, b = box[SCROLL][0]
    for k, (X, v) in ME.items():                       # 10 random points of each published surface
        ii = np.argwhere(v & (X[..., 2] > a + INNER) & (X[..., 2] < b - INNER)); n = 0
        for j in r.permutation(len(ii)):
            q = TR.snap(M[SCROLL], X[tuple(ii[j])][::-1], 4)
            if q is None or not all(INNER < q[t] < box[SCROLL][t][1] - INNER for t in (1, 2)): continue
            S.append(dict(s=SCROLL, zyx=[int(x) for x in q], kind=k)); n += 1
            if n == 30 // len(ME): break
    for i, x in enumerate(S): x['i'] = i
    json.dump(S, open(f, 'w')); say('seeds', len(S)); return S, box, M, ME

_M, _T = {}, {}
def post(x, d, seed):
    """measures of one finished run, in a process of its own"""
    from functools import lru_cache
    d = Path(d); sc, um = x['s'], SC[x['s']][1]; F = sorted(d.rglob('x.tif'))
    try:
        if F:
            X = np.stack([np.asarray(Image.open(F[0].parent / f'{a}.tif')) for a in 'xyz']); x['sha'] = hashlib.sha256(X.tobytes()).hexdigest()[:16]; X = X.transpose(1, 2, 0).astype(float); v = X[..., 0] > 0; x['area'] = float((v[:-1, :-1] & v[1:, 1:]).sum() * (20 * um * 1e-4) ** 2)
            if x['part'] in ('A', 'C'):
                np.savez_compressed(OUT / 'surf' / f"{x['t']}.npz", X=X.astype('f4'))
                if x['kind'] in SEG:           # offset along the normal of the published surface, where that surface lies above or below
                    if x['kind'] not in _T: P, n, _ = fine(*mesh(x['kind'])); _T[x['kind']] = (cKDTree(P), P, n)
                    T, P, N = _T[x['kind']]; y = fine(X, v)[0]; e, j = T.query(y, distance_upper_bound=120); k = np.isfinite(e); D = abs(((y[k] - P[j[k]]) * N[j[k]]).sum(1)); k2 = np.sqrt(np.maximum(e[k] ** 2 - D ** 2, 0)) < 10
                    x.update(same=int((D[k2] <= 6).sum()), wrong=int((D[k2] > 10).sum()), between=int(((D[k2] > 6) & (D[k2] <= 10)).sum()), off=int(len(y) - k2.sum()))
                if sc not in _M: _M[sc] = TR.Mask(ROOT / sc / 'v.zarr'); _M[sc].get = lru_cache(130)(_M[sc]._get)
                Q = geom.followed(_M[sc], X, v, seed); x.update(strict=float(Q['S'].sum() * (8 * um * 1e-4) ** 2), on=Q['stat'][1], tear=Q['stat'][2])
            m = F[0].parent / 'meta.json'; x['lock'] = {k: v for k, v in (json.loads(m.read_text()).get('merger_lock_stats') or {}).items() if 'reject' in k or 'init' in k} if m.exists() else None
        else: x['last'] = (d / 'log').read_text()[-200:]
    except Exception as ex: x['err'] = repr(ex)[:200]
    shutil.rmtree(d, ignore_errors=True); return x

X_, Y_ = 'direct+lock', 'ceres+lock'; PA = [(X_, Y_, q, q) for q in (1, 2, 3)] + [(p, p, a, b) for p in (Y_, X_) for a, b in ((1, 2), (1, 3), (2, 3))] + [('direct', 'ceres', q, q) for q in (1, 2, 3)] + [('ceres', 'ceres', a, b) for a, b in ((1, 2), (1, 3), (2, 3))]
def pair(S):
    i = S[0]
    o = []; F = {}; f = lambda p, q: OUT / 'surf' / (f'A_{i}_{p}_{q}_0'.replace('+', 'P') + '.npz')
    for a, b, q, w in PA:
        if not f(a, q).exists() or not f(b, w).exists(): continue
        X, Y = np.load(f(a, q))['X'].astype(float), np.load(f(b, w))['X'].astype(float)
        if (b, w) not in F: P, n, inn = fine(Y, Y[..., 0] > 0); F[b, w] = (P, n, inn, cKDTree(P)) if len(P) else None
        x = X[X[..., 0] > 0]
        if F[b, w] is None or not len(x): continue
        P, n, inn, T = F[b, w]; e, j = T.query(x); d = np.where(e > 6, e, abs(((x - P[j]) * n[j]).sum(1)))[inn[j] | (e < 6)]
        if len(d): o.append(dict(i=i, s=S[1], kind=S[2], a=a, b=b, q=q, w=w, med=float(np.median(d)), near=float((d < .5).mean()), far=float((d > 5).mean())))
    return o

def main():
    S, box, M, ME = prepare(); lk = threading.Lock(); done = {}; nw = int(sys.argv[5]); pool = cf.ProcessPoolExecutor(nw, mp_context=multiprocessing.get_context('spawn')); room = threading.Semaphore(4 * nw)
    if (OUT / 'runs.jsonl').exists():
        for l in open(OUT / 'runs.jsonl'):
            try: x = json.loads(l); done[x['t']] = x
            except ValueError: pass
    def run(t):
        part, i, prog, rng, rep, gens, th, par = t; tag = '_'.join(map(str, t[:5])).replace('+', 'P')
        if tag in done: return
        s = S[i]; sc, um = s['s'], SC[s['s']][1]; n, env, pp = PROG[prog]; d = ROOT / 'run' / tag; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        q = dict(mode='seed', normal_grid_path=str(ROOT / sc / 'g'), generations=gens, thread_limit=th, voxelsize=um, cache_size=1000000000, min_area_cm=0, z_min=box[sc][0][0] + 14, z_max=box[sc][0][1] - 14, **pp); (d / 'p.json').write_text(json.dumps(q)); t0 = time.time()
        with open(d / 'log', 'w') as f:
            p = subprocess.Popen([str(TOOLS / n / 'vc_grow_seg_from_seed'), '-v', str(ROOT / sc / 'v.zarr'), '-t', str(d), '-p', str(d / 'p.json'), '--rng-seed', str(rng), '--seed', *[str(a) for a in s['zyx'][::-1]]], stdout=f, stderr=f, env=dict(os.environ, LD_LIBRARY_PATH=str(TOOLS / n), OMP_NUM_THREADS=str(th), OPENBLAS_NUM_THREADS='1', **env))
            w = threading.Timer(3600, p.kill); w.start(); _, code, ru = os.wait4(p.pid, 0); w.cancel()
        x = dict(t=tag, part=part, i=i, s=sc, kind=s['kind'], prog=prog, rng=rng, rep=rep, gens=gens, th=th, par=par, code=code, sec=round(time.time() - t0, 2), cpu=round(ru.ru_utime + ru.ru_stime, 2), rss=round(ru.ru_maxrss / 1e6, 3), at=round(t0))
        room.acquire(); pool.submit(post, x, str(d), s['zyx']).add_done_callback(lambda f: keep(f, x))
    def keep(f, x):
        room.release()
        try: x = f.result()
        except Exception as ex: x['err'] = 'post ' + repr(ex)[:200]
        with lk:
            with open(OUT / 'runs.jsonl', 'a') as f: f.write(json.dumps(x) + '\n')
            done[x['t']] = x
    r = random.Random(20261228 + JOB); mine = [x['i'] for x in S if x['i'] % JOBS == JOB]; first = [i for i in mine if S[i]['kind'] == 'random'][:1]
    A = [('A', i, p, q, 0, 50, 1, PAR) for i in mine for p in ('ceres+lock', 'direct+lock', 'ceres', 'direct') for q in (1, 2, 3)] + [('A', i, 'before: direct', 1, 0, 50, 1, PAR) for i in mine] + [('A', i, 'before: ceres+lock', 1, 0, 50, 1, PAR) for i in first]; r.shuffle(A)
    C = [('C', i, p, 1, 0, 100, 1, PAR) for i in first for p in ('ceres+lock', 'direct+lock')]
    for name, L, w in (('A', A, PAR), ('C', C, PAR)):
        t = time.time(); say('part', name, len(L), 'runs,', w, 'at once')
        with cf.ThreadPoolExecutor(w) as ex: list(ex.map(run, L))
        [room.acquire() for _ in range(4 * nw)]; [room.release() for _ in range(4 * nw)]
        say('part', name, 'done %.0f s' % (time.time() - t))
    O = sum(pool.map(pair, [(x['i'], x['s'], x['kind']) for x in S if x['i'] in mine]), [])
    json.dump(O, open(OUT / 'pairs.json', 'w')); say('BENCH DONE'); pool.shutdown()
if __name__ == '__main__': main()
