"""trace.py fetch PREFIX DEST [zyx box]   |  calib  |  grow SCROLL SEEDS HOURS CM2 GENS THREADS   (laptop part: trace sheets on the m7 prediction made on the 2.4 um scan, 9.6 um grid)
Quality test per patch (all from geometry and the predicted surface, no ink): RULES_SHEETS.md"""
import sys, os, json, time, subprocess, re, threading, queue, urllib.request, urllib.parse, concurrent.futures as cf
from pathlib import Path
from functools import lru_cache
import numpy as np
W = Path(os.environ['W']); H = Path(__file__).resolve().parent; S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; UM = 9.612
def say(*a):
    s = time.strftime('%m-%dT%H:%M:%SZ ', time.gmtime()) + ' '.join(map(str, a)); print(s, flush=True); open(H / 'status.txt', 'a').write(s + '\n')
def listing(p):
    t = None
    while True:
        q = {'list-type': 2, 'max-keys': 1000, 'prefix': p}
        if t: q['continuation-token'] = t
        for a in range(6):
            try: x = urllib.request.urlopen(S3 + '?' + urllib.parse.urlencode(q), timeout=60).read().decode(); break
            except OSError: time.sleep(2 ** a)
        yield from ((k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', x, re.S)); f = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not f: return
        t = f.group(1)
def fetch(src, dst, box=None, c=192):
    dst = Path(dst)
    if (dst / 'FETCHED').exists(): return
    L = []
    if src.endswith('.zarr'):
        for k, s in listing(src + '/0/'):
            q = k[len(src) + 3:].split('/')
            if len(q) == 3 and box and any(int(i) * c > b[1] or int(i) * c + c < b[0] for i, b in zip(q, box)): continue
            L.append((k, s))
        L += [(f'{src}/{n}', None) for n in ('.zattrs', '.zgroup')] + [(f'{src}/{l}/.zarray', None) for l in range(1, 6)]
    else: L = [(k, s) for k, s in listing(src + '/') if '_img/' not in k]
    def get(it):
        k, s = it; p = dst / k[len(src) + 1:]
        if p.exists() and (s is None or p.stat().st_size == s): return 0
        p.parent.mkdir(parents=True, exist_ok=True)
        if s == 0: p.write_bytes(b''); return 0
        for a in range(8):
            try:
                d = urllib.request.urlopen(S3 + urllib.parse.quote(k), timeout=60).read()
                if s is None or len(d) == s: t = p.with_name(p.name + '.part'); t.write_bytes(d); t.rename(p); return len(d)
            except OSError: pass
            time.sleep(1.5 ** a)
        raise RuntimeError(k)
    t = time.time()
    with cf.ThreadPoolExecutor(48) as ex: n = sum(ex.map(get, L))
    (dst / 'FETCHED').write_text('ok'); say('fetched', len(L), 'files, %.2f GB new, %.0f s' % (n / 1e9, time.time() - t))

class Mask:
    def __init__(s, path):
        s.p = Path(path) / '0'; m = json.loads((s.p / '.zarray').read_text()); s.sh = np.array(m['shape']); s.c = m['chunks'][0]; s.get = lru_cache(220)(s._get)
    def _get(s, k):
        import blosc2
        f = s.p / f'{k[0]}/{k[1]}/{k[2]}'
        if not f.exists() or f.stat().st_size == 0: return None
        return np.frombuffer(blosc2.decompress(f.read_bytes()), np.uint8).reshape(s.c, s.c, s.c) > 0
    def at(s, q):
        """q (...,3) integer zyx -> bool"""
        sh = q.shape[:-1]; q = q.reshape(-1, 3); ok = ((q >= 0) & (q < s.sh)).all(1); out = np.zeros(len(q), bool); i = np.nonzero(ok)[0]; c = q[i] // s.c; key = c[:, 0] * 1000000 + c[:, 1] * 1000 + c[:, 2]; o = np.argsort(key, kind='stable'); key = key[o]; i = i[o]
        for a, b in zip(*(lambda e: (np.r_[0, e], np.r_[e, len(key)]))(np.nonzero(np.diff(key))[0] + 1)) if len(key) else ():
            k = int(key[a]); B = s.get((k // 1000000, k // 1000 % 1000, k % 1000)); j = i[a:b]
            if B is not None: r = q[j] % s.c; out[j] = B[r[:, 0], r[:, 1], r[:, 2]]
        return out.reshape(sh)

ORD = sorted(range(-8, 9), key=abs); SUB = (np.arange(5) + .5) / 5
def unit(a): return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
def sheet_normal(M, c, R=7):
    """main direction of the smoothed prediction's gradient in a (2R+1)^3 box: the normal of the predicted sheet, also in a stack of parallel sheets. c (n,3) zyx"""
    from scipy.ndimage import uniform_filter
    g = np.stack(np.meshgrid(*[np.arange(-R - 1, R + 2)] * 3, indexing='ij'), -1); out = np.zeros((len(c), 3))
    for a in range(0, len(c), 400):
        b = M.at(np.rint(c[a:a + 400]).astype(np.int64)[:, None, None, None] + g[None]).astype(np.float32); b = uniform_filter(b, (0, 3, 3, 3)); d = [np.roll(b, -1, k)[:, 1:-1, 1:-1, 1:-1] - np.roll(b, 1, k)[:, 1:-1, 1:-1, 1:-1] for k in (1, 2, 3)]
        T = np.array([[(d[i] * d[j]).sum((1, 2, 3)) for j in range(3)] for i in range(3)]).transpose(2, 0, 1); out[a:a + 400] = np.linalg.eigh(T)[1][:, :, 2]
    return out
def qc(M, X, v):
    """X (H,W,3) xyz nodes, v validity. Per cell: off (median signed distance to the predicted sheet along the mesh normal, voxels), sup (share of 25 points within 2 voxels), ang (mesh normal against sheet normal, degrees), good"""
    from scipy import ndimage as nd
    P = X[..., ::-1].astype(np.float64); vc = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:]; I = np.argwhere(vc); a, b, c, d = P[I[:, 0], I[:, 1]], P[I[:, 0] + 1, I[:, 1]], P[I[:, 0], I[:, 1] + 1], P[I[:, 0] + 1, I[:, 1] + 1]
    n = unit(np.cross(d - a, c - b)); u, w = [q.ravel()[None, :, None] for q in np.meshgrid(SUB, SUB, indexing='ij')]
    p = a[:, None] * (1 - u) * (1 - w) + b[:, None] * u * (1 - w) + c[:, None] * (1 - u) * w + d[:, None] * u * w; off = np.full(p.shape[:2], 99.)
    for k in ORD:
        t = off == 99
        if not t.any(): break
        h = M.at(np.rint(p + k * n[:, None])[t].astype(np.int64)); z = np.nonzero(t); off[z[0][h], z[1][h]] = k
    dens = np.mean([M.at(np.rint(p[:, ::6] + k * n[:, None]).astype(np.int64)).mean(1) for k in range(-15, 16)], 0)   # share of the normal line that is predicted sheet: how tightly wraps are packed
    sup = (abs(off) <= 2).mean(1); s = sheet_normal(M, p.mean(1)); ang = np.degrees(np.arccos(np.clip(abs((s * n).sum(1)), 0, 1)))
    G = lambda val, f: (lambda q: (q.__setitem__((I[:, 0], I[:, 1]), val), q)[1])(np.full(vc.shape, f, np.float32)); g0 = G(1. * ((sup >= .8) & (ang <= 30)), 0) > 0
    bl, bk = nd.label(vc & ~g0, np.ones((3, 3))); small = np.r_[False, np.bincount(bl.ravel())[1:] <= 4][bl]; g = nd.binary_opening(g0 | (small & (bl > 0)), np.ones((5, 5)))   # only specks of at most 4 bad cells are filled: a jump leaves a line of bad cells and cuts the patch
    lab, k = nd.label(g); sz = np.r_[0, np.bincount(lab.ravel())[1:]] if k else np.zeros(1); keep = sz[lab] * (20 * UM * 1e-4) ** 2 >= 1.0
    return dict(off=G(np.median(off, 1), 99), sup=G(sup, 0), ang=G(ang, 90), dens=G(dens, 0), good0=g0, good=keep)
def load(d):
    import tifffile
    X = np.stack([tifffile.imread(f'{d}/{c}.tif') for c in 'xyz'], -1); return X, np.isfinite(X).all(-1) & (X != -1).any(-1) & (X[..., 2] >= 0) & (X[..., 0] > 0)

def calib():
    """where does the team's own PHerc0841 mesh lie against the predicted surface? along the normal, + = away from the axis side is not known here: sign of the mesh normal"""
    from scipy.spatial import cKDTree
    z = np.load(H / 'ref841.npz'); X, v = z['P'], z['v']; M = Mask(W / 'v841.zarr'); r = qc(M, np.repeat(np.repeat(X, 1, 0), 1, 1), v); o = r['off'][r['off'] < 99]; say('calib 0841 team mesh: cells', len(o), 'share within 2 voxels %.3f' % (abs(o) <= 2).mean(), 'offset quantiles 5/25/50/75/95', np.quantile(o, [.05, .25, .5, .75, .95]).tolist(), 'support median %.2f' % np.median(r['sup'][r['off'] < 99]), 'angle median %.1f' % np.median(r['ang'][r['off'] < 99]))

def snap(M, p, r=12):
    g = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); g = g[np.argsort((g ** 2).sum(1), kind='stable')]; h = M.at(np.rint(p).astype(np.int64) + g); return None if not h.any() else (np.rint(p) + g[h.argmax()]).astype(int)
def seeds(scroll, M, how):
    rng = np.random.default_rng(1203)
    if how == 'ref':
        z = np.load(H / 'ref841.npz'); P, v = z['P'][..., ::-1], z['v']; h, w = v.shape
        for a, b in [(.15, .5), (.3, .25), (.3, .75), (.5, .5), (.7, .25), (.7, .75), (.85, .5), (.5, .2)]:
            q = snap(M, P[int(a * h), int(b * w)], 5) if v[int(a * h), int(b * w)] else None
            if q is not None: yield 'ref', q
        return
    if (H / 'blotch.json').exists():
        for a in json.load(open(H / 'blotch.json')):
            c, n = np.array(a['p'])[::-1], np.array(a['n'])[::-1]; k = np.arange(-34, 35); hit = M.at(np.rint(c + k[:, None] * n).astype(np.int64)); e = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))
            for s, t in zip(e[::2], e[1::2]): yield 'spot', np.rint(c + (k[s] + k[t - 1]) / 2 * n).astype(int)
    U = np.load(H / 'umb1203_L2.npy')
    while True:
        z = rng.uniform(300, M.sh[0] - 300); r = 3300 * np.sqrt(rng.uniform()); t = rng.uniform(0, 2 * np.pi); q = snap(M, np.array([z, np.interp(z, U[:, 2], U[:, 1]) + r * np.sin(t), np.interp(z, U[:, 2], U[:, 0]) + r * np.cos(t)]))
        if q is not None: yield 'rand', q
def grow(scroll, how, hours, cm2, gens, nth):
    from scipy.spatial import cKDTree
    out = W / f'out_{scroll}'; out.mkdir(exist_ok=True); M = Mask(W / f'v{scroll}.zarr'); lock = threading.Lock(); rec = [json.loads(l) for l in open(out / 'rec.jsonl')] if (out / 'rec.jsonl').exists() else []; cov = [np.load(out / r['id'] / 'cov.npy') for r in rec if r.get('cm2_good', 0) > 0]; t0 = time.time(); gen = seeds(scroll, M, how); done = {tuple(r['seed']) for r in rec}; st = dict(skip=0)
    def nextseed():
        with lock:
            while time.time() - t0 < hours * 3600 and sum(r.get('cm2_new', 0) for r in rec) < cm2:
                try: k, q = next(gen)
                except StopIteration: return None
                if tuple(q.tolist()) in done: continue
                if cov and min(cKDTree(c).query(q)[0] for c in cov) < 6: st['skip'] += 1; continue
                done.add(tuple(q.tolist())); return k, q
    def work():
        import shutil
        while (s := nextseed()) is not None:
            k, q = s; name = 's%05d_%05d_%05d' % tuple(q); d = out / name; shutil.rmtree(d, ignore_errors=True); d.mkdir(); (d / 'p.json').write_text(json.dumps(dict(mode='seed', normal_grid_path=str(W / f'g{scroll}'), generations=gens, thread_limit=1, voxelsize=UM, cache_size=1000000000, min_area_cm=0, z_min=14, z_max=int(M.sh[0]) - 14))); t = time.time()
            with open(d / 'log', 'w') as f: code = subprocess.run([os.environ['GROW'], '-v', str(W / f'v{scroll}.zarr'), '-t', str(d), '-p', str(d / 'p.json'), '--rng-seed', '1', '--seed', *[str(int(a)) for a in q[::-1]]], stdout=f, stderr=f, env=dict(os.environ, OMP_NUM_THREADS='1')).returncode
            r = dict(id=name, seed=q.tolist(), kind=k, code=code, sec=round(time.time() - t)); F = sorted(d.glob('*/x.tif'))
            try:
                if F:
                    X, v = load(F[0].parent); Q = qc(M, X, v); g = Q['good']; cell = (20 * UM * 1e-4) ** 2; C = (X[:-1, :-1] + X[1:, 1:] + X[1:, :-1] + X[:-1, 1:])[g][:, ::-1] / 4; new = np.ones(len(C), bool)
                    with lock:
                        for c in cov: new &= cKDTree(c).query(C, distance_upper_bound=6)[0] > 6
                        if len(C): np.save(d / 'cov.npy', C.astype('f4')); cov.append(C)
                    np.savez_compressed(d / 'patch.npz', X=X.astype('f4'), v=v, **Q); r.update(cm2_raw=float((v[:-1, :-1] & v[1:, 1:]).sum() * cell), cm2_good0=float(Q['good0'].sum() * cell), cm2_good=float(g.sum() * cell), cm2_new=float(new.sum() * cell)); shutil.rmtree(F[0].parent)
                else: r['last'] = (d / 'log').read_text()[-200:]
            except Exception as e: r['err'] = repr(e)[:300]
            with lock:
                rec.append(r); open(out / 'rec.jsonl', 'a').write(json.dumps(r) + '\n'); say(scroll, k, 'patch', len(rec), 'code', code, '%d s' % r['sec'], *['%s %.2f' % (a, r[a]) for a in ('cm2_raw', 'cm2_good0', 'cm2_good', 'cm2_new') if a in r], '| all: good %.1f new %.1f cm2, skipped seeds %d' % (sum(a.get('cm2_good', 0) for a in rec), sum(a.get('cm2_new', 0) for a in rec), st['skip']), r.get('err', '')[:80])
    T = [threading.Thread(target=work) for _ in range(nth)]; [t.start() for t in T]; [t.join() for t in T]
    subprocess.run(f'cd "{out}" && tar cf "{H}/patches_{scroll}.tar" rec.jsonl */patch.npz', shell=True); say(scroll, 'GROW DONE', len(rec), 'patches')
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'fetch': fetch(a[1], a[2], json.loads(a[3]) if len(a) > 3 else None)
    elif a[0] == 'calib': calib()
    elif a[0] == 'grow': grow(a[1], a[2], float(a[3]), float(a[4]), int(a[5]), int(a[6]))
