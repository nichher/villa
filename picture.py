"""picture.py MAIN DIRECT Z Y X VOLUME_KEY OUT.png UM : MAIN and DIRECT are tifxyz folders (or .npz of the benchmark). The surface of main and of the direct solver (same seed), flattened, and an XY slice through the seed with both traces"""
import sys, os, json, time, urllib.request, urllib.parse, numpy as np, concurrent.futures as cf
from functools import lru_cache
from scipy.ndimage import map_coordinates
from PIL import Image, ImageDraw, ImageFont
S3 = 'https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'; MAIN, DIRECT, z, y, x, KEY, OUT, UM = sys.argv[1:9]; z, y, x = int(z), int(y), int(x); UM = float(UM)
def web(k):
    for a in range(7):
        try: return urllib.request.urlopen(S3 + urllib.parse.quote(k), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except OSError: pass
        time.sleep(1.6 ** a)
    raise RuntimeError(k)
A = json.loads(web(f'{KEY}/0/.zarray')); assert A['compressor'] is None; C = np.array(A['chunks']); SEP = A.get('dimension_separator', '.')
@lru_cache(None)
def chunk(k):
    b = web(f'{KEY}/0/' + SEP.join(map(str, k)))
    if b is None: return np.zeros(C, np.uint8)
    return np.frombuffer(b, A['dtype']).reshape(C)
def at(q):
    """CT value at integer zyx points"""
    s = q.shape[:-1]; q = np.clip(q.reshape(-1, 3), 0, np.array(A['shape']) - 1); c = q // C; u, inv = np.unique(c, axis=0, return_inverse=True); inv = inv.ravel()
    with cf.ThreadPoolExecutor(32) as ex: list(ex.map(chunk, [tuple(map(int, x)) for x in u]))
    o = np.zeros(len(q), np.uint8); r = q % C
    for j, x in enumerate(u): m = inv == j; o[m] = chunk(tuple(map(int, x)))[r[m, 0], r[m, 1], r[m, 2]]
    return o.reshape(s)
def surface(path):
    X = (np.load(path)['X'] if path.endswith('.npz') else np.stack([np.asarray(Image.open(f'{path}/{a}.tif')) for a in 'xyz'], -1)).astype(float); v = X[..., 0] > 0; r, c = np.where(v); X = X[r.min():r.max() + 1, c.min():c.max() + 1]; v = X[..., 0] > 0
    st = 5; h, w = [(n - 1) * st + 1 for n in v.shape]; g = np.mgrid[:h, :w] / st; ok = map_coordinates(v.astype(float), g, order=1) > .999
    P = np.stack([map_coordinates(X[..., k], g, order=1) for k in range(3)], -1); n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); n /= np.maximum(np.linalg.norm(n, axis=-1), 1e-9)[..., None]
    im = np.zeros((h, w)); L = P[ok]; N = n[ok]; im[ok] = np.mean([at(np.rint(L + t * N)[:, ::-1].astype(int)).astype(float) for t in (-1, 0, 1)], 0); lo, hi = np.percentile(im[ok], [1, 99]); im = np.where(ok, np.clip((im - lo) / (hi - lo), 0, 1) * 235 + 10, 255); return im.astype(np.uint8), P, ok
S = {'main': surface(MAIN), 'ours': surface(DIRECT)}; R = 270; yy, xx = np.mgrid[y - R:y + R, x - R:x + R]; cut = at(np.stack([np.full_like(yy, z), yy, xx], -1)); lo, hi = np.percentile(cut[cut > 0], [1, 99.5]); cut = np.repeat(np.repeat(np.clip((cut - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8), 2, 0), 2, 1)
B = Image.fromarray(cut).convert('RGB'); d = ImageDraw.Draw(B)
for p, col, wd in (('main', (255, 120, 0), 9), ('ours', (0, 220, 255), 3)):
    _, P, ok = S[p]; f = P[..., 2] - z
    for ax in (0, 1):
        a, b = (f[:-1], f[1:]) if ax == 0 else (f[:, :-1], f[:, 1:]); Pa, Pb = (P[:-1], P[1:]) if ax == 0 else (P[:, :-1], P[:, 1:]); o = (ok[:-1] & ok[1:]) if ax == 0 else (ok[:, :-1] & ok[:, 1:]); m = o & (a * b <= 0) & (a != b); t = (a / np.where(a == b, 1, a - b))[m][:, None]
        for q in (Pa[m] + t * (Pb[m] - Pa[m])):
            u, v = (q[0] - x + R) * 2, (q[1] - y + R) * 2
            if 0 <= u < 4 * R and 0 <= v < 4 * R: d.ellipse([u - wd / 2, v - wd / 2, u + wd / 2, v + wd / 2], fill=col)
d.ellipse([2 * R - 9, 2 * R - 9, 2 * R + 9, 2 * R + 9], outline=(255, 0, 0), width=2)
S = {p: (np.kron(im, np.ones((k, k), np.uint8)) if (k := max(1, round(4 * R / im.shape[0]))) > 1 else im[::q, ::q] if (q := max(1, int(np.ceil(im.shape[0] / 1400)))) > 1 else im, k / max(1, int(np.ceil(im.shape[0] / 1400)))) for p, (im, _, _) in S.items()}; Z_ = S['main'][1]
F = lambda n: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', n); N1, N2 = os.environ.get('LABELS', 'main (Ceres)|local_solver: direct').split('|'); H = max(4 * R, *(S[p][0].shape[0] for p in S)); W = [S['main'][0].shape[1], S['ours'][0].shape[1], 4 * R]; T = Image.new('RGB', (sum(W) + 80, H + 70), 'white'); dr = ImageDraw.Draw(T); px = 20
for t, im in ((N1, Image.fromarray(S['main'][0])), (N2, Image.fromarray(S['ours'][0])), (f'XY slice z={z}, 2x: first orange, second blue, seed red', B)): dr.text((px, 14), t, fill='black', font=F(24)); T.paste(im, (px, 60)); px += im.size[0] + 20
mm = 2000 / (4 * UM) * Z_; dr.line([20, H + 64, 20 + mm, H + 64], fill='black', width=4); dr.text((30 + mm, H + 44), '2 mm (left pictures)', fill='black', font=F(18)); T.save(OUT); print(OUT, T.size)
