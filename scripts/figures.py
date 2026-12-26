"""Draws the three pictures.
    figures.py times TIMES.txt OUT.png
    figures.py patch NAME UM CT_URL OLD_TIFXYZ NEW_TIFXYZ RENDER_DIR Z K1 K2 X Y OUT.png
CT_URL: the published CT .zarr; its level 2 has the voxels of the traced surface. RENDER_DIR: slices of vc_render_tifxyz.
Z: slice. K1, K2: point number in the slice for the two close-ups. X, Y: corner of the enlarged box in the render."""
import concurrent.futures as cf, sys, urllib.error, urllib.request
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 11, 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'figure.dpi': 100})


def times(source, out):
    t = {a: float(b) for a, b in (l.split() for l in open(source))}; fig, axes = plt.subplots(2, 1, figsize=(7, 3.7), layout='constrained')
    for ax, (key, name) in zip(axes, (('paris4', 'PHercParis4 (Scroll 1), 35,294 grids'), ('0332', 'PHerc0332, 16,280 grids'))):
        a, b = (sum(t[f'grids_{key}_{v}_{d}'] for d in ('xy', 'xz', 'yz')) / 60 for v in ('old', 'new'))
        ax.barh([1, 0], [a, b], color=['#8a8f98', '#0b6e8a'], height=.66); ax.set_yticks([1, 0], ['before', 'after']); ax.set_title(name); ax.set_xlim(0, a * 1.2)
        for y, v, s in ((1, a, ''), (0, b, f', {a / b:.1f}x faster')): ax.text(v + a * .01, y, (f'{v:.0f}' if v > 20 else f'{v:.1f}') + ' min' + s, va='center')
    axes[1].set_xlabel('Minutes to make all normal grids (axes differ)'); fig.savefig(out, dpi=200)


def surface(folder): return np.stack([np.asarray(Image.open(Path(folder) / f'{a}.tif')) for a in 'xyz'])


def crossing(p, level):
    """Points where the grid lines of the surface pass through the slice, in order."""
    best = []
    for a in (p, p.transpose(0, 2, 1)):
        points = []
        for x, y, z in a.transpose(1, 0, 2):
            k = np.flatnonzero((x[:-1] > 0) & (x[1:] > 0) & ((z[:-1] - level) * (z[1:] - level) <= 0) & (z[:-1] != z[1:]))
            if len(k) == 1: k = k[0]; f = (level - z[k]) / (z[k + 1] - z[k]); points.append([x[k] + f * (x[k + 1] - x[k]), y[k] + f * (y[k + 1] - y[k])])
        if len(points) > len(best): best = points
    return np.array(best)


def ct_slice(url, level, box):
    x0, y0, x1, y1 = box; image = np.zeros((y1 - y0, x1 - x0), 'u1'); z = level % 128           # raw chunks of 128^3 bytes

    def get(key):
        cy, cx = key
        for attempt in range(5):
            try: data = urllib.request.urlopen(urllib.request.Request(f'{url}/2/{level // 128}/{cy}/{cx}', headers={'Range': f'bytes={z * 16384}-{z * 16384 + 16383}'}), timeout=60).read(); break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): return                                                  # chunk not stored: empty
            except OSError: pass
        else: raise RuntimeError(key)
        a = np.frombuffer(data, 'u1').reshape(128, 128); ya, yb, xa, xb = max(y0, cy * 128), min(y1, cy * 128 + 128), max(x0, cx * 128), min(x1, cx * 128 + 128)
        image[ya - y0:yb - y0, xa - x0:xb - x0] = a[ya - cy * 128:yb - cy * 128, xa - cx * 128:xb - cx * 128]
    with cf.ThreadPoolExecutor(32) as pool: list(pool.map(get, [(a, b) for a in range(y0 // 128, (y1 - 1) // 128 + 1) for b in range(x0 // 128, (x1 - 1) // 128 + 1)]))
    return image


def patch(name, um, url, old, new, render, z, k1, k2, x, y, out):
    um, z, x, y = float(um), int(z), int(x), int(y); a_, b_ = surface(old), surface(new); assert a_.tobytes() == b_.tobytes(), 'surfaces differ'
    l, n = crossing(a_, z), crossing(b_, z); low, high = l.min(0) - 170, l.max(0) + 170; side = max(high - low); mid = (low + high) / 2; c = [max(0, int(v)) for v in (*(mid - side / 2), *(mid + side / 2))]
    ct = ct_slice(url, z, c); im = np.max([np.asarray(Image.open(f)) for f in sorted(Path(render).glob('*.tif'))], 0); lo, hi = np.percentile(im[im > 0], [.5, 99.7]); lo2, hi2 = np.percentile(ct[ct > 0], [1, 99.8])
    r, q = np.nonzero(im); im = im[r.min():r.max() + 1, q.min():q.max() + 1]
    A, B, C, D = (a_[:, i:i - 1 or None, j:j - 1 or None].astype(float) for i in (0, 1) for j in (0, 1)); good = np.all([v[0] > 0 for v in (A, B, C, D)], 0)     # two triangles per cell, as the tracer counts
    area = sum(np.linalg.norm(np.cross(e - A, D - A, axis=0), axis=0)[good].sum() / 2 for e in (B, C)) * (um / 1e4) ** 2
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.8), layout='constrained')

    def bar(a, length, fx=.05, fy=.05):
        x0, x1 = a.get_xlim(); y0, y1 = a.get_ylim(); u = x0 + fx * (x1 - x0); v = y0 + fy * (y1 - y0); w = length * 1000 / um; a.plot([u, u + w], [v, v], color='white', lw=3, solid_capstyle='butt')
        a.text(u + w / 2, v + .02 * (y1 - y0), f'{length} mm', color='white', ha='center', va='bottom', bbox=dict(fc='black', ec='none', pad=1.5, alpha=.75))
    for a, t in ((ax[0, 0], 'a   Grids made before the change'), (ax[0, 1], 'b   Grids made after: same surface')):
        a.imshow(im, cmap='gray', vmin=lo, vmax=hi); a.set_title(t); bar(a, 5); a.add_patch(plt.Rectangle((x, y), 500, 500, fill=False, ec='#ff9f1c', lw=1.5))
    a = ax[0, 2]; a.imshow(im[y:y + 500, x:x + 500], cmap='gray', vmin=lo, vmax=hi); a.set_title('c   Papyrus fibres (box in a, b)'); bar(a, 1)
    show = dict(cmap='gray', vmin=lo2, vmax=hi2, extent=(c[0] - .5, c[2] - .5, c[3] - .5, c[1] - .5)); a = ax[1, 0]; a.imshow(ct, **show); a.plot(*l.T, color='#ff9f1c', lw=2.4); a.plot(*n.T, color='#1b4dff', lw=.8, ls=(0, (4, 3)))
    a.set_xlim(c[0], c[2]); a.set_ylim(c[3], c[1]); a.set_title(f'd   Cross-section, slice z = {z}'); bar(a, 2)
    for i, k in enumerate((int(k1), int(k2))):
        (u, v), s, e = l[k], 110, ax[1, 1 + i]; e.imshow(ct, interpolation='bicubic', **show); e.plot(*l.T, 'o', ms=8, mfc='none', mec='#ff9f1c', mew=1.8, label='from the old grids'); e.plot(*n.T, 'o', ms=3.2, color='#4aa3ff', label='from the new grids')
        e.set_xlim(u - s, u + s); e.set_ylim(v + s, v - s); e.set_title(f"{'ef'[i]}   Close-up {i + 1}"); bar(e, .5); a.add_patch(plt.Rectangle((u - s, v - s), 2 * s, 2 * s, fill=False, ec='white', lw=1.2))
        a.text(u - s - 12, v, str(i + 1), color='white', ha='right', va='center', bbox=dict(fc='black', ec='none', pad=1, alpha=.7))
    for a in ax.flat: a.set(xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]
    fig.legend(*ax[1, 1].get_legend_handles_labels(), loc='outside lower center', ncols=2, title='Points of the traced surface in the slice')
    fig.suptitle(f'{name}: {area:.1f} cm² of papyrus surface, traced with the old and with the new normal grids', x=.01, ha='left', fontsize=11); fig.savefig(out, dpi=150); print(out, f'{area:.3f} cm2', len(l), 'points')


{'times': times, 'patch': patch}[sys.argv[1]](*sys.argv[2:])
