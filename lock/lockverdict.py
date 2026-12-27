"""lockverdict.py DIR... : joins the shares and applies RULES_LOCK.md"""
import json, sys, glob, collections, numpy as np
from pathlib import Path
R, P, SE = {}, [], {}
for d in sys.argv[1:]:
    d = Path(d)
    if not (d / 'seeds.json').exists(): continue
    S = json.load(open(d / 'seeds.json')); sc = S[0]['s']; SE.setdefault(sc, S); assert SE[sc] == S, 'start points differ'
    for l in open(d / 'runs.jsonl'):
        try: x = json.loads(l); R[x['s'], x['i'], x['part'], x['prog'], x['rng']] = x
        except ValueError: pass
    if (d / 'pairs.json').exists(): P += json.load(open(d / 'pairs.json'))
SC = sorted(SE); PR = ['ceres+lock', 'direct+lock', 'ceres', 'direct']; none = lambda x: not x.get('area'); bad = lambda x: none(x) or x['code'] != 0; W = lambda b: 'PASS' if b else 'NOT PASSED'; rng = np.random.default_rng(0)
ALL = [(s, x['i']) for s in SC for x in SE[s]]; kind = {(s, x['i']): x['kind'] for s in SC for x in SE[s]}; g = lambda k, p, q, part='A': R.get((*k, part, p, q)); fin = [k for k in ALL if all(g(k, p, q) for p in PR for q in (1, 2, 3))]
print(f'runs {len(R)}, start points complete {len(fin)} of {len(ALL)}, errors in the measuring {sum("err" in x for x in R.values())}')
print('\n## Speed (each start point: all programs on the same runner, 3 at once, 1 thread)')
for part, qs, txt in (('A', (1, 2, 3), '50 rounds'), ('C', (1,), '100 rounds')):
    for a, b in (('ceres+lock', 'direct+lock'), ('ceres', 'direct')):
        for s in SC + ['all']:
            K = [(k, q) for k in ALL for q in qs if s in ('all', k[0]) and g(k, a, q, part) and g(k, b, q, part) and not bad(g(k, a, q, part)) and not bad(g(k, b, q, part))]
            if not K: continue
            t, u = (np.array([g(k, p, q, part)['sec'] for k, q in K]) for p in (a, b)); print(f'{txt} {s:5s} {a:10s} {t.mean():6.1f} s, {b:11s} {u.mean():5.1f} s: {t.sum() / u.sum():5.2f}x (median {np.median(t / u):.2f}, range {(t / u).min():.2f}..{(t / u).max():.2f}), {len(K)} runs' + ('' if part == 'A' else ', good cm2 %.1f / %.1f' % tuple(sum(g(k, p, q, part).get('strict', 0) for k, q in K) for p in (a, b))))
print('\n## Same as before the change (sha of x, y, z)')
for a, b in (('before: direct', 'direct'), ('before: ceres+lock', 'ceres+lock')):
    K = [k for k in ALL if g(k, a, 1) and g(k, b, 1)]; print(b, 'equal in', sum(g(k, a, 1).get('sha') == g(k, b, 1).get('sha') for k in K), 'of', len(K))
print('\n## Runs without a surface or with an error'); nf = {p: sum(bad(g(k, p, q)) for k in fin for q in (1, 2, 3)) for p in PR}; n = 3 * len(fin); print(nf, 'of', n)
print('peak memory GB', {p: max([x['rss'] for x in R.values() if x['prog'] == p], default=0) for p in PR}); print('mean good cm2', {p: round(float(np.mean([g(k, p, q).get('strict', 0) for k in fin for q in (1, 2, 3)])), 3) for p in PR}, 'mean cm2', {p: round(float(np.mean([g(k, p, q).get('area', 0) for k in fin for q in (1, 2, 3)])), 3) for p in PR})
print('vertices refused by the lock, mean', {p: round(float(np.mean([(g(k, p, q).get('lock') or {}).get('rejected_normal_jump', 0) for k in fin for q in (1, 2, 3)])), 1) for p in PR[:2]})
ok2 = nf['direct+lock'] <= nf['ceres+lock'] + .02 * n; print('R2', W(ok2)); ok1 = True; print('\n## R1 good area, direct / ceres')
for a, b in (('ceres+lock', 'direct+lock'), ('ceres', 'direct')):
    for s in SC + ['all']:
        K = [k for k in fin if s in ('all', k[0])]
        if not K: ok1 = False; continue
        x, y = (np.array([np.mean([g(k, p, q).get('strict', 0) for q in (1, 2, 3)]) for k in K]) for p in (b, a)); j = rng.integers(0, len(K), (10000, len(K))); lo, hi = np.quantile(x[j].sum(1) / y[j].sum(1), [.025, .975]); r = x.sum() / y.sum(); good = bool(r >= .97 and (s != 'all' or lo >= .97)); L = '+lock' in a; ok1 &= good or not L
        print(f'{"with lock" if L else "without":9s} {s:5s} {r:.3f} (95 % {lo:.3f} .. {hi:.3f}), {len(K)} points', W(good) if L else '')
print('R1', W(ok1), '\n\n## R3 distance between surfaces of one start point (voxels)'); fs = set(fin); A = collections.defaultdict(lambda: collections.defaultdict(list))
for x in P:
    if (x['s'], x['i']) in fs: A[x['a'], x['b']][x['s'], x['i']].append(x)
val = lambda k, K, f, h: h([x[f] for q in K for x in A[k].get(q, [])])
for s in SC + ['all']:
    K = [k for k in fin if s in ('all', k[0])]
    for k in (('direct+lock', 'ceres+lock'), ('ceres+lock', 'ceres+lock'), ('direct+lock', 'direct+lock'), ('direct', 'ceres'), ('ceres', 'ceres')):
        if any(A[k].get(q) for q in K): print(f'{s:5s} {k[0]:11s} against {k[1]:11s} median {val(k, K, "med", np.median):.3f}, over 5 voxels {val(k, K, "far", np.mean):.3f}, under half a voxel {val(k, K, "near", np.mean):.3f}')
o, m = ('direct+lock', 'ceres+lock'), ('ceres+lock', 'ceres+lock'); K = [k for k in fin if A[o].get(k) and A[m].get(k)]; ok3 = False
if K:
    far = val(o, K, 'far', np.mean) / val(m, K, 'far', np.mean); med = val(o, K, 'med', np.median) / val(m, K, 'med', np.median); B = [val(o, J, 'med', np.median) / val(m, J, 'med', np.median) for J in ([K[i] for i in rng.integers(0, len(K), len(K))] for _ in range(2000))]; lo, hi = np.quantile(B, [.025, .975]); ok3 = bool(far <= 1.1 and lo <= 1 and med <= 1.5); print(f'share over 5 voxels {far:.3f}x, median {med:.3f}x (95 % {lo:.2f} .. {hi:.2f})')
print('R3', W(ok3), '\n\n## R4 wrong wrap against published surfaces'); tot = lambda x: x.get('same', 0) + x.get('wrong', 0) + x.get('between', 0); sh = lambda x: x.get('wrong', 0) / max(tot(x), 1); ok4 = True
for s in SC + ['all']:
    I = [k for k in fin if kind[k] != 'random' and s in ('all', k[0])]; w = {}
    if not I: ok4 = False; continue
    for p in PR:
        X = [g(k, p, q) for k in I for q in (1, 2, 3)]; n = max(sum(map(tot, X)), 1); w[p] = (sum(x.get('wrong', 0) for x in X) / n, sum(sh(x) > .05 for x in X), len(X)); print(f'{s:5s} {p:11s} wrong {w[p][0]:.4f}, unclear {sum(x.get("between", 0) for x in X) / n:.4f}, surfaces over 5 % wrong {w[p][1]} of {len(X)}, compared points {n}')
    d = np.array([np.mean([sh(g(k, 'direct+lock', q)) - sh(g(k, 'ceres+lock', q)) for q in (1, 2, 3)]) for k in I]); print('      direct+lock - ceres+lock per point %.4f (95 %% %.4f .. %.4f)' % (d.mean(), *np.quantile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])))
    c, d_ = w['ceres+lock'], w['direct+lock']; ok4 &= d_[0] <= c[0] + (.01 if s == 'all' else .02) and d_[1] <= c[1] + .03 * c[2]
print('R4', W(ok4), '\n\nVERDICT direct+lock as good as ceres+lock:', W(ok1 and ok2 and ok3 and ok4), '' if len(fin) == len(ALL) else '(NOT ALL DONE)')
