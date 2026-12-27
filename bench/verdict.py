"""verdict.py OUT : tables and the frozen rule R1-R5 of RULES_BENCH.md"""
import json, sys, os, collections, numpy as np
O = sys.argv[1]; R = []
for l in open(O + '/runs.jsonl'):
    try: R.append(json.loads(l))
    except ValueError: pass
S = json.load(open(O + '/seeds.json')); PR = ['main', 'main+jemalloc', 'main+PRport', 'ours', 'ours+jemalloc']; SC = ['0826', '0125', '1203', '1447']; rng = np.random.default_rng(0); D = collections.defaultdict(dict)
for x in R: D[x['part'], x['prog']][x['i'], x['rng'], x['rep']] = x
none = lambda x: not x.get('area'); bad = lambda x: none(x) or x['code'] != 0; W = lambda b: 'PASS' if b else 'NOT PASSED'
print('runs', len(R), 'of', len(S) * 15 + 200, '| errors in the measuring', sum('err' in x for x in R))
print('\n## Speed: same machine, mixed order, only runs that every program finished')
for part, txt in (('B', '8 at once, 1 thread, 50 rounds'), ('A', 'machine full, 1 thread, 50 rounds'), ('C', 'machine full, 1 thread, 100 rounds'), ('D', '8 threads each, 4 at once, 50 rounds')):
    K = sorted(set.intersection(*[{k for k, x in D[part, p].items() if not bad(x)} for p in PR]))
    if not K: continue
    print(f'\n{part}: {txt}; {len(K)} runs per program'); t0 = np.array([D[part, 'main'][k]['sec'] for k in K])
    for p in PR:
        X = [D[part, p][k] for k in K]; t = np.array([x['sec'] for x in X]); s = sum(x.get('strict', 0) for x in X); q = t0 / t
        print(f'{p:14s} mean {t.mean():7.1f} s | gain {t0.sum() / t.sum():5.2f} (per run {q.min():.2f} .. {np.median(q):.2f} .. {q.max():.2f}) | cpu {np.mean([x["cpu"] for x in X]):7.1f} s | peak {max(x["rss"] for x in X):.2f} GB | same file as main {sum(x["sha"] == D[part, "main"][k]["sha"] for k, x in zip(K, X))}/{len(K)}' + (f' | good cm2 {s:.0f}, per process hour {s / t.sum() * 3600:.1f}' if s else ''))
    for s in SC:
        q = [k for k in K if D[part, 'main'][k]['s'] == s]
        if q: print('   ', s, 'main %.1f s;' % np.mean([D[part, 'main'][k]['sec'] for k in q]), ', '.join('%s %.2fx' % (p, sum(D[part, 'main'][k]['sec'] for k in q) / sum(D[part, p][k]['sec'] for k in q)) for p in PR[1:]))
print('\n## Failures in part A')
for p in PR:
    d = D['A', p].values(); print(f'{p:14s} runs {len(d)} | no surface {sum(map(none, d))} | exit code not 0: {sum(x["code"] != 0 for x in d)} | good area under .3 cm2: {sum(x.get("strict", 0) < .3 for x in d)} | failed by scroll', ' '.join('%s:%d' % (s, sum(bad(x) for x in d if x['s'] == s)) for s in SC))
fin = [i for i in range(len(S)) if all((i, q, 0) in D['A', p] for p in ('main', 'ours') for q in (1, 2, 3))]; a = lambda p, i: np.mean([D['A', p][i, q, 0].get('strict', 0) for q in (1, 2, 3)])
print(f'\n## R1 good area, ours / main ({len(fin)} of {len(S)} seeds complete)'); ok1 = True
for s in SC + ['all']:
    I = [i for i in fin if s in ('all', S[i]['s'])]
    if not I: ok1 = False; continue
    x, y = np.array([a('ours', i) for i in I]), np.array([a('main', i) for i in I]); j = rng.integers(0, len(I), (10000, len(I))); lo, hi = np.quantile(x[j].sum(1) / y[j].sum(1), [.025, .975]); r = x.sum() / y.sum(); good = r >= .97 and (s != 'all' or lo >= .97); ok1 &= bool(good)
    print(f'{s:5s} seeds {len(I)} ratio {r:.3f} (95 % {lo:.3f} .. {hi:.3f}) | ours {x.sum():.1f} cm2, main {y.sum():.1f} cm2 {W(good)}')
nf = {p: sum(bad(D['A', p][i, q, 0]) for i in fin for q in (1, 2, 3)) for p in ('main', 'ours')}; ok2 = nf['ours'] <= nf['main'] + .02 * 3 * len(fin); print('R1', W(ok1), '\n\n## R2 failed runs: main', nf['main'], 'ours', nf['ours'], 'of', 3 * len(fin), W(ok2))
P = json.load(open(O + '/pairs.json')) if os.path.exists(O + '/pairs.json') else []; ok3 = bool(P); print('\n## R3 distance between two surfaces of the same seed, voxels')
for s in SC + ['all']:
    r = {}
    for k in (('ours', 'main'), ('main', 'main'), ('ours', 'ours')):
        q = [x for x in P if (x['a'], x['b']) == k and s in ('all', x['s'])]
        if q: r[k] = (np.median([x['med'] for x in q]), np.mean([x['far'] for x in q])); print(f'{s:5s} {k[0]} against {k[1]}: median {r[k][0]:.3f}, share over 5 voxels {r[k][1]:.3f}, share under half a voxel {np.mean([x["near"] for x in q]):.3f}, pairs {len(q)}')
    if s == 'all' and P: ok3 = all(r['ours', 'main'][n] <= 1.1 * r['main', 'main'][n] for n in (0, 1))
print('R3', W(ok3), '\n\n## R4 wrong wrap, against the published surfaces of PHerc1447'); I = [i for i in fin if S[i]['kind'] != 'random']; w = {}
tot = lambda x: x.get('same', 0) + x.get('wrong', 0) + x.get('between', 0)
for p in PR:
    X = [D['A', p][i, q, 0] for i in I for q in (1, 2, 3) if (i, q, 0) in D['A', p]]; n = max(sum(map(tot, X)), 1); w[p] = (sum(x.get('wrong', 0) for x in X) / n, sum(x.get('wrong', 0) > .05 * max(tot(x), 1) for x in X)); print(f'{p:14s} wrong {w[p][0]:.4f}, unclear {sum(x.get("between", 0) for x in X) / n:.4f} of the compared points; surfaces more than 5 % wrong: {w[p][1]} of {len(X)}; beyond the published surface {sum(x.get("off", 0) for x in X) / max(sum(x.get("off", 0) for x in X) + n, 1):.2f}')
ok4 = bool(I) and w['ours'][0] <= w['main'][0] + .01 and w['ours'][1] <= w['main'][1] + 2
if I:
    d = np.array([np.mean([D['A', 'ours'][i, q, 0].get('wrong', 0) / max(tot(D['A', 'ours'][i, q, 0]), 1) - D['A', 'main'][i, q, 0].get('wrong', 0) / max(tot(D['A', 'main'][i, q, 0]), 1) for q in (1, 2, 3)]) for i in I]); print('ours - main per seed %.4f (95 %% %.4f .. %.4f)' % (d.mean(), *np.quantile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])))
m = [max([x['rss'] for x in R if x['prog'] == p], default=0) for p in ('main', 'ours')]; print('R4', W(ok4), '\n\n## R5 peak memory main %.2f GB, ours %.2f GB' % tuple(m), 'as main (at most 1.5x)' if m[1] <= 1.5 * m[0] else 'LOSS'); print('\nVERDICT "as good as the old one":', W(ok1 and ok2 and ok3 and ok4), '' if len(fin) == len(S) else '(NOT ALL SEEDS DONE)')
