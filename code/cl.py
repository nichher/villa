import json,numpy as np,collections
R=json.load(open('fa.json'));px=2*9.362/1000
rows=[]
for k,v in R.items():
    c=v['c'];best=0;bi=None
    if c:
        xy=np.array([[(q['c'])*px+q['w']/2,(q['r'])*px+q['h']/2] for q in c])
        for i in range(len(c)):
            n=int(((abs(xy[:,0]-xy[i,0])<=6)&(abs(xy[:,1]-xy[i,1])<=11)).sum())
            if n>best:best=n;bi=xy[i].round(1).tolist()
    rows.append((best,k,v['n'],v['cm2'],bi))
rows.sort(reverse=True)
for r in rows[:40]:print(r)
for o in('out','in','shuf'):
    for grp,sel in(('0826*',lambda k:'0826' in k),('other easy',lambda k:'0826' not in k and 'ctl9' not in k and '/v8' not in k and '/l' not in k),('known ctl9',lambda k:'ctl9' in k)):
        b=[r[0] for r in rows if r[1].endswith(o+'.npz') and sel(r[1]) and '/v8' not in r[1]]
        if b:print(o,grp,'maps',len(b),'cm2 %.0f'%sum(r[3] for r in rows if r[1].endswith(o+'.npz') and sel(r[1]) and '/v8' not in r[1]),'cluster size hist',sorted(collections.Counter(b).items()))
