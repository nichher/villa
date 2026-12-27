"""autofollow.py PLACES.json NAME [rounds=1] [cap=60] [threads=16] : when a place shows letters, look at the layers around it by itself.
PLACES: [{name, npz, id, box:[r0,r1,c0,c1] (map pixels of 2 voxels), hit:true/false}]; places without a hit go through exactly the same steps (they give the chance level).
1 STACK  every place + 15 mm around it is read on parallel surfaces -28..28 voxels, step 4 (deep.py, main reader, both orders).
2 FOLLOW seeds beyond the trusted edge (box + 3 mm) on all four sides: at two points per side the m7 prediction is cut along the normal, every sheet found within +-40 voxels gets a seed (at most 5 per point); all are grown (fast tracer), moved onto the predicted sheet (follow.py) and kept as BRANCHES.
3 JOIN   by geometry only: a branch is JOINED to its parent when at least .5 cm2 is the same papyrus (5 voxels) and less than 20 % of the common ground lies on another sheet (more than 10 voxels off); otherwise it is a NEIGHBOUR branch, labelled by its median distance along the normal. The joined ones carry on in the next round, the others too, as long as the cap allows (joined first, then by distance).
4 READ   every branch, both orders, never chosen by its ink. cap = cm2 read per place and round; the same for all places.
5 STOP   torn papyrus (no new seeds), 70 mm from the hit, rounds, cap.
Writes out/af_NAME/: state.json (all branches, joins, placement in the frame of the first sheet), <place>_r<k>.npz pieces, maps. Resumes by itself. Prints counts only"""
import os;os.environ.setdefault('W','./work')
import sys,os,json,subprocess,shutil,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
H=Path(__file__).resolve().parent;R0=H.parent;sys.path[:0]=[str(H)];import geom,trace as TR
VS=9.362;V='PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr';mm=2*VS/1000;CELL=(8*VS*1e-4)**2
kw=dict(a.split('=') for a in sys.argv[3:]);PL=json.load(open(sys.argv[1]));name=sys.argv[2];O=R0/f'out/af_{name}';O.mkdir(parents=True,exist_ok=True);ST=O/'state.json';S=json.load(open(ST)) if ST.exists() else {};W0=Path('./work');src=W0/'0826';box=json.load(open(H/'pl_0826m.json'))['0826']
save=lambda:(ST.with_suffix('.tmp').write_text(json.dumps(S)),ST.with_suffix('.tmp').rename(ST));say=lambda *a:print(*a,flush=True)
def piece(Z,i):
    """cell centres: 3D xyz, picture position mm, normals (away from the axis)"""
    m=[a for a in json.loads(str(Z['meta'])) if a['id']==i][0];F=Z[i+'/F'].astype(float);v=np.isfinite(F).all(-1);N,_=geom.node_normals(np.where(v[...,None],F,0),v,2.5);C=(F[:-1,:-1]+F[1:,1:])/2;g=Z[i+'/g']&np.isfinite(C).all(-1);r,c=np.nonzero(g);return C[g],np.stack([(c+.5)*4*mm,(r+.5)*4*mm],1),N[:-1,:-1][g]*m['sign']
def rigid(A,B):
    a,b=A.mean(0),B.mean(0);U,_,Vt=np.linalg.svd((A-a).T@(B-b));D=np.diag([1,np.sign(np.linalg.det(Vt.T@U.T))]);R=Vt.T@D@U.T;return R,b-R@a
def place(X,xy,P):
    """rigid placement of a sheet next to (or on) the placed ground P = (X, w, n); the partner is the nearest placed point within 45 voxels. Returns R, t, error mm, shared cm2, share on another sheet, median signed distance"""
    d,k=cKDTree(P[0]).query(X,distance_upper_bound=45);q=np.isfinite(d);D=((X[q]-P[0][k[q]])*P[2][k[q]]).sum(1);side=np.sqrt(np.maximum(d[q]**2-D**2,0));ok=side<8
    if ok.sum()*CELL<.3:return None
    A,B=xy[q][ok],P[1][k[q]][ok];R,t=rigid(A,B);e=np.linalg.norm(A@R.T+t-B,axis=1);z=e<np.median(e)*2.5+.05;R,t=rigid(A[z],B[z]);D=D[ok];return R,t,float(np.median(e)),float((abs(D)<5).sum()*CELL),float((abs(D)>10).mean()),float(np.median(D))
def cut(M,x,n,r=40):
    ks=np.arange(-r,r+1);L=(x+ks[:,None]*n)[:,::-1];m=M.at(np.rint(L).astype(np.int64));m[1:-1]|=m[:-2]&m[2:];e=np.flatnonzero(np.diff(np.r_[0,m.astype(int),0]));return sorted([((a+b-1)/2-r) for a,b in zip(e[::2],e[1::2]) if b-a>=2],key=abs)[:5]
M=TR.Mask(src/'v.zarr')
for p in PL:                                                            # start: the sheet itself
    s=S.setdefault(p['name'],dict(place=p,stack=0,round=0,branches=[]));r0,r1,c0,c1=p['box']
    if not s['branches']:s['branches']=[dict(id=p['id'],npz=p['npz'],round=0,joined=True,R=[[1,0],[0,1]],t=[0,0],dist=0,parent=None,edge=[c0*mm-3,c1*mm+3,r0*mm-3,r1*mm+3])]
save()
for k in range(1,int(kw.get('rounds',1))+1):
    for p in PL:                                                        # seeds
        s=S[p['name']];n=p['name'];r0,r1,c0,c1=p['box'];tag=f'{n}_r{k}'
        if s['round']>=k:continue
        ground=[]
        for b in s['branches']:
            if b['round']==k-1 or k==1:Z=np.load(R0/b['npz']);X,xy,N=piece(Z,b['id']);ground.append((b,X,xy@np.array(b['R']).T+np.array(b['t']),N))
        seeds=[];par=[];cx,cy=(c0+c1)/2*mm,(r0+r1)/2*mm;hw,hh=(c1-c0)/2*mm+3,(r1-r0)/2*mm+3;used=[]
        for b,X,w,N in sorted(ground,key=lambda g:(not g[0]['joined'],abs(g[0]['dist']))):
            far=[(1,0),(-1,0),(0,1),(0,-1)] if k==1 else [b['dir']];T=cKDTree(w)
            for dx,dy in far:
                for off in(-.5,.5):
                    if k==1:q=np.array([cx+dx*(hw+2)+dy*off*hw,cy+dy*(hh+2)+dx*off*hh])
                    else:
                        u=w@np.array([dx,dy]);lat=w@np.array([dy,dx]);q0=np.quantile(lat,.5+off*.5);z=np.flatnonzero(abs(lat-q0)<1.)
                        if len(z)<20:continue
                        q=w[z[u[z].argmax()]]-1.5*np.array([dx,dy])
                    d,j=T.query(q)
                    if d>3 or np.linalg.norm(q-[cx,cy])>70:continue                # torn or far enough
                    for o in cut(M,X[j],N[j]):
                        y=(X[j]+o*N[j])[::-1]
                        if all(box['box'][a][0]+300<y[a]<box['box'][a][1]-300 for a in range(3)) and all(np.linalg.norm(y-u_)>12 for u_ in used):used.append(y);seeds.append([int(round(a)) for a in y]+[1.]);par.append([b['id'],[dx,dy]])
        if seeds:
            wd=Path(f'./work/af_{name}/{tag}');(wd/'0826').mkdir(parents=True,exist_ok=True)
            for l in('v.zarr','g'):
                if not (wd/'0826'/l).exists():(wd/'0826'/l).symlink_to(src/l)
            q=dict(box,seeds=seeds,gens=45,hours=.3);(H/f'pl_af_{tag}.json').write_text(json.dumps({'0826':q}));shutil.copy(H/'trace9f.py',H/f'trace9f_{tag}.py');z=(H/f'trace9f_{tag}.py');z.write_text(z.read_text().replace('/tr_{sc}.tar',f'/tr_af_{tag}.tar'))
            subprocess.run([sys.executable,'-u',str(z),str(H/f'pl_af_{tag}.json'),'0.3',kw.get('threads','16')],env=dict(os.environ,W=str(wd),GROW='./work/tools/ours/vc_grow_seg_from_seed',OPENBLAS_NUM_THREADS='1'),stdout=open(O/f'{tag}.trace','w'),stderr=subprocess.STDOUT);z.unlink();shutil.copy(H/'nb_0826.npz',H/f'nb_{tag}.npz')
            subprocess.run([sys.executable,str(H/'select9.py'),tag,V,str(VS),str(H/f'tr_af_{tag}.tar'),str(O/f'{tag}.npz'),'min_cm2=1'],stdout=open(O/f'{tag}.sel','w'),stderr=subprocess.STDOUT)
        new=[]
        if seeds and (O/f'{tag}.npz').exists():                                   # join by geometry
            Z=np.load(O/f'{tag}.npz');dirs={tuple(a[:3]):b for a,b in zip(seeds,par)}
            for m in json.loads(str(Z['meta'])):
                X,xy,N=piece(Z,m['id']);best=None
                for b,X0,w0,N0 in ground:
                    f=place(X,xy,(X0,w0,N0))
                    if f and (best is None or (f[3],-f[4])>(best[1][3],-best[1][4])):best=(b,f)
                if best is None:continue
                b,f=best;w=xy@f[0].T+f[1];e=w.mean(0)-[cx,cy];a=[float(e[0]/hw),float(e[1]/hh)];dr=[int(np.sign(a[0])),0] if abs(a[0])>abs(a[1]) else [0,int(np.sign(a[1]))];new.append(dict(id=m['id'],npz=f'out/af_{name}/{tag}.npz',round=k,parent=b['id'],joined=bool(b['joined'] and f[3]>=.5 and f[4]<.2 and f[2]<.3),R=f[0].tolist(),t=f[1].tolist(),err=f[2],shared=f[3],other=f[4],dist=f[5]+b['dist'],cm2=m['cm2'],dir=dr,z=m['z']))
        new.sort(key=lambda b:(not b['joined'],abs(b['dist']),b['id']));c=0
        for b in new:b['read']=c<float(kw.get('cap',60));c+=b['cm2']*b['read']
        s['branches']+=new;s['round']=k;save();say(n,'round',k,'seeds',len(seeds),'branches',len(new),'joined',sum(b['joined'] for b in new),'to read %.0f cm2'%c)
    for p in PL:                                                        # reading, resumable: a map that exists is skipped
        tag=f"{p['name']}_r{k}";s=S[p['name']];ids=[b['id'] for b in s['branches'] if b['round']==k and b['read']]
        if not ids or (O/f'{tag}_read').exists():continue
        Z=np.load(O/f'{tag}.npz');np.savez_compressed(O/f'{tag}_sel.npz',meta=json.dumps([m for m in json.loads(str(Z['meta'])) if m['id'] in ids]),**{q:Z[q] for q in Z.files if q.split('/')[0] in ids})
        if subprocess.run([sys.executable,'-u',str(H/'r9.py'),str(O/f'{tag}_sel.npz'),str(O/'maps'),str(R0/'dl/lift'),'vars=out,in','cap=1200'],stdout=open(O/f'{tag}.read','w'),stderr=subprocess.STDOUT).returncode==0:(O/f'{tag}_read').touch()
        say(p['name'],'round',k,'read',len(ids))
for p in PL:                                                            # depth stack
    s=S[p['name']];r0,r1,c0,c1=p['box'];g=int(15/mm)
    if s['stack']:continue
    c=lambda a,b:f'{max(a-g,0)//4}:{(b+g)//4}'
    if subprocess.run([sys.executable,'-u',str(H/'deep.py'),str(R0/p['npz']),p['id'],str(O/f"stack_{p['name']}"),'off=0:1','read=main','moff=-28:29:4','min=-28:29:4',f'cells={c(r0,r1)},{c(c0,c1)}'],stdout=open(O/f"{p['name']}.stack",'w'),stderr=subprocess.STDOUT).returncode==0:s['stack']=1;save()
    say(p['name'],'stack',s['stack'])
say('AUTOFOLLOW DONE')
