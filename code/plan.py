"""plan.py SCROLL MAP.npy UM GENS NSEEDS : best band and seeds; axis from the sheet normals. Writes priv/easy/plan_SCROLL.json + axis"""
import sys,json,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d
s,f,um,gens,ns=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]);P='./priv/easy/'
A=np.load(f);A=A[A[:,3]>.05];C=A[:,:3]+96;F=A[:,3:];n=F[:,10:13];e=((F[:,8]<4)&(F[:,3]>.2)&(F[:,9]<.05)).astype(float)
# continuous easiness: thin, planar, few merges
q=np.clip((3.5-F[:,8])/1.5,0,1)*np.clip((F[:,3]-.05)/.3,0,1)*np.clip(1-F[:,9]/.1,0,1)
# axis per slab: point closest to all normal lines in the xy plane
zz=np.arange(0,C[:,0].max()+1,600);ax=[]
for z in zz:
    w=(abs(C[:,0]-z)<900)&(e>0)
    if w.sum()<60:ax.append([z,np.nan,np.nan]);continue
    d=n[w][:,1:];d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6);p=C[w][:,1:];c=np.median(p,0)
    for _ in range(12):
        M=np.eye(2)[None]-d[:,:,None]*d[:,None];r=np.einsum('nij,nj->ni',M,p-c);W=1/np.maximum(np.linalg.norm(r,axis=1),60);c=np.linalg.solve((M*W[:,None,None]).sum(0),(np.einsum('nij,nj->ni',M,p)*W[:,None]).sum(0))
    ax.append([z,*c])
ax=np.array(ax);k=np.isfinite(ax[:,1]);ax[:,1]=np.interp(ax[:,0],ax[k,0],ax[k,1]);ax[:,2]=np.interp(ax[:,0],ax[k,0],ax[k,2]);ax[:,1:]=uniform_filter1d(ax[:,1:],3,axis=0)
a=np.stack([np.interp(C[:,0],ax[:,0],ax[:,i]) for i in(1,2)],1);R=C[:,1:]-a;r=np.linalg.norm(R,axis=1);al=abs((R/np.maximum(r,1)[:,None]*n[:,1:]).sum(1));print(s,'axis: radial alignment median (easy) %.2f'%np.median(al[e>0]),'radius q50,95 mm %.0f %.0f'%tuple(np.quantile(r,[.5,.95])*um/1000))
# neighbourhood along the sheet: cylinder coordinates; +-8 mm in arc and z, +-1.5 mm in radius
th=np.arctan2(R[:,0],R[:,1]);mm=um/1000;T=cKDTree(C);half=9/mm;Q=np.zeros(len(C));cand=np.flatnonzero(q>.4)
rng=np.random.default_rng(0);cand=rng.permutation(cand)[:60000]
for i in cand:
    j=np.array(T.query_ball_point(C[i],half*1.3));dr=r[j]-r[i];da=np.angle(np.exp(1j*(th[j]-th[i])))*r[i];w=(abs(dr)<2.2/mm)&(abs(da)<half)&(abs(C[j,0]-C[i,0])<half);full=(2*half/192)**2*(4.4/mm/192);Q[i]=q[j][w].sum()/full
hz=np.histogram(C[cand][Q[cand]>np.quantile(Q[cand],.9)][:,0],np.arange(0,C[:,0].max()+4800,600))[0];print('best-decile candidates by 5.6 mm slab',hz.tolist());print('neighbourhood score quantiles 50 90 99 max',np.quantile(Q[cand],[.5,.9,.99,1]).round(2))
np.savez(P+f'nb_{s}.npz',C=C,q=q,Q=Q,r=r,th=th,ax=ax,n=n,e=e)
H=int(float(sys.argv[6])/mm) if len(sys.argv)>6 else int(45/mm)   # band height
best=max(np.arange(0,max(C[:,0].max()-H,1),300),key=lambda z:np.sort(Q[(C[:,0]>z+1000)&(C[:,0]<z+H-1000)])[-400:].sum());z0,z1=int(best),int(best+H);w=np.flatnonzero((C[:,0]>z0+1200)&(C[:,0]<z1-1200)&(Q>0));o=w[np.argsort(-Q[w])];S=[]
for i in o:                                                       # seeds: apart along the sheet (12 mm) or in depth (0.45 mm)
    if all(abs(r[i]-r[j])>.45/mm or abs(np.angle(np.exp(1j*(th[i]-th[j]))))*r[i]>16/mm or abs(C[i,0]-C[j,0])>16/mm for j in S):S.append(i)
    if len(S)>=ns:break
G=gens*20+200;b=[[max(z0,0),z1]]+[[int(max(C[S][:,k].min()-G,0)),int(C[S][:,k].max()+G)] for k in(1,2)];print('band',z0,z1,'seeds',len(S),'score of seeds %.2f..%.2f'%(Q[S].max(),Q[S].min()),'box',b,'radius mm',np.round(np.quantile(r[S]*mm,[0,.5,1]),1))
json.dump(dict(um=um,box=b,gens=gens,seeds=[[int(v) for v in C[i]]+[round(float(Q[i]),3)] for i in S]),open(P+f'plan_{s}.json','w'))
