"""select9.py SCROLL VOLKEY UM TAR OUT.npz [min_cm2=1.5]   pieces for r9.py from trace9.py's patches; duplicates are read but counted once (distinct); conflicts = pairs of patches that share papyrus and then run apart by 8 to 40 voxels, counted per cm2 of shared papyrus"""
import sys,io,json,tarfile,os,numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
sys.path[:0]=['./peek'];import peek,witness
def upright(X,v,g):
    """turn the grid so that the scroll axis is vertical in the picture (rows run along z), same spacing"""
    z=np.where(v,X[...,2],np.nan);a=np.arctan2(np.nanmean(z[:,1:]-z[:,:-1]),np.nanmean(z[1:]-z[:-1]));a=(a+np.pi/2)%np.pi-np.pi/2
    if abs(a)<np.radians(3):return X,v,g
    c,s=np.cos(a),np.sin(a);H,W=v.shape;h=int(np.ceil(H*abs(c)+W*abs(s)))+2;w=int(np.ceil(W*abs(c)+H*abs(s)))+2;R,C=np.meshgrid(np.arange(h)-(h-1)/2,np.arange(w)-(w-1)/2,indexing='ij');r=R*c-C*s+(H-1)/2;q=R*s+C*c+(W-1)/2      # new row direction = direction of growing z
    Y,ok=peek.bilin(np.where(v[...,None],X,0),v,r,q);rc=np.clip(np.floor((r[:-1,:-1]+r[1:,1:])/2).astype(int),0,H-2);cc=np.clip(np.floor((q[:-1,:-1]+q[1:,1:])/2).astype(int),0,W-2);G=g[rc,cc]&ok[:-1,:-1]&ok[1:,1:]&ok[1:,:-1]&ok[:-1,1:];rr=np.nonzero(G.any(1))[0];kk=np.nonzero(G.any(0))[0];sl=np.s_[max(rr[0]-3,0):rr[-1]+5,max(kk[0]-3,0):kk[-1]+5];Y,ok=Y[sl],ok[sl];return Y,ok,G[sl][:ok.shape[0]-1,:ok.shape[1]-1]
def main(s,vol,um,tar,out,*kv):
    kw=dict(a.split('=') for a in kv);mn=float(kw.get('min_cm2',1.5));cell=(8*float(um)*1e-4)**2;nb=os.path.dirname(os.path.abspath(__file__))+f'/nb_{s}.npz';U=np.load(nb if os.path.exists(nb) else f'./priv/easy/nb_{s}.npz')['ax'];T=tarfile.open(tar);R={};D={}
    for m in T.getmembers():
        b=T.extractfile(m).read()
        if m.name.endswith('jsonl'):R={r['id']:r for r in map(json.loads,b.decode().splitlines())}
        elif m.name.endswith('.npz') and 'raw' not in m.name:D[os.path.basename(m.name)[:-4]]=dict(np.load(io.BytesIO(b)))
    C=[]
    for i,d in D.items():
        l,k=nd.label(d['G']);n=np.bincount(l.ravel())*cell
        C+=[(n[j],i,l==j) for j in range(1,k+1) if n[j]>=mn]
    C.sort(key=lambda t:-t[0]);trees=[];meta=[];O={};sh=cf=0
    cen=lambda X:(X[:-1,:-1]+X[1:,1:]+X[1:,:-1]+X[:-1,1:])/4
    for a,i,m in C:
        d=D[i];P=cen(d['X'].astype(float))[m];near=np.zeros(len(P),bool)
        for ti,t in trees:
            if ti==i:continue
            e=t.query(P,distance_upper_bound=40,workers=2)[0];h=e<=6
            if h.sum()*cell>=.02:
                sh+=1;q=np.zeros(m.shape,bool);q[m]=h;ring=nd.binary_dilation(q,np.ones((3,3)),iterations=8)[m]&~h;c=ring&(e>8)&(e<40);cf+=c.sum()*cell>=.05
            near|=h
        trees.append((i,cKDTree(P)));rr,cc=np.nonzero(m);sl=np.s_[max(rr.min()-4,0):rr.max()+6,max(cc.min()-4,0):cc.max()+6];X=d['X'][sl].astype(float);v=d['v'][sl];g=m[sl[0].start:sl[0].stop-1,sl[1].start:sl[1].stop-1]
        def nodes(g,v):
            q=np.zeros(v.shape,bool)
            for y,x in((0,0),(0,1),(1,0),(1,1)):q[y:y+g.shape[0],x:x+g.shape[1]]|=g
            return q
        n,_=peek.node_normals(X,v);r=witness.orient(X,n,nodes(g,v),U)[3]
        if r['transposed']:X,v,g=X.transpose(1,0,2),v.T,g.T
        if r['mirrored']:X,v,g=X[:,::-1],v[:,::-1],g[:,::-1]
        X,v,g=upright(X,v,g);n,_=peek.node_normals(X,v);gn=nodes(g,v);z=X[...,2][gn];w=X[gn][:,:2]-np.stack([np.interp(z,U[:,0],U[:,2]),np.interp(z,U[:,0],U[:,1])],-1);o=float(((n[gn][:,:2]*w).sum(-1)>0).mean());id=f'{s}_{len(meta):03d}';F=np.where(v[...,None],X,np.nan)
        meta.append(dict(id=id,scroll=s,vol=vol,patch=i,cm2=float(a),new=float((~near).sum()*cell),strict=float(d['S'][m].mean()),q=8,sm=2.5,sign=1. if o>=.5 else -1.,outward=max(o,1-o),radius_mm=float(np.median(np.linalg.norm(w,axis=-1))*float(um)*1e-3),z=[float(z.min()),float(z.max())],w_mm=g.shape[1]*8*float(um)*1e-3,h_mm=g.shape[0]*8*float(um)*1e-3));O[id+'/F']=F.astype('f4');O[id+'/g']=g
    np.savez_compressed(out,meta=json.dumps(meta),**O);os.chmod(out,0o600);W=np.array([m['cm2'] for m in meta]);print(s,'patches',len(D),'raw %.0f'%sum(r.get('raw',0) for r in R.values()),'| pieces',len(W),'%.0f cm2, distinct %.0f, strict share %.2f'%(W.sum(),sum(m['new'] for m in meta),np.average([m['strict'] for m in meta],weights=W)),'largest %.1f'%W.max(),'| >=40 x 15 mm:',sum(m['w_mm']>=40 and m['h_mm']>=15 for m in meta),'| overlapping pairs',sh,'in conflict',int(cf),'| outward median %.2f'%np.median([m['outward'] for m in meta]))
if __name__=='__main__':main(*sys.argv[1:])
