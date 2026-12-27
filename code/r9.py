"""r9.py PIECES.npz OUTDIR LIFTDIR [vars=out,in,shuf]    9 um readers argus-v3 x reader-v3 on pieces given in the scroll's own 9 um voxels (same recipe as sheets/w9.py: 17 layers one voxel apart, tile 384, stride 192, mean with the 180 degree turn).
meta per piece: id, vol (bucket key), sign, q (voxels per grid cell), cm2. OUT <id>_<var>.npy u8 = sqrt(argus*reader), 2 voxels per pixel; <id>_<var>_a.npy argus alone"""
import sys,os,json,time,itertools
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import peek,witness,s24
from concurrent.futures import ThreadPoolExecutor
T=384;S=192
def main(pz,out,lift,*kv):
    import torch,torch.nn.functional as F
    kw=dict(a.split('=') for a in kv);vs=kw.get('vars','out,in').split(',');Z=np.load(pz);meta=json.loads(str(Z['meta']));os.makedirs(out,exist_ok=True);dev='cuda';nets=witness.readers(lift,dev);win=torch.from_numpy(np.outer(np.hanning(T+2)[1:-1],np.hanning(T+2)[1:-1]).astype(np.float32)+1e-3).to(dev);vols={};perm=torch.from_numpy(np.random.default_rng(17).permutation(17)).to(dev);ex=ThreadPoolExecutor(6);cm=0;t0=time.time();A3=kw.get('a3','0')=='1'
    if 'part' in kw:a_,b_=map(int,kw['part'].split('/'));meta=meta[a_::b_]
    for m in meta:
        vv=[v for v in vs if not os.path.exists(f'{out}/{m["id"]}_{v}.npz')]
        if not vv:continue
        V=vols.get(m['vol']) or vols.setdefault(m['vol'],s24.Vol(m['vol'],int(kw.get('cap',1000))));X=Z[m['id']+'/F'].astype(float);g=Z[m['id']+'/g'];v=np.isfinite(X).all(-1);X=np.where(v[...,None],X,0);N,mk=peek.node_normals(X,v,float(m.get('sm',1.5)));N=N*m['sign'];Q=int(m['q']);H,W=g.shape[0]*Q,g.shape[1]*Q
        gd=np.zeros(v.shape,bool)
        for y_,x_ in((0,0),(0,1),(1,0),(1,1)):gd[y_:y_+g.shape[0],x_:x_+g.shape[1]]|=g
        ok=np.repeat(np.repeat(g,Q,0),Q,1);acc={(r,o):torch.zeros((H,W),device=dev) for r in list(nets)+['a3'] for o in vv};ws=torch.zeros((H,W),device=dev)
        st=lambda n:sorted(set(list(range(0,max(n-T,0)+1,S))+[max(n-T,0)]))
        def prep(yx):
            y,x=yx;sl=np.s_[y:y+T,x:x+T];o=ok[sl]
            if o.mean()<.02:return None
            i0,j0=y//Q,x//Q;i1,j1=(y+T)//Q+2,(x+T)//Q+2;vv_=v[i0:i1,j0:j1]&gd[i0:i1,j0:j1]
            if not vv_.any():return None
            q=X[i0:i1,j0:j1][vv_][:,::-1];lo=np.maximum(np.floor(q.min(0)).astype(int)-14,0);hi=np.minimum(np.ceil(q.max(0)).astype(int)+15,V.shape)
            if (hi-lo).min()<2 or (hi-lo).prod()>4e8:return None
            h,w=o.shape;return y,x,h,w,lo,np.pad(o,((0,T-h),(0,T-w))),V.block(lo,hi)
        Xt=torch.from_numpy(X.astype('f4')).to(dev);Nt=torch.from_numpy(N.astype('f4')).to(dev)
        def tb(A,r,c):
            i=r.floor().long().clamp(0,A.shape[0]-2);j=c.floor().long().clamp(0,A.shape[1]-2);f=(r-i).clamp(0,1)[:,None,None];e=(c-j).clamp(0,1)[None,:,None];return A[i][:,j]*(1-f)*(1-e)+A[i+1][:,j]*f*(1-e)+A[i][:,j+1]*(1-f)*e+A[i+1][:,j+1]*f*e
        def bounded(L,n=10):
            it=iter(L);q=[ex.submit(prep,a) for a in itertools.islice(it,n)]
            while q:
                r=q.pop(0).result();q+=[ex.submit(prep,a) for a in itertools.islice(it,1)];yield r
        for r in bounded([(y,x) for y in st(H) for x in st(W)]):
            if r is None:continue
            y,x,h,w,lo,o,blk=r;blk=torch.from_numpy(blk).to(dev).float()[None,None];size=torch.tensor(blk.shape[2:],dtype=torch.float32,device=dev);oo=torch.from_numpy(o).to(dev);rr=(torch.arange(y,y+T,device=dev)+.5)/Q;cc=(torch.arange(x,x+T,device=dev)+.5)/Q;p=tb(Xt,rr,cc).flip(-1)-torch.as_tensor(lo.copy(),dtype=torch.float32,device=dev);n=tb(Nt,rr,cc).flip(-1);n=n/n.norm(dim=-1,keepdim=True).clamp_min(1e-9);ks=torch.arange(10,-11,-1,device=dev).float()
            L=F.grid_sample(blk,(2*(p[None]+ks[:,None,None,None]*n[None])/(size-1)-1).flip(-1)[None],mode='bilinear',padding_mode='zeros',align_corners=True)[0,0]
            mk=lambda lay:witness.robust_mad(lay[None],(oo[None]&(lay>0))[None])[:,None]
            LLs=[L if od=='out' else L.flip(0) if od=='in' else torch.cat([L[:2],L[2:19][perm],L[19:]]) for od in vv];B=torch.cat([mk(l[2:19]) for l in LLs]);n0=len(vv)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                for rn,net in nets.items():
                    f=lambda q:(lambda z:torch.sigmoid((z[0] if isinstance(z,(list,tuple)) else z).float()).reshape(len(q),T,T))((lambda z:z['ink'] if isinstance(z,dict) else z)(net(q)))
                    z=f(torch.cat([B,torch.flip(B,(3,4))]));pr=(z[:n0]+torch.flip(z[n0:],[1,2]))/2
                    for i,od in enumerate(vv):acc[rn,od][y:y+h,x:x+w]+=(pr[i]*win)[:h,:w]
                    if rn=='argus-v3' and A3:
                        q3=(pr+f(torch.cat([mk(l[0:17]) for l in LLs]))+f(torch.cat([mk(l[4:21]) for l in LLs])))/3
                        for i,od in enumerate(vv):acc['a3',od][y:y+h,x:x+w]+=(q3[i]*win)[:h,:w]
            ws[y:y+h,x:x+w]+=win[:h,:w]
        ok2=ok[::2,::2]
        for od in vv:
            d={rn:(acc[rn,od]/ws.clamp_min(1e-6)).reshape(H//2,2,W//2,2).mean((1,3)).cpu().numpy() for rn in list(nets)+['a3']};u=lambda q:np.where(ok2,1+np.rint(254*np.clip(q,0,1)),0).astype(np.uint8);A3 and np.savez_compressed(f'{out}/{m["id"]}_{od}_a3.npz',u(np.sqrt(d['a3']*d['reader-v3'])));np.savez_compressed(f'{out}/{m["id"]}_{od}.npz',u(np.sqrt(d['argus-v3']*d['reader-v3'])))
        if kw.get('sep')=='1':np.savez_compressed(f'{out}/{m["id"]}_sep.npz',**{f'{od}_{rn}':np.where(ok2,1+np.rint(254*np.clip((acc[rn,od]/ws.clamp_min(1e-6)).reshape(H//2,2,W//2,2).mean((1,3)).cpu().numpy(),0,1)),0).astype(np.uint8) for od in vv for rn in list(nets)+['a3']})
        cm+=m['cm2'];print('%5.0fs'%(time.time()-t0),m['id'],'%.1f cm2 | all %.1f'%(m['cm2'],cm),flush=True)
    open(out+'/DONE','w').write('ok');print('R9 DONE',flush=True)
if __name__=='__main__':main(*sys.argv[1:])
