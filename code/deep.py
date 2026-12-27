"""deep.py PIECES.npz ID OUTDIR off=-30:31:3 [cells=r0:r1,c0:c1] [read=main,v8,hec] [disc=r0:r1,c0:c1,DIAM_UM (map pixels)] : one deep slab of raw scan along the sheet's normal (42 voxels each way, + = away from the axis), read by every reader at shifted depths, both orders. Saves OUTDIR/ID_<reader>.npz with keys o<off>_<order> (u8 = 1+254p, 2 voxels per pixel, 0 = nothing) in the frame of the full piece; disc: main reader when all but a disc is replaced by blank texture"""
import sys,os,json,time,numpy as np,torch,torch.nn.functional as F
W0=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[W0,W0+'/../dl/v8in',W0+'/../dl/hec'];import peek,s24,witness
kw=dict(a.split('=') for a in sys.argv[4:]);pid,out=sys.argv[2:4];os.makedirs(out,exist_ok=True);dev='cuda';Z=np.load(sys.argv[1]);m=[a for a in json.loads(str(Z['meta'])) if a['id']==pid][0];rd=kw.get('read','main,v8,hec').split(',')
off=sorted({o for r in kw.get('off','0:1:1').split(',') for o in range(*map(int,r.split(':')))});X=Z[pid+'/F'].astype(float);G=Z[pid+'/g'].copy();Q=int(m['q']);v=np.isfinite(X).all(-1);X=np.where(v[...,None],X,0);N,_=peek.node_normals(X,v,float(m.get('sm',2.5)));N=N*m['sign'];FH,FW=G.shape[0]*Q,G.shape[1]*Q;r0,r1,c0,c1=0,G.shape[0],0,G.shape[1]
if 'cells' in kw:(r0,r1),(c0,c1)=[map(int,q.split(':')) for q in kw['cells'].split(',')];r1=min(r1,G.shape[0]);c1=min(c1,G.shape[1])
X=X[r0:r1+1,c0:c1+1];N=N[r0:r1+1,c0:c1+1];G=G[r0:r1,c0:c1];H,W=G.shape[0]*Q,G.shape[1]*Q;need=np.repeat(np.repeat(G,Q,0),Q,1);D=42;V=s24.Vol(m['vol'],700);Xt=torch.from_numpy(X.astype('f4')).to(dev);Nt=torch.from_numpy(N.astype('f4')).to(dev);ks=torch.arange(D,-D-1,-1,device=dev).float();S=torch.zeros((2*D+1,H,W),dtype=torch.uint8,device=dev);t0=time.time();B=256
def tb(A,r,c):
    i=r.floor().long().clamp(0,A.shape[0]-2);j=c.floor().long().clamp(0,A.shape[1]-2);f=(r-i).clamp(0,1)[:,None,None];e=(c-j).clamp(0,1)[None,:,None];return A[i][:,j]*(1-f)*(1-e)+A[i+1][:,j]*f*(1-e)+A[i][:,j+1]*(1-f)*e+A[i+1][:,j+1]*f*e
SF=f'{os.environ.get("SLAB","/workspace")}/slab_{pid}_{r0}_{c0}_{H}_{W}.pt'
if os.path.exists(SF):S=torch.load(SF,weights_only=True).to(dev)
else:
  for y in range(0,H,B):
    for x in range(0,W,B):
        o=need[y:y+B,x:x+B]
        if not o.any():continue
        h,w=o.shape;r=(torch.arange(y,y+h,device=dev)+.5)/Q;c=(torch.arange(x,x+w,device=dev)+.5)/Q;p=tb(Xt,r,c).flip(-1);n=tb(Nt,r,c).flip(-1);n=n/n.norm(dim=-1,keepdim=True).clamp_min(1e-9);oo=torch.from_numpy(o).to(dev);q=p[oo];lo=np.maximum(np.floor(q.min(0)[0].cpu().numpy()).astype(int)-D-3,0);hi=np.minimum(np.ceil(q.max(0)[0].cpu().numpy()).astype(int)+D+4,V.shape);b=torch.from_numpy(V.block(lo,hi)).to(dev).float()[None,None];sz=torch.tensor(b.shape[2:],dtype=torch.float32,device=dev)
        for a in range(0,2*D+1,17):S[a:a+17,y:y+h,x:x+w]=(F.grid_sample(b,(2*(p[None]-torch.as_tensor(lo.copy(),dtype=torch.float32,device=dev)+ks[a:a+17,None,None,None]*n[None])/(sz-1)-1).flip(-1)[None],mode='bilinear',align_corners=True)[0,0]*oo).round().clamp(0,255).byte()
os.path.exists(SF) or (torch.save(S.cpu(),SF+'.part'),os.replace(SF+'.part',SF))
print('slab',tuple(S.shape),'%.0f s'%(time.time()-t0),flush=True);nd_=torch.from_numpy(need).to(dev)
def full(a):
    """map at 2 voxels per pixel, in the frame of the whole piece"""
    a=a[:H//2*2,:W//2*2].reshape(H//2,2,W//2,2).mean((1,3));k=nd_[::2,::2];U=np.zeros((FH//2,FW//2),np.uint8);U[r0*Q//2:r0*Q//2+H//2,c0*Q//2:c0*Q//2+W//2]=torch.where(k,1+(254*a.clamp(0,1)).round(),torch.zeros_like(a)).byte().cpu().numpy();return U
PD=f'{out}/parts_{pid}'
def keep(rd,key,fn):
    """one map = one file on disk, so an interruption costs one map"""
    f=f'{PD}/{rd}_{key}.npz'
    if not os.path.exists(f):
        os.makedirs(PD,exist_ok=True);a=fn();h_=open(f+'.part','wb');np.savez_compressed(h_,a);h_.close();os.replace(f+'.part',f);print(rd,key,'%.0f s'%(time.time()-t0),flush=True)
    return np.load(f)['arr_0']
def tiles(T,st,mn=.02):
    f=lambda n:sorted(set(list(range(0,max(n-T,0)+1,st))+[max(n-T,0)]));return [(y,x) for y in f(H) for x in f(W) if need[y:y+T,x:x+T].mean()>mn]
def blend(P,T,win,run,bs):
    A=torch.zeros((H,W),device=dev);C=torch.zeros((H,W),device=dev)
    for i in range(0,len(P),bs):
        q=run(P[i:i+bs])
        for (y,x),z in zip(P[i:i+bs],q):h=min(T,H-y);w=min(T,W-x);A[y:y+h,x:x+w]+=(z*win)[:h,:w];C[y:y+h,x:x+w]+=win[:h,:w]
    return A/C.clamp_min(1e-6)
def lay(o,a,n,rev):L=S[D-o-a:D-o-a+n];return L.flip(0) if rev else L
pr=lambda k,d:sorted({o for r in kw.get(k,d).split(',') for o in range(*map(int,r.split(':')))}) if kw.get(k,d) else off
vo,vi,mo,mi,ho,hi=[pr(k,'') for k in('voff','vin','moff','min','hoff','hin')]
def cut(L,P,t=384):return torch.stack([F.pad(L[:,y:y+t,x:x+t],(0,t-min(t,W-x),0,t-min(t,H-y))) for y,x in P])
if 'hec' in rd:
    import hecate;net=hecate.load_model(W0+'/../dl/hec/hecate_9.6um.pth',dev);um=float(__import__('re').search(r'-([0-9.]+)um-',m['vol'])[1]);st=9.6/um;h2,w2=int(H/st),int(W/st);w=torch.hann_window(64,periodic=False,device=dev);w=(w[:,None]*w[None]).clamp_min(1e-3);nn=F.interpolate(nd_[None,None].float(),size=(h2,w2))[0,0].cpu().numpy();P=[(y,x) for y in range(0,h2-63,32) for x in range(0,w2-63,32) if nn[y:y+64,x:x+64].mean()>.1];R={}
    for o in off:
        z=D-o-torch.arange(7.5,-8,-1,device=dev)*st;i=z.floor().long();f=(z-i)[:,None,None];L0=F.interpolate((S[i].float()*(1-f)+S[i+1].float()*f)[None],size=(h2,w2),mode='bilinear',antialias=False)[0]
        for rev in(0,1):
            if o not in (hi if rev else ho):continue
            def one(rev=rev):
                L=L0.flip(0) if rev else L0;A=torch.zeros((h2,w2),device=dev);C=A.clone()
                for k in range(0,len(P),32):
                    im=torch.stack([L[:,y:y+64,x:x+64] for y,x in P[k:k+32]])[:,None]/255.;va=(im>0).any(2,keepdim=True).expand_as(im)
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):q=net(im,va).float().sigmoid()[:,0]
                    for (y,x),a in zip(P[k:k+32],q):A[y:y+64,x:x+64]+=a*w;C[y:y+64,x:x+64]+=w
                return full(F.interpolate((A/C.clamp_min(1e-6))[None,None],size=(H,W),mode='bilinear')[0,0])
            k_=f'o{o:+d}_{"in" if rev else "out"}';R[k_]=keep('hec',k_,one)
    np.savez_compressed(f'{out}/{pid}_hec.npz',**R);print('hec',len(P),'tiles %.0f s'%(time.time()-t0),flush=True)
if 'v8' in rd:
    from ink8um import InkDetector;from ink8um.inference import gkern
    net=InkDetector.from_pretrained(W0+'/../dl/v8in').cuda().eval();g=gkern(64,1);g=torch.from_numpy((g/g.max()).astype('f4')).to(dev);P=tiles(64,32);R={}
    for o in sorted(set(vo)|set(vi)):
        for rev in(0,1):
            if o not in (vi if rev else vo):continue
            L=lay(o,12,24,rev).clamp(max=200)
            def run(q):
                with torch.inference_mode(),torch.autocast('cuda'):return torch.sigmoid(net(cut(L,q,64).float()/255.).float())[:,0]
            k_=f'o{o:+d}_{"in" if rev else "out"}';R[k_]=keep('v8',k_,lambda:full(blend(P,64,g,run,int(kw.get('vbs',64)))))
    np.savez_compressed(f'{out}/{pid}_v8.npz',**R);print('v8',len(P),'tiles %.0f s'%(time.time()-t0),flush=True)
if 'main' in rd or 'disc' in kw:
    nets=witness.readers(W0+'/../dl/lift',dev);T=384;hw=np.outer(np.hanning(T+2)[1:-1],np.hanning(T+2)[1:-1]).astype('f4')+1e-3;win=torch.from_numpy(hw).to(dev)
    def net2(L,O):
        """L n x 17 x T x T raw, O n x T x T mask -> sqrt(argus x reader)"""
        b=torch.stack([witness.robust_mad(l[None],(k[None]&(l>0))[None])[0] for l,k in zip(L,O)])[:,None];r=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            for net in nets.values():
                f=lambda q:(lambda z:torch.sigmoid((z[0] if isinstance(z,(list,tuple)) else z).float()).reshape(len(q),T,T))((lambda z:z['ink'] if isinstance(z,dict) else z)(net(q)));r.append((f(b)+torch.flip(f(torch.flip(b,(3,4))),[1,2]))/2)
        return (r[0]*r[1]).sqrt()
if 'disc' in kw:
    a,b,dm=kw['disc'].split(',');(y0,y1),(x0,x1)=[[2*int(t) for t in q.split(':')] for q in(a,b)];y0-=r0*Q;y1-=r0*Q;x0-=c0*Q;x1-=c0*Q;P=tiles(T,192,.98);L=lay(0,8,17,0).float();um=9.362
    e=[float(net2(cut(L,[q]),cut(nd_[None].float(),[q])[:,0]>0).quantile(.99)) for q in P];by,bx=P[int(np.argmin(e))];print('blank tile p99 %.2f of'%min(e),len(P),flush=True);yy,xx=torch.meshgrid(torch.arange(T,device=dev)-T/2,torch.arange(T,device=dev)-T/2,indexing='ij');R={}
    for d in map(float,dm.split('+')):
        al=((d/2/um-(yy**2+xx**2).sqrt())/4+.5).clamp(0,1);g=int(500/um);C=[(y,x) for y in range(y0+g//2,y1,g) for x in range(x0+g//2,x1,g) if T//2<=y<H-T//2 and T//2<=x<W-T//2 and need[y,x]];full_=torch.ones((T,T),dtype=torch.bool,device=dev)
        for rev in(0,1):
            L=lay(0,8,17,rev).float();bg=L[:,by:by+T,bx:bx+T];A=torch.zeros((H,W),device=dev)
            for i in range(0,len(C),8):
                c=C[i:i+8];k=cut(L,[(y-T//2,x-T//2) for y,x in c]);mk=cut(nd_[None].float(),[(y-T//2,x-T//2) for y,x in c]);w_=al*mk;q=net2(k*w_+bg[None]*(1-w_),full_[None].expand(len(c),T,T))
                for (y,x),z in zip(c,q):A[y-g//2:y+g-g//2,x-g//2:x+g-g//2]=z[T//2-g//2:T//2+g-g//2,T//2-g//2:T//2+g-g//2]
            R[f'd{int(d)}_{"in" if rev else "out"}']=full(A)
    np.savez_compressed(f'{out}/{pid}_disc.npz',**R);print('disc',len(C),'points %.0f s'%(time.time()-t0),flush=True)
if 'main' in rd:
    P=tiles(T,192);R={}
    for o in sorted(set(mo)|set(mi)):
        for rev in(0,1):
            if o not in (mi if rev else mo):continue
            L=lay(o,8,17,rev).float();k_=f'o{o:+d}_{"in" if rev else "out"}';R[k_]=keep('main',k_,lambda:full(blend(P,T,win,lambda q:net2(cut(L,q),cut(nd_[None].float(),q)[:,0]>0),8)))
    np.savez_compressed(f'{out}/{pid}_main.npz',**R);print('main',len(P),'tiles %.0f s'%(time.time()-t0),flush=True)
print('DEEP DONE')
