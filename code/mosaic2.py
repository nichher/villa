"""mosaic2.py SETS OUTNAME : largest connected sheet around 0826o_006. A sheet is joined when it shares at least 2 cm2 of papyrus (within 6 voxels) with what is already placed, a rigid fit is good to .25 mm, and parts of it that fall on placed ground but are other papyrus in 3D (more than 14 voxels away: it has changed wrap there) are cut away with a .75 mm rim; only what stays connected to at least 1 cm2 of agreeing papyrus is used. Geometry only, the same sheets for both layer orders, plain mean, no retouching"""
import sys;sys.path[:0]=['./easy'];from K6 import *
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
S=sys.argv[1].split(',');name=sys.argv[2];C={}
for q in S:
    Z=np.load(P+f's{q}.npz')
    for m in json.loads(str(Z['meta'])):
        i=m['id']
        if all(os.path.exists(P+f'{q}/{i}_{o}.npz') for o in('out','in')):X,xy,_=cells(Z,i,q,'out');C[i]=(q,X,xy)
KP={};PL={'0826o_006':(np.eye(2),np.zeros(2))};XR=C['0826o_006'][1];xyR=C['0826o_006'][2];rej={};ch=True;log=[('0826o_006',0,0,1)]
while ch:
    ch=False;T=cKDTree(XR);best=None
    for i,(q,X,xy) in C.items():
        if i in PL or rej.get(i)==len(XR):continue
        f=fit(X,xy,XR,xyR);rej[i]=len(XR)
        if f is None or f[3]<2 or f[2]>.25:continue
        w=xy@f[0].T+f[1];d,k=cKDTree(xyR).query(w,distance_upper_bound=.1);h=np.isfinite(d);dd=np.full(len(X),np.nan);dd[h]=np.linalg.norm(X[h]-XR[k[h]],axis=1);same=(dd[h]<14).mean()
        rc=(xy/(4*mm)).astype(int)[:,::-1];sh=rc.max(0)+1;bad=np.zeros(sh,bool);al=np.zeros(sh,bool);ag=np.zeros(sh,bool);al[tuple(rc.T)]=1;bad[tuple(rc[h&(dd>=14)].T)]=1;ag[tuple(rc[h&(dd<14)].T)]=1;bad=nd.binary_opening(bad,np.ones((3,3)));al&=~nd.binary_dilation(bad,np.ones((3,3)),iterations=10);lb,n_=nd.label(al);cnt=np.bincount(lb[ag&al],minlength=n_+1)*(8*9.362e-4)**2;cnt[0]=0;kp=(cnt>=1)[lb]
        if not kp.any():log.append((i,'REJECT other wrap',round(f[3],1),round(float(same),2)));continue
        rej.pop(i);b=(f[3]*same,i,f,w,same,kp,kp[tuple(rc.T)])
        if best is None or b[0]>best[0]:best=b
    if best:
        a,i,f,w,same,kp,kc=best;PL[i]=(f[0],f[1]);KP[i]=kp;log.append((i,round(a,1),round(f[2],2),round(float(same),2)));d=cKDTree(XR).query(C[i][1],distance_upper_bound=6)[0];n=~np.isfinite(d)&kc;XR=np.vstack([XR,C[i][1][n]]);xyR=np.vstack([xyR,w[n]]);ch=True
s=.0374;x0,y0=xyR.min(0)-1;x1,y1=xyR.max(0)+1;W,H=int((x1-x0)/s),int((y1-y0)/s);R={}
for o in('out','in'):
    A=np.zeros((H,W),np.float32);N=np.zeros((H,W),np.uint8)
    for i,(Q,t) in PL.items():
        q=C[i][0];u=np.load(P+f'{q}/{i}_{o}.npz')['arr_0'];yy,xx=np.mgrid[0:H,0:W];p=np.stack([x0+(xx+.5)*s,y0+(yy+.5)*s],-1);b=(p-t)@Q;c=(b[...,0]/mm).astype(int);r=(b[...,1]/mm).astype(int);k=(b[...,0]>=0)&(b[...,1]>=0)&(c<u.shape[1])&(r<u.shape[0]);w=np.zeros((H,W),np.float32);w[k]=u[r[k],c[k]]
        if i in KP:K=np.pad(KP[i],((0,60),(0,60)));w[k]*=K[np.minimum(r[k]//4,K.shape[0]-1),np.minimum(c[k]//4,K.shape[1]-1)]
        g=w>0;A[g]+=w[g]-1;N[g]+=1
    R[o]=np.where(N>0,A/np.maximum(N,1),0).astype(np.uint8);R['n']=N
np.savez_compressed(P+name+'.npz',out=R['out'],inn=R['in'],n=R['n'],org=np.array([x0,y0]),log=json.dumps(log),pl=json.dumps({i:[Q.tolist(),t.tolist()] for i,(Q,t) in PL.items()}))
print(len(PL),'sheets, area %.1f cm2, %.0f x %.0f mm'%((R['n']>0).sum()*s*s/100,W*s,H*s),'rejected',len({l[0] for l in log if l[1]=='REJECT other wrap'}-set(PL)))
g=np.where(R['n']>0,R['out'],0);im=Image.fromarray(np.vstack([R['out'],np.full((20,W),90,np.uint8),R['in']]));d=ImageDraw.Draw(im);L=int(10/s);d.rectangle([20,20,20+L,28],fill=255);im.save(f'./work/{name}.png');print(im.size)
