"""all sheets that join 0826o_006 (rigid fit on at least 2 cm2 of shared papyrus, error below .2 mm), laid into its picture frame; mean over the sheets; no retouching; same grey scale (0 to 1 -> 0 to 255) for both layer orders"""
import sys;sys.path[:0]=['./easy','./work'];from K6 import *
from PIL import Image,ImageDraw
Z0=np.load(P+'s0826o.npz');XR,xyR,_=cells(Z0,'0826o_006','0826o','out');X0,X1,Y0,Y1=-6,62,-2,54;s=.0374;W,H=int((X1-X0)/s),int((Y1-Y0)/s);out=[];use=[]
def lay(o):
    A=np.zeros((H,W));N=np.zeros((H,W))
    for q in('0826o','0826k','0826l','0826n'):
        Z=np.load(P+f's{q}.npz')
        for m in json.loads(str(Z['meta'])):
            i=m['id'];f0=P+f'{q}/{i}_{o}.npz'
            if not os.path.exists(f0):continue
            if i=='0826o_006':R,t,e,a=np.eye(2),np.zeros(2),0,99
            else:
                X,xy,v=cells(Z,i,q,o);f=fit(X,xy,XR,xyR)
                if f is None or f[3]<2 or f[2]>.2:continue
                R,t,e,a=f
            if o=='out':use.append((i,round(a,1),round(e,2)))
            u=np.load(f0)['arr_0'];yy,xx=np.mgrid[0:H,0:W];p=np.stack([X0+(xx+.5)*s,Y0+(yy+.5)*s],-1);b=(p-t)@R;c=(b[...,0]/mm).astype(int);r=(b[...,1]/mm).astype(int);k=(c>=0)&(r>=0)&(c<u.shape[1])&(r<u.shape[0]);w=np.zeros((H,W));w[k]=u[r[k],c[k]];g=w>0;A[g]+=w[g]-1;N[g]+=1
    return np.where(N>0,A/np.maximum(N,1),0).astype(np.uint8),N
O,N=lay('out');I,_=lay('in');print(len(use),'sheets:',use);np.savez_compressed(P+'mosaic.npz',out=O,inn=I,n=N.astype(np.uint8))
for n,a in(('out',O),('in',I)):
    im=Image.fromarray(a);d=ImageDraw.Draw(im);L=int(10/s);d.rectangle([30,H-40,30+L,H-32],fill=255);d.text((30,H-60),'10 mm  PHerc. 0826  order '+n,fill=255);im.save(f'./priv/easy/lead3_mosaic_{n}.png')
Image.fromarray(np.vstack([O,I])).save('./work/mos.png')
