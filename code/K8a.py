import numpy as np
from scipy import ndimage as nd
from PIL import Image
P='./priv/easy/r9/';i='0826o_006';L=lambda f:np.load(P+f)['arr_0']
u0=L(f'0826o/{i}_out.npz');w0=L(f'0826o/{i}_in.npz')
def res(a):
    H,W=u0.shape;o=np.zeros((H,W),np.float32);r=np.arange(H)-190*4;c=np.arange(W)-260*4;k=18.72/19.2;y=(r+.5)*k-.5;x=(c+.5)*k-.5
    return nd.map_coordinates(a.astype(np.float32),np.meshgrid(y,x,indexing='ij'),order=1,cval=0)
hO,hI=[res(L(f'hec/{i}_{v}.npz')) for v in('out','in')]
ok=(u0>0)&(hO>1);R=np.zeros(u0.shape,bool);R[800:2150,1200:2150]=1;p=(u0.astype(float)-1)/254
hi=nd.binary_opening((u0>0)&(p>.6)&R,np.ones((9,9)));d=nd.distance_transform_edt(~(p>.35))*18.72;b=ok&R&(d>250)&(d<1200);hi&=ok
g=lambda a:nd.gaussian_filter(a.astype(np.float32),8);k=ok&R
for n,a in(('hec out',hO),('hec in',hI)):print(n,'letters %.3f beside %.3f'%((a[hi].mean()-1)/254,(a[b].mean()-1)/254),'corr with out raw %.2f blur %.2f, with in blur %.2f'%(np.corrcoef(a[k],u0[k])[0,1],np.corrcoef(g(a)[k],g(u0)[k])[0,1],np.corrcoef(g(a)[k],g(w0)[k])[0,1]), 'mean box %.3f p99 %.2f'%((a[k].mean()-1)/254,np.percentile(a[k],99)/255))
# shifts null
r=np.random.default_rng(0);G=g(hO);U=g(u0);N=[]
for _ in range(200):
    dy,dx=r.integers(-900,900,2)
    if abs(dy)+abs(dx)<200:continue
    q=np.roll(U,(dy,dx),(0,1));m=k&np.roll(u0>0,(dy,dx),(0,1));
    if m.sum()>.8*k.sum():N.append(np.corrcoef(G[m],q[m])[0,1])
print('shift null: 95 %% %.2f max %.2f n %d'%(np.percentile(N,95),max(N),len(N)))
box=(slice(780,2220),slice(1060,2260));f=lambda a:np.asarray(Image.fromarray(np.clip(a[box],0,255).astype(np.uint8)).resize((600,720)))
Image.fromarray(np.hstack([f(u0),f(hO),f(hI)])).save('./work/k8a.png')
