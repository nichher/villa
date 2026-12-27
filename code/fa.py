"""false-alarm count: clean letter-sized strokes in every map at home, same rule for all. read-only on inputs."""
import glob,os,json,numpy as np
from scipy import ndimage as nd
P='./priv/easy/';px=2*9.362/1000
def comps(u):
    g=u>0;p=np.where(g,(u.astype(np.float32)-1)/254,0);p=p[::2,::2];g=g[::2,::2];q=px*2
    b=p>.6;lab,k=nd.label(b);out=[]
    if not k:return out,g.sum()*q*q/100
    sl=nd.find_objects(lab);ar=np.bincount(lab.ravel())[1:];mx=nd.maximum(p,lab,range(1,k+1))
    for i,s in enumerate(sl):
        h=(s[0].stop-s[0].start)*q;w=(s[1].stop-s[1].start)*q;a=ar[i]*q*q
        if 1.5<=h<=5.5 and 1.5<=w<=5.5 and a>=1.0 and a/(h*w)<.5 and mx[i]>=.85:
            out.append(dict(r=int(s[0].start*2),c=int(s[1].start*2),h=round(h,2),w=round(w,2),a=round(a,2),fill=round(a/(h*w),2),mx=float(mx[i])))
    return out,g.sum()*q*q/100
R={}
fs=sorted(glob.glob(P+'r9/*/*_out.npz')+glob.glob(P+'r9/*/*_in.npz')+glob.glob(P+'r9/*/*_shuf.npz')+glob.glob(P+'ctl9/*.npz'))
for f in fs:
    if f.endswith('_ct.npz'):continue
    try:u=np.load(f)['arr_0']
    except Exception as e:print('skip',f,e);continue
    c,a=comps(u);R[f[len(P):]]=dict(cm2=round(float(a),2),n=len(c),c=c)
json.dump(R,open('fa.json','w'))
import collections
T=collections.defaultdict(lambda:[0,0,0])
for k,v in R.items():
    d=k.split('/')[-2];o=k.rsplit('_',1)[1][:-4];t=T[d,o];t[0]+=1;t[1]+=v['cm2'];t[2]+=v['n']
for k in sorted(T):print(k,T[k][0],'maps %.0f cm2'%T[k][1],'strokes',T[k][2])
