"""K6 (LEAD_0826_RULES.md): new pieces against the rows of 0826_001 / _006. args: name of new set (s<NAME>.npz, r9/<NAME>/)"""
import sys,os,json,numpy as np
sys.path.insert(0,'./work');from slope import bp,mm;from score9 import table
from scipy.spatial import cKDTree
from scipy import ndimage as nd
P='./priv/easy/r9/';T0=np.tan(np.radians(16.))
def cells(Z,i,s,o):
    F=((Z[i+'/F'][:-1,:-1]+Z[i+'/F'][1:,1:])/2).astype(float);g=Z[i+'/g']&np.isfinite(F).all(-1);u=np.load(P+f'{s}/{i}_{o}.npz')['arr_0'];q=(u[:g.shape[0]*4,:g.shape[1]*4].astype(float).reshape(g.shape[0],4,g.shape[1],4).mean((1,3))-1)/254;r,c=np.nonzero(g);return F[g],np.stack([(c+.5)*4*mm,(r+.5)*4*mm],1),q[g]
def rigid(A,B):
    """B ~ R A + t"""
    a,b=A.mean(0),B.mean(0);U,_,V=np.linalg.svd((A-a).T@(B-b));D=np.diag([1,np.sign(np.linalg.det(V.T@U.T))]);R=V.T@D@U.T;return R,b-R@a
def fit(X,xy,XR,xyR):
    d,k=cKDTree(XR).query(X,distance_upper_bound=6);q=np.isfinite(d)
    if q.sum()*(8*9.362e-4)**2<.3:return None
    R,t=rigid(xy[q],xyR[k[q]]);e=np.linalg.norm(xy[q]@R.T+t-xyR[k[q]],axis=1);z=e<np.median(e)*2.5+.05;R,t=rigid(xy[q][z],xyR[k[q]][z]);return R,t,float(np.median(e)),float(q.sum()*(8*9.362e-4)**2)
def profile(xy,v,lo,hi,b=.1):
    w=xy[:,1]-xy[:,0]*T0;k=((w-lo)/b).astype(int);n=int((hi-lo)/b);ok=(w>=lo)&(k<n);c=np.bincount(k[ok],minlength=n);return np.where(c>=60,np.bincount(k[ok],v[ok],minlength=n)/np.maximum(c,1),np.nan)
def reference(o='out'):
    Z=np.load(P+'s0826.npz');A=cells(Z,'0826_001','0826',o);B=cells(Z,'0826_006','0826',o);R,t,e,a=fit(B[0],B[1],A[0],A[1]);print('006 into 001: shared %.1f cm2, error %.2f mm, turn %.1f deg'%(a,e,np.degrees(np.arctan2(R[1,0],R[0,0]))));return np.vstack([A[0],B[0]]),np.vstack([A[1],B[1]@R.T+t]),np.r_[A[2],B[2]]
def main(s):
    Z=np.load(P+f's{s}.npz');M=json.loads(str(Z['meta']));XR,xyR,vR=reference();lo,hi=-40,60;ref=bp(profile(xyR,vR,lo,hi));foot=cKDTree(xyR[::3]);out={}
    for o in('out','in'):
        P1=[];V1=[];H=[]
        for m in M:
            i=m['id']
            if not os.path.exists(P+f'{s}/{i}_{o}.npz'):continue
            t=table(np.load(P+f'{s}/{i}_{o}.npz')['arr_0'],2*9.362);H.append((sum(bool(q['CON']>=.5 and q['COV']>=.05 and q['LET5']>=.02) for q in t),len(t)))
            X,xy,v=cells(Z,i,s,o);f=fit(X,xy,XR,xyR)
            if f is None:continue
            q=xy@f[0].T+f[1];d=foot.query(q,distance_upper_bound=21)[0];k=(d>.6)&(d<20);P1.append(q[k]);V1.append(v[k])
            if o=='out':print('  ',i,'shares %.1f cm2, fit error %.2f mm, new beyond the outline %.1f cm2'%(f[3],f[2],k.sum()*(8*9.362e-4)**2))
        print(o,'HIT9 windows',sum(h[0] for h in H),'of',sum(h[1] for h in H))
        if not P1:continue
        q,v=np.vstack(P1),np.concatenate(V1);new=bp(profile(q,v,lo,hi));k=np.isfinite(new)&np.isfinite(ref);c=np.corrcoef(new[k],ref[k])[0,1];r=np.random.default_rng(0);N=[]
        for _ in range(1000):
            j=int(r.integers(15,120))*r.choice([-1,1]);a=np.full(len(new),np.nan)
            if j>0:a[j:]=new[:-j]
            else:a[:j]=new[-j:]
            kk=np.isfinite(a)&np.isfinite(ref)
            if kk.sum()>80:N.append(np.corrcoef(a[kk],ref[kk])[0,1])
        N=np.array(N);print(o,'ROWS CONTINUE: new cm2 %.1f, overlap of heights %.0f mm, corr %.2f, null 95 %% %.2f, p %.3f'%(len(v)*(8*9.362e-4)**2,k.sum()*.1,c,np.quantile(N,.95),(N>=c).mean()));out[o]=(q,v)
    return out
if __name__=='__main__':main(sys.argv[1])
