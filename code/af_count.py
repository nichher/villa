"""af_count.py DIR : counts of autofollow for every place and order, over all branches, on ground outside the place's own box (reviewer's stroke rule)"""
import sys,json,os,collections,numpy as np
from scipy import ndimage as nd
D=sys.argv[1];S=json.load(open(D+'/state.json'));mm=2*9.362/1000;src=open('./priv/review0826/fa.py').read();ns={'np':np,'nd':nd};exec("px=2*9.362/1000\n"+src[src.index('def comps'):src.index('R={}')],ns)
def clus(P):
    P=np.array(P);return 0 if not len(P) else max(int(((abs(P[:,0]-a)<=6)&(abs(P[:,1]-b)<=11)).sum()) for a,b in P)
for n,s in S.items():
    r0,r1,c0,c1=s['place']['box'];x0,x1,y0,y1=c0*mm,c1*mm,r0*mm,r1*mm
    for o in('out','in'):
        cm=0;st=0;best=0;hv=0;nb=0
        for b in s['branches']:
            f=f"{D}/maps/{b['id']}_{o}.npz"
            if b['round']==0 or not os.path.exists(f):continue
            u=np.load(f)['arr_0'];R,t=np.array(b['R']),np.array(b['t']);yy,xx=np.nonzero(u);w=np.stack([(xx+.5)*mm,(yy+.5)*mm],1)@R.T+t;outs=~((w[:,0]>x0)&(w[:,0]<x1)&(w[:,1]>y0)&(w[:,1]<y1));cm+=outs.sum()*mm*mm/100;hv+=(u[yy,xx][outs]>127).sum();nb+=outs.sum();P=[]
            for q in ns['comps'](u)[0]:
                p=np.array([q['c']*mm+q['w']/2,q['r']*mm+q['h']/2])@R.T+t
                if not(x0<p[0]<x1 and y0<p[1]<y1):P.append(p)
            st+=len(P);best=max(best,clus(P))
        print(n,'hit' if s['place']['hit'] else 'control',o,'branches read %d'%sum(b.get('read',False) for b in s['branches']),'outside %.0f cm2'%cm,'strokes',st,'per cm2 %.2f'%(st/max(cm,1)),'largest cluster',best,'share>.5 %.3f'%(hv/max(nb,1)))
    f=f"{D}/stack_{n}/{s['place']['id']}_main.npz"
    if os.path.exists(f):
        z=np.load(f)
        for o in('out','in'):
            r=[]
            for d in range(-28,29,4):
                q=ns['comps'](z[f'o{d:+d}_{o}'])[0];r.append((d,len(q),clus([[a['c']*mm+a['w']/2,a['r']*mm+a['h']/2] for a in q])))
            print('   stack',n,o,'depth:strokes/cluster',' '.join('%+d:%d/%d'%a for a in r))
