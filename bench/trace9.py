"""trace9.py PLAN.json HOURS THREADS : traces the easy places only. PLAN: {scroll:{key,um,box:[[z0,z1],[y0,y1],[x0,x1]],gens,seeds:[[z,y,x,n]..]}}. For each scroll: fetch the box of the public m7 prediction and its normal grids, GrowPatch from each seed (skipped when the seed lies on papyrus already traced), follow.py. Prints counts only."""
import sys,os,json,time,threading,shutil,subprocess,numpy as np
os.environ.setdefault('W',os.path.expanduser('~/easy1'))
import trace as TR
from pathlib import Path
import concurrent.futures as cf,urllib.request,urllib.parse
W=Path(os.environ['W']);H=Path(__file__).resolve().parent;say=TR.say
def get(it):
    k,s,p=it
    if p.exists() and p.stat().st_size==s:return 0
    p.parent.mkdir(parents=True,exist_ok=True)
    if s==0:p.write_bytes(b'');return 0
    for a in range(9):
        try:
            d=urllib.request.urlopen(TR.S3+urllib.parse.quote(k),timeout=60).read()
            if s is None or len(d)==s:t=p.with_name(p.name+'.part');t.write_bytes(d);t.rename(p);return len(d)
        except OSError:pass
        time.sleep(1.5**a)
    raise RuntimeError('net')
def fetch(key,box,dst):
    L=[];c=192
    for zc in range(box[0][0]//c,box[0][1]//c+1):
        for k,s in TR.listing(f'{key}.zarr/0/{zc}/'):
            q=k.split('/')[-3:]
            if all(int(i)*c<=b[1] and int(i)*c+c>=b[0] for i,b in zip(q,box)):L.append((k,s,dst/'v.zarr/0'/'/'.join(q)))
    L+=[(f'{key}.zarr/{n}',None,dst/'v.zarr'/n) for n in ('.zattrs','.zgroup')]+[(f'{key}.zarr/{l}/.zarray',None,dst/'v.zarr'/str(l)/'.zarray') for l in range(6)]
    G=key+'.normal-grids/';L.append((G+'metadata.json',None,dst/'g/metadata.json'))
    for d,b in (('xy',box[0]),('xz',box[1]),('yz',box[2])):
        for k,s in TR.listing(f'{G}{d}/'):
            n=int(k.split('/')[-1].split('.')[0])
            if b[0]<=n<=b[1]:L.append((k,s,dst/'g'/d/k.split('/')[-1]))
    t=time.time()
    with cf.ThreadPoolExecutor(48) as ex:n=sum(ex.map(get,L))
    say('fetched',len(L),'files %.1f GB %.0f s'%(n/1e9,time.time()-t))
def main(plan,hours,nth):
    import follow
    from scipy.spatial import cKDTree
    import geom
    P=json.load(open(plan));t0=time.time();FL=threading.Semaphore(2)
    for sc,p in P.items():
        dst=W/sc;out=dst/'out';out.mkdir(parents=True,exist_ok=True)
        fetch(p['key'],p['box'],dst);M=TR.Mask(dst/'v.zarr');lock=threading.Lock();rec=[json.loads(l) for l in open(out/'rec.jsonl')] if (out/'rec.jsonl').exists() else [];done={tuple(r['seed0']) for r in rec};cov=[np.load(out/(r['id']+'.npz'))['C'] for r in rec if (out/(r['id']+'.npz')).exists()];it=iter(p['seeds']);skip=[0];t1=time.time();lim=p.get('hours',hours)*3600;lo,hi=p['box'][0]
        def nxt():
            with lock:
                while sum(r.get('strict',0) for r in rec)<p.get('cm2',1e9) and time.time()-t1<lim and time.time()-t0<hours*3600:
                    try:s=next(it)
                    except StopIteration:return None
                    s0=tuple(int(a) for a in s[:3])
                    if s0 in done:continue
                    done.add(s0);q=TR.snap(M,np.array(s0))
                    if q is None:continue
                    if cov and min(cKDTree(c).query(q)[0] for c in cov)<6:skip[0]+=1;continue
                    return s0,q
        def work():
            while (s:=nxt()) is not None:
                s0,q=s;name='s%05d_%05d_%05d'%tuple(q);d=out/name;shutil.rmtree(d,ignore_errors=True);d.mkdir();(d/'p.json').write_text(json.dumps(dict(mode='seed',normal_grid_path=str(dst/'g'),generations=p['gens'],thread_limit=1,voxelsize=p['um'],cache_size=1000000000,min_area_cm=0,z_min=lo+14,z_max=hi-14)));t=time.time()
                with open(d/'log','w') as f:code=subprocess.run([os.environ['GROW'],'-v',str(dst/'v.zarr'),'-t',str(d),'-p',str(d/'p.json'),'--rng-seed','1','--seed',*[str(int(a)) for a in q[::-1]]],stdout=f,stderr=f,env=dict(os.environ,OMP_NUM_THREADS='1')).returncode
                r=dict(id=name,seed0=s0,seed=q.tolist(),code=code,sec=round(time.time()-t));F=sorted(d.glob('*/x.tif'));cell=(20*p['um']*1e-4)**2;c2=(8*p['um']*1e-4)**2
                try:
                    if F:
                        X,v=TR.load(F[0].parent);r['raw']=float((v[:-1,:-1]&v[1:,1:]).sum()*cell);np.savez_compressed(d/'raw.npz',X=X.astype('f4'),v=v)
                        with FL:Q=geom.followed(M,X.astype(float),v,q)
                        l,k=geom.nd.label(geom.nd.binary_opening(Q['S'],np.ones((5,5))));big=np.bincount(l.ravel())[1:].max()*c2 if k else 0
                        C=Q['X'][:-1:3,:-1:3][Q['G'][::3,::3]][:,::-1];r.update(loose=float(Q['G'].sum()*c2),strict=float(Q['S'].sum()*c2),big=float(big),stat=Q['stat'],T=round(time.time()-t));np.savez_compressed(out/(name+'.npz'),X=Q['X'],v=Q['v'],S=Q['S'],G=Q['G'],C=C.astype('f4'))
                        with lock:cov.append(C)
                        shutil.rmtree(F[0].parent)
                    else:r['last']=(d/'log').read_text()[-200:]
                except Exception as e:r['err']=repr(e)[:300]
                with lock:
                    rec.append(r);open(out/'rec.jsonl','a').write(json.dumps(r)+'\n');say(sc,'patch',len(rec),'code',code,'%d s'%r['sec'],*['%s %.1f'%(a,r[a]) for a in('raw','loose','strict','big') if a in r],'| sum raw %.0f loose %.0f strict %.0f, skipped %d'%(*[sum(a.get(b,0) for a in rec) for b in('raw','loose','strict')],skip[0]),r.get('err','')[:80])
        T=[threading.Thread(target=work) for _ in range(nth)];[a.start() for a in T];[a.join() for a in T]
        subprocess.run(f'cd "{out}" && tar cf "{H}/tr_{sc}.tar" rec.jsonl *.npz',shell=True);say(sc,'DONE',len(rec),'patches')
    say('TRACE END')
if __name__=='__main__':main(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]))
