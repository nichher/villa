"""map.py SHARE_NUM SHARE_DEN SCROLL... : easiness features (feat.py) of every 1.8 mm box of the public m7 prediction at level 1. Prints counts only."""
import sys,os,time,json,re,urllib.request,urllib.parse,numpy as np
from pathlib import Path
from multiprocessing import Pool
H=Path(__file__).resolve().parent;W=Path(os.environ['W']);S='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def say(*a):
    s=time.strftime('%m-%dT%H:%M:%SZ ',time.gmtime())+' '.join(map(str,a));print(s,flush=True);open(H/'status.txt','a').write(s+'\n')
def http(u):
    for t in range(9):
        try:return urllib.request.urlopen(u,timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404):return None
        except Exception:pass
        time.sleep(min(1.5**t,20))
    raise RuntimeError('net')
def listing(p,delim=None):
    t=None
    while 1:
        q={'list-type':2,'max-keys':1000,'prefix':p}
        if delim:q['delimiter']=delim
        if t:q['continuation-token']=t
        x=http(S+'?'+urllib.parse.urlencode(q)).decode()
        yield from (re.findall(r'<CommonPrefixes><Prefix>([^<]+)<',x) if delim else [(k,int(s)) for k,s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',x,re.S)])
        f=re.search(r'<NextContinuationToken>([^<]+)<',x)
        if not f:return
        t=f.group(1)
def one(k):
    import blosc2,feat
    d=http(S+k);z,y,x=[int(i)*192 for i in k.split('/')[-3:]];r=[]
    if not d:return r
    b=(np.frombuffer(blosc2.decompress(d),np.uint8).reshape(192,192,192)>0).astype(np.uint8)
    for i in(0,96):
        for j in(0,96):
            for m in(0,96):
                f=feat.box(b[i:i+96,j:j+96,m:m+96])
                if f:r.append([(z+i)*2,(y+j)*2,(x+m)*2,*f])
    return r
if __name__=='__main__':
    num,den=int(sys.argv[1]),int(sys.argv[2]);(H/'maps').mkdir(exist_ok=True)
    with Pool(int(os.environ.get('TH',4))) as pool:
        for s in sys.argv[3:]:
            o=H/'maps'/f'{s}_{num}of{den}.npy'
            if o.exists():continue
            t=time.time();D=[d for d in listing(f'PHerc{s}/representations/predictions/surfaces/','/') if d.endswith('m7-L0-th0.2.zarr/')]
            if not D:say(s,'no prediction');continue
            K=[k for k,n in listing(sorted(D)[0]+'1/') if n>3000 and k.count('/')==8];A=len(K);K=[k for k in K if sum(int(i) for i in k.split('/')[-3:])%den<num]
            R=[r for q in pool.imap_unordered(one,K,4) for r in q];np.save(o,np.array(R,np.float32));say(s,'chunks',len(K),'of',A,'boxes',len(R),'%.0f s'%(time.time()-t))
    say('MAP END',num,den)
