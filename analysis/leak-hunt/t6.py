# global residual-kernel tests: do rows equal on a set of columns share residual sign? all singles/pairs/triples, sample of 4- and 5-sets
from base import *
import itertools, time, threading
from concurrent.futures import ThreadPoolExecutor
t0=time.time()
a=strs(); Y=y(); p,s=prob(Y); r=Y-p; v=p*(1-p); A=a.iloc[:N]; rng=np.random.default_rng(1)
cols=NUM+CAT+BOOL; H=[]
for c in cols:
    cd=A[c].cat.codes.values.astype(np.int64); t=rng.integers(1,2**62,size=cd.max()+1,dtype=np.uint64); H.append(t[cd])
B=22
def qz(js):
    h=np.zeros(N,np.uint64)
    for j in js: h=h+H[j]
    k=((h*np.uint64(0x9E3779B97F4A7C15))>>np.uint64(64-B)).astype(np.int64)
    S=np.bincount(k,weights=r,minlength=1<<B); V=np.bincount(k,weights=v,minlength=1<<B)
    q=(S*S).sum()-(r*r).sum(); sd=np.sqrt(2*max((V*V).sum()-(v*v).sum(),1e-9)); return q/sd
names=lambda js:"+".join(cols[j] for j in js)
def run(nm,L):
    with ThreadPoolExecutor(4) as ex: z_=np.array(list(ex.map(qz,L)))
    o=np.argsort(-np.abs(z_))[:6]; print(f"{nm}: {len(L)} sets, z mean {z_.mean():+.2f} sd {z_.std():.2f}, expected max {np.sqrt(2*np.log(len(L))):.2f}; top:",[(names(L[i]),round(float(z_[i]),2)) for i in o],f"{time.time()-t0:.0f}s",flush=True); return z_
run("single columns",[(j,) for j in range(24)]); run("pairs",list(itertools.combinations(range(24),2))); run("triples",list(itertools.combinations(range(24),3)))
q4=list(itertools.combinations(range(24),4)); rng.shuffle(q4); run("4-sets (sample)",[tuple(x) for x in q4[:1500]])
q6=[tuple(rng.choice(24,6,replace=False)) for _ in range(800)]; run("6-sets (sample)",q6); q8=[tuple(rng.choice(24,9,replace=False)) for _ in range(500)]; run("9-sets (sample)",q8)
# null calibration with labels drawn from p
y0=(rng.random(N)<p).astype(float); r=y0-p; run("NULL triples",list(itertools.combinations(range(24),3))[:600])
