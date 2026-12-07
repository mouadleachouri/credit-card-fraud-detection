# nearest original row by number of equal columns (exact on all 24), vectorised with bitpacked numerics on a candidate index
from base import *
import time
t0=time.time()
a = strs(); Y=y(); p,s=prob(Y); A=a.iloc[:N]
og = pd.read_csv(C/"original/credit_card_fraud_2026.csv"); yo=og.is_fraud.astype(int).values; no=len(og)
cols = NUM+CAT+BOOL
So, Sa = np.zeros((no,24),np.int32), np.zeros((N,24),np.int32)
for j,c in enumerate(cols):
    cats = A[c].cat.categories; 
    if c in NUM: 
        m={float(v):i for i,v in enumerate(cats.astype(float))}; So[:,j]=[m.get(float(v),-1) for v in og[c]]
    else:
        m={str(v):i for i,v in enumerate(cats)}; So[:,j]=[m.get(str(v),-1) for v in og[c]]
    Sa[:,j]=A[c].cat.codes.values
rare=[cols.index(c) for c in ("account_balance_usd","amount_usd","distance_from_home_km","hours_since_last_txn")]
idx=[]
for j in rare:
    o=np.argsort(So[:,j],kind="stable"); k=So[o,j]; idx.append((o,k))
best=np.zeros(N,np.int16); who=np.full(N,-1,np.int32); rs=np.zeros(N,np.int16)  # best count of rare matches + all matches
for q,j in enumerate(rare):
    o,k=idx[q]; lo=np.searchsorted(k,Sa[:,j],"left"); hi=np.searchsorted(k,Sa[:,j],"right"); L=hi-lo
    L=np.where(L>60,0,L)                    # skip very common values
    mx=L.max()
    for t in range(mx):
        r=np.flatnonzero(L>t)
        if len(r)==0: break
        cand=o[lo[r]+t]
        for st in range(0,len(r),100000):
            rr,cc=r[st:st+100000],cand[st:st+100000]; eq=(Sa[rr]==So[cc]).sum(1).astype(np.int16); b=eq>best[rr]
            best[rr[b]]=eq[b]; who[rr[b]]=cc[b]
print("best match count distribution:",np.bincount(best),f"{time.time()-t0:.0f}s",flush=True)
res=[]
for th in range(8,24):
    m=best>=th
    if m.sum()>30:
        zz=z(m,Y,p); l1=m&(yo[np.maximum(who,0)]==1); l0=m&(yo[np.maximum(who,0)]==0); z1=z(l1,Y,p) if l1.sum()>0 else None
        print(f"  best>={th}: n={zz[1]} frauds {zz[2]} expected {zz[3]:.1f} z={zz[0]:+.2f} | matched row is fraud: {z1} | legit: {z(l0,Y,p)}")
print("score test best count",round(score(best,Y,p),2),"| chi",chi(best.astype(int),Y,p),"| owner label",round(score(np.where(who>=0,yo[np.maximum(who,0)],0),Y,p),2))
np.savez("nn.npz",best=best,who=who)
