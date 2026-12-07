# Hamming-space neighbourhood: nearest frauds vs nearest legit (same count), residual score tests on informative rows
from base import *
import time
t0=time.time()
a=strs(); Y=y(); p,s=prob(Y); A=a.iloc[:N]; rng=np.random.default_rng(0)
low=["txn_count_last_24h","card_age_months","customer_age","cvv_retry_count","time_of_day_hour","day_of_week","prior_disputes"]+CAT+BOOL
hi=["amount_usd","hours_since_last_txn","distance_from_home_km","account_balance_usd","velocity_score","merchant_risk_score"]
codes={c:A[c].cat.codes.values.astype(np.int64) for c in low+hi}
def onehot(rows):
    L=[]
    for c in low:
        m=np.zeros((len(rows),codes[c].max()+1),np.float32); m[np.arange(len(rows)),codes[c][rows]]=1; L.append(m)
    # ordinal closeness of continuous columns: same decile and same adjacent half-decile bin
    for c in hi:
        v=A[c].cat.categories.astype(float).values[A[c].cat.codes.values]
        q=np.minimum((pd.Series(v).rank().values/N*20).astype(int),19); m=np.zeros((len(rows),20),np.float32); m[np.arange(len(rows)),q[rows]]=1; L.append(m)
    return np.hstack(L)
Q=np.flatnonzero(p>0.02); fr=np.flatnonzero(Y==1); le=rng.choice(np.flatnonzero(Y==0),len(fr)*2,replace=False)
print("query rows",len(Q),"share of information",(p*(1-p))[Q].sum()/(p*(1-p)).sum())
# legit references matched to frauds in score distribution (so the contrast is not just the score)
w=np.where(Y==0,p,0); w/=w.sum(); lm=rng.choice(N,len(fr),replace=False,p=w)
OF,OL,OM=onehot(fr),onehot(le),onehot(lm); F={k:np.zeros(len(Q)) for k in ("maxF","maxL","maxM","top10F","top10L","top10M")}
def agg(sim,self_ids,ref):
    part=-np.partition(-sim,11,axis=1)[:,:12]; part=-np.sort(-part,axis=1); return part
for st in range(0,len(Q),3000):
    q=Q[st:st+3000]; X=onehot(q)
    for nm,Rf,ids in (("F",OF,fr),("L",OL,le),("M",OM,lm)):
        S=X@Rf.T; S[q[:,None]==ids[None,:]]=-1; pt=agg(S,q,ids); F["max"+nm][st:st+3000]=pt[:,0]; F["top10"+nm][st:st+3000]=pt[:,:10].mean(1)
print(f"{time.time()-t0:.0f}s")
Yq,pq=Y[Q],p[Q]
def sc(x): # score-free: remove the part explained by the stack score (binned)
    b=pd.qcut(pd.Series(s[Q]).rank(method="first"),50,labels=False).values; x=np.asarray(x,float); m=np.bincount(b,weights=x)/np.bincount(b); return score(x-m[b],Yq,pq)
for k in F: print("  ",k,"z (score-free) %+.2f"%sc(F[k]))
print("   maxF-maxL %+.2f  top10F-top10L %+.2f  maxF-maxM %+.2f  top10F-top10M (score-matched legit) %+.2f"%(sc(F["maxF"]-F["maxL"]),sc(F["top10F"]-F["top10L"]),sc(F["maxF"]-F["maxM"]),sc(F["top10F"]-F["top10M"])))
