# consistency rules of the original data + LightGBM on artifact-only features predicting y beyond p (honest CV, null labels drawn from p)
from base import *
import itertools, lightgbm as lgb, time
from sklearn.model_selection import StratifiedKFold
t0=time.time()
a=strs(); Y=y(); p,s=prob(Y); A=a.iloc[:N]; rng=np.random.default_rng(0)
og=pd.read_csv(C/"original/credit_card_fraud_2026.csv")
disc=CAT+BOOL+["cvv_retry_count","prior_disputes","txn_count_last_24h","time_of_day_hour","day_of_week"]
S={c:A[c].astype(str).values for c in disc}; O={c:og[c].astype(str).values for c in disc}
res=[]
viol=np.zeros(N,int); n_imp=0
for c,d in itertools.combinations(disc,2):
    ko=set(zip(O[c],O[d])); eo=len(O[c])
    t=pd.Series(S[c])+"|"+pd.Series(S[d]); u=t.unique(); imp={x:(tuple(x.split("|")) not in ko) for x in u}; m=t.map(imp).values
    if m.sum()>0:
        n_imp+=1; viol+=m; res.append((abs(z(m,Y,p)[0]),c,d)+z(m,Y,p))
print("pair combinations absent from the original: column pairs with any",n_imp,"| rows with >=1 violation",(viol>0).sum(),"z=%+.2f (n fraud %d exp %.1f)"%(z(viol>0,Y,p)[0],z(viol>0,Y,p)[2],z(viol>0,Y,p)[3])); res.sort(reverse=True)
for r in res[:4]: print("   ",r[1:])
# numeric range rules: conditional range in the original by category
T={c:A[c].cat.categories.astype(float).values[A[c].cat.codes.values] for c in NUM}
out=np.zeros(N,int)
for c in NUM:
    lo,hi=og[c].min(),og[c].max(); out+=((T[c]<lo)|(T[c]>hi))
    for d in ["merchant_category","channel","auth_method","is_foreign_transaction","is_new_merchant"]:
        g=og.groupby(og[d].astype(str))[c].agg(["min","max"]); k=pd.Series(S[d]); m=((T[c]<k.map(g["min"]).values)|(T[c]>k.map(g["max"]).values))
        if m.sum()>20: res.append((abs(z(m,Y,p)[0]),"range "+c,d)+z(m,Y,p))
res.sort(reverse=True); print("rows outside the original's global ranges",(out>0).sum(),"| strongest range rules:",[r[1:] for r in res[:3]],"of",len(res),"tests")
corr=[]
for c,d in [("amount_usd","account_balance_usd"),("velocity_score","txn_count_last_24h"),("card_age_months","customer_age"),("distance_from_home_km","hours_since_last_txn")]:
    pass
# artifact-only model
f=np.load("fmt.npz"); X=pd.DataFrame({k:f[k] for k in f.files if not k.endswith(("__li",))})
nn=np.load("nn.npz"); X["nnbest"]=nn["best"]; X["nnwho"]=nn["who"]; X["viol"]=viol; X["id"]=np.arange(N); 
for m in (2,3,5,7,16,49,100,1000): X[f"id%{m}"]=np.arange(N)%m
cnt={}
for c in ["account_balance_usd","amount_usd","distance_from_home_km","hours_since_last_txn"]:
    cd=a[c].cat.codes.values; b=np.bincount(cd[:N],minlength=cd.max()+1); t=np.bincount(cd[N:],minlength=cd.max()+1); X["tr_"+c]=np.log1p(b[cd[:N]]); X["te_"+c]=np.log1p(t[cd[:N]]); X["ratio_"+c]=X["tr_"+c]-X["te_"+c]
    o=og[c].value_counts(); X["ocount_"+c]=pd.Series(A[c].cat.categories.astype(float).values).map(o).fillna(0).values[A[c].cat.codes.values]; w=np.full(N,-1.0); u=pd.Series(A[c].cat.categories.astype(float).values).map(og.groupby(c).apply(lambda g:g.index.values.mean(),include_groups=False)).fillna(-1).values; X["oidx_"+c]=u[A[c].cat.codes.values]
off=np.log(p/(1-p)); print("artifact features",X.shape[1],flush=True)
def run(lab,seed):
    o=np.zeros(N)
    for k,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,lab)):
        m=lgb.train(dict(objective="binary",learning_rate=.03,max_depth=4,num_leaves=12,min_child_samples=400,feature_fraction=.5,bagging_fraction=.8,bagging_freq=1,lambda_l2=20,verbose=-1,num_threads=4),lgb.Dataset(X.iloc[tr],lab[tr],init_score=off[tr]),150); o[va]=m.predict(X.iloc[va],raw_score=True)
    return score(o,lab,p)
print("LightGBM on artifact features, score-test z of its out-of-fold correction: real labels %+.2f"%run(Y,3),f"{time.time()-t0:.0f}s",flush=True)
print("null (labels drawn from p):",[round(run((np.random.default_rng(50+i).random(N)<p).astype(int),3),2) for i in range(4)],f"{time.time()-t0:.0f}s")
