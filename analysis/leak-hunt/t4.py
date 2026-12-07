# provenance of values in the original rows
from base import *
import itertools, time
t0=time.time()
a = strs(); Y = y(); p,s = prob(Y); A = a.iloc[:N]
og = pd.read_csv(C/"original/credit_card_fraud_2026.csv"); yo = og.is_fraud.astype(int).values; no=len(og)
fl = ["account_balance_usd","amount_usd","hours_since_last_txn","distance_from_home_km","velocity_score","merchant_risk_score"]
V = {c: A[c].cat.categories.astype(float).values[A[c].cat.codes.values] for c in fl}
res=[]
def rec(nm, zz, e=""): res.append((abs(zz),nm,zz,e))
# unique-owner original row per value
own = {}
for c in fl:
    g = og.groupby(c).indices; d = {k:(v[0] if len(v)==1 else -2) for k,v in g.items()}
    u = A[c].cat.categories.astype(float).values; m = np.array([d.get(x,-1) for x in u])[A[c].cat.codes.values]; own[c]=m
    print(c,"unique owner share",(m>=0).mean().round(3),"multi",(m==-2).mean().round(3),"none",(m==-1).mean().round(3))
for c in fl:
    m = own[c]; k = m>=0
    if k.sum()<1000: continue
    rec(f"owner label {c}", *[z(k&(yo[np.maximum(m,0)]==1),Y,p)[0]]); rec(f"owner idx q50 {c}", chi(np.where(k, m*50//no, 50),Y,p)[0]); rec(f"owner idx q500 {c}", chi(np.where(k, m*500//no, 500),Y,p)[0])
    rec(f"owner idx parity {c}", chi(np.where(k,m%2,2),Y,p)[0]); rec(f"owner idx %10 {c}", chi(np.where(k,m%10,10),Y,p)[0])
    # how often is each original row used as owner (popularity)
    pop = np.bincount(m[k], minlength=no); rec(f"owner popularity {c}", chi(np.where(k, pd.qcut(pd.Series(pop).rank(method='first'),20,labels=False).values[np.maximum(m,0)],20),Y,p)[0])
    # other attributes of the owner row agreeing with the synthetic row
    for q in CAT+BOOL+["time_of_day_hour","day_of_week","customer_age","card_age_months","txn_count_last_24h","prior_disputes","cvv_retry_count"]:
        oq = og[q].astype(str).values; aq = A[q].astype(str).values; eq = k.copy(); eq[k] = oq[m[k]]==aq[k]
        rate = eq[k].mean(); base_rate = (pd.Series(aq).value_counts(normalize=True) * pd.Series(oq).value_counts(normalize=True)).sum()
        rec(f"owner({c}) agrees on {q}", z(eq,Y,p)[0], f"agree {rate:.4f} vs chance {base_rate:.4f}")
for c,d in itertools.combinations(fl,2):
    k = (own[c]>=0)&(own[d]>=0)
    if k.sum()<5000: continue
    df = np.abs(own[c]-own[d]); same=k&(df==0); near=k&(df>0)&(df<=20); ch = k.sum()/no
    rec(f"same owner {c},{d}", z(same,Y,p)[0], f"n same {same.sum()} (chance {ch:.0f}), near20 {near.sum()} (chance {k.sum()*40/no:.0f})"); rec(f"near owner {c},{d}", z(near,Y,p)[0])
    sl = yo[np.maximum(own[c],0)]*2+yo[np.maximum(own[d],0)]; rec(f"owner labels both {c},{d}", chi(np.where(k,sl,4),Y,p)[0])
    sg = np.where(k, np.sign(own[c]-own[d])+1, 3); rec(f"owner order {c},{d}", chi(sg,Y,p)[0])
res.sort(reverse=True,key=lambda t:t[0]); print("tests",len(res),"sd z",np.std([r[2] for r in res]).round(2),"expected max",round(np.sqrt(2*np.log(len(res))),2), f"{time.time()-t0:.0f}s")
for r in res[:14]: print(f"  {r[1]:60s} z={r[2]:+.2f} {r[3]}")
print("agreement rates above chance (top):"); ag=[r for r in res if 'agree' in r[3]]
ag.sort(key=lambda r:-(float(r[3].split()[1])-float(r[3].split()[4])))
for r in ag[:8]: print("  ",r[1],r[3],f"z={r[2]:+.2f}")
for r in res:
    if r[1].startswith("same owner"): print("  ",r[1],r[3],f"z={r[2]:+.2f}")
