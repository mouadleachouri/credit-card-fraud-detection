from base import *
import itertools
a=strs(); Y=y(); p,s=prob(Y); A=a.iloc[:N]; r=Y-p
def pairs(cs):
    g=A.groupby(list(cs),observed=True).indices if False else None
    k=pd.factorize(pd.Series(list(zip(*[A[c].cat.codes.values for c in cs]))))[0]; c=np.bincount(k); m=c[k]>1
    S=np.bincount(k,weights=r); V=np.bincount(k,weights=p*(1-p)); F=np.bincount(k,weights=Y)
    return int((c*(c-1)//2).sum()), int((F*(F-1)/2).sum()), int(m.sum()), int(Y[m].sum()), round(float(p[m].sum()),1), round(float(z(m,Y,p)[0]),2)
for cs in (["amount_usd","distance_from_home_km","account_balance_usd","day_of_week"],["amount_usd","distance_from_home_km","account_balance_usd"],["amount_usd","account_balance_usd"],["amount_usd","account_balance_usd","hours_since_last_txn"],["amount_usd","distance_from_home_km","hours_since_last_txn"],["account_balance_usd","distance_from_home_km"],["account_balance_usd","hours_since_last_txn"]):
    print(cs,"row pairs, fraud-fraud pairs, rows in pairs, frauds, expected, z:",pairs(cs))
# is sharing a triple/quad of rare values with a TEST row informative (train rows with a near twin in test)
n=len(a)
for cs in itertools.combinations(["amount_usd","account_balance_usd","distance_from_home_km","hours_since_last_txn"],2):
    k=pd.factorize(pd.Series(list(zip(*[a[c].cat.codes.values for c in cs]))))[0]; te=np.bincount(k[N:],minlength=k.max()+1)>0; tr=np.bincount(k[:N],minlength=k.max()+1)
    print(cs,"train rows sharing the pair with a test row:",z(te[k[:N]],Y,p),"| sharing with another train row:",z(tr[k[:N]]>1,Y,p))
