from base import *
import itertools
a = strs(); Y = y(); p,s = prob(Y); A = a.iloc[:N]
og = pd.read_csv(C/"original/credit_card_fraud_2026.csv", dtype=str); yo = og.is_fraud.map({"0":0,"1":1,"True":1,"False":0}).values
res = []
def rec(name, zz, extra=""): res.append((abs(zz), name, zz, extra))
# sample submission
ss = pd.read_csv(R/"data/sample_submission.csv"); print("sample_submission is_fraud:", ss.iloc[:,1].value_counts().head(3).to_dict(), "ids ok", (ss.id.values==np.arange(N,N+len(ss))).all())
# formatting per column
F = {}
for c in NUM:
    cats = a[c].cat.categories; cd = A[c].cat.codes.values
    nd = np.array([len(x.split(".")[1]) if "." in x else 0 for x in cats]); li = np.array([len(x.split(".")[0]) for x in cats])
    ls = np.array([int(x.replace(".","")[-1]) for x in cats]); ds = np.array([sum(map(int, x.replace(".",""))) for x in cats])
    rep = np.array([max(x.replace(".","").count(ch) for ch in "0123456789") for x in cats]); pal = np.array([x.replace(".","")==x.replace(".","")[::-1] for x in cats]).astype(int)
    F[c+"|nd"]=nd[cd]; F[c+"|li"]=li[cd]; F[c+"|last"]=ls[cd]; F[c+"|ds9"]=ds[cd]%9; F[c+"|rep"]=rep[cd]; F[c+"|pal"]=pal[cd]; F[c+"|round"]=np.array([float(x)==round(float(x)) for x in cats]).astype(int)[cd]
    F[c+"|inpool"]=np.isin(cats, og[c].unique()).astype(int)[cd]
    F[c+"|inpool_num"]=np.isin(cats.astype(float), og[c].astype(float).unique()).astype(int)[cd]
for k,v in F.items(): rec("chi "+k, chi(v,Y,p)[0])
floats = [c for c in NUM if any("." in x for x in a[c].cat.categories)]
J = pd.factorize(pd.Series(list(zip(*[F[c+"|nd"] for c in floats]))))[0]; rec("joint decimals pattern", *chi(J,Y,p))
tot = sum(F[c+"|nd"] for c in floats); rec("total decimals", *chi(tot,Y,p)); rec("total row length", *chi(sum(F[c+"|nd"]+F[c+"|li"] for c in NUM),Y,p))
JP = pd.factorize(pd.Series(list(zip(*[F[c+"|inpool"] for c in floats]))))[0]; rec("joint pool membership", *chi(JP,Y,p))
npool = sum(1-F[c+"|inpool"] for c in floats); print("values not in original pool per row:", np.bincount(npool)); rec("n not in pool", *chi(npool,Y,p))
for c in floats: print(c, "in-pool rate", F[c+"|inpool"].mean().round(4))
pr = list(itertools.combinations(floats,2))
for x,w in pr:
    rec(f"nd {x}x{w}", chi(F[x+"|nd"]*4+F[w+"|nd"],Y,p)[0]); rec(f"last {x}x{w}", chi(F[x+"|last"]*10+F[w+"|last"],Y,p)[0]); rec(f"inpool {x}x{w}", chi(F[x+"|inpool"]*2+F[w+"|inpool"],Y,p)[0])
    rec(f"same last {x}x{w}", score(F[x+"|last"]==F[w+"|last"],Y,p))
    rec(f"same string {x}x{w}", score((A[x].astype(str).values==A[w].astype(str).values),Y,p))
# id patterns
ids = np.arange(N)
for m in list(range(2,65))+[100,128,256,500,512,1000,1024,4096,10000]: rec(f"id%{m}", chi(ids%m,Y,p)[0])
for b in range(1,20): rec(f"id>>{b}", chi(ids>>b,Y,p)[0])
for b in range(20): rec(f"idbit{b}", score((ids>>b)&1,Y,p))
for c in ["time_of_day_hour","day_of_week","customer_age","txn_count_last_24h","card_age_months"]:
    v = A[c].astype(int).values
    for m in (2,3,5,7,10): rec(f"(id+{c})%{m}", chi((ids+v)%m,Y,p)[0]); rec(f"id%{m}x{c}", chi((ids%m)*200+v,Y,p)[0])
res.sort(reverse=True); print("tests", len(res)); print("z sd", np.std([r[2] for r in res]).round(2), "expected max |z| ~", round(np.sqrt(2*np.log(len(res))),2))
for r in res[:14]: print(f"  {r[1]:45s} z={r[2]:+.2f} {r[3]}")
np.savez("fmt.npz", **{k.replace("|","__"):v for k,v in F.items()})
