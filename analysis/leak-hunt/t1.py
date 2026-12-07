from base import *
import time; t0=time.time()
a = strs(); Y = y(); p,s = prob(Y)
print("calib", Y.sum(), p.sum())
# sanity / text artifacts
for c in NUM+BOOL+CAT:
    u = a[c].cat.categories
    ex = [x for x in u if x.strip()!=x or x=='' or 'e' in x.lower() and c in NUM]
    print(c, len(u), "sample", list(u[:3]), "odd strings", ex[:5], "lens", sorted(set(map(len,u)))[:12] if c in NUM else "")
