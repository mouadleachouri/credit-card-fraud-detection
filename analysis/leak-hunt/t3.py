# near duplicates and shared rare values; kernels
from base import *
import time
t0=time.time()
a = strs(); Y = y(); p,s = prob(Y); r = Y-p
cols = [c for c in NUM+CAT+BOOL]
M = np.column_stack([a[c].cat.codes.values.astype(np.int32) for c in cols]); n = len(M); cnt=[np.bincount(M[:,j]) for j in range(M.shape[1])]
rng = np.random.default_rng(0)
# (1) exact dups ignoring k columns, random 64-bit hashing
H = np.zeros((n, M.shape[1]), dtype=np.uint64)
for j in range(M.shape[1]):
    t = rng.integers(1, 2**63, size=len(cnt[j]), dtype=np.uint64); H[:,j]=t[M[:,j]]
full = H.sum(1, dtype=np.uint64)
def groups(h):
    o = np.argsort(h, kind="stable"); hs = h[o]; return o, hs
def npairs(h):
    u,c = np.unique(h, return_counts=True); return (c[c>1]*(c[c>1]-1)//2).sum(), (c>1).sum()
print("exact dup pairs (train+test):", npairs(full), flush=True)
ex = []
for j in range(M.shape[1]): ex.append((npairs(full-H[:,j]), cols[j]))
print("pairs equal on all but 1 column:", ex, flush=True)
two = []
import itertools
for i,j in itertools.combinations(range(M.shape[1]),2):
    q = npairs(full-H[:,i]-H[:,j])[0]
    if q>0: two.append((q, cols[i], cols[j]))
two.sort(reverse=True); print("pairs equal on all but 2 columns, total", sum(t[0] for t in two), two[:6], f"{time.time()-t0:.0f}s", flush=True)
