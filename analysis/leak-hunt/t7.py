# order structure: spectra, autocorrelation to lag 5000, repeated values at nearby ids (train, test, merged), sortedness
from base import *
a=strs(); Y=y(); p,s=prob(Y); r=Y-p; rng=np.random.default_rng(0); n=len(a)
def spec(x,nm):
    x=(x-x.mean())/x.std(); P=np.abs(np.fft.rfft(x))[1:]**2/len(x); m=P.max(); pv=1-np.exp(-len(P)*np.exp(-m)); k=P.argmax()+1; return pv,m,len(x)/k
def ac(x,L=5000):
    x=(x-x.mean())/x.std(); m=1<<int(np.ceil(np.log2(2*len(x)))); f=np.fft.rfft(x,m); c=np.fft.irfft(np.abs(f)**2,m)[1:L+1]/len(x); z=c*np.sqrt(len(x)); return np.abs(z).max(), int(np.abs(z).argmax())+1, z.std()
print("expected max |z| over 5000 lags ~",round(np.sqrt(2*np.log(5000)),2))
for nm,x in [("y",Y.astype(float)),("resid",r),("score",s)]: print(nm,"spectrum p-value %.3f (period %.1f)"%(spec(x,nm)[0],spec(x,nm)[2]),"autocorr max|z| %.2f at lag %d, sd %.2f"%ac(x))
bad=[]
for c in NUM+CAT+BOOL:
    cd=a[c].cat.codes.values if c in CAT+BOOL else a[c].cat.categories.astype(float).values[a[c].cat.codes.values]
    cd=pd.Series(cd).rank().values
    for part,sl in (("train",slice(0,N)),("test",slice(N,n))):
        x=cd[sl]; pv,m,per=spec(x,c); mz,lag,sd=ac(x); rho=np.corrcoef(np.arange(len(x)),x)[0,1]*np.sqrt(len(x)); bad.append((mz,c,part,lag,pv,per,rho))
bad.sort(reverse=True); print("columns: largest autocorr |z|:",[(b[1],b[2],round(b[0],2),b[3]) for b in bad[:5]],"| min spectrum p:",sorted([(round(b[4],3),b[1],b[2],round(b[5],1)) for b in bad])[:4],"| max |trend z|",max((abs(round(b[6],2)),b[1],b[2]) for b in bad))
# identical rare values at nearby positions vs chance
for c in ["account_balance_usd","amount_usd","distance_from_home_km","hours_since_last_txn"]:
    for part,sl in (("train",slice(0,N)),("test",slice(N,n))):
        x=a[c].cat.codes.values[sl]; f=np.bincount(x)/len(x); e=(f*f).sum()*len(x)
        zz=[((x[l:]==x[:-l]).sum()-e*(1-l/len(x)))/np.sqrt(e) for l in list(range(1,51))+[64,100,128,200,256,500,512,1000,1024]]
        print(c,part,"same value at lag: mean z %.2f max|z| %.2f (expected per lag %.1f)"%(np.mean(zz),np.max(np.abs(zz)),e))
# label/resid of previous-next rows and shared-value runs: residual given the neighbour within 1..5 is fraud
for l in (1,2,3,4,5,10,50,100): 
    m=np.zeros(N,bool); m[l:]|=Y[:-l]==1; m[:-l]|=Y[l:]==1; print(f"rows with a fraud at distance {l}: z={z(m,Y,p)[0]:+.2f}",end="; ")
# train rows adjacent to the train/test boundary; which ids do tests start
print("\ntest is ids",N,"..",n-1,"contiguous; last 1000 / first 1000 train rows z:",round(z(np.arange(N)>=N-1000,Y,p)[0],2),round(z(np.arange(N)<1000,Y,p)[0],2))
