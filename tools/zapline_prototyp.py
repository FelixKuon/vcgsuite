"""Prototyp: dss_line (meegkit) in reinem numpy/scipy, weicht noch um ~1e-6 vom Original ab. Aufruf: python tools/zapline_prototyp.py easi.txt"""
import numpy as np,time,sys
from scipy import fft as sf
def zapline(X,fline,fs,nremove=1):
    """ZapLine (de Cheveigné 2020), 1 Block, wie meegkit.dss.dss_line(nkeep=None)."""
    X=X-X.mean(0); n=len(X)
    k=fs/fline; m=int(k); frac=k-m; w=np.r_[np.ones(m),frac]
    def smooth(x):                      # gleitendes Mittel, kausal, wie meegkit.smooth(align="left")
        from scipy.signal import lfilter
        w_=w/w.sum(); return lfilter(w_,1,x,axis=0) 
    Xf=smooth(X); N=X-Xf
    nh=int(np.floor(fs/2/fline)); hz=sf.rfftfreq(n,1/fs); s=(2*np.pi-1)/(4*np.pi)
    F=np.fft.fftfreq(n,1/fs); G=lambda f:(lambda a:a/np.exp(-.5*(np.abs(F-f).min()/s)**2))(np.exp(-.5*((hz-f)/s)**2)); g=sum(G(fline*h) for h in range(1,nh+1))
    H=lambda f:(lambda a:a/np.exp(-.5*(np.abs(F+f).min()/s)**2))(np.exp(-.5*((hz+f)/s)**2)); g=g+sum(H(fline*h) for h in range(1,nh+1))
    # reelle Ausgabe: gerader Anteil von fx
    return X,Xf,N,g
from vcgsuite.io.easi import load_easi
import pandas as pd
d=pd.read_csv(sys.argv[1],sep=";"); X=d.iloc[:,:3].to_numpy(float)
from meegkit import dss
from meegkit.utils import sig
t=time.perf_counter(); ref,_=dss.dss_line(X.copy(),50,250,nremove=1,nfft=1000); print("meegkit",time.perf_counter()-t)
Xc=X-X.mean(0); a=sig.smooth(Xc.copy(),5.0); b=zapline(X,50,250)[1]; print("smooth gleich bis",np.abs(a-b)[10:].max(),np.abs(a-b)[:10].max())
MEAN=True
def full(X,fl,fs,nr=1):
    X,Xf,N,g=zapline(X,fl,fs)
    B=2*sf.irfft(sf.rfft(N,axis=0)*g[:,None],n=len(N),axis=0)
    c0,c1=N.T@N,B.T@B
    def pca(c):
        d,V=np.linalg.eigh(c); i=np.argsort(d)[::-1]; d,V=d[i],V[:,i]; k=d/d.max()>1e-9; return V[:,k],d[k]
    V,e=pca(c0); W=V/np.sqrt(e); V2,_=pca(W.T@c1@W); T=W@V2; T/=np.sqrt(np.diag(T.T@c0@T))
    N=N-N.mean(0) if MEAN else N; A=N@T[:,:nr]; A-=A.mean(0); q=np.linalg.lstsq(A,N,rcond=None)[0] if 0 else np.linalg.solve(A.T@A,A.T@N)
    return Xf+N-A@q
t=time.perf_counter(); y=full(X,50,250); print("eigen",time.perf_counter()-t)
print("rel. Abweichung (Signalstreuung)",np.abs(ref-y).max()/ref.std(), np.abs((ref-y)-(ref-y).mean(0)).max()/ref.std())
