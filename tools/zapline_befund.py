"""Erster Befund (2026-12-24): Was macht ZapLine bei wenigen Kanaelen mit dem QRS? Aufruf aus dem Projektordner: python tools/zapline_befund.py

Wegwerf-Skript als Ausgangspunkt, kein Teil der Bibliothek. Sauberes Signal + 50 Hz, mit und ohne ZapLine durch den Standardfilter; Fehler gegen das
gefilterte saubere Signal."""
import numpy as np,sys,tempfile
sys.path.insert(0, "tests")
from pathlib import Path
import pandas as pd
from meegkit import dss
from vcgsuite.preprocessing.filter import fir_bandpass
from scipy.signal import find_peaks
rng=np.random.default_rng(0)
def zl(X,fs): return dss.dss_line(X.copy(),50,fs,nremove=1,nfft=4*fs)[0]
def rep(name,X,fs):   # X: sauber, mV
    n=len(X);t=np.arange(n)/fs
    d=np.linalg.norm(np.diff(X,axis=0),axis=1); pk,_=find_peaks(d,distance=int(.4*fs),height=np.percentile(d,97)); m=np.zeros(n,bool)
    for p in pk: m[max(0,p-int(.05*fs)):p+int(.05*fs)]=1
    f=lambda Y: np.column_stack(fir_bandpass(list(Y.T),fs=fs))
    ref=f(X); rms=lambda E: 1000*np.sqrt((E**2).mean())
    for hum in(0,.02,.1):
        g=np.linspace(1,.6,X.shape[1]); Y=X+hum*np.outer(np.sin(2*np.pi*50*t+.3),g)
        a,b=f(Y)-ref,f(zl(Y,fs))-ref
        print(f"{name:8s} Brumm {hum*1000:3.0f} uV | Fehler im QRS nach Filter: ohne ZapLine {rms(a[m]):6.1f} uV, mit {rms(b[m]):6.1f} uV | ausserhalb: ohne {rms(a[~m]):5.1f}, mit {rms(b[~m]):5.1f} | max mit {1000*np.abs(b).max():.0f} uV")
from test_regression import _ludb_csv,_synth_easi_csv
import test_regression as tr
td=Path(tempfile.mkdtemp())
L=pd.read_csv(_ludb_csv(td),sep=";").to_numpy(float); from scipy.signal import iirnotch,filtfilt
for q in(50,100,150): L=filtfilt(*iirnotch(q,30,500),L,axis=0)
rep("LUDB 12K",L,500); rep("LUDB 3K",L[:,[0,6,10]],500)
E=pd.read_csv(_synth_easi_csv(td),sep=";").iloc[:,:3].to_numpy(float); rep("EASI syn",E,250)
b=__import__("scipy.signal",fromlist=["x"]); 
from vcgsuite.preprocessing.filter import LP_CUTOFF,LP_TAPS
w,h=b.freqz(b.firwin(LP_TAPS,LP_CUTOFF,fs=250),worN=[37.5,50,60],fs=250); print("Tiefpass (vor+rueck) bei 37,5/50/60 Hz, 250 Hz:",np.abs(h)**2); w,h=b.freqz(b.firwin(LP_TAPS,LP_CUTOFF,fs=500),worN=[37.5,50,60],fs=500); print("bei 500 Hz:",np.abs(h)**2)
