# 22 s, 120 BPM, D major (Gmaj7 A6 F#m7 Bm7). 11 bars of 2 s. Drop at 2 s, breath at 12.5, go-live hit at
# 13, outro section at 17, last chord at 21. Everything sits on the 0.125 s grid.
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
SR=48000; DUR=22; L=DUR*SR; rng=np.random.default_rng(7); t=np.arange(L)/SR
f=lambda m:440*2**((m-69)/12); zero=lambda:np.zeros((L,2))
def filt(x,fc,kind='low',o=2): return sosfilt(butter(o,np.array(fc)/(SR/2),kind,output='sos'),x,axis=0)
def put(bus,x,at,g=1,pan=0):
    i=int(round(at*SR)); n=min(len(x),L-i)
    if n<=0: return
    a=(pan+1)*np.pi/4; bus[i:i+n,0]+=x[:n]*g*np.cos(a)*1.414; bus[i:i+n,1]+=x[:n]*g*np.sin(a)*1.414
def env(n,a,d,s=0,r=.02):
    x=np.arange(n)/SR; e=np.minimum(1,x/a)*(s+(1-s)*np.exp(-np.maximum(0,x-a)/d)); k=min(n,int(r*SR)); e[-k:]*=np.linspace(1,0,k); return e
def saw(fr,n,ph=0):
    p=(np.arange(n)/SR*fr+ph)%1; dt=fr/SR; y=2*p-1
    a=p<dt; q=p[a]/dt; y[a]-=q+q-q*q-1; b=p>1-dt; q=(p[b]-1)/dt; y[b]-=q*q+q+q+1; return y
CH=[(31,[59,62,66,69]),(33,[57,61,64,66]),(30,[57,61,64,68-4+0]),(35,[57,62,66,69])]
CH[2]=(30,[57,61,64,66])
chord=lambda bar:CH[(bar-1)%4]
drums,bass,stab,pad,bell,lead,fx=(zero() for _ in range(7))
# --- supersaw stabs, future-bass rhythm; soft pad underneath
RH=[(0,.62),(.75,.22),(1.0,.22),(1.375,.34),(1.75,.2)]
def supersaw(m,n): return sum(saw(f(m+d),n,rng.random()) for d in(-.13,-.06,.01,.07,.14))/5
for bar in range(1,10):
    root,notes=chord(bar)
    for o,d in RH:
        s=bar*2+o
        if 12.5<=s<13: continue
        n=int((d+.1)*SR)
        for j,m in enumerate(notes):
            y=supersaw(m+(12 if bar>=7 and j==0 else 0),n)*env(n,.008,.5,.55,.1); put(stab,y,s,.17,(-.6,.5,-.25,.7)[j])
for bar in range(0,11):
    root,notes=chord(bar) if 1<=bar<10 else CH[0]; n=int((2.1 if bar<10 else 2)*SR)
    for j,m in enumerate(notes):
        y=(np.sin(2*np.pi*f(m)*np.arange(n)/SR)+.35*np.sin(2*np.pi*f(m+12.03)*np.arange(n)/SR))*env(n,.25 if bar==0 else .05,9,1,.12); put(pad,y,bar*2,.06,(-.7,.7,-.3,.4)[j])
cut=np.interp(t,[0,2,5,9,12.4,12.9,13,17,21,22],[900,1700,2300,3000,3600,900,4200,4600,4000,1200])
B=1024; zi=np.zeros((1,2,2))
for i in range(0,L,B): stab[i:i+B],zi=sosfilt(butter(2,cut[i]/(SR/2),output='sos'),stab[i:i+B],axis=0,zi=zi)
# --- drums
def kick():
    n=int(.4*SR); x=np.arange(n)/SR; return np.tanh(1.4*np.sin(2*np.pi*np.cumsum(47+110*np.exp(-x/.03))/SR)*np.exp(-x/.15))+.08*filt(rng.standard_normal(n),3000)*np.exp(-x/.004)
def clap():
    n=int(.32*SR); x=np.arange(n)/SR; z=filt(rng.standard_normal(n),[900,5000],'band'); return z*sum(np.where(x>=o,np.exp(-(x-o)/d),0) for o,d in((0,.008),(.012,.008),(.024,.09)))
def hat(d):
    n=int(.16*SR); x=np.arange(n)/SR; return filt(rng.standard_normal(n),[6500,12000],'band')*np.exp(-x/d)
K,C=kick(),clap(); kt=[]
for b in range(4,42):
    s=b*.5
    if 12.5<=s<13: continue
    put(drums,K,s,.9); kt.append(s)
    if b%2: put(drums,C,s,.28,.05)
    if s<21:
        for h in range(4):
            if h==2 or s>=5: put(drums,hat(.05 if h==2 else .016),s+h*.125,(.13 if h==2 else .045)*(1+.12*rng.standard_normal()),.3 if h%2 else -.2)
put(drums,K,21,1); kt.append(21)
for i in range(4): put(drums,C,12.5+i*.125,.06+.05*i,(-.3,.3)[i%2])
# --- bass: root on the stab rhythm with a round sine under it
for bar in range(1,10):
    r=chord(bar)[0]
    for o,d in RH:
        s=bar*2+o
        if 12.5<=s<13: continue
        n=int((d+.04)*SR); x=np.arange(n)/SR; put(bass,(np.sin(2*np.pi*f(r+12)*x)*.9+.35*filt(saw(f(r+12),n),500))*env(n,.006,.6,.6,.04),s,.34)
n=int(1*SR); put(bass,np.sin(2*np.pi*f(31)*np.arange(n)/SR)*env(n,.01,.6),21,.5)
# --- music-box plucks: the hook, answered through the track
def box(m,d=.9):
    n=int(d*SR); x=np.arange(n)/SR; w=2*np.pi*f(m)*x; return (np.sin(w)+.28*np.sin(3.98*w)*np.exp(-x/.05)+.12*np.sin(2*w))*np.exp(-x/(d*.28))*env(n,.002,9,1)
for s,m in((0,86),(.25,81),(.5,78),(.75,81),(1,83),(1.25,86),(1.5,90),(1.75,88)): put(bell,box(m),s,.17,.4*np.sin(s*5))
pat=[0,2,3,1,2,0,3,2]
for bar in range(1,10):
    for k in range(16):
        s=bar*2+k*.125
        if (bar<3 and k%2) or 12.5<=s<13: continue
        put(bell,box(chord(bar)[1][pat[k%8]]+(24 if k%8==6 and bar>4 else 12),.45),s,.055,.6*np.sin(k*1.9))
# --- lead: enters with the pay-off
def voice(m,d):
    n=int((d+.2)*SR); x=np.arange(n)/SR; v=1+.0035*np.sin(2*np.pi*5.2*x)*np.minimum(1,x/.25); w=2*np.pi*np.cumsum(f(m)*v)/SR
    return (np.sin(w)+.3*np.sin(2*w)*np.exp(-x/.3)+.1*np.sin(3*w))*env(n,.012,1.2,.35,.18)
for s,m,d in((5,78,.5),(5.5,81,.5),(6,83,1),(7,81,.5),(7.5,86,1.2),(9,78,.5),(9.5,81,.5),(10,83,.5),(10.5,86,.5),(11,88,.5),(11.5,86,.75)): put(lead,voice(m,d),s,.055)
for s,m,d in((13,86,.75),(13.75,85,.25),(14,83,.75),(14.75,81,.25),(15,85,.5),(15.5,86,.5),(16,90,.75),(16.75,88,.25),(17,86,1),(18,90,.5),(18.5,88,.5),(19,86,.5),(19.5,81,.5),(20,83,.5),(20.5,85,.5),(21,86,1)): put(lead,voice(m,d),s,.085)
# --- effects, pitched to the chords and quiet
def riser(d,top):
    n=int(d*SR); x=np.arange(n)/n; z=rng.standard_normal(n); o=np.zeros(n); zi=np.zeros((1,2)); B=2048
    for i in range(0,n,B): o[i:i+B],zi=sosfilt(butter(1,np.array([300+top*x[i]**2*.6,600+top*x[i]**2])/(SR/2),'band',output='sos'),z[i:i+B],zi=zi)
    return o*x**2
put(fx,riser(1.2,6000),.8,.16); put(fx,riser(.9,7000),12.1,.17); put(fx,riser(.6,5000),16.4,.10)
def boom():
    n=int(1.5*SR); x=np.arange(n)/SR; return np.sin(2*np.pi*np.cumsum(36.7+42*np.exp(-x/.06))/SR)*np.exp(-x/.4)+.12*filt(rng.standard_normal(n),900)*np.exp(-x/.25)
for s,g in((2,.36),(13,.40),(17,.30),(21,.34)): put(fx,boom(),s,g)
def tick(m):
    n=int(.1*SR); x=np.arange(n)/SR; return np.sin(2*np.pi*f(m)*x)*np.exp(-x/.016)
for s,m in((5,86),(9,86),(9.5,90),(10,85),(10.5,88),(11,86),(11.5,81),(13,98),(15,90),(15.5,93),(16,98)): put(fx,tick(m),s,.10)
for i in range(18): put(fx,tick(74+(i%3)*4),18.375+i*.0625,.012,.15)
# --- mix
duck=np.ones(L)
for s in kt:
    i=int(s*SR); n=min(int(.36*SR),L-i); duck[i:i+n]=np.minimum(duck[i:i+n],1-.66*np.exp(-np.arange(n)/SR/.11))
D=duck[:,None]; n=int(2*SR); x=np.arange(n)/SR
ir=np.stack([filt(rng.standard_normal(n),[300,5600],'band')*np.exp(-x/.45) for _ in(0,1)],1); ir/=np.sqrt((ir**2).sum(0))
def echo(b,d=.375,g=.3):
    y=b.copy(); k=int(d*SR)
    for i in range(1,5): y[k*i:]+=(b[:-k*i] if i%2==0 else b[:-k*i,::-1])*g**i
    return y
lead=echo(lead); bell=echo(bell,.25,.25); hp=lambda x,c=130:filt(x,c,'high')
send=stab*.35+pad*.5+bell*.8+lead*1.0+fx*.5+drums*.05
wet=np.stack([fftconvolve(send[:,c],ir[:,c])[:L] for c in(0,1)],1)
mix=drums*.8+bass*D*.62+hp(stab)*D*1.15+hp(pad)*D+hp(bell,300)*(.4+.6*D)+hp(lead,250)*(.45+.55*D)+fx+hp(wet,180)*(.4+.6*D)*.5
mix=filt(mix,28,'high'); mix[int(21.3*SR):]*=np.linspace(1,0,L-int(21.3*SR))[:,None]**1.5
rms=np.sqrt((mix[2*SR:20*SR]**2).mean()); mix=np.tanh(mix*(.17/rms))*.93
print('peak',round(abs(mix).max(),3)); wavfile.write('music.wav',SR,(mix*32767).astype(np.int16))
for a,b in((0,2),(2,5),(5,9),(9,12.5),(12.5,13),(13,17),(17,21),(21,22)): print(a,b,'rms dB',round(20*np.log10(np.sqrt((mix[int(a*SR):int(b*SR)]**2).mean())),1))
b=np.abs(np.fft.rfft(mix[4*SR:18*SR].mean(1)))**2; fr=np.fft.rfftfreq(14*SR,1/SR)
print([(lo,round(10*np.log10(b[(fr>=lo)&(fr<hi)].sum()/b.sum()),1)) for lo,hi in((20,60),(60,120),(120,250),(250,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,16000))])
