# Everything synthesised from scratch, placed in 3D around the moving, turning listener (true propagation delay -> natural Doppler)
import numpy as np, math
from scipy.signal import butter,sosfilt,sosfiltfilt,fftconvolve
import motion as mo
SR=48000; DUR=15.; N=int(SR*DUR); PAD=SR; T=np.arange(N)/SR; C=343.
CT=np.arange(0,DUR+.01,.005); CAM=[mo.cam(t) for t in CT]; CP=np.array([c[0] for c in CAM]); CY=np.radians([c[1] for c in CAM])
rng=np.random.default_rng(42)
def bp(x,lo,hi,o=2): return sosfilt(butter(o,[lo,min(hi,SR*.49)],'bandpass',fs=SR,output='sos'),x)
def lp(x,f,o=2): return sosfilt(butter(o,f,'low',fs=SR,output='sos'),x)
def hp(x,f,o=2): return sosfilt(butter(o,f,'high',fs=SR,output='sos'),x)
def shaped(n,fn,seed):
    r=np.random.default_rng(seed); X=np.fft.rfft(r.normal(size=n)); f=np.fft.rfftfreq(n,1/SR); X*=fn(np.maximum(f,1.)); x=np.fft.irfft(X,n); return x/x.std()
def bump(f,f0,oct_): return np.exp(-.5*(np.log2(f/f0)/oct_)**2)
def slow(t,seed,f=.5): # smooth -1..1
    g=np.arange(0,t[-1]+1,.02); return np.interp(t,g,[mo.fbm(q*f,seed) for q in g])
db=lambda x:10**(x/20)
OUT=np.zeros((N,2)); SEND=np.zeros((N,2))
def place(sig,pos,ref=1.,send=0.,air=True,t0=0.,wide=0.,dop=True):
    """sig: mono source signal, sample i emitted at time t0+(i-PAD)/SR ; pos(t)->xyz (static array allowed)"""
    P=np.array([pos(t) for t in CT]) if callable(pos) else np.tile(np.asarray(pos,float),(len(CT),1))
    v=P-CP; d=np.maximum(np.linalg.norm(v,axis=1),.8); az=np.arctan2(-v[:,0],v[:,1])-CY; hd=np.hypot(v[:,0],v[:,1])/d; s=np.sin(az)*hd; back=np.clip(-np.cos(az),0,1)
    dd=np.interp(T,CT,d); ss=np.interp(T,CT,s); bk=np.interp(T,CT,back); g=ref/dd
    far=np.clip(dd/260.,0,.92) if air else 0*dd
    sl=lp(sig,1400.,1) ; idx=np.arange(len(sig)); out=[]
    for ear in(1,-1):   # left,right
        k=ss*ear; dl=(dd/C if dop else 0)-.00033*k; q=(T-t0-dl)*SR+PAD; a=np.interp(q,idx,sig,0,0); b=np.interp(q,idx,sl,0,0)
        sh=np.clip(-k,0,1)*.55+bk*.25; w=np.clip(far+sh*(1-far),0,1); gain=np.sqrt(np.clip(.5+.40*k*(1-wide),.06,1)); out.append((a*(1-w)+b*w)*gain*g)
    o=np.stack(out,1); OUT[:]+=o
    if send: SEND[:]+=o*send
def sig(n=None): return np.zeros(N+2*PAD if n is None else n)
TT=(np.arange(N+2*PAD)-PAD)/SR
# ---------------------------------------------------------------- city bed (diffuse)
bedf=lambda f:(f/90.)**-.60*(f>45)/(1+(f/2600.)**2)*(1+.9*bump(f,130,.6))
a,b,c=[shaped(N,bedf,s) for s in(1,2,3)]; m=1+.18*slow(T,71,.35)
OUT[:,0]+=db(-39)*(a*.8+c*.6)*m; OUT[:,1]+=db(-39)*(b*.8+c*.6)*m
# airy breeze + gusts (same gust curve that moves the plants); push of air after the train
gust=.75+.45*slow(T,91,.35); push=np.exp(-.5*((T-4.75)/.55)**2)
wl,wr=[shaped(N,lambda f:bump(f,420,1.1)+.35*bump(f,1500,1.),s) for s in(4,5)]; e=np.clip(gust,.2,2)**1.6
for i,w in enumerate((wl,wr)): OUT[:,i]+=db(-43)*w*e*(1+.25*slow(T,30+i,.9))+db(-37)*push*w
# ---------------------------------------------------------------- leaves
def rustle(seed):
    r=np.random.default_rng(seed); n=N+2*PAD; x=bp(r.normal(size=n),2600,9500); g=sig(); k=r.integers(0,n,46000); np.add.at(g,k,r.gamma(.8,1.,len(k))); gr=fftconvolve(g,np.exp(-np.arange(900)/190.),'same'); gr/=gr.mean(); return x*gr
gT=np.interp(TT,T,np.clip(gust,.2,2)**2+1.3*push)*(1+.3*slow(TT+2,55,1.3))
place(rustle(1)*gT*.060,(-5.45,26.2,5.6),ref=6.); place(rustle(2)*gT*.022,lambda t:(-5.2,mo.cam(t)[0][1]+2.5,.9),ref=3.,air=False); place(rustle(3)*gT*.030,(-30,60,5),ref=14.,wide=.4)
# ---------------------------------------------------------------- water: canal lapping along the left, waterfall far ahead
def lap(seed):
    r=np.random.default_rng(seed); n=N+2*PAD; x=bp(r.normal(size=n),260,1700); env=sig()
    t=0.
    while t<n/SR-1: 
        L=int(SR*r.uniform(.25,.6)); w=np.hanning(L)**1.4*r.uniform(.3,1.); i=int(t*SR); env[i:i+L]+=w[:max(0,min(L,n-i))]; t+=r.uniform(.22,.75)
    y=x*env*.5
    for _ in range(75):   # bubbles / plinks
        i=r.integers(0,n-4000); L=int(SR*r.uniform(.012,.045)); tt=np.arange(L)/SR; f=r.uniform(420,1700); y[i:i+L]+=np.sin(2*np.pi*(f*tt+f*2.2*tt**2*5))*np.exp(-tt/.010)*np.minimum(tt/.002,1)*r.uniform(.1,.5)
    return y
for k,(dy,sd) in enumerate(((-3,11),(4,12),(11,13))): place(lap(sd)*.040,lambda t,dy=dy:(-8.8,mo.cam(t)[0][1]+dy,-1.6),ref=4.)
wf=shaped(N+2*PAD,lambda f:(f/300.)**-.55*(f>110)/(1+(f/3800.)**2),21)*(1+.10*slow(TT+2,23,1.4)); place(wf*db(-42.),(-70,515,40),ref=520.,air=False,wide=.35,dop=False)
# ---------------------------------------------------------------- footsteps on damp granite
def step(seed,wet=.4,soft=1.):
    r=np.random.default_rng(seed); n=int(.62*SR); t=np.arange(n)/SR; J=lambda a:1+r.normal()*a; nz=lambda:r.normal(size=n)
    x=.30*J(.1)*np.sin(2*np.pi*(58*t+1.0*(1-np.exp(-t/.020))))*np.exp(-t/.030)*np.minimum(t/.003,1)   # weight of the body
    at=np.minimum(t/.0009,1)
    x+=.95*J(.12)*bp(nz(),230*J(.08),1500*J(.10),1)*np.exp(-t/(.0105*J(.1)))*at                        # heel: rubber on stone
    x+=.50*J(.15)*bp(nz(),1400*J(.1),4600*J(.1),1)*np.exp(-t/(.0046*J(.1)))*at
    for f,tau,a in((212,.018,.10),(395,.015,.09),(640,.012,.06),(1080,.009,.045),(1750,.006,.03)): x+=a*J(.35)*np.sin(2*np.pi*f*J(.07)*t+r.uniform(0,6))*np.exp(-t/(tau*J(.15)))*at
    x+=.10*bp(nz(),380,2300,1)*np.exp(-.5*((t-.070)/.030)**2)                                       # roll of the sole
    tt=.126+r.normal()*.010; u=np.maximum(t-tt,0); on=(t>tt)*np.minimum(u/.0015,1); x+=on*(.42*J(.2)*bp(nz(),420,2800,1)*np.exp(-u/.0125)+.13*bp(nz(),2500,7000,1)*np.exp(-u/.016)+.05*np.sin(2*np.pi*130*u)*np.exp(-u/.018))   # ball of the foot
    g=np.zeros(n); k=(r.beta(1.3,2.2,26)*.20*SR).astype(int); g[k]=r.exponential(1.,26); x+=.055*bp(fftconvolve(g,np.exp(-np.arange(60)/14.)*r.normal(size=60),'full')[:n],2500,9000,1)*2.2      # grit
    x+=wet*.12*hp(nz(),3200)*(np.minimum(t/.004,1)*np.exp(-t/.030)+.55*on*np.minimum(u/.004,1)*np.exp(-u/.026))                                                     # wet film
    for _ in range(int(6*wet)):
        i=int(r.uniform(.005,.2)*SR); L=int(.014*SR); q=np.arange(L)/SR; f=r.uniform(1100,3000); x[i:i+L]+=wet*.035*np.sin(2*np.pi*(f*q+f*12*q*q))*np.exp(-q/.004)
    po=.50+r.normal()*.015; u=np.maximum(t-po,0); x+=(t>po)*(.016+.03*wet)*bp(nz(),1500,6500,1)*np.exp(-u/.018)     # push-off
    return lp(x,9500,1)*soft
def vn2(x,y,seed):
    r=np.random.default_rng(seed).uniform(-1,1,(256,256)); x+=500;y+=500;i=int(math.floor(x));j=int(math.floor(y));a=x-i;b=y-j;a=a*a*(3-2*a);b=b*b*(3-2*b); g=lambda p,q:r[(i+p)%256,(j+q)%256]; return (g(0,0)*(1-a)+g(1,0)*a)*(1-b)+(g(0,1)*(1-a)+g(1,1)*a)*b
def water(x,y): # same height field as the paving: negative = puddle
    h=.0078*vn2(x/2.3,y/3.3,1)+.0026*vn2(x/.8,y,2); z=(h-.0062+.004)*.85; return np.clip((-.0015-z)/.006,0,1)
k=0; t=mo.T0; ST=[]
while t<DUR-.05:
    p=mo.cam(t)[0]; sd=-1 if k%2 else 1; wx=p[0]+sd*.09; wy=p[1]+.38; w=.22+.75*float(water(wx,wy)); s=step(100+k,w,rng.uniform(.86,1.1)); i=int(t*SR); L=min(len(s),N-i)
    s2=np.zeros(N); s2[i:i+L]=s[:L]*.46; pan=.10*sd
    OUT[:,0]+=s2*(1-pan)*.72; OUT[:,1]+=s2*(1+pan)*.72; SEND[:,0]+=s2*.10; SEND[:,1]+=s2*.10
    # slap back from the glass facade on the right and from the canopy above
    for dl,gn,pl,pr in((2*(10-p[0])/C,.085,.30,.95),(2*7.2/C,.045,.6,.7),(2*(10-p[0])/C+.021,.04,.35,.8)):
        q=int(dl*SR); e2=np.zeros(N); e2[q:]=lp(s2,3600,1)[:N-q]*gn; OUT[:,0]+=e2*pl; OUT[:,1]+=e2*pr
    ST.append((round(t,3),round(w,2))); k+=1; t+=mo.STEP
print('steps',len(ST))
# clothing: a whisper on every swing
r=np.random.default_rng(8); cl=bp(r.normal(size=N),900,5200,1); ph=(T-mo.T0)/mo.STEP; en=np.clip(np.sin(np.pi*((ph+.45)%1)),0,1)**4*(.8+.2*slow(T,12,1.)); OUT+= (cl*en*db(-49))[:,None]
# the couple and others ahead
for (x,y,v,sc,p0,sd,gn) in((.95,15.2,1.34,.97,.3,1,.9),(1.62,15.5,1.34,1.04,2.1,2,1.),(-1.9,20.,1.42,1.02,1.,3,.7)):
    sg=sig(); per=1.42*sc/v/2; t=(p0/(2*np.pi))*2*per; t=-t%per; q=0
    while t<DUR: s=step(300+sd*50+q,.3); i=int(t*SR)+PAD; sg[i:i+len(s)]+=s; t+=per; q+=1
    place(lp(sg,5200,1)*.20*gn,lambda t,x=x,y=y,v=v:(x,y+v*t,.05),ref=3.2,send=.35)
# ---------------------------------------------------------------- maglev: ten sources along its length
L=83.6
for j in range(11):
    off=(j/10-.5)*L; n=N+2*PAD; nose=1.35 if j in(0,10) else 1.; w=shaped(n,lambda f:(f/240.)**-.35*(f>60)*(1/(1+(f/2600.)**2.2))*(1+1.3*bump(f,620,.5)+.5*bump(f,1800,.4)),500+j); tn=0
    for f,a in((196.,.10),(392.3,.16),(588.,.08),(1176.,.10),(1764.5,.05),(2352.,.028)): tn=tn+a*np.sin(2*np.pi*f*TT+rng.uniform(0,6)+.6*np.sin(2*np.pi*.7*TT+j))
    rum=shaped(n,lambda f:bump(f,58,.5),540+j)
    place((w*.75*nose+tn*1.1+rum*.30)*.042,lambda t,o=off:(-26.,mo.train_y(t)+o,10.3),ref=26.,send=.10)
# the beam singing just before it arrives
pre=np.exp(-.5*((TT-2.75)/.45)**2)+.35*np.exp(-.5*((TT-5.9)/.7)**2); sing=shaped(N+2*PAD,lambda f:bump(f,2900,.22)+.6*bump(f,4300,.15)+.5*bump(f,900,.3),77)*pre; place(sing*.013,lambda t:(-26.,mo.cam(t)[0][1]+3,8.5),ref=24.)
# expansion-joint thumps as the cars cross pylons nearest to us
for yj in(-10.,17.,44.):
    for j in range(8):
        off=(j/7-.5)*(L-6); tj=mo.TRAIN_T+(yj-mo.cam(mo.TRAIN_T)[0][1]-8-off)/mo.TRAIN_V
        if .2<tj<DUR-1: s=sig(); q=np.arange(int(.22*SR))/SR; i=int(tj*SR)+PAD; s[i:i+len(q)]+=np.sin(2*np.pi*(74*q))*np.exp(-q/.045)+.25*bp(np.random.default_rng(j).normal(size=len(q)),180,900,1)*np.exp(-q/.02); place(s*.05,(-26.,yj,8.5),ref=24.,send=.2)
# ---------------------------------------------------------------- air taxis
def rotor(f0,seed,whine=1250.):
    r=np.random.default_rng(seed); jit=np.cumsum(1+.006*slow(TT+2,seed,2.2))/SR; s=0
    for d in(0.,.013,-.017,.008):
        p=2*np.pi*f0*(1+d)*jit+r.uniform(0,6)
        for h in range(1,11): s=s+np.sin(h*p+r.uniform(0,6))*h**-.95*(.5 if h==1 else 1)
    am=1+.35*np.sin(2*np.pi*f0*jit); w=shaped(len(TT),lambda f:bump(f,900,1.1)+.4*bump(f,2600,.7),seed+9)*am; wh=sum(a*np.sin(2*np.pi*whine*m*jit+q) for m,a,q in((1,.5,0),(1.013,.4,1),(2.01,.18,2)))
    s=s/s.std(); return .50*s+.62*w+.20*wh
place(rotor(92.,31,1180.)*.085,lambda t:mo.hero(t),ref=15.,send=.10)
for i,(x,y0,vy,z) in enumerate(((-30,-30,22,62),(-31,60,21,63),(-52,160,-23,74),(-33,180,20,61),(-52,300,-21,75))): place(rotor(78+7*i,60+i,900+70*i)*.017,lambda t,x=x,y0=y0,vy=vy,z=z:(x,y0+vy*t,z),ref=34.,send=.15)
# sky liner, very far: a slow low drone
dr=sum(a*np.sin(2*np.pi*f*TT+p) for f,a,p in((55,.6,0),(55.4,.5,1),(82.6,.3,2),(110.3,.2,3)))*(1+.3*slow(TT+2,5,.3)); place(dr*.0045,(-535,733,420),ref=900.,air=False,dop=False)
# ---------------------------------------------------------------- delivery robot
n=N+2*PAD; r=np.random.default_rng(91); jit=np.cumsum(1+.012*slow(TT+2,92,3.))/SR; mot=sum(a*np.sin(2*np.pi*f*jit+q) for f,a,q in((168,.5,0),(336,.35,1),(504,.28,2),(1010,.16,3),(1515,.08,4),(2020,.05,5))); tyre=shaped(n,lambda f:bump(f,1500,.9)+.35*bump(f,4800,.5),93)*(1+.35*slow(TT+2,94,9.)); rb=mot*.28+tyre*.55
ry=lambda t:17.5-1.25*(t-10.4)
yj=np.arange(-5,40,.93)+r.normal(size=len(np.arange(-5,40,.93)))*.08
for q in yj:
    for ax in(-.23,0,.23):
        tj=10.4+(17.5-(q+ax))/1.25; i=int(tj*SR)+PAD
        if 0<i<n-2000: L2=1800; u=np.arange(L2)/SR; rb[i:i+L2]+=(1.5*np.sin(2*np.pi*205*u)*np.exp(-u/.008)+1.1*bp(r.normal(size=L2),800,3200,1)*np.exp(-u/.004))*r.uniform(.6,1.1)
place(rb*.034,lambda t:(2.95,ry(t),.2),ref=3.,send=.12)
ch=sig()
for t0,f,d in((9.86,784.,.11),(9.99,1174.7,.17)):
    q=np.arange(int(.30*SR))/SR; i=int(t0*SR)+PAD; ch[i:i+len(q)]+=(np.sin(2*np.pi*f*q+.8*np.exp(-q/.04)*np.sin(2*np.pi*2*f*q))+.18*np.sin(2*np.pi*3*f*q)*np.exp(-q/.03))*np.minimum(q/.006,1)*np.exp(-q/d)
place(ch*.034,lambda t:(2.95,ry(t),.65),ref=3.2,send=.30)
# ---------------------------------------------------------------- birds
def chirp(r,f0,kind):
    if kind==0: L=.075*r.uniform(.8,1.2); pts=[1.,1.28,.92]
    elif kind==1: L=.13*r.uniform(.8,1.2); pts=[1.05,.86,1.1,.82]
    else: L=.22*r.uniform(.9,1.1); pts=[.95,1.0,1.02,.80]
    n=int(L*SR); u=np.linspace(0,1,n); f=f0*np.interp(u,np.linspace(0,1,len(pts)),pts); f=f*(1+(.025 if kind==2 else .012)*np.sin(2*np.pi*(38 if kind!=2 else 24)*u*L)); p=2*np.pi*np.cumsum(f)/SR; return (np.sin(p)+.12*np.sin(2*p))*np.sin(np.pi*u)**.8
r=np.random.default_rng(123)
def phrase(pos,t0,f0,kinds,gap,gain):
    s=sig(); t=t0
    for k_ in kinds: c_=chirp(r,f0*r.uniform(.94,1.07),k_); i=int(t*SR)+PAD; s[i:i+len(c_)]+=c_*r.uniform(.6,1.); t+=gap*r.uniform(.75,1.3)
    place(s*gain*2.5,pos,ref=10.,send=.55)
phrase((-5.5,26.2,6.),.55,4300,[0,0,1,0],.15,.026); phrase((14,10,9.8),1.9,3300,[2,1,2],.30,.018); phrase((-5.5,26,6.5),6.35,4600,[0,0,0,1,1],.12,.028); phrase((11.5,22,9.8),7.35,3000,[2,2,1],.31,.022); phrase((12,30,9.9),9.25,5200,[0,0,0],.10,.020)
phrase((-5.4,26.2,5.5),11.55,4400,[0,1,0,0],.14,.022); phrase((-5.4,26.2,6.4),12.95,4100,[2,0,0,1],.19,.026); phrase((-26,60,16),13.55,3600,[1,1,2],.22,.034); phrase((-5.2,26,6.),14.25,4700,[0,0,1],.13,.024)
# wingbeats of the flock crossing
fl=sig(); 
for b in range(20):
    f=r.uniform(6.2,8.6); e=np.clip(np.sin(2*np.pi*f*TT+r.uniform(0,6)),0,1)**3; fl+=e*r.uniform(.5,1.)
fl=fl/fl.std()*0+bp(r.normal(size=len(TT)),420,2600,1)*fl/4*np.exp(-.5*((TT-13.4)/1.1)**2); place(fl*.07,lambda t:(-34+7.2*(t-12),62-2*(t-12),13+(t-12)),ref=34.)
# ---------------------------------------------------------------- soft platform chime that announces the train
ch=sig()
for t0,f in((1.05,659.3),(1.36,830.6),(1.67,987.8)):
    q=np.arange(int(1.6*SR))/SR; i=int(t0*SR)+PAD; ch[i:i+len(q)]+=(np.sin(2*np.pi*f*q)+.32*np.sin(2*np.pi*2.76*f*q)*np.exp(-q/.12)+.10*np.sin(2*np.pi*5.4*f*q)*np.exp(-q/.04))*np.minimum(q/.004,1)*np.exp(-q/.42)
place(lp(ch,3800,1)*.040,(-30,38,10),ref=34.,send=1.0)
# ---------------------------------------------------------------- open-air plaza reverb
m=int(1.5*SR); t=np.arange(m)/SR; ir=np.zeros((m,2))
for e in(0,1):
    q=np.random.default_rng(700+e); x=q.normal(size=m); ir[:,e]=(lp(x,5200,1)*np.exp(-t/.16)*.6+lp(x,1800,1)*np.exp(-t/.38)*.8)*np.minimum(t/.02,1)
    for _ in range(14): i=int(q.uniform(.018,.13)*SR); ir[i,e]+=q.choice([-1,1])*q.uniform(2,6)*np.exp(-i/SR/.07)
ir/=np.sqrt((ir**2).sum(0)); rv=np.stack([fftconvolve(SEND[:,e],ir[:,e])[:N] for e in(0,1)],1); rv=rv+.25*rv[:,::-1]; OUT+=rv*.55
# ---------------------------------------------------------------- master
OUT=sosfiltfilt(butter(2,48,'high',fs=SR,output='sos'),OUT,axis=0)
fi=np.minimum(T/.12,1)*np.clip((DUR-T)/.35,0,1)**.8; OUT*=fi[:,None]
g=db(9.); x=OUT*g
env=np.abs(x).max(1); from scipy.ndimage import maximum_filter1d,uniform_filter1d
env=uniform_filter1d(maximum_filter1d(env,int(.004*SR)),int(.004*SR)); red=np.minimum(1,.80/np.maximum(env,1e-6)); red=uniform_filter1d(red,int(.02*SR)); x=np.tanh(x*red[:,None]*1.02)/1.02
import wave; pk=np.abs(x).max(); print('peak',pk,'rms',20*np.log10(x.std())); x=x/max(pk,.88)*.88
y=(np.clip(x,-1,1)*32767+np.random.default_rng(3).uniform(-.5,.5,x.shape)).astype('<i2'); w=wave.open('audio.wav','wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(y.tobytes()); w.close()
