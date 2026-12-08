# shared by picture and sound: camera path, gaze, steps, vehicle timing
import numpy as np, math
DUR=15.; FPS=30; V=1.28; STEP=.545   # s per footstep
T0=.22                                # first heel strike
def mj(t,a,b): u=np.clip((t-a)/(b-a),0,1); return u**3*(u*(6*u-15)+10)
KEY=[(0.,4.,1.5),(2.5,7.,2.2),(4.55,47.,8.2),(5.55,41.,9.5),(7.9,2.,30.),(8.75,-9.,29.),(10.35,-36.,-4.5),(11.5,-33.,-3.2),(13.4,14.,6.6),(15.2,15.,7.6)]  # (t, yaw left+, pitch)
def vn(x,seed):
    r=np.random.default_rng(seed).uniform(-1,1,2048); x=x+500; i=int(math.floor(x)); f=x-i; f=f*f*f*(f*(f*6-15)+10); return r[i%2048]*(1-f)+r[(i+1)%2048]*f
def fbm(x,seed): return .6*vn(x,seed)+.3*vn(x*2.1,seed+1)+.15*vn(x*4.3,seed+2)
def speed(t): return V*(1.-.10*mj(t,6.2,8.)+.10*mj(t,9.,10.)-.22*mj(t,12.6,14.6))
_ts=np.arange(0,16,.005); _y=np.cumsum([speed(t) for t in _ts])*.005
def cam(t):
    y=float(np.interp(t,_ts,_y)); ph=(t-T0)/STEP*math.pi    # pi per step; heel strike at ph=k*pi
    bob=-.021*math.cos(2*ph)*.5-.004*math.cos(4*ph+.6); sway=.016*math.sin(ph); surge=.010*math.sin(2*ph+.4)
    x=.35+.0*t+.22*fbm(t*.22,3)+sway; z=1.665+bob+.006*fbm(t*.5,9)
    ks=KEY; yaw,pit=ks[0][1:]
    for a,b in zip(ks[:-1],ks[1:]):
        if t>=b[0]: yaw,pit=b[1:]; continue
        if t>=a[0]: u=mj(t,a[0],b[0]); up=mj(t,a[0]+.03,b[0]+.0); yaw=a[1]+(b[1]-a[1])*u; pit=a[2]+(b[2]-a[2])*up
    yaw+=.75*fbm(t*.55,21)+.16*fbm(t*2.6,31)+.17*math.sin(ph+.3); pit+=.55*fbm(t*.6,41)+.15*fbm(t*2.9,51)+.15*math.cos(2*ph+.7); roll=.40*fbm(t*.45,61)+.24*math.sin(ph+.9)+.08*fbm(t*2.4,71)
    # head banks slightly into turns
    d=.02; 
    return (x,y+surge,z),yaw,pit,roll
TRAIN_T,TRAIN_V=4.25,38.
def train_y(t): return cam(TRAIN_T)[0][1]+8.+TRAIN_V*(t-TRAIN_T)   # centre of train
def hero(t): 
    u=8.72-t; return np.array([-4.5-.9*u-.25*u*u*np.sign(u)*0,17.+30.*u,16.5+4.2*u+.45*u*abs(u)])
