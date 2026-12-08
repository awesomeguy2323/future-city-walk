# Procedural sky dome: physical atmosphere (Cycles multiple-scattering) + ray-marched clouds + orbital ring.
import sys,os,tempfile,numpy as np,time,math
TMP=os.path.join(tempfile.gettempdir(),'sky_atmosphere.exr')
import numba as nb
W=int(sys.argv[1]) if len(sys.argv)>1 else 2048; H=W//4; OUT=sys.argv[2] if len(sys.argv)>2 else 'sky.exr'
AZ,EL=math.radians(-40.),math.radians(16.)   # sun: 40deg left of forward(+Y)
SUN=np.array([math.sin(AZ)*math.cos(EL),math.cos(AZ)*math.cos(EL),math.sin(EL)])
def atmosphere():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.samples=4; sc.cycles.use_denoising=False
    w=bpy.data.worlds.new('w'); sc.world=w; nt=w.node_tree; s=nt.nodes.new('ShaderNodeTexSky'); bg=[n for n in nt.nodes if n.type=='BACKGROUND'][0]
    s.sky_type='MULTIPLE_SCATTERING'; s.sun_disc=False; s.sun_elevation=EL; s.sun_rotation=AZ; s.altitude=20; s.air_density=1.15; s.aerosol_density=1.5; s.ozone_density=1.6
    nt.links.new(s.outputs[0],bg.inputs[0])
    c=bpy.data.cameras.new('c'); o=bpy.data.objects.new('c',c); sc.collection.objects.link(o); sc.camera=o; c.type='PANO'; c.panorama_type='EQUIRECTANGULAR'
    o.rotation_euler=(math.pi/2,0,0); sc.render.resolution_x=1024; sc.render.resolution_y=512; sc.render.image_settings.file_format='OPEN_EXR'; sc.render.image_settings.color_depth='32'; sc.render.filepath=TMP; sc.view_settings.view_transform='Raw'
    sc.render.use_file_extension=False; bpy.ops.render.render(write_still=True)
    im=bpy.data.images.load(TMP); a=np.empty(1024*512*4,np.float32); im.pixels.foreach_get(a); return a.reshape(512,1024,4)[256:,:,:3]  # row0=horizon .. up to zenith
rng=np.random.default_rng(7)
def worley(n,cells,seed):
    r=np.random.default_rng(seed); pts=r.random((cells,cells,cells,3)); g=(np.arange(n)+.5)/n*cells
    out=np.full((n,n,n),9.,np.float32); ci=g.astype(int); f=g-ci
    for dx in(-1,0,1):
        for dy in(-1,0,1):
            for dz in(-1,0,1):
                P=pts[np.ix_((ci+dx)%cells,(ci+dy)%cells,(ci+dz)%cells)]
                d=(P[...,0]+dx-f[:,None,None])**2+(P[...,1]+dy-f[None,:,None])**2+(P[...,2]+dz-f[None,None,:])**2
                out=np.minimum(out,d)
    return 1-np.clip(np.sqrt(out),0,1)
def perlin(n,cells,seed):
    r=np.random.default_rng(seed); G=r.normal(size=(cells,cells,cells,3)); G/=np.linalg.norm(G,axis=-1,keepdims=True); g=(np.arange(n)+.5)/n*cells; ci=g.astype(int); f=g-ci; u=f*f*f*(f*(f*6-15)+10); out=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1):
                q=G[np.ix_((ci+a)%cells,(ci+b)%cells,(ci+c)%cells)]
                d=q[...,0]*(f-a)[:,None,None]+q[...,1]*(f-b)[None,:,None]+q[...,2]*(f-c)[None,None,:]
                w=(u if a else 1-u)[:,None,None]*(u if b else 1-u)[None,:,None]*(u if c else 1-u)[None,None,:]
                out=out+d*w
    return out.astype(np.float32)
t0=time.time(); N=128
pf=sum(perlin(N,c,10+i)*.5**i for i,c in enumerate((4,8,16,32))); pf=(pf-pf.min())/(pf.max()-pf.min())
wf=worley(N,6,1)*.625+worley(N,12,2)*.25+worley(N,24,3)*.125
BASE=np.clip((pf-(1-wf)*.55)/(1-(1-wf)*.55*.4),0,1).astype(np.float32); BASE=(BASE-BASE.min())/(BASE.max()-BASE.min())
DET=(worley(64,4,4)*.5+worley(64,8,5)*.3+worley(64,16,6)*.2).astype(np.float32); DET=(DET-DET.min())/(DET.max()-DET.min())
print('noise',time.time()-t0)
@nb.njit(fastmath=True)
def tri(T,x,y,z):
    n=T.shape[0]; x=(x-math.floor(x))*n; y=(y-math.floor(y))*n; z=(z-math.floor(z))*n
    i=int(x)%n; j=int(y)%n; k=int(z)%n; fx=x-int(x); fy=y-int(y); fz=z-int(z); a=(i+1)%n; b=(j+1)%n; c=(k+1)%n
    return ((T[i,j,k]*(1-fz)+T[i,j,c]*fz)*(1-fy)+(T[i,b,k]*(1-fz)+T[i,b,c]*fz)*fy)*(1-fx)+((T[a,j,k]*(1-fz)+T[a,j,c]*fz)*(1-fy)+(T[a,b,k]*(1-fz)+T[a,b,c]*fz)*fy)*fx
B0,B1=1500.,3300.; R=6.371e6
@nb.njit(fastmath=True)
def dens(B,D,x,y,z,h,hi):
    hh=(h-B0)/(B1-B0)
    if hh<=0 or hh>=1: return 0.
    cov=tri(B,x/21000.+.13,y/21000.+.61,.37)            # large scale coverage
    cov=.50+.55*(cov-.35)*1.9
    cov=min(max(cov,.0),.74)
    n=.72*tri(B,x/11000.,y/11000.,h/9000.+.2)+.28*tri(B,x/3700.+.4,y/3700.,h/3700.)+.06
    prof=min(hh/.10,1.)*min(max((1-hh)/.75,0.),1.)**.7
    v=n*prof; th=1-cov
    v=(v-th*.80)/(1-th*.80)
    if v<=0: return 0.
    if hi:
        d=tri(D,x/900.,y/900.,h/900.); d2=tri(D,x/260.+.3,y/260.,h/260.)
        e=.65*d+.35*d2
        if hh<.25: e=1-e*.8-.2*(hh/.25)
        v=(v-(1-e)*.26*(1-v))/(1-.26)
    return max(v,0.)
@nb.njit(fastmath=True)
def hg(c,g): return (1-g*g)/(4*math.pi*(1+g*g-2*g*c)**1.5)
@nb.njit(parallel=True,fastmath=True)
def march(B,D,W,H,S,sunc,ambt,ambb,ha):
    out=np.zeros((H,W,4),np.float32); jit=np.random.random((H,W))
    for j in nb.prange(H):
        el=(j+.5)/H*math.pi/2; se=math.sin(el); ce=math.cos(el)
        if el<.018: 
            out[j,:,3]=1.; continue
        for i in range(W):
            az=((i+.5)/W*2-1)*math.pi; dx=math.sin(az)*ce; dy=math.cos(az)*ce; dz=se
            b=R*dz; t0=-b+math.sqrt(b*b+2*R*B0+B0*B0); t1=-b+math.sqrt(b*b+2*R*B1+B1*B1)
            t1=min(t1,t0+14000.)
            if t0>70000: out[j,i,3]=1.; continue
            cs=dx*S[0]+dy*S[1]+dz*S[2]; T=1.; cr=0.;cg=0.;cb=0.; ns=90; st=(t1-t0)/ns; t=t0+st*jit[j,i]; dm=0.;dw=0.
            while t<t1 and T>.01:
                x=dx*t;y=dy*t;h=dz*t+(t*ce)**2/(2*R)
                d=dens(B,D,x,y,h,h,False)
                if d>0: d=dens(B,D,x,y,h,h,True)
                if d>0:
                    sg=d*.026; od=0.; l=60.; lt=0.
                    for k in range(7):
                        lt+=l; xx=x+S[0]*lt; yy=y+S[1]*lt; hh=h+S[2]*lt
                        od+=dens(B,D,xx,yy,hh,hh,k<3)*l*.026; l*=1.65
                    L=0.; a=1.;bb=1.;c=1.
                    for o in range(4):
                        L+=a*math.exp(-od*bb)*(.75*hg(cs,.82*c)+.25*hg(cs,-.15*c)); a*=.62;bb*=.36;c*=.55
                    hf=min(max((h-B0)/(B1-B0),0.),1.); powd=1-math.exp(-sg*st*3.-.15)
                    tr=math.exp(-sg*st); w=T*(1-tr)
                    am=ambb*(1-hf**.6)+ambt*hf**.6
                    cr+=w*(L*sunc[0]*powd*1.3+am[0]); cg+=w*(L*sunc[1]*powd*1.3+am[1]); cb+=w*(L*sunc[2]*powd*1.3+am[2])
                    dm+=w*t; dw+=w; T*=tr
                t+=st
            if dw>0:
                dm/=dw; f=1-math.exp(-dm/26000.); ii=int((i+.5)/W*ha.shape[0]); aa=1-T
                cr=cr*(1-f)+ha[ii,0]*aa*f; cg=cg*(1-f)+ha[ii,1]*aa*f; cb=cb*(1-f)+ha[ii,2]*aa*f
            out[j,i,0]=cr;out[j,i,1]=cg;out[j,i,2]=cb;out[j,i,3]=T
    return out
def zoom(a,h,w):
    import cv2; return cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC)
A=atmosphere(); print('atm',A.mean((0,1)),A.max(),time.time()-t0)
sc=.42/ A[:,:,:].mean(); A=A*sc     # normalise mean sky radiance to .42
hor=A[8:22].mean(0); 
import cv2
hor=cv2.GaussianBlur(np.concatenate([hor]*3)[None],(0,0),12)[0][1024:2048]
zen=A[300//2:].mean((0,1)); allm=A.mean((0,1))
sunc=np.array([1.,.74,.48])*11.5
ambt=(allm*.62+np.array([.02,.02,.02])).astype(np.float64); ambb=(allm*np.array([.52,.46,.44])+hor.mean(0)*.06).astype(np.float64)
CW=W; t1=time.time()
C=march(BASE,DET,CW,CW//4,SUN,sunc,ambt,ambb,hor.astype(np.float64)); print('clouds',time.time()-t1)
sky=np.maximum(zoom(A.astype(np.float32),H,W),0)
# --- coordinates
azs=((np.arange(W)+.5)/W*2-1)*np.pi; els=(np.arange(H)+.5)/H*np.pi/2
az,el=np.meshgrid(azs,els); D=np.stack([np.sin(az)*np.cos(el),np.cos(az)*np.cos(el),np.sin(el)],-1)
# --- high thin cirrus (two stretched fbm sheets on a flat layer 8.5km up)
def samp(T,x,y,z):
    n=T.shape[0]; f=lambda v:((v-np.floor(v))*n)
    from scipy.ndimage import map_coordinates
    return map_coordinates(T,[f(x).ravel(),f(y).ravel(),f(np.broadcast_to(z,x.shape)).ravel()],order=1,mode='wrap').reshape(x.shape)
k=np.minimum(8500/np.maximum(D[...,2],.03),90000); X,Y=D[...,0]*k,D[...,1]*k
th=.5; U=X*math.cos(th)+Y*math.sin(th); V=-X*math.sin(th)+Y*math.cos(th)
wx=samp(BASE,U/30000,V/30000,.2)-.5; wy=samp(BASE,U/30000,V/30000,.7)-.5
c1=samp(BASE,U/52000+wx*.22,V/12000+wy*.3,.1); c2=samp(DET,U/9000+wx*.9,V/1500+wy*1.1,.3); c3=samp(BASE,U/15000+wx*.5,V/2600+wy*.6,.8)
ci=np.clip((c1-.26)*1.9,0,1)*(.30*c2+.70*np.clip(c3*1.8-.22,0,1))*1.45; ci*=np.clip((D[...,2]-.04)/.2,0,1)
cs=(D*SUN).sum(-1); ph=.20+.60*np.clip(cs,0,1)**5+2.2*np.clip(cs,0,1)**60
cicol=ph[...,None]*np.array([1,.86,.70])+allm*.78
ca=np.clip(ci*.95,0,.80)[...,None]
# --- orbital ring: pale arc seen in daylight (great circle band with gaps)
_a,_e=math.radians(10),math.radians(-16); ax=np.array([math.sin(_a)*math.cos(_e),math.cos(_a)*math.cos(_e),math.sin(_e)]); q=(D*ax).sum(-1); w=-(q-math.cos(math.radians(59.)))*1.1
band=lambda c,h:np.clip((h-np.abs(w-c))/.0022+.5,0,1)
px=1.5*2*np.pi/W
r=.85*band(0,.0150)+.70*band(.0285,.0070)+.45*band(-.0250,.0040)+.28*band(.0420,.0022)-.5*band(.0036,.0015)-.35*band(-.0080,.0010)-.25*band(.0105,.0008)-.3*band(.0270,.0010)
r=np.clip(r,0,1); 
u0=np.cross(ax,[0,0,1]); u0/=np.linalg.norm(u0); v0=np.cross(ax,u0); phi=np.arctan2((D*v0).sum(-1),(D*u0).sum(-1))
r*=.93+.04*np.sin(phi*60)
r*=np.clip((D[...,2]-.03)/.45,0,1)**.8*np.clip(1-np.clip(cs,0,1)**10*1.2,0,1)
ringc=np.array([.50,.485,.46])
g_=np.clip(cs,0,1)**4*np.exp(-np.clip(D[...,2],0,1)/.35)*.75+.35*np.exp(-np.clip(D[...,2],0,1)/.07)*(.4+.6*np.clip(cs*.5+.5,0,1))
sky=sky*(1+np.clip(g_,0,1)[...,None]*(np.array([1.10,.93,.66])-1))
out=sky+ (r*.95)[...,None]*ringc
out=out*(1-ca)+cicol*ca
C=C if C.shape[0]==H else zoom(C,H,W)
out=out*C[...,3:4]+C[...,:3]
# gentle aureole from aerosols near the sun
ang=np.degrees(np.arccos(np.clip(cs,-1,1))); out+=(16.*np.exp(-ang/.95)+2.4*np.exp(-ang/2.6)+.24*np.exp(-ang/8.))[...,None]*np.array([1,.74,.42])*(.35+.65*C[...,3:4])
import OpenEXR
def wexr(p,a): OpenEXR.File({'compression':OpenEXR.PIZ_COMPRESSION,'type':OpenEXR.scanlineimage},{'RGB':np.ascontiguousarray(a.astype(np.float16))}).write(p)
wexr(OUT,out[::-1]); 
h2=zoom(hor[None].astype(np.float32),1,512); wexr(OUT.replace('.exr','_hor.exr'),np.repeat(h2,4,0))
pv=np.clip(1-np.exp(-out[::-1]*1.1),0,1)**(1/2.2); cv2.imwrite(OUT.replace('.exr','.jpg'),(pv[...,::-1]*255).astype(np.uint8))
print('done',time.time()-t0,'mean',out.mean((0,1)),'hor',hor.mean(0))
