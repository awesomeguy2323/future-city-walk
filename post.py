import sys,os,glob,math,numpy as np,cv2,subprocess
import PyOpenColorIO as ocio
import motion as mo
CFG=os.path.join(__import__('bpy').utils.resource_path('LOCAL'),'datafiles','colormanagement','config.ocio')
cfg=ocio.Config.CreateFromFile(CFG)
def view(look):
    t=ocio.DisplayViewTransform(src='Linear Rec.709',display='sRGB',view='AgX'); g=ocio.LegacyViewingPipeline(); g.setDisplayViewTransform(t)
    if look: g.setLooksOverrideEnabled(True); g.setLooksOverride(look)
    return g.getProcessor(cfg).getDefaultCPUProcessor()
CPU=view('AgX - Medium High Contrast')
AZ,EL=math.radians(-40.),math.radians(16.); SUN=np.array([math.sin(AZ)*math.cos(EL),math.cos(AZ)*math.cos(EL),math.sin(EL)])
def sunpx(t,W,H):
    _,yw,pt,rl=mo.cam(t)
    def Rz(a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
    def Rx(a): c,s=math.cos(a),math.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
    R=Rz(math.radians(yw))@Rx(math.radians(90+pt))@Rz(math.radians(rl)); d=R.T@SUN
    if d[2]>-.05: return None
    f=W*22/36.; return np.array([W/2+f*d[0]/-d[2],H/2-f*d[1]/-d[2]])
LUM=np.array([.2126,.7152,.0722],np.float32)
def meter(img):
    s=cv2.resize(img,(96,54),interpolation=cv2.INTER_AREA); l=np.clip(s@LUM,1e-3,6.); yy,xx=np.mgrid[0:54,0:96]; w=np.exp(-((xx-48)/44.)**2-((yy-30)/26.)**2); return float((np.log(l)*w).sum()/w.sum())
def exposure(ms,fps):
    ms=np.array(ms); key=math.log(.215); ev=(key-ms)*.62      # partial AE like a real camera
    out=np.zeros_like(ev); a=1-math.exp(-1/(fps*.38)); s=ev[:6].mean()
    for i,e in enumerate(ev): s+=(e-s)*a; out[i]=s
    return np.exp(out)
_rng=np.random.default_rng(1); NOISE=None; VIG=None
def grade(img,t,ex,k=0):
    global NOISE,VIG
    H,W=img.shape[:2]; sc=W/1920.
    img=np.maximum(img.astype(np.float32),0)
    img=img*np.array([1.015,1.0,.985],np.float32)
    # ---- glare (lens PSF): tight core + wide veiling
    src=np.minimum(img,30.); l=src@LUM; hot=np.clip((l-20.)/8.,0,1)[...,None]; src=np.minimum(src,9.)*(1+hot*9.)
    d=cv2.resize(src,(W//4,H//4),interpolation=cv2.INTER_AREA); g=0
    for sg,w in((1.2,.030),(4.,.016),(13.,.010),(40.,.010)): g=g+w*cv2.GaussianBlur(d,(0,0),sg*sc,borderType=cv2.BORDER_REPLICATE)*(np.array([1.,.95,.88],np.float32) if sg>10 else 1.)
    g=cv2.resize(g,(W,H),interpolation=cv2.INTER_LINEAR); img=img*.945+g
    # ---- light shafts from the sun through gaps
    sp=sunpx(t,W,H)
    if sp is not None and -W*.35<sp[0]<W*1.35 and -H*.6<sp[1]<H*1.4:
        q=cv2.resize(img,(W//6,H//6),interpolation=cv2.INTER_AREA); m=np.clip((q@LUM-.9)/1.6,0,1.); m=m*m; cx,cy=sp/6; h,w=m.shape; acc=np.zeros_like(m); n=28; yy,xx=np.mgrid[0:h,0:w].astype(np.float32); M=m.copy()
        for i in range(n):
            s=1-.62*(i+.5)/n; A=np.float32([[s,0,cx*(1-s)],[0,s,cy*(1-s)]]); acc+=cv2.warpAffine(m,A,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)*(1-i/n)
        acc/=n*.5; acc=cv2.GaussianBlur(acc,(0,0),2.); fall=np.exp(-np.hypot(xx-cx,yy-cy)/(w*.42)); off=1. if (0<=sp[0]<W and 0<=sp[1]<H) else .6
        sh=cv2.resize(acc*fall,(W,H),interpolation=cv2.INTER_CUBIC)[...,None]*np.array([1.,.76,.46],np.float32)*.14*off; img=img+sh*(1.-np.clip(img*.35,0,.8))
        # faint ghosts
        vis=float(np.clip((cv2.resize(src,(W//4,H//4))[max(0,int(sp[1]/4)-3):int(sp[1]/4)+4,max(0,int(sp[0]/4)-3):int(sp[0]/4)+4]).max() if (4<sp[0]<W-4 and 4<sp[1]<H-4) else 0,0,60)/60)
        if vis>.05:
            c=np.array([W/2,H/2]); v=c-sp; Y,X=np.mgrid[0:H//4,0:W//4].astype(np.float32); gh=np.zeros((H//4,W//4,3),np.float32)
            for kf,rd,col,a in((.55,16,(.5,.8,.5),.010),(1.30,30,(.9,.6,.35),.008),(1.62,13,(.4,.6,.95),.012),(2.05,52,(.7,.5,.3),.0045)):
                p=(sp+v*kf)/4; r=np.hypot(X-p[0],Y-p[1])/(rd*sc); gh+=(np.clip((1.05-r)/.12,0,1)*(.55+.45*np.clip(r,0,1)**3)*a)[...,None]*np.array(col,np.float32)
            img=img+cv2.resize(cv2.GaussianBlur(gh,(0,0),1.2),(W,H))*vis
    img=img*ex
    # ---- gentle local tone mapping (what a modern camera does)
    L=np.log2(np.maximum(img@LUM,1e-4)); s=cv2.resize(L,(W//4,H//4),interpolation=cv2.INTER_AREA).astype(np.float32); b=cv2.ximgproc.guidedFilter(s,s,int(44*sc),.55); b=cv2.resize(b,(W,H),interpolation=cv2.INTER_LINEAR)
    piv=-2.2; nb=piv+(b-piv)*np.where(b<piv,.80,.88); det=(L-b)*1.06; img=img*np.exp2(nb+det-L)[...,None].astype(np.float32)
    # ---- tone
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32) if VIG is None else (None,None)
    if VIG is None: r2=((xx-W/2)**2+(yy-H/2)**2)/((W/2)**2+(H/2)**2); VIG=(1/(1+.30*r2)**1.3)[...,None]
    img=np.ascontiguousarray((img*VIG).astype(np.float32)); CPU.applyRGB(img)
    # ---- colour: keep greens/golds alive, shadows slightly cool
    l=(img@LUM)[...,None]; img=l+(img-l)*1.10; img=img+np.clip(.35-l,0,.35)*np.array([-.010,.0,.016],np.float32)+np.clip(l-.5,0,.5)*np.array([.016,.003,-.018],np.float32)
    img=np.clip(img,0,1)
    # ---- lens: tiny lateral CA
    out=img.copy()
    for c,z in((0,1.00045),(2,.99955)): A=np.float32([[z,0,W/2*(1-z)],[0,z,H/2*(1-z)]]); out[...,c]=cv2.warpAffine(img[...,c],A,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # ---- sensor grain
    if NOISE is None: n=np.random.default_rng(2).normal(size=(H+256,W+256,3)).astype(np.float32); n=.8*n.mean(-1,keepdims=True)*1.73+.45*n; NOISE=cv2.GaussianBlur(n,(0,0),.65*sc); NOISE/=NOISE.std()
    r=np.random.default_rng(k*13+5); ox,oy=r.integers(0,256,2); n=NOISE[oy:oy+H,ox:ox+W]; n=n[::(-1 if k%2 else 1)]; l=(out@LUM)[...,None]; out=out+n*(.0058*(.35+1.3*np.sqrt(np.clip(l,0,1))*(1-.75*l)))
    return np.clip(out,0,1)
def rdexr(p):
    import OpenEXR
    with OpenEXR.File(p) as f: ch=f.channels(); return np.asarray(ch['RGB'].pixels if 'RGB' in ch else np.stack([ch[k].pixels for k in 'RGB'],-1)).astype(np.float32)
if __name__=='__main__':
    for p in sys.argv[2:]:
        im=rdexr(p); f=int(os.path.basename(p)[:4]); ex=exposure([meter(im)],30)[0]; print(p,im.shape,'meter',math.exp(meter(im)),'ex',ex,'max',im.max()); o=grade(im,f/mo.FPS,ex,f); cv2.imwrite(f'{sys.argv[1]}/{f:04d}.png',(o[...,::-1]*255+.5).astype(np.uint8))
