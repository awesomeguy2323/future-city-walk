from lib import *
from mats import M
import plants as pl
VEG=[]  # terrace plant points (x,y,z,scale,kind)
TAU=2*np.pi
def selli(th,a,b,p): c,s=np.cos(th),np.sin(th); r=(np.abs(c/a)**p+np.abs(s/b)**p)**(-1/p); return r
def tower(name,x,y,a,b,H,kind,seed,rot=0.,p=2.6,fh=4.0,tw=0.,veg=.5,n=None,glass='tg1',z0=0.):
    r=np.random.default_rng(seed); R=max(a,b); per=TAU*(a+b)/2; n=n or int(np.clip(per/1.9,40,110)); nf=int(H/fh); th=np.arange(n)/n*TAU; ph=r.uniform(0,9,6)
    def prof(t):
        if kind=='fin': return .52+.48*np.cos(t*1.45)**.9
        if kind=='twist': return 1-.30*t**1.6+.05*np.sin(t*5+ph[0])
        if kind=='exo': return 1.0-.22*np.sin(np.clip(t*np.pi,0,np.pi)*.9)**2*(-1 if seed%2 else 1)-.25*t**3
        if kind=='terrace': return 1-.42*np.floor(t*5.01)/5*.9
        if kind=='low': return 1-.5*t
        return 1-.18*t**2.5
    def rad(t,thq): 
        q=selli(thq,a,b,p)*prof(t)
        if kind=='aqua': pass
        return q
    def outl(k,off=0.):
        t=k/nf; tt=th; rr=rad(t,tt)+off; ang=tt+rot+tw*t; return np.stack([x+rr*np.cos(ang),y+rr*np.sin(ang)],-1)
    def bal(k):
        t=k/nf
        if kind=='aqua': w=np.sin(th*3+t*9+ph[1])*np.sin(t*14+ph[2]+th*1)+.6*np.sin(th*5-t*17+ph[3]); return .9+1.5*np.clip(w,-.5,1.6)
        if kind=='low': return 1.6+1.2*np.sin(th*2+k*1.1+ph[1])
        if kind=='terrace': w=np.sin(th*2+k*.9+ph[1])+np.sin(th*3-k*.55+ph[2]); return .7+1.5*np.clip(w,0,1.4)
        if kind=='twist': return np.full(n,.45)
        if kind=='fin': return np.full(n,.25)
        return np.full(n,.22)
    mb=MB(); G_=[]
    for k in range(nf+1): G_.append(np.c_[outl(k),np.full(n,z0+k*fh)])
    mb.grid(np.array(G_),1,cv=True,uv=(lambda i:i*0.,lambda j:j*0.),flip=True) if False else None
    Gm=np.array(G_); uvf=(lambda I:I.astype(float),lambda J:J.astype(float))
    # glass skin: param (theta,floor)
    mb.grid(np.transpose(Gm,(1,0,2)),1,cu=True,uv=uvf,flip=False)
    # slabs
    th_s=.55 if kind in('aqua','terrace','low') else .42
    for k in range(1,nf+1):
        z=z0+k*fh; o=outl(k,bal(k)); i=outl(k,-.05); L=[np.c_[i,np.full(n,z+.02)],np.c_[o,np.full(n,z)],np.c_[o+(o-[x,y])*.0,np.full(n,z-th_s)],np.c_[i,np.full(n,z-th_s-.06)]]
        mb.grid(np.array(L),0,cv=True)
        if veg>0 and kind in('aqua','terrace','low','twist'):
            bw=bal(k); m=(r.random(n)<veg*.55)&(bw>1.2)
            for q in np.where(m)[0]: f=r.uniform(.55,.95); pnt=i[q]*(1-f)+o[q]*f; VEG.append((pnt[0],pnt[1],z,r.uniform(.7,1.5),0)); 
            m=(r.random(n)<veg*.35)&(bw>1.5)
            for q in np.where(m)[0]: VEG.append((o[q,0],o[q,1],z-.1,r.uniform(.8,1.4),1))
    # vertical fins
    if kind in('fin','twist','exo'):
        step=1 if kind=='fin' else 2; dep=.95 if kind=='fin' else .32
        for q in range(0,n,step):
            line=Gm[:,q]; d=line[:,:2]-[x,y]; d/=np.linalg.norm(d,axis=1,keepdims=True); t2=np.stack([-d[:,1],d[:,0]],-1); w=.09 if kind!='fin' else .15
            s=np.arange(0,nf+1,2 if tw else 4); s=np.unique(np.r_[s,nf]); l=line[s];dd=d[s];tt=t2[s]
            A=np.stack([np.c_[l[:,:2]-tt*w,l[:,2]],np.c_[l[:,:2]+dd*dep-tt*w,l[:,2]],np.c_[l[:,:2]+dd*dep+tt*w,l[:,2]],np.c_[l[:,:2]+tt*w,l[:,2]]]); mb.grid(A,0)
    if kind=='exo':   # diagrid exoskeleton with flowing tubes
        m=9
        for s in(-1,1):
            for q in range(m):
                kk=np.arange(0,nf+1); t=kk/nf; ang=q/m*TAU+s*(t*2.6+.35*np.sin(t*6)); rr=rad(t,ang)+.9; A=np.stack([x+rr*np.cos(ang+rot+tw*t),y+rr*np.sin(ang+rot+tw*t),z0+kk*fh],-1); mb.tube(A,np.interp(t,[0,1],[1.25,.55]),8,0,False)
    if kind in('fin',) :   # needle crown
        zt=z0+nf*fh; mb.tube([(x,y,zt-4),(x,y,zt+H*.14),(x,y,zt+H*.30)],[R*.20,R*.05,.12],10,0); 
    else:
        t=outl(nf); c=np.c_[t,np.full(n,z0+nf*fh+.0)]; up=np.c_[t,np.full(n,z0+nf*fh+3.2)]; mb.grid(np.stack([c,up]),0,cv=True,flip=False); cc=np.array([[x,y,z0+nf*fh+.6]]); mb.add(np.vstack([c,cc]),[[i,(i+1)%n,(i+2)%n,n] for i in range(0,n-1,2)],0)
        if veg>0:
            for q in range(int(10+R)): f=math.sqrt(r.random())*.85; w=r.integers(n); VEG.append((x+(t[w,0]-x)*f,y+(t[w,1]-y)*f,z0+nf*fh+.6,r.uniform(1.,2.4),2 if r.random()<.5 else 0))
    o=mb.obj(name,[M['whitef'],M[glass]],30); return o
def ring(cx,cy,cz,Ro=112,tr=19.,td=21.,yaw=.10):
    """colossal ring building: rounded-square section that twists half a turn (Moebius)"""
    nu,nv=300,64; u=np.arange(nu)/nu*TAU; v=np.arange(nv)/nv*TAU; U,V=np.meshgrid(u,v,indexing='ij'); rr=selli(V,1.,1.,3.6); tw=U*.5+.4; thk=1.+.22*np.cos(U+np.pi)   # heavier at base
    a=rr*np.cos(V)*tr*thk; b=rr*np.sin(V)*td*thk; A=a*np.cos(tw)-b*np.sin(tw); B=a*np.sin(tw)+b*np.cos(tw); Rm=Ro-tr; X=(Rm+A)*np.sin(U); Z=-(Rm+A)*np.cos(U); Y=B
    c,s=math.cos(yaw),math.sin(yaw); T=lambda X,Y,Z:np.stack([cx+X*c-Y*s,cy+X*s+Y*c,cz+Z],-1); P=T(X,Y,Z); mb=MB()
    # glazed skin (uv: panels along u, floors by section)
    f=np.arange(nu); mb.grid(P,0,cu=True,cv=True)
    # raised white ribbon edges running along the 4 twisting corners + cross ribs
    cent=T((Rm)*np.sin(U),0*U,-(Rm)*np.cos(U)); Nn=P-cent; Nn/=np.linalg.norm(Nn,axis=-1,keepdims=True)
    Vs=[int(nv*(k+.5)/4) for k in range(4)]
    ext=np.arange(nu+1)
    for k in Vs:
        w=2; idx=np.arange(k-w,k+w+1); q=[]
        for i in ext:
            ii=i%nu; sh=(nv//2)*(i//nu); jj=(idx+sh)%nv; lift=1.3*np.cos(np.linspace(-1,1,len(idx))*np.pi/2)**.35; q.append(P[ii,jj]+Nn[ii,jj]*lift[:,None])
        mb.grid(np.array(q),1)
    for i in range(0,nu,3):
        q=P[i]+Nn[i]*.55; q2=P[(i+1)%nu]*.22+P[i]*.78+Nn[i]*.55; mb.grid(np.stack([q,q2]),1,cv=True)
    # planted terraces on inner rim low part
    r=np.random.default_rng(4)
    for i in range(nu):
        for j in range(0,nv,2):
            n=Nn[i,j]
            if n[2]>.72 and r.random()<.5 and abs(u[i]-np.pi)>.5: VEG.append((*P[i,j],r.uniform(1.5,3.2),0))
    g=G('ringg'); p=g.P; x,y,z=p.xyz; fl=z/4.3; fv=fl.frac(); iu=(x*.55+y*.2); cell=g.v(iu.floor(),fl.floor(),1.); rc=g.wn(cell,1); r1,r2,_=rc.xyz; n=g.vm('NORMALIZE',g.vm('ADD',g.geo(1),g.vm('MULTIPLY',g.vm('SUBTRACT',rc,(.5,.5,.5)),.03))); F=g.fres(1.5,n); inter=g.mix(r1,(.012,.014,.016),(.07,.07,.065)); lit=(r2<.16); sh=g.mixs((.16+F).clip(),g.adds(g.diff(inter),g.em((1.,.68,.38),lit*.45)),g.gloss((.82,.90,.95),.02,n)); fr=g.m('MAXIMUM',fv<.24,iu.frac()<.10); sh=g.mixs(fr,sh,g.pbr(col=(.60,.585,.56),ro=.4)); M['ringg']=g.out(sh,haze=True)
    mb.obj('ring',[M['ringg'],M['whitef']],40)
    return T,Rm,tr
def waterfall(T,Rm,tr):
    """thin veils dropping through the ring"""
    zt=Rm-tr*1.0; g=G('fall'); uv=g.uv; u,v,_=uv.xyz; tm=g.N('ShaderNodeValue'); tm.name='time'; t=g.o(tm); w=g.noise(g.v(u*3.,v*1.2-t*.0,3.),2.,3.,col=False); q=g.v(u*15.+w*1.6,(v*1.0)**.75*5.5-t*.62,t*.05); n1=g.noise(q,1.3,5.,.62); n2=g.noise(g.v(u*46.,(v**.8)*9.-t*1.05,2.),1.2,3.); edge=g.rmp(u,0.,.16)*g.rmp(u,.84,1.,1.,0.); body=g.rmp(n1*.62+n2*.38,.34,.60); dens=body*edge*g.rmp(v,0.,.03)*g.rmp(v,.35,1.,.95,.25,'LINEAR')
    sh=g.adds(g.diff((.75,.76,.77)),g.transl((.95,.93,.88))); M['fall']=g.out(g.mixs((dens*.85).clip(),g.transp(),g.haze(sh)))
    mb=MB()
    for (xc,wd,yo) in((-20,18,0),(4,34,2.5),(30,14,-1.5)):
        nu,nv=14,30; uu=np.linspace(0,1,nu); vv=np.linspace(0,1,nv); U,V=np.meshgrid(uu,vv,indexing='ij'); x0=xc+(U-.5)*wd*(1+.55*V); z0=np.sqrt(np.maximum(zt**2-x0**2,0)); z=z0*(1-V)+(-112.+12)*V; yy=yo+np.sin(U*7+xc)*1.2-9*V**.5*.4
        P=T(x0,yy,z); mb.grid(P,0,uv=(lambda I:I/(nu-1),lambda J:J/(nv-1)))
    mb.obj('waterfall',[M['fall']],180)
    # drifting mist at the base: soft cards
    g=G('mist'); u,v,_=g.uv.xyz; tm=g.N('ShaderNodeValue'); tm.name='time'; t=g.o(tm); d=g.rmp(g.vm('LENGTH',g.vm('SUBTRACT',g.uv,(.5,.35,0))),.08,.48,1.,0.); n=g.noise(g.v(u*4.-t*.02,v*3.-t*.05,g.oid*9.+t*.03),1.4,4.,.6); M['mist']=g.out(g.mixs((d*g.rmp(n,.32,.75)*.5).clip(),g.transp(),g.adds(g.diff((.6,.6,.6)),g.transl((.95,.93,.9)))))
    for i,(xc,yo,w,h) in enumerate(((-18,-14,90,44),(8,-18,110,52),(28,-12,80,36))):
        mb=MB(); P=T(np.array([[xc-w/2,xc-w/2],[xc+w/2,xc+w/2]]),np.full((2,2),yo),np.array([[-112.+4,-112.+4+h]]*2)); mb.grid(P,0,uv=(lambda I:I*1.,lambda J:J*1.)); mb.obj(f'mist{i}',[M['mist']])
def guide(y):
    """guideway centreline x(y)"""
    return -26.-.0021*np.maximum(y-45,0)**2
def guideway():
    ys=np.concatenate([np.arange(-90,45,3.),np.arange(45,215,2.)]); C=np.c_[guide(ys),ys,np.full(len(ys),9.0)]; T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); Nn=np.stack([T[:,1],-T[:,0],0*ys],-1)
    prof=np.array([[-1.5,.0],[1.5,.0],[1.62,-.12],[1.55,-.34],[.95,-.62],[.60,-1.35],[.35,-1.62],[-.35,-1.62],[-.60,-1.35],[-.95,-.62],[-1.55,-.34],[-1.62,-.12]]); P=C[:,None]+Nn[:,None]*prof[None,:,0:1]; P[...,2]+=prof[None,:,1]; mb=MB(); mb.grid(P,0,cv=True)
    for o in(-.85,.85):
        q=np.array([[o-.11,.0],[o-.11,.17],[o+.11,.17],[o+.11,.0]]); Q=C[:,None]+Nn[:,None]*q[None,:,0:1]; Q[...,2]+=q[None,:,1]; mb.grid(Q,1)
    mb.obj('guideway',[M['white'],M['steel']],30)
    mb=MB()
    for y in np.arange(-64,200,27.):
        x=float(guide(y)); 
        for s in(-1,1): C2=spl([(x+s*.10,y,-6),(x+s*.12,y,.0),(x+s*.36,y,4.6),(x+s*1.25,y,8.55)],18); mb.tube(C2,np.interp(np.linspace(0,1,18),[0,.5,1],[.85,.52,.30]),18)
        mb.box((x,y,8.5),(2.9,.6,.22)); pass
    mb.obj('pylons',[M['white'],M['conc']],60,bevel=0)
def train():
    L,nc=76.,4; ny=240; s=np.linspace(0,1,ny); yy=(s-.5)*L; nose=np.minimum(np.clip((yy+L/2)/9.,0,1),np.clip((L/2-yy)/9.,0,1)); k=np.sqrt(1-(1-nose)**2.4); th=np.arange(40)/40*TAU; hw,hh=1.52,1.62; c,sn=np.cos(th),np.sin(th); x=np.sign(c)*np.abs(c)**.62*hw; z=np.sign(sn)*np.abs(sn)**.70*hh
    P=np.zeros((ny,40,3))
    for i in range(ny):
        kk=k[i]; gp=min(abs((yy[i]+L/2)/(L/nc)-j) for j in range(1,nc))*(L/nc); sh=.955 if gp<.35 else 1.; P[i]=np.c_[x*kk**.8*sh,np.full(40,yy[i]),1.72+z*np.where(z>0,kk**.75,kk**.4)*sh-.25*(1-kk)*(z>0)]
    mb=MB(); mb.grid(P,0,cv=True); 
    for e,fl in((0,0),(-1,1)): q=P[e]; n=40; mb.add(np.vstack([q,q.mean(0)[None]]),np.array([[i,(i+1)%n,(i+2)%n,n] for i in range(0,n,2)]))
    g=G('train'); p=g.obj; x,y,z=p.xyz; cell=L/nc; cy=((y+L/2)/cell).frac(); band=g.rmp(z,1.78,1.80)*g.rmp(z,2.66,2.68,1.,0.); nose=g.rmp(y.abs(),L/2-3.2,L/2-3.0,1.,0.); pil=(((y+L/2)/2.05).frac()<.06); door=((cy-.28).abs()<.045)+((cy-.72).abs()<.045); de=(((cy-.28).abs()-.045).abs()<.0012)+(((cy-.72).abs()-.045).abs()<.0012); win=band*nose*(1.-pil*(1.-door).clip()); line=g.rmp((z-1.52).abs(),.022,.026,1.,0.); gap=((cy-.5).abs()>.4915)*(y.abs()<(L/2-5.)); cab=g.rmp(y.abs(),L/2-4.6,L/2-4.4)*g.rmp(z,1.95,1.98)
    paint=g.pbr(col=g.mix(g.rmp(z,.95,1.0,1.,0.),(.74,.75,.75),(.10,.11,.12)),ro=.26,coat=1.,coatr=.04); seat=g.wn(g.v((y*1.1).floor(),1.,1.)); inn=g.mix(g.rmp(z,1.8,2.2)*(seat>.35),(.10,.075,.05),(.75,.58,.38)); glass=g.mixs((g.fres(1.5)+.06).clip(),g.em(inn,.55),g.gloss((1,1,1),.015)); sh=g.mixs(g.m('MAXIMUM',win,cab).clip(),paint,glass); sh=g.mixs((gap+de).clip(),sh,g.pbr(col=(.015,.015,.015),ro=.6)); sh=g.mixs(line*nose,sh,g.em((.25,.85,1.),3.2)); M['train']=g.out(sh)
    o=mb.obj('train',[M['train']],50); o.location=(-26,-300,9.12); o.scale=(1.22,1.1,1.22); return o
def flyer(name,L=5.2,hz=True):
    """ducted-fan air taxi"""
    mb=MB(); n=36; s=np.linspace(0,1,40); w=np.sin(np.pi*s**.72)**.75; th=np.arange(n)/n*TAU; P=np.zeros((40,n,3))
    for i,t in enumerate(s): hw=.95*w[i]; hh=(.82 if 1 else 0)*w[i]; c,sn=np.cos(th),np.sin(th); P[i]=np.c_[hw*np.sign(c)*np.abs(c)**.85,np.full(n,(.5-t)*L),np.where(sn>0,hh*sn*1.0,hh*.62*sn)+.10*np.sin(t*np.pi)]
    mb.grid(P,0,cv=True)
    for sx in(-1,1):
        for yy,rr in((1.35,.82),(-1.75,.92)):
            cx=sx*(1.75+.15*(yy<0)); cz=.28+.22*(yy<0); t=np.arange(37)/36*TAU; pf=[(rr,-.16),(rr+.10,-.10),(rr+.12,.02),(rr+.05,.15),(rr-.03,.13),(rr-.05,0),(rr,-.16)]; mb.lathe(pf,36,0,(cx,yy,cz)); mb.lathe([(0,.10),(.13,.07),(.16,-.02),(.08,-.12),(0,-.14)],16,1,(cx,yy,cz)); mb.lathe([(.15,.0),(rr-.05,.0)],36,3,(cx,yy,cz))
            mb.tube(spl([(sx*.55,yy*.82,.18),(sx*1.0,yy*.95,cz-.02),(cx-sx*rr*.96,yy,cz)],8),[.14,.12,.11,.10,.10,.09,.09,.08],10,0)
            for a in(0,TAU/4): d=np.array([math.cos(a),math.sin(a),0])*rr*.97; mb.tube([np.array([cx,yy,cz-.09])-d,np.array([cx,yy,cz-.09])+d],.018,6,1)
            mb.lathe([(rr+.136,-.012),(rr+.142,.018),(rr+.134,.045)],36,4 if yy>0 else 5,(cx,yy,cz))
    for sx in(-1,1):
        mb.tube(spl([(sx*.62,1.45,-.62),(sx*.64,1.2,-.80),(sx*.64,-.9,-.82),(sx*.62,-1.3,-.74)],16),.035,8,1)
        for yy in(.8,-.6): mb.tube([(sx*.42,yy,-.38),(sx*.64,yy,-.80)],.028,8,1)
    mb.box((0,.1,-.50),(.50,1.5,.10),1); mb.lathe([(0,-.62),(.07,-.61),(.09,-.55)],16,2,(0,.75,0)); mb.box((0,-.35,-.553),(.10,.10,.01),5)
    mb.tube([(0,-L*.36,.35),(0,-L*.47,.85)],[.10,.05],8,0); mb.box((0,-L*.47,.9),(1.1,.28,.04),0)
    g=G(name+'m'); x,y,z=g.obj.xyz; can=g.rmp(z-(.02-.14*y),.0,.02)*g.rmp(y,-.35,-.30)*g.rmp(y,2.35,2.4,1.,0.); ln=g.rmp((z-.06).abs(),.012,.016,1.,0.); b=g.mixs(can,g.pbr(col=g.mix(g.rmp(z,-.22,-.20,1.,0.),(.76,.77,.78),(.42,.43,.44)),ro=.28,coat=1.,coatr=.04),g.pbr(col=(.006,.008,.010),ro=.02,coat=1.)); b=g.mixs(ln*g.rmp(y.abs(),1.8,2.2,1.,0.),b,g.em((.5,.9,1.),2.5)); M[name+'m']=g.out(b,haze=hz)
    g=G('disc'); x,y,z=g.obj.xyz; M['disc']=g.out(g.mixs(.22,g.transp(),g.pbr(col=(.03,.03,.03),ro=.4))) if 'disc' not in M else M['disc']
    return mb.obj(name,[M[name+'m'],M['dark'],M['tint'],M['disc'],M['ledw'],M['red']],50,False)
def build():
    r=np.random.default_rng(11)
    # water, banks
    mb=MB(); mb.add([[-7.4,-400,-1.8],[-7.4,1600,-1.8],[-74,1600,-1.8],[-74,-400,-1.8]],[[0,1,2,3]]); mb.add([[-7.4,505,-1.79],[600,505,-1.79],[600,640,-1.79],[-7.4,640,-1.79]],[[0,1,2,3]]); mb.obj('canal',[M['water']])
    mb=MB(); mb.box((-7.0,400,-4),(.9,1600,7.88),0); mb.box((-74.5,400,-4),(1.,1600,8.6),0); mb.box((-74.6,400,.35),(1.6,1600,.25),1)
    mb.obj('quay',[M['quay'],M['whitef']])
    mb=MB(); mb.add([[-75,-500,.2],[-75,3000,.2],[-3000,3000,.2],[-3000,-500,.2]],[[0,1,2,3]]); mb.add([[-6.5,74,-.02],[-6.5,3000,-.02],[3000,3000,-.02],[3000,74,-.02]],[[3,2,1,0]]); mb.add([[30,-500,-.02],[30,74,-.02],[3000,74,-.02],[3000,-500,-.02]],[[3,2,1,0]]); mb.add([[-6.5,-500,-.03],[-6.5,-15.9,-.03],[30,-15.9,-.03],[30,-500,-.03]],[[3,2,1,0]]); mb.obj('land',[M['paver2']])
    TW=[('A1',-112,58,17,21,150,'aqua',1,.3,2.4,0,.8,'tg1'),('A2',-108,2,16,18,104,'terrace',2,.1,3.,0,.9,'tg2'),('A3',-172,98,18,18,236,'twist',3,0.,2.4,1.3,0,'tg3'),('A4',-182,18,20,16,188,'exo',4,.5,2.2,0,0,'tg1'),('A5',-268,135,22,22,320,'fin',5,0,2.2,0,0,'tg3'),('A6',-112,-70,18,18,140,'twist',6,0,3,.8,0,'tg2'),('A7',-190,-70,22,18,230,'aqua',7,0,2.2,0,.3,'tg1'),
        ('B1',-104,212,18,15,205,'aqua',8,.9,2.3,0,.6,'tg2'),('B2',-152,296,20,20,268,'exo',9,.2,2.4,.5,0,'tg3'),('B3',-176,392,24,20,300,'twist',10,0,2.8,1.6,0,'tg1'),('B4',-262,450,26,26,400,'fin',11,0,2.3,0,0,'tg3'),('B5',-215,560,22,28,250,'terrace',12,0,2.4,0,.4,'tg2'),
        ('T0',42,42,18,22,196,'aqua',13,.2,2.4,0,.8,'tg1'),('C1',52,134,17,17,248,'twist',14,0,2.6,1.5,.0,'tg3'),('C2',104,215,22,18,340,'exo',15,.4,2.3,0,0,'tg1'),('C3',48,255,15,20,150,'terrace',16,.2,2.6,0,.8,'tg2'),('C4',84,400,24,20,290,'aqua',17,.2,2.2,0,.3,'tg1'),('C5',168,372,22,22,420,'fin',18,0,2.3,0,0,'tg3'),('C6',112,96,20,20,290,'exo',19,0,2.2,0,0,'tg2'),('C7',95,20,18,18,240,'fin',20,0,2.4,0,0,'tg1'),('C8',70,-50,20,16,170,'twist',21,0,2.4,.7,0,'tg2'),
        ('D1',150,700,30,30,480,'twist',22,0,2.4,2.,0,'tg3'),('D2',-420,900,34,34,560,'fin',23,0,2.3,0,0,'tg3'),('D3',270,900,34,30,640,'exo',24,0,2.2,0,0,'tg1'),('D4',-150,1050,30,30,330,'aqua',25,0,2.2,0,0,'tg1'),('D5',-30,1250,36,30,420,'exo',26,0,2.4,0,0,'tg3'),('D6',-560,700,40,30,170,'terrace',27,0,2.4,0,0,'tg2'),('D7',-330,690,30,30,360,'aqua',28,0,2.4,0,0,'tg1'),('D8',-640,820,36,36,190,'aqua',29,0,2.4,0,0,'tg1'),('D9',330,520,30,30,380,'aqua',30,0,2.4,0,0,'tg2'),('E1',-480,1500,40,40,300,'fin',31,0,2.4,0,0,'tg1'),('E2',420,1500,50,50,760,'fin',32,0,2.4,0,0,'tg1'),('E3',-900,1300,50,50,260,'fin',33,0,2.4,0,0,'tg1')]
    for (nm,x,y,a,b,H,k,sd,rot,p,tw,vg,gl) in TW: tower(nm,x,y,a,b,H,k,sd,rot,p,4.0 if H<450 else 6.,tw,vg,None,gl)
    for i in range(46):    # distant skyline
        s=r.uniform(900,2600); an=r.uniform(-1.1,1.1); x,y=s*math.sin(an),s*math.cos(an); H=r.uniform(90,380)*(1+.5*(s>1500)); az=math.degrees(an)
        if abs(az+40)<6: H=min(H,s*.17)
        tower(f'F{i}',x,y,r.uniform(18,38),r.uniform(18,38),H,['fin','aqua','exo','twist'][i%4],100+i,r.uniform(0,3),2.4,8.,r.uniform(0,1.2),0,28,'tg3')
    # low terraced podium blocks along both banks
    for i,y in enumerate(list(range(-60,480,36))):
        if abs(y-136)<30: H=12
        else: H=r.uniform(14,30)
        tower(f'PL{i}',-93-r.uniform(0,6),y+r.uniform(-4,4),12,15,H,'low',200+i,r.uniform(-.2,.2),3.4,4.2,0,.9,60,['tg1','tg2'][i%2])
        if y>70: tower(f'PR{i}',30+r.uniform(0,10)+max(0,(y-300)*.1),y+6,11,14,r.uniform(16,34),'low',230+i,r.uniform(-.2,.2),3.4,4.2,0,.9,60,['tg1','tg2'][i%2])
    # mega spire + elevator thread
    zz=np.linspace(0,920,90); t=zz/920; mb=MB(); cx,cy=150,1240
    for q in range(3):
        a=q*TAU/3+t*3.2; rr=62*(1-t)**1.25+3; mb.tube(np.stack([cx+rr*np.cos(a),cy+rr*np.sin(a),zz],-1),np.interp(t,[0,1],[20,2.5]),20,0,False)
    for z in(150,300,430,540,640,730): t0=z/920; rr=62*(1-t0)**1.25+16; mb.lathe([(rr*.5,z-4),(rr,z-2),(rr+3,z+2),(rr,z+6),(rr*.5,z+7)],48,1,(cx,cy,0))
    mb.tube([(cx,cy,0),(cx,cy,900)],[14,3],16,1,False); mb.tube([(cx,cy,900),(cx,cy,1150)],[1.5,1.2],8,0,False); mb.obj('spire',[M['whitef'],M['tg3']],60)
    T,Rm,tr=ring(-72,520,106); waterfall(T,Rm,tr)
    # sky bridge between C1 and B1
    a=np.array([40,140,98.]); b=np.array([-92,206,104.]); s=np.linspace(0,1,60); C=a+(b-a)*s[:,None]; C[:,2]+=-9*np.sin(s*np.pi); d=(b-a)/np.linalg.norm(b-a); nn=np.array([d[1],-d[0],0]); th=np.arange(20)/20*TAU; P=C[:,None]+nn*(3.6*np.cos(th))[None,:,None]; P[...,2]+=(np.sin(th)*(1.4+2.2*np.sin(s*np.pi)[:,None])); mb=MB(); mb.grid(P,1,cv=True,uv=(lambda I:I*1.,lambda J:J*1.))
    for i in range(0,60): q=C[i]+(P[i]-C[i])*1.06; mb.grid(np.stack([q-d*.15,q+d*.15]),0,cv=True)
    C2=C.copy(); C2[:,2]+=14*np.sin(s*np.pi)+2; mb.tube(C2,.7,10,0)
    for i in range(3,57,3): mb.tube([C2[i],C[i]],.14,6,0)
    mb.obj('skybridge',[M['whitef'],M['tg1']],40)
    guideway(); tr_=train(); sculpture()
    # bank trees (instances) + terrace vegetation
    t2=[pl.tree(f'far{i}',12+i,7.4+.5*i,9,.82,.26,.185,12,10,'leaff',nleaf=13) for i in range(3)]
    far=[]
    for i,m in enumerate(t2):
        m2=m.copy(); m2.materials[1]=M['leaff']; o=bpy.data.objects.new(f'ft{i}',m2); coll('main').objects.link(o); far.append(o)
    P=[(-78.5+r.normal()*.6,y+r.normal(),.4) for y in np.arange(-60,480,6.3)]+[(-83+r.normal()*.8,y+r.normal(),.4) for y in np.arange(-60,480,9)]+[(-4+r.normal(),y,0) for y in np.arange(76,470,7.5)]+[(9+r.normal(),y+3,0) for y in np.arange(84,470,9)]+[(19+r.normal(),y,0) for y in np.arange(78,470,11)]; P=np.array(P); n=len(P); scatter('banktrees',P,np.c_[np.zeros((n,2)),r.uniform(0,6.28,n)],r.uniform(.95,1.5,n),far)
    for y in np.arange(-60,420,1.5):
        if vn(y,12,.05)>-.1: VEG.append((-73.95,y,.45,r.uniform(.5,1.0),1))
        if vn(y,13,.07)>-.3: VEG.append((-75.6,y,.45,r.uniform(.4,.8),0))
    bm=MB(); s=np.linspace(0,1,24); w=np.sin(np.pi*np.clip(s*.80+.0,0,1))**.6
    P=np.stack([np.stack([np.array([-1.,-.86,-.3,.3,.86,1.])*w[i]*1.9,np.full(6,(s[i]-.5)*-13),np.array([.95,.1,-.45,-.45,.1,.95])+.35*(1-s[i])**3],-1) for i in range(24)]); bm.grid(P,0); bm.grid(np.stack([P[:,0],P[:,5]]),0)
    P2=np.stack([np.stack([np.array([-1.,-.9,-.6,.6,.9,1.])*1.35*math.sin(math.pi*q)**.4,np.full(6,(q-.5)*-7.5-1),np.array([.95,1.5,2.15,2.15,1.5,.95])*1.+0.],-1) for q in np.linspace(.03,.97,16)]); bm.grid(P2,1,flip=True); bm.grid(P2[:,2:4]+np.array([0,0,.05]),0); boat=bm.obj('boat',[M['pearl'],M['tint']],35,False)
    for i,(x,y,rz) in enumerate(((-70.5,44,.02),(-70.3,84,-.03),(-70.6,152,3.1),(-70.2,230,0))): inst(boat,(x,y,-1.75),(0,0,rz),1.)
    inst(boat,(-46,34,-1.75),(0,0,.05),1.15,'ferry')
    V=np.array(VEG); bv=[]
    for i,(nm,kw) in enumerate((('v0',dict(R=1.1,n=300,L=.42)),('v1',dict(R=1.0,n=260,L=.34,hang=2.6)),('v2',dict(R=1.9,n=420,L=.55,flat=1.6)))): m=pl.bush(nm,60+i,**kw); o=bpy.data.objects.new(nm,m); coll('main').objects.link(o); bv.append(o)
    n=len(V); print('terrace plants',n); scatter('veg',V[:,:3],np.c_[np.zeros((n,2)),r.uniform(0,6.28,n)],V[:,3],bv,V[:,4].astype(int))
    # aerial traffic + sky liner
    f=flyer('flyF'); rr=np.random.default_rng(77); LANES=[]
    for i in range(34):
        lane=i%4; sp=[(0,1,0),(0,-1,0),(1,-.25,0),(-1,.25,0)][lane]; v=rr.uniform(19,25); d=np.array(sp,float); d/=np.linalg.norm(d)
        base=np.array([(-30+rr.normal()*4,rr.uniform(-60,620),62+rr.normal()*3),(-52+rr.normal()*4,rr.uniform(60,760),74+rr.normal()*3),(rr.uniform(-420,200),330+rr.normal()*5,150+rr.normal()*5),(rr.uniform(-100,420),240+rr.normal()*5,128+rr.normal()*5)][lane])
        o=inst(f,base,(0,0,math.atan2(-d[0],d[1])),rr.uniform(.95,1.5),'fly%02d'%i); LANES.append((o.name,base.tolist(),(d*v).tolist()))
    # hero flyer passing overhead
    h=flyer('flyH',5.6,False); inst(h,(0,-400,20),(0,0,0),1.15,'hero')
    # sky liner
    mb=MB(); s=np.linspace(0,1,60); w=np.sin(np.pi*s**.8)**.6; th=np.arange(40)/40*TAU; Pp=np.stack([np.c_[17*w[i]*np.cos(th)*1.25,np.full(40,(.5-s[i])*150),11*w[i]*np.sin(th)] for i in range(60)]); mb.grid(Pp,0,cv=True)
    for sx in(-1,1): mb.box((sx*16,-58,2),(26,16,.8),0); mb.box((sx*27,-60,5),(.8,14,10),0)
    g=G('liner'); x,y,z=g.obj.xyz; b1=g.rmp((z+3.).abs(),.9,1.0,1.,0.)*g.rmp(y.abs(),55.,56.,1.,0.); b2=g.rmp((z+5.6).abs(),.6,.7,1.,0.)*g.rmp(y.abs(),40.,41.,1.,0.); M['liner']=g.out(g.mixs(g.m('MAXIMUM',b1,b2),g.pbr(col=(.75,.76,.77),ro=.3,coat=.6),g.pbr(col=(.02,.025,.03),ro=.05)),haze=True); o=mb.obj('liner',[M['liner']],50); o.location=(-535,733,420); o.rotation_euler=(0,0,1.1); o.scale=(1.35,)*3
    return LANES

def sculpture():
    """levitating mirror-steel Moebius loop over a reflecting basin"""
    u=np.linspace(0,TAU,160,endpoint=False); n=28; v=np.arange(n)/n*TAU; U,V=np.meshgrid(u,v,indexing='ij'); rr=selli(V,1.,.34,2.5); a=rr*np.cos(V)*.62; b=rr*np.sin(V)*.62; tw=U*1.0; A=a*np.cos(tw)-b*np.sin(tw); B=a*np.sin(tw)+b*np.cos(tw); R=1.55+.12*np.cos(2*U); X=(R+A)*np.cos(U); Z=(R+A)*np.sin(U); mb=MB(); mb.grid(np.stack([X,B,Z],-1),0,cu=True,cv=True)
    g=G('mirror'); p=g.obj; M['mirror']=g.out(g.pbr(col=(.86,.85,.83),me=1.,ro=g.rmp(g.noise(p,2.,4.),.3,.7,.015,.06),n=g.bump(g.noise(p,1.2,2.),.03,.05))); o=mb.obj('sculpt',[M['mirror']],180); o.location=(2.2,43.5,3.55)
    mb=MB(); mb.lathe([(2.9,0),(2.95,.28),(2.9,.34),(2.6,.36),(2.55,.33),(2.5,.26)],72,0,(2.2,43.5,0)); mb.obj('basin',[M['conc']],40); th=np.arange(48)/48*TAU; mb=MB(); q=np.c_[2.2+2.56*np.cos(th),43.5+2.56*np.sin(th),np.full(48,.30)]; mb.add(np.vstack([q,[[2.2,43.5,.30]]]),[[i,(i+1)%48,(i+2)%48,48] for i in range(0,48,2)]); mb.obj('basinw',[M['puddle']]); mb=MB(); mb.lathe([(0,.05),(2.6,.05)],48,0,(2.2,43.5,0)); mb.obj('basinb',[M['dark']])
