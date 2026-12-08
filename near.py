from lib import *
from mats import M
import plants as pl
X0,X1,Y0,Y1=-6.52,9.9,-16.,74.
def hz(x,y):
    h=.0078*vn2(x/2.3,y/3.3,1)+.0026*vn2(x/.8,y/1.,2)+.0009*vn2(x/.3,y/.3,3)
    return h-.0022+.004*sm(np.abs(x-3.9),.0,.25)-.004   # shallow gutter line at x=3.9
def ground():
    r=np.random.default_rng(3); Vs,Fs,T=[],[],[];k=0; x=X0
    ci=0
    while x<X1-.1:
        w=.60; y=Y0-r.uniform(0,1.)
        if abs(x-(-2.52))<.31: x+=.0
        while y<Y1:
            L=r.choice([.6,.9,1.2,1.2]); near=(y>-3)&(y<34); nx,ny=(5,max(4,int(L/.11))) if near else (2,2)
            g,b=.0016,.0032; xs=np.r_[g,g+b+np.linspace(0,w-2*(g+b),nx),w-g]+x; ys=np.r_[g,g+b+np.linspace(0,L-2*(g+b),ny),L-g]+y
            XX,YY=np.meshgrid(xs,ys,indexing='ij'); Z=hz(XX,YY)*.85+r.normal()*.0004+(XX-x-w/2)*r.normal()*.0016+(YY-y-L/2)*r.normal()*.0010
            e=np.zeros_like(Z); e[[0,-1],:]=1; e[:,[0,-1]]=1; Z-=e*.0028
            V=np.stack([XX,YY,Z],-1).reshape(-1,3); nu,nv=XX.shape; I,J=np.meshgrid(np.arange(nu-1),np.arange(nv-1),indexing='ij'); f=np.stack([I*nv+J,(I+1)*nv+J,(I+1)*nv+J+1,I*nv+J+1],-1).reshape(-1,4)
            Vs.append(V);Fs.append(f+k);k+=len(V); t=np.clip(r.beta(2.2,2.2)+.18*np.sin(x*1.3+y*.21),0,1); T.append(np.full(len(f),t)); y+=L
        x+=w; ci+=1
    o=mesh('pavers',np.vstack(Vs),np.vstack(Fs),M['granite'],None,None,{'tone':('FACE','FLOAT',np.concatenate(T))},18); print('pavers',k)
    xs=np.arange(X0-3,X1+.2,.35); ys=np.arange(Y0,Y1+.1,.5); XX,YY=np.meshgrid(xs,ys,indexing='ij'); mb=MB(); mb.grid(np.stack([XX,YY,hz(XX,YY)*.85-.0056],-1)); mb.obj('joint',[M['joint']],180)
    xs=np.arange(X0,X1,.10); ys=np.arange(-6,46,.10); XX,YY=np.meshgrid(xs,ys,indexing='ij'); dp=-.0062-hz(XX,YY)*.85; nv=len(ys); I,J=np.meshgrid(np.arange(len(xs)-1),np.arange(nv-1),indexing='ij'); kp=np.maximum.reduce([dp[:-1,:-1],dp[1:,:-1],dp[1:,1:],dp[:-1,1:]])>-.0020; f=np.stack([I*nv+J,(I+1)*nv+J,(I+1)*nv+J+1,I*nv+J+1],-1)[kp]; mesh('puddles',np.stack([XX,YY,np.full_like(XX,-.0040)],-1).reshape(-1,3),f,M['puddle2'],None,None,{'d':('POINT','FLOAT',dp)})
    # inlaid bronze strip with flush light line, travelling pulses
    for xx in(-2.95,):
        mb=MB(); n=90; ys=np.linspace(Y0,Y1,n*4); z=hz(np.full_like(ys,xx),ys)*.85
        for a,b,m,dz in((-.055,-.022,0,.0042),(.022,.055,0,.0042),(-.022,.022,1,.0036)): mb.grid(np.stack([np.stack([np.full_like(ys,xx+a),ys,z+dz],-1),np.stack([np.full_like(ys,xx+b),ys,z+dz],-1)]),m,flip=False)
        for s in(-.055,.055): mb.grid(np.stack([np.stack([np.full_like(ys,xx+s),ys,z+dz+.0012],-1),np.stack([np.full_like(ys,xx+s),ys,z-.006],-1)]),0)
        g=G('led'); p=g.P; y=p.xyz[1]; tm=g.N('ShaderNodeValue'); tm.name='time'; t=g.o(tm); ph=(y*.085-t*.55).frac(); pulse=g.rmp(ph,.80,1.0,0.,1.)**2.; f=g.fres(1.5); sh=g.mixs(f,g.em(g.mix(pulse,(.50,.80,.95),(.85,.97,1.)),.32+pulse*2.6),g.gloss((1,1,1),.06)); M['led']=g.out(sh); mb.obj('ledline',[M['bronze'],M['led']])
    # slot drain with steel grate at x=3.9
    mb=MB()
    for y in np.arange(Y0,50,.032): mb.box((3.9,y,-.0035),(.10,.016,.006))
    for s in(-.06,.06): mb.box((3.9+s,(Y0+50)/2,-.0025),(.018,50-Y0,.008))
    mb.obj('drain',[M['steel']]); mb=MB(); mb.box((3.9,20,-.012),(.14,70,.006)); mb.obj('drainb',[M['dark']])
    # tactile steel studs
    mb=MB(); mb.lathe([(0,.0048),(.008,.0045),(.0125,.0028),(.0155,0.),(.0165,-.004)],14); st=mb.obj('stud',[M['steel']],180)
    P=[(x,y,float(hz(np.array(x),np.array(y)))*.85) for x in(-2.62,-2.56,-2.50,-2.44) for y in np.arange(-4,40,.06)]; P=np.array(P); scatter('studs',P,np.zeros_like(P),np.ones(len(P)),[st])
def rib(y):
    s=math.sin(y*.085+.6); s2=math.sin(y*.085+1.5); tip=1.45+1.15*s; ztip=8.5+.75*s2
    F=spl([(8.15,-.1),(8.0,1.4),(7.62,3.3),(6.75,5.25),(5.1,6.95+.2*s2),((tip+5.1)/2+.1,7.95+.45*s2),(tip,ztip)],46); B=spl([(7.35,3.9),(8.0,5.9),(9.6,7.7),(12.2,8.7),(15,9.2)],26); return F,B
def loft(mb,C,y,dep,wid,n=22,m=0,p=.72):
    t=np.linspace(0,1,len(C)); T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True); Nn=np.stack([-T[:,1],T[:,0]],-1); th=np.arange(n)/n*2*np.pi; c=np.sign(np.cos(th))*np.abs(np.cos(th))**.9; s=np.sign(np.sin(th))*np.abs(np.sin(th))**p
    d=np.interp(t,*dep)[:,None]/2*c[None]; w=np.interp(t,*wid)[:,None]/2*s[None]; P=np.stack([C[:,0:1]+Nn[:,0:1]*d,y+w,C[:,1:2]+Nn[:,1:2]*d],-1); mb.grid(P,m,cv=True)
def canopy():
    mb=MB(); ys=np.arange(-12.4,64,3.2); Fs=[];
    for y in ys:
        F,B=rib(y); Fs.append(F); loft(mb,F,y,([0,.06,.22,.5,.62,.82,1],[.80,.62,.52,.92,.80,.42,.07]),([0,.06,.5,.8,1],[.46,.34,.36,.22,.07])); loft(mb,B,y,([0,.3,1],[.75,.5,.34]),([0,1],[.32,.2]),16)
        # base shoe
        mb.box((8.2,y,.02),(1.15,.62,.05),1)
    mb.obj('ribs',[M['white'],M['bronze']],40)
    # spine + purlins follow the undulation
    yy=np.linspace(ys[0]-1.2,ys[-1]+1.2,150); mb=MB()
    def along(i,off=0.): 
        r=[]
        for y in yy: F,_=rib(y); T=F[min(i+1,45)]-F[max(i-1,0)]; T/=np.linalg.norm(T); r.append([F[i,0]-T[1]*off*-1,y,F[i,1]+abs(T[0])*off])
        return np.array(r)
    mb.tube(along(25),.15,16); mb.tube(along(45),.05,10)
    for i in(30,34,38,42): mb.tube(along(i,.26 if i<34 else .22 if i<38 else .16),.036,8)
    mb.obj('spine',[M['white']],180)
    # glass skin: continuous smooth surface, gaps at the ribs
    st=np.arange(28,45,2); lift=lambda i:.34 if i<34 else .27 if i<40 else .20
    g=MB()
    for k in range(len(ys)-1):
        yf=np.linspace(ys[k]+.03,ys[k+1]-.03,6); S_=[]
        for y in yf: F,_=rib(y); S_.append(np.array([[F[i,0],y,F[i,1]+np.interp(i,[28,34,40,45],[.36,.31,.24,.18])] for i in range(28,46)]))
        g.grid(np.array(S_))
    g.obj('canopyglass',[M['canopy']],180)
    A=np.array([[ [F[i,0],F[i,1]+lift(i)] for i in st] for F in Fs])
    # stainless spider clamps on the glass
    mb=MB()
    for k in range(len(ys)):
        for j in range(len(st)): mb.box((A[k,j,0],ys[k],A[k,j,1]+.0),(.09,.14,.035))
    mb.obj('clamps',[M['steel']],bevel=.008)
    # linear warm lights under shoulder
    mb=MB()
    for k in range(len(ys)-1): F=Fs[k]; mb.box((F[25,0]-.02,(ys[k]+ys[k+1])/2,F[25,1]-.17),(.05,2.2,.02))
    mb.obj('spinelight',[M['ledw']])
def facade():
    xF=10.; mb=MB(); gl=MB(); ya,yb=-14,64
    for y in np.arange(ya,yb+.1,1.6):
        mb.box((xF+.06,y,4.0),(.16,.055,8.0),0)
        gl.add([[xF,y+.03,.14],[xF,y+1.57,.14],[xF,y+1.57,3.26],[xF,y+.03,3.26]],[[0,1,2,3]]); gl.add([[xF,y+.03,3.34],[xF,y+1.57,3.34],[xF,y+1.57,7.9],[xF,y+.03,7.9]],[[0,1,2,3]])
    for z in(.07,3.3,7.95): mb.box((xF+.05,(ya+yb)/2,z),(.12,yb-ya,.10 if z!=.07 else .14),0)
    mb.box((xF-.02,(ya+yb)/2,3.3),(.10,yb-ya,.03),0)
    mb.obj('mullions',[M['bronze']],bevel=.006); gl.obj('shopglass',[M['shop']])
    # interior
    mb=MB(); mb.box((15.5,25,-.05),(11,80,.1),0); mb.box((15.5,25,8.3),(11.4,80,.3),1); mb.box((21.2,25,4),(.2,80,8.4),1); mb.box((15.5,-15.2,4),(11,.2,8.4),1); mb.box((15.5,65,4),(11,.2,8.4),1)
    mb.box((15.6,25,3.55),(8.6,80,.35),1)   # mezzanine
    mb.obj('interior',[M['terr'],M['wallw']])
    r=np.random.default_rng(5); mb=MB()
    for y in np.arange(-14,64,.14): mb.box((21.0,y,1.7),(.09,.07,3.4),0,a=r.random()); 
    for y in np.arange(-14,64,.28): mb.box((21.0,y,5.9),(.09,.09,4.4),0,a=r.random())
    for y in np.arange(-14,64,.20): mb.box((15.4,y,3.35),(8.3,.06,.05),0,a=r.random())
    # soffit fascia of canopy back
    mb.obj('slats',[M['wood']],attr=True)
    mb=MB()
    for y in np.arange(-11,62,4.): 
        rr=.85+.3*((y*7)%1); th=np.linspace(0,2*np.pi,49); mb.tube(np.stack([14.4+rr*np.cos(th),y+rr*np.sin(th),np.full(49,6.2+.5*math.sin(y))],-1),.035,8,0,False)
    for y in np.arange(-13,63,2.6): mb.box((12.4,y,3.31),(.04,1.6,.02),0); mb.box((17,y,3.31),(.04,1.6,.02),0)
    mb.box((20.8,25,.05),(.05,78,.03),0)
    mb.obj('pend',[M['warm']])
    # lobby furniture: curved sofas, desks, columns
    mb=MB()
    for i,y in enumerate(np.arange(-8,60,6.5)):
        m=i%3; x=13.2+1.2*(i%2); mb.box((x,y,.22),(.95,2.3,.30),m); mb.box((x+.40,y,.52),(.2,2.3,.42),m); mb.box((x,y-1.1,.42),(.95,.18,.36),m); mb.box((x-1.3,y,.20),(.6,1.1,.05),3)
        mb.tube([(x-1.3,y,0),(x-1.3,y,.2)],.05,10,3)
    mb.obj('sofa',[M['fabC'],M['fabA'],M['fabB'],M['dark']],bevel=.07)
    mb=MB()
    for y in np.arange(-10.8,62,6.4): mb.lathe([(.28,0),(.22,.3),(.20,1.8),(.24,3.4)],28,0,(16.8,y,0)); mb.lathe([(.22,3.7),(.2,6),(.5,8.2)],28,0,(16.8,y,0))
    mb.obj('cols',[M['white']],180)
    # podium edge slab above facade (deep white curved fascia) with planted roof edge
    yy=np.linspace(-16,66,120); th=np.linspace(-.5*np.pi,.5*np.pi,9); P=np.stack([np.stack([11.6-.55*np.cos(th)+.25*np.sin(y*.085),np.full(9,y),9.05+.42*np.sin(th)],-1) for y in yy]); mb=MB(); mb.grid(P,flip=True); mb.add([[11.6,-16,9.47],[30,-16,9.47],[30,66,9.47],[11.6,66,9.47]],[[0,1,2,3]]); mb.add([[11.6,-16,8.63],[30,-16,8.63],[30,66,8.63],[11.6,66,8.63]],[[3,2,1,0]]); mb.obj('fascia',[M['white']],60)
def stadium(x0,x1,y0,y1,z,n=10):
    r=(x1-x0)/2; cx=(x0+x1)/2; th=np.linspace(0,np.pi,n); a=np.stack([cx+r*np.cos(th),y1-r+r*np.sin(th)],-1); b=np.stack([cx+r*np.cos(th+np.pi),y0+r+r*np.sin(th+np.pi)],-1); p=np.vstack([a,b]); return np.c_[p,np.full(len(p),z)]
SEG=[(2.4,15.2),(22.6,36.),(38.5,52),(54.5,70)]
def planters():
    r=np.random.default_rng(8); mb=MB(); wd=MB()
    for ya,yb in SEG:
        o0=stadium(-6.5,-4.25,ya,yb,0); prof=[(0.,.0),(.06,.06),(.02,.44),(.0,.50),(.015,.525),(.13,.525),(.15,.50),(.15,.40)]
        R=[]
        c=o0[:,:2].mean(0)
        ctr=np.c_[np.full(len(o0),-5.375),np.clip(o0[:,1],ya+1.125,yb-1.125)]; d=o0[:,:2]-ctr; d/=np.linalg.norm(d,axis=1,keepdims=True)
        for off,z in prof: R.append(np.c_[o0[:,:2]-d*off,np.full(len(o0),z)])
        mb.grid(np.array(R),0,cv=True); s=R[-1].copy(); s[:,2]=.42; n=len(s); cc=s.mean(0); V=np.vstack([s,[cc]]); mb.add(V,[[i,(i+1)%n,n,n] for i in range(n)][:0] or [[i,(i+1)%n,(i+2)%n,n] for i in range(0,n-1,2)]+[[n-1,0,n,n]][:0],1)
        # timber bench along promenade side
        for k in range(6):
            for y in np.arange(ya+2.0,yb-3.6,1.6): wd.box((-4.20+.078*k+.02,y+.8,.455),(.066,1.59,.035),0,a=r.random())
        for y in np.arange(ya+2.2,yb-3.4,1.6): mb.box((-4.0,y+.6,.39),(.44,.06,.09),2); mb.box((-3.98,y+.6,.18),(.07,.05,.36),2)
        mb.box((-4.02,(ya+yb)/2,.425),(.015,yb-ya-5,.012),3)
    mb.obj('planter',[M['white'],M['soil'],M['dark'],M['ledw']],40); wd.obj('bench',[M['wood']],attr=True,bevel=.006)
    # low planter strip between ribs on right
    mb=MB()
    for y in np.arange(-12.4,60,3.2): mb.box((9.3,y+1.6,.17),(.75,2.3,.34),0); mb.box((9.3,y+1.6,.335),(.63,2.18,.02),1)
    mb.obj('planterR',[M['conc'],M['soil']],bevel=.02)
def balustrade():
    r=np.random.default_rng(2); g=MB(); s=MB(); w=MB(); x=-6.85
    for y in np.arange(-16,74,1.5):
        g.add([[x,y+.03,.06],[x,y+1.47,.06],[x,y+1.47,1.08],[x,y+.03,1.08]],[[0,1,2,3]]); g.add([[x-.014,y+.03,.06],[x-.014,y+1.47,.06],[x-.014,y+1.47,1.08],[x-.014,y+.03,1.08]],[[0,1,2,3]]); s.box((x-.05,y,.55),(.035,.014,1.1)); s.box((x+.0,y,.25),(.06,.05,.05)); s.box((x,y,.92),(.06,.05,.05))
    s.box((x,29,.03),(.10,90,.07)); w.tube([(x,y,1.11) for y in np.linspace(-16,74,60)],.032,14); s.tube([(x,y,1.085) for y in np.linspace(-16,74,60)],.014,8)
    g.obj('balg',[M['glass']]); s.obj('bals',[M['steel']],bevel=.003); w.obj('rail',[M['bronze']],180)
    # coping stone
    mb=MB()
    for y in np.arange(-16,74,1.2): mb.box((-6.95,y+.6,-.04),(.95,1.194,.10),0)
    o=mb.obj('coping',[M['conc']],bevel=.012)
def props():
    # lamp columns: tapering curved mast + ring luminaire
    mb=MB(); C=spl([(0,0,0),(0,0,2.),(-.02,0,4.2),(.18,0,5.4),(.75,0,5.95)],30); mb.tube(C,np.interp(np.linspace(0,1,30),[0,.1,1],[.085,.06,.032]),16,0); th=np.linspace(0,2*np.pi,49); mb.tube(np.stack([1.15+.40*np.cos(th),.40*np.sin(th),np.full(49,5.93)],-1),.034,10,0,False); mb.tube(np.stack([1.15+.40*np.cos(th),.40*np.sin(th),np.full(49,5.888)],-1),.020,8,1,False); mb.lathe([(.16,0),(.16,.02),(.10,.05),(.088,.12)],24,0); mb.box((.0,-.07,1.1),(.10,.02,.25),2)
    L=mb.obj('lamp',[M['white'],M['ledw'],M['dark']],50,False)
    for y in(13.5,25.5,37.5,49.5,61.5): inst(L,(-3.45,y,0))
    # fabric banners
    g=G('banner'); p=g.obj; x,y,z=p.xyz; c=g.mix(g.rmp(z,2.75,4.45),(.62,.11,.035),(.75,.36,.05)); d=(g.vm('LENGTH',g.v(y,(z-3.75),0.))-.15).abs(); c=g.mix(g.rmp(d,.018,.022,1.,0.),c,(.8,.76,.68)); wv=g.noise(p,420.,1.); M['banner']=g.out(g.mixs(.45,g.pbr(col=c,ro=.8,n=g.bump(wv,.3,.001)),g.transl(c)))
    for i,y in enumerate((13.5,25.5,37.5,49.5,61.5)):
        u=np.linspace(0,1,10);v=np.linspace(0,1,22); U,V=np.meshgrid(u,v,indexing='ij'); mb=MB(); mb.grid(np.stack([.03*np.sin(V*5+U*4+i)*V+.0*U,-.10-U*.56,4.45-V*1.65],-1)); mb.tube([(0,-.02,4.46),(0,-.70,4.46)],.012,8,1); mb.tube([(0.02,-.06,2.80),(.02,-.68,2.80)],.009,8,1); o=mb.obj(f'ban{i}',[M['banner'],M['dark']],180); o.location=(-3.45,y,0)
    # wayfinding totem
    mb=MB(); mb.box((0,0,1.15),(.10,.62,2.3),0); mb.box((-.052,0,1.28),(.004,.54,1.75),1); mb.box((0,0,.02),(.28,.80,.04),2)
    g=G('screen'); p=g.obj; x,y,z=p.xyz; tm=g.N('ShaderNodeValue'); tm.name='time'; t=g.o(tm); ln=(((z+.005-.765)/.135).frac()<.018)*(y.abs()<.235)*(z<1.60)*(z>.80)*.35; hd=g.rmp((g.vm('LENGTH',g.v(y,z-1.93,0.))-.085).abs(),.010,.014,1.,0.); tri=((z-1.93).abs()<.04)*(y.abs()<(.045-(z-1.93)*.6).abs()*.5); c=g.mix(g.m('MAXIMUM',ln*.75,g.m('MAXIMUM',hd,tri)),(.010,.028,.045),(.75,.92,1.)); bar=((z-.60).abs()<.008)*(y.abs()<.235); c=g.mix(bar,c,(.9,.45,.15)); f=g.fres(1.5); M['screen']=g.out(g.mixs(f,g.em(c,.85),g.gloss((1,1,1),.02)))
    o=mb.obj('totem',[M['dark'],M['screen'],M['steel']],bevel=.012); o.location=(4.95,17.2,0); o.rotation_euler=(0,0,.62)
    g=G('txt'); M['txt']=g.out(g.em((.78,.93,1.),.95)); g=G('txt2'); M['txt2']=g.out(g.em((1.,.55,.16),1.)); 
    def txt(s_,y,z,sz,m='txt',al='LEFT'):
        cu=bpy.data.curves.new('t','FONT'); cu.body=s_; cu.size=sz; cu.align_x=al; cu.materials.append(M[m]); to=bpy.data.objects.new('t',cu); coll('main').objects.link(to); to.parent=o; to.location=(-.0555,y,z); to.rotation_euler=(math.pi/2,0,-math.pi/2)
    txt('HALO DISTRICT',.235,1.715,.056); txt('Level 3  Canal Promenade',.235,1.655,.030)
    for i,(a,b) in enumerate((('Skyline 4','2 min'),('Harbor Loop','5 min'),('Canal Ferry','9 min'),('Halo Gardens','650 m'),('Tether Gate','1.2 km'))): txt(a,.235,1.50-i*.135,.044); txt(b,-.235,1.50-i*.135,.044,'txt2' if i==0 else 'txt','RIGHT')
    txt('Air quality 4   21\u00b0C',.235,.70,.034)
    # bins
    mb=MB(); mb.lathe([(.20,0),(.22,.03),(.22,.80),(.21,.83),(.12,.86),(0,.86)],32,0); mb.lathe([(.2225,.62),(.2225,.72)],32,1); B=mb.obj('bin',[M['bronze'],M['dark']],45); B.location=(-3.5,18.2,0)
    # bollards / edge uplights along right
    mb=MB(); mb.lathe([(.07,0),(.07,.55),(.066,.58),(.05,.60),(0,.605)],24,0); mb.lathe([(.0705,.46),(.0705,.50)],24,1); b=mb.obj('boll',[M['dark'],M['ledw']],45,False)
    for y in np.arange(55,74,1.6): inst(b,(-3.+ (y-55)*.5,66.+.0*y,0))
    # cafe tables + chairs under the canopy
    tb=MB(); tb.lathe([(0,.735),(.36,.735),(.372,.728),(.36,.715),(0,.715)],40,0); tb.tube([(0,0,0),(0,0,.715)],.028,12,1); tb.lathe([(.24,0),(.24,.008),(.05,.025),(.03,.05)],32,1); tb.lathe([(.036,.735),(.041,.81),(.040,.81),(.033,.74),(0,.74)],20,2,(.12,.1,0)); tb.lathe([(.03,.735),(.034,.79),(.033,.79),(.028,.74),(0,.74)],20,2,(-.14,-.05,0)); T=tb.obj('table',[M['terr'],M['dark'],M['white']],40,False)
    ch=MB()
    for s in(-1,1):
        ch.tube(spl([(-.20,s*.20,0),(-.19,s*.19,.43),(-.22,s*.19,.62),(-.27,s*.18,.82)],14),.0105,8,0); ch.tube([(.20,s*.20,0),(.185,s*.185,.44)],.0105,8,0); ch.tube([(.185,s*.185,.435),(-.19,s*.19,.43)],.0105,8,0); ch.tube(spl([(.17,s*.22,.44),(.15,s*.235,.64),(-.05,s*.235,.66),(-.23,s*.20,.66)],14),.009,8,0)
    uu=np.linspace(-.195,.195,9); vv=np.linspace(-.20,.20,9); U,V=np.meshgrid(uu,vv,indexing='ij'); Z=.445-.016*(1-(U/.2)**2)*(1-(V/.2)**2); ch.grid(np.stack([U,V,Z],-1),1); ch.grid(np.stack([U,V,Z-.012],-1),1,flip=True)
    zz=np.linspace(.60,.83,6); Vv,Zz=np.meshgrid(vv*.95,zz,indexing='ij'); Xx=-.205-.28*(Zz-.6)+.03*(Vv/.2)**2-.03; ch.grid(np.stack([Xx,Vv,Zz],-1),1); ch.grid(np.stack([Xx-.01,Vv,Zz],-1),1,flip=True); Cc=ch.obj('chair',[M['dark'],M['wood']],60,False)
    r=np.random.default_rng(4)
    for i,(x,y) in enumerate([(6.2,11.2),(5.9,14.4),(6.5,17.5),(6.1,21.),(6.4,24.3),(5.8,27.6)]):
        inst(T,(x,y,0),(0,0,r.uniform(0,6)))
        for k in range(3 if i%2 else 2): a=k*2.2+r.uniform(0,1)+i; d=r.uniform(.58,.75); inst(Cc,(x+d*math.cos(a),y+d*math.sin(a),0),(0,0,a+math.pi+r.normal()*.35+(.0)))
def greenery(lod=1.):
    r=np.random.default_rng(21)
    T=[pl.tree('treeA',2,7.6,8,.80,.30,.105,13,15,nleaf=15),pl.tree('treeB',5,8.4,9,.74,.29,.10,13,15,nleaf=15),pl.tree('treeC',9,6.9,8,.84,.28,.105,12,15,'leaf2',nleaf=15)]
    spots=[(-5.45,26.2,0),(-5.4,60,2),(-5.4,66,1),(6.5,68.,1),(1.5,73,2),(-5.4,-3.2,1)]
    for i,(x,y,k) in enumerate(spots): inst(T[k],(x,y,.4),(0,0,i*2.1),r.uniform(.92,1.1))
    for i,y in enumerate((-4,8.5,15,27.5,40,52)): inst(T[i%3],(13.6,y,0),(0,0,i*1.3),.48)
    # understory
    gr=[pl.blades(f'gr{i}',i,110,.62+.12*i,.0062,.11,.95) for i in range(3)]; lv=[pl.blades(f'lv{i}',10+i,60,.42,.005,.09,.7,'grass',22) for i in range(2)]; wh=[pl.blades(f'wh{i}',15+i,50,.36,.008,.08,.8,'fern',-16) for i in range(1)]
    fe=[pl.fern(f'fe{i}',20+i,15,.72+.1*i) for i in range(3)]; bu=[pl.bush(f'bu{i}',30+i,.34,520,.062,'leaf2') for i in range(2)]
    var=[]; 
    for m in gr+lv+wh+fe+bu: o=bpy.data.objects.new(m.name,m); coll('main').objects.link(o); var.append(o)
    P,I,Sc=[],[],[]
    for ya,yb in SEG:
        n=int((yb-ya)*2.0*(24 if ya<40 else 14)); x=r.uniform(-6.32,-4.45,n); y=r.uniform(ya+.2,yb-.2,n); 
        inside=(np.abs(x+5.375)<np.sqrt(np.maximum(0,1-np.clip(np.maximum(ya+1.1-y,y-yb+1.1)/1.0,0,1)**2))*.95)
        x,y=x[inside],y[inside]; f=vn2(x*.9,y*.45,5)+r.normal(size=len(x))*.22; e=-4.45-x
        idx=np.where(f>.32,r.integers(0,3,len(x)),np.where(f>.02,r.integers(3,5,len(x)),np.where(f>-.14,5,np.where(f>-.42,r.integers(6,9,len(x)),r.integers(9,11,len(x))))))
        P.append(np.c_[x,y,np.full(len(x),.41)]); I.append(idx); Sc.append(r.uniform(.7,1.2,len(x))*np.where(e<.25,.75,1.))
    for y in np.arange(-12.4,60,3.2):
        n=16; P.append(np.c_[r.uniform(9.02,9.55,n),r.uniform(y+.55,y+2.65,n),np.full(n,.33)]); I.append(r.choice([0,6,7,8,9,10],n)); Sc.append(r.uniform(.55,.95,n))
    P=np.vstack(P); I=np.concatenate(I); Sc=np.concatenate(Sc); R=np.c_[r.normal(size=(len(P),2))*.10,r.uniform(0,6.28,len(P))]
    scatter('under',P,R,Sc,var,I); print('understory',len(P))
    # hanging plants over fascia
    hb=[]
    for i in range(3): m=pl.bush(f'hang{i}',40+i,.55,700,.085,'leaf2',hang=1.5+.5*i); o=bpy.data.objects.new(m.name,m); coll('main').objects.link(o); hb.append(o)
    for i in range(2): m=pl.bush(f'top{i}',50+i,.55,650,.085,'leaf'); o=bpy.data.objects.new(m.name,m); coll('main').objects.link(o); hb.append(o)
    y=np.arange(-15,65,.42); n=len(y); P=np.c_[np.full(n,11.0)+.25*np.sin(y*.085),y,np.full(n,9.42)]; keep=vn(y,3,.16)>-.35; I=r.integers(0,3,n); P2=np.c_[np.full(n,11.5),y,np.full(n,9.42)]; 
    A=np.vstack([P[keep],P2]); I=np.r_[I[keep],r.integers(3,5,n)]; R=np.c_[np.zeros((len(A),2)),np.where(I<3,np.pi/2,r.uniform(0,6.28,len(A)))]; scatter('hanging',A,R,r.uniform(.6,1.15,len(A)),hb,I)
    # fallen leaves on the paving
    n=2000; x=r.uniform(-4.2,9,n); y=r.uniform(-2,40,n); w=np.exp(-(x+4.3)/2.2)+.07+.5*np.exp(-np.abs(x-3.9)/.25)+.35*(vn2(x*.5,y*.5,9)>.35); k=r.random(n)<w; x,y=x[k],y[k]; n=len(x); a=r.uniform(0,6.28,n); P=np.c_[x,y,hz(x,y)*.85+.0025]; P[:,2]=np.maximum(P[:,2],-.0058)+.003
    D=np.c_[np.cos(a),np.sin(a),r.uniform(-.02,.18,n)]; D=pl.unit(D); U=pl.unit(np.c_[r.normal(size=(n,2))*.14,np.ones(n)]); s=r.uniform(.045,.085,n); V,F=pl.leaf_tris(P,D,U,s,s*.6,.10,.06); mesh('fallen',V,F,M['dry'],None,None,{'a':('FACE','FLOAT',np.tile(r.random(n),4))})
def build():
    ground(); canopy(); facade(); planters(); balustrade(); props(); greenery()
