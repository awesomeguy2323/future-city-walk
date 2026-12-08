from lib import *
from mats import M
from skimage.measure import marching_cubes
# ---------------- people: smooth-union SDF bodies + linear-blend skinning ----------------
def cap(p,a,b,ra,rb):
    a,b=np.array(a,float),np.array(b,float); ba=b-a; t=np.clip(((p-a)@ba)/(ba@ba),0,1); return np.linalg.norm(p-a-t[...,None]*ba,axis=-1)-(ra+(rb-ra)*t)
def ell(p,c,r): r=np.array(r); q=(p-np.array(c))/r; k=np.linalg.norm(q,axis=-1); return (k-1)*r.min()
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
BONES=['pel','spine','head','uaL','faL','uaR','faR','thL','shL','ftL','thR','shR','ftR']
PIV={'pel':(0,0,.95),'spine':(0,0,1.0),'head':(0,0,1.5),'uaL':(-.185,0,1.42),'faL':(-.235,-.01,1.13),'uaR':(.185,0,1.42),'faR':(.235,-.01,1.13),'thL':(-.09,0,.92),'shL':(-.095,.005,.50),'ftL':(-.095,-.01,.09),'thR':(.09,0,.92),'shR':(.095,.005,.50),'ftR':(.095,-.01,.09)}
PAR={'pel':None,'spine':'pel','head':'spine','uaL':'spine','faL':'uaL','uaR':'spine','faR':'uaR','thL':'pel','shL':'thL','ftL':'shL','thR':'pel','shR':'thR','ftR':'shR'}
def human(name,kind,cols,h=.012):
    xs,ys,zs=np.arange(-.46,.46,h),np.arange(-.30,.34,h),np.arange(-.03,1.80,h); p=np.stack(np.meshgrid(xs,ys,zs,indexing='ij'),-1); f=kind=='w'
    sh=.165 if f else .192; parts=[]   # (bone, material, sdf)
    sk,ha,to,bo,so=0,1,2,3,4
    parts.append(('head',sk,smin(ell(p,(0,.012,1.605),(.072,.092,.112)),cap(p,(0,-.01,1.42),(0,.0,1.54),.052,.048),.03)))
    hair=ell(p,(0,-.012,1.632),(.083,.102,.108)); hair=np.maximum(hair,-(p[...,1]-(.052+ (p[...,2]-1.60)*-.55))) if 0 else np.where(p[...,1]-.045-(p[...,2]-1.63)*.55>0,hair+.05,hair)
    if kind=='w': hair=smin(hair,ell(p,(0,-.062,1.535),(.072,.048,.105)),.03)
    parts.append(('head',ha,hair))
    tor=smin(ell(p,(0,0,1.31),(sh*.93,.112,.19)),cap(p,(-sh*.80,-.01,1.415),(sh*.80,-.01,1.415),.062,.062),.07); tor=smin(tor,ell(p,(0,.0,1.10),(.132 if f else .155,.100,.18)),.06); parts.append(('spine',to,tor-.006))
    pel=smin(ell(p,(0,-.012,.95),(.168 if f else .162,.118,.13)),cap(p,(-.085,0,.9),(.085,0,.9),.07,.07),.05)
    parts.append(('pel',bo,pel-.004))
    for s,L in((-1,'L'),(1,'R')):
        a=(s*(sh-.006),-.005,1.412); e=(s*(sh+.052),-.015,1.13); w=(s*(sh+.066),.03,.885)
        parts.append(('ua'+L,to,cap(p,a,e,.058,.046))); parts.append(('fa'+L,to,cap(p,e,w,.046,.034))); parts.append(('fa'+L,sk,ell(p,(w[0],w[1]+.012,w[2]-.065),(.022,.036,.075))))
        k=(s*.095,.005,.50); an=(s*.095,-.012,.10)
        parts.append(('th'+L,bo,cap(p,(s*.088,0,.90),k,.088,.064))); parts.append(('sh'+L,bo,smin(cap(p,k,an,.062,.050),ell(p,(s*.095,-.025,.38),(.055,.058,.13)),.03)))
        parts.append(('ft'+L,so,smin(cap(p,(s*.097,-.035,.045),(s*.104,.135,.030),.046,.036),cap(p,(s*.095,-.015,.12),(s*.097,-.03,.05),.042,.045),.03)))
    if kind in('w','coat'):      # flared coat / dress to the knee
        z=p[...,2]; t=np.clip((1.12-z)/.62,0,1); ang=np.arctan2(p[...,1],p[...,0]); rx=.140+.095*t+.012*t*np.sin(ang*7+1)+.008*t*np.sin(ang*11); ry=.105+.085*t; q=np.sqrt((p[...,0]/rx)**2+(p[...,1]/ry)**2); d=(q-1)*.11; d=np.maximum(d,np.maximum(z-1.15,.50-z)); parts.append(('pel',to,d))
    if kind=='bag': parts.append(('spine',5,np.linalg.norm(np.maximum(np.abs(p-np.array([0,-.165,1.25]))-np.array([.10,.045,.165]),0),axis=-1)-.045))
    D=np.stack([q for _,_,q in parts],-1); d=D[...,0]
    for i in range(1,D.shape[-1]): d=smin(d,D[...,i],.028 if parts[i][1]!=ha else .006)
    V,F,_,_=marching_cubes(d,0.,spacing=(h,)*3); V+=np.array([xs[0],ys[0],zs[0]]); F=F[:,::-1]
    from scipy.ndimage import map_coordinates
    ix=((V-np.array([xs[0],ys[0],zs[0]]))/h).T; Dv=np.stack([map_coordinates(D[...,i],ix,order=1) for i in range(len(parts))],-1)
    W=np.zeros((len(V),len(BONES)))
    for i,(b,_,_) in enumerate(parts): k=BONES.index(b); W[:,k]=np.maximum(W[:,k],np.exp(-np.maximum(Dv[:,i],0)/.013))
    if kind in('w','coat'):   # skirt follows both thighs
        i=len(parts)-1 if kind=='w' or kind=='coat' else 0; m=(Dv[:,i]<.012)&(V[:,2]<1.0); g=sm(1.-V[:,2],0,.5)*.62; side=sm(V[:,0],-.12,.12); W[m]=0; W[m,0]=1-g[m]; W[m,BONES.index('thR')]=g[m]*side[m]; W[m,BONES.index('thL')]=g[m]*(1-side[m])
    W/=W.sum(1,keepdims=True); fc=Dv[F].mean(1); mi=np.array([parts[i][1] for i in fc.argmin(1)])
    mats=[]
    for j,c in enumerate(cols):
        g=G(f'{name}{j}'); p_=g.obj; n=g.bump(g.noise(g.vm('MULTIPLY',p_,(1.,1.,.6)),13.,3.,.6,.6),.55 if j>1 else .05,.03); mats.append(g.out(g.pbr(col=c,ro=.5 if j in(0,) else .42 if j in(1,4) else .82,sss=0.,n=n,sheen=.25 if j in(2,3) else 0.)))
    o=mesh(name,V,F,mats,mi,None,None,180); o['dummy']=1; return dict(o=o,V=V,W=W)
def rotx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def roty(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rotz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def pose(H,ph,walk=1.,arm=1.,elb=.35,head=0.,lean=.04):
    """gait: ph in radians (2pi = one stride); facing +Y. positive rotx swings limb backward-> forward sign handled"""
    s=lambda x:math.sin(x); hipA=lambda q:(.42*s(q)+.06)*walk; knee=lambda q:(.10+.95*max(0,s(q+1.15))**2.0*(.5+.5*math.cos(q*1.-.2)) +.10*max(0,s(q-1.2)))*walk
    L,R_=ph,ph+math.pi; ang={'pel':rotz(.10*s(ph)*walk)@roty(.04*s(ph)*walk),'spine':rotx(-lean)@rotz(-.17*s(ph)*walk),'head':rotz(.07*s(ph)*walk+head),
     'thL':rotx(hipA(L)),'shL':rotx(-knee(L)),'ftL':rotx(.22*s(L+.5)*walk),'thR':rotx(hipA(R_)),'shR':rotx(-knee(R_)),'ftR':rotx(.22*s(R_+.5)*walk),
     'uaL':rotx(-.36*s(L)*walk*arm)@roty(.06),'faL':rotx(elb+.14*s(R_)*walk),'uaR':rotx(-.36*s(R_)*walk*arm)@roty(-.06),'faR':rotx(elb+.14*s(L)*walk)}
    Tm={}
    for b in BONES:
        p=np.array(PIV[b]); A=np.eye(4); A[:3,:3]=ang[b]; A[:3,3]=p-ang[b]@p; Tm[b]=A if PAR[b] is None else Tm[PAR[b]]@A
    Vh=np.c_[H['V'],np.ones(len(H['V']))]; out=np.zeros((len(Vh),3))
    for i,b in enumerate(BONES):
        w=H['W'][:,i]; m=w>1e-3; out[m]+=w[m,None]*(Vh[m]@Tm[b][:3].T)
    out[:,2]-=out[:,2].min(); return out
PEOPLE=[]
def build():
    C=dict(skin=(.42,.26,.18),skin2=(.22,.12,.075),skin3=(.55,.37,.28)); hb,hd,hl=(.018,.012,.010),(.05,.03,.018),(.20,.13,.06)
    spec=[('w',[C['skin3'],hd,(.46,.30,.17),(.03,.03,.035),(.02,.02,.02),(.1,.1,.1)]),('m',[C['skin'],hb,(.045,.06,.085),(.05,.05,.055),(.30,.28,.26),(.1,.1,.1)]),('coat',[C['skin2'],hb,(.028,.030,.034),(.02,.02,.022),(.03,.02,.015),(.1,.1,.1)]),('bag',[C['skin'],hd,(.36,.34,.31),(.09,.10,.13),(.5,.5,.5),(.28,.07,.04)]),('w',[C['skin'],hb,(.40,.07,.06),(.02,.02,.02),(.35,.28,.2),(.1,.1,.1)]),('m',[C['skin3'],hl,(.52,.50,.46),(.20,.17,.13),(.06,.04,.03),(.1,.1,.1)]),('coat',[C['skin3'],hl,(.20,.22,.20),(.08,.08,.09),(.04,.03,.02),(.1,.1,.1)])]
    P=[human(f'hum{i}',k,c) for i,(k,c) in enumerate(spec)]
    # (model, start (x,y) at t=0, velocity y (+ = away), x drift, scale, phase, mode)
    W=[(0,(.95,15.2),1.34,.0,.97,0.3),(1,(1.62,15.5),1.34,.0,1.04,2.1),(3,(-1.9,20.),1.42,.0,1.02,1.),(2,(4.6,56),-1.0,-.02,1.03,.5),(4,(-.6,62.),-1.05,.03,.96,3.),(5,(3.2,66),-1.0,-.02,1.02,1.4),(6,(.4,48),1.3,0,1.,2.),(1,(5.0,36),1.35,0,1.,4.),(0,(-2.4,70),-1.1,0.,.98,.7),(3,(5.1,72),-1.1,0,1.,.2),(6,(-2.9,30),1.36,0,.98,3.3)]
    st=[(5,(-6.30,35.6),1.35,1.02),(4,(-6.28,36.3),1.75,.95)]
    for i,(m,xy,v,dx,sc,ph) in enumerate(W):
        H=P[m]; me=H['o'].data.copy(); o=bpy.data.objects.new(f'walk{i}',me); coll('main').objects.link(o); o.scale=(sc,)*3; o.rotation_euler=(0,0,math.atan2(-dx,v) if v>0 else math.pi+math.atan2(dx,-v)); PEOPLE.append(dict(o=o,H=H,xy=xy,v=v,dx=dx,ph=ph,sc=sc,walk=1.))
    for i,(m,xy,rz,sc) in enumerate(st):
        H=P[m]; me=H['o'].data.copy(); o=bpy.data.objects.new(f'stand{i}',me); coll('main').objects.link(o); o.scale=(sc,)*3; o.rotation_euler=(0,0,rz); PEOPLE.append(dict(o=o,H=H,xy=xy,v=0,dx=0,ph=.4*i,sc=sc,walk=0.))
    for H in P: bpy.data.objects.remove(H['o'])
    robot(); birds(); update(0.)
def robot():
    mb=MB(); n=40; th=np.arange(n)/n*TAU; c,s=np.cos(th),np.sin(th); X=np.sign(c)*np.abs(c)**.45*.27; Y=np.sign(s)*np.abs(s)**.45*.36
    prof=[(.80,.20),(.92,.205),(.985,.225),(1.,.26),(1.0,.505),(.998,.508),(.986,.510),(.986,.518),(.998,.520),(1.,.523),(.995,.62),(.96,.675),(.88,.71),(.7,.728),(.4,.737),(0.01,.74)]
    P=np.array([np.c_[X*a*(1-.10*max(0,z-.3)),Y*a*(1-.10*max(0,z-.3))-.05*max(0,z-.35),np.full(n,z)] for a,z in prof]); mb.grid(P,0,cv=True,flip=True)
    # visor (front = +Y): offset patch of the shell
    k=[(a,z) for a,z in prof]; zz=np.linspace(.545,.665,9); aa=np.interp(zz,[q[1] for q in prof],[q[0] for q in prof]); ti=np.linspace(math.radians(38),math.radians(142),21); cc,ss=np.cos(ti),np.sin(ti); Q=np.array([np.c_[np.sign(cc)*np.abs(cc)**.45*.27*a*(1-.10*(z-.3))*1.006,np.abs(ss)**.45*.36*a*(1-.10*(z-.3))*1.012-.05*(z-.35),np.full(21,z)] for a,z in zip(aa,zz)]); mb.grid(Q,1,flip=True)
    for sx in(-.085,.085): t=np.arange(25)/24*TAU; mb.tube(np.stack([sx+.020*np.cos(t),np.full(25,.345),.605+.030*np.sin(t)],-1),.006,8,2,False)
    mb.box((0,0,.185),(.40,.60,.07),3)
    for yy in(-.23,0.,.23):
        for sx in(-1,1):
            t=np.arange(33)/32*TAU; pr=[(.0,-.035),(.055,-.035),(.07,-.030),(.108,-.040),(.118,-.028),(.118,.028),(.108,.040),(.07,.030),(.055,.035),(0,.035)]; R=np.array([[ (sx*(.245+x),yy+r_*math.cos(a),.118+r_*math.sin(a)) for a in t[:-1]] for r_,x in pr]); mb.grid(R[2:8],4,cv=True); mb.grid(R[:3],3,cv=True); mb.grid(R[7:],3,cv=True)
    th2=np.linspace(0,TAU,60); mb.tube(np.c_[np.sign(np.cos(th2))*np.abs(np.cos(th2))**.45*.272,np.sign(np.sin(th2))*np.abs(np.sin(th2))**.45*.362,np.full(60,.262)],.0065,6,2,False)
    mb.tube([(-.19,-.27,.70),(-.20,-.29,1.12)],.006,6,3); mb.add([[-.20,-.29,1.12],[-.20,-.29,1.0],[-.205,-.44,1.03],[-.205,-.43,1.115]],[[0,1,2,3]],5); mb.lathe([(.05,.73),(.05,.765),(.04,.78),(0,.782)],24,1,(.0,-.05,0))
    o=mb.obj('robot',[M['paintw'],M['tint'],M['ledc'],M['dark'],M['rubber'],M['fabA']],45)
def birds():
    for i in range(22):
        mb=MB(); s=np.linspace(0,1,9); mb.tube(np.c_[0*s,(.5-s)*.42,0*s],.045*np.sin(np.pi*np.clip(s*.92+.06,0,1))**.7+.003,8,0)
        for sx in(-1,1): mb.add([[0,.07,0],[0,-.08,0],[sx*.22,-.07,.0],[sx*.24,.09,.0]],[[0,1,2,3]]); mb.add([[sx*.24,.09,0],[sx*.22,-.07,0],[sx*.50,-.10,0],[sx*.47,.0,0]],[[0,1,2,3]])
        mb.add([[-.03,-.18,0],[.03,-.18,0],[.07,-.30,0],[-.07,-.30,0]],[[0,1,2,3]])
        g=M.get('bird')
        if not g: gg=G('bird'); g=M['bird']=gg.out(gg.pbr(col=(.40,.40,.41),ro=.7))
        o=mb.obj(f'bird{i:02d}',[g])
RB=np.random.default_rng(17); BP=[(RB.normal()*4.2,RB.normal()*5.,RB.normal()*1.7,RB.uniform(0,6.28),RB.uniform(7.,9.)) for _ in range(22)]
TAU=2*math.pi
_bv={}
def update(t,rb=True):
    for p in PEOPLE:
        o=p['o']; y=p['xy'][1]+p['v']*t; x=p['xy'][0]+p['dx']*t; o.location=(x,y,-.002); st=1.42*p['sc']; ph=p['ph']+abs(p['v'])*t/st*TAU
        V=pose(p['H'],ph,p['walk'],1.,.30,.25*math.sin(t*.4+p['ph']*3)) if p['walk'] else pose(p['H'],p['ph'],.0,0.,.75,.3*math.sin(t*.5+p['ph']),.12 if x<-5 else .03)
        V[:,0]+=.02*math.sin(ph)*p['walk']; o.data.vertices.foreach_set('co',V.astype(np.float32).ravel()); o.data.update()
    r=bpy.data.objects['robot']
    if rb: r.location=(2.95+.05*math.sin(t*.7),17.5-1.25*(t-10.4),.0); r.rotation_euler=(0,0,math.pi+.04*math.cos(t*.7))
    # flock crosses the vista late in the shot
    c=np.array([-34.+7.2*(t-12.),62.-2.*(t-12.),13.+1.0*(t-12)])
    for i,(a,b,h,ph,fq) in enumerate(BP):
        o=bpy.data.objects[f'bird{i:02d}']; o.location=c+np.array([a+.4*math.sin(t*1.1+ph),b,h+.35*math.sin(t*1.7+ph*2)]); o.rotation_euler=(.12*math.sin(t+ph),.15*math.sin(t*.8+ph),-1.45+.12*math.sin(t*.6+ph))
        me=o.data
        if o.name not in _bv: v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); _bv[o.name]=v.reshape(-1,3).copy()
        v=_bv[o.name].copy(); x=np.abs(v[:,0]); fl=.75*math.sin(t*fq*2.6+ph); w=x>.10; k=sm(x,.0,.24); v[:,2]+=(np.minimum(x,.24)*math.sin(fl)+np.maximum(x-.24,0)*math.sin(fl*1.5-.25))*(w); me.vertices.foreach_set('co',v.ravel()); me.update()
