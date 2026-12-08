from lib import *
def leaf_tris(P,D,U,L,W,fold=.25,bend=.25):
    """leaves: base P, dir D, up U, length L, width W -> 2 bent quads each (6 verts)"""
    n=len(P); R=np.cross(D,U); R/=np.linalg.norm(R,axis=1,keepdims=True)+1e-9; N=np.cross(R,D); L=L[:,None];W=W[:,None]
    a=P; m=P+D*L*.45+N*L*.05; t=P+D*L-N*L*bend
    l=m-R*W*.5+N*W*fold; r=m+R*W*.5+N*W*fold
    V=np.stack([a,r,t,l,m],1).reshape(-1,3); i=np.arange(n)[:,None]*5; F=np.concatenate([i+[0,1,4],i+[1,2,4],i+[2,3,4],i+[3,0,4]],0)
    return V,F
def unit(v): return v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def tree(name,seed,H=7.5,limbs=6,spread=.62,clear=.30,leafL=.085,n2=11,n3=12,leafmat='leaf',nleaf=13,mats=None):
    r=np.random.default_rng(seed); mb=MB(); LP,LD,LU=[],[],[]
    def grow(p,d,ln,rad,lev,up,wander,nstep):
        pts=[p.copy()];ds=[d.copy()]
        st=ln/nstep
        for k in range(nstep):
            d=unit(d+r.normal(size=3)*wander+np.array([0,0,up])*st); p=p+d*st; pts.append(p.copy()); ds.append(d.copy())
        pts=np.array(pts); t=np.linspace(0,1,len(pts)); rr=rad*(1-t*.82) ; mb.tube(pts,rr,(10,8,6,4)[lev],cap=False); return pts,np.array(ds),rr
    def perp(d,a):
        u=unit(np.cross(d,[.3,.2,1.])); v=np.cross(d,u); return u*math.cos(a)+v*math.sin(a)
    tp=H*clear; nst=1+(seed%2)
    base=[]
    for s in range(nst):
        a0=r.uniform(0,6.28); lean=.16*s+.04; d=unit(np.array([math.cos(a0)*lean,math.sin(a0)*lean,1.])); p0=np.array([math.cos(a0)*.12*s,math.sin(a0)*.12*s,-.1])
        pts,ds,rr=grow(p0,d,tp,.105*H/7.5*(1-.25*s),0,.15,.035,9)
        # root flare
        base.append((pts[-1],ds[-1],rr[-1]+.05*H/7.5))
        for q in range(2): pass
    for p,d,rd in base:
        for i in range(limbs//nst+1):
            az=i*2.399+r.uniform(-.4,.4); tilt=spread*r.uniform(.35,1.25) if i else .12; dd=unit(d*math.cos(tilt)+perp(d,az)*math.sin(tilt)); ln=(H-tp)*r.uniform(.72,1.0)*(1-.22*tilt)
            P1,D1,R1=grow(p-d*r.uniform(0,.35)*(i>0),dd,ln,rd*.62,1,.10,.085,10)
            for j in range(n2):
                t=.16+.84*(j+r.uniform(0,.9))/n2; k=min(int(t*(len(P1)-1)),len(P1)-2); f=t*(len(P1)-1)-k; p2=P1[k]*(1-f)+P1[k+1]*f; d2=unit(D1[k]*.75+perp(D1[k],j*2.399+i)*r.uniform(.7,1.05)); l2=ln*r.uniform(.26,.46)*(1.18-.65*t)
                P2,D2,R2=grow(p2,d2,l2,max(R1[k]*.5,.008),2,-.06,.13,6)
                for q in range(n3):
                    t3=.18+.82*(q+r.random())/n3; k3=min(int(t3*(len(P2)-1)),len(P2)-2); p3=P2[k3]+(P2[k3+1]-P2[k3])*(t3*(len(P2)-1)-k3); d3=unit(D2[k3]*.8+perp(D2[k3],q*2.399+j)*.85); l3=r.uniform(.22,.48)*H/7.5
                    P3,D3,R3=grow(p3,d3,l3,.0042,3,-.35,.16,3)
                    m=nleaf; tt=np.linspace(.15,1,m); ki=np.minimum((tt*3).astype(int),2); pl=P3[ki]+(P3[ki+1]-P3[ki])*(tt*3-ki)[:,None]; az=np.arange(m)*np.pi+r.uniform(-.5,.5,m); sd=unit(np.cross(D3[ki],[0,0,1.])+1e-3); dl=unit(D3[ki]*.55+sd*np.cos(az)[:,None]+r.normal(size=(m,3))*.28+np.array([0,0,-.18])); LP.append(pl);LD.append(dl);LU.append(unit(np.array([0,0,1.])+r.normal(size=(m,3))*.42))
    LP,LD,LU=map(np.vstack,(LP,LD,LU)); n=len(LP); sz=r.uniform(.65,1.2,n)*leafL
    V,F=leaf_tris(LP,LD,LU,sz,sz*.55); tv=r.beta(2,2.5,n)
    bv=np.vstack(mb.V);bf=np.vstack(mb.F)
    me=mesh(name,np.vstack([bv,V]),[bf,F+len(bv)],mats or [M['bark'],M[leafmat]],np.r_[np.zeros(len(bf)),np.ones(len(F))],None,{'a':('FACE','FLOAT',np.r_[np.zeros(len(bf)),np.tile(tv,4)])},None,False)
    me.polygons.foreach_set('use_smooth',np.r_[np.ones(len(bf),bool),np.zeros(len(F),bool)]); print(name,'leaves',n,'br',len(bf)); return me
from mats import M
def bush(name,seed,R=.6,n=420,L=.11,mat='leaff',flat=.75,hang=0.):
    r=np.random.default_rng(seed); d=unit(r.normal(size=(n,3))); d[:,2]=np.abs(d[:,2])*flat if not hang else d[:,2]; rad=R*(.55+.45*r.random(n))*(1+.35*np.sin(d[:,0]*5+seed)*np.sin(d[:,1]*4)); P=d*rad[:,None]
    if hang: P[:,2]=-np.abs(r.random(n))**1.2*hang*(.4+.6*np.abs(np.sin(P[:,0]*4+seed))); P[:,0]*=1.6; P[:,1]*=.35
    D=unit(d*.6+r.normal(size=(n,3))*.5+np.array([0,0,.15 if not hang else -.6])); U=unit(d+np.array([0,0,.8])+r.normal(size=(n,3))*.3); s=L*r.uniform(.6,1.3,n); V,F=leaf_tris(P-D*s[:,None]*.5,D,U,s,s*.6)
    return mesh(name,V,F,M[mat],None,None,{'a':('FACE','FLOAT',np.tile(r.beta(2,2.5,n),4))},None,False)
def blades(name,seed,n=90,h=.7,w=.007,R=.10,arch=.8,mat='grass',spike=0,seg=6):
    r=np.random.default_rng(seed); Vs,Fs,A=[],[],[]; t=np.linspace(0,1,seg+1); k=0
    for i in range(n):
        a=r.uniform(0,6.28); rr=R*math.sqrt(r.random()); hh=h*r.uniform(.55,1.1); o=np.array([rr*math.cos(a),rr*math.sin(a),0]); a+=r.normal()*.7; d=np.array([math.cos(a),math.sin(a),0]); ar=arch*r.uniform(.3,1.2)
        out=hh*ar*t**2*.75; z=hh*(t-.42*ar*t**2.6); c=o+d*out[:,None]; c[:,2]=z; sd=np.array([-d[1],d[0],0]); ww=w*r.uniform(.6,1.3)*(1-t**2*.97)[:,None]*.5
        Vs.append(np.stack([c-sd*ww,c+sd*ww],1).reshape(-1,3)); b=np.arange(seg)*2+k; Fs.append(np.stack([b,b+1,b+3,b+2],-1)); k+=2*(seg+1); A.append(np.full(seg,r.random()))
    mi=[np.zeros(sum(map(len,Fs)))]; mats=[M[mat]]
    if spike:
        mats.append(M['petal'] if spike>0 else M['petalw'])
        P,D,U=[],[],[]
        for i in range(abs(spike)):
            a=r.uniform(0,6.28); hh=h*r.uniform(1.0,1.45); ln=r.uniform(.12,.45)*h; o=np.array([math.cos(a),math.sin(a),0]); tt=np.linspace(0,1,26); c=o*(R*.6+ln*tt**1.5)[:,None]; c[:,2]=hh*tt; sd=np.array([-o[1],o[0],0])*.0022
            Vs.append(np.stack([c[::5]-sd,c[::5]+sd],1).reshape(-1,3)); m=len(c[::5])-1; b=np.arange(m)*2+k; Fs.append(np.stack([b,b+1,b+3,b+2],-1)); k+=2*(m+1); A.append(np.full(m,.3)); mi.append(np.zeros(m))
            q=c[15:]; q=np.repeat(q,6,0); ang=r.uniform(0,6.28,len(q)); P.append(q+r.normal(size=q.shape)*.003); D.append(unit(np.stack([np.cos(ang),np.sin(ang),r.uniform(.1,.7,len(q))],-1))); U.append(unit(np.array([0,0,1.])+r.normal(size=q.shape)*.5))
        P,D,U=map(np.vstack,(P,D,U)); s=r.uniform(.010,.019,len(P)); V,F=leaf_tris(P,D,U,s,s*.8); Vs.append(V); Ftri=F+k; A2=np.tile(r.random(len(P)),4)
        return mesh(name,np.vstack(Vs),[np.vstack(Fs),Ftri],mats,np.r_[np.concatenate(mi),np.ones(len(Ftri))],None,{'a':('FACE','FLOAT',np.r_[np.concatenate(A),A2])},None,False)
    return mesh(name,np.vstack(Vs),np.vstack(Fs),mats,None,None,{'a':('FACE','FLOAT',np.concatenate(A))},None,False)
def fern(name,seed,n=14,L=.75,mat='fern'):
    r=np.random.default_rng(seed); P,D,U,S_=[],[],[],[]
    for i in range(n):
        a=i*2.399+r.uniform(-.3,.3); d=np.array([math.cos(a),math.sin(a),0]); ln=L*r.uniform(.7,1.1); t=np.linspace(.08,1,30); el=r.uniform(.7,1.2); c=d*(ln*t*.85)[:,None]; c[:,2]=ln*(el*t-.95*t**2.1); tg=unit(np.gradient(c,axis=0)); sd=np.array([-d[1],d[0],0])
        for s in(-1,1): P.append(c); D.append(unit(sd*s+tg*.35+np.array([0,0,-.15]))); U.append(unit(np.cross(tg,sd)*-1+r.normal(size=c.shape)*.06)); S_.append(ln*.26*np.sin(np.clip(t*1.02+.10,0,1)**.8*np.pi)**.8+.004)
    P,D,U=map(np.vstack,(P,D,U)); s=np.concatenate(S_); U=np.where(U[:,2:]<0,-U,U); V,F=leaf_tris(P,D,U,s,np.minimum(s*.22,.026),.1,.18)
    return mesh(name,V,F,M[mat],None,None,{'a':('FACE','FLOAT',np.tile(r.random(len(P)),4))},None,False)
