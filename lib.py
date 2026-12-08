import bpy,math,numpy as np,os
from mathutils import Vector,Matrix
AZ,EL=math.radians(-40.),math.radians(16.)
SUN=np.array([math.sin(AZ)*math.cos(EL),math.cos(AZ)*math.cos(EL),math.sin(EL)]); CAM0=(0,9,1.7)
# ---------- shader DSL ----------
class S:
    def __init__(s,g,k): s.g,s.k=g,k
    def _m(s,op,o=None,r=False,o2=None):
        if s.k.type in('VECTOR','RGBA') : return s.g.vm(op,o,s) if r else s.g.vm(op,s,o)
        a=[s] if o is None else ([o,s] if r else [s,o])
        if o2 is not None: a.append(o2)
        return s.g.m(op,*a)
    def __add__(s,o): return s._m('ADD',o)
    def __radd__(s,o): return s._m('ADD',o,True)
    def __sub__(s,o): return s._m('SUBTRACT',o)
    def __rsub__(s,o): return s._m('SUBTRACT',o,True)
    def __mul__(s,o): return s._m('MULTIPLY',o)
    def __rmul__(s,o): return s._m('MULTIPLY',o,True)
    def __truediv__(s,o): return s._m('DIVIDE',o)
    def __pow__(s,o): return s.g.m('POWER',s,o)
    def __lt__(s,o): return s.g.m('LESS_THAN',s,o)
    def __gt__(s,o): return s.g.m('GREATER_THAN',s,o)
    def frac(s): return s.g.m('FRACT',s)
    def floor(s): return s.g.m('FLOOR',s)
    def abs(s): return s.g.m('ABSOLUTE',s)
    def clip(s): 
        r=s.g.m('ADD',s,0.); r.k.node.use_clamp=True; return r
    @property
    def xyz(s):
        n=s.g.N('ShaderNodeSeparateXYZ',{0:s}); return [S(s.g,o) for o in n.outputs]
class G:
    def __init__(s,name,world=None):
        if world: s.t=world.node_tree
        else: s.mat=bpy.data.materials.new(name); s.t=s.mat.node_tree
        s.t.nodes.clear(); s._c={}
    def N(s,ty,inp={},**pr):
        n=s.t.nodes.new(ty)
        for k,v in pr.items(): setattr(n,k,v)
        for k,v in inp.items():
            if v is None: continue
            i=n.inputs[k]
            if isinstance(v,S): s.t.links.new(v.k,i)
            else:
                if i.type=='RGBA' and not hasattr(v,'__len__'): v=(v,v,v,1)
                elif i.type=='RGBA' and len(v)==3: v=(*v,1)
                elif i.type=='VECTOR' and not hasattr(v,'__len__'): v=(v,)*3
                i.default_value=v
        return n
    def o(s,n,k=0): return S(s,n.outputs[k])
    def m(s,op,*a): return s.o(s.N('ShaderNodeMath',dict(enumerate(a)),operation=op))
    def vm(s,op,a,b=None):
        if op=='MULTIPLY' and (not hasattr(b,'__len__')) and (not isinstance(b,S) or b.k.type=='VALUE'): return s.o(s.N('ShaderNodeVectorMath',{0:a,3:b},operation='SCALE')) if isinstance(a,S) and a.k.type!='VALUE' else s.o(s.N('ShaderNodeVectorMath',{0:b,3:a},operation='SCALE'))
        return s.o(s.N('ShaderNodeVectorMath',{0:a,1:b},operation=op),1 if op in('DOT_PRODUCT','LENGTH','DISTANCE') else 0)
    def c(s,k,f):
        if k not in s._c: s._c[k]=f()
        return s._c[k]
    @property
    def obj(s): return s.c('obj',lambda:s.o(s.N('ShaderNodeTexCoord'),3))
    @property
    def gen(s): return s.c('gen',lambda:s.o(s.N('ShaderNodeTexCoord'),0))
    @property
    def uv(s): return s.c('uv',lambda:s.o(s.N('ShaderNodeTexCoord'),2))
    @property
    def P(s): return s.o(s.c('geo',lambda:s.N('ShaderNodeNewGeometry')),0)
    def geo(s,k): return s.o(s.c('geo',lambda:s.N('ShaderNodeNewGeometry')),k)
    @property
    def oid(s): return s.c('oi',lambda:s.o(s.N('ShaderNodeObjectInfo'),'Random'))
    def at(s,name,k=2): return s.o(s.N('ShaderNodeAttribute',attribute_name=name),k)
    def v(s,x,y,z=0.): return s.o(s.N('ShaderNodeCombineXYZ',{0:x,1:y,2:z}))
    def noise(s,p,sc,det=3.,ro=.5,dist=0.,col=False): return s.o(s.N('ShaderNodeTexNoise',{'Vector':p,'Scale':sc,'Detail':det,'Roughness':ro,'Distortion':dist}),1 if col else 0)
    def vor(s,p,sc,feat='F1',k=0,rnd=1.): return s.o(s.N('ShaderNodeTexVoronoi',{'Vector':p,'Scale':sc,'Randomness':rnd},feature=feat),k)
    def wn(s,p,k=0): return s.o(s.N('ShaderNodeTexWhiteNoise',{0:p},noise_dimensions='3D'),k)
    def rmp(s,x,a,b,c=0.,d=1.,ty='SMOOTHSTEP'): return s.o(s.N('ShaderNodeMapRange',{0:x,1:a,2:b,3:c,4:d},interpolation_type=ty))
    def mix(s,f,a,b): return s.o(s.N('ShaderNodeMix',{0:f,6:a,7:b},data_type='RGBA'),2)
    def mul(s,a,b,f=1.): return s.o(s.N('ShaderNodeMix',{0:f,6:a,7:b},data_type='RGBA',blend_type='MULTIPLY'),2)
    def hsv(s,c,h=.5,sa=1.,v=1.): return s.o(s.N('ShaderNodeHueSaturation',{0:h,1:sa,2:v,4:c}))
    def grey(s,x): return s.o(s.N('ShaderNodeCombineColor',{0:x,1:x,2:x}))
    def bump(s,h,st=1.,d=.01,n=None): return s.o(s.N('ShaderNodeBump',{'Strength':st,'Distance':d,'Height':h,'Normal':n}))
    def pbr(s,**k):
        mp=dict(col='Base Color',ro='Roughness',me='Metallic',n='Normal',ior='IOR',sp='Specular IOR Level',tr='Transmission Weight',coat='Coat Weight',coatr='Coat Roughness',em='Emission Color',es='Emission Strength',alpha='Alpha',sss='Subsurface Weight',ssr='Subsurface Radius',sscale='Subsurface Scale',sheen='Sheen Weight',thin='Thin Wall',coatn='Coat Normal',aniso='Anisotropic')
        return s.o(s.N('ShaderNodeBsdfPrincipled',{mp[a]:b for a,b in k.items()}))
    def mixs(s,f,a,b): return s.o(s.N('ShaderNodeMixShader',{0:f,1:a,2:b}))
    def adds(s,a,b): return s.o(s.N('ShaderNodeAddShader',{0:a,1:b}))
    def em(s,c,st=1.): return s.o(s.N('ShaderNodeEmission',{0:c,1:st}))
    def transp(s,c=(1,1,1)): return s.o(s.N('ShaderNodeBsdfTransparent',{0:c}))
    def gloss(s,c,r,n=None): return s.o(s.N('ShaderNodeBsdfAnisotropic',{'Color':c,'Roughness':r,'Normal':n}))
    def transl(s,c,n=None): return s.o(s.N('ShaderNodeBsdfTranslucent',{0:c,1:n}))
    def diff(s,c,n=None): return s.o(s.N('ShaderNodeBsdfDiffuse',{0:c,2:n}))
    def fres(s,ior=1.5,n=None): return s.o(s.N('ShaderNodeFresnel',{0:ior,1:n}))
    def lp(s,k=0): return s.o(s.c('lp',lambda:s.N('ShaderNodeLightPath')),k)
    def haze(s,sh,D=3400.,Hs=240.):
        """analytic aerial perspective: exact, noise-free, also right in reflections"""
        d=s.o(s.N('ShaderNodeCameraData'),2); p=s.P; v=s.vm('SUBTRACT',p,CAM0); x,y,z=v.xyz; h=s.m('MAXIMUM',z,2.)/Hs
        k=(1.-s.m('EXPONENT',h*-1.))/h
        tau=d*k/D; f=1.-s.m('EXPONENT',tau*-1.)
        cs=s.vm('DOT_PRODUCT',s.vm('NORMALIZE',v),tuple(SUN)); cs=s.m('MAXIMUM',cs,0.)
        az=s.m('ARCTAN2',x,y)/(2*math.pi)+.5
        t=s.N('ShaderNodeTexImage',{0:s.v(az,.5)},extension='REPEAT',interpolation='Linear'); t.image=IM['hor']
        col=s.vm('MULTIPLY',s.o(t),s.v(.80,.75,.70)); glow=cs**8.*.60+cs**50.*.7
        col=s.vm('ADD',col,s.vm('MULTIPLY',s.v(1.,.68,.33),glow))
        return s.mixs(f,sh,s.em(col,.62))
    def out(s,sh,haze=False,disp=None,nolight=True):
        if haze: sh=s.haze(sh)
        s.N('ShaderNodeOutputMaterial',{0:sh,2:disp})
        if nolight: s.mat.cycles.emission_sampling='NONE'
        return s.mat
IM={}
# ---------- meshes ----------
def coll(n):
    c=bpy.data.collections.get(n)
    if not c: c=bpy.data.collections.new(n); bpy.context.scene.collection.children.link(c)
    return c
def mesh(name,V,F,mats,mi=None,uv=None,attrs=None,smooth=None,link=True,loc=None):
    """F: (n,3|4) int array, or list of arrays; attrs: name->(dom,type,array)"""
    Fs=F if isinstance(F,list) else [F]; Fs=[np.asarray(f,np.int32) for f in Fs if len(f)]
    me=bpy.data.meshes.new(name); V=np.asarray(V,np.float32)
    lv=np.concatenate([f.ravel() for f in Fs]); lt=np.concatenate([np.full(len(f),f.shape[1],np.int32) for f in Fs]); ls=np.concatenate([[0],np.cumsum(lt)[:-1]]).astype(np.int32)
    me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel()); me.loops.add(len(lv)); me.loops.foreach_set('vertex_index',lv); me.polygons.add(len(lt)); me.polygons.foreach_set('loop_start',ls)
    for m in (mats if isinstance(mats,list) else [mats]): me.materials.append(m)
    if mi is not None: me.polygons.foreach_set('material_index',np.asarray(mi,np.int32))
    if uv is not None: l=me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv',np.asarray(uv,np.float32).ravel())
    me.update(calc_edges=True); me.validate()
    for k,(dom,ty,a) in (attrs or {}).items():
        at=me.attributes.new(k,ty,dom); at.data.foreach_set('vector' if ty=='FLOAT_VECTOR' else 'color' if ty=='FLOAT_COLOR' else 'value',np.asarray(a,np.float32 if ty!='INT' else np.int32).ravel())
    if smooth is not None:
        me.polygons.foreach_set('use_smooth',np.ones(len(lt),bool))
        if smooth<180:
            bm=__import__('bmesh').new(); bm.from_mesh(me); a=math.radians(smooth)
            for e in bm.edges: e.smooth=(len(e.link_faces)!=2) or e.calc_face_angle(0.)<a
            bm.to_mesh(me); bm.free()
    if not link: return me
    o=bpy.data.objects.new(name,me); coll('main').objects.link(o)
    if loc is not None: o.location=loc
    return o
def inst(me,loc=(0,0,0),rot=(0,0,0),sc=1.,name=None,c='main'):
    o=bpy.data.objects.new(name or me.name,me); coll(c).objects.link(o); o.location=loc; o.rotation_euler=rot; o.scale=(sc,)*3 if not hasattr(sc,'__len__') else sc; return o
class MB:
    """mesh builder: accumulates quads/tris with material index + uv"""
    def __init__(s): s.V=[];s.F=[];s.M=[];s.UV=[];s.n=0;s.A=[]
    def add(s,V,F,m=0,uv=None,a=0.):
        V=np.asarray(V,float).reshape(-1,3);F=np.asarray(F).reshape(-1,4); s.V.append(V); s.F.append(F+s.n); s.n+=len(V); s.M.append(np.full(len(F),m)); s.UV.append(np.zeros((len(F)*4,2)) if uv is None else np.asarray(uv,float).reshape(-1,2)); s.A.append(np.broadcast_to(a,len(F)))
    BF=np.array([[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    def box(s,c,sz,m=0,R=None,a=0.):
        x,y,z=np.asarray(sz)/2.; v=np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]])
        if R is not None: v=v@np.asarray(R).T
        s.add(v+np.asarray(c),s.BF,m,None,a)
    def grid(s,P,m=0,cu=False,cv=False,uv=None,flip=False):
        """P (nu,nv,3) surface"""
        nu,nv=P.shape[:2]; i=np.arange(nu if cu else nu-1); j=np.arange(nv if cv else nv-1); I,J=np.meshgrid(i,j,indexing='ij'); I2,J2=(I+1)%nu,(J+1)%nv; f=np.stack([I*nv+J,I2*nv+J,I2*nv+J2,I*nv+J2],-1).reshape(-1,4)
        if flip: f=f[:,::-1]
        u=None
        if uv is not None:
            U,Vv=uv; u=np.stack([np.stack([U(I),Vv(J)],-1),np.stack([U(I+1),Vv(J)],-1),np.stack([U(I+1),Vv(J+1)],-1),np.stack([U(I),Vv(J+1)],-1)],2).reshape(-1,4,2)
            if flip: u=u[:,::-1]
        s.add(P.reshape(-1,3),f,m,u)
    def tube(s,pts,r,n=8,m=0,cap=True):
        P=np.asarray(pts,float); r=np.broadcast_to(r,len(P)); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9
        ref=np.array([0,0,1.]) if abs(T[0,2])<.9 else np.array([1.,0,0]); A=[]; u=np.cross(T[0],ref); u/=np.linalg.norm(u)
        for t in T: u=u-t*(u@t); u/=np.linalg.norm(u)+1e-9; A.append(u)
        A=np.array(A); B=np.cross(T,A); th=np.arange(n)/n*2*np.pi
        Q=P[:,None]+r[:,None,None]*(A[:,None]*np.cos(th)[None,:,None]+B[:,None]*np.sin(th)[None,:,None]); s.grid(Q,m,cv=True)
        if cap and n>=4:
            for e,fl in((0,0),(-1,1)):
                q=Q[e]; c=q.mean(0); V=np.vstack([q,c[None]]); f=[[i,(i+1)%n,n,n] for i in range(n)]; f=[[i,(i+1)%n,(i+2)%n,n] for i in range(0,n-1,2)]; s.add(V,np.array(f)[:,::-1] if fl else f,m)
    def lathe(s,prof,n=32,m=0,c=(0,0,0)):
        pr=np.asarray(prof,float); th=np.arange(n)/n*2*np.pi; P=np.stack([pr[:,0:1]*np.cos(th),pr[:,0:1]*np.sin(th),np.repeat(pr[:,1:2],n,1)],-1)+np.asarray(c); s.grid(P,m,cv=True,flip=True)
    def obj(s,name,mats,smooth=None,link=True,uv=True,bevel=0.,attr=False):
        o=mesh(name,np.vstack(s.V),np.vstack(s.F),mats,np.concatenate(s.M),np.vstack(s.UV) if uv else None,{'a':('FACE','FLOAT',np.concatenate(s.A))} if attr else None,smooth,link)
        if bevel and link:
            b=o.modifiers.new('b','BEVEL'); b.width=bevel; b.segments=2; b.limit_method='ANGLE'; b.harden_normals=False
        return o
def spl(pts,n):
    """Catmull-Rom through points"""
    P=np.asarray(pts,float); P=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); k=len(P)-3; t=np.linspace(0,k-1e-9,n); i=t.astype(int); f=(t-i)[:,None]; a,b,c,d=P[i],P[i+1],P[i+2],P[i+3]
    return .5*((2*b)+(c-a)*f+(2*a-5*b+4*c-d)*f**2+(3*b-a-3*c+d)*f**3)
def sm(x,a,b): t=np.clip((np.asarray(x,float)-a)/(b-a),0,1); return t*t*(3-2*t)
def vn(x,seed=0,f=1.):
    """1D smooth value noise"""
    r=np.random.default_rng(seed).uniform(-1,1,4096); x=np.asarray(x,float)*f+1000; i=np.floor(x).astype(int); t=x-i; t=t*t*t*(t*(t*6-15)+10); return r[i%4096]*(1-t)+r[(i+1)%4096]*t
def vn2(x,y,seed=0):
    r=np.random.default_rng(seed).uniform(-1,1,(256,256)); x=np.asarray(x,float)+500;y=np.asarray(y,float)+500;i=np.floor(x).astype(int);j=np.floor(y).astype(int);a=x-i;b=y-j;a=a*a*(3-2*a);b=b*b*(3-2*b)
    g=lambda p,q:r[(i+p)%256,(j+q)%256]
    return (g(0,0)*(1-a)+g(1,0)*a)*(1-b)+(g(0,1)*(1-a)+g(1,1)*a)*b
def scatter(name,pts,rot,scl,variants,idx=None):
    """geometry-nodes instancing of objects in `variants` on points"""
    n=len(pts); pts=np.asarray(pts,np.float32); me=bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co',pts.ravel())
    for k,ty,a in(('rot','FLOAT_VECTOR',rot),('scl','FLOAT_VECTOR',np.asarray(scl) if np.ndim(scl)==2 else np.repeat(np.asarray(scl)[:,None],3,1)),('idx','INT',idx if idx is not None else np.random.default_rng(1).integers(0,len(variants),n))):
        at=me.attributes.new(k,ty,'POINT'); at.data.foreach_set('vector' if ty=='FLOAT_VECTOR' else 'value',np.asarray(a,np.int32 if ty=='INT' else np.float32).ravel())
    c=bpy.data.collections.new(name+'_v')
    for i,v in enumerate(variants):
        for cc in list(v.users_collection): cc.objects.unlink(v)
        v.name=f'{name}_{i:02d}'; c.objects.link(v)
    t=bpy.data.node_groups.new(name,'GeometryNodeTree'); t.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); t.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    N=t.nodes.new; gi,go,ip,ci=N('NodeGroupInput'),N('NodeGroupOutput'),N('GeometryNodeInstanceOnPoints'),N('GeometryNodeCollectionInfo')
    m2p=N('GeometryNodeMeshToPoints'); ci.inputs[0].default_value=c; ci.inputs['Separate Children'].default_value=True; ci.inputs['Reset Children'].default_value=True
    L=t.links.new; L(gi.outputs[0],m2p.inputs[0]); L(m2p.outputs[0],ip.inputs['Points']); L(ci.outputs[0],ip.inputs['Instance']); ip.inputs['Pick Instance'].default_value=True
    def at(k,ty): a=N('GeometryNodeInputNamedAttribute'); a.data_type=ty; a.inputs[0].default_value=k; return [o for o in a.outputs if o.enabled][0]
    L(at('idx','INT'),ip.inputs['Instance Index']); e=N('FunctionNodeEulerToRotation'); L(at('rot','FLOAT_VECTOR'),e.inputs[0]); L(e.outputs[0],ip.inputs['Rotation']); L(at('scl','FLOAT_VECTOR'),ip.inputs['Scale']); L(ip.outputs[0],go.inputs[0])
    o=bpy.data.objects.new(name,me); coll('main').objects.link(o); md=o.modifiers.new('g','NODES'); md.node_group=t; return o
