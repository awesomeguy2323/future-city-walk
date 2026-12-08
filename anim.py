from main import *
import motion as mo
from city import guide
_r={}
def rest(me):
    if me.name not in _r: v=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',v); _r[me.name]=v.reshape(-1,3).copy()
    return _r[me.name]
def put(me,v): me.vertices.foreach_set('co',v.astype(np.float32).ravel()); me.update()
def wind(t):
    gust=.75+.45*mo.fbm(t*.35,91)
    for n in('treeA','treeB','treeC'):
        me=bpy.data.meshes.get(n)
        if me is None: continue
        v=rest(me).copy(); k=n+'nb'
        if k not in _r:
            nl=len(v); sz=np.zeros(nl); me_=me; mi=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('material_index',mi); lt=np.empty(len(me.polygons),np.int32); me.polygons.foreach_get('loop_total',lt); lv=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',lv); m=np.repeat(mi,lt); sz[lv[m==1]]=1; st=int(np.argmax(sz>0)); i=np.arange(nl); lid=np.where(sz>0,(i-st)//5,0); rr=np.random.default_rng(5).random((lid.max()+1,3)); _r[k]=(sz,rr[lid]); 
        lf,ph=_r[k]; h=np.clip(v[:,2]/7.5,0,1.2); rad=np.hypot(v[:,0],v[:,1]); A=.045*h**1.6*gust; p0=v[:,0]*.5+v[:,1]*.35
        dx=A*(np.sin(1.35*t+p0*.8)+.45*np.sin(2.9*t+p0*1.9+1)); dy=.6*A*np.sin(1.7*t+p0+2); dz=.012*rad*np.sin(2.2*t+p0*2.3)*h*gust
        fl=lf*.011*gust*(1+.6*np.sin(t*1.1+p0)); w=2*np.pi*(1.3+ph[:,0]*1.6)
        v[:,0]+=dx+fl*np.sin(w*t+ph[:,1]*6.28); v[:,1]+=dy+fl*np.sin(w*t*1.1+ph[:,2]*6.28); v[:,2]+=dz+fl*1.2*np.sin(w*t*.9+ph[:,1]*9); put(me,v)
    for i,n in enumerate(['gr0','gr1','gr2','lv0','lv1','wh0','fe0','fe1','fe2']):
        me=bpy.data.meshes.get(n)
        if me is None: continue
        v=rest(me).copy(); z=np.clip(v[:,2],0,2); A=(.075 if n[:2]=='gr' else .05 if n[:2]!='fe' else .018)*gust; q=v[:,0]*9+v[:,1]*7
        v[:,0]+=A*z**1.5*(np.sin(1.9*t+i*1.3+q*.15)+.4*np.sin(4.3*t+i+q*.5)); v[:,1]+=.7*A*z**1.5*np.sin(2.3*t+i*2+q*.2); put(me,v)
    for i in range(5):
        o=bpy.data.objects.get(f'ban{i}')
        if o: v=rest(o.data).copy(); V=(4.45-v[:,2])/1.65; m=(np.abs(v[:,0])<.045)&(V>.02)&(V<.985); u=(-.1-v[:,1])/.56; v[m,0]+=(.035*np.sin(2.1*t+3*V[m]+2*u[m]+i)+.015*np.sin(4.7*t+6*V[m]+i*2))*np.sin(np.pi*V[m])**.6; put(o.data,v)
def keys(sc,co,LANES):
    """key every frame so Cycles gets true sub-frame motion for blur"""
    L=bpy.data.objects
    for f in range(0,int(mo.DUR*mo.FPS)+2):
        t=f/mo.FPS; k=f+1
        loc,yw,pt,rl=mo.cam(t); mw=Matrix.Translation(loc)@Matrix.Rotation(math.radians(yw),4,'Z')@Matrix.Rotation(math.radians(90+pt),4,'X')@Matrix.Rotation(math.radians(rl),4,'Z'); co.location=loc; co.rotation_euler=mw.to_euler('XYZ'); co.keyframe_insert('location',frame=k); co.keyframe_insert('rotation_euler',frame=k)
        if 3<=t<=6.2: o=L['train']; o.location=(0,mo.train_y(t),9.12); o.keyframe_insert('location',frame=k)
        if 5.3<t<9.8: h=L['hero']; p=mo.hero(t); d=mo.hero(t+.05)-p; h.location=p; h.rotation_euler=Vector(d).to_track_quat('Y','Z').to_euler(); h.keyframe_insert('location',frame=k); h.keyframe_insert('rotation_euler',frame=k)
        r=L['robot']; r.location=(2.95+.05*math.sin(t*.7),17.5-1.25*(t-10.4),0.); r.rotation_euler=(0,0,math.pi+.04*math.cos(t*.7)); r.keyframe_insert('location',frame=k); r.keyframe_insert('rotation_euler',frame=k)
        if f%15==0:
            for nm,b,v in LANES: o=L[nm]; o.location=np.array(b)+np.array(v)*t+np.array([0,0,.6*math.sin(t*.8+b[1])]); o.keyframe_insert('location',frame=k)
def frame(sc,co,LANES,t,keyed=False):
    import life; L=bpy.data.objects
    life.update(t,not keyed); wind(t)
    if not keyed:
        loc,yw,pt,rl=mo.cam(t); look(co,loc,yw,pt,rl)
        for nm,b,v in LANES: L[nm].location=np.array(b)+np.array(v)*t
        h=L['hero']; p=mo.hero(t); d=mo.hero(t+.05)-p; h.location=p; h.rotation_euler=Vector(d).to_track_quat('Y','Z').to_euler(); L['train'].location=(0,mo.train_y(t),9.12)
    ty=mo.train_y(t); o=L['train']; o.hide_render=not(-150<ty<190 and t<6.2); L['hero'].hide_render=not(5.5<t<9.6)
    if not o.hide_render: v=rest(o.data).copy(); v[:,0]+=guide(ty+v[:,1]*1.1)/1.22; put(o.data,v)
    L['sculpt'].rotation_euler=(0,0,.35+t*.22); L['liner'].location=(-520-6.*t,733+3.*t,420)
    f=L['ferry']; f.location=(-46,34+5.5*t,-1.75+.04*math.sin(t*1.3)); f.rotation_euler=(.01*math.sin(t*1.1),.015*math.sin(t*.9),.02)
    for m in bpy.data.materials:
        n=m.node_tree.nodes.get('time') if m.node_tree else None
        if n: n.outputs[0].default_value=t
