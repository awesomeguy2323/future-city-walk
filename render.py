# render.py W spp thr outdir frames(a-b or list t-values 't4.5') [gpu] ; FPS from motion
import sys; from main import *
import mats,near,city,life,anim,motion as mo
W,spp,thr,out,spec=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5]; gpu=len(sys.argv)>6 and sys.argv[6]=='gpu'; FMT=os.environ.get('FMT','EXR')
t0=time.time(); sc,co=setup(os.environ.get('SKY','sky.exr')); mats.build(); near.build(); LANES=city.build(); life.build(); anim.keys(sc,co,LANES); rset(sc,W,W*9//16,spp,gpu,thr); os.makedirs(out,exist_ok=True); print('built',time.time()-t0,flush=True)
sc.render.fps=mo.FPS; sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=.45
for o in bpy.data.objects:
    if o.name not in('train','hero','robot','cam') and not o.name.startswith('fly'): o.cycles.use_motion_blur=False
im=sc.render.image_settings
if FMT=='EXR': im.file_format='OPEN_EXR'; im.color_depth='16'; im.exr_codec='DWAB'; im.color_mode='RGB'
else: im.file_format='JPEG'; im.quality=94
fr=[]
for q in spec.split(','):
    if q[0]=='t': fr.append(int(round(float(q[1:])*mo.FPS)))
    elif q.isdigit(): fr.append(int(q))
    else: a,b,*s=[int(x) for x in q.replace(':','-').split('-')]; fr+=list(range(a,b+1,s[0] if s else 1))
T=[]
if 'BORDER' in os.environ: r=sc.render; r.use_border=True; r.use_crop_to_border=True; r.border_min_x,r.border_max_x,r.border_min_y,r.border_max_y=[float(x) for x in os.environ['BORDER'].split(',')]
for f in fr:
    p=f'{out}/{f:04d}.'+('exr' if FMT=='EXR' else 'jpg')
    if os.path.exists(p): continue
    t1=time.time(); sc.frame_set(f+1); anim.frame(sc,co,LANES,f/mo.FPS,True); sc.cycles.seed=f*7+1; tp=p.replace(f'{f:04d}.',f'_tmp{f:04d}.'); sc.render.filepath=os.path.abspath(tp); ta=time.time()-t1; bpy.ops.render.render(write_still=True); os.replace(tp,p); T.append(time.time()-t1); print(f'f{f} {T[-1]:.2f}s (prep {ta:.2f})',flush=True)
print('avg',sum(T[1:])/max(1,len(T)-1),'total',time.time()-t0,flush=True)
