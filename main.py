import sys,os,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
import lib,mats
def setup(skyp):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
    IM['sky']=bpy.data.images.load(os.path.abspath(skyp)); IM['hor']=bpy.data.images.load(os.path.abspath(skyp.replace('.exr','_hor.exr')))
    for i in IM.values(): i.colorspace_settings.name='Linear Rec.709'
    w=bpy.data.worlds.new('w'); sc.world=w; g=G('w',w); d=g.o(g.N('ShaderNodeTexCoord'),0); x,y,z=d.xyz
    az=g.m('ARCTAN2',x,y)/(2*math.pi)+.5; el=g.m('ARCSINE',g.m('MINIMUM',g.m('MAXIMUM',z,0.0),1.))/(math.pi/2); t=g.N('ShaderNodeTexImage',{0:g.v(az,g.m('MAXIMUM',el,.004))},extension='EXTEND',interpolation='Cubic'); t.image=IM['sky']
    cs=g.vm('DOT_PRODUCT',g.vm('NORMALIZE',d),tuple(SUN)); disc=g.rmp(cs,math.cos(math.radians(.33)),math.cos(math.radians(.27)),0.,1.)*g.lp(0)
    col=g.mix(g.rmp(z,-.06,-.01,1.,0.),g.o(t),(.16,.15,.13)); col=g.vm('ADD',col,g.vm('MULTIPLY',g.v(1.,.86,.62),disc*350.)); bg=g.N('ShaderNodeBackground',{0:col,1:1.}); g.N('ShaderNodeOutputWorld',{0:S(g,bg.outputs[0])})
    w.cycles.sampling_method='MANUAL'; w.cycles.sample_map_resolution=1024
    l=bpy.data.lights.new('sun','SUN'); l.energy=8.2; l.color=(1.,.735,.47); l.angle=math.radians(.55); o=bpy.data.objects.new('sun',l); sc.collection.objects.link(o); o.rotation_euler=Vector(SUN).to_track_quat('Z','Y').to_euler()
    c=bpy.data.cameras.new('cam'); co=bpy.data.objects.new('cam',c); sc.collection.objects.link(co); sc.camera=co; c.lens=22; c.sensor_width=36; c.clip_start=.05; c.clip_end=20000
    return sc,co
def rset(sc,W,H,spp,gpu=False,thr=.02):
    sc.render.engine='CYCLES'; cy=sc.cycles; cy.device='GPU' if gpu else 'CPU'; sc.render.resolution_x=W; sc.render.resolution_y=H; sc.render.resolution_percentage=100; cy.samples=spp; cy.use_adaptive_sampling=True; cy.adaptive_threshold=thr; cy.adaptive_min_samples=max(16,spp//4)
    cy.use_denoising=True; cy.denoiser='OPENIMAGEDENOISE'; cy.denoising_input_passes='RGB_ALBEDO_NORMAL'; cy.denoising_prefilter='ACCURATE' if not gpu else 'FAST'; cy.denoising_use_gpu=gpu
    cy.max_bounces=7; cy.diffuse_bounces=3; cy.glossy_bounces=4; cy.transmission_bounces=4; cy.transparent_max_bounces=10; cy.sample_clamp_indirect=6.; cy.sample_clamp_direct=0.; cy.caustics_reflective=False; cy.caustics_refractive=False; cy.blur_glossy=.6; cy.use_light_tree=True; cy.filter_width=1.35
    sc.render.use_persistent_data=True; sc.view_settings.view_transform='AgX'; sc.view_settings.look='AgX - Medium High Contrast' if False else 'None'; sc.view_settings.exposure=-.35
    if gpu:
        p=bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type='OPTIX'; p.get_devices()
        for d in p.devices: d.use=d.type=='OPTIX'; print(d.name,d.type,d.use)
def look(co,loc,yaw,pitch,roll=0.):
    """yaw>0 = left (deg)"""
    co.location=loc; co.rotation_mode='XYZ'; co.matrix_world=Matrix.Translation(loc)@Matrix.Rotation(math.radians(yaw),4,'Z')@Matrix.Rotation(math.radians(90+pitch),4,'X')@Matrix.Rotation(math.radians(roll),4,'Z')
