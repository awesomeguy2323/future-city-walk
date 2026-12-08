# finish.py <frames_dir> <out.mp4> : auto exposure -> grade -> encode, with audio.wav
import sys,os,glob,subprocess,numpy as np
import post,motion as mo
src,out=sys.argv[1],sys.argv[2]
fs=sorted(f for f in glob.glob(os.path.join(src,'*.exr')) if os.path.basename(f)[0]!='_')
read=lambda p:np.clip(np.nan_to_num(post.rdexr(p)),0,64)
ex=post.exposure([post.meter(read(f)) for f in fs],mo.FPS)
H,W=read(fs[0]).shape[:2]
cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-r',str(mo.FPS),'-i','-']
if os.path.exists('audio.wav'): cmd+=['-i','audio.wav','-map','0:v','-map','1:a','-c:a','aac','-b:a','256k','-shortest']
cmd+=['-vf','scale=out_color_matrix=bt709:out_range=tv','-c:v','libx264','-preset','slow','-crf','20.5','-maxrate','45M','-bufsize','60M','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-map_metadata','-1','-movflags','+faststart',out]
E=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for i,p in enumerate(fs):
    f=int(os.path.basename(p)[:4]); o=post.grade(read(p),f/mo.FPS,ex[i],f)
    E.stdin.write((np.clip(o,0,1)*65535+.5).astype('<u2').tobytes())
E.stdin.close(); E.wait()
