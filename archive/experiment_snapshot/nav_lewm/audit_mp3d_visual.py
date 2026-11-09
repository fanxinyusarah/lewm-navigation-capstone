import tarfile,io,numpy as np,pyarrow.parquet as pq
from PIL import Image,ImageDraw
p='/scratch/xf810/data/InternData-N1-v0.1-apartment1/vln_n1/traj_data/matterport3d_d435i/17DRP5sb8fy.tar.gz'
imgs={}; b=None
with tarfile.open(p,'r|gz') as tf:
 for m in tf:
  if '/trajectory_79/' not in m.name or not m.isfile(): continue
  if '/observation.images.rgb/' in m.name and m.name.endswith('.jpg'):
   k=int(m.name.rsplit('/',1)[-1][:-4]);
   if k in [0,8,16,24,32,40]: imgs[k]=tf.extractfile(m).read()
  if m.name.endswith('.parquet'): b=tf.extractfile(m).read()
  if len(imgs)==6 and b: break
t=pq.read_table(io.BytesIO(b)); cam=np.array(t['action'].to_pylist()); ext=np.array(t['observation.camera_extrinsic'].to_pylist()); C=np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]])
for label,pose in [('data_extrinsic',cam@np.linalg.inv(ext)),('official_constant',cam@C)]:
 rel=np.linalg.solve(pose[:-1],pose[1:]); print(label,'first',[float(rel[0,0,3]),float(rel[0,1,3]),float(np.arctan2(rel[0,1,0],rel[0,0,0]))])
canvas=Image.new('RGB',(960,810),'white'); draw=ImageDraw.Draw(canvas)
for i,k in enumerate(sorted(imgs)):
 img=Image.open(io.BytesIO(imgs[k])).convert('RGB').resize((480,270)); x=(i%2)*480; y=(i//2)*270;canvas.paste(img,(x,y));draw.rectangle((x,y,x+90,y+24),fill='black');draw.text((x+4,y+4),f'frame {k}',fill='white')
canvas.save('/scratch/xf810/lewm_data/navdp_mp3d_v01_audit/trajectory_79_montage.jpg')
