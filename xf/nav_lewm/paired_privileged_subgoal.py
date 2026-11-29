"""Paired fixed-start candidate ranking; same rendered outcomes for all models."""
import argparse,base64,hashlib,io,itertools,json,math,os,subprocess
from pathlib import Path
import numpy as np
import stable_worldmodel as swm
import torch
from PIL import Image,ImageOps
from utils import get_img_preprocessor
from planning_scores import score_candidates

MODELS=['budget10k_baseline_s3072_22484807','budget10k_b1_s3072_22484810','budget10k_baseline_s1_22500349','budget10k_b1_s1_22500354','budget10k_baseline_s2_22500360','budget10k_b1_s2_22500365']
def main():
 p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.episodes<1 or a.output.exists():raise ValueError('invalid output or episode count')
 data='/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5'
 train=swm.data.load_dataset(data,format='hdf5',num_steps=5,frameskip=1,keys_to_load=['action'],keys_to_cache=['action'],transform=None)
 raw=torch.from_numpy(np.array(train.get_col_data('action')));raw=raw[~torch.isnan(raw).any(dim=1)];mean,std=raw.mean(0).cuda(),raw.std(0).cuda()
 if not torch.isfinite(std).all() or (std<=0).any():raise ValueError('invalid normalization')
 preprocess=get_img_preprocessor(source='pixels',target='pixels',img_size=224)
 models={name:swm.wm.utils.load_pretrained(name+'/weights_epoch_100.pt').cuda().eval() for name in MODELS}
 proc=subprocess.Popen(['/scratch/xf810/envs/memnav-habitat-py39/bin/python','-u','/scratch/xf810/lewm_data/own_calibration_20261114/mp3d_calibrated_bridge.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
 def recv():
  for line in proc.stdout:
   if line.startswith('LEWM_BRIDGE:'):return json.loads(line[len('LEWM_BRIDGE:'):])
  raise RuntimeError(f'bridge exited: {proc.poll()}')
 def request(**k):
  proc.stdin.write(json.dumps(k)+'\n');proc.stdin.flush();r=recv()
  if not r.get('ok'):raise RuntimeError(str(r))
  return r
 def pixels(obs):
  image=Image.open(io.BytesIO(base64.b64decode(obs['rgb_png_base64']))).convert('RGB');return torch.from_numpy(np.array(ImageOps.pad(image,(224,224),color='black'))).permute(2,0,1)
 def encode(model,frames):return model.encode({'pixels':preprocess({'pixels':torch.stack(frames)})['pixels'].unsqueeze(0).cuda()})['emb']
 def norm(x):return (torch.as_tensor(np.asarray(x,dtype=np.float32),device='cuda')-mean)/std
 def dist(x,y):return float(np.linalg.norm(np.asarray(x)-np.asarray(y)))
 def digest(frame):return hashlib.sha256(frame.numpy().tobytes()).hexdigest()
 controls=list(itertools.product((.25,.30),(-1.,0.,1.)));sequences=list(itertools.product(controls,repeat=2));nominal=[[[d*math.cos(t*math.pi/18),d*math.sin(t*math.pi/18),t*math.pi/18] for d,t in seq] for seq in sequences]; candidates=norm(nominal).unsqueeze(0)
 results=[]
 try:
  if not recv().get('ready'):raise RuntimeError('bridge not ready')
  for ep in range(a.episodes):
   seq=[(-1,-1,0,0),(1,1,0,0),(0,0,-1,-1),(0,0,1,1)][ep%4]
   seq=seq*2  # Longer reachable goal from eight 0.2m moves.
   for attempt in range(100):
    s0=request(op='reset');s1=request(op='step',turn=0);s2=request(op='step',turn=0);request(op='save',name='start');goals=[request(op='step',turn=t) for t in seq];goal=goals[-1]
    if all(x['realized_forward_left_yaw'][0]>.16 for x in [s1,s2]+goals) and dist(s2['position'],goal['position'])>1.20:break
   else:raise RuntimeError('could not sample valid goal')
   subgoal=goals[3]; frames=[pixels(x) for x in (s0,s1,s2)];goalframe=pixels(goal);subgoalframe=pixels(subgoal);past=norm([s1['realized_forward_left_yaw'],s2['realized_forward_left_yaw']]).unsqueeze(0)
   outcomes=[];finalframes=[]
   for ci,actions in enumerate(sequences):
    request(op='restore',name='start');realized=[]
    for distance,turn in actions:
     x=request(op='step',turn=turn,distance=distance);realized.append(x['realized_forward_left_yaw'])
    frame=pixels(x);finalframes.append(frame)
    outcomes.append({'index':ci,'nominal':actions,'realized':realized,'end_position':x['position'],'end_distance_m':dist(x['position'],goal['position']),'end_subgoal_distance_m':dist(x['position'],subgoal['position']),'frame_sha256':digest(frame)})
   results_by_model={}
   for name,model in models.items():
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
     hist=encode(model,frames);zg=encode(model,[goalframe])[:,0];scores,pred=score_candidates(model,hist,past,candidates,zg);zfinal=encode(model,finalframes)[0].float()
     zsub=encode(model,[subgoalframe])[:,0];subscores=((pred[0].float()-zsub[0].float())**2).mean(-1);actualsub=((zfinal-zsub[0].float())**2).mean(-1);actual=((zfinal-zg[0].float())**2).mean(-1);err=((pred[0].float()-zfinal)**2).mean(-1);copy=((hist[0,-1].float()-zfinal)**2).mean(-1)
    results_by_model[name]={'predicted_goal_scores':scores[0].float().cpu().tolist(),'actual_goal_scores':actual.cpu().tolist(),'predicted_subgoal_scores':subscores.cpu().tolist(),'actual_subgoal_scores':actualsub.cpu().tolist(),'prediction_mse':err.cpu().tolist(),'copy_mse':copy.cpu().tolist()}
   results.append({'episode':ep,'start':s2['position'],'goal':goal['position'],'subgoal':subgoal['position'],'subgoal_hash':digest(subgoalframe),'initial_subgoal_distance_m':dist(s2['position'],subgoal['position']),'initial_distance_m':dist(s2['position'],goal['position']),'history_hashes':[digest(x) for x in frames],'goal_hash':digest(goalframe),'outcomes':outcomes,'models':results_by_model})
  request(op='close');proc.wait(timeout=10)
  if proc.returncode:raise RuntimeError('bridge failed')
  a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scene':os.environ['VALIDATION_SCENE'],'episodes':results,'note':'fixed initial state and shared outcomes; privileged intermediate frame from same goal trajectory, longer filtered goals generated by eight simulator moves, Euclidean distance, two-step turn-then-forward, calibrated camera provisional; not a closed-loop benchmark'},indent=2)+'\n');print('saved',a.output,flush=True)
 finally:
  if proc.poll() is None:proc.terminate()
if __name__=='__main__':main()
