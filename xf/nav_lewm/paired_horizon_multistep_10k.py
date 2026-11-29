"""Paired fixed-start candidate ranking; same rendered outcomes for all models."""
import argparse,base64,hashlib,io,itertools,json,math,os,subprocess
from pathlib import Path
import numpy as np
import stable_worldmodel as swm
import torch
from PIL import Image,ImageOps
from utils import get_img_preprocessor
from planning_scores import score_candidates

def find_models(epochs):
 root=Path('/scratch/xf810/lewm_runs/checkpoints')
 models=[]
 for seed in (3072,1,2):
  for kind in ('control','rollout'):
   found=list(root.glob(f'own_b1_rollout2_10k_{kind}_s{seed}_*/weights_epoch_10.pt'))
   if len(found)!=1: raise ValueError(f'expected one completed run for {kind} seed {seed}, found {len(found)}')
   for epoch in epochs:
    checkpoint=found[0].with_name(f'weights_epoch_{epoch}.pt')
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    models.append((checkpoint.parent.name,epoch))
 return models
def main():
 p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--epochs',type=int,nargs='+',default=[10])
 p.add_argument('--models',nargs='+',help='Explicit checkpoint paths relative to the model cache')
 p.add_argument('--diagnose-predictor',action='store_true',
                help='Also score with realized actions and final-step true history as offline references')
 a=p.parse_args()
 if a.episodes<1 or a.output.exists():raise ValueError('invalid output or episode count')
 if len(set(a.epochs))!=len(a.epochs) or any(epoch not in range(1,11) for epoch in a.epochs):
  p.error('epochs must be distinct values in the range 1–10')
 data='/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5'
 train=swm.data.load_dataset(data,format='hdf5',num_steps=5,frameskip=1,keys_to_load=['action'],keys_to_cache=['action'],transform=None)
 raw=torch.from_numpy(np.array(train.get_col_data('action')));raw=raw[~torch.isnan(raw).any(dim=1)];mean,std=raw.mean(0).cuda(),raw.std(0).cuda()
 if not torch.isfinite(std).all() or (std<=0).any():raise ValueError('invalid normalization')
 preprocess=get_img_preprocessor(source='pixels',target='pixels',img_size=224)
 model_paths={path:path for path in a.models} if a.models else {
     (name if a.epochs==[10] else f'{name}/weights_epoch_{epoch}.pt'):f'{name}/weights_epoch_{epoch}.pt'
     for name,epoch in find_models(a.epochs)}
 models={name:swm.wm.utils.load_pretrained(path).cuda().eval() for name,path in model_paths.items()}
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
 controls=list(itertools.product((.25,.30),(-1.,0.,1.)));sequences=list(itertools.product(controls,repeat=2));nominal=[[[d*math.cos(t*math.pi/18),d*math.sin(t*math.pi/18),t*math.pi/18] for d,t in seq] for seq in sequences]; candidates={2:norm(nominal).unsqueeze(0),4:norm([v+v for v in nominal]).unsqueeze(0)}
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
   frames=[pixels(x) for x in (s0,s1,s2)];goalframe=pixels(goal);past=norm([s1['realized_forward_left_yaw'],s2['realized_forward_left_yaw']]).unsqueeze(0)
   outcomes={2:[],4:[]};finalframes={2:[],4:[]};intermediate_frames={1:[],3:[]}
   for ci,actions in enumerate(sequences):
    request(op='restore',name='start');realized=[]
    for step,(distance,turn) in enumerate(actions+actions,start=1):
     x=request(op='step',turn=turn,distance=distance);realized.append(x['realized_forward_left_yaw'])
     if a.diagnose_predictor and step in intermediate_frames:
      intermediate_frames[step].append(pixels(x))
     if step in (2,4):
      frame=pixels(x);finalframes[step].append(frame)
      outcomes[step].append({'index':ci,'nominal':list(actions)* (step//2),'realized':list(realized),'end_position':x['position'],'end_distance_m':dist(x['position'],goal['position']),'frame_sha256':digest(frame)})
   results_by_model={}
   realized_candidates={h:norm([item['realized'] for item in outcomes[h]]).unsqueeze(0) for h in (2,4)} if a.diagnose_predictor else {}
   for name,model in models.items():
    results_by_model[name]={}
    if a.diagnose_predictor:
     with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
      intermediates={step:encode(model,images)[0] for step,images in intermediate_frames.items()}
      intermediates[2]=encode(model,finalframes[2])[0]
    for horizon in (2,4):
     with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
      hist=encode(model,frames);zg=encode(model,[goalframe])[:,0];scores,pred=score_candidates(model,hist,past,candidates[horizon],zg);zfinal=encode(model,finalframes[horizon])[0].float()
      actual=((zfinal-zg[0].float())**2).mean(-1);err=((pred[0].float()-zfinal)**2).mean(-1);copy=((hist[0,-1].float()-zfinal)**2).mean(-1)
     fields={'predicted_goal_scores':scores[0].float().cpu().tolist(),'actual_goal_scores':actual.cpu().tolist(),'prediction_mse':err.cpu().tolist(),'copy_mse':copy.cpu().tolist()}
     if a.diagnose_predictor:
      with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
       realized_scores,realized_pred=score_candidates(model,hist,past,realized_candidates[horizon],zg)
       count=realized_candidates[horizon].shape[1]
       prior_frames=[*hist[0].unsqueeze(1).expand(-1,count,-1),
                     *(intermediates[step] for step in range(1,horizon))]
       true_history=torch.stack(prior_frames[-3:],dim=1)
       action_history=torch.cat((past.expand(count,-1,-1),realized_candidates[horizon][0]),dim=1)
       embedded_actions=model.action_encoder(action_history)
       observed_history_pred=model.predict(true_history,embedded_actions[:,-3:])[:,-1].float()
       observed_history_scores=(observed_history_pred-zg[0].float()).square().mean(-1)
       fields.update({
           'realized_action_goal_scores':realized_scores[0].float().cpu().tolist(),
           'realized_action_prediction_mse':(realized_pred[0].float()-zfinal).square().mean(-1).cpu().tolist(),
           'observed_history_goal_scores':observed_history_scores.cpu().tolist(),
           'observed_history_prediction_mse':(observed_history_pred-zfinal).square().mean(-1).cpu().tolist(),
       })
     if any(len(v)!=36 or not np.isfinite(v).all() for v in fields.values()):raise ValueError('invalid model outputs')
     results_by_model[name][str(horizon)]=fields
   results.append({'episode':ep,'start':s2['position'],'goal':goal['position'],'initial_distance_m':dist(s2['position'],goal['position']),'history_hashes':[digest(x) for x in frames],'goal_hash':digest(goalframe),'outcomes':outcomes,'models':results_by_model})
  request(op='close');proc.wait(timeout=10)
  if proc.returncode:raise RuntimeError('bridge failed')
  a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scene':os.environ['VALIDATION_SCENE'],'epochs':a.epochs,'episodes':results,'note':'fixed initial state and shared outcomes; filtered goals generated by eight simulator moves, Euclidean distance; 36 candidate patterns, repeated for four-step planning; provisional camera calibration'},indent=2)+'\n');print('saved',a.output,flush=True)
 finally:
  if proc.poll() is None:proc.terminate()
if __name__=='__main__':main()
