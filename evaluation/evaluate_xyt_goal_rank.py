"""Rank recorded vs shuffled future action sequences on validation windows."""
import argparse
import json
from pathlib import Path
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor
from evaluate_b1_rep import ROOT, load

p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--output',type=Path,required=True)
p.add_argument('--max-samples',type=int,default=1024); a=p.parse_args()
if a.output.exists() or a.max_samples<32: raise ValueError('invalid output or sample count')
root=ROOT/'xyt'; train=load(root/'nav_waypoint8_train.h5',['action']); val=load(root/'nav_waypoint8_val.h5',['pixels','action'])
val.transform=spt.data.transforms.Compose(get_img_preprocessor(source='pixels',target='pixels',img_size=224),get_column_normalizer(train,'action','action'))
indices=torch.randperm(len(val),generator=torch.Generator().manual_seed(42))[:a.max_samples].tolist()
loader=DataLoader(Subset(val,indices),batch_size=32,num_workers=4,pin_memory=True,drop_last=True)
model=swm.wm.utils.load_pretrained(a.model).cuda().eval(); total=0; top=0.; margin=0.; distinct=0
with torch.inference_mode():
 for batch in loader:
  batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}; batch['action']=torch.nan_to_num(batch['action'],0.)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   z=model.encode(batch)['emb']; goal=z[:,4].float(); scores=[]
   for shift in range(9):
    acts=batch['action'].clone()
    if shift:
     acts[:,2:4]=batch['action'].roll(shift,0)[:,2:4]
     distinct+=(acts[:,2:4]-batch['action'][:,2:4]).abs().flatten(1).amax(1).gt(1e-6).sum().item()
    encoded=model.action_encoder(acts); history=z[:,:3]
    for k in range(2):
     pred=model.predict(history[:,-3:],encoded[:,k:k+3])[:,-1:]; history=torch.cat((history,pred),1)
    scores.append((pred[:,0].float()-goal).square().mean(-1))
  scores=torch.stack(scores,1)
  if not torch.isfinite(scores).all(): raise ValueError('nonfinite scores')
  ties=torch.isclose(scores,scores.min(1,keepdim=True).values,rtol=1e-5,atol=1e-8)
  top+=(ties[:,0].float()/ties.sum(1)).sum().item(); margin+=(scores[:,1:].mean(1)-scores[:,0]).sum().item(); total+=len(z)
result={'model':a.model,'samples':total,'horizon_raw_frames':16,'candidates':9,'random_top1':1/9,
        'recorded_top1':top/total,'shuffled_minus_recorded_mse':margin/total,'distinct_fraction':distinct/(8*total),
        'note':'Validation trajectories, fixed historical actions; alternatives are from other trajectories, not necessarily feasible or uniquely wrong. Not closed-loop navigation.'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
