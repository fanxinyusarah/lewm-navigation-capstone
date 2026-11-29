"""Frozen LeWM goal-distance probe: train scene pairs, disjoint validation scenes."""
import argparse,json,random
from pathlib import Path
import h5py, hdf5plugin
import numpy as np
import torch
import stable_worldmodel as swm
from utils import get_img_preprocessor
from scipy.stats import spearmanr

p=argparse.ArgumentParser();p.add_argument('--pairs',type=int,default=6000);p.add_argument('--val-pairs',type=int,default=2000);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert a.pairs>=64 and a.val_pairs>=64 and not a.output.exists()
seed=42;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
root=Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt')
model=swm.wm.utils.load_pretrained('own_b1_rollout2_10k_control_s3072_23317129/weights_epoch_10.pt').cuda().eval()
preprocess=get_img_preprocessor(source='pixels',target='pixels',img_size=224)

def prepare(split,n):
 rng=np.random.default_rng(431 if split=='train' else 432)
 with h5py.File(root/f'nav_waypoint8_{split}.h5','r') as f:
  offsets=np.asarray(f['ep_offset']);lens=np.asarray(f['ep_len']);valid=np.flatnonzero(lens>=4);chosen=rng.choice(valid,n,replace=True)
  start=np.array([offsets[e]+rng.integers(0,lens[e]-2) for e in chosen]);end=np.array([min(int(offsets[e]+lens[e]-1),int(i+rng.integers(1,13))) for e,i in zip(chosen,start)])
  unique,idx=np.unique(np.r_[start,end],return_inverse=True);pos=np.asarray(f['position_world']); labels=np.linalg.norm(pos[start]-pos[end],axis=1);assert np.isfinite(labels).all()
  scenes=set(str(x) for x in f['scene_id'].asstr()[:]);features=[]
  for i in range(0,len(unique),64):
   x=torch.from_numpy(np.asarray(f['pixels'][unique[i:i+64]]));x=x.permute(0,3,1,2)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    x=preprocess({'pixels':x})['pixels'].unsqueeze(1).cuda();z=model.encode({'pixels':x})['emb'][:,0].float().cpu()
   assert torch.isfinite(z).all();features.append(z)
  z=torch.cat(features);first,second=idx[:n],idx[n:]
  return torch.cat((z[first],z[second],torch.abs(z[first]-z[second]),z[first]*z[second]),1),torch.from_numpy(labels.astype('float32')),scenes
x,y,train_scenes=prepare('train',a.pairs);vx,vy,val_scenes=prepare('val',a.val_pairs);assert not train_scenes.intersection(val_scenes)
head=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.ReLU(),torch.nn.Linear(256,1),torch.nn.Softplus()).cuda();opt=torch.optim.AdamW(head.parameters(),lr=.0005);order=torch.Generator().manual_seed(43)
for epoch in range(20):
 head.train()
 for ind in torch.randperm(len(y),generator=order).split(128):
  xb,yb=x[ind].cuda(),y[ind].cuda();pred=head(xb).squeeze(1);loss=torch.nn.functional.mse_loss(pred,yb);opt.zero_grad();loss.backward();opt.step()
head.eval()
with torch.inference_mode(): prediction=head(vx.cuda()).squeeze(1).cpu().numpy()
truth=vy.numpy();n=vx.shape[1]//4;za,zb=vx[:,:n].numpy(),vx[:,n:2*n].numpy();mse=np.mean((za-zb)**2,axis=1);cos=1-(za*zb).sum(1)/(np.linalg.norm(za,axis=1)*np.linalg.norm(zb,axis=1)+1e-12)
result={'train_pairs':len(y),'validation_pairs':len(vy),'train_scenes':sorted(train_scenes),'validation_scenes':sorted(val_scenes),'validation_distance_mae_m':float(np.mean(np.abs(prediction-truth))),'validation_prediction_spearman':float(spearmanr(prediction,truth).statistic),'validation_latent_mse_spearman':float(spearmanr(mse,truth).statistic),'validation_cosine_spearman':float(spearmanr(cos,truth).statistic),'validation_mean_distance_m':float(truth.mean()),'note':'single frozen encoder, same-trajectory image pairs and Euclidean pose labels; held-out scenes, not geodesic or causal planning evaluation; no model selection on val.'}
a.output.parent.mkdir(parents=True,exist_ok=True);torch.save({'head':head.state_dict(),'input_dim':x.shape[1]},a.output.with_suffix('.pt'));a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
