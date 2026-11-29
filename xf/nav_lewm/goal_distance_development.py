"""Train-scene-only development of frozen-encoder distance heads."""
import argparse,json,random
from pathlib import Path
import h5py,hdf5plugin,numpy as np,torch
from scipy.stats import spearmanr
import stable_worldmodel as swm
from utils import get_img_preprocessor
p=argparse.ArgumentParser();p.add_argument('--train-anchors',type=int,default=1500);p.add_argument('--dev-anchors',type=int,default=400);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
torch.manual_seed(42);np.random.seed(42);random.seed(42)
root=Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt/nav_waypoint8_train.h5')
model=swm.wm.utils.load_pretrained('own_b1_rollout2_10k_control_s3072_23317129/weights_epoch_10.pt').cuda().eval();prep=get_img_preprocessor(source='pixels',target='pixels',img_size=224)
with h5py.File(root,'r') as f:
 offsets=np.asarray(f['ep_offset']);lengths=np.asarray(f['ep_len']);scene_all=np.asarray(f['scene_id'].asstr()[:]);episode_scene=scene_all[offsets];scenes=sorted(set(episode_scene));assert len(scenes)>=20
 rng=np.random.default_rng(371);shuffled=np.array(scenes)[rng.permutation(len(scenes))];dev_scenes=set(shuffled[:10]);train_scenes=set(shuffled[10:]);assert not dev_scenes&train_scenes
 def sample(n,allowed,seed):
  r=np.random.default_rng(seed);valid=np.flatnonzero((lengths>=8)&np.isin(episode_scene,list(allowed)));eps=r.choice(valid,n,replace=True);anchors=[];goals=[];sc=[]
  for e in eps:
   start=int(offsets[e]);length=int(lengths[e]);i=start+int(r.integers(0,length-5));maxd=min(12,start+length-1-i);steps=r.choice(np.arange(1,maxd+1),size=5,replace=maxd<5)
   anchors.extend([i]*5);goals.extend((i+steps).tolist());sc.extend([episode_scene[e]]*5)
  return np.array(anchors),np.array(goals),np.array(sc)
 ti,tj,ts=sample(a.train_anchors,train_scenes,11);vi,vj,vs=sample(a.dev_anchors,dev_scenes,12);pairs=np.r_[ti,tj,vi,vj];unique,inverse=np.unique(pairs,return_inverse=True);pos=np.asarray(f['position_world']);yt=np.linalg.norm(pos[ti]-pos[tj],axis=1);yv=np.linalg.norm(pos[vi]-pos[vj],axis=1);assert np.isfinite(yt).all() and np.isfinite(yv).all()
 feats=[]
 for i in range(0,len(unique),64):
  im=torch.from_numpy(np.asarray(f['pixels'][unique[i:i+64]])).permute(0,3,1,2)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=model.encode({'pixels':prep({'pixels':im})['pixels'].unsqueeze(1).cuda()})['emb'][:,0].float().cpu()
  assert torch.isfinite(z).all();feats.append(z)
 z=torch.cat(feats);n=len(ti);m=len(vi);i1,i2,i3,i4=np.split(inverse,[n,2*n,2*n+m]);ta,tb,va,vb=z[i1],z[i2],z[i3],z[i4]

def features(x,y,kind):
 return torch.cat((x,y,abs(x-y),x*y),1) if kind=='full' else torch.cat((abs(x-y),x*y),1)
def summarize(pred,label,scene):
 pred=np.asarray(pred);label=np.asarray(label);assert np.isfinite(pred).all();group=[]
 for p,t in zip(pred.reshape(-1,5),label.reshape(-1,5)):
  if np.ptp(p)>1e-9 and np.ptp(t)>1e-9:group.append(spearmanr(p,t).statistic)
 return {'mae_m':float(np.mean(abs(pred-label))),'pooled_spearman':float(spearmanr(pred,label).statistic) if np.ptp(pred)>1e-9 else None,'within_anchor_spearman':float(np.mean(group)) if group else None,'valid_anchor_groups':len(group),'scene_mae_m':{str(s):float(np.mean(abs(pred[scene==s]-label[scene==s]))) for s in sorted(set(scene))}}
result={'train_scenes':sorted(train_scenes),'development_scenes':sorted(dev_scenes),'train_pairs':len(yt),'development_pairs':len(yv),'note':'Development only, disjoint subsets of original train scenes; five same-trajectory future goals per anchor; Euclidean supervision, frozen encoder, no final validation scenes, no closed-loop claim.','methods':{}}
for kind in ('full','symmetric'):
 torch.manual_seed(42);x=features(ta,tb,kind);v=features(va,vb,kind);y=torch.tensor(yt,dtype=torch.float32);head=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.ReLU(),torch.nn.Linear(256,1),torch.nn.Softplus()).cuda();opt=torch.optim.AdamW(head.parameters(),lr=.0005);g=torch.Generator().manual_seed(43)
 for epoch in range(20):
  for idx in torch.randperm(len(y),generator=g).split(128):
   pred=head(x[idx].cuda()).squeeze(1);loss=torch.nn.functional.mse_loss(pred,y[idx].cuda());opt.zero_grad();loss.backward();opt.step()
 with torch.inference_mode():pred=head(v.cuda()).squeeze(1).cpu().numpy()
 result['methods'][kind]=summarize(pred,yv,vs)
with torch.inference_mode():
 a1,b1=ta.numpy(),tb.numpy();a2,b2=va.numpy(),vb.numpy();tm=((a1-b1)**2).mean(1);vm=((a2-b2)**2).mean(1);vc=1-(a2*b2).sum(1)/(np.linalg.norm(a2,axis=1)*np.linalg.norm(b2,axis=1)+1e-12)
 coef=np.linalg.lstsq(np.stack([tm,np.ones_like(tm)],1),yt,rcond=None)[0];result['methods']['mse_linear_calibrated']=summarize(vm*coef[0]+coef[1],yv,vs);result['methods']['cosine_rank_only']={'pooled_spearman':float(spearmanr(vc,yv).statistic),'within_anchor_spearman':float(np.nanmean([spearmanr(x,y).statistic if np.ptp(x)>1e-9 and np.ptp(y)>1e-9 else np.nan for x,y in zip(vc.reshape(-1,5),yv.reshape(-1,5))]))};result['methods']['train_mean_distance']=summarize(np.full_like(yv,yt.mean()),yv,vs)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2),flush=True)
