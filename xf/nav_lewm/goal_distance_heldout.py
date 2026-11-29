"""Exploratory held-out-scene evaluation of preselected frozen-feature distance head."""
import argparse,json,random
from pathlib import Path
import h5py,hdf5plugin,numpy as np,torch
from scipy.stats import spearmanr
import stable_worldmodel as swm
from utils import get_img_preprocessor
p=argparse.ArgumentParser();p.add_argument('--train-anchors',type=int,default=1500);p.add_argument('--test-anchors',type=int,default=400);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
torch.manual_seed(42);np.random.seed(42);random.seed(42)
root=Path('/scratch/xf810/lewm_data/navdp_mp3d_stride_study/own_b1_aligned_f8/xyt');model=swm.wm.utils.load_pretrained('own_b1_rollout2_10k_control_s3072_23317129/weights_epoch_10.pt').cuda().eval();prep=get_img_preprocessor(source='pixels',target='pixels',img_size=224)
with h5py.File(root/'nav_waypoint8_train.h5','r') as f:
 off=np.asarray(f['ep_offset']);trsc=np.asarray(f['scene_id'].asstr()[:])[off];allsc=sorted(set(trsc));shuffled=np.array(allsc)[np.random.default_rng(371).permutation(len(allsc))];train_scenes=set(shuffled[10:])

def prepare(split,n,allowed,seed):
 r=np.random.default_rng(seed)
 with h5py.File(root/f'nav_waypoint8_{split}.h5','r') as f:
  offsets=np.asarray(f['ep_offset']);lengths=np.asarray(f['ep_len']);scene=np.asarray(f['scene_id'].asstr()[:])[offsets];valid=np.flatnonzero((lengths>=8)&np.isin(scene,list(allowed)));assert len(valid)>0
  eps=r.choice(valid,n,replace=True);ii=[];jj=[];ss=[]
  for e in eps:
   start=int(offsets[e]);length=int(lengths[e]);i=start+int(r.integers(0,length-5));maxd=min(12,start+length-1-i);steps=r.choice(np.arange(1,maxd+1),size=5,replace=maxd<5);ii.extend([i]*5);jj.extend((i+steps).tolist());ss.extend([scene[e]]*5)
  ii=np.array(ii);jj=np.array(jj);ss=np.array(ss);pos=np.asarray(f['position_world']);truth=np.linalg.norm(pos[ii]-pos[jj],axis=1);assert np.isfinite(truth).all();unique,idx=np.unique(np.r_[ii,jj],return_inverse=True);parts=[]
  for j in range(0,len(unique),64):
   pixels=torch.from_numpy(np.asarray(f['pixels'][unique[j:j+64]])).permute(0,3,1,2)
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=model.encode({'pixels':prep({'pixels':pixels})['pixels'].unsqueeze(1).cuda()})['emb'][:,0].float().cpu()
   assert torch.isfinite(z).all();parts.append(z)
  z=torch.cat(parts);n=len(ii);return z[idx[:n]],z[idx[n:]],truth,ss
with h5py.File(root/'nav_waypoint8_val.h5','r') as f: test_scenes=set(f['scene_id'].asstr()[:])
assert not set(allsc)&test_scenes
ta,tb,yt,ts=prepare('train',a.train_anchors,train_scenes,11);va,vb,yv,vs=prepare('val',a.test_anchors,test_scenes,13)
def feat(x,y):return torch.cat((x,y,abs(x-y),x*y),1)
x=feat(ta,tb);v=feat(va,vb);y=torch.tensor(yt,dtype=torch.float32);head=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.ReLU(),torch.nn.Linear(256,1),torch.nn.Softplus()).cuda();opt=torch.optim.AdamW(head.parameters(),lr=.0005);g=torch.Generator().manual_seed(43)
for epoch in range(20):
 for ix in torch.randperm(len(y),generator=g).split(128):
  pred=head(x[ix].cuda()).squeeze(1);loss=torch.nn.functional.mse_loss(pred,y[ix].cuda());opt.zero_grad();loss.backward();opt.step()
with torch.inference_mode():pred=head(v.cuda()).squeeze(1).cpu().numpy()
def metrics(pred,truth,sc):
 pred=np.asarray(pred);assert np.isfinite(pred).all();corr=[]
 for x,y in zip(pred.reshape(-1,5),truth.reshape(-1,5)):
  if np.ptp(x)>1e-9 and np.ptp(y)>1e-9:corr.append(spearmanr(x,y).statistic)
 return {'mae_m':float(np.mean(abs(pred-truth))),'pooled_rank':float(spearmanr(pred,truth).statistic) if np.ptp(pred)>1e-9 else None,'within_anchor_rank':float(np.mean(corr)) if corr else None,'per_scene_mae_m':{str(s):float(np.mean(abs(pred[sc==s]-truth[sc==s]))) for s in sorted(set(sc))}}
a1,b1=ta.numpy(),tb.numpy();a2,b2=va.numpy(),vb.numpy();tm=((a1-b1)**2).mean(1);vm=((a2-b2)**2).mean(1);coef=np.linalg.lstsq(np.stack((tm,np.ones_like(tm)),1),yt,rcond=None)[0];cos=1-(a2*b2).sum(1)/(np.linalg.norm(a2,axis=1)*np.linalg.norm(b2,axis=1)+1e-12)
result={'train_pairs':len(yt),'test_pairs':len(yv),'train_scenes':sorted(train_scenes),'test_scenes':sorted(test_scenes),'methods':{'selected_full_mlp':metrics(pred,yv,vs),'mse_linear_calibrated':metrics(vm*coef[0]+coef[1],yv,vs),'mean_baseline':metrics(np.full_like(yv,yt.mean()),yv,vs),'cosine_ranking':{'pooled_rank':float(spearmanr(cos,yv).statistic),'within_anchor_rank':float(np.nanmean([spearmanr(x,y).statistic if np.ptp(x)>1e-9 and np.ptp(y)>1e-9 else np.nan for x,y in zip(cos.reshape(-1,5),yv.reshape(-1,5))]))}},'note':'Exploratory test of selected head; encoder and head have not trained on validation scenes, but these scenes were inspected previously. One seed, same-trajectory clustered pairs, Euclidean not geodesic, no closed-loop claim.'}
a.output.parent.mkdir(parents=True,exist_ok=True);torch.save({'head':head.state_dict(),'input_dim':x.shape[1]},a.output.with_suffix('.pt'));a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2),flush=True)
