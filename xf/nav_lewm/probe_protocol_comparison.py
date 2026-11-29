"""Frozen XYT latent probe and one-step action-shuffle protocol comparison.

Fit a ridge probe on train scenes, score on disjoint validation scenes. Compare
correct actions, shuffled last context action, and shuffled entire action
history on identical validation windows. Shuffled actions are controls, not
physically verified counterfactuals.
"""
import argparse
import json
from pathlib import Path
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from torch.utils.data import DataLoader, Subset
from utils import get_column_normalizer, get_img_preprocessor
from evaluate_b1_rep import ROOT, load

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-samples',type=int,default=4096);p.add_argument('--val-samples',type=int,default=1024)
    a=p.parse_args()
    if a.output.exists() or min(a.train_samples,a.val_samples)<32:raise ValueError('invalid sample count or existing output')
    root=ROOT/'xyt'
    train=load(root/'nav_waypoint8_train.h5',['pixels','action'])
    val=load(root/'nav_waypoint8_val.h5',['pixels','action'])
    transforms=spt.data.transforms.Compose(get_img_preprocessor(source='pixels',target='pixels',img_size=224),get_column_normalizer(train,'action','action'))
    train.transform=val.transform=transforms
    def loader(ds,n,seed):
        indexes=torch.randperm(len(ds),generator=torch.Generator().manual_seed(seed))[:n].tolist()
        return DataLoader(Subset(ds,indexes),batch_size=32,num_workers=4,pin_memory=True,drop_last=True)
    model=swm.wm.utils.load_pretrained(a.model).cuda().eval()
    def collect(ds,shuffle_audit):
        xs=[]; ys=[]; sums=torch.zeros(3,dtype=torch.float64); n=0; distinct=0
        with torch.inference_mode():
            for batch in ds:
                batch={k:v.cuda(non_blocking=True) for k,v in batch.items()}
                batch['action']=torch.nan_to_num(batch['action'],0.)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    encoded=model.encode(batch); z=encoded['emb']; acts=batch['action']
                    x=torch.cat((z[:,2],z[:,3]),dim=-1); target=acts[:,2]
                    xs.append(x.float().cpu());ys.append(target.float().cpu())
                    if shuffle_audit:
                        alt=acts.roll(1,0);future=acts.clone();future[:,2]=alt[:,2]
                        distinct+=(future[:,2]-acts[:,2]).abs().amax(-1).gt(1e-6).sum().item()
                        for i,act in enumerate((acts,future,alt)):
                            pred=model.predict(z[:,:3],model.action_encoder(act)[:,:3])[:,-1].float()
                            sums[i]+=(pred-z[:,3].float()).square().mean(-1).sum().item()
                n+=len(z)
        return torch.cat(xs).double(),torch.cat(ys).double(),(sums/n).tolist(),n,distinct
    xtr,ytr,_,nt,_=collect(loader(train,a.train_samples,100),False)
    xv,yv,mse,nv,distinct=collect(loader(val,a.val_samples,42),True)
    mean=xtr.mean(0);sd=xtr.std(0).clamp_min(1e-6);ym=ytr.mean(0)
    xt=(xtr-mean)/sd;xx=(xv-mean)/sd;reg=0.01
    weight=torch.linalg.solve(xt.T@xt+reg*len(xt)*torch.eye(xt.shape[1],dtype=xt.dtype),xt.T@(ytr-ym))
    pred=xx@weight+ym;denom=((yv-yv.mean(0))**2).sum(0).clamp_min(1e-12)
    r2=(1-((pred-yv)**2).sum(0)/denom).tolist()
    train_pred=xt@weight+ym
    train_r2=(1-((train_pred-ytr)**2).sum(0)/((ytr-ytr.mean(0))**2).sum(0).clamp_min(1e-12)).tolist()
    # Diagnostic close to teammate's split method: validation windows are
    # randomly sampled and divided in half; overlapping episodes may leak.
    half=len(xv)//2; xfit=xv[:half]; yfit=yv[:half]; xhold=xv[half:]; yhold=yv[half:]
    vm=xfit.mean(0); vs=xfit.std(0).clamp_min(1e-6); vy=yfit.mean(0)
    va=(xfit-vm)/vs; vb=(xhold-vm)/vs
    vw=torch.linalg.solve(va.T@va+reg*len(va)*torch.eye(va.shape[1],dtype=va.dtype),va.T@(yfit-vy))
    vpred=vb@vw+vy
    within_r2=(1-((vpred-yhold)**2).sum(0)/((yhold-yhold.mean(0))**2).sum(0).clamp_min(1e-12)).tolist()
    result={'model':a.model,'train_samples':nt,'validation_samples':nv,'probe_target':'train-normalized action [forward,left,yaw]',
            'probe_ridge_lambda':reg,'probe_val_r2':r2, 'probe_train_r2':train_r2,
            'probe_within_validation_half_split_r2':within_r2,
            'one_step_mse':dict(zip(['matched','future_only_shuffled','all_history_shuffled'],mse)),
            'relative_mse_increase':{'future_only':mse[1]/mse[0]-1,'all_history':mse[2]/mse[0]-1},
            'future_action_distinct_fraction':distinct/nv,
            'note':'Cross-scene probe fit on training scenes, evaluated on disjoint validation scenes. Within-validation split can share trajectory windows across halves and is not a held-out-scene metric. One-step shuffles are within-batch roll, not necessarily physically feasible counterfactuals; no navigation success claim.'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
