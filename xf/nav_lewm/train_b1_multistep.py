"""Matched B1 experiments with optional autoregressive prediction losses."""
import torch
import train_own_b1_reps as training
from own_inverse_dynamics import inverse_loss
from multistep_objective import rollout_predictions, two_step_rollout_loss

def forward(module,batch,stage,cfg):
 if cfg.num_preds not in (2,4) or cfg.b1_rep!='xyt' or cfg.history_size!=3:
  raise ValueError('requires xyt, H=3 and 5- or 7-frame windows')
 batch['action']=torch.nan_to_num(batch['action'],0.)
 output=module.model.encode(batch);latent,actions=output['emb'],output['act_emb'];h=cfg.history_size
 if latent.shape[1]!=h+cfg.num_preds:raise ValueError('unexpected training window length')
 pred=module.model.predict(latent[:,:h],actions[:,:h]);target=latent[:,1:h+1]
 if pred.shape!=target.shape:raise ValueError('one-step target shape mismatch')
 one=(pred.float()-target.float()).square().mean()
 if cfg.num_preds==2:
  two,_,_=two_step_rollout_loss(module.model,latent,actions,h)
  rollout_losses={'rollout2_loss':two}
  auxiliary=two
 else:
  predictions=rollout_predictions(module.model,latent,actions,h,4)
  rollout_losses={}
  for step in (2,3,4):
   expected=latent[:,h+step-1:h+step]
   rollout_losses[f'rollout{step}_loss']=(predictions[step-1].float()-expected.float()).square().mean()
  if cfg.rollout_supervision=='second':
   auxiliary=rollout_losses['rollout2_loss']
  elif cfg.rollout_supervision=='through_fourth':
   auxiliary=torch.stack(list(rollout_losses.values())).mean()
  else:
   raise ValueError('unknown rollout supervision')
 reg=module.sigreg(latent[:,:h+2].transpose(0,1))
 inv=inverse_loss(module.inverse_head,latent[:,:h+1],batch['action'][:,:h+1])
 total=one+cfg.loss.sigreg.weight*reg+cfg.inverse_weight*inv+cfg.multistep_weight*auxiliary
 losses={'loss':total,'pred_loss':one,**rollout_losses,'sigreg_loss':reg,'inv_loss':inv}
 if not all(torch.isfinite(x).all() for x in losses.values()):raise ValueError('nonfinite loss')
 module.log_dict({f'{stage}/{k}':v.detach() for k,v in losses.items()},on_step=True,sync_dist=True)
 return {**output,**losses}

if __name__=='__main__':
 training.lewm_forward=forward
 training.run()
