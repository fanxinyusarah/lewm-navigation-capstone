"""Summarize fixed-state paired outcomes by episode and seed, not pooled candidates."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def main():
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();all_results=[]
 for path in a.inputs:
  d=json.loads(path.read_text()); eps=d['episodes'];
  if not eps:raise ValueError('empty episode set')
  for ep in eps:
   n=len(ep['outcomes']); truth=np.array([x['end_distance_m'] for x in ep['outcomes']],float)
   if n!=36 or len(ep['models'])!=6 or not np.isfinite(truth).all():raise ValueError('invalid shared outcomes')
   for model,m in ep['models'].items():
    pred=np.asarray(m['predicted_goal_scores']);actual=np.asarray(m['actual_goal_scores']);err=np.asarray(m['prediction_mse']);copy=np.asarray(m['copy_mse'])
    if any(x.shape!=(n,) or not np.isfinite(x).all() for x in (pred,actual,err,copy)) or copy.sum()<=0:raise ValueError('invalid model values')
    rank=spearmanr(pred,truth).statistic; oracle_rank=spearmanr(actual,truth).statistic
    all_results.append({'scene':d['scene'],'episode':ep['episode'],'model':model,'predicted_pick_m':float(truth[np.argmin(pred)]),'actual_image_pick_m':float(truth[np.argmin(actual)]),'random_mean_m':float(truth.mean()),'oracle_m':float(truth.min()),'predicted_spearman':float(rank) if np.isfinite(rank) else None,'actual_spearman':float(oracle_rank) if np.isfinite(oracle_rank) else None,'pred_over_copy':float(err.sum()/copy.sum())})
 summary={}
 for scene in sorted({r['scene'] for r in all_results}):
  summary[scene]={}
  for kind in ('baseline','b1'):
   selected=[r for r in all_results if ('_b1_' in r['model'])==(kind=='b1')]; selected=[r for r in selected if r['scene']==scene]
   models=sorted({r['model'] for r in selected}); bymodel=[]
   for model in models:
    rows=[r for r in selected if r['model']==model]
    metrics={}
    for key in ('predicted_pick_m','actual_image_pick_m','random_mean_m','oracle_m','predicted_spearman','actual_spearman','pred_over_copy'):
     vals=[r[key] for r in rows if r[key] is not None];metrics[key]=float(np.mean(vals)) if vals else None
    bymodel.append({'model':model,'episodes':len(rows),'metrics':metrics})
   summary[scene][kind]=bymodel
 result={'summary':summary,'episode_records':all_results,'note':'Candidate outcomes shared across models. Per-episode then per-model means, not 36 independent episodes; Euclidean distance, filtered short goals. No closed-loop success or generalization benchmark.'}
 if a.output.exists():raise FileExistsError(a.output)
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
