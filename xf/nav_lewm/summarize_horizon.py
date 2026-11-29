"""Fixed-start horizon comparison, per-episode and seed; no closed-loop claims."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

def main():
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();records=[]
 for path in a.inputs:
  d=json.loads(path.read_text())
  for e in d['episodes']:
   if len(e['models'])!=6: raise ValueError('expected six models')
   for h in ('2','4'):
    candidates=e['outcomes'][h];truth=np.array([x['end_distance_m'] for x in candidates],float)
    if truth.shape!=(36,) or not np.isfinite(truth).all():raise ValueError('invalid truth')
    for model,steps in e['models'].items():
     m=steps[h];pred=np.asarray(m['predicted_goal_scores']);real=np.asarray(m['actual_goal_scores']);err=np.asarray(m['prediction_mse']);copy=np.asarray(m['copy_mse'])
     if any(x.shape!=(36,) or not np.isfinite(x).all() for x in (pred,real,err,copy)) or copy.sum()<=0:raise ValueError('invalid prediction')
     rank=spearmanr(pred,truth).statistic
     records.append({'scene':d['scene'],'episode':e['episode'],'model':model,'horizon':int(h),'initial_distance':e['initial_distance_m'],'selected_m':float(truth[pred.argmin()]),'true_image_selected_m':float(truth[real.argmin()]),'random_mean_m':float(truth.mean()),'oracle_m':float(truth.min()),'rank':float(rank) if np.isfinite(rank) else None,'pred_over_copy':float(err.sum()/copy.sum())})
 summary={}
 for scene in sorted({x['scene'] for x in records}):
  summary[scene]={}
  for kind in ('b1','baseline'):
   summary[scene][kind]={}
   for h in (2,4):
    rows=[r for r in records if r['scene']==scene and ('_b1_' in r['model'])==(kind=='b1') and r['horizon']==h]; models=sorted({r['model'] for r in rows}); results=[]
    for model in models:
     r=[x for x in rows if x['model']==model]; m={}
     for key in ('selected_m','true_image_selected_m','random_mean_m','oracle_m','rank','pred_over_copy'):
      vals=[x[key] for x in r if x[key] is not None];m[key]=float(np.mean(vals)) if vals else None
     gap=m['random_mean_m']-m['oracle_m'];m['fraction_gap_closed']=float((m['random_mean_m']-m['selected_m'])/gap) if gap>1e-8 else None
     results.append({'model':model,'episodes':len(r),'metrics':m})
    summary[scene][kind][str(h)]=results
 result={'summary':summary,'records':records,'note':'Four-step sequences repeat each two-step candidate; 36 per horizon. Random and best candidate baselines differ by horizon. Fixed-state short obstacle-filtered tasks; Euclidean distance; no closed-loop claim.'}
 if a.output.exists():raise FileExistsError(a.output)
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
