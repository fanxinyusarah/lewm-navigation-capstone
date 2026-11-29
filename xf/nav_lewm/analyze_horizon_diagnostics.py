"""Per-episode paired horizon diagnostics for B1 on shared candidate outcomes."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

def main():
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();summary={};rng=np.random.default_rng(42)
 for path in a.inputs:
  d=json.loads(path.read_text());g=defaultdict(list)
  for e in d['episodes']:
   for h in ('2','4'):
    candidates=e['outcomes'][h];truth=np.array([c['end_distance_m'] for c in candidates]);assert len(candidates)==36 and np.isfinite(truth).all()
    shortened=np.array([any(np.hypot(r[0],r[1]) < nominal[0]-.03 for nominal,r in zip(c['nominal'],c['realized'])) for c in candidates])
    values=[]
    for name,hs in e['models'].items():
     if '_b1_' not in name:continue
     m=hs[h];pred=np.asarray(m['predicted_goal_scores']);actual=np.asarray(m['actual_goal_scores']);err=np.asarray(m['prediction_mse']);copy=np.asarray(m['copy_mse'])
     if any(x.shape!=(36,) or not np.isfinite(x).all() for x in (pred,actual,err,copy)) or copy.sum()<=0:raise ValueError('invalid scores')
     values.append([spearmanr(pred,truth).statistic,spearmanr(actual,truth).statistic,spearmanr(pred,actual).statistic,err.sum()/copy.sum()])
    if len(values)!=3 or not np.isfinite(values).all():raise ValueError('expected three finite B1 seeds')
    g[int(h)].append({'episode':e['episode'],'mean_metrics':np.mean(values,axis=0).tolist(),'fraction_shortened_candidates':float(shortened.mean())})
  if len(g[2])!=20 or len(g[4])!=20:raise ValueError('expected 20 episodes per horizon')
  result={}
  for h in (2,4):
   x=np.array([z['mean_metrics'] for z in g[h]]);result[str(h)]={'mean_predicted_vs_distance_rank':float(x[:,0].mean()),'mean_actual_vs_distance_rank':float(x[:,1].mean()),'mean_predicted_vs_actual_rank':float(x[:,2].mean()),'mean_prediction_to_copy_ratio':float(x[:,3].mean()),'fraction_candidates_any_step_shortened':float(np.mean([z['fraction_shortened_candidates'] for z in g[h]]))}
  x2=np.array([z['mean_metrics'] for z in g[2]]);x4=np.array([z['mean_metrics'] for z in g[4]]);delta=x4[:,2]-x2[:,2];boot=np.mean(rng.choice(delta,(10000,len(delta)),replace=True),axis=1)
  result['paired_change_4_minus_2_predicted_actual_rank']={'mean':float(delta.mean()),'episode_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist()};summary[d['scene']]=result
 if a.output.exists():raise FileExistsError(a.output)
 a.output.write_text(json.dumps({'summary':summary,'note':'A candidate is shortened if any nominal step loses >3 cm planar displacement. It is an execution mismatch proxy, not a confirmed collision. Within-decision Spearman averaged across 3 seeds then episodes. Bootstrap resamples episodes within scene only. Four-step action sequences repeat two-step pattern.'},indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
