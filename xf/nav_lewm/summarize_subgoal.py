"""Paired analysis of final-goal vs privileged intermediate-goal candidate choices."""
import argparse,json
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();out=[]
 for path in a.inputs:
  d=json.loads(path.read_text())
  for e in d['episodes']:
   outcomes=e['outcomes'];n=len(outcomes);final=np.array([x['end_distance_m'] for x in outcomes]);sub=np.array([x['end_subgoal_distance_m'] for x in outcomes]);
   if n!=36 or len(e['models'])!=6:raise ValueError('invalid shared candidates or models')
   for name,m in e['models'].items():
    fs=np.asarray(m['predicted_goal_scores']);ss=np.asarray(m['predicted_subgoal_scores']);
    if fs.shape!=(n,) or ss.shape!=(n,) or not np.isfinite(fs).all() or not np.isfinite(ss).all():raise ValueError('invalid scores')
    i,j=int(fs.argmin()),int(ss.argmin());out.append({'scene':d['scene'],'episode':e['episode'],'model':name,'initial_final_distance':e['initial_distance_m'],'initial_subgoal_distance':e['initial_subgoal_distance_m'],'final_choice_final_m':float(final[i]),'subgoal_choice_final_m':float(final[j]),'final_choice_subgoal_m':float(sub[i]),'subgoal_choice_subgoal_m':float(sub[j]),'changed':i!=j})
 summary={};rng=np.random.default_rng(42)
 for scene in sorted({x['scene'] for x in out}):
  summary[scene]={}
  for kind in ('b1','baseline'):
   rows=[r for r in out if r['scene']==scene and ('_b1_' in r['model'])==(kind=='b1')];epids=sorted({r['episode'] for r in rows});pairs=[]
   for ep in epids:
    rr=[r for r in rows if r['episode']==ep]
    if len(rr)!=3:raise ValueError('expected 3 seeds per episode')
    pairs.append([np.mean([r[k] for r in rr]) for k in ('final_choice_final_m','subgoal_choice_final_m','final_choice_subgoal_m','subgoal_choice_subgoal_m','changed')])
   x=np.asarray(pairs); delta=x[:,1]-x[:,0];boot=np.mean(rng.choice(delta,(10000,len(delta)),replace=True),axis=1)
   summary[scene][kind]={'episodes':len(x),'final_distance_when_final_target':float(x[:,0].mean()),'final_distance_when_subgoal_target':float(x[:,1].mean()),'subgoal_distance_when_final_target':float(x[:,2].mean()),'subgoal_distance_when_subgoal_target':float(x[:,3].mean()),'changed_fraction_model_task':float(x[:,4].mean()),'paired_delta_final_distance':float(delta.mean()),'paired_episode_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist()}
 result={'summary':summary,'records':out,'note':'Subgoal image comes from the actual same-episode goal-generation trajectory; privileged oracle information, not an autonomous subgoal generator. Euclidean fixed-state 2-step candidate, filtered short-horizon tasks. Episode bootstrap conditional on scenes and seeds.'}
 if a.output.exists():raise FileExistsError(a.output)
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
