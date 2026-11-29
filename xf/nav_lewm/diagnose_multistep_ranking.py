"""Diagnose fixed-state candidate rankings, clustered by task and model seed."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs/multistep_planning_20261116'
data_out = {}
for job in (23314962, 23314964):
    data = json.loads((OUT / f'own_multistep_plan_{job}.json').read_text())
    scene = data['scene']
    data_out[scene] = {}
    for h in ('2', '4'):
        data_out[scene][h] = {}
        for group in ('control', 'rollout'):
            rows = []
            for ep in data['episodes']:
                truth = np.array([o['end_distance_m'] for o in ep['outcomes'][h]])
                models = [(n, v[h]) for n, v in ep['models'].items() if f'_rollout2_{group}_' in n]
                assert len(models) == 3
                task_rows = []
                for _, v in models:
                    p = np.array(v['predicted_goal_scores'])
                    a = np.array(v['actual_goal_scores'])
                    err = np.array(v['prediction_mse'])
                    copy = np.array(v['copy_mse'])
                    assert all(np.isfinite(x).all() and x.shape == (36,) for x in (truth,p,a,err,copy))
                    # A constant rank has no meaningful Spearman value.
                    corr = lambda x,y: float(spearmanr(x,y).statistic) if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
                    chosen, actual_best = np.argmin(p), np.argmin(a)
                    task_rows.append([corr(p,a), corr(a,truth), corr(p,truth),
                                      truth[chosen]-truth[actual_best], truth[actual_best]-truth.min(),
                                      truth[chosen]-truth.mean(), err.mean()/copy.mean(),
                                      err[chosen]/copy[chosen] if copy[chosen] else np.nan,
                                      int(chosen == actual_best)])
                rows.append(np.nanmean(task_rows,axis=0))
            arr=np.array(rows)
            labels=['predicted_vs_actual_image_rank','actual_image_vs_distance_rank',
                    'predicted_vs_distance_rank','selected_minus_true_image_selected_m',
                    'true_image_selected_minus_oracle_m','selected_minus_random_m',
                    'mean_prediction_over_copy_mse','selected_prediction_over_copy_mse',
                    'selected_same_as_true_image_fraction']
            result={k:float(v) for k,v in zip(labels,np.nanmean(arr,axis=0))}
            rng=np.random.default_rng(42)
            for index in (3,5):
                boot=arr[rng.integers(0,len(arr),size=(10000,len(arr))),index].mean(axis=1)
                result[labels[index]+'_95ci']=np.quantile(boot,[.025,.975]).tolist()
            data_out[scene][h][group]=result
(OUT/'ranking_diagnostics.json').write_text(json.dumps(data_out,indent=2)+'\n')
print(json.dumps(data_out,indent=2))
