from evaluate import trial_inputs,rollout
from tracking import Tracking
import numpy as np

def evaluate(scene,actor,cfg,heldout=False,interrupt=None):
    count=cfg['heldout_trials'] if heldout else cfg['max_validation_trials']
    cases=trial_inputs(heldout,count,cfg['seed']+1701)
    task=Tracking(scene,actor,'cpu')
    outcomes=[]
    demo=None
    for case in cases:
        if interrupt and interrupt():
            raise InterruptedError("收到停止请求")
        row,q,v=rollout(task,*case)
        outcomes.append(row)
        if demo is None:demo=(q,v)
    count_ok=sum(row['success'] for row in outcomes)
    # Completion count dominates. Among ties prefer the standard start then tracking.
    rank=[int(count_ok),int(outcomes[0]['success']),round(float(np.mean(
        [r['progress']-.2*r['path_rmse_m']+.04*len(r['touched']) for r in outcomes])),6)]
    passed=not heldout and count_ok>=cfg['pass_count'] and outcomes[0]['success']
    return dict(task=scene.key,split='heldout' if heldout else 'selection',
                passed=passed if not heldout else None,successes=count_ok,trials=count,
                rank=rank if not heldout else None,episodes=outcomes),demo
