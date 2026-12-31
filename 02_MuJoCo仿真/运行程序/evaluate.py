"""CPU MuJoCo rollouts. No reference pose writes after reset."""
from types import SimpleNamespace

import numpy as np
import torch
import mujoco as mj

from reference import Tracking

STATE = ('qpos','qvel','ctrl','act','site_xpos','actuator_length',
         'actuator_velocity','actuator_force')


def cpu_state(d):
    return SimpleNamespace(**{
        name:torch.from_numpy(np.asarray(getattr(d,name),dtype=np.float32))[None]
        for name in STATE
    })


class Contacts:
    def __init__(self,scene):
        self.scene=scene
        self.ground={scene.m.geom(f'surface{i}').id:i for i in range(len(scene.ground))}
        self.feet={scene.m.body(f'{name}_{side}').id for name in ('talus','calcn','toes') for side in 'rl'}
        self.touched=set()
        self.bar=False
        self.hit_index=None
        self.bar_id=scene.m.geom('surface1').id if scene.key=='obstacle' else -1

    def update(self,d,i):
        for c in d.contact:
            if c.dist>0.0005:
                continue
            a,b=sorted(c.geom)
            if a not in self.ground:
                continue
            if a==self.bar_id:
                self.bar=True
                if self.hit_index is None:self.hit_index=i
                continue
            if int(self.scene.m.geom_bodyid[b]) not in self.feet:
                continue
            j=self.ground[a]
            start,end,za,zb,_=self.scene.ground[j]
            height=za+(-c.pos[1]-start)*(zb-za)/(end-start)
            # Do not count a toe brushing a vertical riser as a landing.
            if abs(c.frame[2])>.65 and abs(c.pos[2]-height)<.018:
                self.touched.add(j)


def assess(scene,begin,Q,V,feet,contacts,reason=None):
    """Count completion separately from task-specific checks and from reward."""
    end=begin+len(Q)-1
    key=scene.key
    target=scene.q[begin:end+1]
    elapsed=scene.t[begin:end+1]
    s=-Q[:,1]
    ref_s=-target[:,1]
    delta=Q[-1,:3]-scene.q[-1,:3]
    finish=(end==scene.last and abs(delta[0])<.19 and abs(delta[1])<.18 and abs(delta[2])<.15)
    progress=float(np.clip(scene.sign*(s[-1]-s[0])/(abs(scene.q[-1,1]-scene.q[begin,1])+1e-8),0,1))
    def point(a):
        return float(s[min(max(int(round(a*100))-begin,0),len(s)-1)])
    def speed(a,b):
        return round((point(b)-point(a))/(b-a),4)
    check={}
    if not np.isfinite(Q).all() or not np.isfinite(V).all():
        raise FloatingPointError('CPU rollout contains NaN/Inf')
    if reason is None and not finish:reason='missed_finish'
    if key=='obstacle':
        check['hit_bar']=contacts.bar
        check['first_hit_s']=None if contacts.hit_index is None else contacts.hit_index*.01
        if contacts.bar:reason='hit_bar'
        if reason is None and not np.all(-feet[:,1]>scene.bar[1]+.03):reason='behind_bar'
    elif key in ('rough_terrain','stair_descent','uphill','downhill'):
        check['missing_surfaces']=sorted(set(range(len(scene.ground)))-contacts.touched)
        if reason is None and check['missing_surfaces']:reason='missed_surface'
        if key=='stair_descent':
            check['steps_down']=len(contacts.touched-{0})
            if reason is None and not np.all(-feet[:,1]>scene.ground[-1,0]):reason='not_down'
        elif key in ('uphill','downhill'):
            change=float(Q[-1,2]-Q[0,2])
            check['height_change_m']=round(change,4)
            if reason is None and change*(1 if key=='uphill' else -1)<.22:reason='missed_grade'
    elif key=='backward':
        mask=scene.v[begin:end+1,1]>.22
        ratio=float(np.mean(V[mask,1]>0)) if mask.any() else 0.
        check['backward_fraction']=round(ratio,3)
        if reason is None and (ratio<.75 or s[-1]-s[0]>-2.50):reason='wrong_direction'
    elif key=='start_stop':
        plateau=(elapsed>=5.5)&(elapsed<=6.55)
        drift=float(np.ptp(s[plateau])) if plateau.any() else None
        still=float(np.mean(np.abs(V[plateau,1]))) if plateau.any() else None
        check.update(stop_drift_m=drift,stop_mean_abs_speed=still,
                     before_m=round(point(5.5)-point(1.),3),after_m=round(point(10.9)-point(6.55),3))
        if reason is None and (drift is None or drift>.11 or still>.18):reason='did_not_stop'
        if reason is None and min(check['before_m'],check['after_m'])<1.35:reason='did_not_restart'
        if reason is None and np.mean(np.abs(V[-36:,1]))>.2:reason='rolling_finish'
    elif key=='variable_speed':
        speeds=[speed(1.3,2.9),speed(5.3,7.1),speed(8.9,10.1)]
        check['speed_windows_m_s']=speeds
        if reason is None and (speeds[1]-max(speeds[0],speeds[2])<.18 or min(speeds)<.13):
            reason='speed_not_matched'
    return dict(start_index=begin,duration_s=round((end-begin)*.01,2),progress=progress,
                last_position_m=round(float(s[-1]),3),final_error_m=round(float(np.linalg.norm(delta)),4),
                path_rmse_m=round(float(np.mean((s-ref_s)**2)**.5),4),
                touched=sorted(contacts.touched),checks=check,success=reason is None,
                outcome=reason or 'complete')


def trial_inputs(heldout,count,seed):
    if heldout:
        # A separate set of starts and small initial lateral/speed variations.
        rng=np.random.default_rng(seed)
        return [(int(i),float(rng.uniform(-.012,.012)),float(rng.uniform(-.035,.035)))
                for i in rng.choice([j for j in range(100) if j not in FIXED],count,replace=False)]
    return [(i,0.,0.) for i in FIXED[:count]]


FIXED=(0,27,48,63,74,80,88,96)


@torch.inference_mode()
def rollout(task,begin,xoffset,velocity):
    scene=task.scene
    m=scene.m
    d=mj.MjData(m)
    d.qpos[:]=scene.q[begin]
    d.qpos[0]+=xoffset
    d.qvel[:]=scene.v[begin]
    d.qvel[1]+=velocity
    d.act[:]=d.ctrl[:]=.08
    mj.mj_forward(m,d)
    hits=Contacts(scene)
    hits.update(d,begin)
    poses=[d.qpos.copy()]
    velocities=[d.qvel.copy()]
    reason=None
    idx=torch.arange(scene.last+1)
    for i in range(begin,scene.last):
        x=task.obs(cpu_state(d),idx[i:i+1])
        action=task.actor(x)[0].clamp(0,1).numpy()
        if not np.isfinite(action).all():
            raise FloatingPointError("policy produced non-finite controls")
        d.ctrl[:]=action
        if scene.key=='obstacle' and abs(-d.qpos[1]-scene.bar[0])<.85:
            for _ in range(10):
                mj.mj_step(m,d)
                hits.update(d,i+1)
        else:
            mj.mj_step(m,d,10)
        mj.mj_forward(m,d)
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or any(w.number for w in d.warning):
            reason='physics_warning'
            break
        hits.update(d,i+1)
        poses.append(d.qpos.copy())
        velocities.append(d.qvel.copy())
        err=np.abs(d.qpos[:3]-scene.q[i+1,:3])
        angle=4*(1-float(d.qpos[3:7]@scene.q[i+1,3:7])**2)
        if err[2]>.27 or angle>.92:
            reason='fall'
        elif err[0]>.32 or err[1]>.44:
            reason='off_track'
        elif abs(d.qvel).max()>150:
            reason='unstable'
        if reason:break
    q,v=np.asarray(poses),np.asarray(velocities)
    result=assess(scene,begin,q,v,d.site_xpos[scene.sites],hits,reason)
    result.update(x_offset_m=xoffset,velocity_offset_m_s=velocity)
    return result,q,v
