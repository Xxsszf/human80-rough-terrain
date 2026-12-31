from pathlib import Path
from hashlib import sha256
import math
import numpy as np
import torch
import mujoco as mj
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'01_最终训练模型'
DIRS={'rough_terrain': '10_人体肌肉崎岖地面策略'}
def build(objects):
    if not (HERE/'model/human.xml').exists():
        from external_model import build as external
        return external(objects)
    xml=(HERE/'model/human.xml').read_text(encoding='utf8').replace('<worldbody>','<worldbody>'+objects)
    assets={f.name:f.read_bytes() for f in (HERE/'model/assets').iterdir() if f.suffix in ('.xml','.stl')}
    return mj.MjModel.from_xml_string(xml,assets=assets)
def boxes(g):
    result=[]
    for i,(a,b,z,y,typ) in enumerate(g):
        pitch=-math.atan2(y-z,b-a)
        half=.05 if typ==4 else .42
        result.append([0,-.5*(a+b)+half*math.sin(pitch),.5*(z+y)-half*math.cos(pitch),
                       .56 if typ==4 else 1.08 if typ else 6,math.hypot(b-a,y-z)/2,half,pitch,typ])
    return np.array(result)
def terrain(g):
    return ''.join(f'<geom name="surface{i}" type="box" pos="{x} {y} {z}" size="{w} {l} {h}" euler="{p} 0 0"/>' for i,(x,y,z,w,l,h,p,typ) in enumerate(boxes(g)))
SIDES = ('r','l')
MARKERS = ('CAL_r','TOE_r','CAL_l','TOE_l')
LEGS = ('hip_flexion','hip_adduction','hip_rotation','knee_angle',
        'ankle_angle','subtalar_angle','mtp_angle')
# Relative emphasis for planted feet, forward speed, vertical velocity, position.
class Scene:
    def __init__(self, key):
        self.key = key
        file = ROOT/DIRS[key]/'training_reference.npz'
        with np.load(file, allow_pickle=False) as a:
            raw, vel, tm, flag, g = (a[k] for k in ('qpos','qvel','time','contacts','ground'))
            assert int(a['fps']) == 50 and np.allclose(np.diff(tm),.02)
            assert np.allclose(boxes(g),a['boxes'])
        self.ground = g
        self.m = m = build(terrain(g))
        if (m.nq,m.nv,m.nu,m.na,m.opt.timestep) != (35,34,80,80,.001):
            raise ValueError('人体模型与运动轨迹不匹配')
        if not all(np.isfinite(x).all() for x in (raw,vel,tm,g)):
            raise ValueError('轨迹包含非有限数')
        self.fingerprint = sha256(file.read_bytes()+m.body_mass.tobytes()+
                                  m.jnt_range.tobytes()+m.actuator_gainprm.tobytes()).hexdigest()
        self.sites = [m.site(n).id for n in MARKERS]
        self.joints = np.array([m.joint(f'{j}_{s}').qposadr[0] for s in SIDES for j in LEGS])
        self.last = 2*(len(raw)-1)
        self.t = np.arange(self.last+1)*.01
        def interleave(x):
            y = np.empty((self.last+1,x.shape[1]),dtype=np.float64)
            y[::2] = x
            y[1::2] = .5*(x[:-1]+x[1:])
            return y
        if tm[0] != 0 or np.any((raw[:-1,3:7]*raw[1:,3:7]).sum(1)<0):
            raise ValueError('四元数或时间轴不连续')
        self.q, self.v = interleave(raw), interleave(vel)
        self.q[:,3:7] /= np.linalg.norm(self.q[:,3:7],axis=1,keepdims=True)
        data = mj.MjData(m)
        self.feet = np.empty((self.last+1,4,3))
        for i,pose in enumerate(self.q):
            data.qpos[:] = pose
            mj.mj_fwdPosition(m,data)
            self.feet[i] = data.site_xpos[self.sites]
        self.flags = flags = flag[np.arange(self.last+1)//2].astype(float)
        # Increase phase by half a cycle for each swing; hold during a long stop.
        moving = flags.sum(1)<1.5
        starts = np.flatnonzero(moving & ~np.r_[False,moving[:-1]])
        ends = np.flatnonzero(moving & ~np.r_[moving[1:],False])
        angle = np.zeros(len(flags))
        for j,(a,b) in enumerate(zip(starts,ends)):
            angle[a:b+1] = np.linspace(j,j+1,b-a+1)*math.pi
            angle[b+1:] = (j+1)*math.pi
        self.phase = np.c_[np.sin(angle),np.cos(angle),flags]
        self.sign = -1 if key=='backward' else 1
        # Terrain positions are along -Y in metres. Keep obstacle separate from ground.
        def elevation(s):
            out = np.zeros_like(s)
            for a,b,z0,z1,kind in g:
                if kind != 4:
                    out = np.where((s>=a)&(s<b),z0+(s-a)*(z1-z0)/(b-a),out)
            return out
        s = -self.q[:,1]
        self.base = elevation(s)
        ahead = np.minimum(np.arange(self.last+1)+35,self.last)
        f = s[:,None]+self.sign*np.array([.12,.32,.58])
        relative = elevation(f) - self.base[:,None]
        cue = np.zeros_like(s)
        if key=='start_stop':
            cue = (np.abs(self.v[:,1])<.04).astype(float)
        self.extra = np.c_[2*self.t/self.t[-1]-1, -self.v[:,1],
                           -self.v[ahead,1], (self.q[ahead,2]-self.q[:,2])*7, relative*8, cue]
        assert self.extra.shape==(self.last+1,8)


class Tracking:
    def __init__(self,scene,actor,device):
        self.scene=scene
        self.actor=actor
        self.device=device
        for name in ('q','v','feet','base','phase','extra','flags'):
            setattr(self,name,torch.as_tensor(getattr(scene,name),dtype=torch.float32,device=device))
        self.j=torch.as_tensor(scene.joints,dtype=torch.long,device=device)
        self.k=self.j[[0,1,2,3,4,7,8,9,10,11]]
        self.vj=self.j-1
        self.sid=torch.tensor(scene.sites,device=device)

    def actual_feet(self,s):
        return s.site_xpos.index_select(1,self.sid)

    def obs(self,s,i):
        goal=self.q[i]
        q,v=s.qpos,s.qvel
        diff=goal-q
        a,b=q[:,3:7],goal[:,3:7]
        rot=2*(a[:,:1]*b[:,1:]-b[:,:1]*a[:,1:]-torch.linalg.cross(a[:,1:],b[:,1:]))
        feet=self.actual_feet(s)
        future=self.q[(i+15).clamp_max(self.scene.last)]
        raw=torch.cat(((q[:,2]-self.base[i])[:,None],a,q.index_select(1,self.j),
            v[:,:6],v.index_select(1,self.vj),s.act,s.actuator_length,
            s.actuator_velocity*.1,s.actuator_force*.001,(feet-q[:,None,:3]).flatten(1),
            self.phase[i],diff[:,:3],rot,diff.index_select(1,self.k),
            self.v[i].index_select(1,self.vj),future.index_select(1,self.j),
            (self.feet[i]-feet).flatten(1),s.ctrl),1)
        return torch.cat((raw,self.extra[i]),1)
