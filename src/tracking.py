from reference import Scene
import numpy as np
import torch
from torch import nn
WEIGHTS = {
    'rough_terrain': (1.10, .38, .32, .48),
    'obstacle': (1.12, .40, .22, .57),
    'stair_descent': (1.06, .41, .57, .49),
    'backward': (.73, .78, .16, .57),
    'start_stop': (.79, .88, .15, .51),
    'variable_speed': (.63, 1.01, .15, .53),
    'uphill': (.83, .54, .44, .48),
    'downhill': (.86, .54, .52, .48),
}


def network(outputs):
    return nn.Sequential(nn.Linear(519,256), nn.ELU(), nn.Linear(256,256), nn.ELU(),
                         nn.Linear(256,256), nn.ELU(), nn.Linear(256,outputs))


def normalization(scene):
    # Fixed scales shared across tasks. Their meanings do not change on transfer.
    model=scene.m
    q,v=scene.q[0],scene.v[0]
    ranges=model.actuator_lengthrange
    j=scene.joints
    leg=np.array([.35,.15,.2,.45,.24,.22,.38]*2)
    origin=np.r_[.93,q[3:7],q[j],np.zeros(20),np.full(80,.08),ranges.mean(1),
                 np.zeros(160),(scene.feet[0]-q[:3]).ravel(),0,0,.65,.65,
                 np.zeros(16+14),q[j],np.zeros(12),np.full(80,.08)]
    scale=np.r_[.085,.14,.14,.14,.14,leg,[.4,.65,.4,.9,.9,1.],np.full(14,2.6),
                np.full(80,.18),np.maximum(.03,(ranges[:,1]-ranges[:,0])*.35),
                np.full(80,.07),np.full(80,.35),np.tile([.08,.26,.15],4),
                .7,.7,.5,.5,.14,.22,.10,.25,.25,.25,np.full(10,.24),
                np.full(14,2.6),leg,np.tile([.09,.16,.095],4),np.full(80,.24)]
    assert origin.shape==scale.shape==(511,)
    return torch.tensor(origin,dtype=torch.float32),torch.tensor(scale,dtype=torch.float32)


class Actor(nn.Module):
    def __init__(self,scene):
        super().__init__()
        self.mlp=network(80)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(.04)
            self.mlp[-1].bias.fill_(.08)
        mean,std=normalization(scene)
        self.register_buffer('mean',mean)
        self.register_buffer('scale',std)

    @torch.no_grad()
    def import_walk(self,file):
        # Only load a trusted, user-supplied 511-input TorchScript walk baseline.
        with file.open('rb') as fp:
            source=torch.jit.load(fp,map_location='cpu').eval()
        params=source.mlp.state_dict()
        if params['0.weight'].shape!=(256,511):
            raise ValueError("直走模型需要 511 输入、80 输出的 ELU 网络")
        params['0.weight']=nn.functional.pad(params['0.weight'],(0,8))
        self.mlp.load_state_dict(params)
        norm=source.obs_normalizer
        self.mean.copy_(norm._mean.flatten())
        self.scale.copy_(norm._std.flatten()+float(norm.eps))
        if not torch.isfinite(self.scale).all() or (self.scale<=0).any():
            raise ValueError('归一化器无效')
        probe=self.mean.expand(2,-1).clone()
        probe[1]+=self.scale*.1
        if not torch.allclose(self(self.features(probe,torch.zeros(2,8))),source(probe),
                              rtol=2e-4,atol=2e-5):
            raise ValueError('直走策略的归一化或网络结构不兼容')

    def features(self,raw,extra):
        return torch.cat(((raw-self.mean)/self.scale,extra),1).nan_to_num().clamp(-8,8)

    def forward(self,x):
        return self.mlp(x)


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
        return self.actor.features(raw,self.extra[i])

    def reward(self,s,i,oldfeet,prev):
        # A small alive term plus bounded tracking rewards. No assistance forces.
        key=self.scene.key
        wf,ws,wz,wx=WEIGHTS[key]
        q,v=s.qpos,s.qvel
        target=self.q[i]
        err=q-target
        angle=4*(1-(q[:,3:7]*target[:,3:7]).sum(1).square()).clamp_min(0)
        dx,dy,dz=err[:,0],err[:,1],err[:,2]
        feet=self.actual_feet(s)
        delta=feet-self.feet[i]
        foot=delta.square().sum(2).mean(1)
        pose=err.index_select(1,self.k).square().mean(1)
        speed=(v[:,1]-self.v[i,1]).square()
        vertical=(v[:,2]-self.v[i,2]).square()
        slip=((feet[:,:,:2]-oldfeet[:,:,:2])**2).sum(2).reshape(-1,2,2).mean(2)
        slip=(slip*self.flags[i]*self.flags[i-1]).sum(1)
        stable=1/(1+angle/.065+dx.square()/.015+dz.square()/.011)
        r=(.30+stable+.53/(1+pose/.065)+wf/(1+foot/.007)
           +ws/(1+speed/.09)+wz/(1+vertical/.10)+wx/(1+dy.square()/.018)
           -.09*(slip/.000025).clamp_max(2)-.015*s.act.square().mean(1)
           -.012*(s.ctrl-prev).square().mean(1)-.06*(v[:,0].square()/.15).clamp_max(2))
        if key=='obstacle':
            a,b,h=self.scene.bar
            # Smooth marker-based clearance cost. Evaluation checks actual bar contacts.
            x=-feet[:,:,1].reshape(-1,2,2)
            near=(x.amax(2)>a-.025)&(x.amin(2)<b+.025)
            height=feet[:,:,2].reshape(-1,2,2).amin(2)-.042
            r-=.9*(near*((h+.012-height)/.055).clamp(0,1)).sum(1)
        elif key=='start_stop':
            r+=.55*self.extra[i,7]/(1+v[:,:3].square().sum(1)/.012)
        elif key in ('rough_terrain','uphill','downhill','stair_descent'):
            r+=.42/(1+delta[:,:,2].square().mean(1)/.0016)
        elif key=='variable_speed':
            r+=.32/(1+speed/.028)
        elif key=='backward':
            r-=.3*(-v[:,1]).clamp(0,1)
        failed=(~r.isfinite())|(dx.abs()>.32)|(dy.abs()>.44)|(dz.abs()>.27)|(
            angle>.92)|(v.abs().amax(1)>150)|(~v.isfinite().all(1))
        end=i>=self.scene.last
        reached=end&~failed&(dy.abs()<.18)&(dx.abs()<.19)&(dz.abs()<.15)
        return torch.where(failed,-2.0,r+3*reached.float()),failed|end,reached
