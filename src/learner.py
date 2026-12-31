"""Batched on-policy muscle control. Constructed only by an explicit launch."""
import math
import os
import numpy as np
import torch
import mujoco as mj
from torch import nn
from tracking import network, Tracking

GAMMA=.994
LAMBDA=.95


class Simulator:
    def __init__(self,scene,n):
        import warp as wp
        import mujoco_warp as mw
        wp.config.quiet=True
        wp.init()
        wp.set_device("cuda:0")
        self.stream=wp.stream_from_torch(torch.cuda.current_stream())
        d=mj.MjData(scene.m)
        d.qpos[:]=scene.q[0]
        d.act[:]=d.ctrl[:]=.08
        mj.mj_forward(scene.m,d)
        self.model=mw.put_model(scene.m)
        self.data=mw.put_data(scene.m,d,nworld=n,nconmax=32,njmax=160)
        for field in ('qpos','qvel','act','ctrl','site_xpos','actuator_length',
                      'actuator_velocity','actuator_force','qacc_warmstart','time'):
            setattr(self,field,wp.to_torch(getattr(self.data,field)))
        self.graphs={}
        with wp.ScopedStream(self.stream):
            for name,fn in (('step',mw.step),('forward',mw.forward)):
                fn(self.model,self.data)
                with wp.ScopedCapture() as cap:
                    fn(self.model,self.data)
                self.graphs[name]=cap.graph
        self.launch=wp.capture_launch

    def advance(self):
        for _ in range(10):
            self.launch(self.graphs['step'],stream=self.stream)
        self.forward()

    def forward(self):
        self.launch(self.graphs['forward'],stream=self.stream)


def gae(values,rewards,done,bootstrap):
    adv=torch.empty_like(rewards)
    residual=0.
    for j in reversed(range(len(rewards))):
        residual=(rewards[j]-values[j]+GAMMA*(1-done[j])*
                  (bootstrap+LAMBDA*residual))
        adv[j].copy_(residual)
        bootstrap=values[j]
    return adv


def policy_loss(current,old,noise,advantage,sigma):
    # Score the underlying Gaussian sample, before clipping excitations to [0,1].
    shift=(current-old)/sigma
    kl=.5*shift.square().sum(1)
    ratio=((shift*noise).sum(1)-kl).clamp(-9,9).exp()
    loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
    return loss,kl.detach().mean()


class Learner:
    def __init__(self,scene,actor,profile,n,resume):
        self.scene=scene
        self.n=n
        self.h=profile['rollout']
        self.batch=min(profile['minibatch'],n*8)
        self.epochs=profile['ppo_epochs']
        self.actor=actor.to("cuda")
        self.critic=network(1).to("cuda")
        self.lr=1.2e-5
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=self.lr,fused=True)
        self.critic_opt=torch.optim.Adam(self.critic.parameters(),lr=.0006,fused=True)
        self.update=self.steps=0
        if resume:
            self.critic.load_state_dict(resume['critic'])
            self.actor_opt.load_state_dict(resume['actor_opt'])
            self.critic_opt.load_state_dict(resume['critic_opt'])
            self.update,self.steps,self.lr=resume['update'],resume['steps'],resume['lr']
        self.task=Tracking(scene,self.actor,'cuda')
        # Bound the number of outstanding Warp graph launches on WDDM.
        self.bounded_stream = scene.key=='backward' or os.getenv('MOTION_LAB_RECOVERY')=='1'
        torch.cuda.synchronize()
        self.sim=Simulator(scene,n)
        torch.cuda.synchronize()
        self.i=torch.zeros(n,device='cuda',dtype=torch.long)
        self.age=self.i.clone()
        self.start=self.i.clone()
        def buf(*extra):
            return torch.empty(self.h,n,*extra,device='cuda')
        self.x,self.mu,self.eps=buf(519),buf(80),buf(80)
        self.value,self.rew,self.done=buf(),buf(),buf()
        self.reset(self.i==0)

    @torch.no_grad()
    def reset(self,mask):
        # Batched masked reset avoids synchronizing on a variable number of ids.
        sim,task=self.sim,self.task
        coin=torch.rand(self.n,device='cuda')
        target=torch.randint(0,self.scene.last-80,(self.n,),device='cuda')
        near=torch.randint(0,100,(self.n,),device='cuda')
        target=torch.where(coin<.30,near,target)
        target=torch.where(coin<.09,0,target)
        self.start.copy_(torch.where(mask,target,self.start))
        self.i.copy_(torch.where(mask,target,self.i))
        self.age.masked_fill_(mask,0)
        sim.time.masked_fill_(mask,0.)
        q=task.q[self.i]
        v=task.v[self.i]
        jitter=torch.rand(self.n,2,device='cuda')-.5
        q[:,0]+=jitter[:,0]*.022
        v[:,1]+=jitter[:,1]*.065
        for field,initial in [(sim.qpos,q),(sim.qvel,v),(sim.act,.08),
                              (sim.ctrl,.08),(sim.qacc_warmstart,0.)]:
            field.copy_(torch.where(mask[:,None],initial,field))
        sim.forward()

    @torch.no_grad()
    def collect(self,sigma):
        s,t=self.sim,self.task
        counts=torch.zeros(5,device='cuda')
        for j in range(self.h):
            self.x[j].copy_(t.obs(s,self.i))
            self.mu[j].copy_(self.actor(self.x[j]))
            self.value[j].copy_(self.critic(self.x[j]).flatten())
            self.eps[j].normal_()
            prev=s.ctrl.clone()
            feet=t.actual_feet(s)
            s.ctrl.copy_((self.mu[j]+sigma*self.eps[j]).clamp(0.,1.))
            s.advance()
            self.i.add_(1)
            self.age.add_(1)
            r,done,reach=t.reward(s,self.i,feet,prev)
            self.rew[j].copy_(r)
            self.done[j].copy_(done)
            origin=self.start<100
            counts+=torch.stack((done.sum(),(done*self.age).sum(),(done&origin).sum(),
                                (reach&origin).sum(),(~s.qpos.isfinite().all(1)).sum()))
            self.reset(done)
            if self.bounded_stream and (j+1)%4==0:
                torch.cuda.current_stream().synchronize()
        tail=self.critic(t.obs(s,self.i)).flatten()
        advantage=gae(self.value,self.rew,self.done,tail)
        returns=(advantage+self.value).flatten()
        weight=(advantage.flatten()-advantage.mean())/(advantage.std()+1e-6)
        return weight,returns,counts

    def iteration(self):
        sigma=max(.08,.155-.075*self.steps/235_000_000)
        weight,returns,counts=self.collect(sigma)
        x,mu,eps=(t.flatten(0,1) for t in (self.x,self.mu,self.eps))
        kls=[]
        for _ in range(self.epochs):
            for ids in torch.randperm(len(x),device='cuda').split(self.batch):
                obs=x[ids]
                loss,kl=policy_loss(self.actor(obs),mu[ids],eps[ids],weight[ids],sigma)
                kls.append(kl)
                vf=(self.critic(obs).flatten()-returns[ids]).square().mean()
                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                (loss+vf).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),1.)
                nn.utils.clip_grad_norm_(self.critic.parameters(),2.)
                self.actor_opt.step()
                self.critic_opt.step()
            if torch.stack(kls[-4:]).mean().item()>.065:break
        kl=torch.stack(kls).mean().item()
        reward=self.rew.mean().item()
        ended,ticks,near,ends,nan=counts.tolist()
        if not math.isfinite(kl+vf.item()+reward) or nan>0:
            raise FloatingPointError('非有限轨迹或损失，未覆盖最后的有效断点')
        self.lr=float(np.clip(self.lr*(.73 if kl>.034 else 1.13 if kl<.012 else 1),1e-6,6e-5))
        self.actor_opt.param_groups[0]['lr']=self.lr
        self.steps+=self.h*self.n
        self.update+=1
        return dict(update=self.update,steps=self.steps,reward=round(reward,4),lr=self.lr,
                    kl=round(kl,5),mean_ended_length=round(ticks/max(ended,1),1),
                    near_start_episodes=int(near),near_start_reached=int(ends),
                    free_mib=torch.cuda.mem_get_info()[0]//1048576)

    def state(self):
        return dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),
                    actor_opt=self.actor_opt.state_dict(),critic_opt=self.critic_opt.state_dict(),
                    update=self.update,steps=self.steps,lr=self.lr,envs=self.n)
