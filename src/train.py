import os,signal,sys,time,json,argparse
from pathlib import Path
from copy import deepcopy
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'02_MuJoCo仿真'/'运行程序'))
from tracking import Scene,Actor
from train_eval import evaluate
from learner import Learner
KEY='rough_terrain'
def plan():
    return json.loads((ROOT/'config.json').read_text(encoding='utf8'))

def put(path, obj):
    scratch = path.with_suffix(path.suffix + ".part")
    scratch.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                       encoding="utf-8")
    os.replace(scratch, path)


def log(folder, obj):
    entry = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), **obj)
    with (folder/'metrics.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')


STOP=ROOT/'STOP.request'
interrupted=False


def request_stop(*_):
    global interrupted
    interrupted=True


def stopping():
    return interrupted or STOP.exists()


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def write_model(path,content):
    tmp=path.with_suffix('.part')
    torch.save(content,tmp)
    os.replace(tmp,path)


def choose_start(actor,scene,folder,cfg):
    latest=folder/'latest.pt'
    if latest.is_file():
        ck=load(latest)
        if (ck.get('task'),ck.get('reference'),ck.get('format'))!=(scene.key,scene.fingerprint,1):
            raise ValueError("断点与本任务、模型或轨迹不兼容")
        actor.load_state_dict(ck['actor'])
        return ck,'run/latest.pt'
    ck=load(ROOT/'selected/best.pt')
    if ck['task']!=scene.key or ck['reference']!=scene.fingerprint:
        raise ValueError('Task or reference mismatch')
    actor.load_state_dict(ck['actor'])
    return None,'selected/best.pt'


def begin(key,n,minutes):
    signal.signal(signal.SIGINT,request_stop)
    cfg=plan()
    profile=cfg
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    seed=cfg['training_seed']
    torch.manual_seed(seed)
    scene=Scene(key)
    folder=ROOT/'run'
    folder.mkdir(exist_ok=True)
    actor=Actor(scene)
    resume,init=choose_start(actor,scene,folder,cfg)
    stamp=dict(format=1,task=key,reference=scene.fingerprint)
    if resume:
        torch.manual_seed(seed+resume['update'])
    best=folder/'best.pt'
    top=None
    if best.exists():
        stored=load(best)
        if any(stored.get(k)!=v for k,v in stamp.items()):
            raise RuntimeError("旧最佳模型不匹配，请核对 run 目录")
        top=stored['report']
        del stored
    print(f"{key}  envs={n}  init={init}  budget={minutes:g} min",flush=True)
    if stopping():return 130
    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.Stream())
    agent=Learner(scene,actor,profile,n,resume)
    del resume
    log(folder,dict(event='begin',source=init,envs=n,minutes=minutes,steps=agent.steps))
    put(folder/'summary.json',dict(state='running',**stamp,init=init))
    saved=-1
    def save():
        nonlocal saved
        if saved!=agent.update and agent.update>0:
            write_model(folder/'latest.pt',{**stamp,**agent.state()})
            saved=agent.update
    def validate():
        nonlocal top
        save()
        torch.cuda.synchronize()
        policy=deepcopy(agent.actor).cpu().eval()
        torch.cuda.synchronize()
        report,_=evaluate(scene,policy,cfg,interrupt=stopping)
        report.update(update=agent.update,steps=agent.steps)
        log(folder,dict(event='validation',**report))
        print(f"{key} CPU {report['successes']}/{report['trials']}  "
              f"standard={report['episodes'][0]['outcome']}",flush=True)
        if top is None or (report['passed'],report['rank'])>(top['passed'],top['rank']):
            write_model(best,{**stamp,'actor':policy.state_dict(),'report':report})
            top=report
            put(folder/'best.json',report)
        return report['passed']
    last_save=0
    started=last_check=time.monotonic()
    end=started+minutes*60
    finished=False
    steps_at_start=agent.steps
    stamp_time=started
    try:
        while not stopping() and time.monotonic()<end:
            metrics=agent.iteration()
            now=time.monotonic()
            if metrics['free_mib']<650:
                save()
                print('剩余显存过低，回退到较小的实测档位',flush=True)
                return 42
            if now-last_save>=cfg['checkpoint_every_seconds']:
                save()
                last_save=now
            if agent.update%10==0 or agent.update==1:
                metrics['sps']=int((agent.steps-steps_at_start)/max(.01,now-stamp_time))
                log(folder,dict(event='train',**metrics))
                print(time.strftime('%H:%M:%S'),key,metrics,flush=True)
                steps_at_start,stamp_time=agent.steps,now
            if not stopping() and now-last_check>=cfg['validate_every_seconds']:
                finished=validate()
                if finished:break
                last_check=time.monotonic()
                steps_at_start,stamp_time=agent.steps,last_check
        save()
        if stopping():raise InterruptedError
        if not finished:validate()
        finished=bool(top['passed'])
        if stopping():raise InterruptedError
        # The final set never selects a checkpoint or decides promotion.
        selected=load(best)
        policy=Actor(scene)
        policy.load_state_dict(selected['actor'])
        policy.eval()
        score,_=evaluate(scene,policy,cfg,heldout=True,interrupt=stopping)
        score.update(update=top['update'],steps=top['steps'])
        put(folder/'heldout.json',score)
        from evaluate import rollout
        from tracking import Tracking
        record,qpos,qvel=rollout(Tracking(scene,policy,'cpu'),0,0.,0.)
        temp=folder/'rollout.tmp.npz'
        np.savez(temp,qpos=qpos[::2],qvel=qvel[::2],fps=50,
                 time=np.arange(len(qpos))[::2]/100,ground=scene.ground,
                 task=key,update=top['update'],outcome=record['outcome'])
        os.replace(temp,folder/'rollout.npz')
        report=dict(**stamp,state='passed' if finished else 'budget_reached',
                    source=init,envs=n,steps=agent.steps,update=agent.update,
                    selected_update=top['update'],standard=record,
                    selection_successes=top['successes'],selection_count=top['trials'],
                    heldout_successes=score['successes'],heldout_count=score['trials'])
        put(folder/'summary.json',report)
        log(folder,dict(event='finished',**report))
        print(key,report['state'],'heldout',score['successes'],'/',score['trials'],flush=True)
        return 0
    except InterruptedError:
        save()
        put(folder/'summary.json',dict(**stamp,state='paused',steps=agent.steps))
        return 130



if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Fine-tune the selected policy with PPO on CUDA')
    parser.add_argument('--envs',type=int,default=1024)
    parser.add_argument('--minutes',type=float,default=5.)
    args=parser.parse_args()
    if args.envs<32 or not 0<args.minutes<float('inf'):parser.error('Invalid training budget')
    raise SystemExit(begin(KEY,args.envs,args.minutes))
