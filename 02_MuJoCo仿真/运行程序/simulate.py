import argparse, io, json, time
from reference import Scene, ROOT, DIRS, Tracking, torch, mj, np
from evaluate import trial_inputs, rollout

def view(model,path):
    import mujoco.viewer as viewer
    d=mj.MjData(model)
    d.qpos[:]=path[0]
    mj.mj_forward(model,d)
    with viewer.launch_passive(model,d,show_left_ui=False,show_right_ui=False) as win:
        with win.lock():
            win.opt.sitegroup[:]=0
            win.opt.geomgroup[3:]=0
            win.opt.flags[mj.mjtVisFlag.mjVIS_TENDON]=True
            win.cam.distance=4.1
            win.cam.azimuth=-25
            win.cam.elevation=-15
        t=time.perf_counter()
        while win.is_running():
            i=min(int((time.perf_counter()-t)*100),len(path)-1)
            with win.lock():
                d.qpos[:]=path[i]
                d.time=i/100
                mj.mj_forward(model,d)
                win.cam.lookat[:]=path[i,:3]
            win.sync()
            if i==len(path)-1:
                time.sleep(.7)
                break
            time.sleep(.008)

def simulate(key,start=0,full=False,show=False):
    scene=Scene(key)
    f=ROOT/DIRS[key]/'best_policy.pt'
    policy=torch.jit.load(io.BytesIO(f.read_bytes()),map_location='cpu').eval()
    from hashlib import sha256
    meta=json.loads((f.parent/'validation_summary.json').read_text(encoding='utf8'))
    if scene.fingerprint!=meta['reference'] or sha256(f.read_bytes()).hexdigest()!=meta['policy_sha256']:
        raise ValueError('Model, policy or reference mismatch')
    task=Tracking(scene,policy,'cpu')
    result,q,v=rollout(task,start,0.,0.)
    print(key,json.dumps(result),flush=True)
    report={'standard':result}
    if full:
        for split,count,randomize in [('selection',8,False),('heldout',32,True)]:
            rows=[rollout(task,*case)[0] for case in trial_inputs(randomize,count,8712)]
            report[split]={'successes':sum(r['success'] for r in rows),'episodes':rows}
            print(key,split,report[split]['successes'],'/',count,flush=True)
        report['matches']=(report['selection']['successes']==meta['selection_successes'] and report['heldout']['successes']==meta['heldout_successes'])
        print('Matches original counts:',report['matches'],flush=True)
    if show:view(scene.m,q)
    return report

if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=list(DIRS),nargs='?',default=next(iter(DIRS)))
    parser.add_argument('--view',action='store_true')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--start',type=int,default=0,choices=range(100),metavar='0..99')
    args=parser.parse_args()
    tasks=[args.task]
    results=[simulate(k,args.start,args.full,args.view) for k in tasks]
    raise SystemExit(0 if all(r['standard']['success'] and r.get('matches',True) for r in results) else 1)
