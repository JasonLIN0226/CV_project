"""Collect matched household fixture states and verify selected restoration actions in AI2-THOR."""
import argparse
import fcntl
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from room_rearrangement_views import SIDE, THOR_COMMIT, make_controller

ROOMS = {'train': list(range(1,17)), 'validation': list(range(21,26))}
SITES=3
TYPES={'open': {'Cabinet','Drawer','Fridge','Microwave','Safe'},
       'switch': {'StoveKnob','LightSwitch','Microwave','CoffeeMachine','DeskLamp','FloorLamp','Faucet','Television'}}
FLAGS={'open':'openable','switch':'toggleable'}


def project_controller(cache):
    if os.environ.get('ROOM_FEEDBACK_RENDERER')!='glx':
        return make_controller(cache)
    import ai2thor.build
    from ai2thor.controller import Controller
    from ai2thor.platform import Linux64
    class LocalBuildController(Controller):
        @property
        def base_dir(self):
            return str(cache/'simulator')

        def unity_command(self,width,height,headless):
            return [*super().unity_command(width,height,headless),'-force-glcore','-logFile',
                    str(Path(os.environ['XDG_RUNTIME_DIR'])/'fixture-unity.log')]
    ai2thor.build.base_url=ai2thor.build.base_url.replace('http://','https://',1)
    return LocalBuildController(platform=Linux64,commit_id=THOR_COMMIT,width=SIDE,height=SIDE,
                                quality='Low',scene='FloorPlan1',fieldOfView=90,
                                renderInstanceSegmentation=True,server_start_timeout=110)


def state(obj,task):
    return bool(obj['isOpen'] if task=='open' else obj['isToggled'])


def objmap(c):
    return {o['objectId']:o for o in c.last_event.metadata['objects']}


def set_bit(c,task,oid,target,forced):
    before=objmap(c)[oid]
    if state(before,task)==bool(target): return True
    action=(('CloseObject','OpenObject') if task=='open' else ('ToggleObjectOff','ToggleObjectOn'))[int(target)]
    kw={'objectId':oid,'forceAction':forced}
    if action=='OpenObject': kw['openness']=.80
    ev=c.step(action,**kw)
    return bool(ev.metadata['lastActionSuccess'] and state(objmap(c)[oid],task)==bool(target))


def visit(c,pose):
    return c.step('TeleportFull',**pose['position'],rotation={'x':0,'y':pose['yaw'],'z':0},
                  horizon=pose['horizon'],standing=True,forceAction=False)


def pose_for(o,position):
    x=o['axisAlignedBoundingBox']['center']
    dx,dz=x['x']-position['x'],x['z']-position['z']
    distance=math.hypot(dx,dz)
    return {'position':position,'yaw':float(np.degrees(np.arctan2(dx,dz))%360),
            'horizon':float(np.clip(np.degrees(np.arctan2(position['y']+.675-x['y'],max(.01,distance))),-29,59))}


def fixture_sites(c,task):
    objects=objmap(c)
    pos=c.step('GetReachablePositions',raise_for_failure=True).metadata['actionReturn']
    options=[o for o in objects.values() if o[FLAGS[task]] and o['objectType'] in TYPES[task]]
    # Prefer spatial separation, then geometrically visible and normally operable viewpoints.
    options.sort(key=lambda o:o['objectId'])
    chosen=[]; attempted=0; reached=0; last_error=''
    while options and len(chosen)<SITES:
        def separation(o):
            x=o['position']
            return min(((x['x']-k['position']['x'])**2+(x['z']-k['position']['z'])**2 for k in chosen),default=0)
        o=max(options,key=separation)
        options.remove(o)
        oid=o['objectId']; views=[]
        center=o['position']
        ranked=sorted(pos,key=lambda p:abs(math.hypot(center['x']-p['x'],center['z']-p['z'])-.82))
        for point in ranked[:50]:
            pose=pose_for(o,point)
            if views and math.hypot(point['x']-views[0]['position']['x'],point['z']-views[0]['position']['z'])<.4: continue
            ev=visit(c,pose)
            attempted+=1
            if not ev.metadata['lastActionSuccess']:
                last_error=ev.metadata['errorMessage']
                continue
            reached+=1
            mask=ev.instance_masks.get(oid)
            if mask is None or np.sum(mask)<32 or not objmap(c)[oid]['visible']: continue
            # Validate both physical directions without forced manipulation at this waypoint.
            if not all(set_bit(c,task,oid,v,False) for v in (0,1,0)): continue
            views.append(pose)
            if len(views)==2: break
        if views:
            added={'id':oid,'type':o['objectType'],'position':center,'views':views}
            group=chosen+[added]
            independent=True
            for bits in itertools.product((0,1),repeat=len(group)):
                if not all(set_bit(c,task,x['id'],bit,True) for x,bit in zip(group,bits)):
                    independent=False
                    break
                if any(state(objmap(c)[x['id']],task)!=bool(bit) for x,bit in zip(group,bits)):
                    independent=False
                    break
                for x in group:
                    if not visit(c,x['views'][0]).metadata['lastActionSuccess']:
                        independent=False
                        break
                if not independent: break
            for x in group: set_bit(c,task,x['id'],0,True)
            if independent: chosen.append(added)
    if attempted and not reached:
        raise RuntimeError(f'All {attempted} reachable-camera visits failed: {last_error}')
    return chosen


def encode(event):
    return np.array(Image.fromarray(event.frame).resize((40,40),Image.Resampling.BILINEAR))


def build_room(c,room,task,out,primary_only=False):
    c.reset(room)
    sites=fixture_sites(c,task)
    if len(sites)<SITES: return None,f'only {len(sites)} reachable and operable sites'
    if primary_only:
        for s in sites: s['views']=s['views'][:1]
    rgb=[]; observations=[]; visible=[]
    for mask in range(2**SITES):
        desired=[(mask>>j)&1 for j in range(SITES)]
        for j,s in enumerate(sites):
            if not set_bit(c,task,s['id'],desired[j],True):
                return None,'one joint configuration could not be set'
        observed=[int(state(objmap(c)[s['id']],task)) for s in sites]
        if observed!=desired: return None,'setting a fixture changed another fixture'
        photos=[]; evidence=[]; probes=[]
        for s in sites:
            for v in range(2):
                pose=s['views'][v%len(s['views'])]
                ev=visit(c,pose)
                if not ev.metadata['lastActionSuccess']: return None,'a joint configuration blocked a camera waypoint'
                photos.append(encode(ev))
                evidence.append([int(np.count_nonzero(ev.instance_masks.get(x['id'],False))) for x in sites])
                probes.append(int(state(objmap(c)[s['id']],task)))
        if probes[::2]!=observed or probes[1::2]!=observed: return None,'state changed during revisit'
        rgb.append(photos);visible.append(evidence);observations.append(probes[::2])
    transit=[]
    for reset in (0,1):
        for site in sites:
            if not set_bit(c,task,site['id'],reset,True): return None,'could not reproduce transfer state'
        sequence=[]
        for j in range(5):
            pose=dict(sites[j%SITES]['views'][0])
            pose['yaw']=(pose['yaw']+90*(1+j%3))%360
            ev=visit(c,pose)
            if not ev.metadata['lastActionSuccess']: return None,'could not visit common transit waypoint'
            sequence.append(encode(ev))
        transit.append(sequence)
    # Observe the outcome of each legal future restoration command, from identical resets.
    after=np.zeros((2,SITES,2),np.int8); ok=np.zeros_like(after,dtype=bool)
    for reset,j,command in itertools.product(range(2),range(SITES),range(2)):
        for site in sites:
            if not set_bit(c,task,site['id'],reset,True): return None,'reset for a physical action failed'
        reached=visit(c,sites[j]['views'][0]).metadata['lastActionSuccess']
        if not reached: return None,'a future command waypoint was unreachable'
        ok[reset,j,command]=set_bit(c,task,sites[j]['id'],command,False)
        after[reset,j,command]=int(state(objmap(c)[sites[j]['id']],task))
    if np.asarray(rgb,dtype=np.float32).std(axis=(-3,-2,-1)).min()<1:
        raise RuntimeError('Simulator returned a blank site image')
    dest=out/task
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/(room+'.tmp')).open('wb') as f:
        np.savez_compressed(f,rgb=np.asarray(rgb),visible=np.asarray(visible),probes=np.asarray(observations),transit=np.asarray(transit),after=after,ok=ok)
    (dest/(room+'.tmp')).replace(dest/(room+'.npz'))
    (dest/(room+'.source')).write_text(json.dumps({'slurm_job':os.environ.get('SLURM_JOB_ID'),
                                                      'node':os.environ.get('SLURMD_NODENAME'),
                                                      'renderer':os.environ.get('ROOM_FEEDBACK_RENDERER','cloud')}))
    (dest/(room+'.json')).write_text(json.dumps(sites))
    return sites,None


def collect(c,args):
    availability={}
    shard_slot=0
    for split,numbers in ROOMS.items():
        for number in numbers:
            room='FloorPlan'+str(number)
            for task in ('open','switch'):
                assigned=shard_slot%args.shards==args.shard
                shard_slot+=1
                if not assigned: continue
                dest=args.work/task
                dest.mkdir(parents=True,exist_ok=True)
                with (dest/(room+'.lock')).open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    skipped=dest/(room+'.skipped')
                    if (dest/(room+'.json')).exists(): continue
                    retry=dest/(room+'.primary-check')
                    if args.stage=='recover':
                        if retry.exists() or not skipped.exists() or skipped.read_text()!='a joint configuration blocked a camera waypoint': continue
                    elif skipped.exists(): continue
                    sites,error=build_room(c,room,task,args.work,primary_only=args.stage=='recover')
                    if args.stage=='recover': retry.write_text(error or 'all eight arrangements passed at the primary viewpoints')
                    elif error: skipped.write_text(error)
                    print(split,room,task,error or [s['type'] for s in sites],flush=True)
    for task in ('open','switch'):
        availability[task]={}
        for split,numbers in ROOMS.items():
            for number in numbers:
                room=f'FloorPlan{number}';d=args.work/task
                if (d/(room+'.json')).exists():
                    sites=json.loads((d/(room+'.json')).read_text())
                    source=d/(room+'.source')
                    availability[task][room]={'split':split,'sites':[s['type'] for s in sites],
                                              'capture':json.loads(source.read_text()) if source.exists() else {}}
                elif (d/(room+'.skipped')).exists():
                    availability[task][room]={'split':split,'excluded':(d/(room+'.skipped')).read_text()}
                else:
                    return
                if (d/(room+'.primary-check')).exists():
                    availability[task][room]['primary_view_check']=(d/(room+'.primary-check')).read_text()
    tmp=args.out/f'rooms-{args.shard}.tmp'
    tmp.write_text(json.dumps(availability,indent=2));tmp.replace(args.out/'rooms.json')


def online_trials(c,task,room,sites,items,transitions):
    """Predict, act once in the simulator, then update six scalar reader parameters from reward."""
    rows=[]
    for seed in sorted({r['seed'] for r in items}):
        by_world={i:sorted((r for r in items if r['seed']==seed and r['world']==i),
                           key=lambda r:(r['route'],r['target'])) for i in range(8)}
        for stream in range(3):
            number=int(room.removeprefix('FloorPlan'))
            # Share the order across model seeds. Each hidden arrangement appears once per stream.
            rng=np.random.default_rng(1907+1009*number+71*stream)
            slope=np.ones(SITES);bias=np.zeros(SITES)
            for step,world in enumerate(rng.permutation(8)):
                choices=by_world[world];r=choices[int(rng.integers(len(choices)))]
                site=r['target'];raw=r['dense_probability'];has_view=r['dense_has_view']
                logit=np.log(np.clip(raw,1e-5,1-1e-5)/np.clip(1-raw,1e-5,1-1e-5))
                p=float(1/(1+np.exp(-np.clip(slope[site]*logit+bias[site],-25,25)))) if has_view else raw
                command=int(p>=.5);fixed=int(raw>=.5)
                prior=transitions[(site,r['reset'],fixed)]
                fixed_reward=bool(prior['visited'] and prior['after']==r['goal'])
                for x in sites:
                    if not set_bit(c,task,x['id'],r['reset'],True): raise ValueError('Online reset failed')
                reached=bool(visit(c,sites[site]['views'][0]).metadata['lastActionSuccess'])
                ok=bool(reached and set_bit(c,task,sites[site]['id'],command,False))
                reward=bool(reached and int(state(objmap(c)[sites[site]['id']],task))==r['goal'])
                rows.append(dict(task=task,room=room,seed=seed,stream=stream,step=step,world=int(world),
                                 episode=r['episode'],site=site,has_view=has_view,actor=command,fixed_actor=fixed,
                                 live_success=reward,fixed_success=fixed_reward,command_ok=ok,
                                 brier=float(((p if command else 1-p)-reward)**2),
                                 fixed_brier=float(((raw if fixed else 1-raw)-fixed_reward)**2)))
                # With a successful binary command the single task reward identifies its correct sign.
                if ok and has_view:
                    y=command if reward else 1-command
                    rate=.25/(1+logit*logit)
                    slope[site]=np.clip(slope[site]+rate*((y-p)*logit-.01*(slope[site]-1)),-2,2)
                    bias[site]=np.clip(bias[site]+rate*((y-p)-.01*bias[site]),-2,2)
    return rows


def deploy(c,args):
    result=json.loads((args.out/'decisions.json').read_text())
    trials=[];online=[];physical=0
    for (task,room),group in itertools.groupby(sorted(result,key=lambda e:(e['task'],e['room'])),key=lambda e:(e['task'],e['room'])):
        c.reset(room)
        sites=json.loads((args.work/task/(room+'.json')).read_text())
        # Simulator transitions are deterministic here. Replay the selected command from each
        # common reset once for all methods/trajectories that request that same transition.
        transitions={}
        items=list(group)
        for row in items:
            s=sites[row['target']]
            for method,bit in row['decisions'].items():
                key=(row['target'],row['reset'],bit)
                if key not in transitions:
                    for x in sites:
                        if not set_bit(c,task,x['id'],row['reset'],True):
                            raise ValueError(f'Unable to reproduce reset {room}/{task}/{key}')
                    reached=visit(c,s['views'][0]).metadata['lastActionSuccess']
                    call_ok=bool(reached and set_bit(c,task,s['id'],bit,False))
                    reached_bit=int(state(objmap(c)[s['id']],task))
                    transitions[key]={'visited':bool(reached),'command_ok':call_ok,'after':reached_bit}
                tr=transitions[key]
                trials.append(dict(task=task,room=room,episode=row['episode'],seed=row['seed'],
                                   method=method,target=row['target'],goal=row['goal'],reset=row['reset'],
                                   selected=bit,**tr,success=bool(tr['visited'] and tr['after']==row['goal'])))
        online.extend(online_trials(c,task,room,sites,items,transitions))
        physical+=len(transitions)
        print('executed',task,room,len(transitions),'physical transitions',flush=True)
    out=args.out/'deployment.json'
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(trials,separators=(',',':')));tmp.replace(out)
    out=args.out/'online.json';tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(online,separators=(',',':')));tmp.replace(out)
    execution={'slurm_job':os.environ.get('SLURM_JOB_ID'),'node':os.environ.get('SLURMD_NODENAME'),
               'unity_build':THOR_COMMIT,'renderer':os.environ.get('ROOM_FEEDBACK_RENDERER','cloud'),
               'distinct_deployment_transitions':physical,'online_trials':len(online)}
    out=args.out/'execution.json';tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(execution,indent=2)+'\n');tmp.replace(out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('collect','recover','deploy','probe'))
    for k in ('cache','work','out'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--shards',type=int,default=1);ap.add_argument('--shard',type=int,default=0)
    args=ap.parse_args()
    if not 0<=args.shard<args.shards: ap.error('Invalid room shard')
    args.out.mkdir(parents=True,exist_ok=True)
    c=project_controller(args.cache)
    try:
        if args.stage=='probe':
            ev=c.step('Pass',raise_for_failure=True)
            spread=float(ev.frame.std()); masks=len(ev.instance_masks)
            if spread<1 or masks<1: raise RuntimeError('Renderer did not produce a usable camera image')
            print('renderer verified',ev.frame.shape,spread,masks,flush=True)
        else:
            (collect if args.stage in ('collect','recover') else deploy)(c,args)
    finally: c.stop()


if __name__=='__main__':
    main()
