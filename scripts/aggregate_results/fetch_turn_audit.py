"""Replay and independently score development trajectories for two-stage FetchPush."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts.evaluate import fetch_turn as sim

OUT = sim.OUT
FILE = sim.WORK / "dev.npz"
GOALS = np.arange(-30, 31, 15)
STATE = sim.mj.mjtState.mjSTATE_INTEGRATION
SAME = np.testing.assert_array_equal


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, tol=2e-14):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


def verify_protocol(d):
    meta = json.loads((OUT / "dev.json").read_text())
    for key, path in (("source",sim.__file__),("base",sim.L.__file__),
                      ("protocol",OUT/"protocol.md"),("sha256",FILE)):
        SAME(meta[key], digest(path))
    SAME(meta["seeds"], np.arange(62300, 62348))
    SAME(d["seed"], meta["seeds"])
    SAME(meta["launches"], 48*18*2*20)
    SAME(d["traces"].shape, (48,2,18,20,20,15))
    SAME(d["history"].shape, (48,2,4,25))
    assert not set(d["seed"]) & set(sim.SPLITS["train"])
    assert all(np.isfinite(a).all() for a in d.values())
    assert np.all(np.diff(np.sort(d["order"],axis=1),axis=1)>0)
    SAME((d["order"]<8).sum(axis=1), np.full(48,4))
    assert ((d["order"]>=0)&(d["order"]<16)).all()
    for i, seed in enumerate(d["seed"]):
        rng = np.random.default_rng(seed)
        ids = rng.permutation(np.r_[rng.permutation(8)[:4], 8+rng.permutation(8)[:4]])
        SAME(d["order"][i], ids)
        SAME(d["mass"][i], rng.uniform(.22,.34))
        SAME(d["mu"][i], [rng.uniform(.20,.45), rng.uniform(.55,.90)])
        SAME(d["offset"][i], np.array([-.095,0])+rng.uniform(-.002,.002,2))
    slope = [-.38,-.13,.13,.38]
    commands = np.zeros((24,20,4))
    for i in range(24):
        if i < 16:
            v, r = [.26,.62][(i//2)%2], [-.52,.52][i%2]
            segments = [(0,.4,2.4,slope[i//4]), (6,v,1.6,r)]
        else:
            segments = [(0,[.30,.55][(i-16)//4],3.6,slope[i%4])]
        for start,speed,remaining,ratio in segments:
            for k in range(start,20):
                step = min(speed,remaining)
                commands[i,k,:2] = (-step,ratio*step)
                remaining -= step
                if remaining < 1.e-14:
                    break
    close(d["actions"], commands)
    assert np.max(abs(d["actions"])) <= 1
    b = d["traces"][:,:,:,:16,:6].reshape(48,2,18,4,4,6,15)
    SAME(b, np.broadcast_to(b[:,:,:,:,:1], b.shape))
    return meta


def physical_check(e, d, i, face, w):
    model = e.model
    geom = model.geom("object0")
    table = model.body("table0")
    floor = model.geom(table.geomadr[0])
    SAME(geom.size,[.025]*3)
    SAME(table.pos,d["table"][i])
    SAME(floor.size,d["half"][i])
    SAME(floor.friction[0], d["mu"][i,w//9])
    SAME(geom.friction[0], .1)
    SAME(e.dt,.04)
    obj = e.data.body("object0")
    body = model.body("object0")
    SAME(body.mass[0], d["mass"][i])
    r = obj.xmat.reshape(3,3)
    offset = np.array([w%9//3-1,w%3-1,0])*.015
    center = .7*offset
    close(obj.xipos-obj.xpos, r @ center)
    cov = .3 * (np.diag(geom.size**2/3)+np.outer(center,center))
    cov += .7 * (np.diag(np.square([.01,.01,.024])/3)+np.outer(offset-center,offset-center))
    basis = r.T@obj.ximat.reshape(3,3)
    close((basis*body.inertia)@basis.T, d["mass"][i]*(np.trace(cov)*np.eye(3)-cov))
    SAME(e._get_obs()["observation"], d["history"][i,face,-1])
    close(np.arctan2(r[1,0],r[0,0]), face*np.pi/2)


def restored(e, state):
    sim.mj.mj_setState(e.model, e.data, state, STATE)
    sim.mj.mj_forward(e.model, e.data)


def replay(d):
    ticks = 0
    contacts = []
    cases = []
    for i,seed in enumerate(d["seed"]):
        p = {k:d[k][i] for k in ("seed","order","offset","mass","mu")}
        for face in range(2):
            e, state, h = sim.setup(p,face)
            SAME(h,d["history"][i,face])
            SAME(state,d["state"][i,face])
            w = (i+5*face)%18
            for world in [k for k in range(18) if k!=w]+[w]:
                sim.set_world(e,p,state,h,world)
                physical_check(e,d,i,face,world)
            obj = e.data.body("object0")
            traces = d["traces"][i,face,w]
            cube = e.model.geom("object0").id
            def check(start, end, action, row):
                nonlocal ticks
                contact = False
                for t in range(start,end):
                    obs = e.step(d["actions"][action,t])[0]["observation"]
                    SAME(obs[:6],traces[row,t,:6])
                    SAME(obj.xpos,obs[3:6])
                    SAME(obj.xmat,traces[row,t,6:])
                    for c in e.data.contact:
                        if cube in c.geom:
                            other = int(sum(c.geom)-cube)
                            contact |= "finger" in e.model.geom(other).name
                    ticks += 1
                return contact
            prefix = (i+face)%4
            probe = (i+2*face)%4
            probe_id = 16+int(p["order"][p["order"]//8==face][probe]%8)
            restored(e,state)
            check(0,20,probe_id,16+probe)
            restored(e,state)
            contacts.append(check(0,6,4*prefix,4*prefix))
            branch = np.zeros(sim.mj.mj_stateSize(e.model,STATE))
            sim.mj.mj_getState(e.model,e.data,branch,STATE)
            for action in range(4*prefix,4*prefix+4):
                restored(e,branch)
                check(6,20,action,action)
            cases.append([int(seed),face,w,prefix,probe_id])
    e.close()
    return dict(cases=cases,columns=["fixture","face","hidden_idx","prefix","probe_id"],
                ticks=ticks, matched_snapshots=96, matched_worlds=1728,
                tick6_branches=4*len(cases),probe_replays=len(cases),
                finger_contact_by_tick6=sum(contacts))


def rebuild(d):
    x = d["traces"]
    xyz = x[...,3:6]
    lo = d["table"]-d["half"]
    hi = d["table"]+d["half"]
    lo[:,2] = .39
    hi[:,2] = np.inf
    valid = ((xyz>=lo[:,None,None,None,None,:]) &
             (xyz<=hi[:,None,None,None,None,:])).all(axis=(-1,-2))
    r = x[...,-1,6:].reshape(*valid.shape,3,3)
    close(np.linalg.det(r),1.)
    close((r @ r.swapaxes(-2,-1))-np.eye(3),0.)
    upright = r[...,2,2] >= np.cos(np.deg2rad(10))
    unit = r[...,0,0] + 1j*r[...,1,0]
    unit[:,1] *= -1j
    yaw = np.angle(unit,deg=True)
    angle = np.abs(np.angle(unit[...,None]*np.exp(-1j*np.deg2rad(GOALS)),deg=True))
    target = d["history"][:,:,-1,3:6]-np.array([.09,0,0])
    dist = np.sqrt(((xyz[...,-1,:]-target[:,:,None,None,:])**2).sum(axis=-1))
    info = dict(exits_delivery=int((~valid[...,:16]).sum()),
                exits_probes=int((~valid[...,16:]).sum()),
                tipped_delivery=int((~upright[...,:16]).sum()),
                tipped_probes=int((~upright[...,16:]).sum()),
                min_yaw_margin_deg=float(np.minimum(abs(angle-5),abs(angle-10)).min()),
                min_position_margin_mm=float(np.minimum(abs(dist-.02),abs(dist-.03)).min()*1e3),
                squared_effort=(d["actions"]**2).sum(axis=(1,2)).tolist())
    response = np.where(valid&upright,np.clip(np.rint(yaw/7.5)+7,0,14),15)
    tokens = np.zeros((48,18,8),np.uint8)
    for i,order in enumerate(d["order"]):
        seen = [0,0]
        for t,tag in enumerate(order):
            face = tag//8
            tokens[i,:,t] = 16*tag+response[i,face,:,16+seen[face]]
            seen[face]+=1
    labels = {}
    for mm,deg in product((30,20),(10,5)):
        hits = (valid&upright&(dist<mm/1000))[...,None] & (angle<=deg)
        labels[(mm,deg)] = hits[...,:16,:]
    from scripts.aggregate_results import fetch_turn as scorer
    m = scorer.measurements(d)
    SAME(m["tokens"],tokens)
    SAME(m["exits"],~valid)
    SAME(m["bad"],~(valid&upright)[...,:16])
    close(m["distance"],dist[...,:16])
    close(m["error"],angle[...,:16,:],tol=2.e-12)
    actual6 = x[:,:,:,:16:4,5]
    pos6 = 1000*(actual6[...,3:5]-d["history"][:,:,None,None,-1,3:5])
    rot6 = actual6[...,6]+1j*actual6[...,9]
    rot6[:,1] *= -1j
    close(m["first"][...,:2],pos6)
    close(m["first"][...,2],np.angle(rot6,deg=True),tol=2.e-12)
    for pair,y in labels.items():
        SAME(scorer.utility(m,*pair),y)
    return labels,tokens,info


def f1(y,tokens):
    common = y.sum(axis=2).max(axis=2)
    individual = y.any(axis=3).sum(axis=2)
    after = y.reshape(48,2,18,4,4,5).any(axis=4).sum(axis=2).max(axis=2)
    same_opt = (y==y.max(axis=3,keepdims=True)).all(axis=2).any(axis=2)
    SAME(same_opt, common==individual)
    assert (common<=after).all() and (after<=individual).all()
    observable, same_face = np.zeros_like(common), np.zeros_like(common)
    for i in range(48):
        for face in range(2):
            for destination,codes in [(observable,tokens[i]), (same_face,tokens[i][:,tokens[i,0]//128==face])]:
                _, group = np.unique(codes,axis=0,return_inverse=True)
                for key in np.unique(group):
                    destination[i,face]+=y[i,face,group.ravel()==key].sum(axis=0).max(axis=0)
    assert (common<=same_face).all() and (same_face<=observable).all() and (observable<=individual).all()
    by_world = y.reshape(48,2,2,3,3,16,5)
    oriented = by_world.copy()
    oriented[:,1] = by_world[:,1].swapaxes(2,3)
    factor = {}
    for name, unknown in (("lateral", (2,3)), ("longitudinal", (2,4)),
                          ("friction", (3,4)), ("insert", (2,)),
                          ("lateral_and_friction", (3,)), ("longitudinal_and_friction", (4,))):
        separated = oriented.sum(axis=unknown).max(axis=-2)
        oracle = separated.reshape(48,2,-1,5).sum(axis=2)
        assert (common<=oracle).all() and (oracle<=individual).all()
        factor[name+"_gain"] = oracle-common
    stats = dict(**factor,common=common,state=individual,state_gain=individual-common,
                 suffix_with_state=after,suffix_with_state_gain=after-common,
                 state_before_vs_after=individual-after, token_match=observable,
                 token_match_gain=observable-common, other_face_gain=observable-same_face,
                 no_common_optimum=18*(~same_opt), no_common_prefix=18*(individual>after))
    means = {key:values.mean((1,2))/18 for key, values in stats.items()}
    boot = np.random.default_rng(191223).integers(0,48,size=(20_000,48))
    result = {}
    for key, m in means.items():
        lower,upper = np.quantile(m[boot].mean(axis=1), [.025,.975])
        result[key] = dict(mean=float(m.mean()), lo=float(lower), hi=float(upper), by_fixture=m.tolist())
    return dict(scores=result, groups=int(same_opt.size), no_common=int((~same_opt).sum()),
                exclusive_prefix=int((individual>after).sum()),
                label_sha=sha256(y.tobytes()).hexdigest())


def render(report):
    r = report["replay"]
    b = report["labels"]
    main = report["f1"]["30mm_10deg"]
    lines = [
        "# FetchPush two-stage replay audit",
        "",
        f"All {r['matched_snapshots']} saved fixture–face snapshots and their four recent observations reproduced exactly. Each of {r['matched_worlds']:,} friction and insert interventions restored the same recent observation for its fixture and face. The check reconstructs each inertia tensor independently from the two mass components and verifies its pose in the scene.",
        "",
        f"One load and prefix per fixture and face were checked in MuJoCo. Restoring at tick six and replaying **{r['tick6_branches']} continuations** reproduced the saved gripper positions, cube positions and orientation matrices exactly. The audit also reran {r['probe_replays']} calibration strokes. At least one sampled tick showed finger contact in {r['finger_contact_by_tick6']} of the 96 replayed prefixes by the branch. These checks sample replays. The six-tick prefixes agree across all four suffixes in all 6,912 recorded prefix groups.",
        "",
        f"The independent reconstruction checked {report['comparisons']:,} binary goal labels and {report['token_count']:,} probe bytes against the scoring implementation. At 20 ticks, the position metric is 3D with a −90 mm x target relative to the settled cube. The yaw change is measured from the initial face and wrapped at 180°. Center-based workspace tests recorded {b['exits_delivery']:,} delivery and {b['exits_probes']:,} calibration violations. A center test permits partial overhang. The 10° upright check failed on {b['tipped_delivery']:,} deliveries.",
        "",
        "## Value of information",
        "",
        "Success in percent. Increments in percentage points. Each family combines two faces, all 18 hidden settings and five goals. The paired 95% intervals use 20,000 whole-fixture resamples, seed 191223.",
        "",
        "| Position / yaw | Best common | State before | Gain [95%] | State at tick 6 | Before minus tick 6 [95%] | No shared optimum |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, metrics in report["f1"].items():
        def fmt(key,ci=False):
            m = metrics["scores"][key]
            s = f"{100*m['mean']:.2f}"
            if ci:
                s+=f" [{100*m['lo']:.2f}, {100*m['hi']:.2f}]"
            return s
        lines.append(f"| {tag.replace('_',' / ')} | {fmt('common')} | {fmt('state')} | {fmt('state_gain',True)} | {fmt('suffix_with_state')} | {fmt('state_before_vs_after',True)} | {metrics['no_common']} / {metrics['groups']} |")
    a=main['scores']
    lines += [
        "",
        "The best common action maximizes the number of successes over hidden settings per fixture, face and goal. For the tick-six bound, first maximize over four continuations separately per hidden setting and prefix, average over settings, then pick a single prefix. This grants perfect information after the first commitment, upper-bounding reactive performance **under this menu and branch time**. A small gap between these two privileged policies does not establish that real feedback recovers the difference.",
        "",
        "## Which information matters before contact?",
        "",
        "The following diagnostic reveals only the specified factors at the start. It recomputes the best common action within each set of still-possible worlds. Lateral and longitudinal refer to the initial push direction along the negative x axis, so the two body axes swap roles when the fixture rotates 90°. These are separate interventions. Their gains need not add.",
        "",
        "| Privileged information | Gain over best common, points [95%] |",
        "|---|---:|",
    ]
    for key in ("lateral","longitudinal","friction","insert","lateral_and_friction","longitudinal_and_friction"):
        val = a[key+"_gain"]
        label = "Both insert coordinates" if key=="insert" else key.replace("_"," ").capitalize()
        lines.append(f"| {label} | {100*val['mean']:.2f} [{100*val['lo']:.2f}, {100*val['hi']:.2f}] |")
    lines += [
        "",
        f"For the primary task, giving the planner a fixture-specific table of outcomes indexed by identical eight-byte calibration histories yields {100*a['token_match']['mean']:.2f}% success. Using only the four probes from the requested face in this calculation loses {100*a['other_face_gain']['mean']:.2f} points. These are finite-sample ceilings granting the fixture distribution and outcomes for fitting the lookup. They are optimistic when byte histories are nearly unique. Neither is a deployable policy or a test of visual sensing.",
        "",
        "The simulator replays reuse the setup and mass intervention functions. Pose, branch, trajectory, command, label and conditional grouping checks are implemented separately. Measurements assume body-frame pose access on a symmetric object. Each probe is reset to the same fixture, and only the delivery is continuous across its two stages. This audit covers development data only.",
        "",
        "[Script](../../scripts/aggregate_results/fetch_turn_audit.py) · [Machine-readable checks](audit.json) · [Protocol](protocol.md)"
    ]
    return "\n".join(lines)+"\n"


def check():
    with np.load(FILE,allow_pickle=False) as bank:
        d = {k:v for k,v in bank.items()}
    meta = verify_protocol(d)
    labels,tokens,info = rebuild(d)
    report = dict(
        dev_sha=meta["sha256"], audit_sha=digest(__file__),
        generator_sha=meta["source"],protocol_sha=meta["protocol"],
        bootstrap=dict(draws=20000,seed=191223,unit="fixture"),
        token_count=tokens.size,token_sha=sha256(tokens.tobytes()).hexdigest(),
        comparisons=sum(a.size for a in labels.values()),
        f1={f"{mm}mm_{deg}deg": f1(y,tokens) for (mm,deg),y in labels.items()},
        labels=info, replay=replay(d),
        numpy=np.__version__, mujoco=sim.mj.__version__, gym=sim.gym.__version__)
    return report


def main():
    report = check()
    scorefile = OUT / "physics.json"
    physics = json.loads(scorefile.read_text())
    SAME(physics["source"],digest(Path(__file__).with_name("fetch_turn.py")))
    SAME(physics["data"],digest(OUT/"dev.json"))
    SAME(physics["probes_hash"],report["token_sha"])
    SAME(physics["delivery_exits"],report["labels"]["exits_delivery"])
    SAME(physics["calibration_exits"],report["labels"]["exits_probes"])
    report["physics_sha"] = digest(scorefile)
    report["scorer_sha"] = physics["source"]
    translation = dict(no_common="no_common_optimum",late_state="suffix_with_state",
                       early_value="state_before_vs_after")
    assert len(physics["stats"])==4
    for k,row in physics["stats"].items():
        a,b=k.split("_")
        expected = report["f1"][f"{a}mm_{b}deg"]["scores"]
        assert len(row)==7
        for key,value in row.items():
            own = expected[translation.get(key,key)]
            close(value["families"],own["by_fixture"])
            close(value["mean"],own["mean"])
            close(value["ci"],[own["lo"],own["hi"]])
    with (OUT/"audit.json").open("x") as f:
        json.dump(report,f,allow_nan=False,indent=2)
    with (OUT/"audit.md").open("x") as f:
        f.write(render(report))
    print(render(report))


if __name__=="__main__":
    main()
