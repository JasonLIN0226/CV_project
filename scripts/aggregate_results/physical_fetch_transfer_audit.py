"""Read-only checks of transfer banks, solver precision, recurrent fits and paired scores."""
from collections import Counter
from decimal import Decimal, localcontext
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings

import numpy as np
from scripts.evaluate import physical_fetch_transfer as X

# The simulator's venv uses the pretrain interpreter. Resolve PyTorch from the
# base site only after loading the venv's NumPy and MuJoCo.
sys.path.append(str(Path(sys.base_prefix)/"lib"/f"python{sys.version_info.major}.{sys.version_info.minor}"/"site-packages"))
from scripts.aggregate_results import physical_fetch_transfer as T

L, E, F, OUT = T.L, T.E, T.F, T.C.OUT
TARGET = OUT/"transfer_audit.json"
RNG_SEED = 20261213
BOOT = np.random.default_rng(191223).integers(0, 48, (20000, 48))
ISSUES = []


def sources():
    files = [Path(__file__), Path(T.__file__), Path(E.__file__), Path(L.__file__), Path(T.G.__file__),
             Path(T.C.__file__), Path(L.B.__file__), OUT/"transfer_results.json", OUT/"transfer.md",
             OUT/"transfer_banks.json", OUT/"load_train.json", OUT/"load_dev.json"]
    return {str(p.resolve().relative_to(F.ROOT)):F.sha(p) for p in files}


def diff(key, a, b, severity="high", tolerance=0.):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError((key, a.shape, b.shape))
    count = int((~np.isclose(a,b,atol=tolerance,rtol=0.)).sum())
    if count:
        ISSUES.append(dict(scope=key, severity=severity, changed=count,
                           max_error=float(np.abs(a.astype(float)-b).max())))
    return count


def check_stats(view, scores, saved):
    if set(saved) != set(scores):
        raise ValueError((view, set(saved)^set(scores)))
    err = 0.
    for key, value in scores.items():
        assert np.shape(value) == (48,)
        row = saved[key]
        low, high = np.quantile(value[BOOT].sum(1)/48, [.025, .975])
        a = np.r_[value, value.mean(), low, high]
        b = np.r_[row["families"], row["mean"], row["ci"]]
        diff(view+"."+key+".metric", a, b, tolerance=1.e-12)
        err = max(err, float(np.max(np.abs(a-b))))
    return dict(intervals=len(scores), max_error=err)


def replay(banks):
    rng = np.random.default_rng(RNG_SEED)
    sim, load = X.L, X.M
    e = sim.env()
    actions = []
    rejected, largest = 0, 0.
    for j in range(48):
        seed = 24100+j
        load.load(e, 0.)
        e, row = X.P.setup(seed)
        sibling = int(rng.integers(9))
        repeated = (seed+3*sibling)%16
        speed = int(rng.choice(np.delete(np.arange(16), repeated)))
        assert repeated != speed
        p = (j, sibling, speed)
        actions.append([seed, sibling, speed])
        for name in T.ORDER:
            b = banks[name]
            key = f"{name}.{seed}.{sibling}.{speed}"
            for field in ("seed","history","state","initial","sequence"):
                diff(key+"."+field,row[field],b[field][j])
            surface = row["mu"][sibling//3].copy()
            if name != "in_range":
                low, high = X.RANGES[name]
                u = np.log(surface[1]/.03)/np.log(.25/.03)
                surface[1] = low*np.power(high/low, u)
            offset = load.INSERT[sibling%3]
            diff(key+".surface",surface,b["mu"][j,sibling],tolerance=1.e-14)
            diff(key+".offset",offset,b["insert"][j,sibling])
            rest = row["history"][-1]
            load.restore(e,row["state"],rest,surface,offset)
            trial = sim.shot(e,row["state"],sim.SPEEDS[speed])
            d = np.linalg.norm(trial["end"][:3]-rest[3:]-load.GOALS, axis=1)
            trial.update(distance=d, success=(d < .05)&~np.bool_(trial["violation"]))
            errors = sum(diff(key+"."+field,value,b[field][p]) for field,value in trial.items())
            rejected += int(errors > 0)
            largest = max(largest, float(abs(trial["trace"]-b["trace"][p]).max()))
    return dict(draw_seed=RNG_SEED, matched_orders=actions, launches=len(actions)*3, failed=rejected,
                max_trace_error=largest, excluded_archived_repeat=True)


def physical(view, bank):
    model = X.L.env().model
    table = model.body("table0")
    half = model.geom(table.geomadr[0]).size[:2]
    traj = bank["trace"][..., 3:6]
    fail = (np.abs(traj[..., :2]-table.pos[:2]) > half).any((-1,-2))|(traj[...,2] < .39).any(-1)
    diff(view+".violation",fail,bank["violation"])
    diff(view+".end",bank["trace"][...,-1,3:9],bank["end"])
    delta = traj[..., -1,:]-bank["history"][:, None,None,-1,3:]
    diff(view+".dx",delta[...,0],bank["dx"])
    d = np.linalg.norm(delta[...,None,:]-X.M.GOALS, axis=-1)
    success = (d < .05)&~fail[...,None]
    diff(view+".distance",d,bank["distance"],tolerance=1.e-14)
    diff(view+".success",success,bank["success"])
    return success.reshape(-1,16,15)


def root64(code):
    error = code-code.min(1,keepdims=True)
    root = np.exp(-.65*error.astype(np.float64))
    return root/np.linalg.norm(root,axis=1,keepdims=True)


def filter_pass(model, code, roots, x):
    state = np.zeros(len(x), np.uint16)
    checked, near, max_norm = 0,0,0.
    lo, hi = 1., 0.
    for token in x.T:
        key, inverse = np.unique(256*state.astype(int)+token, return_inverse=True)
        errors = code[key//256]+model.error[key%256]
        post = root64(errors).astype(roots.dtype)
        affinity = post @ roots.T
        if not np.isfinite(affinity).all():
            raise FloatingPointError("Nonfinite affinities")
        checked += affinity.size
        lo, hi = min(lo,float(affinity.min())),max(hi,float(affinity.max()))
        max_norm = max(max_norm,float(abs(np.linalg.norm(post,axis=1)-1).max()))
        address = affinity.argmax(1)
        state = address[inverse].astype(np.uint16)
        top = affinity[np.arange(len(key)),address].copy()
        affinity[np.arange(len(key)),address] = -1.
        near += int((top-affinity.max(1) < 1.e-6).sum())
    w = root64(code[state])**2
    q = w @ model.y
    assert np.isfinite(q).all() and q.min() >= 0. and q.max() <= 1+1.e-12
    return q.reshape(len(x),16,15).argmax(1),state,dict(affinities=checked, range=[lo,hi],
            max_norm_error=max_norm, near_ties=near, forecast_range=[float(q.min()),float(q.max())])


def success(y, decision):
    ids = np.asarray(decision)
    assert ids.shape == (len(y),15) and ids.min() >= 0 and ids.max() < 16
    return y[np.arange(len(y))[:,None],ids,np.arange(15)].reshape(48,-1).mean(1)


def belief(view, model, code, roots, double, tokens, y, row):
    original, addr = L.belief(model, (code,roots), tokens)
    pf, sf, single = filter_pass(model,code,roots,tokens)
    pd, sd, higher = filter_pass(model,code,double,tokens)
    a = diff(view+".belief.original_actions",original,row["belief_actions"])
    b = diff(view+".belief.original_states",addr,row["belief_state"],"moderate")
    single["different_actions"] = diff(view+".belief.audit_actions",pf,original)
    single["different_states"] = diff(view+".belief.audit_state",sf,addr,"moderate")
    higher["different_actions"] = int((pd != original).sum())
    higher["different_states"] = int((sd != addr).sum())
    delta = success(y,pd)-success(y,original)
    higher["delta"] = float(delta.mean())
    higher["ci"] = np.quantile(delta[BOOT].mean(1),[.025,.975]).tolist()
    higher["mean"] = float(success(y,pd).mean())
    return dict(original_action_mismatches=a, original_state_mismatches=b,
                float32=single, float64_sensitivity=higher)


def gru(train, banks, receipt):
    _, tx, ty = L.inputs(train,train,True)
    test = np.vstack([E.samples(train,b,True,8)[0] for b in banks.values()])
    out = {}
    for seed in [17,29,43]:
        before = receipt["fits"][str(seed)]
        fit = T.G.fit(tx,ty,test,seed=seed)
        assert fit["epochs"] == before["epochs"] == 60 and fit["parameter_count"] == before["params"]
        states = np.split(fit["state"],4)
        actions = np.split(fit["decisions"],4)
        assert fit["bytes"] == 2 and np.isfinite(fit["scores"]).all()
        out[str(seed)] = {k:dict(actions=diff(f"{k}.gru.{seed}.actions",p,before["decisions"][i]),
                 state_bytes=diff(f"{k}.gru.{seed}.state",s,before["state"][i],"moderate"))
                 for i,(k,p,s) in enumerate(zip(banks,actions,states))}
    return out


def effects(y):
    allcases = y.reshape(48,9,16,15)
    grouped = y.reshape(48,3,3,16,15)
    result = dict(ceiling=allcases.any(2).mean((1,2)),
                  best_common=allcases.mean(1).max(1).mean(1))
    for key, blocks in [("joint",allcases[:,None]),("mass",grouped),("track",grouped.swapaxes(1,2))]:
        peak = blocks.any(3)
        result[key+"_gain"] = (peak.mean(2)-blocks.mean(2).max(2)).mean((1,2))
        result[key+"_no_common"] = (~(blocks==peak[:,:,:,None]).all(2).any(2)).mean((1,2))
        result[key+"_changed"] = (blocks.any(2) != blocks.all(2)).mean((1,2,3))
    return result


def diagnose_original(view, train, bank, archived, fresh, y):
    bins, _, outcomes = L.inputs(train,train,True)
    tokens, _ = E.samples(train,bank,True,8)
    model = L.Forecast(bins,outcomes)
    probability = model.predict(tokens)
    issue = ISSUES[-1]
    assert issue["scope"] == view+".original.actions"
    issue["details"] = []
    for i, goal in np.argwhere(np.asarray(archived) != fresh):
        row, sibling = divmod(int(i),9)
        ids = [archived[i][goal], fresh[i][goal]]
        error = model.error[tokens[i]].sum(0)
        with localcontext() as ctx:
            ctx.prec = 100
            weight = [(-Decimal("1.3")*int(k-error.min())).exp() for k in error]
            estimate = [sum(w for w,hit in zip(weight,outcomes[:,j,goal]) if hit)/sum(weight)
                        for j in ids]
            gap = estimate[1]-estimate[0]
        physical = []
        for j in ids:
            e = X.L.env()
            X.M.restore(e, bank["state"][row], bank["history"][row,-1],
                        bank["mu"][row,sibling],bank["insert"][row,sibling])
            trial = X.L.shot(e,bank["state"][row],X.L.SPEEDS[j])
            np.testing.assert_array_equal(trial["trace"],bank["trace"][row,sibling,j])
            delta = trial["end"][:3]-bank["history"][row,-1,3:]-X.M.GOALS[goal]
            d = float(np.linalg.norm(delta))
            hit = bool(d < .05 and not trial["violation"])
            assert hit == y[i,j,goal]
            physical.append(dict(id=int(j),score=float(probability[i,j,goal]),success=hit,distance_m=d))
        negligible = (abs(gap) < Decimal("1e-14") and physical[0]["success"] == physical[1]["success"])
        issue["details"].append(dict(seed=int(bank["seed"][row]),sibling=sibling,goal=int(goal),
            archived=physical[0],replayed=physical[1],score_delta_100_digits=str(gap),
            severity="low" if negligible else "high"))
    if all(d["severity"] == "low" for d in issue["details"]):
        issue["severity"] = "low"
        issue["diagnosis"] = "Near-tied forecast. Both replays match their recorded traces and success agrees."


def inspect(view, i, train, bank, model, code, roots, double, receipt):
    row = receipt["results"][view]
    y = physical(view, bank)
    tokens, _ = E.samples(train, bank, False, 8)
    filtered = belief(view, model, code, roots, double, tokens, y, row)
    values = dict(belief=success(y,row["belief_actions"]))
    result = E.screen(train, bank, 8, True, values["belief"])
    exact = {}
    for key, saved in row["decisions"].items():
        fresh = result["logs"][key]
        exact[key] = diff(view+"."+key+".actions",saved["choices"],fresh["choices"])
        if key == "original" and exact[key]:
            diagnose_original(view, train, bank, saved["choices"], fresh["choices"], y)
        if saved["memory"] is not None:
            diff(view+"."+key+".memory",saved["memory"],fresh["memory"],"moderate")
        values[key] = success(y,saved["choices"])
    for seed, fit in receipt["fits"].items():
        values["gru_"+seed] = success(y,fit["decisions"][i])
    values["gru"] = sum(values["gru_"+s] for s in receipt["fits"])/3
    for key in ("original_probed","original_unprobed","full_probed","full_unprobed","privileged_pair"):
        values[key] = np.array(result["metrics"][key]["families"])
    values.update(effects(y))
    fixed = [k for k in row["decisions"] if k not in ("project","value","full","original")]+["belief"]
    best = max(fixed,key=lambda k:values[k].mean())
    winner = max([best,"gru"],key=lambda k:values[k].mean())
    assert winner == row["best"] and best == result["best"]
    for k in ("value","project"):
        values[k+"_lead"] = values[k]-values[best]
        values[k+"_excess"] = values[k]-.70*values["full"]-.30*values["recent"]
    values.update(headroom=values["privileged_pair"]-values[best],
                  history_gain=values["full"]-values["recent"],
                  new_minus_original=values["full"]-values["original"],
                  over_control=values["project"]-values[winner],over_gru=values["project"]-values["gru"],
                  over_coverage=values["project"]-values["goal_cover"])
    stats = check_stats(view, values, row["metrics"])
    stats.update(belief=filtered, different_actions=exact, actions=(len(exact)+4)*len(y)*15,
                 best=winner, gain=float(values["over_control"].mean()), comparison_unchanged_at_float64=bool(
                 values[winner].mean()>=filtered["float64_sensitivity"]["mean"]), outcomes_checked=y.size)
    return stats, values


def run():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    assert np.__version__ == "1.26.4"
    start = perf_counter()
    stamp = sources()
    receipt = json.loads((OUT/"transfer_results.json").read_text())
    assert receipt["code"] == [F.sha(p) for p in (T.__file__, E.__file__, L.__file__, T.G.__file__)]
    assert receipt["protocol"] == F.sha(OUT/"transfer.md")
    assert receipt["banks"] == F.sha(OUT/"transfer_banks.json")
    train = L.data("train")
    banks = dict(old=L.data("dev"), **T.read())
    assert list(banks) == receipt["order"]
    for b in banks.values():
        assert not np.intersect1d(b["seed"],train["seed"]).size
    assert not np.intersect1d(banks["old"]["seed"],banks["in_range"]["seed"]).size
    physical_checks = replay(banks)
    print("matched physical replays",physical_checks["launches"],physical_checks["failed"],flush=True)
    refit = gru(train,banks,receipt)
    print("GRUs refit",len(ISSUES),flush=True)
    bins, x, y = L.inputs(train,train,False)
    model = L.Forecast(bins,y)
    checks, scores = {}, {}
    with warnings.catch_warnings(record=True) as logs, np.errstate(invalid="warn",divide="warn",over="warn"):
        warnings.simplefilter("always",RuntimeWarning)
        code, roots = L.projected(x,model,y)
        assert np.isfinite(roots).all() and 0 <= code.min() <= code.max() <= 49*8
        double = np.empty_like(roots,dtype=np.float64)
        for j in range(0,len(code),256):
            double[j:j+256] = root64(code[j:j+256])
        diff("projected.root",roots,double.astype(np.float32),"moderate",1.e-7)
        for i,(name,b) in enumerate(banks.items()):
            stats, scores[name] = inspect(name,i,train,b,model,code,roots,double,receipt)
            checks[name] = stats
            print(name,stats["belief"],len(ISSUES),flush=True)
        counts = Counter(f"{Path(w.filename).name}:{w.lineno}: {w.message}" for w in logs)
    comparison = {}
    for k, record in receipt["changes"].items():
        delta = {s:scores[k][s]-scores["in_range"][s] for s in record}
        comparison[k] = check_stats("contrast."+k,delta,record)
    assert stamp == sources()
    audit = dict(sources=stamp, seconds=perf_counter()-start, bootstrap=dict(seed=191223,draws=20000),
                 versions=dict(numpy=np.__version__, torch=str(T.G.torch.__version__),mujoco=X.L.mj.__version__,
                 gym=X.L.gym.__version__,robotics=X.L.gr.__version__, executable=sys.executable),
                 warnings=dict(counts),physical=physical_checks,gru_refits=refit,
                 views=checks,paired_changes=comparison, discrepancies=ISSUES)
    with TARGET.open("x") as f:
        json.dump(audit,f,indent=2,allow_nan=False)
    print("finished",audit["seconds"],"warnings",counts,"discrepancies",ISSUES)


if __name__ == "__main__":
    run()
