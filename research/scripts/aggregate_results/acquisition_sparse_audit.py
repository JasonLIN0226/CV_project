"""Train-only numerical replay of frozen PushT forecasts and sampled memory gradients."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil, comb, log, log1p
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from scripts.train_scorer import acquisition_sparse_run as R

Z = R.Z
WORK = Path('build/acquisition_crossover_local_20261212')
OUT = Path('runs/acquisition_sparse_20261214')
SEED = 113
FIRST = 6


def hash_bytes(x):
    return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def vector(grad):
    return torch.cat([p.detach().flatten() for p in grad])


def max_error(actual, expected, tol):
    assert actual.shape == expected.shape
    value = (actual.detach().double()-expected.detach().double()).abs().max().item()
    assert value <= tol, (actual.shape, value, tol)
    return value


@torch.no_grad()
def direct(model, batch, rows, tape):
    """Walk each trajectory on its own. No sorting, row sharing or pair indexing."""
    paths = tape.size(2) if tape is not None else 1
    shape = (51, len(rows), paths)
    losses = torch.zeros(*shape, 2, dtype=torch.float64)
    memory = torch.full((*shape, 2), -1)
    deleted = torch.full(shape, -1)
    policy_features, column = [], []
    basis = batch.b['basis'].double()
    assert basis.shape == (5120, 128)
    for i, row in enumerate(rows.tolist()):
        p, actions = batch.d['p'][row], batch.d['actions'][row]
        q = int(batch.stops[row])
        def previous(h):
            return actions[h-1] if h else torch.zeros(2)
        for j in range(paths):
            keep = [0, 1]
            ctx, slots = [], []
            for t in range(FIRST, q+1):
                s = t-FIRST
                keep.append(t-4)
                assert keep == sorted(set(keep)) and len(keep) == 3
                recent = list(range(t-3, t+1))
                centre = p[recent].mean(0)
                features = torch.stack([torch.cat((p[h], p[h]-p[t], p[t], centre,
                    torch.tensor([log1p(t-h)/log(65)]), previous(h), actions[t-1])) for h in keep])
                logits = model(features[None])[0]
                if tape is None:
                    drop = int(logits.argmax())
                else:
                    p0, p1, _ = logits.double().softmax(0).tolist()
                    u = float(tape[s, i, j])
                    drop = 0 if u < p0 else (1 if u < p0+p1 else 2)
                keep.pop(drop)
                deleted[s, i, j] = drop
                memory[s, i, j] = torch.tensor(keep)
                policy_features.append(features)
                column.append((s, i, j))
                ctx.append(torch.cat([torch.cat([p[h], previous(h)]) for h in recent]
                                     + [actions[t:t+12].flatten()]))
                slots.append(torch.stack([torch.cat((p[h], previous(h), torch.tensor([(t-h)/64.])))
                                          for h in keep]))
            obs, z = torch.stack(ctx), torch.stack(slots)
            coeff = batch.base(obs)+batch.adapter(obs, z, torch.ones(z.shape[:2], dtype=torch.bool))
            target = batch.y['y'][row, FIRST:q+1].double()
            norm2 = batch.y['squared'][row, FIRST:q+1].double()
            pred2 = (coeff.double() @ basis.T).square().sum(-1)
            inner = (coeff.double()*target).sum(-1)
            losses[:len(obs), i, j] = (pred2-2*inner+norm2) / basis.size(0)
    assert losses.min() >= 0
    return dict(memory=memory, deleted=deleted, costs=losses, column=tuple(torch.tensor(column).T),
                features=torch.stack(policy_features))


def credit(model, ref, mixed):
    """Differentiate the logits manually up to the model Jacobian, with explicit suffix sums."""
    costs = ref['costs'].mean(-1)
    weights = torch.zeros_like(costs)
    future, contrast = torch.zeros_like(costs), torch.zeros_like(costs)
    _, n, k = costs.shape
    for i in range(n):
        length = int((ref['deleted'][:, i, 0] >= 0).sum())
        if mixed:
            weights[:length-1, i] = .5/(length-1)
            weights[length-1, i] = .5
        else:
            weights[length-1, i] = 1.
        for s in range(length):
            values = (costs[s:length, i]*weights[s:length, i]).sum(0)
            future[s, i] = values
            contrast[s, i] = (values[:, None]-values[None, :]).sum(1)/(k-1)
    assert (weights.sum(0)-1.).abs().max() < 1e-12
    assert contrast.sum(2).abs().max() < 1e-12
    col = ref['column']
    logits = model(ref['features'])
    probability = logits.detach().double().softmax(1)
    chosen = torch.nn.functional.one_hot(ref['deleted'][col], 3).double()
    logp = torch.zeros_like(costs)
    logp[col] = (probability.log()*chosen).sum(1)
    tangent = (chosen-probability) * contrast[col][:, None] / (k*n)
    grad = vector(torch.autograd.grad(logits, tuple(model.parameters()), tangent.float()))
    assert grad.norm() > 0
    return dict(costs=weights*costs, returns=future, risk=future[0], logp=logp,
                credit=contrast/(k*n), gradient=grad, objective=(contrast*logp).sum(0).mean(1))


class Capture(Z.SparseBatch):
    @torch.no_grad()
    def _price(self, rows, step, memory, counts):
        price = super()._price(rows, step, memory, counts)
        self.query = (rows, step, memory, price)
        return price


def trace(batch, model, rows, tape):
    hooks, calls, state = [], {}, {}
    def count(name):
        calls[name] = []
        def record(module, args, out):
            calls[name].append(len(out))
        return record
    standard = Z.reinforce
    def wrap(logp, weighted):
        state.update(logp=logp, weighted=weighted)
        return standard(logp, weighted)
    for name, mod in [('base', batch.base), ('adapter', batch.adapter), ('selector', model)]:
        hooks.append(mod.register_forward_hook(count(name)))
    try:
        if tape is None:
            loss, history, _ = batch.greedy(model, rows)
            state.update(loss=loss, history=history)
        else:
            with patch.object(Z, 'reinforce', wrap):
                obj, risk, lp = batch.estimate(model, rows, tape)
            assert not any(v.requires_grad for v in (risk, lp, state['weighted']))
            grad = torch.autograd.grad(obj.mean(), (state['logp'], *model.parameters()))
            state.update(gradient=vector(grad[1:]), credit=grad[0], risk=risk, objective=obj.detach(), logp=lp)
    finally:
        for h in hooks:
            h.remove()
    assert all(p.grad is None and not p.requires_grad
               for m in (batch.adapter, batch.base) for p in m.parameters())
    return state, calls


def verify(source, model, rows, ref, tape=None, expected=None, *, dedup=True, mixed=True, chunk=8192):
    batch = Capture(source.d, source.y, source.b, source.base, source.adapter,
                    deduplicate=dedup, mixed=mixed, chunk=chunk)
    state, calls = trace(batch, model, rows, tape)
    ids, clock, memory, costs = batch.query
    n, k = len(rows), ref['costs'].size(2)
    end = source.stops[rows]-FIRST
    active = torch.arange(51)[:, None] <= end
    sampled = active if mixed or tape is None else torch.arange(51)[:, None] == end
    order = torch.tensor([rows.tolist().index(i) for i in ids.tolist()])
    assert Counter(zip(clock.tolist(), order.tolist())) == Counter(map(tuple, sampled.nonzero().tolist()))
    assert torch.equal(memory, ref['memory'][clock, order])
    keys = set()
    for s, i in sampled.nonzero().tolist():
        for u, v in ref['memory'][s, i].tolist():
            keys.add((int(rows[i]), s+FIRST, u, v))
    submitted = int(sampled.sum())*k
    distinct_clocks = len({key[:2] for key in keys})
    evaluated = len(keys) if dedup else submitted
    decisions = int(active.sum())*k
    counts = dict(updates=int(tape is not None), paths=n*k, active_decisions=decisions,
                  sampled_queries=submitted, reader_calls=evaluated, base_calls=distinct_clocks,
                  adapter_batches=ceil(evaluated/chunk), base_batches=ceil(distinct_clocks/chunk),
                  selector_calls=decisions, selector_batches=int(end.max()+1))
    assert batch.counts == counts, (batch.counts, counts)
    for name, log in calls.items():
        assert len(log) == counts[name+'_batches']
        assert sum(log) == counts[('reader' if name == 'adapter' else name)+'_calls']
    errors = dict(per_horizon=max_error(costs, ref['costs'][clock, order], 1e-5))
    summary = dict(counts=counts, unique_forecasts=len(keys), chunk=chunk,
                   deduplicate=dedup, max_abs_error=errors, memory_sha256=hash_bytes(ref['memory']))
    if tape is None:
        assert torch.equal(state['history'].transpose(0, 1), ref['memory'][:, :, 0])
        errors['greedy'] = max_error(state['loss'].transpose(0, 1), ref['costs'][:, :, 0], 1e-5)
        return summary
    terminal = int(end.max()+1)
    remaining = torch.stack([state['weighted'][s:].double().sum(0) for s in range(terminal)])
    errors['returns'] = max_error(remaining, expected['returns'], 1e-5)
    errors['weighted'] = max_error(state['weighted'], expected['costs'], 1e-5)
    for name in ('risk', 'objective', 'logp', 'gradient', 'credit'):
        errors[name] = max_error(state[name], expected[name], 2e-5)
    summary['relative_gradient_l2'] = float((state['gradient']-expected['gradient']).norm()
                                             / expected['gradient'].norm())
    assert summary['relative_gradient_l2'] < 2e-4
    summary.update(mean_risk=float(state['risk'].mean()), gradient_l2=float(state['gradient'].norm()),
                   tape_sha256=hash_bytes(tape))
    batch.reset_counts()
    loss = batch.loss(model, rows, tape)
    grad = vector(torch.autograd.grad(loss.mean(), tuple(model.parameters())))
    assert batch.counts == counts
    errors['loss'] = max_error(loss, expected['risk'].mean(1), 1e-5)
    errors['loss_gradient'] = max_error(grad, state['gradient'], 1e-9)
    return summary


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    R.guards()
    opened = set()
    def check(event, args):
        if event == 'open' and isinstance(args[0], (str, Path)):
            f = Path(args[0])
            if f.suffix == '.pt':
                assert f.name in {'train.pt', 'bases.pt', 'reader.pt', 'train_clocks.pt'}, f
                opened.add(str(f))
    sys.addaudithook(check)
    cpu = torch.device('cpu')
    root, base, adapter, meta = R.package(WORK, 'v5b', 17, cpu)
    stream, receipt = R.batch(WORK, 'v5b', 'train', root, base, adapter, cpu)
    assert receipt['split'] == 'train' and receipt['count'] == len(stream.stops) == 2880
    assert R.A.R == 4 and Z.F.FIRST == FIRST and tuple(R.A.HORIZONS) == (6, 12)
    rows = torch.tensor([int((stream.stops == q).nonzero()[0, 0]) for q in (50, 56, 53)])
    assert stream.steps == 51
    torch.manual_seed(SEED)
    model = R.F.R.Scorer().train()
    weights = hash_bytes(vector(model.parameters()))
    frozen = hash_bytes(vector([*base.parameters(), *adapter.parameters()]))
    report = {}
    for k in (4, 16):
        tape = torch.rand(51, len(rows), k, generator=torch.Generator().manual_seed(SEED+51000))
        ref = direct(model, stream, rows, tape)
        truth = credit(model, ref, True)
        report[f'mixed{k}'] = verify(stream, model, rows, ref, tape, truth)
        report[f'mixed{k}_uncached'] = verify(stream, model, rows, ref, tape, truth, dedup=False, chunk=37)
        if k == 4:
            report['terminal4'] = verify(stream, model, rows, ref, tape, credit(model, ref, False),
                                         mixed=False, chunk=5)
    greedy = direct(model, stream, rows, None)
    report['greedy'] = verify(stream, model, rows, greedy, chunk=37)
    assert weights == hash_bytes(vector(model.parameters()))
    assert frozen == hash_bytes(vector([*base.parameters(), *adapter.parameters()]))
    q = stream.stops.tolist()
    clocks = sum(v-FIRST+1 for v in q)
    dense = sum((t-3)*(t-4)//2 for v in q for t in range(FIRST, v+1))
    assert dense == sum(comb(v-2, 3)-1 for v in q) and clocks == receipt['queries']
    assert len(opened) == 4
    sources = [Path(m.__file__) for m in (R, Z, R.A, Z.B, Z.F, Z.F.R)] + [Path(__file__)]
    return dict(torch=str(torch.__version__), cpu_threads=torch.get_num_threads(),
                training_artifacts=sorted(opened), train=receipt, model_sha256=meta['checkpoint_sha256']['reader.pt'],
                selector_sha256=weights, selector_seed=SEED, rows=rows.tolist(),
                decisions=(stream.stops[rows]-FIRST+1).tolist(), full_training_queries_per_pass=clocks,
                full_training_dense_pairs_once=dense, optimizer_steps=0, checks=report,
                code={str(p.resolve().relative_to(R.ROOT)):R.A.sha(p) for p in sources})


if __name__ == '__main__':
    result = run()
    print(json.dumps(result, indent=2))
    if '--save' in sys.argv:
        with (OUT/'audit.json').open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
