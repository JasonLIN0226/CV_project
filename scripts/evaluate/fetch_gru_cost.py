"""C speed controls on archived development inputs only, with no outcome scoring."""
import ctypes as ct
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np
import torch
from torch.nn import functional as F

from scripts.evaluate import fetch_catalog_cost as ref


SOURCE = Path(__file__).with_suffix('.c')
RACK = ref.gate.PROD
EXPORT = ref.OUT / 'gru_speed.json'
FLAGS = ['-O3', '-std=c11', '-shared', '-fPIC', '-Wall', '-Wextra']
METHODS = ('catalog', 'dp_lookup', 'gru_compact', 'gru_lookup')
STATES = np.arange(65536, dtype=np.uint32)
BYTES = np.stack((STATES >> 8, STATES & 255), axis=1).astype(np.uint8)


def elapsed(start):
    return (perf_counter_ns() - start) * 1e-9


def compile_library(directory):
    lib = str(Path(directory) / 'comparison.so')
    subprocess.run(['cc', *FLAGS, str(ref.SOURCE), str(SOURCE), '-lm', '-o', lib], check=True)
    handle = ct.CDLL(lib)
    functions = {}
    for name in METHODS:
        call = getattr(handle, name)
        call.argtypes = [ct.c_void_p, ct.c_size_t] + [ct.c_void_p] * 4
        call.restype = None
        functions[name] = call
    return functions


def dp_policy(t, p):
    start = perf_counter_ns()
    _, values = next(ref.rules(t, p))
    ranks = np.stack([np.unique(v, return_inverse=True)[1].reshape(32, 32)
                      for v in values]).astype(np.uint16)
    rank_time = elapsed(start)
    start = perf_counter_ns()
    head = np.zeros(len(BYTES), np.uint8)
    valid = BYTES[:, 0]//16 < BYTES[:, 1]//16
    for index in np.array_split(np.flatnonzero(valid), 16):
        head[index] = ref.gate.combine(BYTES[index], t)[:, :, 0].argmax(1)
    return {'catalog': (ranks, t), 'dp_lookup': (ranks, head)}, {
        'rank_seconds': rank_time, 'head_seconds': elapsed(start),
        'reachable_head_entries': int(valid.sum())}


def gru_policy(tag, seed):
    path = RACK / f'{tag}_gru{seed}.pt'
    net = ref.Controller(4)
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    net.eval()
    start = perf_counter_ns()
    encoded = net.encode(torch.arange(256, dtype=torch.uint8))
    affine = F.linear(encoded, net.cell.weight_ih, net.cell.bias_ih)
    compact = torch.cat([affine.flatten(), net.cell.weight_hh.flatten(), net.cell.bias_hh])
    assert compact.shape == (1554,) and compact.dtype == torch.float32
    encode_s = elapsed(start)
    start = perf_counter_ns()
    state = net.unpack(torch.from_numpy(BYTES))
    head = net.logits(state).sigmoid().flatten(1).argmax(1).byte().numpy()
    head_s = elapsed(start)
    start = perf_counter_ns()
    trans = np.empty((256, len(BYTES)), np.uint16)
    for i, token in enumerate(encoded):
        h = net.cell(token.expand(len(BYTES), -1), state)
        word = net.pack(h).numpy().astype(np.uint16)
        trans[i, :] = (word[:, 0] << 8) | word[:, 1]
    transition_s = elapsed(start)
    return {'gru_compact': (compact.numpy(), head), 'gru_lookup': (trans, head)}, {
        'seed': seed, 'weights_sha256': ref.sha(path),
        'weight_bytes': sum(v.numel()*v.element_size() for v in net.parameters()),
        'encode_affine_seconds': encode_s, 'head_seconds': head_s, 'transitions_seconds': transition_s}


def bind(call, x, policy, cache=False):
    first, second = policy
    assert all(u.flags.c_contiguous for u in (first, second, x))
    assert x.shape == (len(x), 16) and x.dtype == np.uint8
    act = np.empty(len(x), np.uint8)
    mem = np.empty((len(x), 2), np.uint8)
    if cache:
        args = (x.ctypes.data, len(x), first.ctypes.data, second.ctypes.data, act.ctypes.data, mem.ctypes.data)

        def run():
            call(*args)
            return act, mem
    else:
        def run():
            call(x.ctypes.data, len(x), first.ctypes.data, second.ctypes.data, act.ctypes.data, mem.ctypes.data)
            return act, mem
    return run


def parity(functions, policy, x, expected_action, expected_state):
    out = {}
    for method, static in policy.items():
        a, s = bind(functions[method], x, static)()
        act_disagree = np.flatnonzero(a != expected_action)
        state_disagree = np.flatnonzero((s != expected_state).any(1))
        out[method] = dict(static_bytes=sum(z.nbytes for z in static),
                           examples=len(x), action_mismatches=len(act_disagree),
                           state_mismatches=len(state_disagree),
                           max_absolute_state_byte_difference=int(np.abs(s.astype(int)-expected_state).max()),
                           first_disagreements=act_disagree[:10].tolist(),
                           first_state_disagreements=state_disagree[:10].tolist())
    return out


def timed(functions, policies, x, batch, cache=False, streaming=False):
    rng = np.random.default_rng(55101 + batch)
    samples = {key: [] for key in METHODS}
    seeds = []
    for block in range(42):
        seed = ref.SEEDS[block % 3]
        if streaming:
            # All batches are different within one measured pass.
            data = x[rng.permutation(len(x))]
            batches = np.split(data, len(data)//batch)
        else:
            batches = [x[rng.choice(len(x), batch, replace=False)].copy()]
        calls = {k: [bind(functions[k], b, policies[seed][k], cache) for b in batches]
                 for k in METHODS}
        if block >= 3:
            seeds.append(seed)
        for k in rng.permutation(list(METHODS)):
            run = calls[k][0]
            run()
            steps = calls[k] if streaming else [run]*100
            tic = perf_counter_ns()
            for fn in steps:
                fn()
            usec = (perf_counter_ns()-tic)/(len(steps)*batch*1000)
            if block >= 3:
                samples[k].append(usec)
    arr = {k: np.array(v) for k, v in samples.items()}
    ix = rng.integers(39, size=(10000, 39))
    med = {k: np.median(v) for k, v in arr.items()}
    boot = {k: np.median(v[ix], axis=1) for k, v in arr.items()}
    ratios = {dp: {gru: [med[dp]/med[gru], *np.quantile(boot[dp]/boot[gru], [.025, .975])]
                   for gru in METHODS[2:]} for dp in METHODS[:2]}
    return dict(cached_pointers=cache, streaming=streaming, batch_size=batch, seed_order=seeds,
                median_us_per_order=med, ratio_dp_over_gru=ratios, paired_blocks_us_per_order=samples)


def evaluate(functions, tag):
    path = RACK / f'{tag}.npz'
    with np.load(path, allow_pickle=False) as arc:
        x, p, t, action, state = (arc[k] for k in ('x', 'p', 't', 'ref', 'tokens_ref'))
    assert x.shape == (8192, 16) and p.shape == (32,)
    assert t.shape == (17, 17, 1) and t.dtype == np.float64
    dp, dp_info = dp_policy(t, p)
    dp_info['parity'] = parity(functions, dp, x, action.ravel(), state)
    assert all(v['action_mismatches'] == v['state_mismatches'] == 0 for v in dp_info['parity'].values())
    methods, checks = {}, {}
    for seed in ref.SEEDS:
        with np.load(RACK / f'{tag}_gru{seed}.npz', allow_pickle=False) as arc:
            a, m = arc['pick'].ravel(), arc['word']
        gru, info = gru_policy(tag, seed)
        info['parity'] = parity(functions, gru, x, a, m)
        info['archived_matches_torch'] = False
        ta, tm = ref.recurrent(tag, seed, x)()
        np.testing.assert_array_equal(ta, a)
        np.testing.assert_array_equal(tm, m)
        info['archived_matches_torch'] = True
        checks[seed] = info
        methods[seed] = {**dp, **gru}
        print(tag, seed, info['parity'], flush=True)
    timings = {}
    for n in (1, 128):
        timings[f'wrapper_{n}'] = timed(functions, methods, x, n)
        timings[f'cached_{n}'] = timed(functions, methods, x, n, cache=True)
    timings['streaming_128'] = timed(functions, methods, x, 128, cache=True, streaming=True)
    for key, row in timings.items():
        print(tag, key, row['median_us_per_order'], flush=True)
    return dict(dp=dp_info, gru=checks, timing=timings, input_sha256=ref.sha(path))


@torch.inference_mode()
def main():
    if EXPORT.exists():
        raise FileExistsError(EXPORT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        fn = compile_library(tmp)
        results = {tag: evaluate(fn, tag) for tag in ref.ORDERS}
    record = dict(results=results, seed_list=ref.SEEDS, flags=FLAGS,
                  compiler=subprocess.check_output(['cc', '--version'], text=True).splitlines()[0],
                  platform=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                  sources={p.name: ref.sha(p) for p in [Path(__file__), SOURCE, ref.SOURCE, Path(ref.__file__),
                             Path(__file__).with_name('physical_fetch_gru.py')]})
    with EXPORT.open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
