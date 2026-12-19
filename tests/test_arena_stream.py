"""Bounded archive checks and a pinned PrediMem planner replay with a mock VLM."""

import ast
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from bounded_memory.methods.arena_stream import ArenaStream, Decision


REVISION = "830a31ae7c08fb99f514843275cd264a2bf36f16"
ROOT = Path(__file__).resolve().parents[1] / "build/rma_local" / f"RoboMemArena-{REVISION}/evaluation_benchmark"
PLANNER = ROOT / "async_vlm26_reference/eval_fullvlm26_async_vlm_vla.py"
MERGE = ROOT / "openpi_minimal_runtime/keyframe_selection.py"


def frames(t, n=5):
    def rgb(value):
        return np.full((2, 3, 3), value % 256, dtype=np.uint8)

    return [(rgb(i), rgb(37 - i)) for i in range(t - n + 1, t + 1)]


def feed(store, t, labels, n=5):
    return store.commit(store.begin(t, frames(t, n)), labels)


class TestArenaStream(unittest.TestCase):
    def test_prewrite_inputs_duplicates_and_upper_median(self):
        store = ArenaStream(6, d_merge=2)
        feed(store, 4, [1, 1, 3])
        self.assertEqual(store.pending_indices, (0, 2))
        query = store.begin(9, frames(9))
        self.assertEqual(query.memory, ())
        store.commit(query, [1, 2])
        self.assertEqual(store.read_indices, (0,))
        query = store.begin(14, frames(14))
        self.assertEqual(query.memory[0].votes, 2)
        self.assertEqual([int(x[0][0, 0, 0]) for x in query.planner_inputs()], [0, 37, 10, 27])
        store.commit(query, [])
        self.assertEqual(store.read_indices, (0, 6))

    def test_pending_labels_participate_in_temporal_cluster(self):
        store = ArenaStream(3, d_merge=6)
        feed(store, 4, [2])
        feed(store, 9, [2])
        self.assertEqual(store.stored_indices, (1,))
        self.assertEqual(store.read_indices, ())
        feed(store, 15, [])
        self.assertEqual(store.read_indices, (6,))

    def test_no_resurrection_after_rejection_or_eviction(self):
        pools = []

        def choose(pool):
            pools.append((pool.step_idx, tuple(f.index for f in pool.candidates)))
            return 2 if pool.candidates[-1].index == 2 else 1

        store = ArenaStream(2, d_merge=0, evict=choose)
        feed(store, 4, [1, 2, 3, 4])
        drops = feed(store, 17, [1])
        self.assertEqual(pools, [(17, (0, 1, 2)), (17, (0, 1, 3))])
        self.assertEqual(drops, (Decision(2, 2), Decision(3, 1)))
        self.assertEqual([d.rejected for d in drops], [True, False])
        self.assertEqual(store.stored_indices, (0, 3))
        feed(store, 22, [])
        self.assertEqual(store.read_indices, (0, 13))
        with self.assertRaises(ValueError):
            store.begin(4, frames(4))

    def test_snapshot_survives_skips_and_outlives_original_arrays(self):
        store = ArenaStream(1, d_merge=0)
        original = frames(0)
        query = store.begin(0, original)
        old = weakref.ref(query.recent[0].main)
        original[0][0].fill(127)
        store.commit(query, [1])
        del query
        feed(store, 45, [1])
        query = store.begin(60, frames(60))
        self.assertEqual(query.memory[0].index, -4)
        self.assertEqual(query.memory[0].main[0, 0, 0], 252)
        store.commit(query, [])
        del query
        self.assertIsNone(old())
        self.assertEqual(store.read_indices, (41,))

    def test_prompt_limit_is_independent_of_capacity(self):
        store = ArenaStream(3, k_max=1, d_merge=0)
        feed(store, 4, [1, 2, 3])
        feed(store, 9, [])
        self.assertEqual(store.stored_indices, (0, 1, 2))
        self.assertEqual(store.read_indices, (2,))
        empty = ArenaStream(0)
        for t in [0, 5, 15]:
            feed(empty, t, [1, 3])
            self.assertEqual((empty.stored_indices, empty.pending_indices), ((), ()))

    def test_long_stream_caps_all_retained_candidates(self):
        store = ArenaStream(7, k_max=2, d_merge=1)
        for t in range(1000):
            feed(store, t, [1, 2, 3, 4, 5])
            self.assertLessEqual(len(store.stored_indices), 7)
            self.assertLessEqual(len(store.read_indices), 2)
            self.assertLessEqual(len(store.pending_indices), 5)
        self.assertEqual(store.stored_indices, tuple(range(988, 995)))
        self.assertEqual(store.pending_indices, tuple(range(995, 1000)))

    def test_stale_or_foreign_callbacks(self):
        bank = ArenaStream(2)
        first = bank.begin(0, frames(0))
        with self.assertRaises(RuntimeError):
            bank.begin(5, frames(5))
        bank.reset()
        second = bank.begin(0, frames(0))
        with self.assertRaises(RuntimeError):
            bank.commit(first, [1])
        with self.assertRaises(RuntimeError):
            ArenaStream(2).commit(second, [1])
        bank.cancel(second)
        with self.assertRaises(RuntimeError):
            bank.commit(second, [1])
        feed(bank, 10, [4])
        self.assertEqual(bank.pending_indices, (9,))

    def test_invalid_votes_and_drops_do_not_partially_commit(self):
        for bad in [True, 0.5, -1, 2, [1]]:
            drops = iter([0, bad])
            bank = ArenaStream(1, evict=lambda pool: next(drops))
            feed(bank, 4, [1, 2, 3])
            query = bank.begin(9, frames(9))
            for invalid in [0, 6, 1.5, True]:
                with self.assertRaises((IndexError, TypeError)):
                    bank.commit(query, [2, invalid])
            with self.assertRaises((IndexError, TypeError)):
                bank.commit(query, [2])
            self.assertEqual(bank.stored_indices, ())
            self.assertEqual(bank.pending_indices, (0, 1, 2))
            bank.cancel(query)

    def test_invalid_windows(self):
        for kwargs in [dict(budget=-1), dict(budget=1, k_max=-1), dict(budget=True),
                       dict(budget=1, n_recent=0), dict(budget=2, d_merge=-1)]:
            with self.assertRaises((ValueError, TypeError)):
                ArenaStream(**kwargs)
        bank = ArenaStream(2)
        for t, context in [(-1, frames(0)), (5, []), (5, frames(5, 6))]:
            with self.assertRaises(ValueError):
                bank.begin(t, context)
        feed(bank, 5, [], n=1)
        with self.assertRaises(ValueError):
            bank.begin(6, frames(6))


def pinned_functions(path, digest, names, scope):
    """Execute only pinned pure helpers and the planner step, without GPU imports."""
    source = path.read_bytes()
    if sha256(source).hexdigest() != digest:
        raise AssertionError(f"Expected native file at {REVISION}: {path.name}")
    nodes = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef)
             and node.name in names]
    if len(nodes) != len(names):
        raise AssertionError("Pinned source is missing an expected helper")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)


@unittest.skipUnless(PLANNER.is_file() and MERGE.is_file(), "Optional official RoboMemArena snapshot missing")
class TestPrediMemEquivalence(unittest.TestCase):
    def test_real_uncapped_planner_on_mocked_valid_predictions(self):
        from PIL import Image

        scope = dict(json=json, np=np, Image=Image, List=list, Dict=dict)
        pinned_functions(MERGE, "f8e52f7b385ac557e2ac4efe41a2676b4132bb98366175415282c7f25dc870d8",
                         {"build_visual_memory", "get_frames_from_indices"}, scope)
        pinned_functions(PLANNER, "29e3f1c76ac9f38ee1a10cd6f45817a22c5d789ae61d05072754ce2b5cd5d6ac",
                         {"_parse_output_no_mapping", "infer_sync"}, scope)
        seen = []
        labels = []

        class Processor:
            def apply_chat_template(self, *args, **kwargs):
                return ""

            def __call__(self, **kwargs):
                return {"input_ids": SimpleNamespace(to=lambda device: [])}

            def batch_decode(self, *args, **kwargs):
                return [json.dumps(dict(current_primitive="close drawer", keyframe_positions=labels))]

        rng = random.Random(307)
        for k_max, distance in [(0, 6), (0, 0), (2, 3)]:
            stream = ArenaStream(2048, k_max=k_max, d_merge=distance)
            native = SimpleNamespace(
                _current_subtask="inspect", use_wrist=True, use_keyframe_memory=True, step=0,
                frame_store_main={}, frame_store_wrist={}, K_main_frames=[], K_wrist_frames=[],
                K_indices_abs=[], J_hist=[], d_merge=distance, k_max=k_max, device="cpu",
                _build_messages=lambda *inputs: seen.append(inputs) or [], processor=Processor(),
                model=SimpleNamespace(generate=lambda **kwargs: []), max_new_tokens=1,
                _dump_new_keyframes=lambda: None, run_dir=None, task_info=SimpleNamespace(task_id=4),
                _append_trace=lambda item: None, logger=None,
            )
            t = 0
            with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)}):
                for _ in range(100):
                    inputs = frames(t)
                    labels[:] = [rng.randrange(1, 6) for _ in range(rng.randrange(6))]
                    q = stream.begin(t, [(Image.fromarray(m), Image.fromarray(w)) for m, w in inputs])
                    self.assertEqual(tuple(native.K_indices_abs), tuple(f.index for f in q.memory))
                    scope["infer_sync"](native, t, inputs)
                    for wanted, actual in zip(seen.pop(), q.planner_inputs(), strict=True):
                        self.assertEqual([x.tobytes() for x in wanted], [x.tobytes() for x in actual])
                    self.assertEqual(stream.commit(q, labels), ())
                    self.assertEqual(tuple(native.K_indices_abs), stream.read_indices)
                    t += rng.choice([0, 1, 2, 5, 10, 20])
