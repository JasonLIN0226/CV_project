"""Local CPU contract checks for the frozen Mem-0 demonstration decoder."""

from importlib.util import find_spec
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from scripts.evaluate import native_rmbench_demos as demos


BASE = Path(__file__).resolve().parents[1] / "build/native_bench"
TOOLS = (BASE / "RMBench-fbd96fc57adef6d2915034fdefbc3f85899873c2" /
         "policy/Mem-0/scripts/tools_for_deploy")


def fixture(n=12):
    row = dict(episode_index=4, task=demos.TASKS[0], instruction="pick it up", split="dev",
               length=n, start=456, queries=demos.queries(n), path="episodes/000004.npz")
    state = np.linspace(-1.5, 1.5, n * 16, dtype=np.float32).reshape(n, 16)
    state[:, [6, 13]] = 0
    state[:, 14:] = [0.3, 0.8]
    t = np.arange(n)
    table = {"observation.state": state.tolist(), "action": state[np.minimum(t+1, n-1)].tolist(),
             "frame_index": t, "index": t + row["start"], "timestamp": t / 30,
             "episode_id": [4]*n, "episode_index": [4]*n, "task_index": [0]*n,
             "subtask": [row["instruction"]]*n, "subtask_end": (t >= n-8).astype(int)}
    stats = {}
    for name, scale in (("state", 1), ("action", 2)):
        high = np.full(16, scale, dtype=np.float32)
        high[[6, 13]] = 0
        stats[name+"_min"], stats[name+"_max"] = -high, high
    return row, table, stats


class DemoContract(unittest.TestCase):
    def test_read_before_write_and_terminal_exclusion(self):
        self.assertEqual(demos.queries(90), [])
        self.assertEqual(demos.queries(91), [60])
        self.assertEqual(demos.queries(120), [60])
        self.assertEqual(demos.queries(121), [60, 90])
        self.assertEqual(demos.CHANNELS, [*range(6), *range(7, 13), 14, 15])

    def test_normalization_and_alignment(self):
        row, table, stats = fixture()
        state, action, _ = demos.actions(table, row, stats)
        self.assertEqual(state.dtype, np.float32)
        self.assertEqual(action.dtype, np.float32)
        np.testing.assert_array_equal(state[:, [6, 13]], 0)
        np.testing.assert_array_equal(action[:, [6, 13]], 0)
        np.testing.assert_allclose(state[:, 14:], np.asarray(table["observation.state"])[:, 14:])
        np.testing.assert_allclose(action[:, 0], np.asarray(table["action"])[:, 0]/2, atol=1e-7)
        np.testing.assert_array_equal(action[-1], action[-2])
        self.assertEqual(state[0, 0], -1.)
        for key in ("frame_index", "index", "episode_id", "episode_index", "task_index",
                    "timestamp", "subtask", "subtask_end", "action", "observation.state"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                row, table, stats = fixture()
                table[key][0] = [1]*16 if key in ("action", "observation.state") else 9000
                demos.actions(table, row, stats)

    def test_cross_split_duplicates(self):
        rows = [dict(episode_index=i, split="train" if i < 2 else "dev", first_rgb_sha256=i,
                     rgb_sha256=i, raw_state_sha256=i) for i in range(3)]
        self.assertFalse(any(demos.duplicates(rows).values()))
        rows[1]["first_rgb_sha256"] = rows[0]["first_rgb_sha256"]
        rows[2]["raw_state_sha256"] = rows[1]["raw_state_sha256"]
        groups = demos.duplicates(rows)
        self.assertEqual(groups["first_rgb_sha256"], [dict(ids=[0, 1], crosses_split=False)])
        self.assertEqual(groups["raw_state_sha256"], [dict(ids=[1, 2], crosses_split=True)])

    @unittest.skipUnless(TOOLS.is_dir() and (BASE / "released/norm_stats.json").is_file(),
                         "Optional public source and statistics absent")
    def test_native_helpers(self):
        _, stats = demos.deployment(BASE / "released")
        native = runpy.run_path(str(TOOLS / "normlization.py"))
        to_pil = runpy.run_path(str(TOOLS / "image_utils.py"))["to_pil"]
        rng = np.random.default_rng(1234)
        rgb = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        np.testing.assert_array_equal(demos.resize(rgb), np.asarray(to_pil(rgb, (224, 224))))
        for name in ["action", "state"]:
            x = rng.normal(size=(19, 16)).astype(np.float32)
            expected = [native["normalize_arms"](v, None, None, stats[name+"_min"],
                                                  stats[name+"_max"], arm_dims=14) for v in x]
            np.testing.assert_array_equal(demos.normalize(x, stats, name), expected)

    @unittest.skipUnless(find_spec("pyarrow") and find_spec("av"), "PyArrow or PyAV absent")
    def test_decode_restart_and_corruption(self):
        import av
        import pyarrow as pa
        import pyarrow.parquet as pq
        row, table, stats = fixture()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            pq.write_table(pa.table(table), base / "commands.parquet")
            with av.open(str(base / "camera.mp4"), mode="w") as video:
                stream = video.add_stream("mpeg4", rate=30)
                stream.width, stream.height = 320, 240
                stream.thread_count = 1
                pixels = np.zeros((240, 320, 3), np.uint8)
                for i in range(row["length"]):
                    pixels[..., 0] = 150 + i*5
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    video.mux(stream.encode(frame))
                video.mux(stream.encode())
            paths = [base / "commands.parquet", base / "camera.mp4"]
            self.assertIsNone(demos.resume(row, base))
            result = demos.decode(row, paths, base, stats)
            self.assertEqual(demos.resume(row, base), result)
            with self.assertRaises(ValueError):
                demos.images(paths[1], row["length"]+1)
            path = base / row["path"]
            self.assertEqual(json.loads(path.with_suffix(".json").read_text()), result)
            with np.load(path, allow_pickle=False) as x:
                rgb = x["rgb"]
                self.assertEqual(rgb.shape, (12, 224, 224, 3))
                self.assertGreater(int(rgb[-1, 42, 42, 0]), 190)
                self.assertLess(int(rgb[-1, 42, 42, 2]), 12)
                self.assertEqual(x["queries"].dtype, np.int64)
                self.assertEqual(x["split"].item(), "dev")
            with path.open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "corrupted"):
                demos.resume(row, base)


if __name__ == "__main__":
    unittest.main()
