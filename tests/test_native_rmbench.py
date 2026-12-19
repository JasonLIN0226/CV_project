import argparse
import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.aggregate_results.native_rmbench import N, TASKS, audit, paired, read_log
from scripts.evaluate.native_rmbench_fifo import SOURCE, RECEIPT, command, run, verify_source


BASE = Path(__file__).resolve().parents[1] / "build/native_bench"
ROOT = BASE / f"RMBench-{SOURCE}"
CACHE = BASE / "released"


def fake_log(task):
    return "\n".join([f"Eval log for {task} | Mem-0 | demo_clean | m1mix", "Timestamp: test", ""] +
                     [f"episode_id={i}, seed={100000 + 2*i}, result=Fail" for i in range(N)])


class TestM1(unittest.TestCase):
    def test_log_contract(self):
        task = TASKS[0]
        raw = fake_log(task)
        self.assertEqual(list(read_log(raw, task)), list(range(100000, 100000+2*N, 2)))
        for bad in (raw.replace(task, TASKS[1]), raw.replace("demo_clean", "other"),
                    raw.replace("episode_id=1,", "episode_id=0,"),
                    raw.replace("100002", "100000"), raw.replace("Fail", "Unknown"),
                    raw.rsplit("\n", 1)[0]):
            with self.assertRaises(ValueError):
                read_log(bad, task)

    def test_pairing(self):
        ref = {t: read_log(fake_log(t), t) for t in TASKS}
        ref[TASKS[0]][100000] = 1
        other = {t: dict(reversed(list(v.items()))) for t, v in ref.items()}
        other[TASKS[0]].update({100000: 0, 100004: 1})
        other[TASKS[1]][100006] = 1
        result = paired(ref, other, draws=200)
        self.assertEqual(result["mean_delta_pp"], 0.2)
        self.assertEqual(result["paired_seed_bootstrap"]["n_seeds"], N)
        self.assertEqual(result["tasks"][TASKS[0]], dict(successes=1, wins=1, losses=1,
                                                         ties=98, delta_pp=0.0))
        other[TASKS[1]][100001] = other[TASKS[1]].pop(100000)
        with self.assertRaisesRegex(ValueError, "seed set"):
            paired(ref, other)
        with self.assertRaisesRegex(ValueError, "task set"):
            paired(ref, {})

    def test_execution_gate(self):
        task = TASKS[0]
        text = fake_log(task)
        expected = read_log(text, task)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = ("from pathlib import Path\n"
                    "print('[deploy] min/max state min')\n"
                    "print('[deploy] checkpoint loaded: model')\n"
                    f"d=Path('eval_result/{task}/Mem-0/demo_clean/m1mix/mock')\n"
                    "d.mkdir(parents=True)\n"
                    f"(d/'eval_log.txt').write_text({text!r})\n")
            with patch("builtins.print"):
                run(root, root/"ok", task, [sys.executable, "-c", code], expected)
            self.assertEqual((root/"ok/eval_log.txt").read_text(), text)
            with self.assertRaisesRegex(ValueError, "seed set"):
                run(root, root/"bad", task, [sys.executable, "-c", code], {123: 1})
            self.assertFalse((root/"bad/eval_log.txt").exists())
            with self.assertRaisesRegex(RuntimeError, "missing keys"):
                run(root, root/"untrained", task, [sys.executable, "-c",
                    "print('[deploy] missing keys: attention')"], expected)
            self.assertFalse((root/"untrained/eval_log.txt").exists())

    @unittest.skipUnless((CACHE / "task_instructions.json").is_file(), "Public text release absent")
    def test_release(self):
        logs, report = audit(CACHE)
        self.assertEqual(report, json.loads(RECEIPT.read_text()))
        self.assertEqual(report["successes"], 283)
        identical = paired(logs, logs, draws=200)
        self.assertEqual(identical["mean_delta_pp"], 0)
        self.assertEqual(identical["paired_seed_bootstrap"]["n_seeds"], 154)
        self.assertEqual(identical["paired_seed_bootstrap"]["mean_delta_pp_95"], [0, 0])

    @unittest.skipUnless(ROOT.is_dir() and CACHE.is_dir(), "Optional upstream source absent")
    def test_upstream_parser(self):
        import yaml
        verify_source(ROOT)
        # Run only the pinned CLI parser without loading the simulator or policy.
        tree = ast.parse((ROOT / "script/eval_policy.py").read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name == "parse_args_and_config"]
        scope = dict(argparse=argparse, yaml=yaml)
        exec(compile(tree, "eval_policy.py", "exec"), scope)
        info = json.loads((CACHE / "task_instructions.json").read_text())
        for task in TASKS:
            argv = command(task, CACHE, BASE / "model.pt")
            with patch.object(sys, "argv", argv[2:]):
                cfg = scope["parse_args_and_config"]()
            self.assertEqual(cfg["task_name"], task)
            self.assertEqual(cfg["global_task"], info["tasks"][task]["global_task"])
            self.assertEqual(cfg["state_stats_path"], str(CACHE / "norm_stats.json"))
            for key, expected in dict(seed=0, action_horizon=30, task_config="demo_clean",
                                      ckpt_setting="m1mix", instruction_type="unseen").items():
                self.assertEqual(cfg[key], expected)
            bank = cfg["execution_module"]["memory_bank"]
            self.assertEqual((bank["window_size"], bank["initial_anchor_size"]), (30, 1))


if __name__ == "__main__":
    unittest.main()
