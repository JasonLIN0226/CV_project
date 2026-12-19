"""Exercise integrity rejection on temporary fixtures. No simulator or model calls."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.evaluate import acquisition_content_control as guard


class TestLock(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "runs" / guard.STUDY
        self.scratch = self.root / "dummy"
        self.home.mkdir(parents=True)
        self.design = self.root / "runs" / guard.REHEARSAL / "design.json"
        self.design.parent.mkdir(parents=True)
        self.design.write_text((guard.ROOT / "runs" / guard.REHEARSAL / "design.json").read_text())
        self.source = self.root / "torch" / "acquisition_content_replication.sbatch"
        self.source.parent.mkdir()
        self.source.write_text("fixture")
        self.weights = self.scratch / "reproduction" / "model"
        self.weights.parent.mkdir(parents=True)
        self.weights.write_text("fixture")
        self.replay = self.home / "audit"
        self.replay.write_text("fixture")
        self.manifest = self.home / "candidate.json"
        self.approval = self.home / "approval.json"
        self.spec = dict(replay_passed=True, sources={str(self.source.relative_to(self.root)): guard.sha(self.source)},
                         evidence={"audit": guard.sha(self.replay)}, weights={"model": guard.sha(self.weights)},
                         runtime={"score": dict(device="cpu")}, design=guard.read(self.design))
        self.lock()

    def lock(self):
        self.manifest.write_text(json.dumps(self.spec))
        self.approval.write_text(json.dumps(dict(decision="approve_single_fresh_v5c_run",
                                                 manifest_sha256=guard.sha(self.manifest))))

    def fixture(self):
        argv = [__file__, "--scratch", str(self.scratch), "--mode", "replication"]
        with patch.object(guard, "ROOT", self.root), patch.object(guard, "FILES", list(self.spec["sources"])), \
                patch.object(sys, "argv", argv), patch.object(sys, "addaudithook"):
            return guard.Study("score")

    def test_requires_approval_and_digest(self):
        self.approval.unlink()
        with self.assertRaises(FileNotFoundError):
            self.fixture()
        self.approval.write_text("{}")
        with self.assertRaises(PermissionError):
            self.fixture()
        self.lock()
        self.manifest.write_text(self.manifest.read_text()+" ")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.fixture()

    def test_replay_and_frozen_files(self):
        self.spec["replay_passed"] = False
        self.lock()
        with self.assertRaises(PermissionError):
            self.fixture()
        self.spec["replay_passed"] = True
        self.lock()
        for path in (self.source, self.weights, self.replay):
            with self.subTest(changed=path.name):
                path.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    self.fixture()
                path.write_text("fixture")
        self.design.write_text(json.dumps({**self.spec["design"], "families": 31}))
        with self.assertRaisesRegex(ValueError, "Changed prespecified study"):
            self.fixture()

    def test_receipt_and_runtime(self):
        run = self.fixture()
        self.assertTrue(run.staged.is_relative_to(self.scratch))
        with self.assertRaisesRegex(ValueError, "Runtime"):
            run.runtime(dict(device="cuda"))
        run.runtime(dict(device="cpu"))
        record = run.out / "encode.json"
        artifact = run.staged / "features"
        artifact.write_text("fixture")
        record.write_text(json.dumps(dict(stage="encode", signature=run.signature, complete=True,
                                           files={artifact.name: guard.sha(artifact)})))
        run.previous("encode")
        artifact.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            run.previous("encode")
        run.receipt.write_text("{}")
        with self.assertRaises(FileExistsError):
            self.fixture()

    def test_reserved_paths_rejected(self):
        for name in ("evaluation_only/fake", "evaluation/fake", "observation_index.json", "cog_evaluation_fake"):
            with self.assertRaises(PermissionError):
                guard.forbid("open", [name])


if __name__ == "__main__":
    unittest.main()
