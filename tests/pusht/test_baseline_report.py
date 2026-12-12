import importlib.util
import json
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[2] / "scripts/aggregate_results/pusht_baselines.py"
spec = importlib.util.spec_from_file_location("pusht_report", script)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def test_pusht_uses_the_four_task_panel_in_both_settings(tmp_path):
    saved = report.ROOT / "runs/pusht_baselines_20261204"
    summary = json.loads((saved / "summary.json").read_text())
    report.write_panel(tmp_path, summary)
    page = (tmp_path / "panel.html").read_text()
    payload = page.split("<script>const SPEC = ", 1)[1].split(";</script>", 1)[0]
    panel = json.loads(payload)
    assert page.count('id="page"') == 1
    assert len(panel["views"]) == 2
    for version, view in zip(report.VERSIONS, panel["views"], strict=True):
        assert view["name"].startswith(version)
        assert [unit["name"] for unit in view["units"]] == [
            "Gate", "Synergy", "Motion v2", "PushT, hidden centre of gravity",
        ]
        task = view["units"][-1]
        figure = task["figure"]
        expected = {f"pusht_{key}": row["h12"]["mse"] for key, row in summary["versions"][version].items()}
        assert figure["type"] == "bars" and figure["values"] == expected
        assert "pusht_weaver_sparse" in expected
        assert "pusht_full_history_imitation" in expected
        assert len(figure["rows"]) == len(expected) == 28 and set(figure["rows"]) == expected.keys()
        assert all(src.startswith("data:image/png;base64,")
                   for row in task["example"]["rows"] for src in row["images"])
        gate, _, motion, _ = view["units"]
        assert gate["figure"]["values"]["gate_weaver_sparse"] == pytest.approx(53.9930555556)
        motion_summary = json.loads((saved.parent / "motion_v2_baselines_20261204/summary.json").read_text())
        for method, result in motion_summary["intervals"]["ordinary"].items():
            if "/" not in method:
                assert motion["figure"]["values"]["motion_" + method] == result["mse"][0]
        assert "Literature baselines were not run" not in motion["footnote"]
        assert len(motion["figure"]["rows"]) == len(set(motion["figure"]["rows"]))
    assert panel["views"][0]["units"][-1]["example"] != panel["views"][1]["units"][-1]["example"]


def test_paired_interval_clusters_all_siblings_and_seeds(tmp_path):
    episode_ids = [f"group{family:02d}_s{sib}" for family in range(32) for sib in range(3)]
    family_ids = [eid.split("_")[0] for eid in episode_ids]
    offsets = (-0.1, 0.0, 0.1)
    for seed, offset in zip(report.SEEDS, offsets):
        root = tmp_path / "v5c" / f"seed_{seed}"
        root.mkdir(parents=True)
        ours = {"id": episode_ids, "family_id": family_ids, "h12_mse": [2.0] * len(episode_ids)}
        baseline = [2.0 + offset + (1 if int(fid[5:]) < 16 else -1) for fid in family_ids]
        other = {"id": list(reversed(episode_ids)), "h12_mse": list(reversed(baseline))}
        (root / "controls.json").write_text(json.dumps({"episodes_by_method": {"deletion_cost": ours}}))
        (root / "pafu_kv_aux.json").write_text(json.dumps({"episodes": other}))

    paired = report.paired_comparison(tmp_path, "pafu_kv_aux")
    assert paired["scene_families"] == 32
    assert paired["mse_difference"] == pytest.approx(0, abs=1e-8)
    assert paired["percentile_ci95"] == pytest.approx([-0.375, 0.375])


def test_descriptor_fingerprint_uses_file_bytes_and_episode_ids(tmp_path):
    import numpy as np
    script = Path(__file__).resolve().parents[2] / "scripts/encode/dinov2_pusht.py"
    spec = importlib.util.spec_from_file_location("pusht_dinov2", script)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    (tmp_path / "metadata.json").write_text("{}\n")
    records = [{"id": "second"}, {"id": "first"}]
    for i, record in enumerate(records):
        np.save(tmp_path / f"{record['id']}.npy", np.full((2, 768), i, dtype=np.float32))
    original = encoder.fingerprint(tmp_path, records)
    assert encoder.fingerprint(tmp_path, records[::-1]) == original
    np.save(tmp_path / "first.npy", np.full((2, 768), 2, dtype=np.float32))
    assert encoder.fingerprint(tmp_path, records)["descriptor_sha256"] != original["descriptor_sha256"]
