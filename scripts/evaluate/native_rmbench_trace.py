"""Passive M1 reset and action trace. Pairing uses only the standard library.

The native agent computes action chunks at q=0 and 30 before any learned write
can affect the read. Hash the RNG of the device actually drawing flow noise and
the normalized float32 chunks, keeping their bytes for numerical diagnostics.
"""
from __future__ import annotations

import base64
import glob
import hashlib
import math
from pathlib import Path
import re
import struct


SCHEMA = "mem0-pre-eviction-v1"
ACTION_ATOL = 1e-5
POSE_ATOL = 1e-5
CHUNK = struct.Struct("<480f")
OBJECTS = ("009_toycar", "010_mouse", "011_stapler", "012_bell", "013_playingcards")


def _pose(actor):
    # The button wraps a PhysX articulation. Other actors wrap entities.
    native = getattr(actor, "actor", actor)
    if hasattr(native, "get_root_pose"):
        value = native.get_root_pose()
    elif hasattr(native, "root_pose"):
        value = native.root_pose
    elif hasattr(actor, "get_pose"):
        value = actor.get_pose()
    else:
        value = actor
    coords = [*value.p, *value.q] if hasattr(value, "p") else list(value)
    if len(coords) != 7 or not all(map(math.isfinite, coords)):
        raise ValueError("Invalid initial pose")
    return list(map(float, coords))


def _setup(task, env):
    choices, poses = {}, {}
    if task == "observe_and_pickup":
        choices.update(object_modelnames=list(map(str, env.object_modelnames)),
                       object_ids=list(map(int, env.object_ids)), target_object_idx=int(env.target_object_idx))
        names = ("shelf", "target_object")
        poses.update({f"object[{i}]": _pose(x) for i, x in enumerate(env.object)})
    elif task == "put_back_block":
        choices["mat_name"] = str(env.mat_name)
        names = ("button", "block")
        poses.update({f"mat[{i}]": _pose(x) for i, x in enumerate(env.mat_lst)})
    elif task == "swap_blocks":
        choices.update(with_block_basket_idx_1=int(env.with_block_basket_idx_1),
                       with_block_basket_idx_2=int(env.with_block_basket_idx_2),
                       empty_basket_idx=int(env.empty_basket_idx))
        names = ("button", "block1", "block2", "block3_pose")
        poses.update({f"basket[{i}]": _pose(x) for i, x in enumerate(env.baskets)})
    elif task == "rearrange_blocks":
        choices.update(first_empty_mat_name=str(env.first_empty_mat_name),
                       second_block_name=str(env.second_block_name))
        names = ("button", "block1", "block2", "mat1", "mat2", "target_pose1", "target_pose2")
    elif task == "swap_T":
        names = ("T_block1", "T_block2", "target_pose1", "target_pose2")
    else:
        raise ValueError(f"Unknown M1 task {task}")
    poses.update({name: _pose(getattr(env, name)) for name in names})
    return dict(choices=choices, poses=poses)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class ParityTrace:
    """Own one isolated evaluator. Call on_setup after each successful native setup."""

    def __init__(self, task):
        self.data = dict(schema=SCHEMA, task=task, episodes=[])
        if task == "observe_and_pickup":
            # Keep the original, filesystem-dependent glob order for diagnosis.
            self.data["model_files"] = {
                name: [Path(x).name for x in glob.glob(f"assets/objects/{name}/model_data*.json")]
                for name in OBJECTS
            }
        self.pending = None

    def on_setup(self, env, seed):
        # The upstream loop performs an expert feasibility check first. Commit a
        # setup only when the model actually predicts, excluding rejected seeds.
        self.pending = dict(seed=int(seed), queries=[])
        try:
            self.pending["setup"] = _setup(self.data["task"], env)
        except Exception as exc:
            # Raising here would make the native expert skip an otherwise legal seed.
            self.pending["setup_error"] = f"{type(exc).__name__}: {exc}"

    def attach(self, model):
        """Call after installing evaluator precision fixes. Forward each input once."""
        import torch

        head = model.executor.action_model
        original = head.predict_action

        def observe(vl_embs, *args, **kwargs):
            q = int(model.iter)
            if q not in (0, 30):
                return original(vl_embs, *args, **kwargs)
            device = vl_embs.device
            state = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
            fingerprint = _sha(state.numpy().tobytes())
            result = original(vl_embs, *args, **kwargs)
            if self.pending is None:
                self.data["error"] = "Action prediction before recording setup"
                return result
            if not self.pending["queries"]:
                self.data["episodes"].append(self.pending)
            row = dict(q=q, rng_sha256=fingerprint, device=device.type)
            self.pending["queries"].append(row)
            if tuple(result.shape) != (1, 30, 16):
                row["error"] = f"Unexpected normalized action shape {list(result.shape)}"
            else:
                values = result.detach().float().reshape(-1).tolist()
                if not all(map(math.isfinite, values)):
                    row["error"] = "Nonfinite action values"
                raw = CHUNK.pack(*values)
                row.update(action_sha256=_sha(raw), actions_f32le=base64.b64encode(raw).decode("ascii"))
            return result

        head.predict_action = observe


def _chunk(query):
    raw = base64.b64decode(query["actions_f32le"], validate=True)
    if len(raw) != CHUNK.size or _sha(raw) != query["action_sha256"]:
        raise ValueError("Invalid normalized action bytes")
    values = CHUNK.unpack(raw)
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite normalized action")
    return values


def _pose_difference(a, b):
    if len(a) != 7 or len(b) != 7 or not all(map(math.isfinite, [*a, *b])):
        raise ValueError("Invalid initial pose")
    xyz = max(abs(x-y) for x, y in zip(a[:3], b[:3]))
    rotation = min(max(abs(x-sign*y) for x, y in zip(a[3:], b[3:])) for sign in (1, -1))
    return max(xyz, rotation)


def compare_traces(left, right, *, expected_seeds=None):
    """Check every reset, draw and pre-eviction prediction in native episode order."""
    errors, warnings = [], []
    result = dict(ok=False, mismatches=errors, warnings=warnings, episodes=0, queries=0,
                  action_atol=ACTION_ATOL, pose_atol=POSE_ATOL, max_abs_action_delta=0.)
    if (not isinstance(left, dict) or not isinstance(right, dict) or left.get("schema") != SCHEMA
            or right.get("schema") != SCHEMA or not left.get("task") or left["task"] != right.get("task")):
        errors.append("Missing trace or mismatched schema or task")
        return result
    task = left["task"]
    if left.get("model_files") != right.get("model_files"):
        warnings.append(f"{task} object file enumeration differs. Check actual object choices.")
    expected = list(expected_seeds) if expected_seeds is not None else None
    for arm, data in (("FIFO", left), ("selector", right)):
        if data.get("error") or not data.get("episodes"):
            errors.append(f"{arm} {task} {data.get('error', 'no recorded episodes')}")
            continue
        ids = [r.get("seed") for r in data["episodes"]]
        if expected is None:
            expected = ids
        if None in ids or len(set(ids)) != len(ids) or ids != expected:
            errors.append(f"{arm} {task} seed order or coverage differs. Expected {expected}, got {ids}")
    if errors:
        return result
    for a, b in zip(left["episodes"], right["episodes"]):
        result["episodes"] += 1
        where = f"{task} seed {a['seed']}"
        try:
            if "setup_error" in a or "setup_error" in b:
                raise ValueError(f"setup capture failed {a.get('setup_error') or b['setup_error']}")
            x, y = a["setup"], b["setup"]
            if x["choices"] != y["choices"]:
                errors.append(f"{where} choices differ {x['choices']} vs {y['choices']}")
            if not x["poses"] or x["poses"].keys() != y["poses"].keys():
                errors.append(f"{where} missing or mismatched initial pose keys")
            else:
                for name, initial in x["poses"].items():
                    delta = _pose_difference(initial, y["poses"][name])
                    if delta:
                        log = errors if delta > POSE_ATOL else warnings
                        log.append(f"{where} {name} maximum initial pose difference {delta:.6g}")
            if any([r["q"] for r in ep["queries"]] != [0, 30] for ep in (a, b)):
                raise ValueError("expected exactly q=0 and q=30")
            for u, v in zip(a["queries"], b["queries"]):
                result["queries"] += 1
                where = f"{task} seed {a['seed']} q={u['q']}"
                for row in (u, v):
                    if "error" in row:
                        raise ValueError(row["error"])
                    if any(not re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("rng_sha256", "action_sha256")):
                        raise ValueError("invalid SHA256")
                if u.get("device") != v.get("device") or u["rng_sha256"] != v["rng_sha256"]:
                    errors.append(f"{where} flow RNG state differs")
                values = [_chunk(r) if "actions_f32le" in r else None for r in (u, v)]
                if (values[0] is None) != (values[1] is None):
                    raise ValueError("one arm is missing its normalized action bytes")
                if u["action_sha256"] != v["action_sha256"]:
                    if values[0] is None:
                        raise ValueError("action hashes differ and numerical differences are unavailable")
                    distance = [abs(c-d) for c, d in zip(*values)]
                    delta = max(distance)
                    result["max_abs_action_delta"] = max(result["max_abs_action_delta"], delta)
                    step, channel = divmod(distance.index(delta), 16)
                    log = errors if delta > ACTION_ATOL else warnings
                    log.append(f"{where} maximum normalized action difference {delta:.6g} "
                               f"at chunk step {step}, channel {channel}")
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            errors.append(f"{where} invalid trace: {exc}")
    result["ok"] = not errors
    return result
