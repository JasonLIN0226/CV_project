"""Frozen Mem-0 M1 features and visited-window costs on recorded demonstrations.

For sampled_risk, row IDs index the supplied list of episodes. Decision t writes
frame 30+t after its read. The next frame q=31+t may trigger a 30-action query.
Only the demonstration loss sees the target. This module does not fit a policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import Tensor

from scripts.evaluate.native_rmbench_fifo import RECEIPT, SOURCE, verify_source

WINDOW = 30
HORIZON = 30
CHANNELS = tuple(i for i in range(16) if i not in (6, 13))
EXECUTION_DIGEST = "697bb3f5a0e6b06ce41ca8ee78e7a71769998ff5cf10a717d283d7cd41217f70"


def eligible_queries(length: int) -> list[int]:
    """The last action at q+29 needs next-state frame q+30."""
    return list(range(60, length - HORIZON, HORIZON))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_policy(root: Path) -> Path:
    verify_source(root)
    policy = root / "policy/Mem-0"
    files = list((policy / "source/models/execution_module").rglob("*.py"))
    files.extend((policy / "scripts/tools_for_deploy/image_utils.py",
                  policy / "source/training/utils/trainer_tools.py"))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(policy).as_posix().encode() + b"\0" + bytes.fromhex(_sha(path)))
    if digest.hexdigest() != EXECUTION_DIGEST:
        raise ValueError(f"Execution module source differs from {SOURCE}")
    return policy


def _release(cache: Path):
    receipt = json.loads(RECEIPT.read_text())
    for name in ("deploy_policy.yml", "task_instructions.json", "norm_stats.json"):
        if _sha(cache / name) != receipt["files"][name]["sha256"]:
            raise ValueError(f"Unrecognized released input {name}")
    return receipt


def _read_state(path: Path, checksum: str):
    if _sha(path) != checksum:
        raise ValueError("Mem-0 checkpoint digest mismatch")
    # The release includes NumPy RNG metadata. Restrict reconstruction to
    # the same numeric types as the independent trained-bank check.
    from numpy.core import multiarray as multi
    allowed = [np.dtype, np.ndarray, multi.scalar, multi._reconstruct]
    # PyTorch 2.5 accepts callables only. Later versions also accept a
    # qualified-name alias for checkpoints written under another NumPy version.
    if tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6):
        for fn in allowed[2:]:
            for key in ("numpy.core.multiarray", "numpy._core.multiarray"):
                allowed.append((fn, f"{key}.{fn.__name__}"))
    allowed.extend({type(np.dtype(t)) for t in ("float32", "float64", "int32", "int64",
                                               "uint32", "uint8", "bool")})
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = payload.get("model_state_dict", payload)
    if not state or any(not isinstance(k, str) or not isinstance(v, Tensor) for k, v in state.items()):
        raise ValueError("Expected a tensor state dict")
    return state


def load_executor(root, checkpoint, cache, device="cuda"):
    """Instantiate only the pinned executor. No planner, asset fetch or unsafe pickle."""
    root, cache, checkpoint = map(lambda p: Path(p).resolve(), (root, cache, checkpoint))
    policy = _verify_policy(root)
    release = _release(cache)
    state = _read_state(checkpoint, release["released_checkpoint_sha256"])
    from omegaconf import OmegaConf

    config = OmegaConf.load(cache / "deploy_policy.yml")
    qwen = (root / config.execution_module.qwen_vl.model_path).resolve()
    if not (qwen / "model.safetensors").is_file():
        raise FileNotFoundError(f"Expected previously staged Qwen model in {qwen}")
    config.execution_module.qwen_vl.model_path = str(qwen)
    previous = sys.path.copy()
    try:
        sys.path.insert(0, str(policy))
        from source.models.execution_module import memorymatters_executor as native
        if not Path(native.__file__).resolve().is_relative_to(policy):
            raise ImportError("An unrelated source package shadowed the pinned Mem-0 tree")
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        executor = native.MemoryMattersExecutor(config, device=target).to(target)
    finally:
        sys.path[:] = previous
    executor.load_state_dict(state, strict=True)
    executor.eval().requires_grad_(False)
    if executor.memory_bank.window_size != WINDOW or executor.action_horizon != HORIZON:
        raise ValueError("Unexpected Mem-0 memory budget or horizon")
    return executor


@torch.inference_mode()
def encode_frames(model, rgb, instruction, batch_size=8):
    """Use the deployed single-view, globally instructed Qwen path on each frame."""
    from PIL import Image

    if (batch_size < 1 or not len(rgb) or rgb.dtype != np.uint8 or
            rgb.shape[1:] != (224, 224, 3) or not isinstance(instruction, str) or not instruction):
        raise ValueError("Expected 224x224 RGB bytes and a nonempty instruction")
    qwen = model.qwen_model
    images, texts = [], []
    for start in range(0, len(rgb), batch_size):
        # to_pil leaves three-channel uint8 at 224 unchanged. update_obs then resizes.
        frames = [[Image.fromarray(frame).resize((224, 224))] for frame in rgb[start:start+batch_size]]
        tokens = qwen.build_qwenvl_inputs(
            frames, [instruction] * len(frames), system_prompt=None,
            add_summary_token=False, add_generation_prompt=False, max_length=128)
        encoded = qwen(**tokens, output_attentions=False, output_hidden_states=True, return_dict=True)
        image, text = qwen.extract_features(tokens.input_ids, encoded.hidden_states[-1])
        if image.shape != (len(frames), 1, 2048) or text.shape != image.shape:
            raise ValueError("Unexpected native pooled feature shape")
        images.append(image[:, 0].cpu())
        texts.append(text[:, 0].cpu())
        del encoded
    image, text = torch.cat(images), torch.cat(texts)
    for value in (image, text):
        if not torch.isfinite(value).all() or (value == 0).all(1).any():
            raise ValueError("Empty or nonfinite pooled feature. Check image and language token boundaries")
    return image, text


def _provenance(receipt, demo_sha, dtype):
    files = receipt["files"]
    return dict(source=SOURCE, release=receipt["revision"], checkpoint_sha256=receipt["released_checkpoint_sha256"],
                config_sha256=files["deploy_policy.yml"]["sha256"], stats_sha256=files["norm_stats.json"]["sha256"],
                instructions_sha256=files["task_instructions.json"]["sha256"], demo_sha256=demo_sha,
                torch_version=str(torch.__version__), dtype=str(dtype))


def _episode(row, demos, out, model, instructions, receipt, batch_size):
    idx = int(row["episode_index"])
    task = row["task"]
    demos = demos.resolve()
    path = (demos / row["path"]).resolve()
    if not path.is_relative_to(demos) or row["split"] != ("dev" if idx % 5 == 4 else "train") or idx < 0:
        raise ValueError("Invalid demonstration manifest entry")
    target = out / f"episode_{idx:06d}.pt"
    length = int(row["length"])
    instruction = instructions[task]["global_task"]
    queries = eligible_queries(length)
    meta = dict(episode_id=idx, task=task, split=row["split"], queries=queries, instruction=instruction)
    if row["queries"] != queries or row["instruction"] != instruction:
        raise ValueError(f"Manifest instruction or query mismatch for {idx}")
    digest = _sha(path)
    if row["sha256"] != digest:
        raise ValueError(f"Demo digest differs from manifest for {idx}")
    if target.exists():
        old = torch.load(target, map_location="cpu", weights_only=True)
        expected = _provenance(receipt, digest, old["image"].dtype)
        if (any(old.get(k) != v for k, v in meta.items()) or old.get("provenance") != expected
                or any(old[k].shape != (length, width) for k, width in
                       (("image", 2048), ("text", 2048), ("state", 16), ("action", 16)))):
            raise ValueError(f"Cannot reuse inconsistent features at {target}")
        return "verified existing"
    with np.load(path, allow_pickle=False) as demo:
        if (demo["episode_index"].item() != idx or demo["task"].item() != task
                or demo["split"].item() != row["split"] or demo["instruction"].item() != instruction
                or demo["queries"].tolist() != queries):
            raise ValueError(f"Inconsistent demonstration metadata for {idx}")
        rgb, state, action = demo["rgb"], demo["state"], demo["action"]
        if len(rgb) != length or any(x.shape != (length, 16) or x.dtype != np.float32
                                     or not np.isfinite(x).all() for x in (state, action)):
            raise ValueError(f"Invalid action/state data for {idx}")
        image, text = encode_frames(model, rgb, instruction, batch_size)
    episode = dict(**meta, image=image, text=text, state=torch.from_numpy(state), action=torch.from_numpy(action),
                   provenance=_provenance(receipt, digest, image.dtype))
    with tempfile.NamedTemporaryFile(dir=out) as tmp:
        torch.save(episode, tmp)
        tmp.flush()
        os.link(tmp.name, target)
    return "extracted"


def noise_seed(seed: int, episode_id: int, query: int, replicate: int) -> int:
    key = f"mem0:{seed}:{episode_id}:{query}:{replicate}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & ((1 << 63) - 1)


def _summary(model, current, window, anchor, text):
    """Read the pre-write M1 bank. Both cross-attentions query the current image."""
    bank = model.memory_bank
    rank = torch.arange(WINDOW, 0, -1, device=current.device)
    positions = bank.window_position_encoder(rank).to(window)
    q = current.unsqueeze(0)
    w = bank.norm1(window + positions).transpose(0, 1)
    a = bank.norm2(anchor).unsqueeze(0)
    sliding = bank.cross_attn1(bank.norm1(current).unsqueeze(0), w, w.view_as(w))[0] + q
    initial = bank.cross_attn2(bank.norm2(current).unsqueeze(0), a, a.view_as(a))[0] + q
    summary = torch.stack((sliding[0], initial[0], text), dim=1)
    # M1 ignores subtask transitions. The classifier never clears its bank.
    dtype = next(model.classifier.parameters()).dtype
    flags = model.classifier.predict(summary.reshape(len(current), 1, -1).to(dtype))["prob"] >= .5
    return summary, flags


def _flow(head, summary, state, noise):
    """Native predict_action Euler updates with explicit paired initial noise."""
    actions = noise
    encoded_state = head.state_encoder(state)
    steps = head.num_inference_timesteps
    dt = 1. / steps
    for i in range(steps):
        timestep = int((i / steps) * head.num_timestep_buckets)
        times = torch.full((len(actions),), timestep, device=actions.device)
        feats = head.action_encoder(actions, times)
        if head.config.add_pos_embed:
            feats = feats + head.position_embedding(torch.arange(feats.size(1), device=actions.device)).unsqueeze(0)
        hidden = head.model(hidden_states=torch.cat((encoded_state, feats), dim=1),
                            encoder_hidden_states=summary, timestep=times)
        actions = actions + dt * head.action_decoder(hidden)[:, -head.action_horizon:]
    return actions


class ActionCost:
    """Callable sampled_risk cost using a fixed flow draw per episode, query and replicate.

    'episodes' is a list indexed by the callback rows, independent of global episode IDs.
    No raw images or unselected intermediate histories are sent through the action model.
    Memory reads use the native bank precision. The summary and normalized state are
    converted to the frozen heads' parameter dtype before the FP32 linear layers.
    """

    def __init__(self, model, episodes, *, seed=17, replicate=0, batch_size=16):
        if batch_size < 1 or model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Expected a frozen evaluation model and a positive batch size")
        self.model = model
        self.episodes = episodes
        self.seed, self.replicate, self.batch_size = seed, replicate, batch_size
        self.device = next(model.memory_bank.parameters()).device
        self.bank_dtype = next(model.memory_bank.parameters()).dtype
        self.head_dtype = next(model.action_model.parameters()).dtype

    def _batch(self, requests):
        current, windows, anchors, texts, states, noises = [], [], [], [], [], []
        for req in requests:
            row, t = req[:2].tolist()
            q = t + WINDOW + 1
            if not 0 <= row < len(self.episodes):
                raise IndexError(f"Invalid episode row {row}")
            ep = self.episodes[row]
            image = ep["image"]
            if q < 60 or q % HORIZON or q + HORIZON >= len(image):
                raise ValueError(f"Unavailable pre-action query {q}, length {len(image)}")
            current.append(image[q])
            windows.append(image.index_select(0, req[2:].to(image.device)))
            anchors.append(image[0])
            texts.append(ep["text"][q])
            states.append(ep["state"][q])
            gen = torch.Generator(device=self.device)
            gen.manual_seed(noise_seed(self.seed, ep["episode_id"], q, self.replicate))
            noises.append(torch.randn((1, HORIZON, 16), generator=gen, dtype=self.head_dtype, device=self.device))
        def stack(items):
            return torch.stack(items).to(device=self.device, dtype=self.bank_dtype)
        summary, _ = _summary(self.model, stack(current), stack(windows), stack(anchors), stack(texts))
        state = stack(states).unsqueeze(1)
        return _flow(self.model.action_model, summary.to(self.head_dtype), state.to(self.head_dtype),
                     torch.cat(noises))

    @torch.inference_mode()
    def predict(self, rows: Tensor, t: Tensor, kept: Tensor) -> Tensor:
        if (rows.ndim != 1 or not rows.numel() or t.shape != rows.shape or kept.shape != (len(rows), WINDOW)
                or any(x.dtype != torch.long or x.device != rows.device for x in (rows, t, kept))):
            raise ValueError("Expected aligned int64 rows, times and 30-slot memories")
        requests = torch.cat((rows[:, None], t[:, None], kept), dim=1).cpu()
        frames = requests[:, 2:]
        if ((frames[:, 0] < 0).any() or (frames[:, 1:] <= frames[:, :-1]).any()
                or (frames[:, -1] > requests[:, 1] + WINDOW).any()):
            raise ValueError("Expected chronological distinct strictly pre-query frames")
        with torch.autocast(device_type=self.device.type, enabled=False):
            output = torch.cat([self._batch(chunk) for chunk in requests.split(self.batch_size)])
        if output.shape != (len(rows), HORIZON, 16) or not torch.isfinite(output).all():
            raise ValueError("Invalid normalized action predictions")
        return output.to(rows.device)

    @torch.inference_mode()
    def __call__(self, rows: Tensor, t: Tensor, kept: Tensor) -> Tensor:
        predicted = self.predict(rows, t, kept)
        targets = []
        for i, q in zip(rows.tolist(), (t + WINDOW + 1).tolist()):
            action = self.episodes[i]["action"]
            targets.append(action[q:q+HORIZON])
        target = torch.stack(targets).to(device=rows.device, dtype=torch.float32)
        if target.shape != predicted.shape:
            raise ValueError("Incomplete demonstration action chunk")
        return (predicted.float()[..., CHANNELS] - target[..., CHANNELS]).square().mean((1, 2))


def main():
    from scripts.evaluate.native_rmbench_demos import PIN, REPO, REVISION

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "cache", "demos", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.batch_size < 1:
        parser.error("Require 0 <= shard < shards and positive batch size")
    demos = args.demos.resolve()
    manifest = json.loads((demos / "manifest.json").read_text())
    rows = manifest["episodes"]
    if (manifest["source"] != REPO or manifest["source_pin"] != PIN or manifest["revision"] != REVISION
            or manifest["fps"] != 30 or manifest["action_channels"] != list(CHANNELS)
            or any(row["source_pin"] != PIN for row in rows)):
        raise ValueError("Wrong demonstration release or normalization")
    ids = [row["episode_index"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate episode ID in manifest")
    receipt = _release(args.cache)
    instructions = json.loads((args.cache / "task_instructions.json").read_text())["tasks"]
    model = load_executor(args.root, args.checkpoint, args.cache)
    print("Frozen executor dtypes", {key: str(next(getattr(model, key).parameters()).dtype)
                                     for key in ("qwen_model", "memory_bank", "classifier", "action_model")},
          flush=True)
    print("ActionCost casts bank summaries and bank-precision states to each frozen head's dtype", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row["episode_index"] % args.shards == args.shard:
            status = _episode(row, demos, args.out, model, instructions, receipt, args.batch_size)
            print(status, row["episode_index"], row["task"], row["length"], flush=True)


if __name__ == "__main__":
    main()
