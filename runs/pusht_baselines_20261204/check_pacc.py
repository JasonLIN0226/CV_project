"""Read-only PushT PACC replay and gradient probe on saved assets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bounded_memory.environments.pusht import compression_baselines as C
from bounded_memory.environments.pusht import train_pusht_cog_predictor as P
from bounded_memory.environments.pusht.corpora import VERSIONS
from bounded_memory.methods.pacc.compressor import Compressor


def rms(x):
    return x.detach().double().square().mean().sqrt().item()


def read_episode(record, corpus, feature_dir):
    with np.load(corpus / record["observations"]) as payload:
        actions = payload["actions_normalized"].astype(np.float32)
    details = json.loads((corpus / "evaluation_only" / f"{record['id']}.json").read_text())
    return {
        **record,
        "actions": actions,
        "marker": details["marker_frames"],
        "z": np.load(feature_dir / "features" / f"{record['id']}.npy").astype(np.float32),
    }


def capture(inputs, reader, compressor, variant):
    args = []
    handle = reader.register_forward_pre_hook(lambda model, x: args.append(x))
    try:
        coeff = inputs.compress(reader, compressor, variant)
    finally:
        handle.remove()
    assert len(args) == 1
    return coeff, args[0][1], args[0][2]


def grad_probe(inputs, teacher, reader, compressor, variant, dim):
    coeff, slots, mask = capture(inputs, reader, compressor, variant)
    assert mask.all() and not reader.training and all(not p.requires_grad for p in reader.parameters())
    loss = (coeff - teacher).square().sum(-1).mean() / dim
    names, params = zip(*compressor.named_parameters())
    grads = torch.autograd.grad(loss, [slots, *params], allow_unused=True)
    nonnull = [g for g in grads[1:] if g is not None]
    grad_norm = sum(float(g.detach().double().square().sum()) for g in nonnull) ** 0.5
    return {
        "loss": float(loss.detach()),
        "slot_gradient_rms": rms(grads[0]),
        "compressor_gradient_norm": grad_norm,
        "norm_after_clip": min(grad_norm, 5.0),
        "item_head_gradient_norm": float(grads[1 + names.index("to_item.weight")].norm()),
        "nonzero_gradient_parameter_blocks": sum(bool(g.count_nonzero()) for g in nonnull),
    }


def slot_statistics(reader, slots):
    with torch.no_grad():
        a = reader.slot[0](slots)
        b = reader.slot[2](reader.slot[1](a))
        projected = slots[:, :, : P.RANK]
        return {
            "projected_rms": rms(projected),
            "between_episode_projected_sd": float(projected.std(0).mean()),
            "slot_pair_projected_rms": rms(projected[:, 0] - projected[:, 1]),
            "max_abs_slot": float(slots.abs().max()),
            "mean_normalized_age": float(slots[:, :, P.RANK].mean()),
            "action_rms": rms(slots[:, :, -2:]),
            "slot_hidden_rms": rms(reader.slot(slots)),
            "first_gelu_pre_lt_minus6": float((a < -6).float().mean()),
            "second_gelu_pre_lt_minus6": float((b < -6).float().mean()),
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--version", default="v5c", choices=["v5b", "v5c"])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    corpus = args.data_root / VERSIONS[args.version]["corpus"]
    feature_dir = args.data_root / f"{corpus.name}-ijepa"
    report = ROOT / "runs/pusht_baselines_20261204" / args.version / f"seed_{args.seed}"
    reader_file = torch.load(
        feature_dir / "predictors" / f"seed_{args.seed}.pt", map_location="cpu", weights_only=False
    )
    reader = P.Predictor().eval().requires_grad_(False)
    reader.load_state_dict(reader_file["model"])
    bases = reader_file["bases"]
    records = json.loads((corpus / "observation_index.json").read_text())["records"]
    train_index = [e for e in records if e["split"] == "train"]
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(len(train_index), size=64)
    train = [read_episode(train_index[i], corpus, feature_dir) for i in idx]
    val = [read_episode(r, corpus, feature_dir) for r in records if r["split"] == "validation"]
    batcher = P.Batcher(train + val, bases)
    training = C._ProjectedEpisodes(train, batcher, "cpu")
    clocks = [q if rng.random() < 0.5 else int(rng.integers(P.R + P.B, q + 1)) for q in training.queries]
    xtrain = training.inputs(np.arange(len(train)), clocks)
    validation = C._ProjectedEpisodes(val, batcher, "cpu")
    xval = validation.inputs(np.arange(len(val)), validation.queries)
    with torch.no_grad():
        train_teacher = xtrain.full_teacher(reader)
        val_teacher = xval.full_teacher(reader)
    present, marker, native_mask, future, current, target = batcher.tensors(
        [(e, [e["marker"][0], e["marker"][-1]]) for e in val]
    )
    assert torch.equal(xval.present.flatten(1), present) and torch.equal(xval.future_actions, future)
    out_basis = torch.from_numpy(bases["out_basis"])
    results = {
        "seed": args.seed,
        "version": args.version,
        "validation_count": len(val),
        "reader_eval_mode": not reader.training,
        "train_validation_disjoint": set(e["id"] for e in train).isdisjoint(e["id"] for e in val),
        "orthonormal_basis_max_error": float((out_basis.T @ out_basis - torch.eye(P.RANK)).abs().max()),
        "variants": {},
        "ablations": {},
        "comparison": {},
    }
    with torch.no_grad():
        effect = lambda c: P.decode(c, current, bases)
        coefficients = {
            "teacher_all_frames": val_teacher,
            "marker_pair": reader(present, marker, native_mask, future),
            "two_zero_slots": reader(present, torch.zeros_like(marker), native_mask, future),
            "empty_memory": reader(present, torch.zeros_like(marker), torch.zeros_like(native_mask), future),
        }
    slot_sets = {}
    results["marker_slots"] = slot_statistics(reader, marker)
    for variant in ["full", "recurrent"]:
        filename = f"pacc_{variant}_seed{args.seed}.pt"
        state = torch.load(
            feature_dir / "literature_checkpoints" / filename, map_location="cpu", weights_only=True
        )
        raw = json.loads((report / f"pacc_{variant}.json").read_text())
        assert state["step"] == 3000 and state["configuration"]["variant"] == variant
        kwargs = {k: state["configuration"][k] for k in ("width", "layers")}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            initial = Compressor(P.RANK, **kwargs)
        trained = Compressor(P.RANK, **kwargs)
        trained.load_state_dict(state["model"])
        report_row = {
            "training_first_archived": raw["training"]["distillation_mse"][0],
            "training_last_archived": raw["training"]["distillation_mse"][-1],
            "gradient_initial": grad_probe(
                xtrain, train_teacher, reader, initial, variant, len(bases["mean"])
            ),
            "gradient_final_same_batch": grad_probe(
                xtrain, train_teacher, reader, trained, variant, len(bases["mean"])
            ),
            "parameter_change_norm": sum(
                float((p.detach() - z.detach()).double().square().sum())
                for p, z in zip(initial.parameters(), trained.parameters())
            )
            ** 0.5,
        }
        with torch.no_grad():
            old, old_slots, _ = capture(xval, reader, initial.eval(), variant)
            actual, slots, mask = capture(xval, reader, trained.eval(), variant)
            assert mask.shape[1] == 2 and mask.all()
            native = reader(present, slots, native_mask, future)
            row_loss = (effect(native)[:, 1] - target[:, 1]).square().mean(-1)
            archived = dict(zip(raw["episodes"]["id"], raw["episodes"]["h12_mse"], strict=True))
            report_row.update(
                {
                    "initial_slots": slot_statistics(reader, old_slots),
                    "final_slots": slot_statistics(reader, slots),
                    "native_vs_method_coeff_maxabs": float((native - actual).abs().max()),
                    "max_archived_cpu_episode_mse_difference": float(
                        (row_loss - torch.tensor([archived[e["id"]] for e in val])).abs().max()
                    ),
                    "true_latent_vs_compressed_distill_loss_agreement_abs": abs(
                        float((effect(native) - effect(val_teacher)).square().mean())
                        - float((native - val_teacher).square().sum(-1).mean() / len(bases["mean"]))
                    ),
                }
            )
            coefficients[variant] = native
            coefficients[variant + "_init"] = old
            coefficients[variant + "_rolled_slots"] = reader(
                present, torch.roll(slots, 1, 0), native_mask, future
            )
            mixed = slots.clone()
            mixed[:, 0] = marker[:, 0]
            coefficients[variant + "_replace_first_with_marker"] = reader(present, mixed, native_mask, future)
            slot_sets[variant] = slots
            results["variants"][variant] = report_row
    with torch.no_grad():
        for name, coeff in coefficients.items():
            pred = effect(coeff)
            results["ablations"][name] = {
                "h12_mse": float((pred[:, 1] - target[:, 1]).square().mean()),
                "prediction_rms_vs_zero2": rms(pred - effect(coefficients["two_zero_slots"])),
                "distill_mse_vs_full_teacher": float((pred - effect(val_teacher)).square().mean()),
            }
        results["comparison"] = {
            "full_recurrent_slot_rms_difference": rms(slot_sets["full"] - slot_sets["recurrent"]),
            "full_recurrent_forecast_rms_difference": rms(
                effect(coefficients["full"]) - effect(coefficients["recurrent"])
            ),
            "marker_zero2_forecast_rms_difference": rms(
                effect(coefficients["marker_pair"]) - effect(coefficients["two_zero_slots"])
            ),
        }
    text = json.dumps(results, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
