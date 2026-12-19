"""Frozen LeWM inference for the pinned PushT release. Source map in runs/independent_lewm_20261212/development.md."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel


def image(x):
    if x.dtype != torch.uint8 or x.shape[-1] != 3 or x.ndim != 4:
        raise ValueError("Expected a batch of uint8 RGB frames")
    x = x.permute(0, 3, 1, 2).float()/255
    x = (x-x.new_tensor([.485, .456, .406])[None, :, None, None])/x.new_tensor([.229, .224, .225])[None, :, None, None]
    return F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)


class Action(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv1d(10, 10, 1)
        self.embed = nn.Sequential(nn.Linear(10, 768), nn.SiLU(), nn.Linear(768, 192))

    def forward(self, a):
        return self.embed(self.patch_embed(a.transpose(1, 2)).transpose(1, 2))


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.to_qkv = nn.Linear(192, 3072, bias=False)
        self.to_out = nn.Sequential(nn.Linear(1024, 192))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).view(b, n, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.to_out(a.transpose(1, 2).reshape(b, n, -1))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Causal()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(192, 1152))
        self.mlp = nn.Module()
        self.mlp.net = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 2048), nn.GELU(), nn.Identity(), nn.Linear(2048, 192))

    def forward(self, x, condition):
        d1, s1, m1, d2, s2, m2 = self.adaLN_modulation(condition).chunk(6, -1)
        x = x + m1*self.attn(F.layer_norm(x, (192,), eps=1e-6)*(1+s1) + d1)
        return x + m2*self.mlp.net(F.layer_norm(x, (192,), eps=1e-6)*(1+s2) + d2)


def projection():
    p = nn.Module()
    p.net = nn.Sequential(nn.Linear(192, 2048), nn.BatchNorm1d(2048), nn.GELU(), nn.Linear(2048, 192))
    return p


class Release(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = ViTConfig(hidden_size=192, num_attention_heads=3, intermediate_size=768, num_hidden_layers=12,
                        patch_size=14, image_size=224)
        self.encoder = ViTModel(cfg, add_pooling_layer=False, use_mask_token=False)
        self.action_encoder = Action()
        self.projector = projection()
        self.pred_proj = projection()
        self.predictor = nn.Module()
        self.predictor.pos_embedding = nn.Parameter(torch.zeros(1, 3, 192))
        tr = self.predictor.transformer = nn.Module()
        tr.layers = nn.ModuleList(Layer() for _ in range(6))
        tr.norm = nn.LayerNorm(192)

    def encode(self, frames):
        latent = self.encoder(image(frames), interpolate_pos_encoding=True).last_hidden_state[:, 0]
        return self.projector.net(latent)

    def forward(self, z, a):
        if self.training or z.shape[1:] != (3, 192) or a.shape[1:] != (3, 10) or len(z) != len(a):
            raise ValueError("LeWM requires three observations and three outgoing action blocks in eval mode")
        c = self.action_encoder(a)
        x = z+self.predictor.pos_embedding
        tr = self.predictor.transformer
        for layer in tr.layers:
            x = layer(x, c)
        return self.pred_proj.net(tr.norm(x).flatten(0, 1)).reshape_as(z)


def load(work: Path, out: Path):
    manifest = json.loads((out/"assets.json").read_text())
    root = work/"hf/models--quentinll--lewm-pusht/snapshots"/manifest["revision"]
    hashes = {"config.json": "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09",
              "weights.pt": "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"}
    for name, sha in hashes.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == sha == manifest["files"][name]["sha256"]
    assert json.loads((root/"config.json").read_text()) == manifest["configuration"]
    weights = torch.load(root/"weights.pt", weights_only=True, map_location="cpu")
    assert {k: list(v.shape) for k, v in weights.items()} == manifest["tensors"]
    assert all(torch.isfinite(v).all() for v in weights.values())
    model = Release()
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def sanity(model):
    torch.manual_seed(599)
    frames = torch.randint(256, (6, 96, 96, 3), dtype=torch.uint8)
    z = model.encode(frames).reshape(2, 3, 192)
    a = torch.randn(2, 3, 10)
    y = model(z, a)
    assert y.isfinite().all() and not y.requires_grad and all(not p.requires_grad for p in model.parameters())
    changed = a.clone()
    changed[:, -1] = a[:, -1].flip(0)
    trial = model(z, changed)
    torch.testing.assert_close(y[:, :2], trial[:, :2], rtol=1e-5, atol=1e-5)
    assert (y[:, 2]-trial[:, 2]).abs().max() > 1e-5
    return dict(parameters=sum(p.numel() for p in model.parameters()), tensors=len(model.state_dict()),
                input_shape=list(z.shape), action_shape=list(a.shape), output_shape=list(y.shape),
                layer_norm_eps=model.encoder.config.layer_norm_eps,
                change_before_final_action=float((y[:, :2]-trial[:, :2]).abs().max()))
