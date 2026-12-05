"""Export a trained SB3 policy to ONNX in the format of coord/INTERFACES.md.

Input `obs` [1, obs_len] float32 -> output `action` [1, 2] float32 in [-1, 1], the
deterministic action:
  PPO: the Gaussian mean, clipped to [-1, 1] (SB3 clips the same way when acting)
  SAC: tanh of the mean (SAC's actions are squashed)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class _PPOActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.features = policy.features_extractor
        self.mlp = policy.mlp_extractor
        self.action_net = policy.action_net

    def forward(self, obs):
        latent_pi, _ = self.mlp(self.features(obs))
        return torch.clamp(self.action_net(latent_pi), -1.0, 1.0)


class _SACActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.actor = policy.actor

    def forward(self, obs):
        a = self.actor
        latent = a.latent_pi(a.extract_features(obs, a.features_extractor))
        return torch.tanh(a.mu(latent))


def actor_module(model) -> nn.Module:
    name = type(model).__name__.lower()
    m = _PPOActor(model.policy) if name == "ppo" else _SACActor(model.policy) if name == "sac" else None
    if m is None:
        raise ValueError(f"unsupported algorithm {name}")
    return m.cpu().eval()


def export_onnx(model, onnx_path: Path, meta: dict, check_obs: np.ndarray | None = None) -> dict:
    """Write `<name>.onnx` and `<name>.json`; check ONNX output against SB3's predict()."""
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    obs_len = int(model.observation_space.shape[0])
    module = actor_module(model)
    dummy = torch.zeros(1, obs_len, dtype=torch.float32)
    torch.onnx.export(module, (dummy,), str(onnx_path), input_names=["obs"], output_names=["action"],
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    if check_obs is None:
        check_obs = np.random.default_rng(0).uniform(0, 1, (64, obs_len)).astype(np.float32)
    onnx_act = np.concatenate([sess.run(["action"], {"obs": o[None]})[0] for o in check_obs])
    sb3_act, _ = model.predict(check_obs, deterministic=True)
    max_err = float(np.abs(onnx_act - np.clip(sb3_act, -1, 1)).max())
    if max_err > 1e-4:
        raise RuntimeError(f"ONNX output differs from SB3 predict() by {max_err}")

    meta = dict(meta)
    meta.update({
        "format": "onnx", "input": "obs", "output": "action",
        "obs_len": obs_len, "action_len": 2,
        "onnx_check_max_abs_err": max_err,
        "size_bytes": onnx_path.stat().st_size,
    })
    onnx_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return meta
