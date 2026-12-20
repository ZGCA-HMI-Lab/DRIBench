"""Initialize OpenWAM's compatible ActionDiT layers from FastWAM's Wan payload."""

from pathlib import Path

import torch


_EXPECTED_POLICY = {
    "alpha_scaling": True,
    "interpolation": "sequential_1d_linear_align_corners_true",
    "skip_prefixes": ["action_encoder.", "head."],
}
_NEW_MODULE_PREFIXES = ("action_encoder.", "action_decoder.")


def _target_metadata(action_backbone) -> dict:
    if getattr(action_backbone, "variant", None) != "joint_self_attn":
        raise ValueError("Wan ActionDiT initialization requires OpenWAM variant='joint_self_attn'.")
    if len(action_backbone.blocks) == 0:
        raise ValueError("OpenWAM ActionDiT has no transformer blocks.")
    block = action_backbone.blocks[0]
    return {
        "hidden_dim": int(action_backbone.dim),
        "ffn_dim": int(block.ffn[0].out_features),
        "num_layers": len(action_backbone.blocks),
        "num_heads": int(action_backbone.num_heads),
        "attn_head_dim": int(action_backbone.head_dim),
        "text_dim": int(action_backbone.text_dim),
        "freq_dim": int(action_backbone.freq_dim),
        "eps": float(block.self_attn.norm_q.eps),
    }


def _map_key(source_key: str) -> str:
    if source_key.startswith("time_embedding."):
        return "time_embedding.mlp." + source_key[len("time_embedding."):]
    if source_key.startswith("time_projection.1."):
        return "time_projection.proj.1." + source_key[len("time_projection.1."):]
    for source_norm, target_norm in (
        (".norm3.", ".context_attn_norm."),
    ):
        if source_norm in source_key:
            return source_key.replace(source_norm, target_norm, 1)
    return source_key


def load_wan_interpolated_action_backbone(action_backbone, checkpoint_path: str) -> dict:
    """Load compatible Wan-interpolated transformer weights, keeping OpenWAM IO layers fresh."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Wan-interpolated ActionDiT checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("policy"), dict):
        raise ValueError(f"Invalid Wan-interpolated ActionDiT payload: {path}")
    policy = payload["policy"]
    if any(policy.get(key) != value for key, value in _EXPECTED_POLICY.items()):
        raise ValueError(f"Unexpected ActionDiT preprocessing policy in {path}: {policy}")

    metadata = payload.get("meta")
    source_state = payload.get("backbone_state_dict")
    if not isinstance(metadata, dict) or not isinstance(source_state, dict):
        raise ValueError(f"ActionDiT payload is missing metadata or backbone tensors: {path}")

    expected_meta = _target_metadata(action_backbone)
    for key, expected in expected_meta.items():
        if key not in metadata:
            raise ValueError(f"ActionDiT payload is missing meta.{key}: {path}")
        actual = float(metadata[key]) if key == "eps" else int(metadata[key])
        if actual != expected:
            raise ValueError(f"ActionDiT meta.{key} mismatch: expected {expected}, got {actual}")

    target_state = action_backbone.state_dict()
    mapped_state = {}
    for source_key, value in source_state.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"ActionDiT payload entry is not a tensor: {source_key}")
        target_key = _map_key(source_key)
        if target_key not in target_state:
            raise ValueError(f"No OpenWAM ActionDiT target for source tensor {source_key}")
        if target_key in mapped_state:
            raise ValueError(f"Multiple source tensors map to OpenWAM key {target_key}")
        if tuple(value.shape) != tuple(target_state[target_key].shape):
            raise ValueError(
                f"ActionDiT shape mismatch at {source_key} -> {target_key}: "
                f"source={tuple(value.shape)}, target={tuple(target_state[target_key].shape)}"
            )
        mapped_state[target_key] = value

    expected_new_keys = {
        key for key in target_state
        if any(key.startswith(prefix) for prefix in _NEW_MODULE_PREFIXES)
    }
    missing = set(target_state) - set(mapped_state)
    unexpected_missing = missing - expected_new_keys
    if unexpected_missing:
        raise ValueError(f"ActionDiT payload does not cover compatible OpenWAM tensors: {sorted(unexpected_missing)}")
    if missing != expected_new_keys:
        raise ValueError(f"Unexpected newly initialized ActionDiT tensors: {sorted(missing)}")

    result = action_backbone.load_state_dict(mapped_state, strict=False)
    if set(result.missing_keys) != expected_new_keys or result.unexpected_keys:
        raise RuntimeError(f"Unexpected ActionDiT transfer result: {result}")

    report = {
        "source_weights": str(path),
        "preprocessing_policy": policy,
        "loaded_tensors": len(mapped_state),
        "loaded_numel": sum(tensor.numel() for tensor in mapped_state.values()),
        "reinitialized_modules": ["action_encoder", "action_decoder", "proprio_encoder"],
        "reinitialized_action_keys": sorted(expected_new_keys),
        "coupling": "OpenWAM joint video-action self-attention; compatible action blocks warm-started",
    }
    del payload, source_state, mapped_state, target_state
    return report
