"""Alpha transfer strategies for south joints.

The default masked strategy keeps the 80D model and ALL pretrained tensors.
The legacy native-14D strategy reinitializes only the three IO Linear modules.
Both repurpose the action representation rather than using Alpha EEF control.
"""
from pathlib import Path

from omegaconf import OmegaConf, open_dict
from safetensors import safe_open
import torch

RESET_MODULES = ("action_backbone.action_encoder", "action_backbone.action_decoder", "proprio_encoder")
RESET_KEYS = {f"{module}.{field}" for module in RESET_MODULES for field in ("weight", "bias")}


def checkpoint_source(source):
    from openwam.train.utils.checkpointing import find_latest_weights
    if not source:
        raise ValueError("Set OPENWAM_PRETRAINED to the downloaded OpenWAM-Alpha checkpoint directory; Wan fallback is disabled")
    path = Path(source).expanduser().resolve()
    directory = path.parent if path.suffix == ".safetensors" else path
    if not directory.is_dir():
        raise FileNotFoundError(f"Alpha download directory is missing: {directory}. Finish the existing download and set OPENWAM_PRETRAINED; Wan fallback is disabled")
    if not (directory / "config.yaml").is_file():
        raise FileNotFoundError(f"Incomplete Alpha download: {directory / 'config.yaml'}")
    weights = path if path.suffix == ".safetensors" else Path(find_latest_weights(str(directory)))
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint download is incomplete: {weights}")
    return directory, weights


def inspect_alpha_checkpoint(source):
    directory, weights = checkpoint_source(source)
    cfg = OmegaConf.load(directory / "config.yaml")
    expected = {"model.architecture.framework": "dual_system", "model.architecture.variant": "joint_self_attn",
                "model.video_backbone.name": "wan22_ti2v_5b", "model.architecture.action_dim": 80,
                "model.architecture.state_dim": 80, "model.architecture.use_proprioception": True}
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key, default=None)
        if actual != value:
            raise ValueError(f"Alpha transfer requires {key}={value!r}, got {actual!r}; use strict finetune for a native joint checkpoint")
    vb = cfg.model.video_backbone
    if not vb.get("components") or not vb.get("tokenizer"):
        raise ValueError("Alpha checkpoint requires self-contained component and tokenizer specs; no Wan fallback")
    subdir = vb.tokenizer.get("subdir", "")
    tokenizer_dir = (directory / subdir).resolve()
    if not subdir or not tokenizer_dir.is_relative_to(directory) or not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"Download the checkpoint tokenizer directory: {tokenizer_dir}")
    with safe_open(str(weights), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        missing = RESET_KEYS - keys
        if missing or not any(k.startswith("action_backbone.blocks.") for k in keys) or not any(k.startswith("video_backbone.dit.") for k in keys):
            raise ValueError(f"Expected a complete joint video/action Alpha checkpoint, missing mapping keys: {sorted(missing)}")
        shapes = {k: tuple(handle.get_slice(k).get_shape()) for k in keys}
    encoder, decoder, proprio = (shapes[f"{name}.weight"] for name in RESET_MODULES)
    if (len(encoder) != 2 or len(decoder) != 2 or len(proprio) != 2
            or encoder[1] != 80 or decoder != (80, encoder[0]) or proprio[1] != 80
            or shapes["action_backbone.action_encoder.bias"] != (encoder[0],)
            or shapes["action_backbone.action_decoder.bias"] != (80,)
            or shapes["proprio_encoder.bias"] != (proprio[0],)):
        raise ValueError("Alpha checkpoint has incompatible action/state projection shapes")
    return cfg, directory, weights, shapes


def prepare_alpha_joint_config(ckpt_cfg, live_cfg):
    """Use checkpoint architecture geometry, not the launcher's generic defaults."""
    if live_cfg.model.architecture.action_dim != 14 or live_cfg.model.architecture.state_dim != 14:
        raise ValueError("Alpha south joint transfer requires native 14D action/state")
    if (live_cfg.dataloader.type != "robotwin_south" or live_cfg.dataloader.action_mode != "joint"
            or live_cfg.dataloader.unify_action):
        raise ValueError("Alpha joint transfer requires the native south joint reader without EEF scatter")
    model = OmegaConf.create(OmegaConf.to_container(ckpt_cfg.model, resolve=True))
    model.video_backbone.model_path = None
    model.architecture.action_dim = 14
    model.architecture.state_dim = 14
    # This is an execution/memory knob, not a change to the pretrained topology.
    model.architecture.mot_checkpoint_mixed_attn = live_cfg.model.architecture.get("mot_checkpoint_mixed_attn", True)
    if "freeze" not in model:
        model.freeze = live_cfg.model.get("freeze", [])
    with open_dict(live_cfg):
        live_cfg.model = model
    return model


def prepare_alpha_masked_config(ckpt_cfg, live_cfg):
    """Keep every pretrained layer, repurposing slots 0..13 for south joints."""
    from openwam.dataloader.utils.unify_action import parse_unify_spec
    data = live_cfg.dataloader
    if (live_cfg.model.architecture.action_dim != 80 or live_cfg.model.architecture.state_dim != 80
            or data.type != "robotwin_south" or data.action_mode != "joint"
            or not data.unify_action or data.normalize_mode != "min-max"
            or parse_unify_spec(data.get("unify_action_map", ["0-13"])).tolist() != list(range(14))):
        raise ValueError("alpha_joint_masked requires 80D action/state and south joints mapped to slots 0-13")
    model = OmegaConf.create(OmegaConf.to_container(ckpt_cfg.model, resolve=True))
    model.video_backbone.model_path = None
    model.architecture.mot_checkpoint_mixed_attn = live_cfg.model.architecture.get("mot_checkpoint_mixed_attn", True)
    with open_dict(live_cfg):
        live_cfg.model = model
    return model


def load_alpha_masked_weights(architecture, weights, source_shapes=None):
    """Load ALL parameters strictly, including the three original 80D IO maps."""
    from safetensors.torch import load_file
    if source_shapes is None:
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            source_shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}
    target = architecture.state_dict()
    if set(target) != set(source_shapes):
        raise ValueError("Masked Alpha checkpoint key mismatch")
    for key, tensor in target.items():
        if tuple(tensor.shape) != source_shapes[key]:
            raise ValueError(f"Masked Alpha shape mismatch at {key}: {tuple(tensor.shape)} != {source_shapes[key]}")
    for key in ("action_backbone.action_encoder.weight", "proprio_encoder.weight"):
        if target[key].shape[1] != 80:
            raise ValueError(f"Masked Alpha requires 80D input: {key}")
    if target["action_backbone.action_decoder.weight"].shape[0] != 80:
        raise ValueError("Masked Alpha requires 80D output")
    architecture.load_state_dict(load_file(str(weights), device="cpu"), strict=True,
                                 assign=any(p.is_meta for p in architecture.parameters()))
    if any(p.is_meta for p in architecture.parameters()):
        raise RuntimeError("Unmaterialized parameters remain after strict Alpha load")
    return dict(strategy="alpha_joint_masked", source_weights=str(Path(weights).resolve()),
                source_action_dim=80, target_action_dim=80, raw_action_dim=14,
                active_action_indices=list(range(14)), retained_tensors=len(target),
                retained_numel=sum(t.numel() for t in target.values()),
                retained_video_numel=sum(t.numel() for k, t in target.items() if k.startswith("video_backbone.")),
                retained_action_numel=sum(t.numel() for k, t in target.items() if k.startswith("action_backbone.")),
                reinitialized_modules=[], reinitialized_keys=[], reinitialized_numel=0)


def load_alpha_joint_weights(architecture, weights, source_shapes=None):
    """Strictly retain ALL compatible tensors; never broadly ignore mismatches."""
    from safetensors.torch import load_file
    if source_shapes is None:
        with safe_open(str(weights), framework="pt", device="cpu") as handle:
            source_shapes = {k: tuple(handle.get_slice(k).get_shape()) for k in handle.keys()}
    target = architecture.state_dict()
    if set(target) != set(source_shapes):
        raise ValueError(f"Checkpoint key mismatch: missing={sorted(set(target) - set(source_shapes))}, unexpected={sorted(set(source_shapes) - set(target))}")
    if not RESET_KEYS <= set(target):
        raise ValueError("Architecture lacks the three supported joint representation mappings")
    for key, tensor in target.items():
        expected = list(tensor.shape)
        if key in {"action_backbone.action_encoder.weight", "proprio_encoder.weight"}:
            if expected[1] != 14:
                raise ValueError(f"Expected 14D input: {key}")
            expected[1] = 80
        elif key in {"action_backbone.action_decoder.weight", "action_backbone.action_decoder.bias"}:
            if expected[0] != 14:
                raise ValueError(f"Expected 14D output: {key}")
            expected[0] = 80
        if tuple(expected) != source_shapes[key]:
            raise ValueError(f"Unexpected shape mismatch at {key}: checkpoint={source_shapes[key]}, expected={tuple(expected)}")
    # New mappings must be real tensors even if a skeleton used meta allocation.
    for name in RESET_MODULES:
        module = architecture.get_submodule(name)
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"Only Linear representation mappings are supported: {name}")
        if any(p.is_meta for p in module.parameters()):
            module.to_empty(device="cpu")
        module.reset_parameters()
    state = load_file(str(weights), device="cpu")
    for key in RESET_KEYS:
        del state[key]
    result = architecture.load_state_dict(state, strict=False, assign=any(p.is_meta for p in architecture.parameters()))
    if set(result.missing_keys) != RESET_KEYS or result.unexpected_keys:
        raise RuntimeError(f"Unexpected transfer result: {result}")
    if any(p.is_meta for p in architecture.parameters()):
        raise RuntimeError("Unmaterialized parameters remain after Alpha transfer")
    retained = {k: v.numel() for k, v in target.items() if k not in RESET_KEYS}
    report = dict(strategy="alpha_joint_transfer", source_action_dim=80, target_action_dim=14, source_weights=str(Path(weights).resolve()),
                  retained_tensors=len(retained), retained_numel=sum(retained.values()),
                  retained_video_numel=sum(n for k, n in retained.items() if k.startswith("video_backbone.")),
                  retained_action_numel=sum(n for k, n in retained.items() if k.startswith("action_backbone.")),
                  reinitialized_modules=list(RESET_MODULES), reinitialized_keys=sorted(RESET_KEYS),
                  reinitialized_numel=sum(target[k].numel() for k in RESET_KEYS))
    if not report["retained_video_numel"] or not report["retained_action_numel"]:
        raise RuntimeError("Transfer must retain both pretrained video and action parameters")
    return report
