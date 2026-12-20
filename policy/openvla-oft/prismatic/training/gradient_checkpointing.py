"""Enable non-reentrant recomputation for OFT language and vision encoders."""
import torch
from torch.utils.checkpoint import checkpoint


def _checkpoint_forward(module):
    original = module.forward

    def forward(*args, **kwargs):
        if module.training and torch.is_grad_enabled():
            return checkpoint(original, *args, use_reentrant=False, **kwargs)
        return original(*args, **kwargs)

    return forward


def enable_training_gradient_checkpointing(model):
    # Non-reentrant checkpointing supports frozen input embeddings and DDP.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if not model.is_gradient_checkpointing:
        raise RuntimeError('Language model gradient checkpointing did not activate')
    model.config.use_cache = False
    model.language_model.config.use_cache = False
    vision = model.vision_backbone
    if hasattr(vision, 'vision_backbone'):
        vision = vision.vision_backbone
    enabled = []
    for name in ('featurizer', 'fused_featurizer'):
        encoder = getattr(vision, name, None)
        if encoder is None:
            continue
        if getattr(encoder, '_supports_block_checkpointing', False):
            encoder.set_grad_checkpointing(True)
        elif not getattr(encoder, '_oft_checkpointed_forward', False):
            # timm's get_intermediate_layers path bypasses its grad_checkpointing flag.
            encoder.forward = _checkpoint_forward(encoder)
            encoder._oft_checkpointed_forward = True
        enabled.append(name)
    if not enabled:
        raise RuntimeError('No vision encoders found for gradient checkpointing')
    return dict(language_model=True, vision_encoders=enabled, use_reentrant=False)
