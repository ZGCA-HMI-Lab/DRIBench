"""Execution settings shared with the user's FastWAM ZeRO-1 training run."""
import torch


def compile_vae_encode(vae):
    compiled = torch.compile(vae.model.encode, backend="cudagraphs", fullgraph=True)
    scales = {}

    def encode(videos, scale):
        # The native VAE keeps mean/std in a CPU Python list. CPU graph inputs
        # make the cudagraph backend skip capture, so stage these constants
        # once using exactly the conversion performed inside native encode.
        if isinstance(scale, (list, tuple)) and isinstance(scale[0], torch.Tensor):
            key = (id(scale), videos.device, videos.dtype)
            if key not in scales:
                scales[key] = [s.to(device=videos.device, dtype=videos.dtype) for s in scale]
            scale = scales[key]
        # Own the output: CUDA Graph replay otherwise reuses its storage.
        return compiled(videos, scale).clone()

    vae.model.encode = encode
