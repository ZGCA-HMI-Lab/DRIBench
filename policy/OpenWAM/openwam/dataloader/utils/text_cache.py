"""Prompt-keyed, offline Alpha T5 embeddings (512 tokens, bf16)."""
import functools
import hashlib
import json
from pathlib import Path

import torch


def prompt_key(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=16)
def read_embedding(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    context, length = payload["context"], payload["seq_len"]
    if (context.shape != (512, 4096) or context.dtype != torch.bfloat16
            or not 0 < length <= 512 or not torch.isfinite(context).all()
            or torch.count_nonzero(context[length:]).item()):
        raise ValueError(f"Invalid Alpha text cache: {path}")
    return context, int(length)


class TextCache:
    def __init__(self, directory, prompts):
        self.root = Path(directory).resolve()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if (self.manifest.get("status") != "complete" or self.manifest.get("seq_len") != 512
                or self.manifest.get("hidden_dim") != 4096 or self.manifest.get("dtype") != "bfloat16"):
            raise ValueError("Alpha text cache is incomplete or uses incompatible encoding")
        source = Path(self.manifest["source_weights"])
        if source.exists():
            stat = source.stat()
            if (stat.st_size != self.manifest["source_size"]
                    or stat.st_mtime_ns != self.manifest["source_mtime_ns"]):
                raise ValueError("Source checkpoint changed after text encoding; regenerate Alpha text cache")
        for prompt in prompts:
            key = prompt_key(prompt)
            if self.manifest["prompts"].get(key) != prompt or not (self.root / f"{key}.pt").is_file():
                raise ValueError(f"Missing Alpha cached prompt: {prompt!r}; regenerate text cache")

    def get(self, prompt):
        if self.manifest["prompts"].get(prompt_key(prompt)) != prompt:
            raise ValueError(f"Prompt is absent from Alpha text cache: {prompt!r}")
        return read_embedding(str(self.root / f"{prompt_key(prompt)}.pt"))
