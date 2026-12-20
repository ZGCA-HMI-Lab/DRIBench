"""Encode south prompts with original Wan T5; never load Alpha weights."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from tqdm import tqdm
from openwam.dataloader.robotwin_south import jsonl, validate_dataset
from openwam.dataloader.transforms.multiview import format_prompt_for_inference
from openwam.dataloader.utils.text_cache import prompt_key
from openwam.model.video_backbone.wan.encode import encode_text
from openwam.model.video_backbone.wan.models.text_encoder import WanTextEncoder, HuggingfaceTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "assets/south_text_cache_wan")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        raise FileExistsError("Cache manifest already exists; select another --output to regenerate")
    validate_dataset(os.environ["OPENWAM_DATASET"])
    prompts = sorted({format_prompt_for_inference(row["task"]) for row in
                      jsonl(Path(os.environ["OPENWAM_DATASET"]) / "meta/tasks.jsonl")})
    directory = Path(os.environ['OPENWAM_VIDEO_MODEL']).resolve()
    weights = directory / 'models_t5_umt5-xxl-enc-bf16.pth'
    vb = {'tokenizer': {'class': 'openwam.model.video_backbone.wan.models.text_encoder.HuggingfaceTokenizer', 'attr': 'tokenizer', 'subdir': 'google/umt5-xxl', 'path_kwarg': 'name', 'kwargs': {'seq_len': 512, 'clean': 'whitespace'}}}
    spec = {'attr': 'text_encoder', 'model_class': 'openwam.model.video_backbone.wan.models.text_encoder.WanTextEncoder', 'extra_kwargs': {}}
    print(f'Loading original Wan T5 from {weights}; prompts={len(prompts)}; seq_len=512', flush=True)
    with torch.device('meta'):
        encoder = WanTextEncoder()
    state = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    encoder.load_state_dict(state, strict=True, assign=True)
    del state
    encoder = encoder.to(device='cuda', dtype=torch.bfloat16).eval().requires_grad_(False)
    tokenizer = HuggingfaceTokenizer(str(directory / 'google/umt5-xxl'), seq_len=512, clean='whitespace')
    args.output.mkdir(parents=True, exist_ok=True)
    checks = []
    started = time.monotonic()
    with torch.no_grad():
        for start in tqdm(range(0, len(prompts), args.batch_size), desc="Wan T5 cache"):
            selected = prompts[start:start + args.batch_size]
            # Preserve the configured GEMM batch shape for the final prompts;
            # BF16 T5 can produce different numerics with a smaller last batch.
            encoded_prompts = selected + [selected[-1]] * (args.batch_size - len(selected))
            context, lengths = encode_text(encoded_prompts, tokenizer=tokenizer, text_encoder=encoder, device="cuda")
            for prompt, embedding, length in zip(selected, context, lengths):
                path = args.output / f"{prompt_key(prompt)}.pt"
                temp = path.with_suffix(".pt.tmp")
                torch.save(dict(context=embedding.cpu().contiguous().clone(), seq_len=int(length)), temp)
                os.replace(temp, path)
            if start == 0:
                # Re-run the original online function on the same batch and
                # compare persisted data, including masks and padded zeros.
                online, online_lengths = encode_text(encoded_prompts, tokenizer=tokenizer, text_encoder=encoder, device="cuda")
                for index, prompt in enumerate(selected):
                    saved = torch.load(args.output / f"{prompt_key(prompt)}.pt", weights_only=True)
                    error = (saved["context"].float() - online[index].cpu().float()).abs().max().item()
                    if error != 0 or saved["seq_len"] != int(online_lengths[index]):
                        raise RuntimeError(f"Offline/online mismatch: {prompt!r}, max_abs_error={error}")
                    checks.append(dict(prompt_sha256=prompt_key(prompt), max_abs_error=error))
    stat = weights.stat()
    manifest = dict(status="complete", seq_len=512, hidden_dim=4096, dtype="bfloat16",
        encoding_batch_size=args.batch_size,
        source_weights=str(weights), source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
        tokenizer=vb["tokenizer"], text_encoder_component=spec,
        prompts={prompt_key(prompt): prompt for prompt in prompts},
        online_validation=checks, generation_seconds=time.monotonic() - started)
    temp = args.output / "manifest.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    os.replace(temp, args.output / "manifest.json")
    print(f"Complete: {len(prompts)} prompts -> {args.output}; online comparison exact", flush=True)


if __name__ == "__main__":
    main()
