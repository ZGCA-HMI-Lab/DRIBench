"""Compare joint-layer checkpointing outputs and gradients on real DiT blocks."""
import copy

import torch

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.wan_video_dit import precompute_freqs_cis


def main():
    torch.manual_seed(42)
    common = dict(action_dim=14, ffn_dim=64, text_dim=16, freq_dim=16, eps=1e-6,
                  num_heads=2, attn_head_dim=16, num_layers=2)
    reference = MoT({"video": ActionDiT(hidden_dim=32, **common),
                     "action": ActionDiT(hidden_dim=16, **common)}).train()
    checkpointed = copy.deepcopy(reference)
    checkpointed.mot_checkpoint_mixed_attn = True
    inputs = dict(video_tokens=torch.randn(1, 5, 32), action_tokens=torch.randn(1, 3, 16),
                  video_freqs=precompute_freqs_cis(16, 5).unsqueeze(1),
                  action_freqs=precompute_freqs_cis(16, 3).unsqueeze(1),
                  video_t_mod=torch.randn(1, 6, 32), action_t_mod=torch.randn(1, 6, 16),
                  video_context=torch.randn(1, 4, 32), action_context=torch.randn(1, 4, 16),
                  video_context_mask=torch.ones(1, 4, dtype=torch.bool),
                  action_context_mask=torch.ones(1, 4, dtype=torch.bool),
                  attention_mask=torch.ones(8, 8, dtype=torch.bool))
    outputs = []
    input_grads = []
    for model in (reference, checkpointed):
        data = {key: value.clone() for key, value in inputs.items()}
        for key in ("video_tokens", "action_tokens", "video_t_mod", "action_t_mod"):
            data[key].requires_grad_(True)
        output = model.forward_joint_core(**data)
        sum(value.square().mean() for value in output).backward()
        outputs.append(output)
        input_grads.append({key: value.grad for key, value in data.items() if value.requires_grad})
    for left, right in zip(*outputs):
        torch.testing.assert_close(left, right)
    for key in input_grads[0]:
        torch.testing.assert_close(input_grads[0][key], input_grads[1][key])
    for (name, left), (_, right) in zip(reference.named_parameters(), checkpointed.named_parameters()):
        if left.grad is None:
            assert right.grad is None, name
        else:
            torch.testing.assert_close(left.grad, right.grad, msg=name)
    print("PASS: checkpointing preserves both expert outputs, input gradients and parameter gradients")


if __name__ == "__main__":
    main()
