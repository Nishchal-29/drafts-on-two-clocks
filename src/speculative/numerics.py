"""Numerical guard for Qwen FP16 speculative verification."""
import torch


def top_two_margin(logits):
    # Compute the difference in FP32, without casting the full vocabulary.
    # The argmax itself is still taken from the original FP16 target logits.
    values = torch.topk(logits, k=2, dim=-1, sorted=True).values.float()
    return values[..., 0] - values[..., 1]
