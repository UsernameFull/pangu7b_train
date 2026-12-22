"""Docker smoke test: compare native dense autograd with chunked backward and two-rank AdamW."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

import schedule
from partition import Partition
from train import language_loss


def main():
    torch.manual_seed(1234)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                                         num_attention_heads=4, num_hidden_layers=2, use_cache=False))
    batch = torch.randint(0, 128, (2, 33))
    # This tiny CPU fixture uses a generic decoder, not Ascend-specific paths.
    schedule.NATIVE_DECODER = 0
    schedule.FUSED_CE = 0
    schedule.LOSS_CHUNK = 17
    y = batch[:, 1:].reshape(-1)
    expected = nn.functional.cross_entropy(model(batch[:, :-1]).logits.flatten(0, 1), y)
    (expected / 4).backward()
    reference = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    actual = language_loss(model, batch, True)
    torch.testing.assert_close(actual, expected)
    for p, ref in zip(model.parameters(), reference, strict=True):
        torch.testing.assert_close(p.grad, ref, atol=1e-6, rtol=1e-5)
    dist.init_process_group('gloo')
    try:
        assert dist.get_world_size() == 2
        toy = nn.Linear(16, 4).bfloat16()
        dense = nn.Linear(16, 4)
        dense.load_state_dict(toy.state_dict())
        opt = torch.optim.AdamW(dense.parameters(), lr=1e-5, weight_decay=.01, foreach=False)
        split = Partition(toy, 1)
        for step in range(1, 5):
            for p, base in zip(toy.parameters(), dense.parameters(), strict=True):
                p.grad = torch.full_like(p, step + dist.get_rank())
                base.grad = torch.full_like(base, step + .5)
            opt.step()
            grad, update, n = split.update(True)
            assert grad > 0 and update > 0 and n == step
            for p, base in zip(toy.parameters(), dense.parameters(), strict=True):
                torch.testing.assert_close(p, base.bfloat16(), rtol=0, atol=0)
            flat = torch.cat([p.view(-1) for p in dense.parameters()])
            torch.testing.assert_close(split.master[0], flat.chunk(2)[dist.get_rank()], rtol=1e-6, atol=1e-8)
        print('CPU autograd + AdamW parity passed, rank', os.environ['RANK'])
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
