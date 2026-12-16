import sys
from types import ModuleType
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from skyrl.backends.skyrl_train.utils.numerics import soft_cross_entropy


def _worker(rank, world_size, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
    try:
        # Only the backend's tensor arithmetic is needed; no Megatron model is constructed.
        modules = {name: ModuleType(name) for name in ("megatron", "megatron.core", "megatron.core.parallel_state")}
        modules["megatron.core"].parallel_state = modules["megatron.core.parallel_state"]
        with patch.dict(sys.modules, modules):
            from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
                ChunkedDistributedLogprob,
                DistributedLogprob,
                FusedLinearChunkedDistributedLogprob,
            )

        teacher = torch.tensor([[[-1.0, 0.0, 1.0, -2.0, -3.0, -4.0, -5.0]]])
        start, end = 7 * rank // world_size, 7 * (rank + 1) // world_size
        for offset, gap in ((0.0, 0.0), (4.0, 0.0), (0.0, 1e-7)):
            student = teacher + offset
            student[..., 1] += gap
            shard = student[..., start:end].clone().requires_grad_(True)
            soft_cross_entropy(shard, teacher[..., start:end], dist.group.WORLD).sum().backward()
            reference = student.double().softmax(-1) - teacher.double().softmax(-1)
            if gap == 0:
                assert torch.equal(shard.grad, torch.zeros_like(shard))
            else:
                torch.testing.assert_close(shard.grad.double(), reference[..., start:end], rtol=2e-5, atol=1e-16)

        # A teacher-masked token (gradient fallback) next to a shared mask (loss clamp).
        masked_teacher = teacher.clone()
        masked_teacher[..., 5:] = -torch.inf
        student = teacher.clone()
        student[..., 5] = -1.0
        student[..., 6] = -torch.inf
        shard = student[..., start:end].clone().requires_grad_(True)
        loss = soft_cross_entropy(shard, masked_teacher[..., start:end], dist.group.WORLD)
        loss.sum().backward()
        p = masked_teacher.double().softmax(-1)
        log_q = student.double().log_softmax(-1)
        expected_loss = -(p[..., :6] * log_q[..., :6]).sum(-1)
        torch.testing.assert_close(loss.double(), expected_loss, rtol=1e-6, atol=0)
        reference = log_q.exp() - p
        torch.testing.assert_close(shard.grad.double(), reference[..., start:end], rtol=1e-6, atol=1e-7)

        for cls in (DistributedLogprob, ChunkedDistributedLogprob, FusedLinearChunkedDistributedLogprob):
            logits = torch.full((1, 1, 7), -40.0)
            logits[..., 3] = 0.0
            shard = logits[..., start:end].clone().requires_grad_(True)
            target = torch.tensor([[3]])
            if cls is FusedLinearChunkedDistributedLogprob:
                hidden = torch.ones(1, 1, 1, requires_grad=True)
                output = cls.apply(hidden, shard.reshape(-1, 1), target, start, end, 1, dist.group.WORLD, False)
            elif cls is ChunkedDistributedLogprob:
                output = cls.apply(shard, target, start, end, 1, dist.group.WORLD, False)
            else:
                output = cls.apply(shard, target, start, end, dist.group.WORLD, False)
            output.sum().backward()
            tail = 6 * torch.exp(torch.tensor(-40.0, dtype=torch.float64))
            reference = torch.full(
                (1, 1, 7), -float(torch.exp(torch.tensor(-40.0, dtype=torch.float64))), dtype=torch.float64
            )
            reference[..., 3] = tail
            reference /= 1 + tail
            torch.testing.assert_close(output.double(), -torch.log1p(tail).reshape(1, 1), rtol=2e-6, atol=0)
            torch.testing.assert_close(shard.grad.double(), reference[..., start:end], rtol=2e-6, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_loss_numerics_across_unequal_vocabulary_shards(tmp_path, world_size):
    mp.spawn(_worker, args=(world_size, (tmp_path / "store").as_uri()), nprocs=world_size, join=True)
