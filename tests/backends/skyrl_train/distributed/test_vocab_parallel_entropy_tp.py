import sys
from types import ModuleType
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

VOCAB = 13


def _reference(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fp64 entropy and dH/dz with the max-tied exp(0) terms kept out of the tail."""
    z = logits.double()
    s = z - z.amax(dim=-1, keepdim=True)
    e = s.exp()
    leading = s == 0
    tail = e.masked_fill(leading, 0.0).sum(-1, keepdim=True)
    count = leading.sum(-1, keepdim=True).double()
    # -inf logits carry no mass: drop their 0 * inf terms.
    gap = torch.where(e > 0, -s, 0.0)
    mean_gap = (e * gap).sum(-1, keepdim=True) / (count + tail)
    entropy = count.log() + torch.log1p(tail / count) + mean_gap
    return entropy.squeeze(-1), e / (count + tail) * (gap - mean_gap)


def _cases(dtype: torch.dtype) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    # Logits on a 1/64 grid so shifting by a multiple of 64 is exact in fp32 and bf16 alike.
    ordinary = torch.round(torch.randn(6, VOCAB, generator=gen, dtype=torch.float64) * 128) / 64
    confident = -30.0 - torch.round(torch.rand(4, VOCAB, generator=gen, dtype=torch.float64) * 640) / 64
    confident[torch.arange(4), torch.tensor([0, 5, 9, 12])] = 0.0
    ties = ordinary[:3].clone() - 8.0
    ties[0, [0, 12]] = 0.0  # across the first and last shard
    ties[1, [3, 4, 11]] = 0.0  # within and across shards
    ties[2, :] = -40.0
    ties[2, [1, 7]] = 0.0  # confident and tied
    flat = torch.full((2, VOCAB), 3.0, dtype=torch.float64)
    flat[1] = -5.0
    masked = ordinary[:2].clone()
    masked[:, [2, 10]] = -torch.inf
    cases = {"ordinary": ordinary, "confident": confident, "ties": ties, "flat": flat, "masked": masked}
    return {name: value.to(dtype) for name, value in cases.items()}


def _import_model_utils():
    modules = {name: ModuleType(name) for name in ("megatron", "megatron.core", "megatron.core.parallel_state")}
    modules["megatron.core"].parallel_state = modules["megatron.core.parallel_state"]
    modules["megatron.core.parallel_state"].get_tensor_model_parallel_group = lambda: dist.group.WORLD
    with patch.dict(sys.modules, modules):
        from skyrl.backends.skyrl_train.distributed.megatron import model_utils
    return model_utils


def _assert_grad_close(actual: torch.Tensor, expected: torch.Tensor, name: str, rtol: float) -> None:
    # Ordinary rows have entries where s + E_p[-s] cancels; allow error relative to the row's largest entry.
    atol = 0.0 if name == "confident" else rtol * expected.abs().amax(dim=-1, keepdim=True)
    error = (actual.double() - expected).abs()
    bound = rtol * expected.abs() + atol
    assert bool((error <= bound).all()), f"{name}: max excess {(error - bound).max().item()}"


def _worker(rank, world_size, init_method):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
    try:
        model_utils = _import_model_utils()
        start, end = VOCAB * rank // world_size, VOCAB * (rank + 1) // world_size

        for dtype, rtol, grad_rtol in ((torch.float32, 2e-6, 2e-6), (torch.bfloat16, 2e-6, 8e-3)):
            for name, logits in _cases(dtype).items():
                expected, expected_grad = _reference(logits)
                weights = torch.linspace(-1.0, 2.0, logits.shape[0], dtype=torch.float64)
                shard = logits[:, start:end].clone().requires_grad_(True)
                before = shard.detach().clone()
                entropy = model_utils.vocab_parallel_entropy(shard[None])[0]
                assert entropy.dtype == torch.float32
                (entropy * weights).sum().backward()
                assert torch.equal(shard.detach(), before)
                assert shard.grad.dtype == dtype
                torch.testing.assert_close(entropy.double(), expected, rtol=rtol, atol=0)
                _assert_grad_close(shard.grad, (expected_grad * weights[:, None])[:, start:end], name, grad_rtol)
                if name == "flat":
                    assert torch.equal(shard.grad, torch.zeros_like(shard.grad))
                    torch.testing.assert_close(
                        entropy.double(), torch.full_like(expected, torch.log(torch.tensor(13.0)).item())
                    )

                # In fp32, a shift by a multiple of 64 leaves every s = z - max unchanged.
                for shift in (-128.0, 64.0) if dtype == torch.float32 else ():
                    shifted = (logits[:, start:end] + shift).requires_grad_(True)
                    shifted_entropy = model_utils.vocab_parallel_entropy(shifted[None])[0]
                    (shifted_entropy * weights).sum().backward()
                    assert torch.equal(shifted_entropy, entropy)
                    assert torch.equal(shifted.grad, shard.grad)

        # Chunked and packed (weighted-sum) entry points against the same fp64 reference.
        logits = torch.cat(list(_cases(torch.float32).values()))
        expected, expected_grad = _reference(logits)
        for chunk_size in (None, 4):
            shard = logits[:, start:end].clone().requires_grad_(True)
            entropy = model_utils.vocab_parallel_entropy(shard[None], chunk_size=chunk_size)[0]
            entropy.sum().backward()
            torch.testing.assert_close(entropy.double(), expected, rtol=2e-6, atol=0)
            torch.testing.assert_close(shard.grad.double(), expected_grad[:, start:end], rtol=2e-6, atol=1e-7)

        num_sequences, seq_len = 3, logits.shape[0] // 3
        packed = logits[: num_sequences * seq_len]
        loss_mask = torch.rand(num_sequences, seq_len - 1, generator=torch.Generator().manual_seed(1))
        loss_mask[1, 2] = 0.0
        weights = torch.zeros(num_sequences, seq_len, dtype=torch.float64)
        weights[:, :-1] = loss_mask.double()
        weights = weights.reshape(-1) / weights.sum()
        packed_expected, packed_grad = _reference(packed)
        for chunk_size in (None, 2):
            shard = packed[:, start:end].clone().requires_grad_(True)
            entropy, entropy_for_loss = model_utils.vocab_parallel_entropy_packed_sequences(
                shard[None],
                torch.arange(num_sequences + 1) * seq_len,
                seq_len,
                seq_len - 1,
                torch.ones(num_sequences, seq_len, dtype=torch.bool),
                loss_mask,
                None,
                chunk_size=chunk_size,
            )
            entropy_for_loss.backward()
            torch.testing.assert_close(entropy.double(), (packed_expected * weights).sum(), rtol=2e-6, atol=0)
            torch.testing.assert_close(entropy_for_loss, entropy)
            torch.testing.assert_close(
                shard.grad.double(), (packed_grad * weights[:, None])[:, start:end], rtol=2e-6, atol=1e-8
            )
    finally:
        dist.destroy_process_group()


def test_reference_matches_autograd_on_ordinary_rows():
    logits = _cases(torch.float64)["ordinary"].requires_grad_(True)
    log_probs = logits.log_softmax(-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    entropy.sum().backward()
    expected, expected_grad = _reference(logits.detach())
    torch.testing.assert_close(entropy.detach(), expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(logits.grad, expected_grad, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("world_size", [1, 2, 3])
def test_vocab_parallel_entropy_accuracy_across_shards(tmp_path, world_size):
    mp.spawn(_worker, args=(world_size, (tmp_path / "store").as_uri()), nprocs=world_size, join=True)
