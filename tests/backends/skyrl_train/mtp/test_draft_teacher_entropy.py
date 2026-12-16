"""The distribution draft loss's ``mtp_kl_loss``: its teacher-entropy part, taken once on the policy's logits and
rolled per depth (``rolled_draft_teacher_entropy`` of ``vocab_parallel_entropy``, as the Megatron wrapper takes it),
equals the masked-mean entropy of each depth's rolled full-vocab teacher (``build_teacher_logits``) on every rank:
unpacked, packed, and packed under CP = 2 and TP x CP = 2 x 2 (gloo)."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytest.importorskip("megatron.core.transformer.multi_token_prediction", reason="requires the megatron extra")

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

DEPTHS = 3
VOCAB = 22  # split in two shards at TP = 2
# Packed segments: real lengths, and padded lengths (multiples of 2 * CP = 4) for the zigzag CP split.
REAL_LENGTHS = (9, 5, 12, 2)
PADDED = (12, 8, 12, 4)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _logits(shape) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    logits = 3.0 * torch.randn(*shape, VOCAB, generator=gen)
    logits[..., 0, :] += 20.0  # a confident position
    return logits


def _worker(rank, tp, cp, packed, port, ret):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=tp * cp)
    try:
        from megatron.core.packed_seq_params import PackedSeqParams

        from skyrl.backends.skyrl_train.distributed.megatron import model_utils
        from skyrl.backends.skyrl_train.mtp.draft_loss import (
            distribution_valid_mask,
        )
        from skyrl.backends.skyrl_train.mtp.soft_ce import (
            build_teacher_logits,
            rolled_draft_teacher_entropy,
            shift_mask_for_mtp,
        )

        # rank = cp_rank * tp + tp_rank; every rank creates every group, in the same order.
        tp_rank, cp_rank = rank % tp, rank // tp
        tp_groups = [dist.new_group([c * tp + t for t in range(tp)]) for c in range(cp)]
        cp_groups = [dist.new_group([c * tp + t for c in range(cp)]) for t in range(tp)]
        tp_group, cp_group = tp_groups[cp_rank], cp_groups[tp_rank]
        # vocab_parallel_entropy reduces over Megatron's TP group.
        model_utils.mpu.get_tensor_model_parallel_group = lambda: tp_group
        shard = slice(tp_rank * VOCAB // tp, (tp_rank + 1) * VOCAB // tp)

        if packed:
            cu = torch.tensor([0, *torch.tensor(PADDED).cumsum(0).tolist()], dtype=torch.int32)
            params = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                cu_seqlens_q_padded=cu,
                cu_seqlens_kv_padded=cu,
            )
            total = int(cu[-1])
            # This CP rank's rows of the packed stream, in its local order.
            rows = model_utils.packed_cp_local_values(torch.arange(total), cu, cp, cp_rank)
            full_vocab = _logits((total,))[rows].unsqueeze(0)
            masks = [
                distribution_valid_mask(torch.tensor(REAL_LENGTHS), d, cu, cp, cp_rank).float() for d in range(DEPTHS)
            ]
        else:
            params, cp_group = None, None
            attention_mask = torch.zeros(3, 10)
            attention_mask[0, 3:] = 1  # left padded
            attention_mask[1, :7] = 1  # right padded
            attention_mask[2] = 1
            full_vocab = _logits((3, 10))
            masks = [shift_mask_for_mtp(attention_mask, d) for d in range(DEPTHS)]
        norm = torch.tensor(17.0)  # the mini-batch's count, as mtp_draft_token_counts gives it

        token_entropy = model_utils.vocab_parallel_entropy(full_vocab[..., shard].contiguous(), chunk_size=4)
        results = []
        for depth, mask in enumerate(masks):
            # The reference: the entropy of this depth's teacher, the whole vocab's logits rolled across the CP ranks.
            log_p = torch.log_softmax(build_teacher_logits(full_vocab, depth, params, cp_group), dim=-1)
            expected = (-(log_p.exp() * log_p).sum(-1) * mask).sum() / norm
            got = rolled_draft_teacher_entropy(token_entropy, mask, depth, params, cp_group, norm)
            results.append((float(expected), float(got), int(mask.sum())))
        ret[rank] = results
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("tp", "cp", "packed"),
    [(1, 1, False), (1, 1, True), (1, 2, True), (2, 2, True)],
    ids=["unpacked", "packed", "packed-cp2", "packed-tp2-cp2"],
)
def test_rolled_teacher_entropy_matches_per_depth_entropy(tp, cp, packed):
    with mp.Manager() as manager:
        ret = manager.dict()
        mp.spawn(_worker, args=(tp, cp, packed, _free_port(), ret), nprocs=tp * cp, join=True)
        ret = dict(ret)
    assert sorted(ret) == list(range(tp * cp))
    for rank, results in ret.items():
        assert len(results) == DEPTHS
        for depth, (expected, got, kept) in enumerate(results):
            assert kept > 0, (rank, depth)  # every rank keeps positions at every depth, so the check is not vacuous
            assert abs(got - expected) <= 1e-5 * max(1.0, abs(expected)), (rank, depth, expected, got)
