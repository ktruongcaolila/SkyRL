"""CPU tests for the hard-label MTP draft loss (cross-entropy on the generated tokens): the target shift in the packed
log-prob helpers (CP=1 and CP=2 layouts) and its alignment to the tokens it scores. Also the positions both draft
losses train and their counts, on generations only or on every token, unpacked, packed (with sub-sequences) and
CP-split. The pipeline stages that lay out the token ids are covered in ``distributed/test_rank_microbatch.py``.

uv run --isolated --extra dev pytest tests/backends/skyrl_train/mtp/test_mtp_draft_loss.py
"""

from typing import NamedTuple, Optional
from unittest.mock import patch

import pytest
import torch

from skyrl.backends.skyrl_train.mtp.draft_loss import (
    combine_depth_losses,
    distribution_valid_lengths,
    distribution_valid_mask,
    generated_token_mask,
    mtp_draft_mask,
    mtp_draft_token_counts,
    mtp_target_aligned,
    segment_real_lengths,
)
from skyrl.train.config.config import MTPLossType
from skyrl.train.fused_lm_head import FusedLmHeadBackend

# CPU CI also runs these tests without the megatron extra; the tests that need it skip.
try:
    import megatron.core.parallel_state as mpu

    from skyrl.backends.skyrl_train.distributed.megatron import model_utils
    from skyrl.backends.skyrl_train.distributed.megatron.rank_microbatch import (
        HostMicrobatch,
        LossTensors,
    )
    from skyrl.backends.skyrl_train.distributed.megatron.token_metadata import (
        TokenLayout,
    )

    _has_megatron = True
except ImportError:
    _has_megatron = False

SEQ = 8
BASE = 100  # token ids are BASE + position, so a scored id names the position it came from


def _scored_ids(target_shift: int, cp_size: int = 1, cp_rank: int = 0) -> torch.Tensor:
    """The target id each local packed position scores, via a fused op that returns its targets."""
    seen = {}

    def fused_apply(backend, hidden, weight, rolled_targets, *args, **kwargs):
        seen["targets"] = rolled_targets.clone()
        return rolled_targets.to(torch.float32)

    target = (BASE + torch.arange(SEQ)).unsqueeze(0)
    with (
        patch.object(model_utils.torch.distributed, "get_world_size", return_value=cp_size),
        patch.object(model_utils.torch.distributed, "get_rank", return_value=cp_rank),
        patch.object(model_utils, "_fused_lm_head_logprob_apply", side_effect=fused_apply),
        patch.object(model_utils, "allgather_cp_sharded_packed_tensor", side_effect=lambda t, *a: t),
    ):
        model_utils.from_parallel_hidden_to_logprobs_packed_sequences(
            torch.zeros((1, SEQ // cp_size, 4)),
            torch.zeros((16, 4)),
            target,
            torch.tensor([0, SEQ]),
            unpacked_seqlen=SEQ,
            vocab_start_index=0,
            vocab_end_index=16,
            group=object(),
            cp_group=object() if cp_size > 1 else None,
            target_shift=target_shift,
        )
    return seen["targets"].squeeze(0)


@pytest.mark.megatron
@pytest.mark.skipif(not _has_megatron, reason="megatron-core not installed")
@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("target_shift", [1, 2, 3])
def test_packed_target_shift_scores_the_token_that_many_positions_ahead(cp_size, cp_rank, target_shift):
    # target_shift=0 maps each local position to its global position under this CP layout.
    positions = _scored_ids(0, cp_size, cp_rank) - BASE
    expected = BASE + torch.remainder(positions + target_shift, SEQ)
    torch.testing.assert_close(_scored_ids(target_shift, cp_size, cp_rank), expected)


def _token_lp_scoring(target_shift: int, seq: int = SEQ) -> torch.Tensor:
    """A [1, seq - 1] stand-in for the unpacked MTP log-probs: column s holds the index it scores."""
    return (torch.arange(seq - 1, dtype=torch.float32) + target_shift).unsqueeze(0)


def _aligned(target_shift, num_actions, loss_mask, attention_mask, generations_only=True):
    """The hard-label loss's scores and mask at ``target_shift``, at the tokens they score."""
    heads = mtp_draft_mask(target_shift - 2, attention_mask, num_actions, loss_mask, generations_only=generations_only)
    return mtp_target_aligned(_token_lp_scoring(target_shift), target_shift, heads)


@pytest.mark.parametrize("target_shift", [2, 3])
def test_alignment_puts_each_action_tokens_score_in_its_column(target_shift):
    num_actions = 3
    lp, valid = _aligned(target_shift, num_actions, torch.ones(1, num_actions), torch.ones(1, SEQ))
    # Action i is sequence token SEQ - num_actions + i, whatever the shift.
    torch.testing.assert_close(lp[:, -num_actions:], torch.tensor([[5.0, 6.0, 7.0]]))
    torch.testing.assert_close(valid, torch.tensor([[0.0] * (SEQ - num_actions) + [1.0] * num_actions]))


def test_loss_mask_and_padding_invalidate_positions():
    target_shift = 2
    num_actions = 3
    loss_mask = torch.tensor([[1.0, 0.0, 1.0]])
    # Left padding: tokens 0-3 are padding, so the head position for action 0 (token 5, position 3) is not real.
    attention_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    lp, valid = _aligned(target_shift, num_actions, loss_mask, attention_mask)
    torch.testing.assert_close(valid[:, -num_actions:], torch.tensor([[0.0, 0.0, 1.0]]))
    torch.testing.assert_close(lp[:, -num_actions:], torch.tensor([[0.0, 0.0, 7.0]]))
    assert valid[:, :-num_actions].sum() == 0  # the prompt trains on generations only


def test_targets_without_a_head_position_are_invalid():
    # Five actions in an 8-token sequence at shift 4: action 0 (token 3) would need head position -1.
    lp, valid = _aligned(4, 5, torch.ones(1, 5), torch.ones(1, SEQ))
    torch.testing.assert_close(valid[:, -5:], torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]]))
    torch.testing.assert_close(lp[:, -5:], torch.tensor([[0.0, 4.0, 5.0, 6.0, 7.0]]))


def test_on_every_token_each_real_target_of_the_row_scores():
    """``train_on_generations_only=false``: the prompt's real tokens are targets too, from the real position
    ``target_shift`` earlier in the row; padding, and tokens with no real head position, are not."""
    attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 0]])  # a 3-token prompt (2-4), a 2-token response (5-6)
    loss_mask = torch.tensor([[0.0, 1.0, 0.0]])  # only token 6 is a trainable generated token
    lp, valid = _aligned(2, 3, loss_mask, attention_mask, generations_only=False)
    # Tokens 4-6 have real heads (2-4); token 7 is padding.
    torch.testing.assert_close(valid, torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]))
    torch.testing.assert_close(lp, torch.tensor([[0.0, 0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0]]))
    _, generated = _aligned(2, 3, loss_mask, attention_mask)
    torch.testing.assert_close(generated, torch.tensor([[0.0] * 6 + [1.0, 0.0]]))


@pytest.mark.parametrize("generations_only", [True, False])
def test_a_synthetic_row_trains_no_position(generations_only):
    """A DP padding row copies a real row's tokens; on every token its prompt would train, so ``real_sample_mask``
    drops it."""
    attention_mask = torch.tensor([[0, 1, 1, 1, 1, 1]] * 2)  # a 3-token prompt (1-3), a 2-token response (4-5)
    loss_mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    real = torch.tensor([True, False])
    mask = mtp_draft_mask(0, attention_mask, 2, loss_mask, generations_only=generations_only, real_sample_mask=real)
    # Depth 0 (shift 2): heads 1-3 have real targets 3-5, of which 4-5 are generated.
    expected = [False, False, True, True] if generations_only else [False, True, True, True]
    assert mask[0].tolist() == expected + [False] * 2
    assert not mask[1].any()


def test_distribution_valid_mask_keeps_each_segments_leading_valid_tokens():
    """The loss masks distribution_valid_lengths tokens from each padded segment start: those whose target,
    depth + 2 tokens on, is a real token of the segment."""
    attention_mask = torch.tensor([[0, 1, 1, 1, 0, 0], [1, 0, 1, 1, 1, 1]])
    assert segment_real_lengths(attention_mask).tolist() == [3, 5]
    lengths = segment_real_lengths(attention_mask, [torch.tensor([3]), [1, 0, 4]])  # a 1-token and an empty segment
    assert lengths.tolist() == [3, 1, 0, 4]
    padded = torch.tensor([0, 4, 8, 8, 12])
    expected_mask = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    assert torch.equal(distribution_valid_mask(lengths, 0, padded), expected_mask)
    for depth, expected in enumerate([[1, 0, 0, 2], [0, 0, 0, 1], [0, 0, 0, 0]]):
        assert distribution_valid_lengths(lengths, depth).tolist() == expected
        assert distribution_valid_mask(lengths, depth, padded).sum() == sum(expected)


@pytest.mark.megatron
@pytest.mark.skipif(not _has_megatron, reason="megatron-core not installed")
@pytest.mark.parametrize("generations_only,expected", [(True, [4, 2]), (False, [4, 2])])
def test_draft_token_counts_cover_every_microbatch_and_dp_rank(monkeypatch, generations_only, expected):
    """The per-depth denominators every microbatch's draft loss shares, so the losses add up to the token mean."""

    def host(attention_mask, loss_mask, real_sample_mask=None):
        return _host(Rows(torch.tensor([attention_mask]), 3, loss_mask), real_sample_mask)

    micro_batches = [
        # 4 real tokens (positions 4-7), 3 actions. Depth 0 (shift 2): action 0's head position (3) is padding, so 2
        # count; depth 1: 1. On every token: every real position with a real target, 4 - (depth + 2), the same here
        # as the 1-token prompt is no target with a real head.
        host([0, 0, 0, 0, 1, 1, 1, 1], torch.ones(1, 3)),
        # A padding microbatch, as token-based batching builds it: one real token, nothing to score.
        host([1, 0, 0, 0, 0, 0, 0, 0], torch.zeros(1, 3)),
        # A DP padding row copies a real row's tokens but is synthetic: it counts nothing.
        host([0, 0, 0, 0, 1, 1, 1, 1], torch.zeros(1, 3), torch.tensor([False])),
    ]
    dp_size = 2  # every DP rank holding the same counts
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda with_context_parallel: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, group: t.mul_(dp_size))
    counts = mtp_draft_token_counts(micro_batches, 2, generations_only=generations_only)
    torch.testing.assert_close(counts, torch.tensor(expected, dtype=torch.float32))


def test_combine_depth_losses_weights_depth_j_by_exp_minus_j_minus_1_over_gamma():
    per_depth = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    torch.testing.assert_close(combine_depth_losses(per_depth), per_depth.mean())
    weights = torch.exp(-torch.arange(4.0) / 2.0)
    loss = combine_depth_losses(per_depth, gamma=2.0)
    torch.testing.assert_close(loss, (per_depth * weights).sum() / weights.sum())
    loss.backward()
    torch.testing.assert_close(per_depth.grad, weights / weights.sum())


class Rows(NamedTuple):
    """Canonical ``[batch, seq]`` rows: what a microbatch's draft-loss positions follow from."""

    attention_mask: torch.Tensor
    num_actions: int
    loss_mask: torch.Tensor
    sub_seq_lengths: Optional[list] = None


def _host(rows: Rows, real_sample_mask=None) -> "HostMicrobatch":
    return HostMicrobatch(
        sequences=torch.zeros_like(rows.attention_mask),
        attention_mask=rows.attention_mask,
        position_ids=torch.zeros_like(rows.attention_mask),
        num_actions=rows.num_actions,
        sub_seq_lengths=rows.sub_seq_lengths,
        loss=LossTensors(loss_mask=rows.loss_mask, real_sample_mask=real_sample_mask),
    )


# Prompts of 1-5 tokens; those of 1-3 are shorter than the deepest shift, 4, so some heads fall before a row's first
# token.
NUM_DEPTHS = 3
MIXED = ([1, 3, 2, 5], [4, 2, 5, 1], [[1, 1, 0, 1], [0, 1], [1, 1, 1, 1, 1], [1]])  # prompts, responses, loss masks


def _mixed_rows() -> Rows:
    """``MIXED`` laid out as a batch holds it: prompts left-padded to 5 tokens, responses right-padded to 5."""
    prompts, responses, loss_masks = MIXED
    attention = torch.zeros(len(prompts), 10, dtype=torch.long)
    loss = torch.zeros(len(prompts), 5)
    for row, (p, r, mask) in enumerate(zip(prompts, responses, loss_masks)):
        attention[row, 5 - p : 5 + r] = 1
        loss[row, : len(mask)] = torch.tensor(mask, dtype=torch.float32)
    return Rows(attention, 5, loss)


def _mixed_segments():
    """``_mixed_rows`` as ``(row, first column, real tokens, generated columns)``, one segment per row."""
    return [
        (row, 5 - p, p + r, {5 + j for j, m in enumerate(mask) if m}) for row, (p, r, mask) in enumerate(zip(*MIXED))
    ]


def _sub_sequence_rows():
    """Controller-packed rows: each row's sub-sequences at offsets 0, 4, ..., ``num_actions = seq - 1`` and loss-mask
    column ``p`` marking token ``p + 1``. Row 0's second sub-sequence has a 1-token prompt, so at shift 2 and 3 the
    first one's last tokens would reach its generated tokens across the boundary (they touch). Returns the rows and
    their segments, as ``_mixed_segments``."""
    # Per row, (prompt length, response loss mask) of each sub-sequence; each 4 tokens or fewer, so every
    # sub-sequence alignment up to 4 (CP=2's) lays them out the same.
    examples = [[(1, [1, 1, 0]), (1, [1, 1, 1])], [(3, [0, 1, 1, 1])], [(2, [1])]]
    sub_seq_lengths = [[p + len(mask) for p, mask in row] for row in examples]
    offsets = [[4 * i for i in range(len(lengths))] for lengths in sub_seq_lengths]
    seq = max(o[-1] + lengths[-1] for o, lengths in zip(offsets, sub_seq_lengths))
    attention = torch.zeros(len(examples), seq, dtype=torch.long)
    loss = torch.zeros(len(examples), seq - 1)
    segments = []
    for row, (subs, row_offsets) in enumerate(zip(examples, offsets)):
        for (p, mask), start in zip(subs, row_offsets):
            attention[row, start : start + p + len(mask)] = 1
            generated = {start + p + j for j, m in enumerate(mask) if m}
            for col in generated:
                loss[row, col - 1] = 1.0
            segments.append((row, start, p + len(mask), generated))
    return Rows(attention, seq - 1, loss, sub_seq_lengths), segments


def _naive_heads(segments, depth: int, generations_only: bool) -> list:
    """The ``(row, column)`` head positions the one rule trains at ``depth``, enumerated per segment."""
    shift = depth + 2
    return sorted(
        (row, t)
        for row, start, length, generated in segments
        for t in range(start, start + length - shift)
        if not generations_only or t + shift in generated
    )


def _layouts(sub_sequences: bool, cp_size: int = 1):
    """The rows, their segments and each CP rank's packed layout of them."""
    rows, segments = _sub_sequence_rows() if sub_sequences else (_mixed_rows(), _mixed_segments())
    layouts = [
        TokenLayout.build(
            rows.attention_mask,
            packed=True,
            tp_size=1,
            cp_size=cp_size,
            cp_rank=r,
            sub_seq_lengths=rows.sub_seq_lengths,
        )
        for r in range(cp_size)
    ]
    return rows, segments, layouts


def _packed_distribution_mask(rows: Rows, layout, depth: int, generations_only: bool) -> torch.Tensor:
    """The packed distribution loss's mask on ``layout``'s CP rank, as the policy builds it: the packed generated
    tokens ``build_rank_microbatch`` places, and the segment lengths ``loss_func`` takes."""
    generated = layout.full().place(
        generated_token_mask(rows.loss_mask, rows.num_actions, rows.attention_mask.shape[1]), False
    )
    return distribution_valid_mask(
        segment_real_lengths(rows.attention_mask, rows.sub_seq_lengths),
        depth,
        layout.cu_seqlens_padded,
        layout.cp_size,
        layout.cp_rank,
        generated if generations_only else None,
    ).squeeze(0)


@pytest.fixture
def single_dp_rank(monkeypatch):
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda with_context_parallel: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, group: t)


@pytest.mark.parametrize("generations_only", [True, False])
@pytest.mark.parametrize("sub_sequences", [False, True])
@pytest.mark.parametrize("depth", range(NUM_DEPTHS))
def test_draft_mask_trains_the_rules_positions(depth, sub_sequences, generations_only):
    """Position ``t`` trains at ``depth`` iff it and its target ``t + depth + 2`` are real tokens of one row or
    sub-sequence and, on generations only, the target is a generated token: never across a sub-sequence boundary,
    even where two sub-sequences touch, and never before a row's first token."""
    rows, segments = _sub_sequence_rows() if sub_sequences else (_mixed_rows(), _mixed_segments())
    mask = mtp_draft_mask(depth, *rows, generations_only=generations_only)
    assert mask.nonzero().tolist() == [list(head) for head in _naive_heads(segments, depth, generations_only)]


@pytest.mark.megatron
@pytest.mark.skipif(not _has_megatron, reason="megatron-core not installed")
@pytest.mark.parametrize("loss_type", list(MTPLossType))
@pytest.mark.parametrize("generations_only", [True, False])
@pytest.mark.parametrize(
    "sub_sequences,packed,cp_size",
    [(False, False, 1), (False, True, 1), (False, True, 2), (True, True, 1), (True, True, 2)],
)
def test_draft_token_counts_are_the_positions_each_loss_scores(
    single_dp_rank, loss_type, generations_only, sub_sequences, packed, cp_size
):
    """The draft loss is a mini-batch token mean: for either loss, on generations only or on every token, the
    positions it scores (over the CP ranks) are its count. The hard-label loss scores them in the canonical layout,
    the distribution loss in its outputs' (packed and CP-split, or not)."""
    rows, segments, layouts = _layouts(sub_sequences, cp_size)
    counts = mtp_draft_token_counts([_host(rows)], NUM_DEPTHS, generations_only=generations_only)
    seq = rows.attention_mask.shape[1]
    for depth in range(NUM_DEPTHS):
        heads = mtp_draft_mask(depth, *rows, generations_only=generations_only)
        if loss_type == MTPLossType.HARD_LABEL:
            scored = int(mtp_target_aligned(torch.zeros(heads.shape[0], seq - 1), depth + 2, heads)[1].sum())
        elif not packed:
            scored = int(heads.sum())
        else:
            scored = sum(
                int(_packed_distribution_mask(rows, layout, depth, generations_only).sum()) for layout in layouts
            )
        assert scored == counts[depth] == len(_naive_heads(segments, depth, generations_only)), (depth, scored, counts)
    if not generations_only:  # the prompt's positions
        generated = mtp_draft_token_counts([_host(rows)], NUM_DEPTHS)
        assert (counts >= generated).all() and counts[0] > generated[0], (counts, generated)


@pytest.mark.megatron
@pytest.mark.skipif(not _has_megatron, reason="megatron-core not installed")
@pytest.mark.parametrize("generations_only", [True, False])
@pytest.mark.parametrize("sub_sequences", [False, True])
@pytest.mark.parametrize("cp_size", [1, 2])
@pytest.mark.parametrize("depth", range(NUM_DEPTHS))
def test_packed_distribution_mask_is_the_hard_label_positions(depth, cp_size, sub_sequences, generations_only):
    """Packed and split over CP, the distribution loss scores exactly the head positions the hard-label loss's
    unpacked log-probs come from, once each, and each one's target ``depth + 2`` tokens on in its packed segment
    is the hard-label target: on generations only, and on every token."""
    rows, segments, layouts = _layouts(sub_sequences, cp_size)
    seq = rows.attention_mask.shape[1]
    canonical_ids = torch.arange(rows.attention_mask.shape[0]).unsqueeze(1) * 1000 + torch.arange(seq)
    ids = layouts[0].full().place(canonical_ids, -1).squeeze(0)
    scored = []
    for layout in layouts:
        mask = _packed_distribution_mask(rows, layout, depth, generations_only)
        scored += model_utils.packed_cp_local_values(ids, layout.cu_seqlens_padded, cp_size, layout.cp_rank)[
            mask
        ].tolist()
    assert sorted(scored) == [row * 1000 + col for row, col in _naive_heads(segments, depth, generations_only)]
    full = _packed_distribution_mask(rows, layouts[0].full(), depth, generations_only).nonzero().squeeze(1)
    assert torch.equal(ids[full + depth + 2], ids[full] + depth + 2)


@pytest.mark.megatron
@pytest.mark.skipif(not _has_megatron, reason="megatron-core not installed")
@pytest.mark.parametrize("generations_only", [True, False])
@pytest.mark.parametrize("layout_name", ["unpacked", "packed", "packed_sub_sequences"])
def test_hard_label_loss_scores_each_trained_position_against_its_real_target(
    monkeypatch, layout_name, generations_only
):
    """Through the policy's real log-prob path, unpacked and packed (also with sub-sequences), each depth's hard-label
    loss is the mean of ``-log q(target)`` over exactly the naive rule's ``(head, target)`` pairs: on every token the
    prompt's real targets too, never one across a row's or sub-sequence's end."""
    from skyrl.backends.skyrl_train.mtp import draft_loss

    sub_sequences = layout_name == "packed_sub_sequences"
    rows, segments = _sub_sequence_rows() if sub_sequences else (_mixed_rows(), _mixed_segments())
    batch, seq = rows.attention_mask.shape
    # Token ids, and the head states, name their canonical position.
    canonical = (torch.arange(batch).unsqueeze(1) * 1000 + torch.arange(seq) + 1).to(torch.float64)
    sequences = canonical.long()
    if layout_name == "unpacked":
        hidden, cu_seqlens_padded, packed_sequences = canonical.unsqueeze(-1), None, None
    else:
        layout = TokenLayout.build(rows.attention_mask, packed=True, tp_size=1, sub_seq_lengths=rows.sub_seq_lengths)
        hidden = layout.place(canonical.unsqueeze(-1), 0)
        cu_seqlens_padded = layout.cu_seqlens_padded
        packed_sequences = layout.full().place(sequences, 0)

    def fused_apply(backend, hidden, weight, rolled_targets, *args, **kwargs):
        # Each position's "log-prob" encodes (head, target): head * 1e4 + target.
        return hidden[..., 0] * 1e4 + rolled_targets.to(torch.float64)

    scored = []
    orig_align = draft_loss.mtp_target_aligned

    def align_spy(*args, **kwargs):
        lp, valid = orig_align(*args, **kwargs)
        scored.append(lp[valid.bool()].tolist())
        return lp, valid

    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(model_utils.torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(model_utils, "_fused_lm_head_logprob_apply", fused_apply)
    monkeypatch.setattr(draft_loss, "mtp_target_aligned", align_spy)
    counts = torch.tensor([float(len(_naive_heads(segments, d, generations_only))) for d in range(NUM_DEPTHS)])
    loss = draft_loss.mtp_hard_label_draft_loss(
        [hidden] * NUM_DEPTHS,
        fused=True,
        lm_head_weight=torch.zeros((16, 1), dtype=torch.float64),
        sequences=None if cu_seqlens_padded is not None else sequences,
        seq_len=seq,
        attention_mask=rows.attention_mask.to(torch.bool),
        sub_seq_lengths=rows.sub_seq_lengths,
        num_actions=rows.num_actions,
        loss_mask=rows.loss_mask,
        cu_seqlens_padded=cu_seqlens_padded,
        packed_sequences=packed_sequences,
        tp_grp=object(),
        tp_rank=0,
        chunk_size=None,
        fused_backend=FusedLmHeadBackend.TRITON,
        token_counts=counts,
        generations_only=generations_only,
    )
    expected = []
    for depth in range(NUM_DEPTHS):
        heads = _naive_heads(segments, depth, generations_only)
        pairs = [(row * 1000 + t + 1) * 1e4 + row * 1000 + t + depth + 2 + 1 for row, t in heads]
        assert sorted(scored[depth]) == sorted(pairs), depth
        expected.append(-sum(pairs) / max(len(pairs), 1))
    torch.testing.assert_close(loss, torch.tensor(expected, dtype=torch.float64).mean())
