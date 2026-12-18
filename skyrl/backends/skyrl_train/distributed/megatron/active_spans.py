from dataclasses import dataclass

import torch

from skyrl.backends.skyrl_train.distributed.megatron.token_metadata import TokenLayout

ActiveSpans = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ActiveSpanMetadata:
    active_mask: torch.Tensor
    active_spans: ActiveSpans


# H100 measurements favored coalescing exact runs across short inactive gaps.
# Keep this an internal policy until broader model/GPU coverage justifies changing it.
BLOCK_SPARSE_DHIDDEN_MAX_INACTIVE_GAP = 128


def _require_cpu(name: str, tensor: torch.Tensor) -> None:
    if tensor.device.type != "cpu":
        raise ValueError(f"{name} must remain on CPU while building active spans")


def _coalesced_active_spans(active_mask: torch.Tensor) -> ActiveSpans:
    """Return ordered spans while retaining gaps of at most 128 inactive rows."""
    _require_cpu("active_mask", active_mask)
    # Keep all row-scale work in tensor operations. Only the O(number of
    # coalesced spans) boundaries cross into Python for Triton's launch list.
    active_indices = torch.nonzero(active_mask.reshape(-1), as_tuple=False).reshape(-1)
    if active_indices.numel() == 0:
        return ()

    breaks = torch.nonzero(
        active_indices[1:] - active_indices[:-1] > BLOCK_SPARSE_DHIDDEN_MAX_INACTIVE_GAP + 1,
        as_tuple=False,
    ).reshape(-1)
    starts = torch.cat((active_indices[:1], active_indices[breaks + 1])).tolist()
    ends = torch.cat((active_indices[breaks] + 1, active_indices[-1:] + 1)).tolist()
    return tuple(zip(starts, ends))


def _build_active_span_metadata(
    active_mask: torch.Tensor, local_active_mask: torch.Tensor, *, cp_size: int = 1
) -> ActiveSpanMetadata:
    """Pair the forward mask with spans proven to cover its CP-local rows."""
    _require_cpu("active_mask", active_mask)
    _require_cpu("local_active_mask", local_active_mask)
    local_active_mask = local_active_mask.reshape(-1)
    active_spans = _coalesced_active_spans(local_active_mask)
    covered = torch.zeros_like(local_active_mask)
    # Response masks are blocky, so this loop is over a few coalesced spans;
    # expanding it into per-row Python work would dominate metadata setup.
    for start, end in active_spans:
        covered[start:end] = True
    if torch.any(local_active_mask & ~covered):
        raise AssertionError("active spans do not cover every active forward row")
    # The spans are derived from ``local_active_mask``, so the coverage check above only
    # validates the coalescing. The backward silently zeroes any active row no span
    # reaches, so also tie the span source back to the forward mask the kernel masks
    # with: CP shards rows across ranks, and at cp_size == 1 nothing is dropped.
    local_active = int(local_active_mask.sum())
    forward_active = int(active_mask.sum())
    if local_active > forward_active or (cp_size == 1 and local_active != forward_active):
        raise AssertionError(
            f"span source mask has {local_active} active rows but the forward mask has "
            f"{forward_active} at cp_size={cp_size}"
        )
    return ActiveSpanMetadata(active_mask=active_mask, active_spans=active_spans)


def build_row_active_metadata(row_mask: torch.Tensor) -> ActiveSpanMetadata:
    """The block-sparse LM head's metadata for a mask already in its rows' layout (``[batch, seq]``, read
    row-major), like the MTP draft loss's per-depth masks, which are built on the device in the loss: their nonzero
    rows, and the same coalesced spans the policy's host-side masks get, from one device-to-host copy."""
    active_mask = (row_mask > 0).contiguous()
    host_mask = active_mask.cpu()
    return ActiveSpanMetadata(
        active_mask=active_mask, active_spans=_build_active_span_metadata(host_mask, host_mask).active_spans
    )


def build_active_mask(loss_mask: torch.Tensor, num_actions: int, sequence_length: int) -> torch.Tensor:
    """Expand an action loss mask into prediction-row coordinates."""
    if loss_mask.dim() != 2 or loss_mask.shape[1] != num_actions:
        raise ValueError(f"Expected loss_mask shape [batch, {num_actions}], got {tuple(loss_mask.shape)}")
    if num_actions > sequence_length - 1:
        raise ValueError(f"num_actions={num_actions} exceeds the {sequence_length - 1} prediction rows")

    active_mask = torch.zeros((loss_mask.shape[0], sequence_length - 1), dtype=torch.bool, device=loss_mask.device)
    if num_actions > 0:
        active_mask[:, -num_actions:] = loss_mask > 0
    return active_mask


def build_unpacked_active_metadata(
    loss_mask: torch.Tensor,
    num_actions: int,
    sequence_length: int,
) -> ActiveSpanMetadata:
    """Build one action-loss mask and its de-padded ``[batch, sequence]`` spans."""
    _require_cpu("loss_mask", loss_mask)
    prediction_mask = build_active_mask(loss_mask, num_actions, sequence_length)
    # The rolled target's final row never predicts a token.
    local_active_mask = torch.nn.functional.pad(prediction_mask, (0, 1), value=False)
    return _build_active_span_metadata(prediction_mask, local_active_mask)


def build_packed_active_metadata(
    loss_mask: torch.Tensor,
    num_actions: int,
    layout: TokenLayout,
) -> ActiveSpanMetadata:
    """Build this CP rank's packed action-loss mask and its exact spans."""
    _require_cpu("loss_mask", loss_mask)
    batch, sequence_length = layout.batch_shape
    if loss_mask.shape[0] != batch:
        raise ValueError(f"loss_mask has {loss_mask.shape[0]} rows for a batch of {batch}")
    # Position t predicts token t + 1, so a segment's last token predicts nothing.
    prediction_mask = torch.nn.functional.pad(
        build_active_mask(loss_mask, num_actions, sequence_length), (0, 1), value=False
    )
    full = layout.full()
    forward_mask = full.place(prediction_mask, False) & full.next_token_mask()
    local_mask = layout.place(prediction_mask, False) & layout.next_token_mask()
    metadata = _build_active_span_metadata(forward_mask, local_mask, cp_size=layout.cp_size)
    return ActiveSpanMetadata(active_mask=local_mask, active_spans=metadata.active_spans)
