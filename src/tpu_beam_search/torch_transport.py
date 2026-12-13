"""Rank-local collectives for native TorchTPU and the CPU parity runner."""

import torch
import torch.distributed as dist


def pack_by_destination(
    rows: torch.Tensor,
    live: torch.Tensor,
    dest: torch.Tensor,
    *,
    world_size: int,
    send_pitch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack live rows by destination, preserving input order within a peer.

    Counts retain the actual size even if it exceeds the static pitch so
    the common exchange can reject instead of dropping live records.
    """
    if rows.ndim != 2 or live.shape != rows.shape[:1] or dest.shape != rows.shape[:1]:
        raise ValueError("pack expects rows [N,F] and matching live and destination vectors")
    if live.dtype != torch.bool or dest.dtype not in (torch.int32, torch.int64):
        raise ValueError("live must be bool and destinations int32 or int64")
    if not 0 < world_size <= 0x7FFFFFFF or not 0 <= send_pitch <= 0x7FFFFFFF:
        raise ValueError("pack needs positive world_size and nonnegative signed 32-bit pitch")
    size, fields = rows.shape
    if size > 0x7FFFFFFF - send_pitch:
        raise ValueError("pack row indices must fit signed 32-bit offsets")

    peer = torch.arange(world_size, dtype=torch.int32, device=rows.device)
    if size == 0:
        return rows.new_zeros((world_size, send_pitch, fields)), torch.zeros_like(peer)

    in_range = (dest >= 0) & (dest < world_size)
    valid_peer = torch.where(live & in_range, dest, world_size)
    counts = (valid_peer[:, None] == peer[None, :]).sum(dim=0, dtype=torch.int32)
    starts = counts.cumsum(dim=0, dtype=torch.int32) - counts
    slot = torch.arange(send_pitch, dtype=torch.int32, device=rows.device)
    order = torch.argsort(valid_peer, stable=True)
    slot_index = (starts[:, None] + slot[None, :]).reshape(-1).clamp(max=size - 1)
    indices = order.index_select(0, slot_index)
    packed = rows.index_select(0, indices).reshape(world_size, send_pitch, fields)
    packed = torch.where((slot[None, :] < counts[:, None])[:, :, None], packed, 0)
    # Counts below zero are invalid by the transport ABI. A malformed
    # destination on an inactive lane is irrelevant.
    counts = torch.where((live & ~in_range).any(), -1, counts)
    return packed, counts


class TorchCollectives:
    """Fixed-capacity exchanges with device-side counts and admission.

    The caller owns process-group initialization. All ranks use the same
    shapes and sequence of calls. Padding rows do not belong to an exchange.
    """

    def __init__(self, rank: int, world_size: int, device: torch.device):
        if not 0 <= rank < world_size:
            raise ValueError("rank must be within world_size")
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(device)
        if world_size > 1 and (
            not dist.is_initialized()
            or dist.get_rank() != rank
            or dist.get_world_size() != world_size
        ):
            raise ValueError("collectives require the matching default process group")

        # A tensor input keeps a compiled collective graph identical on
        # every rank. Capturing a distinct Python rank would specialize it.
        self._rank_index = torch.tensor([rank], dtype=torch.int32, device=self.device)
        self._rank_range = torch.arange(world_size, dtype=torch.int32, device=self.device)
        self._tpu = self.device.type == "tpu"
        self._group_name = dist.group.WORLD.group_name if self._tpu and world_size > 1 else ""

    def all_reduce_max(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        result = tensor.clone()
        dist.all_reduce(result, op=dist.ReduceOp.MAX)
        return result

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        result = tensor.clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
        return result

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather a small control or histogram with a leading source axis."""
        if self.world_size == 1:
            return tensor.unsqueeze(0)
        value = tensor.reshape(-1).contiguous()
        result = value.new_empty((self.world_size * value.numel(),))
        dist.all_gather_into_tensor(result, value)
        return result.reshape(self.world_size, *tensor.shape)

    def exchange(
        self, packed: torch.Tensor, send_counts: torch.Tensor, receive_capacity: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exchange counted `[destination, pitch, field]` prefixes.

        The result is compacted in ascending source-rank order, including
        self, with a zero tail. `send_counts` is an integer tensor with one
        count per destination. Invalid counts or insufficient receive space
        on any rank result in a common error and empty output on all ranks.
        """
        if packed.ndim != 3 or packed.shape[0] != self.world_size:
            raise ValueError("packed must have shape [world_size, pitch, fields]")
        if send_counts.shape != (self.world_size,) or send_counts.dtype not in (
            torch.int32, torch.int64
        ):
            raise ValueError("send_counts must be int32 or int64 [world_size]")
        _, pitch, fields = packed.shape
        if not 0 <= receive_capacity <= 0x7FFFFFFF or self.world_size * pitch > 0x7FFFFFFF:
            raise ValueError("exchange row capacities must fit signed 32-bit offsets")

        # Metadata is tiny. Gathering the complete matrix makes both the
        # capacity decision and the remote offsets identical on all ranks.
        matrix = self.all_gather(send_counts)
        bounded = matrix.clamp(0, pitch).to(torch.int32)
        invalid = (matrix != bounded).any()
        # The static world_size * pitch bound also bounds this exact sum.
        overflow = (bounded.sum(dim=0, dtype=torch.int32) > receive_capacity).any()
        error = invalid | overflow
        counts = torch.where(error, 0, bounded)
        source_counts = counts.index_select(1, self._rank_index).squeeze(1)
        empty = packed.new_zeros((receive_capacity, fields))
        if receive_capacity == 0 or pitch == 0:
            return empty, source_counts, error

        if self._tpu and self.world_size > 1:
            # The output offsets are destination-relative, indexed by
            # destination here. A receiver sees its slices in source order.
            starts = counts.cumsum(dim=0, dtype=torch.int32) - counts
            destination_offsets = starts.index_select(0, self._rank_index).squeeze(0)
            send_sizes = counts.index_select(0, self._rank_index).squeeze(0)
            rows = torch.tpu.ops.ragged_all_to_all(
                packed.flatten(0, 1),
                empty,
                self._rank_range * pitch,
                send_sizes,
                destination_offsets,
                source_counts.contiguous(),
                self._group_name,
            )
            return rows, source_counts, error

        if self.world_size == 1:
            received = packed
        else:
            # Gloo is the local parity path. It uses fixed-size payloads
            # because its variable split-size interface takes Python lists.
            outgoing = packed.reshape(self.world_size * pitch, fields).contiguous()
            received = torch.empty_like(outgoing)
            dist.all_to_all_single(received, outgoing)
            received = received.reshape_as(packed)

        row = torch.arange(receive_capacity, dtype=torch.int32, device=packed.device)
        ends = source_counts.cumsum(dim=0, dtype=torch.int32)
        source = (row[:, None] >= ends[None, :]).sum(dim=1, dtype=torch.int32)
        source = source.clamp(max=self.world_size - 1)
        start = (ends - source_counts).index_select(0, source)
        offset = (row - start).clamp(min=0, max=pitch - 1)
        values = received.flatten(0, 1).index_select(0, source * pitch + offset)
        rows = torch.where((row < ends[-1])[:, None], values, empty)
        return rows, source_counts, error
