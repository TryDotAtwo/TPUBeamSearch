"""Shape and storage contract for a banked lookup and a separate Q head.

Counts describe source arrays and Pallas BlockSpecs. XLA temporaries, VMEM
double buffering and simultaneous register liveness require target evidence.
"""
from dataclasses import dataclass


def _tiles(length, tile):
    return (length + tile - 1) // tile


@dataclass(frozen=True)
class SplitQLayout:
    state_len: int
    embed_dim: int
    hidden: int
    actions: int
    element_bytes: int
    lookup_bm: int
    head_bm: int
    head_bk: int
    head_bn: int

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in vars(self).values()):
            raise ValueError("positive integral scorer dimensions required")

    def interface_bytes(self, rows):
        # The caller keeps labels until S2. Hidden states cannot alias
        # the non-donating readout, whose output is also needed by S2.
        return rows * (self.state_len + (self.hidden + self.actions) * self.element_bytes)

    def report(self, plan):
        w = plan.rings_per_consume
        rows = plan.parents_per_slot * w
        rings = _tiles(plan.beam_width, plan.rank_count * plan.parents_per_slot)
        windows = _tiles(rings, w)
        m = _tiles(rows, self.lookup_bm)
        bm, bk, bn = self.head_bm, self.head_bk, self.head_bn
        # Lookup reads signed int32 position indices and two FP32 banks.
        line = 128
        lookup_bytes = self.lookup_bm * line * (4 + self.element_bytes) + 2 * line * line * 4
        head_bytes = (bm * bk + bk * bn + bn + bm * bn) * self.element_bytes + bm * bn * 4
        return dict(
            window_rows=rows, windows=windows, full_input_rows=rows * windows,
            lookup_padded_rows=m * self.lookup_bm * windows,
            lookup_tiles=windows * m * _tiles(self.state_len * self.embed_dim, line),
            readout_padded_rows=_tiles(rows, bm) * bm * windows,
            readout_tiles=windows * _tiles(rows, bm) * _tiles(self.hidden, bk) * _tiles(self.actions, bn),
            interface_bytes_per_window=self.interface_bytes(rows),
            lookup_block_operand_output_bytes=lookup_bytes,
            readout_block_operand_output_scratch_bytes=head_bytes,
        )
