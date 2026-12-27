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

    def output_positions(self, rows):
        """Scalar positions at the three visible scorer boundaries.

        Kernel outputs are tile padded before slicing. The hidden matrix
        handed from the prefix to the readout has the unpadded row count.
        This is neither executable occupancy nor elapsed time.
        """
        n = self.state_len * self.embed_dim
        lookup = _tiles(rows, self.lookup_bm) * self.lookup_bm * _tiles(n, 128) * 128
        head = (_tiles(rows, self.head_bm) * self.head_bm
                * _tiles(self.actions, self.head_bn) * self.head_bn)
        return lookup + rows * self.hidden + head

    def interface_bytes(self, rows, *, retained_width=None):
        # The window owner keeps the full gather for S2. A narrower slice
        # passed to the two-dispatch scorer lives across its readout too.
        retained = self.state_len if retained_width is None else retained_width
        if retained < self.state_len:
            raise ValueError("retained labels shorter than the logical input")
        labels = retained + (self.state_len if retained > self.state_len else 0)
        return rows * (labels + (self.hidden + self.actions) * self.element_bytes)

    def report(self, plan, *, rings=None, retained_width=None):
        """Default to the nominal full beam. A bounded search may need fewer rings."""
        w = plan.rings_per_consume
        rows = plan.parents_per_slot * w
        if rings is None:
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
            output_positions=windows * self.output_positions(rows),
            lookup_padded_rows=m * self.lookup_bm * windows,
            lookup_tiles=windows * m * _tiles(self.state_len * self.embed_dim, line),
            readout_padded_rows=_tiles(rows, bm) * bm * windows,
            readout_tiles=windows * _tiles(rows, bm) * _tiles(self.hidden, bk) * _tiles(self.actions, bn),
            interface_bytes_per_window=self.interface_bytes(rows, retained_width=retained_width),
            lookup_block_operand_output_bytes=lookup_bytes,
            readout_block_operand_output_scratch_bytes=head_bytes,
        )
