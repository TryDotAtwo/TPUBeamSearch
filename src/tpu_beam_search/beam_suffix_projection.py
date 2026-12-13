"""Pallas preparation of K2 composed source-index permutations."""
from .beam_suffix_projection_tiled import pallas_tiled_suffix_projection


def pallas_suffix_projection(generators,words,*,count,interpret=False):
    """Return int32 [state_width,suffix_capacity], valid suffixes in columns.

    Input must be a validated K2 table (length<=3, move IDs in range) and valid
    source-index generators. This composes only the suffix; Stream2 applies
    the immediate move afterwards. Padding columns are zero, not valid entries.
    """
    return pallas_tiled_suffix_projection(generators, words, count=count, interpret=interpret)
