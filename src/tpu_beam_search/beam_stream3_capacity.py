"""One checked geometry for padded S3 inputs and resident A/B banks."""
from dataclasses import dataclass
import os


# The S3 directory has one count tile with a total followed by shard counts.
MAX_LOGICAL_SHARDS = 127
MAX_CANDIDATE_CAPACITY = 16384
SIGNED_HISTOGRAM_LIMIT = (1 << 31) - 1
# An exact union contains both sibling banks. Its signed prefixes and discarded
# scatter ordinals admit the largest power of two below half the signed limit.
# This arithmetic limit does not assert that a bank fits accelerator memory.
MAX_BANK_CAPACITY = 1 << ((SIGNED_HISTOGRAM_LIMIT // 2).bit_length() - 1)


# (sibling, start, stop, source offset) in the existing scalar-prefetch
# allocation. This is the collector's ABI, not a throughput crossover.
EXTENT_WORDS = 4
PREFETCH_BYTES = 8 * 1024


def uses_extent_table(shards, sources):
    return shards * sources * EXTENT_WORDS * 4 <= PREFETCH_BYTES


def uses_shard_directory(shards, sources):
    # Each source sends one count tile per destination. Only its own
    # shard counts follow the total. The owner field is one byte.
    # The receiver's optional scalar extent table is a separate choice.
    return 1 < sources <= (1 << 8) and 1 <= shards <= MAX_LOGICAL_SHARDS


@dataclass(frozen=True)
class CollectorCachePlan:
    """Explicit storage for one S3 scatter instance on one TensorCore.

    These are lower bounds from the declared tiles and scalar arrays. They
    exclude compiler padding, spills, pipeline copies and semaphore storage.
    The caller must still compile for the target to establish actual fit.
    """
    coalesced: bool
    cache_slots: int
    bank_tiles: int
    vmem_bytes: int
    smem_bytes: int

    def fits(self, tensorcore_info):
        """Reject only a known capacity violation."""
        vmem, smem = _collector_limits(tensorcore_info)
        return ((vmem is None or self.vmem_bytes <= vmem) and
                (smem is None or self.smem_bytes <= smem))


def _collector_limits(tensorcore_info):
    core = (tensorcore_info or {}).get("per_tensorcore") or {}
    return core.get("vmem_capacity_bytes"), core.get("smem_capacity_bytes")


def plan_collector_cache(shards, sources, tensorcore_info=None):
    """Choose the multi-source scatter layout without changing the wire.

    Source offsets advance monotonically across shards. One slot per
    source therefore retains its last partial tile across shard boundaries.
    Within one shard each source is a single contiguous interval, so a
    shared slot suffices. Prioritize eliminating repeated source reads,
    then let a second bank tile overlap consecutive writes if it fits.
    """
    if shards < 1 or sources < 1:
        raise ValueError("positive collector dimensions required")
    if sources == 1:
        # The local-only path never constructs this multi-source scatter.
        return CollectorCachePlan(False, 0, 0, 0, 0)
    word = 4  # uint32 records and extents, int32 cache tags
    tile = 8 * 128 * word
    extents = shards * sources * EXTENT_WORDS * word
    vmem, smem = _collector_limits(tensorcore_info)
    if not uses_extent_table(shards, sources) or (smem is not None and smem < extents + word):
        # One source and one bank tile, plus the [1,4,128] control block
        # and the 128-aligned offset vector in pallas_apply_collector_partition.
        controls = (4 + (shards + 127) // 128) * 128 * word
        return CollectorCachePlan(False, 1, 1, 2 * tile + controls, 0)

    slots = banks = 1
    if vmem is not None and smem is not None:
        if shards > 1 and extents + sources * word <= smem and (sources + 1) * tile <= vmem:
            slots = sources
        if (slots + 2) * tile <= vmem:
            banks = 2
    return CollectorCachePlan(True, slots, banks, (slots + banks) * tile, extents + slots * word)


def native_directory_pack(implicit, interpret, ranks, capacity):
    # The gap sort and packed (owner, ordinal) each reserve a u32 sentinel.
    return (implicit and not interpret and ranks > 1
            and ranks * (capacity + 128) <= 0xffffffff
            and (ranks << (capacity - 1).bit_length()) <= 0xffffffff)


def directory_projection(bins, pitch, capacity, buckets, *, native, hash_prefix_min_width=None):
    """Return (words, prefix bits) for the checked first pass, or no projection."""
    if not native or bins is None:
        return None
    if (buckets <= 1 << 7 and 0 < pitch <= capacity <= 1 << 14
            and os.environ.get("TPUBS_EXPERIMENTAL_S3_RANK11") == "1"):
        return 2, 32
    if (hash_prefix_min_width is not None or not 0 < bins <= 0xffffffff
            or not 0 < pitch <= capacity <= MAX_CANDIDATE_CAPACITY):
        return None
    route_bits = (buckets - 1).bit_length()
    # Leave a code for padding and keep at least one hash word.
    spill = max(0, int(bins).bit_length() + (capacity - 1).bit_length() - 32)
    if 0 < route_bits < 32 and route_bits + spill <= 32:
        return 3, 64 - route_bits - spill
    return None


def fits_score_ordinal(bins, pitch, capacity):
    # All-ones is reserved for padding, including the maximum legal ordinal.
    return 0 < bins and 0 < pitch <= capacity and bins * pitch <= 0xffffffff


@dataclass(frozen=True)
class Stream3CapacityPlan:
    rank_count: int
    candidate_capacity: int
    max_live_candidates: int
    receive_capacity: int
    bank_capacity: int | None
    resident_reserve: int
    shard_count: int

    @property
    def required_capacity(self) -> int:
        """Worst-case local live records plus the aggregate peer receive cap."""
        return self.max_live_candidates + self.receive_capacity

    @property
    def free_after_reservation(self) -> int | None:
        if self.bank_capacity is None:
            return None
        return self.bank_capacity - self.required_capacity

    @property
    def free_after_resident_reserve(self) -> int | None:
        free = self.free_after_reservation
        return None if free is None else free - self.resident_reserve

    def validate_bank(self, actual_capacity: int, *, shard_count: int | None = None) -> None:
        if (type(actual_capacity) is not int or actual_capacity < 128
                or actual_capacity > MAX_BANK_CAPACITY or actual_capacity & (actual_capacity - 1)):
            raise ValueError(f"A/B bank capacity must be a power of two in [128,{MAX_BANK_CAPACITY}]")
        shards = self.shard_count if shard_count is None else shard_count
        if type(shards) is not int or not 1 <= shards <= MAX_LOGICAL_SHARDS:
            raise ValueError(f"shard_count must be in [1,{MAX_LOGICAL_SHARDS}]")
        # Exact distributed thresholding sums both siblings using a signed prefix.
        if self.rank_count * shards * 2 * actual_capacity > SIGNED_HISTOGRAM_LIMIT:
            raise ValueError("A/B bank geometry exceeds the signed32 exact histogram bound")
        if self.bank_capacity is not None and actual_capacity != self.bank_capacity:
            raise ValueError(
                f"A/B bank capacity differs from the session plan: "
                f"{actual_capacity} != {self.bank_capacity}"
            )
        if self.required_capacity + self.resident_reserve > actual_capacity:
            raise ValueError(
                "Stream3 reservation leaves less than the configured resident reserve: "
                f"required={self.required_capacity}, "
                f"resident reserve={self.resident_reserve}, bank={actual_capacity}"
            )


def make_stream3_capacity_plan(*, rank_count, candidate_capacity,
                               max_live_candidates=None, receive_capacity=None,
                               bank_capacity=None, resident_reserve=0, shard_count=64):
    """Validate S3 source padding, true live bound, receive bound and A/B headroom.

    The receive capacity is aggregate across remote ranks. When a live bound is
    provided, its default is the full ``(rank_count - 1)`` peer envelope. Calls
    without a live bound reserve up to two padded remote segments.
    """
    if type(rank_count) is not int or not 1 <= rank_count <= 128:
        raise ValueError("rank_count must be in [1,128]")
    if type(shard_count) is not int or not 1 <= shard_count <= MAX_LOGICAL_SHARDS:
        raise ValueError(f"shard_count must be in [1,{MAX_LOGICAL_SHARDS}]")
    if (type(candidate_capacity) is not int or not 128 <= candidate_capacity <= MAX_CANDIDATE_CAPACITY
            or candidate_capacity & (candidate_capacity - 1)):
        raise ValueError("candidate_capacity must be a power of two in [128,16384]")
    live_was_supplied = max_live_candidates is not None
    if max_live_candidates is None:
        max_live_candidates = candidate_capacity
    if (type(max_live_candidates) is not int
            or not 0 <= max_live_candidates <= candidate_capacity):
        raise ValueError("max_live_candidates must fit candidate_capacity")
    if receive_capacity is None:
        receive_capacity = (
            (rank_count - 1) * max_live_candidates if live_was_supplied
            else min(2, rank_count - 1) * candidate_capacity
        )
    max_receive = (rank_count - 1) * candidate_capacity
    if (type(receive_capacity) is not int
            or not 0 <= receive_capacity <= 0xFFFFFFFF):
        raise ValueError("receive_capacity must fit uint32")
    # A one-rank interpreted harness can feed synthetic peer segments directly
    # to the collector to exercise local-plus-incoming reservation geometry.
    # Physical multi-rank sessions still have a strict peer envelope; the
    # sharded factory derives it from the actual rank count and this plan
    # rejects any explicit bound above that envelope.
    if rank_count > 1 and receive_capacity > max_receive:
        raise ValueError("receive_capacity must fit the aggregate padded peer envelope")
    if type(resident_reserve) is not int or not 0 <= resident_reserve <= 0xFFFFFFFF:
        raise ValueError("resident_reserve must be a nonnegative uint32")
    if bank_capacity is not None:
        if (type(bank_capacity) is not int or not 128 <= bank_capacity <= MAX_BANK_CAPACITY
                or bank_capacity & (bank_capacity - 1)):
            raise ValueError(f"bank_capacity must be a power of two in [128,{MAX_BANK_CAPACITY}]")
    plan = Stream3CapacityPlan(
        rank_count=rank_count,
        candidate_capacity=candidate_capacity,
        max_live_candidates=max_live_candidates,
        receive_capacity=receive_capacity,
        bank_capacity=bank_capacity,
        resident_reserve=resident_reserve,
        shard_count=shard_count,
    )
    if bank_capacity is not None:
        plan.validate_bank(bank_capacity)
    return plan
