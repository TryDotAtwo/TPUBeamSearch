"""Host-side storage choices for a bounded search. Never trim the beam."""
from dataclasses import dataclass
from pathlib import Path
import shutil

from .beam_history import (compact_final_history_allowed, compact_paged_history_enabled,
                           packed_disk_history_allowed)


def _linux_free_bytes():
    # Availability is a snapshot. Count a smaller cgroup limit even if
    # /proc/meminfo reports the host's entire address space.
    candidates = []
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                candidates.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError):
        pass
    try:
        for entry in Path('/proc/self/cgroup').read_text().splitlines():
            _, names, suffix = entry.split(':', 2)
            if names and 'memory' not in names.split(','):
                continue
            base = Path('/sys/fs/cgroup')
            if names:
                base /= 'memory'
            group = base / suffix.lstrip('/')
            if '..' in group.parts:
                group = base
            while group.is_relative_to(base):
                high, used = (('memory.limit_in_bytes', 'memory.usage_in_bytes') if names
                              else ('memory.max', 'memory.current'))
                try:
                    remaining = int((group / high).read_text()) - int((group / used).read_text())
                except (OSError, ValueError):
                    pass  # Missing scope or memory.max=max.
                else:
                    candidates.append(max(0, remaining))
                group = group.parent
    except (OSError, ValueError):
        pass
    return min(candidates, default=None)


def _rows(beam, actions, depth):
    """Upper bound before dedup or early exit, in logarithmic time in K."""
    if actions == 1:
        return depth
    rows, total = 1, 0
    while depth and rows < beam:
        rows = min(beam, rows * actions)
        total += rows
        depth -= 1
    return total + rows * depth


@dataclass(frozen=True)
class HistoryBudget:
    mode: str
    max_rows: int
    memory_payload_bytes: int
    disk_payload_bytes: int
    pending_transfer_bytes: int
    available_ram_bytes: int | None
    available_disk_bytes: int | None
    full_horizon_payload_fits: bool | None


def _choose(plan, *, actions, depth, explicit, ram, disk, structure=None):
    """Size the actual history ABI. Host metadata and XLA work are extra."""
    ranks, cap = plan.rank_count, plan.frontier_capacity
    packed = (compact_paged_history_enabled if plan.frontier_arena_count == 1
              else compact_final_history_allowed)(ranks, actions, cap)
    # Only the accepted histories are unique-state bounded. Raw candidates,
    # solved hits and the padded transfer retain their full labelled ABI.
    unique = min(plan.beam_width, structure.state_upper_bound) if structure else plan.beam_width
    rows = _rows(unique, structure.effective_actions if structure else actions, depth)
    # Canonical wide links have uint64 parent and uint32 route. On disk the
    # constrained three-field layout uses a uint32 and one byte per row.
    per_link = 4 if packed else 12
    per_file = 5 if not packed and packed_disk_history_allowed(ranks, actions, cap) else per_link
    ram_bytes, disk_bytes = rows * per_link, rows * per_file
    pending = ranks * cap * per_link if rows else 0
    # One padded device export can coexist with retained host links. Treat
    # available space as evidence about payloads only, never promise no OOM.
    memory_fits = None if ram is None else ram_bytes + pending <= ram
    file_fits = None if disk is None else disk_bytes <= disk
    if explicit:
        mode = "persistent"
    elif memory_fits is False:
        mode = "temporary"
    else:
        mode = "ram"
    return HistoryBudget(mode, rows, ram_bytes, disk_bytes, pending, ram, disk,
                         memory_fits if mode == "ram" else file_fits)


def plan_history(plan, *, actions, depth, cache_dir, history_directory=None, structure=None):
    """Pick disk automatically only when measured host space rules out RAM."""
    path = Path(history_directory if history_directory is not None else cache_dir).absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        disk = shutil.disk_usage(path).free
    except OSError:
        disk = None
    return _choose(plan, actions=actions, depth=depth, explicit=history_directory is not None,
                   ram=_linux_free_bytes(), disk=disk, structure=structure)
