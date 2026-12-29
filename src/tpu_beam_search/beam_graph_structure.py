"""Permutation invariants for admission and exact S2 work accounting."""
from collections import Counter
from dataclasses import dataclass
from math import comb, factorial, gcd

import numpy as np


def _position_classes(generators, goal):
    """Coarsest refinement of equal goal labels stable under every move.

    Successors must agree for each *named* move. A move maps each final
    class to one class. Surjectivity on a finite set makes this induced
    map a permutation, so inverse words preserve the same equalities.
    """
    alphabet, classes = np.unique(goal, return_inverse=True)
    if alphabet.size == len(goal):
        return ()
    classes = classes.reshape(-1)
    while True:
        signatures = np.column_stack((classes, classes[generators].T))
        # Class ID is the leading sort field. No splits means the same IDs.
        _, refined = np.unique(signatures, axis=0, return_inverse=True)
        refined = refined.reshape(-1)
        if np.array_equal(classes, refined):
            break
        classes = refined
    # Group once instead of rescanning a wide row for each distinct class.
    sizes = np.bincount(classes)
    repeated = np.flatnonzero(sizes > 1)
    if not repeated.size:
        return ()
    order, stops = np.argsort(classes, kind="stable"), np.cumsum(sizes)
    groups = []
    for group in repeated:
        members = order[stops[group] - sizes[group]:stops[group]]
        # An invariant class is already covered by the fixed orbit check.
        if np.any(classes[generators[:, members[0]]] != group):
            groups.append(tuple(map(int, members)))
    return tuple(groups)


def _representatives(size, equal_positions):
    representatives = np.arange(size, dtype=np.int32)
    for group in equal_positions:
        representatives[list(group)] = group[0]
    return representatives


def _corrections(generators, fixed_positions, equal_positions):
    """Factor the S2 corrections. Always restore the original action slots.

    A root checked on every position orbit keeps each monochromatic orbit
    constant at every depth. Only those sessions may erase its moves.
    Equal permutations can share a correction even on arbitrary frontiers.
    """
    rows = np.asarray(generators, dtype=np.int32)
    if len(fixed_positions):
        rows = rows.copy()
        fixed = np.asarray(fixed_positions, dtype=np.intp)
        rows[:, fixed] = fixed
    if equal_positions:
        reps = _representatives(rows.shape[1], equal_positions)
        rows = reps[rows]
        # Keep the physical ABI. Only representative slots change.
        secondary = np.flatnonzero(reps != np.arange(len(reps)))
        rows[:, secondary] = secondary
    # First-occurrence order avoids introducing a gather for an identity map.
    names, first, labels = {}, [], []
    for i, row in enumerate(rows):
        label = names.setdefault(row.tobytes(), len(names))
        if label == len(first):
            first.append(i)
        labels.append(label)
    return rows[first], first, labels


def correction_groups(generators, fixed_positions=(), equal_positions=()):
    """Group distinct deltas and map the device results back to named actions."""
    distinct, first, labels = _corrections(generators, fixed_positions, equal_positions)
    counts = np.count_nonzero(distinct != np.arange(distinct.shape[1]), axis=1)
    groups = move_groups(counts)
    restore = None
    if len(first) != len(labels) or len(groups) > 1:
        inverse = np.argsort(np.concatenate([ids for ids, _ in groups]))
        restore = inverse[labels].astype(np.int32)
    return distinct, groups, restore


_REDUCTION_SUBLANES = 8  # _fold_position_rows contracts one TPU sublane group.


def move_groups(supports):
    """One shape per occupied number of physical sublane groups.

    Equal padded widths can share one invocation with no wasted gather.
    Merging different widths adds padding. This minimizes the table and
    the number of rows read by that kernel, not compile or wall time.
    """
    tile = _REDUCTION_SUBLANES
    widths = ((np.maximum(np.asarray(supports, dtype=np.int64), 1) + tile - 1) // tile) * tile
    return tuple((np.flatnonzero(widths == w), int(w)) for w in np.unique(widths))


def _orbits(rows):
    """Connected components of the finite permutation action."""
    seen = np.zeros(rows.shape[1], dtype=bool)
    for seed in range(rows.shape[1]):
        if seen[seed]:
            continue
        seen[seed] = True
        orbit = [seed]
        for position in orbit:
            for i in rows[:, position].tolist():
                if not seen[i]:
                    seen[i] = True
                    orbit.append(i)
        yield tuple(sorted(orbit))


def _align_actions(left, right, source, target):
    """Find a bijection commuting with every named move and with label equality.

    These are transitive actions on the equal-position quotient. Once a
    single position's image is fixed, the images along a spanning tree
    are forced. Check every edge, including non-tree edges, before
    identifying any states.
    """
    size = len(source)
    ids = np.arange(size)
    roots = np.flatnonzero(np.all((left[:, :1] == 0) == (right == ids), axis=0))
    if not len(roots):
        return None
    tree = []
    seen = np.zeros(size, bool)
    seen[0] = True
    visit = [0]
    for i in visit:
        if len(visit) == size:
            break
        for move, dest in enumerate(left[:, i]):
            if not seen[dest]:
                seen[dest] = True
                visit.append(dest)
                tree.append((i, move, dest))
    if len(visit) != size:
        raise ValueError("expected a transitive position action")
    _, first, inverse = np.unique(source, return_index=True, return_inverse=True)
    # Bound simultaneous root images by NumPy's element buffer or a
    # single orbit, whichever is larger. Keep every possible root.
    batch = max(1, np.getbufsize() // size)
    for begin in range(0, roots.size, batch):
        seeds = roots[begin:begin + batch]
        images = np.empty((size, seeds.size), np.int32)
        images[0] = seeds
        for i, move, dest in tree:
            images[dest] = right[move, images[i]]
        for image in images.T:
            if not np.array_equal(image[left], right[:, image]):
                continue
            # Surjectivity follows from transitivity. Label bijectivity is
            # separate whenever a goal label occurs more than once.
            values = target[image]
            codes = values[first]
            if len(np.unique(codes)) == len(codes) and np.array_equal(codes[inverse], values):
                return image
    return None


def _joint_groups(equal, aligned):
    """Place each primary position first, retaining all exact copies."""
    if not aligned:
        return equal
    members = {group[0]: group for group in equal}
    for source, target in aligned:
        for i, j in zip(source, target, strict=True):
            members[i] = members.get(i, (i,)) + members.pop(j, (j,))
    return tuple(members.values())


def _assignment_basis(rows):
    """Minimize the sum of unpadded supports over all reference permutations.

    Matching destination i to column j saves one correction per row with
    g[i] == j. Components are independent. If the column maxima already
    form a permutation they meet the assignment upper bound directly.
    """
    positions = np.arange(rows.shape[1], dtype=np.int32)
    votes = np.zeros((positions.size, positions.size), np.int32)
    np.add.at(votes, (positions[None, :], rows), 1)
    p = np.argmax(votes, axis=1).astype(np.int32)
    if not np.array_equal(np.sort(p), positions):
        from scipy.optimize import linear_sum_assignment
        for orbit in _orbits(rows):
            indices = np.asarray(orbit)
            _, cols = linear_sum_assignment(votes[np.ix_(indices, indices)], maximize=True)
            p[indices] = indices[cols]
    return p


def _lift_basis(p, orbits, equal):
    """Lift a quotient permutation without crossing a physical orbit.

    Every generator bijects a class's intersection with each orbit onto
    the corresponding intersection for its image. Classes in the same
    quotient orbit thus have the same cardinality even in each copy.
    """
    if not equal:
        return tuple(map(int, p))
    reps = _representatives(len(p), equal)
    lifted = np.empty_like(p)
    for orbit in orbits:
        pieces = {}
        for i in orbit:
            pieces.setdefault(reps[i], []).append(i)
        for rep, source in pieces.items():
            target = pieces[p[rep]]
            if len(source) != len(target):
                raise ValueError("incompatible position classes in S2 basis")
            lifted[source] = target
    return tuple(map(int, lifted))


def _reference_layout(generators, fixed, orbits, equal=()):
    """Compare the actual padded cost of identity, named and consensus bases.

    For reference p, support(g[p^-1]) is the Hamming distance between g
    and p. The assignment minimizes unpadded work only. A tie keeps the
    simpler basis. Each distinct action needs at least one sublane group.
    """
    rows, first, labels = _corrections(generators, fixed, equal)

    def cost(row):
        groups = move_groups(np.count_nonzero(rows != row, axis=1))
        return sum(len(ids) * width for ids, width in groups), len(groups)

    reference, permutation = None, ()
    best = cost(np.arange(rows.shape[1]))
    floor = (len(rows) * _REDUCTION_SUBLANES, 1)
    for action, row in zip(first, rows, strict=True):
        if best == floor:
            break
        work = cost(row)
        if work < best:
            reference, best = action, work
    if best > floor:
        basis = _assignment_basis(rows)
        work = cost(basis)
        if work < best:
            reference, best = None, work
            permutation = _lift_basis(basis, orbits, equal)
    reorder = len(first) != len(labels) or best[1] > 1
    return len(rows), best[0], reorder, reference, permutation


_CLASS_LANES = 128  # last dimension of the uint32 S2 gather


def _orbit_column_map(orbits, goal):
    """Compress a byte label to one TPU lane without changing any hash word.

    Map low labels to themselves, high labels to their low bits XOR m.
    Each half is injective. A cross-half pair can collide only at m = lo
    XOR (hi - 128). Exclude these differences *within each position orbit*.
    The checked root and permutations preserve those alphabets at all depths.
    A common mask is cheapest. Otherwise use a mask per orbit, since no
    move, including a lifted S2 basis, transfers labels between orbits.
    """
    if int(goal.max()) < _CLASS_LANES:
        return None  # already one bank, keep the ordinary input contract
    common = np.ones(_CLASS_LANES, dtype=bool)
    local = []
    for orbit in orbits:
        alphabet = np.unique(goal[list(orbit)])
        if alphabet.size > _CLASS_LANES:
            return None
        low = alphabet[alphabet < _CLASS_LANES]
        high = alphabet[alphabet >= _CLASS_LANES] - _CLASS_LANES
        allowed = np.ones(_CLASS_LANES, dtype=bool)
        allowed[np.bitwise_xor.outer(low, high)] = False
        if not allowed.any():
            return None
        common &= allowed
        local.append(int(allowed.argmax()))
    # Prefer zero when legal, then the first admissible mask in byte order.
    return int(common.argmax()) if common.any() else tuple(local)


def _layer_images(moves, ways):
    """Bound distinct images at a common word length, on one transitive orbit.

    Edges advance one residue of the directed period. Every move is
    bijective, so it maps each class onto the next, of equal size. At a
    fixed depth only the within-class bijections can vary. If the moves
    commute, a word is determined by the image of one point: for any
    other point v=h(u), w(v)=h(w(u)). No group elements are enumerated.
    """
    if ways == 1:
        return ways, True
    n = moves.shape[1]
    distance = [-1] * n
    distance[0] = 0
    queue = [0]
    period = 0
    for u in queue:
        step = distance[u] + 1
        for v in moves[:, u]:
            if distance[v] < 0:
                distance[v] = step
                queue.append(v)
            else:
                period = gcd(period, step - distance[v])
    size = n // period
    bound = min(ways, factorial(size) ** period)
    # A single noncommuting factor prevents counting a word by its
    # multiplicities across the graph, even if its own bound is small.
    for i, move in enumerate(moves):
        others = moves[:i]
        if not np.array_equal(others[:, move], move[others]):
            return bound, False
    return min(size, bound), True


@dataclass(frozen=True)
class LayerBounds:
    last: int
    full_layers: int | None
    history_rows: int | None


def layer_bounds(beam, moves, depth, structure=None):
    """Bound a single-root search through depth d, including depth zero.

    Full layers count a possibly full root. Stored links exclude the root.
    A commuting action of m distinct maps gives at most C(d+m-1,m-1)
    images: each multiplicity vector fixes the word on *all* factors.
    Otherwise count ordered words. These are bounds, never a visited set.
    """
    cap = beam
    commuting = False
    if structure is not None:
        cap = min(cap, structure.max_layer_states)
        moves = structure.action_images or structure.effective_actions
        commuting = structure.commuting
    if moves == 1:
        cap = 1
    if depth is None:
        return LayerBounds(cap, None, None)
    if cap == 1:
        return LayerBounds(1, depth + 1 if beam == 1 else 0, depth)

    def words(d):
        return comb(d + moves - 1, moves - 1) if commuting else moves ** d

    # For m >= 2 the two growth bounds reach cap no later than
    # cap - 1 or ceil(log2(cap)) respectively. Never walk the horizon.
    lo, hi = 0, (cap - 1 if commuting else (cap - 1).bit_length())
    while lo < hi:
        mid = (lo + hi) // 2
        if words(mid) < cap:
            lo = mid + 1
        else:
            hi = mid
    prefix = min(depth + 1, lo)
    saturated = depth + 1 - prefix
    # Sum unsaturated layers with the hockey-stick identity or a
    # geometric series. Remove the root exactly once.
    total = (comb(prefix + moves - 1, moves) if commuting
             else (moves ** prefix - 1) // (moves - 1))
    return LayerBounds(cap if saturated else words(depth),
                       saturated if cap == beam else 0, total + saturated * cap - 1)


@dataclass(frozen=True)
class GraphStructure:
    orbits: tuple[tuple[int, ...], ...]
    supports: tuple[int, ...]
    effective_actions: int
    state_upper_bound: int
    delta_positions: int
    delta_bytes: int
    reorder: bool
    fixed_positions: tuple[int, ...] = ()
    equal_positions: tuple[tuple[int, ...], ...] = ()
    fold_equal: bool = False
    reference_move: int | None = None
    s2_high_xor: int | tuple[int, ...] | None = None
    reference_permutation: tuple[int, ...] = ()
    layer_upper_bound: int | None = None
    aligned_orbits: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = ()
    fold_aligned: bool = False
    commuting: bool = False
    action_images: int | None = None
    projection_width: int | None = None

    @property
    def correction_classes(self):
        if self.fold_aligned:
            return _joint_groups(self.equal_positions, self.aligned_orbits)
        return self.equal_positions if self.fold_equal else ()

    @property
    def max_layer_states(self):
        return self.state_upper_bound if self.layer_upper_bound is None else self.layer_upper_bound

    def check_start(self, start, goal):
        for orbit in self.orbits:
            index = list(orbit)
            if not np.array_equal(np.sort(start[index]), np.sort(goal[index])):
                raise ValueError(f'start cannot reach the goal: label multiset differs in orbit {orbit}')

        for group in self.equal_positions:
            if not np.all(start[list(group)] == start[group[0]]):
                raise ValueError(f'start cannot reach the goal: positions must agree in {group}')
        for source, target in self.aligned_orbits:
            labels = dict(zip(goal[list(source)], goal[list(target)], strict=True))
            if any(labels[start[i]] != start[j] for i, j in zip(source, target, strict=True)):
                raise ValueError("start cannot reach the goal: aligned orbits violate their label map")

    def s2_positions(self, state_width, parents, window, *, window_scorer=True, rings=None):
        """Return dense and sparse position counts for the real producer calls.

        A Q window computes every physical slot, including a padded tail.
        Scalar-child scoring runs S2 once for each actual ring and fills
        spare consumer slots by reusing the last result. Only the Q path
        can share a partial parent tile across rings.
        """
        logical = window if rings is None else rings
        per_call = window if window_scorer else 1
        launches = (logical + per_call - 1) // per_call
        rows = parents * per_call
        padded = (rows + 127) // 128 * 128
        # Dense S2 rounds each ring's parent/action pairs separately.
        # Sparse S2 may fuse parent tiles across an entire Q window.
        scan = (parents * len(self.supports) + 127) // 128 * 128
        return (launches * per_call * scan * state_width,
                launches * padded * (state_width + self.delta_positions))


@dataclass(frozen=True, eq=False)
class _PositionQuotient:
    orbits: tuple
    fixed: tuple
    equal: tuple
    representatives: np.ndarray
    aligned: tuple
    # One entry per independent nonconstant factor: original positions,
    # induced permutations in orbit-local coordinates, goal label counts.
    factors: tuple

    @property
    def projection_width(self):
        # Every independent nonconstant factor needs its coordinates.
        # Even a one-state action needs one physical coordinate.
        return max(1, sum(len(positions) for positions, _, _ in self.factors))


def _position_quotient(generators, goal):
    """Prove coordinate identities before computing S2 layouts or growth bounds."""
    orbits, fixed = tuple(_orbits(generators)), []
    equal = _position_classes(generators, goal)
    reps = _representatives(len(goal), equal)
    counted, primary, aligned, factors = set(), {}, [], []
    for positions in orbits:
        if len(positions) == 1:
            continue  # Already fixed by every permutation.
        # Each image is a whole orbit of the quotient action. Coincident
        # image orbits contribute only once, even across disjoint copies.
        projected = tuple(sorted(set(reps[list(positions)].tolist())))
        if projected in counted:
            continue
        counted.add(projected)
        columns = list(projected)
        palette = goal[columns]
        counts = Counter(palette.tolist())
        if len(counts) == 1:
            fixed.extend(positions)
            continue
        induced = np.searchsorted(projected, reps[generators[:, columns]]).astype(np.int32)
        family = (tuple(sorted(counts.values())), tuple(
            np.count_nonzero(induced == np.arange(len(projected)), axis=1)))
        representatives = primary.setdefault(family, [])
        for earlier, action, colours in representatives:
            image = _align_actions(action, induced, colours, palette)
            if image is not None:
                aligned.append((earlier, tuple(projected[i] for i in image)))
                break
        else:
            representatives.append((projected, induced, palette))
            factors.append((projected, induced, counts))
    return _PositionQuotient(orbits, tuple(fixed), equal, reps, tuple(aligned), tuple(factors))


def analyse_permutations(generators, goal, *, state_width):
    """Accept validated logical permutations, before extending them with identity padding."""
    n = len(goal)
    quotient = _position_quotient(generators, goal)
    orbits, fixed = quotient.orbits, quotient.fixed
    equal, aligned = quotient.equal, quotient.aligned
    upper = layer = 1
    commuting, factors = True, []
    for projected, induced, counts in quotient.factors:
        ways = factorial(len(projected))
        for count in counts.values():
            ways //= factorial(count)
        upper *= ways
        common, abelian = _layer_images(induced, ways)
        layer *= common
        commuting &= abelian
        factors.append(induced)
    # Products of orbit multinomials are upper bounds. A generator may
    # couple different orbits, so this does not decide reachability.
    # Count distinct induced maps independently of the S2 layout. Its
    # correction count can include redundant maps when folding is costly.
    images = len(np.unique(np.concatenate(factors, axis=1), axis=0)) if factors else 1
    supports = tuple(map(int, np.count_nonzero(generators != np.arange(n), axis=1)))
    effective, deltas, reorder, reference, permutation = _reference_layout(generators, fixed, orbits)
    fold_equal = False
    if equal:
        projected, work, order, base, perm = _reference_layout(generators, fixed, orbits, equal)
        # Only pay for the representative comparison mask when an actual
        # group of padded correction lanes disappears.
        if work < deltas:
            effective, deltas, reorder, reference, permutation = projected, work, order, base, perm
            fold_equal = True
    fold_aligned = False
    if aligned:
        groups = _joint_groups(equal, aligned)
        projected, work, order, base, perm = _reference_layout(generators, fixed, orbits, groups)
        if work < deltas:
            effective, deltas, reorder, reference, permutation = projected, work, order, base, perm
            fold_equal, fold_aligned = bool(equal), True
    high_xor = _orbit_column_map(orbits, goal)
    classes = (_CLASS_LANES if high_xor is not None else
               (int(goal.max()) // _CLASS_LANES + 1) * _CLASS_LANES)
    # uint32 Hash128 keys plus source and goal-change words, optional
    # restoration of the original move order, and the uint8 padded goal.
    size = (state_width + deltas) * classes * 4 * 4 + deltas * 8 + state_width
    if reorder:
        size += len(generators) * np.dtype(np.int32).itemsize
    if isinstance(high_xor, tuple):
        size += state_width  # Per-position uint8 XOR for sparse S2 only.
    if fold_equal or fold_aligned:
        size += state_width  # One byte of comparison mask per physical position.
    return GraphStructure(tuple(orbits), supports, effective, upper, deltas, size,
                          reorder, tuple(fixed), equal, fold_equal, reference, high_xor, permutation, layer,
                          tuple(aligned), fold_aligned, commuting=commuting, action_images=images,
                          projection_width=quotient.projection_width)
