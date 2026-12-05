"""Generated Stage 1 train fixtures from local, deterministic problem specs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import comb
from textwrap import indent

from .data import SMOKE_FILE, Fixture, ReferenceAction, _source

Case = tuple[tuple, object]


def _checks(module: str, function: str, cases: Sequence[Case]) -> str:
    lines = [f"from {module} import {function}"]
    for args, expected in cases:
        lines.extend((f"args = {args!r}", f"assert {function}(*args) == {expected!r}"))
        if any(isinstance(arg, (list, dict)) for arg in args):
            lines.append(f"assert args == {args!r}")
    return "\n".join(lines) + "\n"


def _fixture(
    family: str,
    number: int,
    signature: str,
    contract: str,
    settings: dict[str, int | bool],
    body: str,
    bug: tuple[str, str],
    public: Sequence[Case],
    private: Sequence[Case],
) -> Fixture:
    module = family.replace("-", "_")
    path = f"{module}.py"
    function = signature.split("(", 1)[0]
    prefix = "\n".join(f"{name} = {value!r}" for name, value in settings.items())
    header = f"{prefix}\n\n\ndef {signature}:\n"
    after = header + indent(_source(body), "    ")
    # Alternate both across primary settings and within each group of four policies.
    setting, policy = divmod(number - 1, 4)
    debugging = (setting + policy) % 2 == 1
    test = f"python {SMOKE_FILE}"
    actions = [ReferenceAction("read", path=path)]
    if debugging:
        old, new = bug
        if after.count(old) != 1:
            raise ValueError(f"invalid starter edit for {family}")
        before = after.replace(old, new)
        actions.append(ReferenceAction("run", command=test, expect_success=False))
    else:
        before = header + "    raise NotImplementedError\n"
    actions.extend((ReferenceAction("edit", path=path, before=before, after=after),
                    ReferenceAction("run", command=test), ReferenceAction("final")))
    verb = "Fix" if debugging else "Implement"
    return Fixture(
        id=f"train-{family}-{number:02d}", split="train", family=family,
        domain="debugging" if debugging else "coding",
        prompt=f"{verb} {signature} in {path}. {contract} Edit only {path} and leave inputs unchanged.",
        files={path: before, SMOKE_FILE: _checks(module, function, public)}, public_test=test,
        private_test=_checks(module, function, private), reference_actions=tuple(actions),
    )


def _sample_buckets() -> Iterable[Fixture]:
    for number, (width, dense, totals) in enumerate(product((2, 3, 4, 5, 7), (False, True), (False, True)), 1):
        def case(rows):
            if not rows:
                return (rows,), []
            first = width * (min(rows) // width)
            last = width * (max(rows) // width)
            groups = {i: [v for v in rows if i <= v < i + width]
                      for i in range(first, last + width, width)}
            expected = [(i, sum(values) if totals else len(values))
                        for i, values in groups.items() if dense or values]
            return (rows,), expected

        coverage = "Include every bucket between the first and last occupied buckets, with zero for gaps." if dense else "Omit empty buckets."
        measure = "the sum of its samples" if totals else "the number of samples"
        yield _fixture(
            "sample-buckets", number, "bucket_samples(samples)",
            f"Samples are signed integers. Bucket k covers [k * {width}, (k + 1) * {width}) for any integer k. "
            f"Return a list of (lower bound, {measure}) tuples in increasing lower-bound order. "
            f"{coverage} Empty input gives [].",
            {"WIDTH": width, "INCLUDE_EMPTY": dense, "SUM_SAMPLES": totals}, """
            totals = {}
            for sample in samples:
                lower = (sample // WIDTH) * WIDTH
                totals[lower] = totals.get(lower, 0) + (sample if SUM_SAMPLES else 1)
            if INCLUDE_EMPTY and totals:
                bounds = range(min(totals), max(totals) + 1, WIDTH)
            else:
                bounds = sorted(totals)
            return [(lower, totals.get(lower, 0)) for lower in bounds]
            """, ("sample // WIDTH", "int(sample / WIDTH)"),
            [case([width + number, -1, -width, -1, 0]), case([width - 1, width, 4 * width + number])],
            [case([-width - 1, -width, 0, width - 1, width, width, 4 * width]),
             case([-number, -number + 1, 0, number, number + 1]), case([])],
        )


def _eligibility_streaks() -> Iterable[Fixture]:
    for number, (cutoff, inclusive, latest) in enumerate(product(range(0, 10, 2), (False, True), (False, True)), 1):
        def case(values):
            qualifies = [v >= cutoff if inclusive else v > cutoff for v in values]
            spans = [(start, end) for start in range(len(values)) for end in range(start + 1, len(values) + 1)
                     if all(qualifies[start:end])]
            best = max(spans, key=lambda span: (span[1] - span[0], span[0] if latest else -span[0]), default=None)
            return (values,), best

        comparison = "at least" if inclusive else "strictly above"
        tie = "latest" if latest else "earliest"
        yield _fixture(
            "eligibility-streaks", number, "best_streak(values)",
            f"Find the longest contiguous block of integers {comparison} {cutoff}. "
            f"Return the (start, stop) indices as a tuple, with stop exclusive, or None if no block qualifies. "
            f"Break ties by choosing the block with the {tie} start.",
            {"CUTOFF": cutoff, "INCLUSIVE": inclusive, "LATEST": latest}, """
            start = 0
            best = None
            length = 0
            for index, value in enumerate(values):
                if value < CUTOFF or (value == CUTOFF and not INCLUSIVE):
                    start = index + 1
                    continue
                size = index - start + 1
                if size > length or (size == length and LATEST):
                    length = size
                    best = (start, index + 1)
            return best
            """, ("best = (start, index + 1)", "best = (start, index)"),
            [case([cutoff - 1, cutoff + number, cutoff + 1, cutoff - 1, cutoff + 2, cutoff + 3]),
             case([cutoff, cutoff, cutoff - number, cutoff + 1])],
            [case([cutoff - 1, cutoff, cutoff + 1, cutoff, cutoff - 1, cutoff + number, cutoff + number]),
             case([cutoff, cutoff + 1]), case([cutoff + 1, cutoff - 1, cutoff + 1]),
             case([cutoff - number]), case([])],
        )


def _stock_dispatch() -> Iterable[Fixture]:
    for number, (reserve, newest, partial) in enumerate(product((0, 1, 3, 5, 8), (False, True), (False, True)), 1):
        def case(stock, orders):
            available = max(0, stock - reserve)
            result = []
            for name, demand in orders[::-1] if newest else orders:
                if demand <= available:
                    filled = demand
                else:
                    filled = available if partial else 0
                if filled > 0:
                    result.append((name, filled))
                    available -= filled
            return (stock, orders), result

        direction = "last to first" if newest else "first to last"
        shortage = "Ship whatever remains when a request cannot be filled." if partial else "Skip any request you cannot fill in full, then continue."
        yield _fixture(
            "stock-dispatch", number, "dispatch_stock(stock, orders)",
            f"Stock is a nonnegative integer and orders is a list of (order ID, positive quantity) tuples. "
            f"Keep {reserve} units in reserve, which may leave zero units to ship. Process orders from {direction}. "
            f"{shortage} Return a list of (order ID, quantity shipped) tuples in processing order, omitting zero shipments.",
            {"RESERVE": reserve, "NEWEST_FIRST": newest, "PARTIAL": partial}, """
            available = max(0, stock - RESERVE)
            result = []
            for name, quantity in reversed(orders) if NEWEST_FIRST else orders:
                if quantity > available and not PARTIAL:
                    continue
                shipped = min(quantity, available)
                if shipped:
                    result.append((name, shipped))
                    available -= shipped
            return result
            """, ("stock - RESERVE", "stock - RESERVE - 1"),
            [case(reserve + 1, [(f"pick-{number}", 1)]),
             case(reserve + 4, [("elm", 3), ("ash", number + 5), ("oak", 2)])],
            [case(9, [("fern", 9), ("pine", 1), ("reed", 4), ("oat", 2)]),
             case(reserve + number, [("pear", number), ("plum", 2), ("fig", number + 1)]),
             case(reserve + 1, [("elm", 2), ("ivy", 1), ("fir", 3)]),
             case(reserve, [("ivy", 1)]), case(8, [])],
        )


def _tile_pooling() -> Iterable[Fixture]:
    for number, (size, partial, highest) in enumerate(product(range(2, 7), (False, True), (False, True)), 1):
        def case(grid):
            if not grid or not grid[0]:
                return (grid,), []
            tiles = {}
            for y, row in enumerate(grid):
                for x, value in enumerate(row):
                    tiles.setdefault((y // size, x // size), []).append(value)
            aggregate = max if highest else min
            output = []
            for ty in range((len(grid) + size - 1) // size):
                row = [aggregate(values) for (y, _), values in tiles.items()
                       if y == ty and (partial or len(values) == size ** 2)]
                if row:
                    output.append(row)
            return (grid,), output

        def grid(height, width, phase):
            return [[phase - 2 * y + (3 * x + y * x) % 11 for x in range(width)] for y in range(height)]

        aggregate = "maximum" if highest else "minimum"
        edges = "Pool partial tiles at the right and bottom using only their existing cells." if partial else "Drop any incomplete tile at the right or bottom."
        yield _fixture(
            "tile-pooling", number, "pool_tiles(grid)",
            f"Grid is a rectangular list of lists of integers. Starting at the top left, split it into nonoverlapping "
            f"{size} by {size} tiles. Return a list of rows of the {aggregate} value in each retained tile. "
            f"{edges} Return [] when there are no retained tiles.",
            {"SIZE": size, "KEEP_PARTIAL": partial, "TAKE_MAX": highest}, """
            if not grid or not grid[0]:
                return []
            height, width = len(grid), len(grid[0])
            row_limit = height if KEEP_PARTIAL else height - height % SIZE
            col_limit = width if KEEP_PARTIAL else width - width % SIZE
            if not col_limit:
                return []
            aggregate = max if TAKE_MAX else min
            return [
                [aggregate(value for row in grid[y:y + SIZE] for value in row[x:x + SIZE])
                 for x in range(0, col_limit, SIZE)]
                for y in range(0, row_limit, SIZE)
            ]
            """, ("max if TAKE_MAX else min", "min if TAKE_MAX else max"),
            [case(grid(size + 1, 2 * size + 1, -number)), case(grid(size, size - 1, number))],
            [case(grid(13, 13, size)), case(grid(5, 9, -number)), case([[], []]), case([])],
        )


def _polynomial_values() -> Iterable[Fixture]:
    for number, (modulus, order) in enumerate(product((11, 13, 17, 19, 23), range(4)), 1):
        def case(coefficients, x):
            result = 0
            for exponent, coefficient in enumerate(coefficients):
                if exponent >= order:
                    factor = comb(exponent, order)
                    for multiplier in range(2, order + 1):
                        factor *= multiplier
                    result += coefficient * factor * x ** (exponent - order)
            return (coefficients, x), result % modulus

        derivative = ("the polynomial itself", "its first derivative", "its second derivative", "its third derivative")[order]
        yield _fixture(
            "polynomial-values", number, "evaluate_polynomial(coefficients, x)",
            f"The integer list coefficients is in ascending powers, with index 0 the constant term. Evaluate "
            f"{derivative} at integer x and return the least nonnegative residue modulo {modulus}. "
            f"Treat an empty list as the zero polynomial.",
            {"MODULUS": modulus, "ORDER": order}, """
            total = 0
            for power in range(len(coefficients) - 1, ORDER - 1, -1):
                coefficient = coefficients[power]
                for factor in range(power - ORDER + 1, power + 1):
                    coefficient *= factor
                total = (total * x + coefficient) % MODULUS
            return total
            """, ("coefficient = coefficients[power]", "coefficient = -coefficients[power]"),
            [case([0] * order + [1], -number), case([3, -1, number, -2, 4, 1], -2)],
            [case([27, 0, -6, 2, 5, -9, 1], 4), case([1, number, -4, 2, -1], 0),
             case([9, -3], -number), case([], number)],
        )


def _score_shortlists() -> Iterable[Fixture]:
    for number, (limit, whole_ties, alphabetical) in enumerate(product(range(1, 6), (False, True), (False, True)), 1):
        def case(entries):
            scores = sorted({score for _, score in entries}, reverse=True)
            output = []
            for score in scores:
                group = [name for name, value in entries if value == score]
                output.extend(sorted(group) if alphabetical else group)
                if len(output) >= limit:
                    break
            return (entries,), output if whole_ties else output[:limit]

        policy = "Include all entries tied at the cutoff, even if that exceeds the limit." if whole_ties else "Return at most the stated number of entries, even at a tie."
        ties = "in ascending name order" if alphabetical else "in the original input order"
        yield _fixture(
            "score-shortlists", number, "shortlist(entries)",
            f"Each entry is a (distinct name, integer score) tuple. Return a list of names with the {limit} highest "
            f"scores in descending score order, with equal scores {ties}. {policy} Return all entries if fewer are available.",
            {"LIMIT": limit, "INCLUDE_CUTOFF_TIES": whole_ties, "ALPHABETICAL": alphabetical}, """
            ordered = sorted(entries, key=lambda row: row[0]) if ALPHABETICAL else entries
            ordered = sorted(ordered, key=lambda row: row[1], reverse=True)
            end = min(LIMIT, len(ordered))
            if INCLUDE_CUTOFF_TIES and end:
                cutoff = ordered[end - 1][1]
                while end < len(ordered) and ordered[end][1] == cutoff:
                    end += 1
            return [name for name, _ in ordered[:end]]
            """, ("row[1], reverse=True", "row[1], reverse=False"),
            [case([(f"zed{number}", 10), ("elm", -1), ("ash", 10), ("oak", 10), ("fir", 10), ("bay", 10)]),
             case([("a", 1), ("b", 0)])],
            [case([("pear", 50), ("plum", 30), ("apple", 30), ("pearling", 30), ("fig", 30), ("kiwi", 0)]),
             case([("b", -number), ("d", -number + 1), ("a", -number), ("c", -number + 2)]),
             case([(name, index + number) for index, name in enumerate("fedcba")]),
             case([(name, number) for name in "fedcba"]), case([])],
        )


def _coin_compositions() -> Iterable[Fixture]:
    for number, (pieces, exact, ordered) in enumerate(product(range(2, 7), (False, True), (False, True)), 1):
        def case(goal, denominations):
            def arrangements(size):
                if ordered:
                    return product(denominations, repeat=size)
                return combinations_with_replacement(denominations, size)

            sizes = (pieces,) if exact else range(pieces + 1)
            return (goal, denominations), sum(sum(coins) == goal for n in sizes for coins in arrangements(n))

        cap = f"exactly {pieces}" if exact else f"at most {pieces}"
        ordering = ("Different orders of the same coins count separately." if ordered else
                    "Different orders of the same coins count as one combination.")
        yield _fixture(
            "coin-compositions", number, "count_coin_compositions(goal, denominations)",
            f"The goal is a nonnegative integer. Denominations is a list of distinct positive integers, each with "
            f"unlimited supply. Return the number of ways to reach the goal with {cap} coins. {ordering} "
            f"The empty combination reaches zero using zero coins.",
            {"PIECES": pieces, "EXACT": exact, "ORDERED": ordered}, """
            cap = PIECES
            ways = [[0] * (goal + 1) for _ in range(cap + 1)]
            ways[0][0] = 1
            if ORDERED:
                for used in range(1, cap + 1):
                    for coin in denominations:
                        for amount in range(coin, goal + 1):
                            ways[used][amount] += ways[used - 1][amount - coin]
            else:
                for coin in denominations:
                    for used in range(1, cap + 1):
                        for amount in range(coin, goal + 1):
                            ways[used][amount] += ways[used - 1][amount - coin]
            return ways[cap][goal] if EXACT else sum(row[goal] for row in ways)
            """, ("cap = PIECES", "cap = PIECES - 1"),
            [case(pieces * (number + 1), [number + 1]), case(pieces + 1, [3, 1, 2])],
            [case(7, [3, 2, 1]), case(2 * pieces, [1, 2, 3]),
             case(pieces + (0 if exact else 1), [1]), case(0, []), case(1, [2, 3])],
        )


def _paragraph_layouts() -> Iterable[Fixture]:
    # Per width, three witnesses for ties with a charged final line, ties with a
    # free final line, and an optimal layout that changes with the final-line cost.
    witnesses = {
        7: ((1, 4, 1), (1, 4, 1, 6), (2, 3, 1)),
        8: ((1, 5, 1), (2, 3, 2, 6), (2, 4, 1)),
        9: ((1, 6, 1), (3, 2, 3, 6), (2, 5, 1)),
        10: ((2, 5, 2), (4, 1, 4, 6), (2, 6, 1)),
        11: ((2, 6, 2), (5, 1, 5, 6), (3, 5, 2)),
    }
    for number, (width, free_last, longer_first) in enumerate(product(witnesses, (False, True), (False, True)), 1):
        def case(words):
            if not words:
                return (words,), []
            candidates = []
            for count in range(len(words)):
                for cuts in combinations(range(1, len(words)), count):
                    boundaries = (0, *cuts, len(words))
                    lines = [" ".join(words[a:b]) for a, b in zip(boundaries, boundaries[1:])]
                    if max(map(len, lines)) <= width:
                        cost = sum((width - len(line)) ** 2 for line in (lines[:-1] if free_last else lines))
                        key = tuple((a - b if longer_first else b - a) for a, b in zip(boundaries, boundaries[1:]))
                        candidates.append((cost, key, lines))
            return (words,), min(candidates)[2]

        charged_tie, free_tie, cost_difference = witnesses[width]
        edge_layouts = [[chr(ord("g") + index) * size for index, size in enumerate(lengths)]
                        for lengths in (free_tie if free_last else charged_tie, cost_difference)]
        final = "The final line has zero cost." if free_last else "Charge the final line in the same way."
        preference = "more" if longer_first else "fewer"
        yield _fixture(
            "paragraph-layouts", number, "layout_paragraph(words)",
            f"Words are nonempty strings without spaces and each fits on a line of width {width}. "
            f"Return a list of lines in word order, joining words with one space, with no leading or trailing spaces. "
            f"Minimize the sum of squared unused characters on each line. {final} Among equally good layouts, "
            f"choose {preference} words on the first line where their word counts differ. Return [] for no words.",
            {"WIDTH": width, "FREE_LAST": free_last, "MORE_WORDS_FIRST": longer_first}, """
            end = len(words)
            best = [None] * end + [(0, 0)]
            breaks = [0] * end
            for start in range(end - 1, -1, -1):
                length = -1
                for stop in range(start + 1, end + 1):
                    length += 1 + len(words[stop - 1])
                    if length > WIDTH:
                        break
                    if best[stop] is None:
                        continue
                    cost = 0 if FREE_LAST and stop == end else (WIDTH - length) ** 2
                    tie = -stop if MORE_WORDS_FIRST else stop
                    choice = (cost + best[stop][0], tie)
                    if best[start] is None or choice < best[start]:
                        best[start] = choice
                        breaks[start] = stop
            lines = []
            start = 0
            while start < end and breaks[start]:
                stop = breaks[start]
                lines.append(' '.join(words[start:stop]))
                start = stop
            return lines
            """, ("length > WIDTH", "length >= WIDTH"),
            [case([chr(97 + number) * width]), case(["one", "go", "red", "at", "day", "it"])],
            [case(words) for words in [*edge_layouts, ["c" * (width - 2), "x"], ["b" * (width - 1), "y"],
                                       ["an", chr(97 + number), "old", "rail", "sign"], []]],
        )


def _signal_alignment() -> Iterable[Fixture]:
    for number, (radius, squared, largest) in enumerate(product(range(1, 6), (False, True), (False, True)), 1):
        def case(left, right):
            scored = []
            for shift in range(-radius, radius + 1):
                if shift < 0:
                    pairs = list(zip(left[-shift:], right))
                else:
                    pairs = list(zip(left, right[shift:]))
                if pairs:
                    total = sum((a - b) ** 2 if squared else a != b for a, b in pairs)
                    scored.append((Fraction(total, len(pairs)), -shift if largest else shift, shift))
            return (left, right), min(scored)[2]

        loss = "squared differences" if squared else "mismatches (one for unequal readings, zero otherwise)"
        direction = "largest" if largest else "smallest"
        left = list(range(number, number + 8))
        yield _fixture(
            "signal-alignment", number, "best_shift(left, right)",
            f"The two integer lists have the same positive length. For each shift from {-radius} to {radius}, "
            f"compare left[i] with right[i + shift] wherever both indices exist. Ignore shifts with no pairs. "
            f"Return the integer shift with the lowest mean of {loss}. At equal means choose the {direction} shift.",
            {"RADIUS": radius, "SQUARED": squared, "LARGEST": largest}, """
            from fractions import Fraction

            size = len(left)
            choices = []
            bound = min(RADIUS, size - 1)
            for shift in range(-bound, bound + 1):
                start, stop = max(0, -shift), min(size, size - shift)
                differences = [left[i] - right[i + shift] for i in range(start, stop)]
                cost = sum(diff ** 2 if SQUARED else diff != 0 for diff in differences)
                choices.append((Fraction(cost, stop - start), -shift if LARGEST else shift, shift))
            return min(choices)[2]
            """, ("return min(choices)[2]", "return -min(choices)[2]"),
            [case(left, [0, *left[:-1]]), case([4] * (radius + 2), [4] * (radius + 2))],
            [case([0, 1, 4, 8, 0, 20, -3], [0, 1, -12, 2, 0, 2, 6]),
             case([number] * 7, [number] * 7),
             case([1, 4, -2, 1, 5, -2, 0], [4, -2, 1, 0, -2, 0, 9]),
             case([0, 1, 2], [4, 3, 2]), case([number], [number - 1])],
        )


def _binary_labels() -> Iterable[Fixture]:
    for number, (ones, descending, one_based) in enumerate(product(range(1, 6), (False, True), (False, True)), 1):
        base = int(one_based)

        def case(width, index):
            labels = []
            for positions in combinations(range(width), ones):
                labels.append("".join("1" if offset in positions else "0" for offset in range(width)))
            labels.sort(reverse=descending)
            rank = index - base
            return (width, index), labels[rank] if 0 <= rank < len(labels) else None

        width = 64
        positions = [(offset + 1) * width // (ones + 1) for offset in range(ones)]
        interior = "".join("1" if offset in positions else "0" for offset in range(width))
        # A preceding label first differs by having a zero at one of these ones.
        rank = sum(comb(width - position - 1, ones - offset) for offset, position in enumerate(positions))
        if descending:
            rank = comb(width, ones) - 1 - rank
        order = "descending" if descending else "ascending"
        yield _fixture(
            "binary-labels", number, "binary_label_at(width, index)",
            f"Consider strings of the given nonnegative width made of 0 and 1 with exactly {ones} ones. "
            f"Number them in {order} lexicographic order starting at index {base}. Return the string at the "
            f"given integer index, including leading zeros, or None if that index does not exist. "
            f"Support widths through 64 without enumerating all the strings.",
            {"ONES": ones, "DESCENDING": descending, "BASE": base}, """
            from math import comb

            if width < ONES:
                return None
            count = comb(width, ONES)
            rank = index - BASE
            if rank < 0 or rank >= count:
                return None
            if DESCENDING:
                rank = count - 1 - rank
            remaining = ONES
            label = []
            for positions_left in range(width - 1, -1, -1):
                with_zero = comb(positions_left, remaining)
                if rank < with_zero:
                    label.append('0')
                else:
                    label.append('1')
                    rank -= with_zero
                    remaining -= 1
            return ''.join(label)
            """, ("rank >= count", "rank >= count - 1"),
            [case(ones + 2 + number % 4, comb(ones + 2 + number % 4, ones) + base - 1), case(ones + 2, base)],
            [case(10, 1), case(ones + 5, base + number), case(ones, base),
             case(ones - 1, base), case(ones + 1, comb(ones + 1, ones) + base),
             ((width, base), "1" * ones + "0" * (width - ones) if descending else "0" * (width - ones) + "1" * ones),
             ((width, rank + base), interior)],
        )


def _bounded_routes() -> Iterable[Fixture]:
    for number, (limit, more_legs, latest) in enumerate(product(range(2, 7), (False, True), (False, True)), 1):
        def case(edges, start, target):
            found = []
            pending = [(0, (start,))]
            while pending:
                cost, path = pending.pop()
                if path[-1] == target:
                    found.append((cost, len(path), path))
                elif len(path) <= limit:
                    pending.extend((cost + weight, (*path, end)) for source, end, weight in edges if source == path[-1])
            if not found:
                return (edges, start, target), None
            rank = min((cost, -length if more_legs else length) for cost, length, _ in found)
            paths = [path for cost, length, path in found if (cost, -length if more_legs else length) == rank]
            return (edges, start, target), (rank[0], list((max if latest else min)(paths)))

        steps = "more" if more_legs else "fewer"
        name_order = "greatest" if latest else "smallest"
        chain = [(f"stop-{i}", f"stop-{i + 1}", number + i) for i in range(limit)]
        ties = [("a", "x", 1), ("x", "z", 0), ("a", "y", 0), ("y", "z", 1), ("a", "z", 1)]
        yield _fixture(
            "bounded-routes", number, "cheapest_route(edges, start, target)",
            f"Edges is a list of directed (from, to, nonnegative fee) tuples with string node names. "
            f"Find a minimum-total-fee route using at most {limit} edges. Nodes may repeat, and the route stops "
            f"at its first arrival at target. For equal fees prefer {steps} edges, then choose the lexicographically "
            f"{name_order} node sequence. Return (total fee, list of node names including both endpoints), "
            f"or None if unreachable. Starting at target is already an arrival with fee zero.",
            {"LIMIT": limit, "MORE_LEGS": more_legs, "GREATEST_PATH": latest}, """
            def better(candidate, previous):
                if previous is None:
                    return True
                cost, path = candidate
                old_cost, old_path = previous
                if cost != old_cost:
                    return cost < old_cost
                if len(path) != len(old_path):
                    return (len(path) > len(old_path)) if MORE_LEGS else (len(path) < len(old_path))
                return (path > old_path) if GREATEST_PATH else (path < old_path)

            active = {start: (0, [start])}
            best = active[start] if start == target else None
            for _ in range(LIMIT):
                next_routes = {}
                for source, end, fee in edges:
                    if source == target or source not in active:
                        continue
                    cost, path = active[source]
                    candidate = (cost + fee, [*path, end])
                    if better(candidate, next_routes.get(end)):
                        next_routes[end] = candidate
                if target in next_routes and better(next_routes[target], best):
                    best = next_routes[target]
                active = next_routes
            return best
            """, ("for _ in range(LIMIT):", "for _ in range(LIMIT - 1):"),
            [case(chain, "stop-0", f"stop-{limit}"), case(ties, "a", "z")],
            [case(ties[:-1], "a", "z"), case(ties + [("x", "x", 0)], "a", "z"),
             case(chain + [("stop-0", f"stop-{limit}", 9 * number)], "stop-0", f"stop-{limit}"),
             case(chain + [(f"stop-{limit}", "done", 1), ("stop-0", "done", 20 * number)], "stop-0", "done"),
             case([("g", "h", number)], "h", "g"), case([], "g", "g"),
             (([("a", "z", 0), ("z", "z", 0)], "a", "z"), (0, ["a", "z"]))],
        )


def _seat_allocations() -> Iterable[Fixture]:
    for number, (seats, remainders, latest) in enumerate(product((3, 4, 5, 6, 8), (False, True), (False, True)), 1):
        def case(weights):
            if not weights:
                return (weights,), []
            indices = list(range(len(weights)))
            if latest:
                indices.reverse()
            allocation = [0] * len(weights)
            if remainders:
                quotas = [Fraction(w * seats, sum(weights)) for w in weights]
                allocation = [int(quota) for quota in quotas]
                indices.sort(key=lambda i: quotas[i] - allocation[i], reverse=True)
                for i in indices[:seats - sum(allocation)]:
                    allocation[i] += 1
            else:
                # All the possible quotients form a list of competing seats.
                quotients = [(Fraction(weights[i], divisor), i) for i in indices for divisor in range(1, seats + 1)]
                quotients.sort(key=lambda row: row[0], reverse=True)
                for _, i in quotients[:seats]:
                    allocation[i] += 1
            return (weights,), allocation

        strategy = (
            "First assign each group the floor of its exact quota (seats times its weight divided by total weight). "
            "Assign remaining seats one each in descending order of the fractional part of those quotas." if remainders else
            "Assign seats one at a time. Give each next seat to the largest exact quotient of group weight "
            "divided by one plus the seats already assigned to that group."
        )
        direction = "later" if latest else "earlier"
        yield _fixture(
            "seat-allocations", number, "allocate_seats(weights)",
            f"Allocate {seats} seats among groups with positive integer weights. {strategy} For equal priorities "
            f"give preference to the {direction} group in input order. Return the list of seat counts in input order, "
            f"or [] for no groups.",
            {"SEATS": seats, "USE_REMAINDERS": remainders, "PREFER_LAST": latest}, """
            from fractions import Fraction

            if not weights:
                return []
            budget = SEATS
            sign = 1 if PREFER_LAST else -1
            if USE_REMAINDERS:
                total = sum(weights)
                counts, remainders = zip(*(divmod(weight * budget, total) for weight in weights))
                assigned = list(counts)
                priority = sorted(range(len(weights)), key=lambda i: (remainders[i], sign * i), reverse=True)
                for i in priority[:budget - sum(assigned)]:
                    assigned[i] += 1
            else:
                assigned = [0] * len(weights)
                for _ in range(budget):
                    i = max(range(len(weights)), key=lambda i: (Fraction(weights[i], 1 + assigned[i]), sign * i))
                    assigned[i] += 1
            return assigned
            """, ("budget = SEATS", "budget = SEATS - 1"),
            [case([number + 1, number + 1, number + 1]), case([seats + 1, 1])],
            [case([7] * (seats + 2)), case([1, seats + 1]), case([5, number + 1, 3, 2]),
             case([10 ** 18 + 1, 10 ** 18]), case([number]), case([])],
        )


def train_fixtures() -> Iterable[Fixture]:
    for family in (_sample_buckets, _eligibility_streaks, _stock_dispatch, _tile_pooling,
                   _polynomial_values, _score_shortlists, _coin_compositions, _paragraph_layouts,
                   _signal_alignment, _binary_labels, _bounded_routes, _seat_allocations):
        yield from family()
