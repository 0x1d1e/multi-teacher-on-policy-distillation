"""Local training fixtures, reference replay, and authenticated SWE metadata ingestion."""

from __future__ import annotations

import ast
import builtins
import hashlib
import html
import io
import json
import random
import re
import shlex
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent
from types import FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .agent import Episode, Task
    from .sandbox import Sandbox

Split = Literal["train", "dev", "test"]
SPLIT_SIZES = {"train": 48, "dev": 16, "test": 24}
CATALOGS = {"v1": SPLIT_SIZES, "v2": {"train": 240, "dev": 48, "test": 24}}
SMOKE_FILE = "smoke_test.py"


@dataclass(frozen=True)
class ReferenceAction:
    kind: Literal["read", "edit", "run", "final"]
    path: str = ""
    before: str = ""
    after: str = ""
    command: str = ""
    expect_success: bool = True


@dataclass(frozen=True)
class Fixture:
    id: str
    split: Split
    family: str
    domain: str
    prompt: str
    files: Mapping[str, str]
    public_test: str
    private_test: str = field(repr=False)
    reference_actions: tuple[ReferenceAction, ...] = field(repr=False)

    def to_task(self) -> Task:
        """Project only candidate-visible inputs into the runtime task."""
        from .agent import Task

        return Task(self.id, self.prompt, dict(self.files), self.public_test, self.domain)


def _source(text: str) -> str:
    return dedent(text).strip("\n") + "\n"


def _program(
    split: Split,
    family: str,
    domain: str,
    description: str,
    filename: str,
    before: str,
    after: str,
    imports: str,
    cases: Sequence[tuple[str, str, str]],
    *,
    files: Mapping[str, str] | None = None,
    entry: str = "",
) -> Iterable[Fixture]:
    before, after = _source(before), _source(after)
    public_test = f"python {SMOKE_FILE}"
    for number, (context, visible, private) in enumerate(cases, start=1):
        second_private_case = cases[number % len(cases)][2]
        actions = [ReferenceAction("read", path=entry or filename)]
        if domain != "coding":
            actions.append(ReferenceAction("run", command=public_test, expect_success=False))
        if entry:
            actions.append(ReferenceAction("read", path=filename))
        actions.extend((
            ReferenceAction("edit", path=filename, before=before, after=after),
            ReferenceAction("run", command=public_test),
            ReferenceAction("final"),
        ))
        yield Fixture(
            id=f"{split}-{family}-{number:02d}", split=split, family=family, domain=domain,
            prompt=f"{context} {description}",
            files={**(files or {}), filename: before, SMOKE_FILE: _source(imports) + _source(visible)},
            public_test=public_test,
            private_test=_source(imports) + _source(private) + _source(second_private_case),
            reference_actions=tuple(actions),
        )


def _workflow(
    split: Split,
    family: str,
    description: str,
    tool: str,
    code: str,
    setup: Callable[[str], tuple[Mapping[str, str], str, str, str, str]],
    variants: Sequence[str],
    *,
    mutable: Sequence[str] = (),
) -> Iterable[Fixture]:
    public_test = f"python {SMOKE_FILE}"
    for number, variant in enumerate(variants, start=1):
        files, failed_command, command, visible, private = setup(variant)
        files = dict(files)
        if code:
            files[tool] = _source(code)
        checks = ["from pathlib import Path"]
        checks.extend(f"assert Path({path!r}).read_text() == {text!r}" for path, text in files.items() if path not in mutable)
        help_command = f"python {tool} --help" if code else f"{tool} --help"
        yield Fixture(
            id=f"{split}-{family}-{number:02d}", split=split, family=family, domain="commands",
            prompt=description.format(variant=variant),
            files={**files, SMOKE_FILE: _source(visible)},
            public_test=public_test,
            private_test=_source(private) + "\n".join(checks) + "\n",
            reference_actions=(
                ReferenceAction("run", command=failed_command, expect_success=False),
                ReferenceAction("run", command=help_command),
                ReferenceAction("run", command=command),
                ReferenceAction("run", command=public_test),
                ReferenceAction("final"),
            ),
        )


def _train_fixtures() -> Iterable[Fixture]:
    yield from _program("train", "invoice", "coding",
        "Implement invoice_total(amounts) in billing.py. Amounts are decimal strings. Round each line "
        "to cents using round-half-up, then sum and return a two-decimal-place string. Credits are negative.",
        "billing.py", """
        def invoice_total(amounts):
            raise NotImplementedError
        """, """
        from decimal import Decimal, ROUND_HALF_UP


        def invoice_total(amounts):
            cent = Decimal('0.01')
            total = sum((Decimal(x).quantize(cent, rounding=ROUND_HALF_UP) for x in amounts), Decimal('0.00'))
            return f'{total:.2f}'
        """, "from billing import invoice_total", (
            ("The catering ledger bills each item independently.", "assert invoice_total(['1.005', '1.005']) == '2.02'",
             "assert invoice_total(['-1.005', '2.004', '0.006']) == '1.00'; assert invoice_total([]) == '0.00'"),
            ("The printing desk needs reproducible line totals.", "assert invoice_total(['2.995', '4.001']) == '7.00'",
             "assert invoice_total(['-2.995', '-4.005']) == '-7.01'; assert invoice_total(['0.003'] * 9) == '0.00'"),
            ("The community market records refunds as credits.", "assert invoice_total(['6.015', '-3.005']) == '3.01'",
             "assert invoice_total(['0.005'] * 13) == '0.13'; assert invoice_total(['2.005', '-2.005']) == '0.00'"),
            ("The workshop export feeds a decimal-valued accounting import.", "assert invoice_total(['-0.015', '3.000']) == '2.98'",
             "assert invoice_total(iter(['10.555', '-0.555'])) == '10.00'; assert invoice_total(['1000']) == '1000.00'"),
        ))
    yield from _program("train", "windows", "coding",
        "Implement merge_windows(windows) in windows.py. Inputs are unsorted (start, end) tuples with "
        "start <= end. Return sorted tuples, merging overlapping and touching windows without mutating the input.",
        "windows.py", """
        def merge_windows(windows):
            raise NotImplementedError
        """, """
        def merge_windows(windows):
            merged = []
            for start, end in sorted(windows):
                if merged and start <= merged[-1][1]:
                    old_start, old_end = merged[-1]
                    merged[-1] = old_start, max(old_end, end)
                else:
                    merged.append((start, end))
            return merged
        """, "from windows import merge_windows", (
            ("Consolidate telescope reservations for the observing calendar.", "assert merge_windows([(7, 10), (1, 4), (4, 8)]) == [(1, 10)]",
             "assert merge_windows([(8, 9), (-5, -1), (-4, -2), (8, 8)]) == [(-5, -1), (8, 9)]"),
            ("A library combines opening slots for its staffed rooms.", "assert merge_windows([(1, 2), (8, 9), (2, 5)]) == [(1, 5), (8, 9)]",
             "rows = [(11, 15), (2, 4), (4, 12)]\nassert merge_windows(rows) == [(2, 15)]\nassert rows == [(11, 15), (2, 4), (4, 12)]"),
            ("A theater needs a union of stage occupancy windows.", "assert merge_windows([(2, 7), (3, 4)]) == [(2, 7)]",
             "assert merge_windows([]) == []; assert merge_windows([(4, 4), (1, 2), (2, 4), (10, 12)]) == [(1, 4), (10, 12)]"),
            ("The irrigation calendar aggregates windows from separate zones.", "assert merge_windows([(4, 6), (0, 2), (2, 4)]) == [(0, 6)]",
             "assert merge_windows([(10, 11), (9, 10), (7, 8), (7, 8)]) == [(7, 8), (9, 11)]"),
        ))
    yield from _program("train", "variables", "coding",
        "Implement expand(template, values) in template.py. Replace ${NAME} placeholders for ASCII "
        "identifier names, leave missing or malformed placeholders intact, and never recursively expand inserted values.",
        "template.py", """
        def expand(template, values):
            raise NotImplementedError
        """, r"""
        import re


        def expand(template, values):
            return re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', lambda match: values.get(match[1], match[0]), template)
        """, "from template import expand", (
            ("The lab generates portable run labels from a supplied mapping.", "assert expand('${SITE}/${RUN}', {'SITE': 'ridge'}) == 'ridge/${RUN}'",
             "assert expand('${A}/${_v2}/${bad-key}', {'A': '${_v2}', '_v2': 'ok', 'bad-key': 'x'}) == '${_v2}/ok/${bad-key}'"),
            ("Museum signage templates carry optional translations.", "assert expand('${LANG}:${LANG}', {'LANG': 'ja'}) == 'ja:ja'",
             "assert expand('${_label}-${1x}-${}', {'_label': '', '1x': 'x', '': 'x'}) == '-${1x}-${}'"),
            ("The test runner builds paths without reading the process environment.", "assert expand('out/${job_1}', {'job_1': 'demo'}) == 'out/demo'",
             "assert expand('${V}${v} ${N}', {'V': '${v}', 'v': '\\\\2', 'N': '0'}) == '${v}\\\\2 0'"),
            ("Prepare the archive’s display names from in-memory settings.", "assert expand('${PREFIX} reports', {'PREFIX': ''}) == ' reports'",
             "assert expand('${X}/${élan}/${OPEN', {'X': 'end', 'élan': 'x', 'OPEN': 'x'}) == 'end/${élan}/${OPEN'"),
        ))
    yield from _program("train", "pages", "coding",
        "Implement pages(items, size) in pages.py. Yield lists of at most size from any iterable, in "
        "order, without consuming the next page early. Raise ValueError for a nonpositive size.",
        "pages.py", """
        def pages(items, size):
            raise NotImplementedError
        """, """
        from itertools import islice


        def pages(items, size):
            if size <= 0:
                raise ValueError('size must be positive')
            iterator = iter(items)
            while batch := list(islice(iterator, size)):
                yield batch
        """, "from pages import pages", (
            ("Catalog exports use bounded batches to cap memory use.", "assert list(pages(iter('abcde'), 2)) == [['a', 'b'], ['c', 'd'], ['e']]",
             "assert first(pages, count_forever(30), 3) == [30, 31, 32]\nassert list(pages([], 3)) == []"),
            ("The message spool may contain millions of records.", "assert list(pages(range(4), 4)) == [[0, 1, 2, 3]]",
             "assert first(pages, guard_after(['x', 'y']), 2) == ['x', 'y']\nassert list(pages(iter([0, 1, 2]), 2)) == [[0, 1], [2]]"),
            ("The snapshot exporter accepts one-pass record streams.", "assert list(pages(iter(range(3)), 1)) == [[0], [1], [2]]",
             "for size in (0, -2):\n    try:\n        list(pages([1], size))\n    except ValueError:\n        continue\n    raise AssertionError('invalid size accepted')"),
            ("The depot batches scanner events before uploading them.", "assert list(pages((5, 6), 10)) == [[5, 6]]",
             "assert list(pages([None, 0, None], 2)) == [[None, 0], [None]]\nassert list(pages(iter(''), 1)) == []"),
        ))
    yield from _program("train", "weekday", "coding",
        "Complete shift_weekday(name, offset) in weekday.py. Accept case-insensitive three-letter "
        "English weekday names, return the shifted three-letter name in lowercase, and raise ValueError on unknown names.",
        "weekday.py", """
        def shift_weekday(name, offset):
            raise NotImplementedError
        """, """
        DAYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')


        def shift_weekday(name, offset):
            return DAYS[(DAYS.index(name.lower()) + offset) % len(DAYS)]
        """, "from weekday import shift_weekday", (
            ("A volunteer schedule lets organizers offset weekly rotations.", "assert shift_weekday('Fri', 3) == 'mon'",
             "assert shift_weekday('THU', -16) == 'tue'\nassert shift_weekday('sun', 49) == 'sun'"),
            ("The ferry timetable is expressed in weekly offsets.", "assert shift_weekday('MON', -1) == 'sun'",
             "assert [shift_weekday('tue', i) for i in range(7)] == ['tue', 'wed', 'thu', 'fri', 'sat', 'sun', 'mon']"),
            ("The club calendar shifts recurring lesson slots during holidays.", "assert shift_weekday('sun', 8) == 'mon'",
             "assert shift_weekday('WED', -7) == 'wed'\ntry:\n    shift_weekday('wedn', 1)\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('unknown day accepted')"),
            ("Warehouse staffing plans use compact weekday codes.", "assert shift_weekday('SaT', -3) == 'wed'",
             "assert shift_weekday('mon', 365) == 'tue'\nassert shift_weekday('fri', -22) == 'thu'"),
        ))
    yield from _program("train", "adjustments", "debugging",
        "Trace report.summary through its helpers. The displayed stock count should add signed adjustments "
        "to the opening count. Preserve both the return format and the opening count for an empty ledger.",
        "lib/ledger.py", """
        def adjusted(opening, changes):
            return opening + sum(abs(change) for change in changes)
        """, """
        def adjusted(opening, changes):
            return opening + sum(changes)
        """, "from report import summary", (
            ("Returns are inflating the closing tray count.", "assert summary(10, [-3, 2]) == 'stock=9'",
             "assert summary(12, iter([-6, -7, 3])) == 'stock=2'; assert summary(4, []) == 'stock=4'"),
            ("The volunteer kiosk shows too much remaining stock after a transfer.", "assert summary(3, [-4]) == 'stock=-1'",
             "assert summary(-2, [10, -4, -3, 0]) == 'stock=1'; assert summary(13, []) == 'stock=13'"),
            ("A packing worksheet’s deductions are appearing as deliveries.", "assert summary(8, [2, -5]) == 'stock=5'",
             "assert summary(15, [5, -5, 6, -6]) == 'stock=15'; assert summary(0, (-2, -3)) == 'stock=-5'"),
            ("An inventory snapshot fails to show losses from reconciliation.", "assert summary(100, [-8, -10]) == 'stock=82'",
             "assert summary(0, [-4, 7, -3, 11]) == 'stock=11'; assert summary(-3, []) == 'stock=-3'"),
        ), files={"report.py": "from lib.ledger import adjusted\n\ndef summary(opening, changes):\n    return f'stock={adjusted(opening, changes)}'\n"}, entry="report.py")
    yield from _program("train", "cached-values", "debugging",
        "Repair repeated lookups through readings.lookup. A cached value should be returned unchanged "
        "even when it is falsey. Fetch and store only when the key is absent.",
        "store/cache.py", """
        def cached(cache, key, fetch):
            if value := cache.get(key):
                return value
            cache[key] = fetch(key)
            return cache[key]
        """, """
        def cached(cache, key, fetch):
            if key not in cache:
                cache[key] = fetch(key)
            return cache[key]
        """, "from readings import lookup", (
            ("The meter service repeatedly calls its backend for zero readings.", "assert lookup({'A': 0}, 'A', lambda key: 4) == 0",
             "cache = {}\nassert lookup(cache, 'point', returning([])) == [] and cache == {'point': []}\nassert lookup(cache, 'point', must_not_call()) == []"),
            ("A directory cache reopens files even when their cached contents are empty.", "assert lookup({'book': ''}, 'book', lambda key: 'junk') == ''",
             "cache = {'x': None}\nassert lookup(cache, 'x', must_not_call()) is None\nassert lookup(cache, 'y', returning(1)) == 1 and cache['y'] == 1"),
            ("The availability service discards its cached false results.", "assert lookup({'route': False}, 'route', lambda key: True) is False",
             "cache = {}\nassert lookup(cache, 1, returning({})) == {} and cache == {1: {}}\nassert lookup(cache, 1, must_not_call()) == {}"),
            ("The scanner backend is called again for cached blank records.", "assert lookup({2: None}, 2, lambda key: 0) is None",
             "cache = {'zero': 0, 'no': False}\nassert lookup(cache, 'zero', must_not_call()) == 0\nassert lookup(cache, 'no', must_not_call()) is False"),
        ), files={"readings.py": "from store.cache import cached\n\ndef lookup(cache, key, fetch):\n    return cached(cache, key, fetch)\n"}, entry="readings.py")
    yield from _program("train", "tree-index", "debugging",
        "Trace tree.by_parent. Adding a child to one parent should never modify another parent’s list. "
        "Keep input order within each collection and support iterable pairs.",
        "internals/index.py", """
        def index(edges):
            result = {}
            children = []
            for parent, child in edges:
                result.setdefault(parent, children).append(child)
            return result
        """, """
        def index(edges):
            result = {}
            for parent, child in edges:
                result.setdefault(parent, []).append(child)
            return result
        """, "from tree import by_parent", (
            ("The orchard browser shows branches under the wrong trees.", "assert by_parent([('oak', 1), ('elm', 2)]) == {'oak': [1], 'elm': [2]}",
             "result = by_parent(iter([(1, 'a'), (2, 'b'), (1, 'c')]))\nassert result == {1: ['a', 'c'], 2: ['b']}\nresult[2].clear(); assert result[1] == ['a', 'c']"),
            ("The organization chart repeats reports across managers.", "assert by_parent([('pat', 'sam'), ('lee', 'jo')]) == {'pat': ['sam'], 'lee': ['jo']}",
             "assert by_parent([(0, 8), (1, 2), (0, 8)]) == {0: [8, 8], 1: [2]}; assert by_parent([]) == {}"),
            ("A course browser lists unrelated lessons in every course.", "assert by_parent([('art', 2), ('math', 3), ('art', 4)]) == {'art': [2, 4], 'math': [3]}",
             "first = by_parent([(1, 2), (3, 4)])\nsecond = by_parent([(1, 7), (2, 8)])\nassert first[1] == [2] and second[2] == [8]"),
            ("The route viewer’s grouped stops have cross-route duplicates.", "assert by_parent([('N', 4), ('S', 8)]) == {'N': [4], 'S': [8]}",
             "assert by_parent((('SW', 'A'), ('NE', None), ('SW', 'B'), ('N', 'C'))) == {'SW': ['A', 'B'], 'NE': [None], 'N': ['C']}"),
        ), files={"tree.py": "from internals.index import index\n\ndef by_parent(edges):\n    return index(edges)\n"}, entry="tree.py")
    yield from _program("train", "date-filter", "debugging",
        "Follow catalog.active_rows to fix date filtering. Row dates and cutoff use M/D/YYYY. "
        "Include records dated on or after cutoff, preserve order, and leave the input records intact.",
        "filters/dates.py", """
        def from_date(rows, cutoff):
            return [row for row in rows if row['date'] >= cutoff]
        """, """
        from datetime import datetime


        def from_date(rows, cutoff):
            def parse(text):
                return datetime.strptime(text, '%m/%d/%Y').date()

            boundary = parse(cutoff)
            return [row for row in rows if parse(row['date']) >= boundary]
        """, "from catalog import active_rows", (
            ("The facility log loses November entries when opened after February.", "assert active_rows([{'date': '11/1/2025'}], '2/1/2025') == [{'date': '11/1/2025'}]",
             "rows = [{'date': '1/1/2026', 'id': 1}, {'date': '10/1/2025', 'id': 2}, {'date': '12/31/2025', 'id': 3}]\nassert active_rows(rows, '12/31/2025') == [rows[0], rows[2]] and len(rows) == 3"),
            ("A volunteer log appears to lose rows after New Year.", "assert active_rows([{'date': '1/2/2026'}], '12/30/2025') == [{'date': '1/2/2026'}]",
             "rows = [{'date': '5/10/2024'}, {'date': '05/2/2024'}, {'date': '5/2/2024'}]\nassert active_rows(iter(rows), '05/2/2024') == rows"),
            ("Seed allocation filters misbehave with mixed-length day fields.", "assert active_rows([{'date': '3/2/2025'}], '3/11/2025') == []",
             "rows = [{'date': '3/1/2024'}, {'date': '2/28/2024'}, {'date': '2/29/2024'}]\nassert active_rows(rows, '2/29/2024') == [rows[0], rows[2]]"),
            ("Some booking entries disappear when the cutoff is in September.", "assert active_rows([{'date': '10/5/2024'}], '9/1/2024') == [{'date': '10/5/2024'}]",
             "rows = [{'date': '01/2/2025', 'name': 'later'}, {'date': '9/2/2024', 'name': 'earlier'}]\nassert active_rows(rows, '1/02/2025') == [rows[0]]"),
        ), files={"catalog.py": "from filters.dates import from_date\n\ndef active_rows(rows, cutoff):\n    return from_date(rows, cutoff)\n"}, entry="catalog.py")
    yield from _archive_fixtures()
    yield from _export_fixtures()
    yield from _quality_fixtures()


def _archive_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        entries = {f"{variant}-02.txt": f"{variant} second\n", f"{variant}-01.txt": f"{variant} first\n"}
        expected = "".join(entries[name] for name in sorted(entries))
        files = {f"chapters/{name}": value for name, value in entries.items()}
        files["chapters/draft.tmp"] = "draft\n"
        visible = "from pathlib import Path\nassert Path('build/packet.txt').read_text().startswith(" + repr(f"{variant} first\n") + ")"
        private = f"from pathlib import Path\nassert Path('build/packet.txt').read_text() == {expected!r}"
        return files, "python assemble.py --source chapters", "python assemble.py chapters --output build/packet.txt", visible, private

    yield from _workflow("train", "packet", "Assemble the {variant} text packet from chapters/. The old invocation used "
        "`--source` and now fails. Use assemble.py to produce build/packet.txt from the text chapters in filename order.",
        "assemble.py", """
        import argparse
        from pathlib import Path

        parser = argparse.ArgumentParser(description='Join ordered .txt chapters into a packet')
        parser.add_argument('directory', type=Path)
        parser.add_argument('--output', required=True, type=Path)
        args = parser.parse_args()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(''.join(path.read_text() for path in sorted(args.directory.glob('*.txt'))))
        """, setup, ("rivers", "gardens", "kilns", "galleries"))


def _export_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        source = "\n".join(json.dumps(row) for row in (
            {"channel": variant, "units": 4}, {"channel": "other", "units": 9},
            {"channel": variant, "units": 0}, {"channel": variant, "units": 7},
        )) + "\n"
        visible = "import csv\nwith open('results.csv') as file:\n    assert next(csv.reader(file)) == ['units']"
        private = "import csv\nwith open('results.csv') as file:\n    assert list(csv.DictReader(file)) == [{'units': '4'}, {'units': '0'}, {'units': '7'}]"
        return {"records.jsonl": source}, f"python export.py {variant} records.jsonl", (
            f"python export.py records.jsonl --channel {variant} > results.csv"
        ), visible, private

    yield from _workflow("train", "export", "Export the {variant} channel from records.jsonl to results.csv using export.py. "
        "The note ‘python export.py {variant} records.jsonl’ is stale. The script writes CSV to standard output.",
        "export.py", """
        import argparse
        import csv
        import json
        import sys

        parser = argparse.ArgumentParser(description='Filter JSON Lines and write unit counts as CSV')
        parser.add_argument('input', type=argparse.FileType('r'))
        parser.add_argument('--channel', required=True)
        args = parser.parse_args()
        writer = csv.writer(sys.stdout)
        writer.writerow(['units'])
        for line in args.input:
            record = json.loads(line)
            if record['channel'] == args.channel:
                writer.writerow([record['units']])
        """, setup, ("science", "parts", "trail", "loans"))


def _quality_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        files = {
            "plan.json": json.dumps({"section": variant, "samples": [5, 0, 3]}, indent=2) + "\n",
            "incoming/notes.txt": f"Notes for {variant}\n",
        }
        visible = "import json\nfrom pathlib import Path\nassert 'section' in json.loads(Path('check.json').read_text())"
        private = f"import json\nfrom pathlib import Path\nassert json.loads(Path('check.json').read_text()) == {{'section': {variant!r}, 'count': 3, 'units': 8}}"
        return files, "python audit.py incoming/notes.txt", "python audit.py plan.json --report check.json", visible, private

    yield from _workflow("train", "quality", "Produce check.json for the {variant} sampling plan using audit.py. The handwritten "
        "check points to incoming/notes.txt, which the tool rejects. Use plan.json and preserve both inputs.",
        "audit.py", """
        import argparse
        import json
        from pathlib import Path

        parser = argparse.ArgumentParser(description='Audit a JSON sampling plan')
        parser.add_argument('plan', type=Path)
        parser.add_argument('--report', type=Path, default=Path('audit.json'))
        args = parser.parse_args()
        plan = json.loads(args.plan.read_text())
        args.report.write_text(json.dumps({
            'section': plan['section'], 'count': len(plan['samples']), 'units': sum(plan['samples']),
        }))
        """, setup, ("north", "annex", "street", "terminal"))


def _dev_fixtures() -> Iterable[Fixture]:
    yield from _program("dev", "slugs", "coding",
        "Implement slugs(labels) in links.py. Lowercase labels, collapse each run of non-ASCII-alphanumeric "
        "characters to '-', trim outer '-', and use 'item' for empty slugs. For a collision use the first free "
        "suffix starting at '-2', considering every slug already emitted.",
        "links.py", """
        def slugs(labels):
            raise NotImplementedError
        """, """
        import re


        def slugs(labels):
            used = set()
            result = []
            for label in labels:
                base = re.sub('[^a-z0-9]+', '-', label.lower()).strip('-') or 'item'
                slug = base
                number = 2
                while slug in used:
                    slug = f'{base}-{number}'
                    number += 1
                used.add(slug)
                result.append(slug)
            return result
        """, "from links import slugs", (
            ("The exhibit directory needs unique anchors.", "assert slugs(['New Hall', 'NEW hall']) == ['new-hall', 'new-hall-2']",
             "assert slugs(['Box-2', 'Box', 'Box', 'Box-3', '!!!']) == ['box-2', 'box', 'box-3', 'box-3-2', 'item']"),
            ("A sailing program uses navigation slugs for session labels.", "assert slugs([' Boat * A ', 'Boat A']) == ['boat-a', 'boat-a-2']",
             "assert slugs(['?', '', 'item', 'A  /  7']) == ['item', 'item-2', 'item-3', 'a-7']"),
            ("The lesson directory mixes links from several source lists.", "assert slugs(['R & D', 'r-d']) == ['r-d', 'r-d-2']",
             "assert slugs(iter([' North/West ', 'north-west-2', 'north west', 'NAÏVE'])) == ['north-west', 'north-west-2', 'north-west-3', 'na-ve']"),
            ("The resource guide needs stable section IDs in display order.", "assert slugs(['!', ' ', 'Howdy.']) == ['item', 'item-2', 'howdy']",
             "assert slugs(['a-3', 'a', 'A', 'A', 'A-2']) == ['a-3', 'a', 'a-2', 'a-4', 'a-2-2']"),
        ))
    yield from _program("dev", "renewals", "debugging",
        "Follow plans.renew to fix the renewal date. It should advance exactly one calendar month, "
        "clamping the day only when the target month has fewer days. Dates are datetime.date values.",
        "calendar_ops/month.py", """
        from datetime import timedelta


        def advance(date):
            return date + timedelta(days=30)
        """, """
        from calendar import monthrange


        def advance(date):
            year = date.year + (date.month == 12)
            month = date.month % 12 + 1
            return date.replace(year=year, month=month, day=min(date.day, monthrange(year, month)[1]))
        """, "from datetime import date\nfrom plans import renew", (
            ("A January registration is renewed into March by mistake.", "assert renew(date(2024, 1, 31)) == date(2024, 2, 29)",
             "assert renew(date(2025, 1, 30)) == date(2025, 2, 28); assert renew(date(2024, 12, 31)) == date(2025, 1, 31)"),
            ("The marina sees shifted renewals around long months.", "assert renew(date(2025, 5, 12)) == date(2025, 6, 12)",
             "assert renew(date(2024, 2, 29)) == date(2024, 3, 29); assert renew(date(2025, 8, 31)) == date(2025, 9, 30)"),
            ("The reading club needs renewal dates calculated by the calendar.", "assert renew(date(2024, 2, 15)) == date(2024, 3, 15)",
             "assert renew(date(2025, 12, 12)) == date(2026, 1, 12); assert renew(date(2024, 3, 31)) == date(2024, 4, 30)"),
            ("A membership confirmation shows tomorrow’s date after a year boundary.", "assert renew(date(2024, 12, 1)) == date(2025, 1, 1)",
             "assert renew(date(2000, 1, 31)) == date(2000, 2, 29); assert renew(date(2100, 1, 31)) == date(2100, 2, 28)"),
        ), files={"plans.py": "from calendar_ops.month import advance\n\ndef renew(date):\n    return advance(date)\n"}, entry="plans.py")
    yield from _program("dev", "quoted-csv", "debugging",
        "Follow roster.display_names(text) to fix the header-based CSV reader. Parse comma-separated input "
        "with standard CSV quoting, including embedded commas, quotes, and newlines. Return the name column in row order.",
        "ingest/roster_rows.py", """
        def read_rows(text):
            header, *lines = text.splitlines()
            return [dict(zip(header.split(','), line.split(','))) for line in lines]
        """, """
        from csv import DictReader
        from io import StringIO


        def read_rows(text):
            return list(DictReader(StringIO(text, newline='')))
        """, "from roster import display_names", (
            ("The conference roster truncates names that contain commas.", "assert display_names('name,id\\n\"Doe, Jane\",1\\n') == ['Doe, Jane']",
             "assert display_names('id,name\\n1,\"A\"\"B\"\\n2,\"first\\nsecond\"\\n') == ['A\"B', 'first\\nsecond']"),
            ("The fair sees quote characters incorrectly displayed on badges.", "assert display_names('id,name\\n1,\"Ada \"\"Ace\"\"\"') == ['Ada \"Ace\"']",
             "assert display_names('name,id\\r\\n\"Choi, Hana\",2\\r\\nLee,3\\r\\n') == ['Choi, Hana', 'Lee']; assert display_names('name,id\\n') == []"),
            ("The stage roster consumes names split across quoted lines.", "assert display_names('name,role\\n\"A\\nB\",host\\n') == ['A\\nB']",
             "assert display_names('role,name\\r\\ncrew,\"One, Two\"\\r\\nlead,Three') == ['One, Two', 'Three']"),
            ("The workshop imports names with punctuation from a spreadsheet.", "assert display_names('team,name\\nred,\"One, Two\"\\n') == ['One, Two']",
             "assert display_names('name,note\\n\"S \"\"J\"\"\",\"one,two\"\\n\"\",blank') == ['S \"J\"', '']"),
        ), files={"roster.py": "from ingest.roster_rows import read_rows\n\ndef display_names(text):\n    return [row['name'] for row in read_rows(text)]\n"}, entry="roster.py")
    yield from _feature_flag_fixtures()


def _feature_flag_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        config = {"schema": 2, "features": {variant: False, "summary": True}, "metadata": {"team": "ops"}}
        files = {"settings.json": json.dumps(config, indent=2) + "\n"}
        visible = f"import json\nfrom pathlib import Path\nassert json.loads(Path('settings.json').read_text())['features'][{variant!r}] is True"
        config["features"][variant] = True
        private = f"import json\nfrom pathlib import Path\nassert json.loads(Path('settings.json').read_text()) == {config!r}"
        return files, f"python features.py --enable {variant}", f"python features.py settings.json set {variant} on", visible, private

    yield from _workflow("dev", "feature-flag", "Enable the {variant} feature in settings.json with features.py. The previous "
        "`--enable` command is obsolete. Keep the other features and metadata.", "features.py", """
        import argparse
        import json
        from pathlib import Path

        parser = argparse.ArgumentParser(description='Usage: features.py SETTINGS set NAME on|off')
        parser.add_argument('settings', type=Path)
        parser.add_argument('operation', choices=['set'])
        parser.add_argument('name')
        parser.add_argument('value', choices=['on', 'off'])
        args = parser.parse_args()
        config = json.loads(args.settings.read_text())
        if args.name not in config['features']:
            parser.error('unknown feature')
        config['features'][args.name] = args.value == 'on'
        args.settings.write_text(json.dumps(config, indent=2) + '\\n')
        """, setup, ("previews", "captions", "backfills", "labels"), mutable=("settings.json",))


def _dev_fixtures_v2() -> Iterable[Fixture]:
    yield from _dev_fixtures()
    yield from _program("dev", "roman-labels", "coding",
        "Implement roman(number) in roman.py. For integers from 1 to 3999, return the uppercase Roman numeral "
        "using standard subtractive pairs IV, IX, XL, XC, CD, and CM. Raise ValueError outside this range.",
        "roman.py", """
        def roman(number):
            raise NotImplementedError
        """, """
        def roman(number):
            if not 1 <= number <= 3999:
                raise ValueError('number out of range')
            numerals = (
                (1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'),
                (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'),
            )
            parts = []
            for value, letters in numerals:
                count, number = divmod(number, value)
                parts.append(letters * count)
            return ''.join(parts)
        """, "from roman import roman", (
            ("The history exhibit prints Roman numerals on display labels.", "assert roman(49) == 'XLIX'",
             "assert roman(1) == 'I'\nassert roman(3999) == 'MMMCMXCIX'"),
            ("A book designer needs Roman chapter numbers for an appendix.", "assert roman(14) == 'XIV'",
             "assert roman(444) == 'CDXLIV'\nassert roman(3888) == 'MMMDCCCLXXXVIII'"),
            ("The theater program labels acts with Roman numerals.", "assert roman(24) == 'XXIV'",
             "for number in (0, -1, 4000):\n    try:\n        roman(number)\n    except ValueError:\n        continue\n    raise AssertionError('out-of-range numeral accepted')"),
            ("The library adds Roman volume numbers to its restored catalog.", "assert roman(99) == 'XCIX'",
             "assert roman(1909) == 'MCMIX'\nassert roman(2000) == 'MM'"),
        ))
    yield from _program("dev", "delimiters", "coding",
        "Implement balanced(text) in delimiters.py. Return True if every (), [], and {} pair is correctly "
        "nested and closed. Ignore every other character and treat empty text as balanced.",
        "delimiters.py", """
        def balanced(text):
            raise NotImplementedError
        """, """
        def balanced(text):
            pairs = {')': '(', ']': '[', '}': '{'}
            openings = set(pairs.values())
            stack = []
            for char in text:
                if char in openings:
                    stack.append(char)
                elif char in pairs and (not stack or stack.pop() != pairs[char]):
                    return False
            return not stack
        """, "from delimiters import balanced", (
            ("A worksheet editor checks bracket nesting as formulas are typed.", "assert balanced('rate * ([n] + {m})') is True",
             "assert balanced('([)]') is False\nassert balanced('') is True"),
            ("A typesetting tool validates bracketed annotations.", "assert balanced('Title {draft [v2]}') is True",
             "assert balanced('{ready} ]') is False\nassert balanced('日本語（注）') is True"),
            ("An inventory editor warns about crossed delimiters in product notes.", "assert balanced('[part (red])') is False",
             "assert balanced('(((())))[]{}') is True\nassert balanced(')(') is False"),
            ("A survey tool validates the markup in question templates.", "assert balanced('Ask {for [choice]') is False",
             "assert balanced('no delimiters!') is True\nassert balanced('[(text)]{[next]}(') is False"),
        ))
    yield from _program("dev", "run-length", "coding",
        "Implement encode(text) and decode(runs) in run_length.py. Encode consecutive equal Unicode characters as "
        "a list of (character, count) tuples in order. Decode any iterable of such tuples with positive counts "
        "to a string. Empty input produces an empty result.",
        "run_length.py", """
        def encode(text):
            raise NotImplementedError


        def decode(runs):
            raise NotImplementedError
        """, """
        from itertools import groupby


        def encode(text):
            return [(char, sum(1 for _ in run)) for char, run in groupby(text)]


        def decode(runs):
            return ''.join(char * count for char, count in runs)
        """, "from run_length import encode, decode", (
            ("A pixel-art editor compresses palette characters along a row.", "assert encode('rrgggr') == [('r', 2), ('g', 3), ('r', 1)]",
             "assert encode('') == []\nassert decode([]) == ''\nassert decode([('x', 12)]) == 'xxxxxxxxxxxx'"),
            ("A puzzle publisher compresses runs in text grids.", "assert decode([('#', 2), ('.', 3)]) == '##...'",
             "assert encode('雪雪雨雪') == [('雪', 2), ('雨', 1), ('雪', 1)]\nassert decode(iter([('雪', 2), ('雨', 1)])) == '雪雪雨'"),
            ("A music catalog uses runs of characters to store rhythmic patterns.", "assert encode('11211') == [('1', 2), ('2', 1), ('1', 2)]",
             "assert encode('   a a') == [(' ', 3), ('a', 1), (' ', 1), ('a', 1)]\nassert decode([('a', 2), ('a', 1)]) == 'aaa'"),
            ("A transcript renderer expands repeated spacing characters.", "assert decode([(' ', 4), ('x', 1)]) == '    x'",
             "assert decode(encode('aa\\n\\nbb☃☃a')) == 'aa\\n\\nbb☃☃a'\nassert encode('abca') == [('a', 1), ('b', 1), ('c', 1), ('a', 1)]"),
        ))
    yield from _program("dev", "spiral-grid", "coding",
        "Implement spiral(grid) in spiral.py. For a rectangular list of rows, return the values in clockwise "
        "spiral order from the top left, starting to the right. Return [] when there are no cells, and leave the grid intact.",
        "spiral.py", """
        def spiral(grid):
            raise NotImplementedError
        """, """
        def spiral(grid):
            result = []
            if not grid:
                return result
            top, bottom = 0, len(grid) - 1
            left, right = 0, len(grid[0]) - 1
            while top <= bottom and left <= right:
                result.extend(grid[top][left:right + 1])
                top += 1
                for row in range(top, bottom + 1):
                    result.append(grid[row][right])
                right -= 1
                if top <= bottom:
                    result.extend(reversed(grid[bottom][left:right + 1]))
                    bottom -= 1
                if left <= right:
                    for row in range(bottom, top - 1, -1):
                        result.append(grid[row][left])
                    left += 1
            return result
        """, "from spiral import spiral", (
            ("A museum guide numbers cases along an inward walking route.", "assert spiral([[1, 2], [3, 4]]) == [1, 2, 4, 3]",
             "grid = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]\nassert spiral(grid) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\nassert grid == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]"),
            ("A greenhouse controller scans each sensor row in a clockwise sweep.", "assert spiral([[1, 2, 3], [4, 5, 6]]) == [1, 2, 3, 6, 5, 4]",
             "assert spiral([[0], [1], [2]]) == [0, 1, 2]\nassert spiral([[], []]) == []"),
            ("A classroom animation traces the outer cards before the inner cards.", "assert spiral([['a', 'b', 'c', 'd']]) == ['a', 'b', 'c', 'd']",
             "assert spiral([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]"),
            ("An inspection checklist follows the perimeter of stacked trays before moving inward.", "assert spiral([[1, 2], [3, 4], [5, 6]]) == [1, 2, 4, 6, 5, 3]",
             "assert spiral([]) == []\nassert spiral([[None]]) == [None]\nassert spiral([[1, 2, 1], [2, 1, 2]]) == [1, 2, 1, 2, 1, 2]"),
        ))
    yield from _program("dev", "first-match", "debugging",
        "Trace lookup.find_first(values, target) through its helper. Given a sorted list, return the first index "
        "of target in logarithmic time, or -1 when it is absent. Leave the list intact.",
        "search/bounds.py", """
        from bisect import bisect_right


        def first_index(values, target):
            index = bisect_right(values, target) - 1
            return index if index >= 0 and values[index] == target else -1
        """, """
        from bisect import bisect_left


        def first_index(values, target):
            index = bisect_left(values, target)
            return index if index < len(values) and values[index] == target else -1
        """, "from lookup import find_first", (
            ("The booking viewer opens on the last entry sharing a start time.", "assert find_first([10, 10, 20], 10) == 0",
             "assert find_first([1, 2, 4], 3) == -1\nassert find_first([], 3) == -1"),
            ("A scan history should jump to the earliest record of a repeated batch number.", "assert find_first([1, 2, 2, 2, 5], 2) == 1",
             "values = [-6, -1, -1, 2]\nassert find_first(values, -1) == 1\nassert values == [-6, -1, -1, 2]\nassert find_first(values, 20) == -1"),
            ("A media browser highlights the last frame with a shared timecode instead of the first.", "assert find_first([0, 3, 6, 6], 6) == 2",
             "assert find_first([7] * 100, 7) == 0\nassert find_first([7], 6) == -1"),
            ("A sorted subject index skips earlier records for a repeated code.", "assert find_first(['AA', 'BX', 'BX', 'CZ'], 'BX') == 1",
             "assert find_first(['A'], 'A') == 0\nassert find_first(['A', 'Z'], 'B') == -1"),
        ), files={"lookup.py": "from search.bounds import first_index\n\ndef find_first(values, target):\n    return first_index(values, target)\n"}, entry="lookup.py")
    yield from _program("dev", "namespace-rules", "debugging",
        "Repair routing.policy_for(topic, rules). Topics and rule keys are nonempty dot-separated strings. "
        "Choose the most specific matching key, where a key matches the whole topic or a prefix ending at "
        "a dot boundary. Return its policy, or None when no rule matches.",
        "policies/topics.py", """
        def resolve(topic, rules):
            for prefix, policy in rules.items():
                if topic.startswith(prefix):
                    return policy
            return None
        """, """
        def resolve(topic, rules):
            match = max(
                (key for key in rules if topic == key or topic.startswith(key + '.')),
                key=len, default=None,
            )
            return rules[match] if match is not None else None
        """, "from routing import policy_for", (
            ("The archive assigns its photography policy to unrelated photocopy records.", "assert policy_for('photocopy.new', {'photo': 'review'}) is None",
             "assert policy_for('photo.raw.upload', {'photo': 'review', 'photo.raw': 'hold'}) == 'hold'\nassert policy_for('photo', {'photo': 'review'}) == 'review'"),
            ("A lecture catalog ignores overrides for recorded sessions.", "assert policy_for('talk.recorded', {'talk': 'open', 'talk.recorded': 'staff'}) == 'staff'",
             "assert policy_for('talk.recorded', {'talk.recorded.extra': 'staff', 'talk': ''}) == ''\nassert policy_for('talk', {}) is None"),
            ("A library notification queue chooses a broad category before checking branch rules.", "assert policy_for('loans.west.overdue', {'loans': 'daily', 'loans.west': 'hourly'}) == 'hourly'",
             "assert policy_for('loans.westend', {'loans.west': 'hourly', 'loans': 'daily'}) == 'daily'\nassert policy_for('Loans.west', {'loans': 'daily'}) is None"),
            ("A field survey assigns extra review to revisions in one region.", "assert policy_for('survey.east.revision', {'survey': 1, 'survey.east': 0}) == 0",
             "rules = {'survey.east.region': 'local', 'survey': 'general', 'survey.east': 'region'}\nassert policy_for('survey.east.region.raw', rules) == 'local'\nassert policy_for('survey.east.region2', rules) == 'region'"),
        ), files={"routing.py": "from policies.topics import resolve\n\ndef policy_for(topic, rules):\n    return resolve(topic, rules)\n"}, entry="routing.py")
    yield from _tree_inventory_fixtures()
    yield from _crew_schedule_fixtures()


def _tree_inventory_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        files = {
            f"docs/{variant}/start.md": "Getting started\n",
            f"docs/{variant}/examples/sample.md": "Sample walkthrough\n",
            f"docs/{variant}/examples/drafts/scratch.md": "Draft example\n",
            "docs/drafts/outline.md": "Draft outline\n",
            "docs/overview.md": "Overview\n",
            "docs/images/credits.txt": "Credits\n",
        }
        first = f"docs/{variant}/examples/sample.md"
        expected = f"{first}\ndocs/{variant}/start.md\ndocs/overview.md\n"
        visible = f"from pathlib import Path\nassert Path('index.txt').read_text().splitlines()[0] == {first!r}"
        private = f"from pathlib import Path\nassert Path('index.txt').read_text() == {expected!r}"
        return (files, "find docs --include '*.md'", "find docs -type f -name '*.md' ! -path '*/drafts/*' | sort > index.txt",
                visible, private)

    yield from _workflow("dev", "tree-inventory", "The {variant} documentation needs a publication index. Use GNU find "
        "to write the paths of all Markdown files (*.md) under docs/ to index.txt, one path per line in sorted order. "
        "Exclude files anywhere inside a drafts directory. The old `--include` argument fails.",
        "find", "", setup, ("atlas", "catalog", "handbook", "manual"))


def _crew_schedule_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        files = {
            "assignments.txt": f"A1 {variant}\nA3 {variant}-late\nB2 workshop\n",
            "crews.txt": "A1 robin\nB2 heron\nC4 kestrel\n",
        }
        first = f"A1 {variant} robin"
        expected = f"{first}\nA3 {variant}-late unassigned\nB2 workshop heron\n"
        visible = f"from pathlib import Path\nassert Path('schedule.txt').read_text().splitlines()[0] == {first!r}"
        private = f"from pathlib import Path\nassert Path('schedule.txt').read_text() == {expected!r}"
        return (files, "join --left assignments.txt crews.txt",
                "join -a 1 -e unassigned -o 1.1,1.2,2.2 assignments.txt crews.txt > schedule.txt", visible, private)

    yield from _workflow("dev", "crew-schedule", "Build the {variant} crew schedule in schedule.txt with GNU join. "
        "Both space-delimited inputs are sorted by shift ID in the first field. Keep every row from assignments.txt "
        "and output shift ID, duty, and crew in that order, separated by single spaces. Use 'unassigned' when "
        "crews.txt has no match. The old `--left` option fails.",
        "join", "", setup, ("cleanup", "lighting", "setup", "sound"))


def _test_fixtures() -> Iterable[Fixture]:
    yield from _program("test", "prerequisites", "coding",
        "Implement plan(graph) in buildplan.py. The mapping gives ordered prerequisites for each job. "
        "Use depth-first traversal in mapping and prerequisite order, emit each job once after its prerequisites, "
        "and raise ValueError on a cycle. Jobs missing from the mapping have no prerequisites.",
        "buildplan.py", """
        def plan(graph):
            raise NotImplementedError
        """, """
        def plan(graph):
            active = set()
            done = set()
            result = []

            def visit(job):
                if job in done:
                    return
                if job in active:
                    raise ValueError(f'cycle at {job}')
                active.add(job)
                for requirement in graph.get(job, ()):
                    visit(requirement)
                active.remove(job)
                done.add(job)
                result.append(job)

            for job in graph:
                visit(job)
            return result
        """, "from buildplan import plan", (
            ("The studio schedules render jobs against shared media prep.", "assert plan({'render': ['audio', 'plates'], 'plates': ['audio']}) == ['audio', 'plates', 'render']",
             "assert plan({'copy': ['crop', 'raw'], 'crop': ['raw'], 'thumb': ['crop']}) == ['raw', 'crop', 'copy', 'thumb']; assert plan({}) == []"),
            ("A workshop needs a deterministic operation order.", "assert plan({'paint': ['prime'], 'pack': ['paint']}) == ['prime', 'paint', 'pack']",
             "try:\n    plan({'drill': ['measure'], 'measure': ['cut'], 'cut': ['drill']})\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('cycle accepted')"),
            ("The library export has extraction and validation prerequisites.", "assert plan({'release': ['verify', 'extract'], 'verify': ['extract']}) == ['extract', 'verify', 'release']",
             "assert plan({'title': [], 'full': ['scan', 'ocr', 'scan'], 'ocr': ['scan'], 'brief': ['ocr']}) == ['title', 'scan', 'ocr', 'full', 'brief']"),
            ("The game playtest deploy orders build and asset tasks.", "assert plan({'deploy': ['sprites', 'engine'], 'engine': ['sprites']}) == ['sprites', 'engine', 'deploy']",
             "assert plan({'a': ['c', 'b'], 'b': ['d'], 'z': []}) == ['c', 'd', 'b', 'a', 'z']\ntry:\n    plan({'loop': ['loop']})\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('self-cycle accepted')"),
        ))
    yield from _program("test", "form-values", "coding",
        "Implement values(query, key) in form.py for an application/x-www-form-urlencoded query string. "
        "Use UTF-8 URL decoding, apply '+' decoding, keep blank and repeated values in order, and return [] for absent keys.",
        "form.py", """
        def values(query, key):
            raise NotImplementedError
        """, """
        from urllib.parse import parse_qsl


        def values(query, key):
            return [value for name, value in parse_qsl(query, keep_blank_values=True) if name == key]
        """, "from form import values", (
            ("A search page submits filters with the same field name.", "assert values('tag=blue&tag=red', 'tag') == ['blue', 'red']",
             "assert values('a%20b=%E2%98%83&a+b=&a+b=A%2BB', 'a b') == ['☃', '', 'A+B']; assert values('tag=1', 'tags') == []"),
            ("An event signup form preserves empty dietary notes.", "assert values('note=&note=nut+free', 'note') == ['', 'nut free']",
             "assert values('n%6Fte=space%26time&note=%3D&note', 'note') == ['space&time', '=', '']"),
            ("The reporting tool restores filters from signed links.", "assert values('region=New+York&x=0', 'region') == ['New York']",
             "assert values('code=%2B&code=a%3Db&code=0&Code=9', 'code') == ['+', 'a=b', '0']"),
            ("A booking screen allows multiple pickup locations.", "assert values('pick=A&pick=B&drop=C', 'pick') == ['A', 'B']",
             "assert values('pick=%E6%9D%B1%E4%BA%AC&pick=A%2FB&pick=', 'pick') == ['東京', 'A/B', '']; assert values('', 'pick') == []"),
        ))
    yield from _program("test", "timestamps", "debugging",
        "Trace dispatch.elapsed_minutes. The inputs are offset-aware ISO 8601 datetimes. Return their signed difference "
        "in minutes as a float, including fractional minutes, and account for offset changes and date boundaries.",
        "dispatch_core/time_math.py", """
        from datetime import datetime


        def minutes(start, end):
            first = datetime.fromisoformat(start).replace(tzinfo=None)
            last = datetime.fromisoformat(end).replace(tzinfo=None)
            return (last - first).total_seconds() / 60
        """, """
        from datetime import datetime


        def minutes(start, end):
            first = datetime.fromisoformat(start)
            last = datetime.fromisoformat(end)
            return (last - first).total_seconds() / 60
        """, "from dispatch import elapsed_minutes", (
            ("A rail dispatch log reports a jump during a shift change.", "assert elapsed_minutes('2024-10-27T01:50+02:00', '2024-10-27T02:10+01:00') == 80.0",
             "assert elapsed_minutes('2024-12-31T23:59:30+00:00', '2025-01-01T02:00+02:00') == .5; assert elapsed_minutes('2025-01-01T12:00+02:00', '2025-01-01T09:30+00:00') == -30.0"),
            ("A support handoff arrives from a different UTC offset.", "assert elapsed_minutes('2025-05-01T07:00+00:00', '2025-05-01T09:20+02:00') == 20.0",
             "assert elapsed_minutes('2025-05-01T11:30-05:30', '2025-05-01T17:00+00:00') == 0.0; assert elapsed_minutes('2025-05-01T11:30:15-05:30', '2025-05-01T17:00+00:00') == -.25"),
            ("The cross-region courier dashboard reports too much delivery time.", "assert elapsed_minutes('2025-06-01T13:00+02:00', '2025-06-01T15:00+03:00') == 60.0",
             "assert elapsed_minutes('2025-06-01T23:58-05:00', '2025-06-02T05:02Z') == 4.0; assert elapsed_minutes('2025-06-01T13:00:45Z', '2025-06-01T14:00+01:00') == -.75"),
            ("Overnight alerts appear to have been open for hours longer than expected.", "assert elapsed_minutes('2025-01-31T23:30-04:00', '2025-02-01T04:00Z') == 30.0",
             "assert elapsed_minutes('2025-01-31T23:00-03:30', '2025-02-01T08:01+05:30') == 1.0; assert elapsed_minutes('2025-02-01T00:00Z', '2025-02-01T00:00:15Z') == .25"),
        ), files={"dispatch.py": "from dispatch_core.time_math import minutes\n\ndef elapsed_minutes(start, end):\n    return minutes(start, end)\n"}, entry="dispatch.py")
    yield from _program("test", "histogram", "debugging",
        "Repair `python histogram.py INPUT` so it prints `label<TAB>count` lines sorted by descending count, "
        "then label ascending on ties. Ignore blank lines, trim whitespace on labels, and keep labels case-sensitive.",
        "stats/histogram_counts.py", """
        from collections import Counter


        def ordered(lines):
            counts = Counter(lines)
            return sorted(counts.items(), key=lambda item: item[1])
        """, """
        from collections import Counter


        def ordered(lines):
            counts = Counter(value for line in lines if (value := line.strip()))
            return sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        """, """
        from pathlib import Path
        from subprocess import check_output

        def render(text):
            path = Path('sample.txt')
            path.write_text(text)
            return check_output(['python', 'histogram.py', str(path)], text=True)
        """, (
            ("The reading room count report puts the least frequent label at the top.", "assert render('red\\nblue\\nred\\n') == 'red\\t2\\nblue\\t1\\n'",
             "assert render(' Z \\nA\\n\\nZ\\n A\\na\\n') == 'A\\t2\\nZ\\t2\\na\\t1\\n'; assert render('\\n  \\n') == ''"),
            ("The inventory histogram displays blank and whitespace-only labels.", "assert render('   \\ncase\\ncase\\n') == 'case\\t2\\n'",
             "assert render('low\\n Up\\n Up \\nlow\\nUp\\n') == 'Up\\t3\\nlow\\t2\\n'"),
            ("The dispatch histogram changes tied labels when input order changes.", "assert render('z\\na\\n') == 'a\\t1\\nz\\t1\\n'",
             "assert render('beta\\nALPHA\\n beta\\n alpha \\nALPHA\\nalpha\\nx\\n') == 'ALPHA\\t2\\nalpha\\t2\\nbeta\\t2\\nx\\t1\\n'"),
            ("The workshop counts category labels from a pasted list.", "assert render('  Saw \\nSaw\\nFile\\n') == 'Saw\\t2\\nFile\\t1\\n'",
             "assert render(' X \\n x\\nx\\n\\t\\n X\\nV\\n') == 'X\\t2\\nx\\t2\\nV\\t1\\n'; assert render('y') == 'y\\t1\\n'"),
        ), files={"histogram.py": _source("""
        import sys
        from stats.histogram_counts import ordered

        with open(sys.argv[1]) as stream:
            for label, count in ordered(stream):
                print(f'{label}\\t{count}')
        """)}, entry="histogram.py")
    yield from _manifest_fixtures()
    yield from _replay_fixtures()


def _manifest_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        files = {f"release/{variant}.md": f"Notes for {variant}\n", "release/version.txt": "1.2.3\n", "unreleased.txt": "work in progress\n"}
        expected = "".join(f"{hashlib.sha256(files[name].encode()).hexdigest()}  {name}\n" for name in sorted(files) if name.startswith("release/"))
        visible = f"from pathlib import Path\nassert 'release/{variant}.md' in Path('SHA256SUMS').read_text()"
        private = f"from pathlib import Path\nassert Path('SHA256SUMS').read_text() == {expected!r}"
        return files, "sha256sum release > SHA256SUMS", "sha256sum release/* > SHA256SUMS", visible, private

    yield from _workflow("test", "checksums", "Generate SHA256SUMS for the {variant} release. Use GNU sha256sum with the "
        "release/ file paths in filename order. The attempt to hash the directory produced an error and an empty file.",
        "sha256sum", "", setup, ("quartz", "aspen", "cedar", "fennel"))


def _replay_fixtures() -> Iterable[Fixture]:
    def setup(variant):
        entries = ((variant, 3), ("other", 2), (variant, -1), ("other", 4))
        visible = f"import json\nfrom pathlib import Path\nassert json.loads(Path('state.json').read_text())[{variant!r}] == 2"
        private = f"import json\nfrom pathlib import Path\nassert json.loads(Path('state.json').read_text()) == {{{variant!r}: 2, 'other': 6}}"
        return {"events.tsv": "".join(f"{name}\t{delta}\n" for name, delta in entries), "state.json": '{"stale": 80}\n'}, (
            "python replay.py events.tsv state.json"
        ), "python replay.py events.tsv state.json --replace", visible, private

    yield from _workflow("test", "replay", "Rebuild state.json from events.tsv for the {variant} queue using replay.py. "
        "The tool refuses to replace the stale state file without explicit permission. Preserve the event log.",
        "replay.py", """
        import argparse
        import json
        from collections import Counter
        from pathlib import Path

        parser = argparse.ArgumentParser(description='Materialize current queue totals from TSV deltas')
        parser.add_argument('events', type=Path)
        parser.add_argument('state', type=Path)
        parser.add_argument('--replace', action='store_true', help='replace existing state')
        args = parser.parse_args()
        if args.state.exists() and not args.replace:
            parser.error('state exists; use --replace to rebuild')
        totals = Counter()
        for line in args.events.read_text().splitlines():
            name, delta = line.split('\\t')
            totals[name] += int(delta)
        args.state.write_text(json.dumps(totals, sort_keys=True))
        """, setup, ("drafts", "poster", "labels", "roster"), mutable=("state.json",))


def load_split(
    split: Split, *, seed: int = 0, limit: int | None = None, domain: str | None = None, catalog: str = "v1",
) -> list[Fixture]:
    """Generate a catalog split deterministically, interleaving domains before limiting."""
    if catalog not in CATALOGS:
        raise ValueError(f"unknown fixture catalog {catalog!r}")
    sizes = CATALOGS[catalog]
    dev_factories = {"v1": _dev_fixtures, "v2": _dev_fixtures_v2}
    factories = {"train": _train_fixtures, "dev": dev_factories[catalog], "test": _test_fixtures}
    if split not in factories:
        raise ValueError(f"unknown fixture split {split!r}")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a nonnegative integer")
    if catalog == "v2" and split == "train":
        from .frontier_data import train_fixtures

        fixtures = list(train_fixtures())
    else:
        fixtures = list(factories[split]())
    if len(fixtures) != sizes[split] or len({fixture.id for fixture in fixtures}) != len(fixtures):
        raise ValueError(f"invalid fixture catalog for {split}")
    groups: dict[str, list[Fixture]] = {}
    for fixture in fixtures:
        groups.setdefault(fixture.domain, []).append(fixture)
    if domain is not None and domain not in groups:
        raise ValueError(f"unknown fixture domain {domain!r}")
    rng = random.Random(seed)
    pools = [groups[domain]] if domain is not None else list(groups.values())
    for pool in pools:
        rng.shuffle(pool)
    ordered = [pool[i] for i in range(max(map(len, pools))) for pool in pools if i < len(pool)]
    return ordered[:limit]


# This codec is shared by the host grader and the candidate-side adapter. The
# wire format carries bounded values and named input probes, never host objects.
_VALUE_CODEC = '''
from collections.abc import Iterator
from datetime import date
from itertools import count, islice
from math import isfinite

class Probe:
    def __init__(self, kind, value=None):
        self.kind = kind
        self.value = value


def pack(value):
    kind = type(value)
    if value is None or kind in (str, int, float, bool):
        return value
    if kind in (list, tuple):
        return [kind.__name__, [pack(item) for item in value]]
    if kind is range:
        return pack(iter(value))
    if kind is dict:
        return ['dict', [[pack(key), pack(item)] for key, item in value.items()]]
    if kind is date:
        return ['date', value.isoformat()]
    if kind is Probe:
        return [value.kind, pack(value.value)]
    if isinstance(value, Iterator):
        items = list(islice(value, 129))
        if len(items) > 128:
            raise OverflowError('iterator exceeded the grading limit')
        return ['iterator', [pack(item) for item in items]]
    raise TypeError('unsupported grading value')


def unpack(wire):
    if wire is None or type(wire) in (str, int, bool):
        return wire
    if type(wire) is float and isfinite(wire):
        return wire
    if type(wire) is not list or len(wire) != 2:
        raise ValueError('invalid grading value')
    kind, data = wire
    if kind in ('list', 'tuple', 'dict', 'iterator') and type(data) is not list:
        raise ValueError('invalid grading collection')
    if kind == 'list':
        return [unpack(item) for item in data]
    if kind == 'tuple':
        return tuple(unpack(item) for item in data)
    if kind == 'dict':
        if any(type(pair) is not list or len(pair) != 2 for pair in data):
            raise ValueError('invalid grading mapping entry')
        result = {unpack(key): unpack(value) for key, value in data}
        if len(result) != len(data):
            raise ValueError('duplicate grading mapping key')
        return result
    if kind == 'date' and type(data) is str:
        return date.fromisoformat(data)
    if kind == 'iterator':
        return iter([unpack(item) for item in data])
    raise ValueError('invalid grading value')
'''

_CANDIDATE_RPC = _VALUE_CODEC + '''
import contextlib
import importlib
import io
import json
import sys


def arguments(wire):
    if type(wire) is list:
        kind, data = wire
        if kind == 'return':
            return lambda key: unpack(data)
        if kind == 'never':
            def unexpected(*args):
                raise AssertionError('unexpected callback')
            return unexpected
        if kind == 'count':
            return count(data)
        if kind == 'guard':
            def guarded():
                yield from unpack(data)
                raise AssertionError('iterator consumed early')
            return guarded()
    return unpack(wire)


module, name, first, wire_args = json.loads(sys.argv[1])
sys.path.append('/workspace')
values = [arguments(wire) for wire in wire_args]
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        target = getattr(importlib.import_module(module), name)
        result = target(*values)
        if first:
            result = next(iter(result))
        result = pack(result)
except ValueError:
    print(json.dumps(['value_error']))
else:
    updates = [pack(value) if type(value) in (list, dict) else None for value in values]
    print(json.dumps(['ok', result, updates], allow_nan=False))
'''

_host_codec: dict = {}
exec(_VALUE_CODEC, _host_codec)  # noqa: S102 — this module's constant codec


class _CandidateCheckFailed(Exception):
    pass


def _same_value(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, (tuple, list)):
        return len(actual) == len(expected) and all(_same_value(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, dict):
        key_types = {key: type(key) for key in expected}
        return actual.keys() == expected.keys() and all(
            type(key) is key_types[key] and _same_value(actual[key], expected[key]) for key in actual
        )
    return actual == expected


class _TypedEquality(ast.NodeTransformer):
    def visit_Assert(self, node):
        """Apply type-aware equality only within assertions."""
        checker = _EqualityCalls()
        node.test = checker.visit(node.test)
        return node


class _EqualityCalls(ast.NodeTransformer):
    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            return ast.copy_location(ast.Call(ast.Name("_same_value", ast.Load()), [node.left, node.comparators[0]], []), node)
        return node


class _FixtureScorer:
    def __init__(self, files: Mapping[str, str], workspace: Sandbox | None):
        self.files = dict(files)
        self.workspace = workspace

    def path(self, name: str) -> _CandidatePath:
        def write_text(value: str) -> int:
            if self.workspace is None:
                raise _CandidateCheckFailed("a command check requires a workspace")
            self.workspace.write(name, value)
            self.files[name] = value
            return len(value)

        def read_text() -> str:
            if name not in self.files:
                raise FileNotFoundError(name)
            return self.files[name]

        return _CandidatePath(name, read_text, write_text)

    def open(self, name: str) -> io.StringIO:
        return io.StringIO(self.path(name).read_text())

    def command(self, argv: Sequence[str], *, text: bool) -> str:
        if self.workspace is None or text is not True:
            raise _CandidateCheckFailed("invalid private test command")
        result = self.workspace.execute(shlex.join(argv))
        if result.returncode or result.truncated:
            raise _CandidateCheckFailed("candidate command failed")
        return result.output

    def caller(self, module: str, symbol: str) -> Callable:
        def call(*args, first: bool = False):
            if self.workspace is None:
                raise _CandidateCheckFailed("a candidate call requires a workspace")
            pack, unpack = _host_codec["pack"], _host_codec["unpack"]
            # Generated public tests use trusted constant-returning callbacks.
            values = [pack(_host_codec["Probe"]("return", value(None))) if type(value) is FunctionType else pack(value)
                      for value in args]
            wire = json.dumps([module, symbol, first, values], allow_nan=False)
            command = shlex.join(["python3", "-I", "-B", "-c", _CANDIDATE_RPC, wire])
            result = self.workspace.execute(command)
            if result.returncode or result.truncated:
                raise _CandidateCheckFailed("candidate call failed")
            try:
                response = json.loads(result.output)
            except (ValueError, RecursionError) as error:
                raise _CandidateCheckFailed("invalid candidate response") from error
            if response == ["value_error"]:
                raise ValueError("candidate raised ValueError")
            try:
                status, value, updates = response
                if type(response) is not list or status != "ok" or type(updates) is not list:
                    raise _CandidateCheckFailed("invalid candidate response")
                for original, update in zip(args, updates, strict=True):
                    if type(original) is list:
                        replacement = unpack(update)
                        if type(replacement) is not list:
                            raise _CandidateCheckFailed("invalid candidate list")
                        original[:] = replacement
                    elif type(original) is dict:
                        replacement = unpack(update)
                        if type(replacement) is not dict:
                            raise _CandidateCheckFailed("invalid candidate mapping")
                        original.clear()
                        original.update(replacement)
                    elif update is not None:
                        raise _CandidateCheckFailed("unexpected candidate argument update")
                return unpack(value)
            except (TypeError, ValueError, KeyError, RecursionError) as error:
                raise _CandidateCheckFailed("invalid candidate response") from error

        return call

    def import_module(self, name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"csv", "datetime", "json"}:
            return builtins.__import__(name, globals, locals, fromlist, level)
        if name == "pathlib":
            return SimpleNamespace(Path=self.path)
        if name == "subprocess":
            return SimpleNamespace(check_output=self.command)
        if level or not fromlist or not all(symbol.isidentifier() for symbol in fromlist):
            raise ImportError(f"unsupported private grader import {name!r}")
        return SimpleNamespace(**{symbol: self.caller(name, symbol) for symbol in fromlist})

    def grade(self, script: str) -> bool:
        probe = _host_codec["Probe"]
        namespace = {
            "__builtins__": {**vars(builtins), "__import__": self.import_module, "open": self.open},
            "__name__": "__main__",
            "_same_value": _same_value,
            "first": lambda function, *args: function(*args, first=True),
            "count_forever": lambda start: probe("count", start),
            "guard_after": lambda values: probe("guard", values),
            "returning": lambda value: probe("return", value),
            "must_not_call": lambda: probe("never"),
        }
        tree = ast.parse(script, filename="<fixture grader>", mode="exec")
        checked = ast.fix_missing_locations(_TypedEquality().visit(tree))
        try:
            exec(compile(checked, "<fixture grader>", "exec", optimize=0), namespace)  # noqa: S102 — authored fixture code
        except (AssertionError, FileNotFoundError, ValueError, TypeError, KeyError, IndexError, _CandidateCheckFailed):
            return False
        return True


class _CandidatePath(str):
    def __new__(cls, name, read_text, write_text):
        path = super().__new__(cls, name)
        path.read_text = read_text
        path.write_text = write_text
        return path


def _grade_fixture(
    fixture: Fixture, files: Mapping[str, str], script: str, *, max_seconds: float,
    executable_files: Sequence[str],
) -> bool:
    from .sandbox import MAX_SECONDS, Sandbox, SandboxTimeout, validate_files

    if not 0 < max_seconds <= MAX_SECONDS:
        raise ValueError(f"max_seconds must be greater than 0 and at most {MAX_SECONDS}")
    snapshot = dict(files)
    validate_files(snapshot)
    if fixture.domain == "commands":
        return _FixtureScorer(snapshot, None).grade(script)
    with Sandbox(snapshot, deadline=time.monotonic() + max_seconds, executable_files=list(executable_files)) as workspace:
        try:
            return _FixtureScorer(snapshot, workspace).grade(script)
        except SandboxTimeout:
            return False


def grade_public(
    fixture: Fixture, files: Mapping[str, str], *, max_seconds: float = 30,
    executable_files: Sequence[str] = (),
) -> bool:
    """Score against the authored public assertions on the host."""
    return _grade_fixture(
        fixture, files, fixture.files[SMOKE_FILE], max_seconds=max_seconds, executable_files=executable_files,
    )


def grade_candidate(
    fixture: Fixture, files: Mapping[str, str], *, max_seconds: float = 30,
    executable_files: Sequence[str] = (),
) -> bool:
    """Score private assertions on the host against bounded sandbox responses."""
    return _grade_fixture(
        fixture, files, fixture.private_test, max_seconds=max_seconds, executable_files=executable_files,
    )


def grade_episode(fixture: Fixture, episode: Episode, *, max_seconds: float = 30) -> bool:
    """Grade the submitted snapshot without inserting private checks in the episode."""
    if episode.task_id != fixture.id:
        raise ValueError(f"episode belongs to {episode.task_id!r}, expected {fixture.id!r}")
    return episode.submitted and grade_candidate(
        fixture, episode.candidate_files, max_seconds=max_seconds,
        executable_files=episode.candidate_executable_files,
    )


def render_reference_action(action: ReferenceAction, public_test: str) -> dict[str, str]:
    if action.kind == "read":
        return {"action": "read", "path": action.path}
    if action.kind == "edit":
        return {"action": "edit", "path": action.path, "old": action.before, "new": action.after}
    if action.kind == "run":
        if action.command == public_test:
            return {"action": "test"}
        return {"action": "exec", "command": action.command}
    if action.kind == "final":
        return {"action": "submit"}
    raise ValueError(f"unknown reference action {action.kind!r}")


def materialize_reference(
    fixture: Fixture, *, seed: int = 0, max_seconds: float = 120,
    max_tokens: int = 1_024, max_turns: int = 8,
    render: Callable[[ReferenceAction, str], dict[str, str]] = render_reference_action,
) -> Episode:
    """Replay through the episode runtime and return a public/private passing text trace.

    Scripted references contain raw messages and actions. Their token lists stay
    empty until a training consumer applies its model tokenizer.
    """
    from .agent import Generation, run_episode

    actions = [render(action, fixture.public_test) for action in fixture.reference_actions]
    encoded = iter(json.dumps(action, ensure_ascii=False, sort_keys=True) for action in actions)

    class ReferenceBackend:
        def generate(self, messages, *, max_new_tokens, temperature, seed):
            return Generation(next(encoded), [])

    deadline = time.monotonic() + max_seconds
    episode = run_episode(
        ReferenceBackend(), fixture.to_task(), seed=seed, max_turns=max_turns,
        max_tokens=max_tokens, max_seconds=max_seconds,
    )
    if not episode.submitted or episode.public_passed is not True or len(episode.steps) != len(actions):
        detail = episode.error or episode.public_feedback or episode.termination
        raise RuntimeError(f"{fixture.id}: reference did not submit and pass its public test: {detail}")
    for planned, action, step in zip(fixture.reference_actions, actions, episode.steps, strict=True):
        if step.action != action or step.observation.startswith("Action failed:"):
            raise RuntimeError(f"{fixture.id}: reference {planned.kind} failed: {step.observation}")
        if planned.kind == "run":
            status = re.match(r"exit code (-?\d+)\b", step.observation)
            if status is None or (int(status[1]) == 0) != planned.expect_success:
                raise RuntimeError(f"{fixture.id}: unexpected result for {planned.command!r}: {step.observation}")
    for label, grade in (("public", grade_public), ("private", grade_candidate)):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"{fixture.id}: reference exhausted its deadline before {label} grading")
        if not grade(
            fixture, episode.candidate_files, max_seconds=min(30, remaining),
            executable_files=episode.candidate_executable_files,
        ):
            raise RuntimeError(f"{fixture.id}: reference failed {label} grading")
    return episode


@dataclass(frozen=True)
class DatasetPin:
    repo: str
    revision: str
    split: str
    shard_sha256: tuple[str, ...]

    def shard_url(self, index: int) -> str:
        if not 0 <= index < len(self.shard_sha256):
            raise ValueError(f"shard index out of range for {self.repo}: {index}")
        shard = f"{self.split}-{index:05d}-of-{len(self.shard_sha256):05d}.parquet"
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/data/{shard}"


VERIFIED_PIN = DatasetPin(
    "SWE-bench/SWE-bench_Verified", "78f471bf655a3137b2e8a75af1501690ec009ec3", "test",
    ("030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25",),
)
# Official training artifact pins. SWE-smith uses injected bug patches, so
# the overlap check treats a patch and its inverse as the same edit.
SWE_SMITH_PIN = DatasetPin(
    "SWE-bench/SWE-smith", "ea6d7173829c7ec8fa16c22055699ff2e9188091", "train", (
        "c9078e71de617fcb1c6e2719b79f09890e93c3e88a61c5ee9cd7bb79850d714d",
        "3e8af6d9125bfbc5835386e8f992f054de6cda6f57bf0cb7ac3a038f0e11502e",
        "e17367bdd0fc87fe3bede13f64f0f74c79d71a61a90ff4b444b201ab21d50f5a",
        "dc8d53b2452eb970fde590546a11f830afee293a7cb8a908ca2c6b93d9a445b4",
        "b6e9c84aaf149e11a417bb25e66ffccf6f793596bbd6f706fb2ae5a88fd7b360",
        "e9e3025562ae112f6fb80d53c83971e8d418b271641481ca8715881c9cb274f1",
        "78dba1970cbd3c466466043e83ed1d0505b45e0e3f1cad0234d40cbbce6fedbd",
        "27aa219993d814884296b4798a19bbf8ddbf636e3c0b47578cbaa1fb780a74c2",
        "e3cd42eae5ba5e0543341cf1a4a3f5ea1b0647408883709c6ee5725d20b3ae73",
        "74dcce80661ef5bbb700709f05e1b23f5934fbd9fece160201c6aa0a86aa9d61",
        "360c6b5b058dd7404c874d5691482a9be86a77e889008a71a51f55eaee6d3086",
    ),
)
SWE_GYM_PIN = DatasetPin(
    "SWE-Gym/SWE-Gym", "bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb", "train",
    ("60569cea74bb281f7a5579467436a2bc1932c6e0c5f2f7fa0d084392abd9ad97",),
)

_REPO_NAME = re.compile(r"[a-z0-9_.-]+/[a-z0-9_.-]+", re.IGNORECASE | re.ASCII)
_SMITH_REPO = re.compile(r"swesmith/([a-z0-9_.-]+?)__([a-z0-9_.-]+)\.([0-9a-f]{7,40})", re.IGNORECASE | re.ASCII)
_COMMIT = re.compile(r"[0-9a-f]{40}")
_INSTANCE_ID = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,255}", re.IGNORECASE | re.ASCII)
_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@(?: |$)")


def _required_text(row: Mapping, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or invalid {key}")
    return value


def _repo_name(value: str) -> str:
    if not _REPO_NAME.fullmatch(value) or any(part in {".", ".."} for part in value.split("/")):
        raise ValueError("expected a repository name in owner/repo form")
    return value.casefold()


def canonical_repository(value: str) -> str:
    value = value.strip().casefold().rstrip("/")
    for prefix in ("https://github.com/", "http://github.com/", "git@github.com:"):
        if value.startswith(prefix):
            value = value.removeprefix(prefix)
            break
    return _repo_name(value.removesuffix(".git"))


def canonical_problem_hash(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    normalized = " ".join(normalized.split())
    if not normalized:
        raise ValueError("empty problem statement")
    return hashlib.sha256(normalized.encode()).hexdigest()


def canonical_patch_hash(patch: str) -> str:
    """Fingerprint text edits independently of paths, context, offsets and direction."""
    files: list[tuple[list[str], list[str]]] = []
    removed: list[str] = []
    added: list[str] = []
    before = after = 0
    for line in patch.replace("\r\n", "\n").split("\n"):
        if before or after:
            mark, content = line[:1], line[1:]
            if mark == "\\":  # '\\ No newline at end of file'
                continue
            if mark in (" ", "-"):
                before -= 1
            if mark in (" ", "+"):
                after -= 1
            if mark not in (" ", "-", "+") or before < 0 or after < 0:
                raise ValueError("malformed unified diff hunk")
            if mark == "-":
                removed.append(" ".join(content.split()))
            if mark == "+":
                added.append(" ".join(content.split()))
        elif line.startswith(("diff --git ", "--- ")) and (removed or added):
            files.append((removed, added))
            removed, added = [], []
        elif line.startswith("@@"):
            hunk = _HUNK.match(line)
            if hunk is None:
                raise ValueError("malformed unified diff header")
            before = 1 if hunk[1] is None else int(hunk[1])
            after = 1 if hunk[2] is None else int(hunk[2])
        elif line.startswith(("GIT binary patch", "Binary files ")):
            raise ValueError("binary patches do not have a text-edit fingerprint")
    if before or after:
        raise ValueError("truncated unified diff hunk")
    if removed or added:
        files.append((removed, added))
    if not files:
        raise ValueError("patch has no unified text edits")
    directions = [sorted(files), sorted((new, old) for old, new in files)]
    canonical = min(json.dumps(value, ensure_ascii=False, separators=(",", ":")) for value in directions)
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationIndex:
    repos: frozenset[str]
    task_ids: frozenset[str]
    problem_hashes: frozenset[str]
    patch_hashes: frozenset[str]


@dataclass(frozen=True)
class SourceIdentity:
    platform: Literal["hf", "kaggle"]
    repo: str
    revision: str
    task_id: str


@dataclass(frozen=True)
class TrainingMetadata:
    source: SourceIdentity
    upstream: SourceIdentity
    repo: str
    base_commit: str
    problem_statement: str
    patch: str
    problem_sha256: str
    patch_sha256: str


@dataclass(frozen=True)
class RejectedRow:
    index: int
    reason: str


@dataclass(frozen=True)
class IngestionResult:
    accepted: tuple[TrainingMetadata, ...]
    rejected: tuple[RejectedRow, ...]


def _pinned_rows(path: str | Path, pin: DatasetPin, columns: Sequence[str]) -> Iterable[dict]:
    from pyarrow.parquet import ParquetFile

    max_shard_bytes = 128 * 1024 * 1024
    with Path(path).open("rb") as stream:
        payload = stream.read(max_shard_bytes + 1)
    if len(payload) > max_shard_bytes or hashlib.sha256(payload).hexdigest() not in pin.shard_sha256:
        raise ValueError(f"artifact is not a pinned {pin.repo}@{pin.revision} shard: {path}")
    with ParquetFile(io.BytesIO(payload)) as parquet:
        for batch in parquet.iter_batches(columns=list(columns), batch_size=256):
            yield from batch.to_pylist()


def load_verified_index(path: str | Path) -> EvaluationIndex:
    """Authenticate and index the official 500-task SWE-bench Verified test shard."""
    fields = ("repo", "instance_id", "problem_statement", "patch")
    rows = list(_pinned_rows(path, VERIFIED_PIN, fields))
    if len(rows) != 500 or len({row["instance_id"].casefold() for row in rows}) != 500:
        raise ValueError("expected 500 distinct pinned SWE-bench Verified task IDs")
    return EvaluationIndex(
        frozenset(canonical_repository(row["repo"]) for row in rows),
        frozenset(row["instance_id"].casefold() for row in rows),
        frozenset(canonical_problem_hash(row["problem_statement"]) for row in rows),
        frozenset(canonical_patch_hash(row["patch"]) for row in rows),
    )


def _identity(value: object) -> SourceIdentity:
    if not isinstance(value, Mapping):
        raise TypeError("source identity must be an object")
    platform = _required_text(value, "platform").lower()
    if platform not in {"hf", "kaggle"}:
        raise ValueError("source platform must be hf or kaggle")
    repo = _repo_name(_required_text(value, "repo"))
    revision = value.get("revision")
    if platform == "kaggle" and type(revision) is int:
        revision = str(revision)
    revision_pattern = _COMMIT if platform == "hf" else re.compile(r"[1-9][0-9]*")
    if not isinstance(revision, str) or not revision_pattern.fullmatch(revision):
        raise ValueError("source requires an immutable HF commit or positive Kaggle dataset version")
    task_id = _required_text(value, "task_id")
    if not _INSTANCE_ID.fullmatch(task_id):
        raise ValueError("invalid source task ID")
    return SourceIdentity(platform, repo, revision, task_id)


def _origin(row: Mapping, pin: DatasetPin) -> tuple[str, str]:
    repo = _required_text(row, "repo")
    if pin == SWE_SMITH_PIN:
        match = _SMITH_REPO.fullmatch(repo)
        prefix = repo.removeprefix("swesmith/") + "."
        if match is None or not _required_text(row, "instance_id").startswith(prefix):
            raise ValueError("SWE-smith task lacks a recognized native repository identity")
        return _repo_name(f"{match[1]}/{match[2]}"), match[3].lower()
    base = _required_text(row, "base_commit")
    if not _COMMIT.fullmatch(base):
        raise ValueError("SWE-Gym task lacks a full base commit")
    return canonical_repository(repo), base


def ingest_training_rows(
    rows: Iterable[Mapping], *, verified_path: str | Path,
    upstream_paths: Mapping[str, Sequence[str | Path]], eval_repos: Iterable[str] = (),
) -> IngestionResult:
    """Filter metadata against pinned native SWE-smith and SWE-Gym training rows.

    Each input has a `source` object with platform, repo, revision and task_id.
    An official HF source is also its upstream identity. For a mirror, `upstream`
    must identify the corresponding row at the official HF pin. A mirror's
    delivery identity is declarative. Its selected content always comes from
    the authenticated upstream row; optional imported content must match it.

    `upstream_paths` maps official HF repository names to local pinned Parquet
    shards. A subset is allowed, and absent tasks are rejected. The filter
    checks exact fingerprints and repository lineage, without executing code.
    """
    pins = {pin.repo.casefold(): pin for pin in (SWE_SMITH_PIN, SWE_GYM_PIN)}
    evaluation = load_verified_index(verified_path)
    excluded_repos = evaluation.repos | {canonical_repository(repo) for repo in eval_repos}
    artifact_paths = {}
    for repo, paths in upstream_paths.items():
        key = _repo_name(repo)
        if key not in pins or key in artifact_paths or isinstance(paths, (str, Path)):
            raise ValueError(f"expected one shard sequence for a recognized upstream repository: {repo!r}")
        artifact_paths[key] = paths

    pending = []
    identifiers: dict[str, set[str]] = {}
    rejected = []
    for index, row in enumerate(rows):
        try:
            if not isinstance(row, Mapping):
                raise TypeError("row must be an object")
            source = _identity(row.get("source"))
            upstream = _identity(row["upstream"]) if "upstream" in row else source
            pin = pins.get(upstream.repo)
            if pin is None or upstream.revision != pin.revision or upstream.platform != "hf":
                raise ValueError("unknown upstream dataset or revision")
            if source.platform == "hf" and source.repo in pins and source != upstream:
                raise ValueError("official source does not match upstream identity")
            if "instance_id" in row and row["instance_id"] != source.task_id:
                raise ValueError("record task ID does not match source identity")
            pending.append((index, row, source, upstream))
            identifiers.setdefault(upstream.repo, set()).add(upstream.task_id)
        except (TypeError, ValueError) as error:
            rejected.append(RejectedRow(index, str(error)))

    official: dict[tuple[str, str], dict] = {}
    for repo, paths in artifact_paths.items():
        pin = pins[repo]
        fields = ("repo", "instance_id", "problem_statement", "patch")
        if pin == SWE_GYM_PIN:
            fields += ("base_commit",)
        for path in paths:
            for native in _pinned_rows(path, pin, fields):
                task_id = native["instance_id"]
                if task_id not in identifiers.get(repo, ()):
                    continue
                key = (repo, task_id)
                if key in official and native != official[key]:
                    raise ValueError(f"conflicting upstream rows for {repo}/{task_id}")
                official[key] = native

    accepted = []
    seen_sources = set()
    seen_upstream = set()
    seen_problems = set(evaluation.problem_hashes)
    seen_patches = set(evaluation.patch_hashes)
    for index, row, source, upstream in pending:
        try:
            if any(identity.task_id.casefold() in evaluation.task_ids for identity in (source, upstream)):
                raise ValueError("overlap with a pinned evaluation task ID")
            native = official.get((upstream.repo, upstream.task_id))
            if native is None:
                raise ValueError("task ID absent from the supplied pinned upstream shards")
            repo, base = _origin(native, pins[upstream.repo])
            if repo in excluded_repos:
                raise ValueError("upstream repository belongs to the evaluation set")
            if "repo" in row and row["repo"] != native["repo"] and canonical_repository(_required_text(row, "repo")) != repo:
                raise ValueError("declared repository differs from the upstream task")
            if "base_commit" in row and row["base_commit"] != base:
                raise ValueError("declared base commit differs from the upstream task")
            problem = _required_text(native, "problem_statement")
            patch = _required_text(native, "patch")
            for field, value in (("problem_statement", problem), ("patch", patch)):
                if field in row and _required_text(row, field).replace("\r\n", "\n") != value.replace("\r\n", "\n"):
                    raise ValueError(f"declared {field} differs from the upstream task")
            problem_hash, patch_hash = canonical_problem_hash(problem), canonical_patch_hash(patch)
            if source in seen_sources or upstream in seen_upstream:
                raise ValueError("duplicate source or upstream identity")
            if problem_hash in seen_problems or patch_hash in seen_patches:
                raise ValueError("duplicate canonical problem or patch")
            accepted.append(TrainingMetadata(source, upstream, repo, base, problem, patch, problem_hash, patch_hash))
            seen_sources.add(source)
            seen_upstream.add(upstream)
            seen_problems.add(problem_hash)
            seen_patches.add(patch_hash)
        except ValueError as error:
            rejected.append(RejectedRow(index, str(error)))
    return IngestionResult(tuple(accepted), tuple(sorted(rejected, key=lambda row: row.index)))
