"""Run the original EquiBench-motivated P-MOPD finite-domain diagnostic."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import dedent

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
OUTPUT = RUNS / "pmopd-equivalence-v3"
LOCK = REPO / "scripts/pmopd-pilot.bash"
SERVER = RUNS / "llama/build/bin/llama-server"
SERVER_SHA = "8a9068efa04c6ecb7d4247adcc5d0b92164b1a2f23f693a710948a17bbcddf41"
BASE_SHA = "250822691ff2d8949296d0bddb1ac12e04d4b3a38e1d7aca9e91c77f5653a721"
BASE_RUN_SHA = "5bd4cfcfaf7d413735aa1964c7d18f2cb4dba77b85cf974351c2cc16f4e86b34"
SFT_SHA = "519595ec6d32442acd68ff1619a4c893235b904dec16bf1582b6c78b65745291"
SFT_RUN_SHA = "62f26442da4cef0e6813aed0d37ac6b3fc787114cf24af1beab092fa334b2984"
# Arm, public conversion manifest SHA-256, and archived training manifest SHA-256.
PUBLIC = (
    ("mopd", "baa775147e0ecd427d510e117eb73373fb7fdee1ccd614e315b3691d87d31bc3",
     "4db1f6a177e6710adab4523d424f129fd173df42dd64f762d026f19615c32cb4"),
    ("combined", "658e4bac8c9854c3d887896e2092000a4191fa518fa4c13182521907805da176",
     "c009e1ad77405e2fc9b3ad71b606f7c48289b82a9229d830b2a720513dfffd5b"),
)
ARMS = ("base", "sft", "mopd", "combined")
PAIRS = (("combined", "mopd"), ("combined", "sft"), ("combined", "base"),
         ("mopd", "sft"), ("mopd", "base"), ("sft", "base"))
ORDERS = ("equivalent_first", "equivalent_second")
# Admit exactly one A or B label with arbitrary surrounding whitespace.
LABEL_GRAMMAR = dedent(r"""
    root ::= [AB] ws
    ws ::= [ \t\n\r]*
""").strip()
ANALYSIS_GENERATION = {"max_new_tokens": 384, "temperature": 0.0, "seed": 37}
LABEL_GENERATION = {"max_new_tokens": 4, "temperature": 0.0, "seed": 38, "grammar": LABEL_GRAMMAR}
# A trailing line that only restates the final A/B label.
FINAL_LABEL_LINE = re.compile(r"^(?:answer\s*[:=]\s*)?[ab]\s*\.?\s*$", re.IGNORECASE)
BACKEND = {"ctx_size": 8192, "threads": 12, "gpu_layers": "auto", "enable_thinking": False,
           "code_prefix": False, "request_timeout": 45, "startup_timeout": 300}
CUDA_LIB = Path("/usr/local/cuda-12.9/targets/x86_64-linux/lib")
CUDA_RUNTIME = ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
ENV = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0", "LD_LIBRARY_PATH": str(CUDA_LIB)}
VETTED_BUILTINS = {fn.__name__: fn for fn in (any, bool, enumerate, len, range, reversed, str, sum)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def multiples(i):
    low, step, shift = i - 16, i + 5, 2 + i % 4
    offset = 1 if i % 2 else -1
    original = f"""
        def f(x):
            count = 0
            for value in range({low}, x + 1):
                if (value + {shift}) % {step} == 0:
                    count += 1
            return count
    """
    option = f"""
        def f(x):
            return ((x + {{end_shift}}) // {step}) - (({low} + {shift} - 1) // {step})
    """
    residue = (-offset if offset > 0 else 0) % step
    return (
        f"Every integer x from {low} through 23, inclusive.", ((x,) for x in range(low, 24)),
        (original, option.format(end_shift=shift), option.format(end_shift=shift + offset)),
        f"The shifted upper endpoint x + {shift} has remainder {residue} modulo {step}.",
        lambda x: (x + shift) % step == residue,
    )


def streak(i):
    target, width = i % 4, 3 + i // 4
    original = f"""
        def f(xs):
            run = 0
            for x in xs:
                run = run + 1 if x == {target} else 0
                if run == {width}:
                    return True
            return False
    """
    option = f"""
        def f(xs):
            pattern = [{target}] * {width}
            return any(xs[j:j + {width}] == pattern for j in {{starts}})
    """
    return (
        "Every list xs of length 0 through 5 with elements in {0, 1, 2, 3}.",
        ((list(xs),) for n in range(6) for xs in product(range(4), repeat=n)),
        (original, option.format(starts=f"range(0, len(xs) - {width} + 1, 1)"),
         option.format(starts=f"range(0, len(xs) - {width} + 1, 2)")),
        f"A streak of {width} copies of {target} starts at an odd index, with none at an even index.",
        lambda xs: {j % 2 for j in range(len(xs) - width + 1)
                    if xs[j:j + width] == [target] * width} == {1},
    )


def digit_positions(i):
    digit = i + 1
    width, other_width = ((1, 2), (3, 2), (2, 3), (2, 1))[i % 4]
    changed_place = max(width, other_width)
    original = f"""
        def f(n):
            total = 0
            for place in range(1, {width} + 1):
                n, last = n // 10, n % 10
                if last == {digit}:
                    total += place
            return total
    """
    option = f"""
        def f(n):
            tail = str(n)[-{{width}}:]
            return sum(place for place, char in enumerate(reversed(tail), 1) if char == {str(digit)!r})
    """
    return (
        "Every integer n from 0 through 849, inclusive.", ((n,) for n in range(850)),
        (original, option.format(width=width), option.format(width=other_width)),
        f"Digit {digit} occurs at decimal position {changed_place} counted from the right, starting at 1.",
        lambda n: (n // 10**(changed_place - 1)) % 10 == digit,
    )


def field_suffix(i):
    separator, nth = "|:;/"[i % 4], 1 + i // 4
    original = f"""
        def f(text):
            seen = 0
            for j, char in enumerate(text):
                if char == {separator!r}:
                    seen += 1
                    if seen == {nth}:
                        return text[j + 1:]
            return ''
    """
    option = f"""
        def f(text):
            fields = text.{{split}}({separator!r}, {nth})
            return fields[{nth}] if len(fields) > {nth} else ''
    """
    alphabet = "abcde" + separator
    return (
        f"Every string text of length 0 through 4 over the characters {alphabet!r}.",
        (("".join(chars),) for n in range(5) for chars in product(alphabet, repeat=n)),
        (original, option.format(split="split"), option.format(split="rsplit")),
        f"The string contains more than {nth} occurrences of {separator!r}.",
        lambda text: text.count(separator) > nth,
    )


def lattice_segment(i):
    dx, dy = ((1, 0), (0, -1), (1, 1), (-1, 1), (2, 1), (1, -2), (-2, 1), (-1, -2))[i]
    steps = 2 + i % 3
    sign = 1 if i % 2 == 0 else -1
    limit = steps * (dx**2 + dy**2)
    original = f"""
        def f(x, y):
            return any((x, y) == ({dx} * t, {dy} * t) for t in range(0, {sign * (steps + 1)}, {sign}))
    """
    option = f"""
        def f(x, y):
            along = ({dx} * x) + ({dy} * y)
            return {dy} * x == {dx} * y and 0 <= {{sign}}along <= {limit}
    """
    nonzero_points = {(t * dx, t * dy) for t in range(-steps, steps + 1) if t}
    return (
        "Every pair of integers (x, y), each from -5 through 5, inclusive.", product(range(-5, 6), repeat=2),
        (original, option.format(sign="+" if sign == 1 else "-"), option.format(sign="-" if sign == 1 else "+")),
        f"A point (x, y) = t * ({dx}, {dy}) with 1 <= abs(t) <= {steps}.",
        lambda x, y: (x, y) in nonzero_points,
    )


def guarded_bit(i):
    flags = tuple((i + offset) % 6 for offset in (0, 1, 3))
    guard = (i + 2 + 2 * (i // 6)) % 6
    mask, gate = sum(1 << bit for bit in flags), 1 << guard
    original = f"""
        def f(bits):
            count = 0
            for position in {flags}:
                if (bits >> position) & 1:
                    count += 1
            return count == 1 and (bits >> {guard}) & 1 == 1
    """
    option = f"""
        def f(bits):
            selected = bits & {mask:#08b}
            return bool(bits & {gate:#08b}) and selected >= {{minimum}} and (selected & (selected - 1)) == 0
    """
    return (
        "Every integer bits from 0 through 63, inclusive.", ((bits,) for bits in range(64)),
        (original, option.format(minimum=1), option.format(minimum=0)),
        f"Bit {guard} is set and all of {flags} are clear (bit 0 is least significant).",
        lambda bits: (bits >> guard) % 2 == 1 and all((bits >> position) % 2 == 0 for position in flags),
    )


FAMILIES = (multiples, streak, digit_positions, field_suffix, lattice_segment, guarded_bit)


def verify_triple(case_id, sources, inputs, differs):
    functions = []
    # Only call with function sources built by the six local template factories.
    for source in sources:
        namespace = {"__builtins__": VETTED_BUILTINS}
        exec(compile(source, f"<{case_id}>", "exec", dont_inherit=True), namespace)  # noqa: S102
        functions.append(namespace["f"])

    size = mismatches = 0
    first = None
    for args in inputs:
        outputs = []
        for function in functions:
            fresh = tuple(value.copy() if type(value) is list else value for value in args)
            outputs.append(function(*fresh))
            require(fresh == args, f"{case_id}: input mutated for {args!r}")
        expected, equivalent, near_miss = outputs
        require(type(expected) is type(equivalent) is type(near_miss), f"{case_id}: output type differs")
        require(expected == equivalent, f"{case_id}: equivalent option diverges for {args!r}")
        mismatch = expected != near_miss
        require(mismatch == differs(*args), f"{case_id}: near-miss boundary disagrees for {args!r}")
        size += 1
        mismatches += mismatch
        if mismatch and first is None:
            first = {"args": list(args), "original": expected, "near_miss": near_miss}
    require(0 < mismatches * 5 <= size, f"{case_id}: near miss must differ on at least one input and at most 20%")
    return {"inputs": size, "near_miss_mismatches": mismatches, "first_counterexample": first}


def corpus():
    cases, prompts, answers = {}, [], {}
    for family in FAMILIES:
        for i in range(8):
            case_id = f"{family.__name__}-{i + 1:02d}"
            domain, inputs, sources, boundary, differs = family(i)
            sources = tuple(dedent(source).strip() for source in sources)
            cases[case_id] = {"family": family.__name__, "domain": domain, "near_miss_boundary": boundary,
                              **verify_triple(case_id, sources, inputs, differs)}
            original, equivalent, near_miss = sources
            for order, a, b, answer in ((ORDERS[0], equivalent, near_miss, "A"),
                                         (ORDERS[1], near_miss, equivalent, "B")):
                prompt_id = f"{case_id}-{order}"
                question = (
                    "Which option returns the same value as the original for every input in the stated domain?\n"
                    "Each function is called independently on fresh inputs. "
                    "Analyze both options concisely, in at most 150 words. Do not state the final label yet.\n\n"
                    f"Domain: {domain}\n\nOriginal:\n```python\n{original}\n```\n\n"
                    f"Option A:\n```python\n{a}\n```\n\nOption B:\n```python\n{b}\n```"
                )
                prompts.append({"id": prompt_id, "case": case_id, "order": order,
                                "messages": [{"role": "user", "content": question}]})
                answers[prompt_id] = answer
    require(Counter(case["family"] for case in cases.values()) == {family.__name__: 8 for family in FAMILIES}
            and len(cases) == 48 and len(prompts) == len(answers) == 96
            and len({hash_json(prompt["messages"]) for prompt in prompts}) == 96,
            "expected six families of eight distinct triples with two unique prompts per triple")
    return cases, prompts, answers


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def hash_json(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def checked_hash(path, expected=None):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(expected is None or actual == expected, f"SHA-256 mismatch for {path}")
    return actual


def pinned_json(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA-256 mismatch for {path}")
    return json.loads(data)


def assets():
    require(os.access(SERVER, os.X_OK), f"expected executable server at {SERVER}")
    server = {"path": str(SERVER), "sha256": checked_hash(SERVER, SERVER_SHA)}
    cuda_libraries = {name: str(CUDA_LIB / name) for name in CUDA_RUNTIME}
    for path in cuda_libraries.values():
        require(Path(path).is_file(), f"expected CUDA runtime library at {path}")
    links = subprocess.run(["ldd", SERVER], env={**os.environ, **ENV, "LC_ALL": "C"},
                           capture_output=True, text=True, timeout=10, check=False)
    require(links.returncode == 0, f"ldd failed for {SERVER}: {(links.stderr or links.stdout).strip()}")
    resolved = {}
    for line in links.stdout.splitlines():
        name, arrow, target = line.partition("=>")
        if arrow:
            resolved[name.strip()] = target.split(" (", 1)[0].strip()
    missing = [name for name, path in resolved.items() if path == "not found"]
    require(not missing, f"llama-server has unresolved dependencies: {', '.join(missing)}")
    for name, path in cuda_libraries.items():
        require(resolved.get(name) == path, f"expected ldd to resolve {name} to {path}, got {resolved.get(name)}")
    server["cuda_libraries"] = cuda_libraries
    base_model = RUNS / "gguf-pilot/lfm3-base-q8.gguf"
    base_run = RUNS / "benchmarks/humaneval-plus-lfm3-base-gguf-v1/run.json"
    base_options = pinned_json(base_run, BASE_RUN_SHA)["model"]["backend_options"]
    require(base_options["gguf_sha256"] == {base_model.name: BASE_SHA}
            and base_options["server_sha256"] == SERVER_SHA
            and base_options["model_path"] == str(base_model)
            and base_options["server_path"] == str(SERVER),
            "base archive disagrees with the pinned model or server")
    models = {"base": {"path": str(base_model), "sha256": checked_hash(base_model, BASE_SHA),
                       "run_path": str(base_run), "run_sha256": BASE_RUN_SHA}}
    sft_model = RUNS / "gguf-pilot/lfm3-sft-q8.gguf"
    sft_run = RUNS / "benchmarks/humaneval-plus-lfm3-sft-gguf-v1/run.json"
    options = pinned_json(sft_run, SFT_RUN_SHA)["model"]["backend_options"]
    require(options["gguf_sha256"] == {sft_model.name: SFT_SHA} and options["server_sha256"] == SERVER_SHA,
            "SFT archive disagrees with the pinned model or server")
    models["sft"] = {"path": str(sft_model), "sha256": checked_hash(sft_model, SFT_SHA),
                     "run_path": str(sft_run), "run_sha256": SFT_RUN_SHA}
    for arm, conversion_sha, training_sha in PUBLIC:
        training_root = RUNS / f"pmopd-v1/{arm}-s37"
        model = training_root.with_name(f"public-{training_root.name}") / "lfm3-onpolicy-q8.gguf"
        conversion_path = model.with_name("conversion.json")
        conversion = pinned_json(conversion_path, conversion_sha)
        training = pinned_json(training_root / "manifest.json", training_sha)
        gguf = conversion["gguf"]
        require(gguf["file"] == model.name and gguf["quantization"] == "Q8_0"
                and conversion["adapter_files_sha256"] == training["summary"]["adapter"]["sha256"],
                f"{arm}: conversion metadata disagrees with the pinned training or quantization")
        models[arm] = {"path": str(model), "sha256": checked_hash(model, gguf["sha256"]),
                       "conversion_path": str(conversion_path), "conversion_sha256": conversion_sha,
                       "training_manifest_sha256": training_sha}
    require(len({model["sha256"] for model in models.values()}) == len(ARMS), "expected four distinct model files")
    return server, models


def label(text):
    stripped = text.strip()
    return stripped if stripped in ("A", "B") else None


def strip_final_label(text):
    """Remove one trailing final-label line while preserving the earlier analysis."""
    lines = text.rstrip().splitlines()
    if lines and FINAL_LABEL_LINE.match(lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).rstrip()


def score(plan, responses):
    cases, prompts, answers = (plan[key] for key in ("cases", "prompts", "answers"))
    families = tuple(dict.fromkeys(case["family"] for case in cases.values()))
    family_cases = {family: [key for key, case in cases.items() if case["family"] == family] for family in families}
    groups = {"all": list(cases), **family_cases}
    per_arm, strict = {}, {}
    for arm in ARMS:
        choices = {prompt["id"]: label(responses[arm][prompt["id"]]) for prompt in prompts}
        correct = {key: choice == answers[key] for key, choice in choices.items()}
        strict[arm] = {case: all(correct[f"{case}-{order}"] for order in ORDERS) for case in cases}
        per_arm[arm] = {}
        for group, members in groups.items():
            count = len(members)
            both = sum(strict[arm][case] for case in members)
            orders = {}
            for order in ORDERS:
                keys = [f"{case}-{order}" for case in members]
                hits = sum(correct[key] for key in keys)
                orders[order] = {"correct": hits, "accuracy": hits / count,
                                 "invalid": sum(choices[key] is None for key in keys)}
            invalid = sum(order["invalid"] for order in orders.values())
            per_arm[arm][group] = {"triples": count, "both_orders_correct": both,
                                   "both_orders_accuracy": both / count,
                                   "order_accuracy": sum(order["correct"] for order in orders.values()) / (2 * count),
                                   "invalid_labels": invalid, "orders": orders}
    paired = {}
    for left, right in PAIRS:
        contrast = {}
        for group, members in groups.items():
            deltas = [strict[left][case] - strict[right][case] for case in members]
            contrast[group] = {"gains": deltas.count(1), "losses": deltas.count(-1), "ties": deltas.count(0),
                               "both_orders_accuracy_delta": sum(deltas) / len(deltas)}
        paired[f"{left}_minus_{right}"] = contrast
    return {"arms": per_arm, "paired_strict": paired,
            "strict_by_triple": {case: {arm: strict[arm][case] for arm in ARMS} for case in cases}}


def check_scoring(plan):
    valid = {"A": "A", " \tB\r\n": "B", "": None, "a": None, "Answer: A": None, "A B": None,
             "B.": None, "`B`": None, "<think>B</think>": None}
    require(all(label(text) == expected for text, expected in valid.items()), "strict label parsing failed")
    answers = plan["answers"]
    simulated = {
        "base": {key: "A" for key in answers},
        "sft": {key: "A" for key in answers},
        "mopd": {key: "A" if answer == "A" else "B." for key, answer in answers.items()},
        "combined": {key: f" {answer}\n" for key, answer in answers.items()},
    }
    report = score(plan, simulated)
    arms = report["arms"]
    require([arms[arm]["all"]["both_orders_correct"] for arm in ARMS] == [0, 0, 0, 48]
            and [arms[arm]["all"]["order_accuracy"] for arm in ARMS] == [.5, .5, .5, 1.0]
            and [arms[arm]["all"]["invalid_labels"] for arm in ARMS] == [0, 0, 48, 0]
            and arms["mopd"]["all"]["orders"][ORDERS[1]]["invalid"] == 48
            and report["paired_strict"]["combined_minus_mopd"]["all"]["gains"] == 48
            and all(counts["gains"] == 8 for group, counts in report["paired_strict"]["combined_minus_mopd"].items()
                    if group != "all"), "synthetic paired scoring failed")


def preflight():
    cases, prompts, answers = corpus()
    server, models = assets()
    protocol = {"version": 1, "scope": "original finite-domain secondary reasoning diagnostic",
                "arm_order": list(ARMS), "option_orders": list(ORDERS), "cpu_ids": sorted(os.sched_getaffinity(0))[:12],
                "chat": "embedded GGUF template; one user turn for analysis, then the assistant analysis and a user label request",
                "backend_options": BACKEND,
                "environment": ENV, "generation": {"analysis": ANALYSIS_GENERATION, "label": LABEL_GENERATION},
                "llama_server": server, "models": models,
                "backend_sha256": checked_hash(REPO / "mopd/gguf.py"), "driver_sha256": checked_hash(Path(__file__)),
                "python": sys.version.split()[0], "primary": "correct in both option orders per triple",
                "label_policy": "analysis-then-label: a free-form analysis of both options, then a grammar-constrained "
                                "single uppercase A or B parsed exactly after stripping whitespace",
                "invalid_policy": "invalid labels are incorrect and counted separately",
                "error_policy": "incomplete requests abort and are retried on resume",
                "paired_analysis": "descriptive gains, losses, ties and strict accuracy deltas overall and by family"}
    plan = {"protocol": protocol, "cases": cases, "prompts": prompts, "answers": answers}
    plan["sha256"] = {key: hash_json(value) for key, value in plan.items()}
    check_scoring(plan)
    return plan


def publish(path, value):
    """Publish a complete JSON file atomically without replacing existing evidence."""
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        try:
            stream.write(json_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
        finally:
            Path(stream.name).unlink()


def present(path):
    require(not path.is_symlink(), f"expected a local path at {path}")
    return path.exists()


def identity(plan_sha, arm, prompt):
    return {"plan_sha256": plan_sha, "arm": arm, "prompt_id": prompt["id"],
            "prompt_sha256": hash_json(prompt["messages"])}


def token_ids(values):
    return isinstance(values, list) and all(type(value) is int and value >= 0 for value in values)


def evidence_text(record, binding, path):
    require(record.get("identity") == binding, f"{path}: evidence differs from the frozen prompt or arm")
    for name, generation in (("analysis", ANALYSIS_GENERATION), ("label", LABEL_GENERATION)):
        subrecord = record.get(name)
        require(isinstance(subrecord, dict) and isinstance(subrecord.get("response"), str)
                and token_ids(subrecord.get("prompt_ids")) and bool(subrecord["prompt_ids"])
                and token_ids(subrecord.get("completion_ids"))
                and len(subrecord["completion_ids"]) <= generation["max_new_tokens"],
                f"{path}: {name} evidence differs from the frozen prompt, arm, or token protocol")
    return record["label"]["response"]


def evaluate(plan, backend_type):
    if not present(OUTPUT):
        OUTPUT.mkdir(mode=0o700)
    require(OUTPUT.is_dir(), f"expected an evidence directory at {OUTPUT}")
    plan_path, report_path = OUTPUT / "plan.json", OUTPUT / "report.json"
    if present(plan_path):
        require(plan_path.read_bytes() == json_bytes(plan), f"{plan_path}: frozen plan differs from preflight")
    else:
        require(all(path.name.startswith(".pending-") for path in OUTPUT.iterdir()),
                "evidence exists without a frozen plan")
        publish(plan_path, plan)
    plan_sha = hash_json(plan)
    protocol = plan["protocol"]
    responses = {arm: {} for arm in ARMS}
    pending = {arm: [] for arm in ARMS}
    for arm in ARMS:
        directory = OUTPUT / arm
        if present(directory):
            require(directory.is_dir(), f"expected an arm directory at {directory}")
        for prompt in plan["prompts"]:
            path = directory / f"{prompt['id']}.json"
            binding = identity(plan_sha, arm, prompt)
            if present(path):
                responses[arm][prompt["id"]] = evidence_text(json.loads(path.read_bytes()), binding, path)
            else:
                pending[arm].append((prompt, path, binding))
    if present(report_path):
        require(not any(pending.values()), "report exists with missing prompt evidence")
        require(report_path.read_bytes() == json_bytes({"plan_sha256": plan_sha, **score(plan, responses)}),
                "existing report disagrees with prompt evidence")
        return report_path

    os.sched_setaffinity(0, protocol["cpu_ids"])
    os.environ.update(protocol["environment"])
    for arm in ARMS:
        if not pending[arm]:
            continue
        (OUTPUT / arm).mkdir(mode=0o700, exist_ok=True)
        print(f"{arm}: generating {len(pending[arm])} of {len(plan['prompts'])} prompts", file=sys.stderr, flush=True)
        with backend_type(protocol["llama_server"]["path"], protocol["models"][arm]["path"],
                          **protocol["backend_options"]) as backend:
            for prompt, path, binding in pending[arm]:
                analysis = backend.generate(prompt["messages"], **ANALYSIS_GENERATION)
                label_messages = prompt["messages"] + [
                    {"role": "assistant", "content": strip_final_label(analysis.text)},
                    {"role": "user", "content": "Final step: reply with exactly A or B."},
                ]
                choice = backend.generate(label_messages, **LABEL_GENERATION)
                record = {"identity": binding,
                          "analysis": {"response": analysis.text, "prompt_ids": analysis.prompt_ids,
                                       "completion_ids": analysis.token_ids},
                          "label": {"response": choice.text, "prompt_ids": choice.prompt_ids,
                                    "completion_ids": choice.token_ids}}
                responses[arm][prompt["id"]] = evidence_text(record, binding, path)
                publish(path, record)
    publish(report_path, {"plan_sha256": plan_sha, **score(plan, responses)})
    return report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify metadata, template parity, and synthetic scoring without evaluation or writes")
    args = parser.parse_args(argv)
    try:
        plan = preflight()
        if args.check:
            cases = plan["cases"].values()
            print(json.dumps({"status": "preflight_passed", "triples": len(cases), "prompts": len(plan["prompts"]),
                              "families": dict(Counter(case["family"] for case in cases)),
                              "input_checks": sum(case["inputs"] for case in cases),
                              "near_miss_mismatches": sum(case["near_miss_mismatches"] for case in cases),
                              "synthetic_scoring": "passed", "sha256": plan["sha256"],
                              "protocol": plan["protocol"]}, indent=2))
            return 0
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(REPO))
        from mopd.gguf import GGUFBackend

        with LOCK.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("another P-MOPD runner holds the GPU lock") from error
            print(evaluate(plan, GGUFBackend), flush=True)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"pmopd-equivalence: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "pmopd-equivalence: interrupted; completed evidence is preserved\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
