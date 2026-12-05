"""Report fixed pass@1 P-MOPD pilot runs using matched tasks and training seeds."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys


ARMS = ("mopd", "compute", "alignment", "jepa", "combined", "shuffle-alignment", "shuffle-jepa")
SEEDS = (37, 43)
CONTRASTS = (
    ("compute", "mopd"),
    *((arm, baseline) for arm in ARMS[2:] for baseline in ARMS[:2]),
    ("alignment", "shuffle-alignment"), ("jepa", "shuffle-jepa"),
    ("combined", "shuffle-alignment"), ("combined", "shuffle-jepa"),
)
TASK_COST = ("seconds", "generated_tokens", "prompt_tokens", "total_tokens", "turns", "attempts",
             "private_grade_seconds", "seconds_including_private_grade")
AUXILIARY_COST = {
    "alignment": ("student_queries", "student_tokens", "live_teacher_queries", "cached_teacher_examples"),
    "jepa": ("student_queries", "student_tokens", "frozen_base_queries", "frozen_base_tokens",
             "eligible_transitions", "loss_examples"),
}
PRIVATE_OUTCOMES = {"pass": True, "fail": False, "no_selection": False, "unsubmitted": False,
                    "unverified_snapshot": False}
EXIT_CODE = re.compile(r"exit code (-?\d+)$")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(root, name, *, optional=False):
    path = root / f"{name}.jsonl"
    if optional and not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _index(rows, key, label):
    indexed = {}
    for row in rows:
        value = row[key]
        if value in indexed:
            raise ValueError(f"duplicate {label}: {value}")
        indexed[value] = row
    return indexed


def _manifest(root, stage):
    path = root / "manifest.json"
    if not path.is_file():
        raise ValueError(f"partial run at {root}: manifest.json is missing")
    manifest = _read(path)
    if manifest["status"] == "running":
        raise ValueError(f"run at {root} is still marked running. Resume after it completes, or use a fresh root for a retry.")
    if manifest["status"] != "complete":
        raise ValueError(f"run at {root} is {manifest['status']}. Inspect the evidence and use a fresh root for a retry.")
    if manifest["stage"] != stage or manifest.get("schema_version") != 1:
        raise ValueError(f"expected a complete schema-v1 {stage} run at {root}")
    if not manifest["task_ids"] or list(_index(manifest["tasks"], "id", root)) != manifest["task_ids"]:
        raise ValueError(f"manifest task records disagree at {root}")
    return manifest


def _failure_trace(candidate):
    if candidate is None:
        return None
    steps = candidate["episode"]["steps"]
    public_command = None
    if steps:
        for message in steps[0].get("messages", []):
            if message["role"] == "user":
                public_command = message["content"].rpartition("\n\nPublic test command:\n")[2].strip()
                break
    failure = success = None
    for index, step in enumerate(steps, 1):
        action = step["action"] or {}
        name = action.get("action")
        exit_code = EXIT_CODE.fullmatch(step["observation"].partition("\n")[0])
        if name not in {"exec", "test"} or not exit_code:
            continue
        code = int(exit_code[1])
        if code != 0 and failure is None:
            failure = {"turn": index, "action": name, "exit_code": code}
        runs_test = name == "test" or (public_command and action.get("cwd", ".") == "."
                                      and action.get("command", "").strip() == public_command)
        if failure is not None and code == 0 and runs_test:
            success = index
            break
    return {"first_failure": failure, "later_test_success_turn": success}


def _evaluation(root, manifest):
    if manifest["arguments"]["policy"] != "pass@1":
        raise ValueError(f"expected pass@1 evaluation at {root}")
    results = _index(_rows(root, "results"), "task_id", f"result in {root}")
    candidates = _index(_rows(root, "candidates", optional=True), "task_id", f"candidate in {root}")
    if results.keys() != set(manifest["task_ids"]) or not candidates.keys() <= results.keys():
        raise ValueError(f"result or candidate task set disagrees with the manifest at {root}")
    grades = _index([row for row in _rows(root, "private_grades", optional=True) if row["selected"]],
                    "task_id", f"selected private grade in {root}")
    observations = {}
    for task in manifest["tasks"]:
        task_id = task["id"]
        row, candidate = results[task_id], candidates.get(task_id)
        grade = grades.get(task_id)
        status = row["private_grade_status"]
        passed = PRIVATE_OUTCOMES.get(status)
        if (row["policy"] != "pass@1" or row["requested_candidates"] != 1 or row["domain"] != task["domain"]
                or row["attempts"] != int(candidate is not None) or row["selected"] not in (None, 0)
                or (row["selected"] == 0 and candidate is None)
                or (passed is not None and row["private_passed"] != passed)
                or (grade is not None and (row["selected"] != 0 or grade["status"] != status))):
            raise ValueError(f"inconsistent evaluation evidence for {task_id} at {root}")
        if candidate is not None and (candidate["candidate"] != 0 or candidate["policy"] != "pass@1"
                                      or candidate["domain"] != task["domain"]):
            raise ValueError(f"unexpected candidate for {task_id} at {root}")
        costs = {key: row.get(key) for key in ("seconds", "generated_tokens", "prompt_tokens", "attempts",
                                                "peak_vram_bytes")}
        costs["turns"] = candidate.get("turns") if candidate is not None else 0
        costs["private_grade_seconds"] = grade.get("seconds") if grade else (0 if status == "no_selection" else None)
        for key, first, second in (("total_tokens", "prompt_tokens", "generated_tokens"),
                                   ("seconds_including_private_grade", "seconds", "private_grade_seconds")):
            costs[key] = costs[first] + costs[second] if None not in (costs[first], costs[second]) else None
        observations[task_id] = {
            "family": task["family"], "domain": task["domain"], "public_passed": row["public_passed"],
            "private_passed": passed, "private_grade_status": status, "cost": costs,
            "failure_trace": _failure_trace(candidate),
        }
    return observations


def _kl_queries(candidate, update, chunk_tokens):
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        return None
    steps = candidate.get("episode", {}).get("steps")
    if steps is None or any("token_ids" not in step for step in steps):
        return None
    lengths = [len(step["token_ids"]) for step in steps if step["token_ids"]]
    if not lengths and not update["optimizer_step"] and update.get("skip_reason") == "no_sampled_actions":
        return 0
    target_tokens = (update["metrics"] or {}).get("target_tokens")
    if not update["optimizer_step"] or target_tokens is None:
        return None
    if not lengths or sum(lengths) != target_tokens:
        raise ValueError(f"KL target token count differs from sampled actions for update {update['update']}")
    # Each chunk scores once with the routed teacher and once with the student.
    return sum((length + chunk_tokens - 1) // chunk_tokens for length in lengths)


def _training(root, manifest):
    updates = _index(_rows(root, "updates"), "update", f"update in {root}")
    candidates = _index(_rows(root, "candidates"), "update", f"training candidate in {root}")
    task_ids = manifest["task_ids"]
    domains = {task["id"]: task["domain"] for task in manifest["tasks"]}
    steps = manifest["arguments"]["steps"]
    chunk_tokens = manifest["arguments"].get("chunk_tokens")
    if updates.keys() != set(range(steps)) or candidates.keys() != updates.keys():
        raise ValueError(f"expected {steps} training updates and rollouts at {root}")
    if sum(row["optimizer_step"] for row in updates.values()) != manifest["summary"]["optimizer_steps"]:
        raise ValueError(f"optimizer-step count disagrees with the summary at {root}")
    training_rows = []
    for index in range(steps):
        update, candidate = updates[index], candidates[index]
        task = task_ids[index % len(task_ids)]
        domain = domains[task]
        if (any(row["task_id"] != task or row["domain"] != domain for row in (update, candidate))
                or candidate["candidate"] != 0):
            raise ValueError(f"training task or domain mismatch for update {index} at {root}")
        metrics = update["metrics"] or {}
        kl_queries = _kl_queries(candidate, update, chunk_tokens)
        costs = {
            "rollout_seconds": candidate.get("seconds"), "rollout_prompt_tokens": candidate.get("prompt_tokens"),
            "rollout_generated_tokens": candidate.get("generated_tokens"), "rollout_turns": candidate.get("turns"),
            "update_seconds": metrics.get("seconds"), "update_prompt_tokens": metrics.get("prompt_tokens"),
            "update_target_tokens": metrics.get("target_tokens"),
            "kl_student_queries": kl_queries, "kl_teacher_queries": kl_queries,
        }
        auxiliary = update.get("platonic", {})
        costs["auxiliary_seconds"] = auxiliary.get("seconds")
        for name, keys in AUXILIARY_COST.items():
            costs.update({f"{name}_{key}": auxiliary.get(name, {}).get(key) for key in keys})
        training_rows.append({"domain": domain, "optimizer_step": update["optimizer_step"],
                              "public_passed": candidate["public_passed"], "cost": costs})
    return training_rows


def _recorded_cache_pin(root, manifest, *, required):
    arguments = manifest["arguments"]
    pin = arguments.get("platonic_cache_sha256")
    recorded = (manifest.get("platonic") or {}).get("cache_sha256")
    if not required and arguments.get("platonic_cache") is None and pin is None and recorded is None:
        return None
    if not arguments.get("platonic_cache") or not isinstance(pin, str) or not SHA256.fullmatch(pin):
        raise ValueError(f"{root}: training manifest lacks a valid cache SHA-256 pin")
    if recorded != pin:
        raise ValueError(f"{root}: recorded cache SHA-256 disagrees with the training pin")
    return pin


def _expected_arg_matches(key, expected, actual):
    if key in {"adapter", "platonic_cache"} and expected is not None:
        return actual is not None and Path(actual).resolve() == expected.resolve()
    if key == "teacher":
        return {name: Path(path).resolve() for name, path in actual} == {
            name: path.resolve() for name, path in expected
        }
    return expected == actual


@cache
def _adapter_identity(path):
    from .experiments import _adapter_identity as identify

    identity = identify(path)
    return {**identity, "path": str(identity["path"])}


def _validate_run(argv):
    from .data import load_split
    from .experiments import _parser, _validate_args

    if_present = argv[:1] == ["--if-present"]
    expected = _parser().parse_args(argv[1:] if if_present else argv)
    _validate_args(expected)
    root, stage = expected.run_dir, expected.stage
    if if_present and not root.exists() and not root.is_symlink():
        return
    manifest = _manifest(root, stage)
    historical_defaults = {"alignment_weight": 0, "jepa_weight": 0, "shuffle_alignment": False,
                           "shuffle_jepa": False, "recover_snapshot": False}
    planned = vars(expected)
    for key in sorted((planned.keys() | manifest["arguments"].keys()) - {"run_dir"}):
        value = planned.get(key, historical_defaults.get(key))
        actual = manifest["arguments"].get(key, historical_defaults.get(key))
        if not _expected_arg_matches(key, value, actual):
            raise ValueError(f"{root}: argument {key} is {actual!r}, expected {value!r}")
    fixtures = load_split(expected.split, seed=expected.seed, limit=expected.limit, domain=expected.domain)
    if [{"id": f.id, "family": f.family, "domain": f.domain, "split": f.split} for f in fixtures] != manifest["tasks"]:
        raise ValueError(f"{root}: fixture sequence differs from the planned split and seed")
    if manifest["adapter"] != _adapter_identity(expected.adapter):
        raise ValueError(f"{root}: starting or evaluation adapter differs from recorded evidence")
    if stage == "onpolicy-distill":
        cache_path = getattr(expected, "platonic_cache", None)
        pin = _recorded_cache_pin(root, manifest, required=cache_path is not None)
        if cache_path is not None:
            with cache_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != pin:
                raise ValueError(f"{root}: cache content differs from the verified pin {pin}")
        if manifest["teachers"] != {name: _adapter_identity(path) for name, path in expected.teacher}:
            raise ValueError(f"{root}: teachers differ from recorded evidence")
        if manifest["summary"]["adapter"] != _adapter_identity(root / "adapter"):
            raise ValueError(f"{root}: saved adapter differs from recorded evidence")
        _training(root, manifest)
    else:
        _evaluation(root, manifest)


def _rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _numbers(values):
    return [value for value in values if type(value) in (int, float) and math.isfinite(value)]


def _costs(rows, fields):
    costs = {}
    for key in fields:
        values = _numbers(row["cost"].get(key) for row in rows)
        costs[key] = {
            "status": "unknown" if not values else ("complete" if len(values) == len(rows) else "partial"),
            "observed_count": len(values), "row_count": len(rows),
            "observed_sum": sum(values) if values else None,
            "total": sum(values) if values and len(values) == len(rows) else None,
            "mean_observed": statistics.mean(values) if values else None,
        }
    return costs


def _evaluation_summary(rows):
    statuses = Counter(row["private_grade_status"] for row in rows)
    traces = [row for row in rows if row["failure_trace"] is not None]
    failures = [row for row in traces if row["failure_trace"]["first_failure"] is not None]
    private = [row["private_passed"] for row in rows if row["private_passed"] is not None]
    failed_private = [row["private_passed"] for row in failures if row["private_passed"] is not None]
    peaks = _numbers(row["cost"]["peak_vram_bytes"] for row in rows)
    return {
        "task_seed_count": len(rows),
        "private_pass_at_1": _rate(sum(private), len(private)),
        "private_graded_pass_rate": _rate(statuses["pass"], statuses["pass"] + statuses["fail"]),
        "private_grade_status_counts": dict(statuses),
        "public_pass_at_1": _rate(sum(row["public_passed"] for row in rows), len(rows)),
        "visible_failure": {
            "trace_count": len(traces), "trace_missing_count": len(rows) - len(traces),
            "failure_rate": _rate(len(failures), len(traces)),
            "later_observed_test_pass_rate": _rate(sum(row["failure_trace"]["later_test_success_turn"] is not None
                                                      for row in failures), len(failures)),
            "private_pass_at_1_given_failure": _rate(sum(failed_private), len(failed_private)),
            "private_outcome_unknown_count": len(failures) - len(failed_private),
            "private_grade_status_counts": dict(Counter(row["private_grade_status"] for row in failures)),
        },
        "native_task_cost": _costs(rows, TASK_COST),
        "peak_vram_bytes": max(peaks, default=None),
    }


def _training_summary(rows):
    return {"scheduled_updates": len(rows), "optimizer_steps": sum(row["optimizer_step"] for row in rows),
            "public_rollout_pass_rate": _rate(sum(row["public_passed"] for row in rows), len(rows)),
            "cost_and_query_counts": _costs(rows, rows[0]["cost"]) if rows else {}}


def _by_domain(rows, summarize):
    domains = defaultdict(list)
    for row in rows:
        domains[row["domain"]].append(row)
    return {"overall": summarize(rows), "by_domain": {key: summarize(value) for key, value in sorted(domains.items())}}


def _signature(manifest):
    args = manifest["arguments"]
    fields = ("model", "revision", "quantization", "local_files_only", "split", "limit", "seed", "policy",
              "temperature", "max_tokens", "max_turns", "max_seconds", "domain", "grader_seconds",
              "grade_all_attempts", "enable_thinking", "native_tools", "constrain_actions", "recover_snapshot", "route")
    signature = {key: args.get(key, False if key in {"native_tools", "constrain_actions", "recover_snapshot"}
                               else None) for key in fields}
    signature.update({key: manifest.get(key) for key in ("public_grading", "private_grading", "agent_prompt_sha256")})
    signature["corpus_sha256"] = manifest.get("source_sha256", {}).get("data.py")
    signature["task_ids"] = manifest["task_ids"]
    return signature


def _cluster_inference(groups, *, draws, rng):
    if len(groups) < 2:
        return {"status": "insufficient_families", "bootstrap_95_ci": None, "sign_flip_p": None}
    counts = [len(values) for values in groups]
    totals = [sum(values) for values in groups]
    population = list(zip(totals, counts))
    bootstrap = []
    for _ in range(draws):
        sample = rng.choices(population, k=len(population))
        bootstrap.append(sum(value for value, _ in sample) / sum(count for _, count in sample))
    bootstrap.sort()
    observed = abs(sum(totals))
    exact = len(groups) <= 16
    signs = (itertools.product((-1, 1), repeat=len(groups)) if exact
             else (rng.choices((-1, 1), k=len(groups)) for _ in range(draws)))
    extreme = sum(abs(sum(sign * value for sign, value in zip(flip, totals))) + 1e-12 >= observed for flip in signs)
    return {
        "status": "exploratory", "bootstrap_95_ci": [bootstrap[int(q * (draws - 1))] for q in (0.025, 0.975)],
        "bootstrap_draws": draws, "sign_flip_method": "exact" if exact else "monte_carlo",
        "sign_flip_p": extreme / 2**len(groups) if exact else (extreme + 1) / (draws + 1),
    }


def _contrast(runs, arm, baseline, *, draws, rng):
    pairs = defaultdict(list)
    unavailable = {}
    for seed in SEEDS:
        left, right = runs.get((arm, seed)), runs.get((baseline, seed))
        if left is None or right is None:
            unavailable[seed] = "missing_evaluation"
            continue
        if left[0] != right[0]:
            unavailable[seed] = "incompatible_evaluation_protocol_or_task_order"
            continue
        for task_id in sorted(left[1].keys() & right[1].keys()):
            comparison, reference = left[1][task_id], right[1][task_id]
            if any(comparison[key] != reference[key] for key in ("family", "domain")):
                raise ValueError(f"matched evaluation task metadata differs for {task_id}")
            pairs[task_id].append((seed, comparison, reference))

    tasks = {}
    families = defaultdict(list)
    n_pairs = n_outcome_pairs = 0
    for task_id, entries in sorted(pairs.items()):
        task_deltas, by_seed = [], {}
        family, domain = entries[0][1]["family"], entries[0][1]["domain"]
        for seed, comparison, reference in entries:
            if (comparison["family"], comparison["domain"]) != (family, domain):
                raise ValueError(f"task metadata differs across training seeds for {task_id}")
            delta = None
            if comparison["private_passed"] is not None and reference["private_passed"] is not None:
                delta = int(comparison["private_passed"]) - int(reference["private_passed"])
                task_deltas.append(delta)
            cost_delta = {}
            for key in TASK_COST:
                first, second = comparison["cost"][key], reference["cost"][key]
                cost_delta[key] = first - second if first is not None and second is not None else None
            by_seed[seed] = {"comparison": comparison, "baseline": reference, "private_pass_delta": delta,
                             "public_pass_delta": int(comparison["public_passed"]) - int(reference["public_passed"]),
                             "native_task_cost_delta": cost_delta}
        mean = statistics.mean(task_deltas) if task_deltas else None
        if mean is not None:
            families[family].append(mean)
        n_pairs += len(entries)
        n_outcome_pairs += len(task_deltas)
        tasks[task_id] = {"domain": domain, "family": family, "paired_training_seeds": len(entries),
                          "private_outcome_pairs": len(task_deltas), "mean_private_pass_delta": mean, "by_seed": by_seed}
    task_means = list(itertools.chain.from_iterable(families.values()))
    return {
        "comparison": arm, "baseline": baseline, "unavailable_seeds": unavailable,
        "matched_tasks": len(tasks), "matched_task_seed_pairs": n_pairs, "private_outcome_pairs": n_outcome_pairs,
        "private_outcome_tasks": len(task_means), "family_count": len(families),
        "family_task_counts": {key: len(value) for key, value in sorted(families.items())},
        "mean_private_pass_delta": statistics.mean(task_means) if task_means else None,
        "inference": _cluster_inference([values for _, values in sorted(families.items())], draws=draws, rng=rng),
        "tasks": tasks,
    }


def _report(root, *, draws, seed):
    evaluation_runs = {}
    missing = []
    summaries = {}
    cache_pin = None
    for arm in ARMS:
        eval_rows, train_rows, by_seed = [], [], {}
        for training_seed in SEEDS:
            train_dir = root / f"{arm}-s{training_seed}"
            dev_dir = train_dir.with_name(f"{train_dir.name}-dev")
            record = {}
            trained_adapter = None
            training_pin = None
            for stage, directory, key in (("onpolicy-distill", train_dir, "train"), ("evaluate", dev_dir, "dev")):
                if not directory.exists() and not directory.is_symlink():
                    missing.append({"arm": arm, "training_seed": training_seed, "stage": stage, "path": str(directory)})
                    continue
                manifest = _manifest(directory, stage)
                if key == "train":
                    if manifest["arguments"]["seed"] != training_seed:
                        raise ValueError(f"training seed disagrees with run name at {directory}")
                    training_pin = _recorded_cache_pin(directory, manifest, required=arm != "mopd")
                    if arm == "mopd" and training_pin is not None:
                        raise ValueError(f"{directory}: stock MOPD evidence used a cache")
                    if training_pin is not None:
                        if cache_pin is not None and training_pin != cache_pin:
                            raise ValueError(f"{directory}: training cache pin differs across pilot arms or seeds")
                        cache_pin = training_pin
                    rows = _training(directory, manifest)
                    train_rows.extend(rows)
                    record[key] = _by_domain(rows, _training_summary)
                    record[key]["arguments"] = manifest["arguments"]
                    record[key]["task_ids"] = manifest["task_ids"]
                    record[key]["auxiliary_provenance"] = manifest.get("platonic")
                    trained_adapter = manifest["summary"].get("adapter")
                else:
                    if arm != "mopd" and training_pin is None:
                        raise ValueError(f"{directory}: cannot verify cache identity without pinned training evidence")
                    if trained_adapter and manifest["adapter"] != trained_adapter:
                        raise ValueError(f"{directory}: evaluation adapter differs from its training evidence")
                    observations = _evaluation(directory, manifest)
                    evaluation_runs[arm, training_seed] = (_signature(manifest), observations)
                    rows = list(observations.values())
                    eval_rows.extend(rows)
                    record[key] = _by_domain(rows, _evaluation_summary)
                    record[key]["private_grading_mode"] = manifest.get("private_grading")
                    record[key]["protocol"] = _signature(manifest)
                    record[key]["tasks"] = observations
                record[key].update(path=str(directory), manifest_elapsed_seconds=manifest.get("elapsed_seconds"))
            if record:
                by_seed[training_seed] = record
        summaries[arm] = {"by_seed": by_seed, "dev": _by_domain(eval_rows, _evaluation_summary),
                          "train": _by_domain(train_rows, _training_summary)}

    rng = random.Random(seed)
    contrasts = [_contrast(evaluation_runs, arm, baseline, draws=draws, rng=rng) for arm, baseline in CONTRASTS]
    ordered = sorted((result for result in contrasts if result["inference"]["sign_flip_p"] is not None),
                     key=lambda result: result["inference"]["sign_flip_p"])
    adjusted = 0.0
    for rank, result in enumerate(ordered):
        inference = result["inference"]
        adjusted = max(adjusted, min(1.0, (len(CONTRASTS) - rank) * inference["sign_flip_p"]))
        inference["holm_p"] = adjusted
    for result in contrasts:
        result["inference"].setdefault("holm_p", None)
    return {
        "schema_version": 1, "root": str(root), "cache_sha256": cache_pin, "arms": summaries, "missing_runs": missing,
        "paired_contrasts": contrasts,
        "methods": {
            "private_pass_at_1": "Known task outcomes include no selection and unsubmitted as failures. Graded-only rates use pass/fail grades.",
            "failure_trace": "First observed exec/test nonzero exit code, then exit code 0 from a later test action or an exec of the exact public test command from the repository root. Trusted grades are separate.",
            "native_task_cost": "Result seconds include the rollout and public verification. Selected private grading seconds are reported separately. Training uses rollout and update costs recorded in their respective streams.",
            "query_counts": "KL counts are one student score and one routed teacher score per chunk of each sampled action, checked against the recorded target token count. Auxiliary counts come from per-update Platonic metrics. Missing counters are unknown. Cached teacher examples are reported separately.",
            "pairing": "Deltas are comparison minus baseline. Match evaluation protocol, task and training seed. Average repeat seeds within each task and weight tasks equally. Combined comparisons with single shuffled controls change more than shuffling.",
            "inference": "Resample task families as blocks for a percentile interval. Flip the sign jointly for every task in each family for a two-sided test. The analysis is exploratory, especially with few families.",
            "multiplicity": "Holm uses the full planned family. Unavailable contrasts are treated as p=1 for adjustment and shown as null.",
            "planned_contrast_count": len(CONTRASTS), "random_seed": seed, "draws": draws,
        },
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs/pmopd-v1"))
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=73043)
    try:
        if argv[:1] == ["--validate-run"]:
            _validate_run(argv[1:])
        else:
            args = parser.parse_args(argv)
            if args.draws < 100:
                parser.error("--draws must be at least 100")
            print(json.dumps(_report(args.root, draws=args.draws, seed=args.random_seed), sort_keys=True,
                             indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"pmopd-report: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
