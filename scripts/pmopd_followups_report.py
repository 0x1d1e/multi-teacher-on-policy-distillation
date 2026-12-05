"""Report paired P-MOPD follow-up outcomes and measured teacher costs as JSON."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics

from mopd.pmopd_report import (
    SEEDS,
    SHA256,
    _adapter_identity,
    _by_domain,
    _contrast,
    _costs,
    _evaluation,
    _evaluation_summary,
    _manifest,
    _numbers,
    _read,
    _recorded_cache_pin,
    _rows,
    _signature,
    _training,
)


REPO = Path(__file__).resolve().parents[1]
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
CACHE_PIN = "3f5ace3a22f10092219d9374582d81068e679788a12f8c7f106ca8338a560e00"
START = REPO / "runs/lfm3-sft-v1/adapter"
TEACHERS = {domain: REPO / f"runs/lfm3-specialist-{domain}-v1/adapter"
            for domain in ("coding", "debugging", "commands")}
ARMS = {
    "mopd-12": ("mopd", 12, 0),
    "combined-12": ("combined", 12, .05),
    "mopd-6": ("followups/mopd-6", 6, 0),
    "combined-6": ("followups/combined-6", 6, .05),
    "combined-low-12": ("followups/combined-low-12", 12, .005),
}
CONTRASTS = (
    ("mopd-12", "mopd-6"), ("combined-12", "combined-6"),
    ("combined-6", "mopd-6"), ("combined-12", "mopd-12"), ("combined-6", "mopd-12"),
    ("combined-low-12", "combined-12"), ("combined-low-12", "mopd-12"),
)
COMMON = {"revision": REVISION, "quantization": "4bit", "max_tokens": 768, "max_turns": 8,
          "max_seconds": 45, "local_files_only": True, "enable_thinking": False, "domain": None}
AUX_CALLS = ("alignment_student_queries", "alignment_live_teacher_queries", "alignment_cached_teacher_examples",
             "jepa_student_queries", "jepa_frozen_base_queries")
MEASURES = ("kl_teacher_queries", "sampled_action_tokens", *AUX_CALLS)


def require(condition, directory, problem):
    if not condition:
        raise ValueError(f"{directory}: {problem}")


def archive_path(value):
    return (REPO / value).resolve()


def check_arguments(directory, arguments, expected):
    for key, value in expected.items():
        require(key in arguments and arguments[key] == value, directory, f"expected {key}={value!r}")


def read_stage(directory, stage):
    status = {"path": str(directory), "status": "missing"}
    if not directory.exists() and not directory.is_symlink():
        return status, None
    require(directory.is_dir(), directory, "expected an evidence directory")
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        require(not manifest_path.is_symlink() and not any((directory / f"{name}.jsonl").exists()
                    for name in ("updates", "results", "candidates")), directory, "run artifacts lack a manifest")
        return {**status, "status": "awaiting_manifest"}, None
    header = _read(manifest_path)
    state = header["status"]
    require(state in ("running", "failed", "complete"), directory, "unknown manifest status")
    require(header["stage"] == stage and header["schema_version"] == 1, directory, "unexpected stage or schema")
    status["status"] = state
    if state != "complete":
        return status, None
    return status, _manifest(directory, stage)


def check_model(directory, manifest):
    arguments = manifest["arguments"]
    model = manifest["model"]
    check_arguments(directory, model, {"revision": REVISION, "id": arguments["model"], "local_files_only": True})
    require(archive_path(model["id"]) == REPO / "runs/models/snapshots" / REVISION,
            directory, "model differs from the pilot snapshot")


def check_tasks(directory, manifest, split, count):
    require(len(manifest["tasks"]) == count and all(task["split"] == split for task in manifest["tasks"]),
            directory, f"expected {count} {split} task records")
    corpus = manifest["source_sha256"]["data.py"]
    require(SHA256.fullmatch(corpus), directory, "invalid corpus SHA-256")
    return corpus


def cache_charge(path):
    record = {"path": str(path), "sha256": CACHE_PIN, "status": "missing"}
    if not path.exists() and not path.is_symlink():
        return record
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == CACHE_PIN, path, "cache SHA-256 differs from the follow-up pin")
    metadata = json.loads(data)["metadata"]
    teachers = [{key: teacher[key] for key in ("revision", "queries", "text_tokens", "seconds")}
                for teacher in metadata["teachers"]]
    return {**record, "status": "verified", "teacher_forwards": sum(t["queries"] for t in teachers),
            "teacher_input_tokens": sum(t["text_tokens"] for t in teachers), "teachers": teachers,
            "seconds_before_serialization": metadata["seconds_before_serialization"]}


def training_counts(rows):
    return {"scheduled_updates": len(rows), "optimizer_steps": sum(row["optimizer_step"] for row in rows),
            "counts": _costs(rows, MEASURES)}


def gradient_summary(updates):
    measurements = [(row.get("platonic") or {}).get("lora_gradient", {}) for row in updates]
    ratios = _numbers(row.get("aux_to_kl_norm_ratio") for row in measurements)
    cosines = _numbers(row.get("cosine") for row in measurements)
    return {"norm_ratio_count": len(ratios), "aux_to_kl_norm_ratio_median": statistics.median(ratios) if ratios else None,
            "aux_to_kl_norm_ratio_max": max(ratios, default=None),
            "cosine_count": len(cosines), "negative_cosine_count": sum(value < 0 for value in cosines)}


def report_training(directory, manifest, seed, steps, weight, cache_info):
    args = manifest["arguments"]
    check_arguments(directory, args, {**COMMON, "seed": seed, "steps": steps, "split": "train", "limit": 12,
                                     "temperature": .2, "chunk_tokens": 96, "learning_rate": 2e-5,
                                     "kl": "reverse", "teacher_routing": "domain", "constrain_actions": False})
    check_model(directory, manifest)
    corpus = check_tasks(directory, manifest, "train", 12)
    require(archive_path(args["adapter"]) == START and manifest["adapter"] == _adapter_identity(START),
            directory, "starting adapter differs from the pilot")
    require({name: archive_path(path) for name, path in args["teacher"]} == TEACHERS
            and manifest["teachers"] == {name: _adapter_identity(path) for name, path in TEACHERS.items()},
            directory, "teacher adapters differ from the pilot")
    pin = _recorded_cache_pin(directory, manifest, required=bool(weight))
    require(pin == (CACHE_PIN if weight else None), directory, "unexpected training cache pin")
    require(not weight or cache_info["status"] == "verified", directory, "pinned cache file is missing")
    for field in ("alignment_weight", "jepa_weight", "shuffle_alignment", "shuffle_jepa"):
        expected = weight if field.endswith("weight") else False
        require(args.get(field, 0) == expected and (manifest.get("platonic") or {}).get(field, 0) == expected,
                directory, f"unexpected {field}")
    summary = manifest["summary"]
    adapter = _adapter_identity(directory / "adapter")["sha256"]
    require(summary["adapter"]["sha256"] == adapter, directory, "saved adapter SHA-256 differs from the manifest")
    require(summary["steps"] == steps and summary["optimizer_steps"] + summary["skipped_steps"] == steps,
            directory, "training summary disagrees with the scheduled updates")
    rows = _training(directory, manifest)
    updates = sorted(_rows(directory, "updates"), key=lambda row: row["update"])
    for row, update in zip(rows, updates, strict=True):
        require(type(update["optimizer_step"]) is bool and update["teacher"] == row["domain"], directory,
                "invalid optimizer or teacher-routing record")
        costs = row["cost"]
        known_queries = costs["kl_teacher_queries"]
        costs["sampled_action_tokens"] = (0 if known_queries == 0 else costs["update_target_tokens"]
                                          if known_queries is not None else None)
        for key in AUX_CALLS:
            if not weight or (known_queries == 0 and "platonic" not in update):
                require(costs[key] in (None, 0), directory, f"unexpected auxiliary work for {key}")
                costs[key] = 0
            require(costs[key] is None or (type(costs[key]) is int and costs[key] >= 0), directory,
                    f"invalid counter {key}")
    return rows, {
        **_by_domain(rows, training_counts), "seed": seed, "steps": steps, "task_ids": manifest["task_ids"],
        "corpus_sha256": corpus, "adapter_sha256": adapter, "cache_sha256": pin,
        "source_sha256": {key: manifest["source_sha256"].get(key) for key in
                          ("agent.py", "experiments.py", "model.py", "pmopd.py", "sandbox.py", "training.py")},
        "gradients": gradient_summary(updates),
    }


def dev_summary(rows):
    summary = _evaluation_summary(rows)
    return {key: summary[key] for key in ("task_seed_count", "private_pass_at_1", "private_graded_pass_rate",
                                          "private_grade_status_counts", "public_pass_at_1", "visible_failure")}


def report_dev(directory, manifest, adapter):
    require(manifest["adapter"]["sha256"] == adapter, directory, "evaluation adapter differs from its source adapter")
    require(archive_path(manifest["arguments"]["adapter"]) == archive_path(manifest["adapter"]["path"]),
            directory, "evaluation adapter path disagrees with its manifest")
    observations = _evaluation(directory, manifest)
    grades = Counter(row["task_id"] for row in _rows(directory, "private_grades", optional=True) if row["selected"])
    selected = {task_id for task_id, row in observations.items() if row["private_grade_status"] != "no_selection"}
    require(grades == Counter(selected), directory, "selected private grade records differ from the results")
    count = len(observations)
    summary = manifest["summary"]["policies"]["pass@1"]
    private = sum(row["private_passed"] is True for row in observations.values())
    public = sum(row["public_passed"] is True for row in observations.values())
    require(summary["task_count"] == count and summary["selected_private_pass_rate"] == private / count
            and summary["selected_public_pass_rate"] == public / count, directory,
            "evaluation summary disagrees with recorded outcomes")
    signature = _signature(manifest)
    return (signature, observations), {**_by_domain(observations.values(), dev_summary), "protocol": signature}


def pair_counts(entries):
    gains = sum(delta == 1 for _, delta in entries)
    losses = sum(delta == -1 for _, delta in entries)
    paired = sum(delta is not None for _, delta in entries)
    return {"matched_tasks": len(entries), "known_private_pairs": paired, "positive_flips": gains,
            "negative_flips": losses, "mean_private_pass_delta": (gains - losses) / paired if paired else None}


def paired_report(evaluations, arm, baseline, draws, rng):
    result = _contrast(evaluations, arm, baseline, draws=draws, rng=rng)
    tasks = result.pop("tasks")
    result["by_seed"] = {}
    for seed in SEEDS:
        left, right = evaluations.get((arm, seed)), evaluations.get((baseline, seed))
        if seed in result["unavailable_seeds"]:
            if left is not None and right is not None:
                result["unavailable_seeds"][seed] = {
                    "reason": result["unavailable_seeds"][seed],
                    "signature_differences": sorted(key for key in left[0] if left[0][key] != right[0][key]),
                }
            continue
        entries = [(task_id, task["by_seed"][seed]["private_pass_delta"])
                   for task_id, task in tasks.items() if seed in task["by_seed"]]
        domains = sorted({tasks[task_id]["domain"] for task_id, _ in entries})
        result["by_seed"][seed] = {
            **pair_counts(entries), "negative_flip_task_ids": [task_id for task_id, delta in entries if delta == -1],
            "by_domain": {domain: pair_counts([(task_id, delta) for task_id, delta in entries
                                               if tasks[task_id]["domain"] == domain]) for domain in domains},
        }
    return result


def training_deltas(training, arm, baseline):
    def totals(record):
        return {"scheduled_updates": record["scheduled_updates"], "optimizer_steps": record["optimizer_steps"],
                **{key: value["total"] for key, value in record["counts"].items()}}

    differences = {}
    for seed in SEEDS:
        left, right = training.get((arm, seed)), training.get((baseline, seed))
        if left is not None and right is not None:
            a, b = totals(left["overall"]), totals(right["overall"])
            differences[seed] = {
                "comparison_minus_baseline": {key: a[key] - b[key] if None not in (a[key], b[key]) else None
                                              for key in a},
                "changed_sources": [key for key in left["source_sha256"]
                                    if left["source_sha256"][key] != right["source_sha256"][key]],
            }
    return differences


def report(root, sft_dirs, draws, random_seed):
    require(root.is_dir(), root, "expected a pilot evidence root")
    cache_info = cache_charge(root / "teacher-cache.json")
    arms, evaluations, training, schedules = {}, {}, {}, {}
    for arm, (stem, steps, weight) in ARMS.items():
        arms[arm] = {"alignment_weight": weight, "jepa_weight": weight, "scheduled_updates": steps, "by_seed": {}}
        train_rows, dev_rows = [], []
        for seed in SEEDS:
            train_dir = root / f"{stem}-s{seed}"
            dev_dir = train_dir.with_name(f"{train_dir.name}-dev")
            train_status, train_manifest = read_stage(train_dir, "onpolicy-distill")
            dev_status, dev_manifest = read_stage(dev_dir, "evaluate")
            arms[arm]["by_seed"][seed] = {"train": train_status, "dev": dev_status}
            if train_manifest is not None:
                rows, details = report_training(train_dir, train_manifest, seed, steps, weight, cache_info)
                train_rows.extend(rows)
                train_status.update(details)
                schedule = (train_status["corpus_sha256"], train_manifest["tasks"])
                require(schedules.setdefault(seed, schedule) == schedule, train_dir,
                        "training schedule or corpus differs across arms at the same seed")
                training[arm, seed] = train_status
            if dev_manifest is not None:
                require(train_manifest is not None, dev_dir, "completed evaluation requires completed training evidence")
                check_arguments(dev_dir, dev_manifest["arguments"], {**COMMON, "split": "dev", "limit": 16, "seed": 37,
                                "temperature": 0, "policy": "pass@1", "recover_snapshot": False, "native_tools": False,
                                "constrain_actions": False, "grade_all_attempts": False, "grader_seconds": 30, "route": None})
                check_model(dev_dir, dev_manifest)
                require(check_tasks(dev_dir, dev_manifest, "dev", 16) == train_status["corpus_sha256"], dev_dir,
                        "evaluation and training corpus hashes disagree")
                evaluations[arm, seed], details = report_dev(dev_dir, dev_manifest, train_status["adapter_sha256"])
                dev_rows.extend(evaluations[arm, seed][1].values())
                dev_status.update(details)
        if train_rows:
            arms[arm]["observed_training"] = {
                **_by_domain(train_rows, training_counts), "seeds": [seed for seed in SEEDS if (arm, seed) in training],
            }
        if dev_rows:
            arms[arm]["observed_dev"] = {
                **_by_domain(dev_rows, dev_summary), "seeds": [seed for seed in SEEDS if (arm, seed) in evaluations],
            }
    require(len({corpus for corpus, _ in schedules.values()}) <= 1, root, "training corpus differs across seeds")

    rng = random.Random(random_seed)
    paired = [paired_report(evaluations, arm, baseline, draws, rng) for arm, baseline in CONTRASTS]
    for result in paired:
        result["training_by_seed"] = training_deltas(training, result["comparison"], result["baseline"])

    sft = []
    for directory in sft_dirs:
        status, manifest = read_stage(directory, "evaluate")
        sft.append(status)
        if manifest is None:
            continue
        archived, details = report_dev(directory, manifest, _adapter_identity(START)["sha256"])
        status.update(details)
        status["paired_flips"] = [paired_report({**evaluations, **{("sft", seed): archived for seed in SEEDS}},
                                                arm, "sft", draws, rng) for arm in ARMS]

    return {
        "schema_version": 1, "root": str(root), "arms": arms, "one_time_cache_charge": cache_info,
        "paired_contrasts": paired, "archived_sft": sft,
        "pinned_inputs": {"revision": REVISION, "cache_sha256": CACHE_PIN,
                          "start_adapter_sha256": _adapter_identity(START)["sha256"] if training else None,
                          "teacher_adapter_sha256": {name: _adapter_identity(path)["sha256"]
                                                     for name, path in TEACHERS.items()} if training else None},
        "methods": {
            "costs": "Live KL teacher forwards count one routed teacher call per sampled action chunk. Exact totals require all updates. Auxiliary live calls, cached examples and one-time cache extraction are separate.",
            "outcomes": "Known private outcomes count missing selections as failures. Visible recovery means a test succeeds after an observed command or test failure, before any private-grade comparison.",
            "pairing": "Comparison minus baseline. Match protocol and tasks within training seed, then average seed deltas per task. SFT uses the same archived run for each compatible seed.",
            "inference": "Exploratory percentile family-cluster bootstrap and two-sided family sign-flip p-values. P-values are unadjusted.",
            "draws": draws, "random_seed": random_seed,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=REPO / "runs/pmopd-v1")
    parser.add_argument("--sft-dir", action="append", type=Path, help="archived SFT dev directory, repeatable")
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=73043)
    args = parser.parse_args(argv)
    if args.draws < 100:
        parser.error("--draws must be at least 100")
    root = args.root.resolve()
    sft_dirs = args.sft_dir or [root.parent / name for name in ("lfm3-sft-dev-v1", "lfm3-sft-snapshot-dev-v1")]
    try:
        print(json.dumps(report(root, sft_dirs, args.draws, args.random_seed), sort_keys=True, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"pmopd-followups-report: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
