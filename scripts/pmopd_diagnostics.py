"""Reproduce P-MOPD diagnostics from local training artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from statistics import mean, median

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "runs/pmopd-v1"
CACHE_PIN = "3f5ace3a22f10092219d9374582d81068e679788a12f8c7f106ca8338a560e00"
TOKENS = re.compile(r"\w+|[^\w\s]")
ALPHAS = (1.0, 0.1, 0.01, 0.001)
MIXED_WEIGHTS = (0.5, 0.75, 0.25, 1.0, 0.0)
RIDGE_WEIGHTS = {"lexical_ridge": (1.0,), "semantic_ridge": (0.0,), "mixed_ridge": MIXED_WEIGHTS}
ARMS = ("compute", "alignment", "jepa", "combined", "shuffle-alignment", "shuffle-jepa")
SEEDS = (37, 43)
PERMUTATION_DRAWS = 100_000
PERMUTATION_SEED = 73_043


def pinned_cache(root):
    path = root / "teacher-cache.json"
    cache = path.read_bytes()
    digest = hashlib.sha256(cache).hexdigest()
    if digest != CACHE_PIN:
        raise ValueError(f"{path}: expected teacher cache SHA-256 {CACHE_PIN}, got {digest}")
    return json.loads(cache)["records"], digest


def cpu_numpy():
    # NumPy's BLAS runtime reads its thread limits on import.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
                     "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "2"
    import numpy as np

    return np


def cosine_kernel(np, vectors):
    embeddings = np.array(vectors)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings @ embeddings.T


def routing_report(root):
    records, digest = pinned_cache(root)
    np = cpu_numpy()
    task_ids = sorted(records)
    tasks = [records[task_id] for task_id in task_ids]
    task_families = np.array([task["family"] for task in tasks])
    family_rows = {family: np.flatnonzero(task_families == family) for family in sorted(set(task_families))}
    domain_counts = Counter(task["domain"] for task in tasks)
    domains = sorted(domain_counts)
    labels = np.array([domains.index(task["domain"]) for task in tasks])
    targets = np.eye(len(domains))[labels]

    spec_indices = [task["kinds"].index("spec") for task in tasks]
    token_sets = [set(TOKENS.findall(task["texts"][index].casefold()))
                  for task, index in zip(tasks, spec_indices)]
    lexical = np.array([[len(left & right) / len(left | right) for right in token_sets] for left in token_sets])
    semantic = np.zeros_like(lexical)
    for teacher in range(2):
        semantic += cosine_kernel(np, [task["teachers"][teacher][index] for task, index in zip(tasks, spec_indices)])
    semantic /= 2
    kernels = {weight: weight * lexical + (1 - weight) * semantic for weight in MIXED_WEIGHTS}

    def ridge_predict(kernel, alpha, train, test):
        dual = np.linalg.solve(kernel[np.ix_(train, train)] + alpha * np.eye(train.size), targets[train])
        return (kernel[np.ix_(test, train)] @ dual).argmax(axis=1)

    neighbors = {"lexical_1nn": lexical, "semantic_1nn": semantic}
    predictions = {name: np.empty_like(labels) for name in (*neighbors, *RIDGE_WEIGHTS)}
    inner_selections = {name: {} for name in RIDGE_WEIGHTS}
    for family, test in family_rows.items():
        outer_train = task_families != family
        train = np.flatnonzero(outer_train)
        for name, kernel in neighbors.items():
            nearest = kernel[np.ix_(test, train)].argmax(axis=1)
            predictions[name][test] = labels[train[nearest]]

        inner_folds = [(np.flatnonzero(outer_train & (task_families != inner_family)), validation)
                       for inner_family, validation in family_rows.items() if inner_family != family]
        for name, weights in RIDGE_WEIGHTS.items():
            best_correct = -1
            for weight, alpha in product(weights, ALPHAS):
                correct = sum(
                    int(np.count_nonzero(ridge_predict(kernels[weight], alpha, inner_train, validation)
                                         == labels[validation]))
                    for inner_train, validation in inner_folds
                )
                if correct > best_correct:
                    best_correct, best_weight, best_alpha = correct, weight, alpha
            inner_selections[name][family] = {
                "inner_correct": best_correct,
                "inner_total": train.size,
                "lexical_weight": best_weight,
                "ridge_alpha": best_alpha,
            }
            predictions[name][test] = ridge_predict(kernels[best_weight], best_alpha, train, test)

    metrics = {}
    for name, predicted in predictions.items():
        correct = predicted == labels
        count_correct = int(np.count_nonzero(correct))
        confusion = {
            actual: {guess: int(np.count_nonzero((labels == i) & (predicted == j))) for j, guess in enumerate(domains)}
            for i, actual in enumerate(domains)
        }
        macro_recall = sum(confusion[domain][domain] / domain_counts[domain] for domain in domains) / len(domains)
        metrics[name] = {
            "accuracy": count_correct / len(tasks),
            "confusion": confusion,
            "correct": count_correct,
            "correct_by_family": {family: int(np.count_nonzero(correct[rows])) for family, rows in family_rows.items()},
            "inner_selections": inner_selections.get(name),
            "macro_domain_recall": macro_recall,
            "predictions": {task_id: domains[index] for task_id, index in zip(task_ids, predicted)},
        }

    paired = []
    for comparison, baseline in (("semantic_ridge", "lexical_ridge"), ("mixed_ridge", "lexical_ridge"),
                                 ("semantic_1nn", "lexical_1nn")):
        baseline_correct = predictions[baseline] == labels
        comparison_correct = predictions[comparison] == labels
        net = {family: metrics[comparison]["correct_by_family"][family] - metrics[baseline]["correct_by_family"][family]
               for family in family_rows}
        observed = sum(net.values())
        extreme = sum(abs(sum(sign * gain for sign, gain in zip(signs, net.values()))) >= abs(observed)
                      for signs in product((-1, 1), repeat=len(net)))
        paired.append({
            "accuracy_delta": observed / len(tasks),
            "baseline": baseline,
            "comparison": comparison,
            "exploratory_exact_family_sign_flip_p": extreme / 2**len(net),
            "gains": int(np.count_nonzero(comparison_correct & ~baseline_correct)),
            "losses": int(np.count_nonzero(baseline_correct & ~comparison_correct)),
            "net_correct_by_family": net,
        })

    return {
        "cache_sha256": digest,
        "count": len(tasks),
        "domain_counts": domain_counts,
        "families": len(family_rows),
        "method": {
            "alphas": ALPHAS,
            "inner": ("Nested leave-family-out on the remaining families. Maximize number correct, "
                      "ties choose first listed mixture then first ridge alpha."),
            "inputs": ("Original specification view only. Two L2-normalized teacher embeddings, and sets of "
                       "Unicode words and nonwhitespace punctuation from the same casefolded text."),
            "kernel": ("Cosine mean of the two teachers; lexical Jaccard; convex kernel mixture. "
                       "Solve one-hot ridge dual against remaining task labels with no intercept or label reweighting."),
            "limits": ("Train-family cross-validation only. The endpoint predicts fixture-domain labels. "
                       "Specialist utility and out-of-corpus transfer are unmeasured. Sign flips are exploratory "
                       "and the folds share training inputs."),
            "mixed_lexical_weights": MIXED_WEIGHTS,
            "outer": "Leave one entire train family out. Task IDs are sorted and output classes are alphabetical.",
        },
        "metrics": metrics,
        "paired": paired,
        "schema_version": 1,
    }


def blocked_view(np, view, families, triangle, permuted_pairs, draws):
    left = np.zeros((len(families), len(triangle[0])))
    right = np.zeros_like(left)
    family_r = dict.fromkeys(families)
    varying_text_families = 0
    for index, (family, tasks) in enumerate(families.items()):
        view_indices = [task["kinds"].index(view) for task in tasks]
        if len({task["view_sha256"][i] for task, i in zip(tasks, view_indices)}) == 1:
            continue
        varying_text_families += 1
        for teacher, centered in enumerate((left, right)):
            vectors = [task["teachers"][teacher][i] for task, i in zip(tasks, view_indices)]
            pairs = cosine_kernel(np, vectors)[triangle]
            centered[index] = pairs - pairs.mean()
        denominator = np.linalg.norm(left[index]) * np.linalg.norm(right[index])
        if denominator > 0:
            family_r[family] = float(left[index] @ right[index] / denominator)

    observed = p_value = null_95th = None
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator > 0:
        observed = float(left.ravel() @ right.ravel() / denominator)
        # Each permutation preserves the centered norm and only reorders the second teacher's pairs.
        contributions = (left[:, None, :] * right[:, permuted_pairs]).sum(axis=2)
        null = contributions[np.arange(len(families)), draws].sum(axis=1) / denominator
        extreme = int(np.count_nonzero(null >= observed - 1e-12))
        p_value = (extreme + 1) / (len(draws) + 1)
        null_95th = float(np.quantile(null, 0.95))
    return {
        "families_with_distinct_variant_texts": varying_text_families,
        "within_family_centered_pearson_r": observed,
        "permutation_one_sided_p": p_value,
        "null_95th_percentile": null_95th,
        "family_r": family_r,
    }


def block_permutation_report(root):
    records, digest = pinned_cache(root)
    np = cpu_numpy()
    groups = {}
    for _, task in sorted(records.items()):
        groups.setdefault(task["family"], []).append(task)
    families = dict(sorted(groups.items()))
    common_views = [view for view in next(iter(records.values()))["kinds"]
                    if all(view in task["kinds"] for task in records.values())]

    triangle = np.triu_indices(4, k=1)
    pair_count = len(triangle[0])
    pair_index = np.zeros((4, 4), dtype=int)
    pair_index[triangle] = pair_index[triangle[::-1]] = np.arange(pair_count)
    permutations_in_order = np.array(list(permutations(range(4))))
    permuted_pairs = pair_index[permutations_in_order[:, triangle[0]], permutations_in_order[:, triangle[1]]]
    rng = np.random.default_rng(PERMUTATION_SEED)
    draws = rng.integers(len(permutations_in_order), size=(PERMUTATION_DRAWS, len(families)))
    views = {view: blocked_view(np, view, families, triangle, permuted_pairs, draws) for view in common_views}

    ranked = sorted((result["permutation_one_sided_p"] or 1.0, view) for view, result in views.items())
    adjusted = 0.0
    for rank, (p_value, view) in enumerate(ranked):
        adjusted = max(adjusted, min(1.0, (len(ranked) - rank) * p_value))
        views[view]["holm_adjusted_p"] = adjusted

    return {
        "cache_sha256": digest,
        "families": len(families),
        "tasks": len(records),
        "pairs_per_family": pair_count,
        "method": ("For each view and teacher, L2-normalize the four variant vectors within each family, form the six "
                   "unordered cosine similarities, and subtract their family mean. Compute Pearson r across all "
                   "centered within-family pairs. For the one-sided positive agreement null, permute only Qwen variant "
                   "labels, independently and uniformly within each of the 12 families. Calculate the plus-one Monte "
                   "Carlo p-value and Holm adjustment across the four prespecified common views. The conditional null "
                   "is exchangeable variant identities within family. This probe is descriptive of the train cache "
                   "and retains variation from lexical overlap and other within-family properties."),
        "monte_carlo_draws": PERMUTATION_DRAWS,
        "rng_seed": PERMUTATION_SEED,
        "degenerate_views": ("Verified source and AST each have a single exact text for all four variants in every "
                             "family. Their observed correlations and null quantiles are undefined. They contribute "
                             "p=1 placeholders to the four-test Holm correction."),
        "views": views,
    }


def update_path(root, arm, seed):
    return root / f"{arm}-s{seed}" / "updates.jsonl"


def platonic_updates(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line).get("platonic") or {}


def measured_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def gradient_summary(path):
    cosines, ratios, opposing = [], [], []
    for update in platonic_updates(path):
        measurement = update.get("lora_gradient") or {}
        cosine = measurement.get("cosine")
        ratio = measurement.get("aux_to_kl_norm_ratio")
        has_cosine = measured_number(cosine)
        has_ratio = measured_number(ratio)
        if has_cosine:
            cosines.append(cosine)
        if has_ratio:
            ratios.append(ratio)
        if has_cosine and has_ratio:
            opposing.append(max(0.0, -cosine) * ratio)
    return {
        "measured_cosines": len(cosines),
        "negative_cosines": sum(cosine < 0 for cosine in cosines),
        "median_cosine": median(cosines) if cosines else None,
        "minimum_cosine": min(cosines, default=None),
        "max_conflicting_fraction_of_aux_gradient_norm": max((max(0.0, -cosine) for cosine in cosines), default=None),
        "median_aux_to_kl_norm_ratio": median(ratios) if ratios else None,
        "max_aux_to_kl_norm_ratio": max(ratios, default=None),
        "negative_parallel_update_in_kl_norm_units_max": max(opposing, default=None),
    }


def gradient_report(root):
    return {
        "method": ("From measured pre-clip KL and auxiliary LoRA gradients, compute the fraction of the auxiliary "
                   "norm a projection orthogonal to a conflicting KL gradient would remove. This predicts a local "
                   "gradient change at existing weights only. No projected-gradient model was trained."),
        "arms": {arm: {str(seed): gradient_summary(update_path(root, arm, seed)) for seed in SEEDS} for arm in ARMS},
    }


def auxiliary_target_summary(updates):
    correlations, cosines = [], []
    strata = Counter()
    transitions = context_failed = target_failed = same_tool_and_outcome = 0
    for update in updates:
        correlation = (update.get("alignment") or {}).get("target_prediction_pearson")
        if measured_number(correlation):
            correlations.append(correlation)
        prediction = update.get("jepa") or {}
        examples = prediction.get("loss_examples") or 0
        if not examples:
            continue
        cosine = prediction.get("cosine")
        if measured_number(cosine):
            cosines.append(cosine)
        context, target = prediction["context"], prediction["target"]
        transitions += examples
        context_failed += examples * context["failed"]
        target_failed += examples * target["failed"]
        same_tool_and_outcome += examples * (context["tool"] == target["tool"] and context["failed"] == target["failed"])
        if (stratum := prediction.get("shuffle_stratum")) is not None:
            strata[stratum] += examples
    return {
        "updates": len(updates),
        "mean_training_alignment_pearson_r": mean(correlations) if correlations else None,
        "mean_training_observation_prediction_cosine": mean(cosines) if cosines else None,
        "jepa_supervised_transitions": transitions,
        "jepa_context_failed": context_failed,
        "jepa_target_failed": target_failed,
        "jepa_alternate_strata": strata,
        "jepa_supervised_context_target_same_tool_and_outcome": same_tool_and_outcome,
    }


def auxiliary_targets_report(root):
    return {
        "seeds": SEEDS,
        "scope": ("Realized train-loop measurements on the target assigned in each arm. Transition counts record "
                  "evaluated loss examples, including arms with a zero loss weight. The target distribution differs "
                  "between shuffled JEPA and matched JEPA. Cosines and correlations summarize training targets."),
        "arms": {arm: auxiliary_target_summary([update for seed in SEEDS
                                                for update in platonic_updates(update_path(root, arm, seed))])
                 for arm in ARMS},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    reports = {
        "routing": routing_report,
        "gradient": gradient_report,
        "block-permutation": block_permutation_report,
        "auxiliary-targets": auxiliary_targets_report,
    }
    parser.add_argument("topic", choices=reports)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(reports[args.topic](args.root), indent=2, sort_keys=True, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
