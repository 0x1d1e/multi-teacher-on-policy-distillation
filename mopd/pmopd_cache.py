"""Build a train-only Platonic MOPD teacher cache from local reference replay."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import re
import resource
import sys
import tempfile
import unicodedata
from difflib import unified_diff
from itertools import combinations
from pathlib import Path
from time import monotonic

from . import data

SCHEMA_VERSION = 1
VIEW_KINDS = ("spec", "verified_source", "verified_ast", "replay_execution")
EXTRA_VIEW_KINDS = ("verified_patch", "ast_roundtrip")
POOLING = "mean_nonpadding_final_decoder_layer_float32"
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model", "spiece.model",
    "chat_template.jinja", "generation_config.json",
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _text_sha(text):
    return _sha(text.encode("utf-8"))


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _split_audit(train_replay_content):
    families, items, split_sizes = {}, {}, {}
    for split in ("train", "dev", "test"):
        fixtures = data.load_split(split)
        split_sizes[split] = len(fixtures)
        families[split] = {_normalized(fixture.family) for fixture in fixtures}
        content = [text for fixture in fixtures for text in (fixture.prompt, *fixture.files.values())]
        content.extend(action.after for fixture in fixtures for action in fixture.reference_actions
                       if action.kind == "edit")
        if split == "train":
            content.extend(train_replay_content)
        items[split] = {normalized for text in content if (normalized := _normalized(text))}
    for a, b in combinations(items, 2):
        if families[a] & families[b]:
            raise ValueError(f"fixture family overlap between {a} and {b}")
        if items[a] & items[b]:
            raise ValueError(f"exact normalized fixture content overlap between {a} and {b}")
    return {
        "split_sizes": split_sizes,
        "family_counts": {split: len(values) for split, values in families.items()},
        "distinct_normalized_content_counts": {split: len(values) for split, values in items.items()},
        "family_overlap_count": 0,
        "exact_content_overlap_count": 0,
        "method": "NFKC and whitespace collapse of whole prompts, individual fixture files, authored replacements, and train replay output bodies",
        "excluded": "Empty text, shared harness prompts, generic test invocation and bare exit status, view labels",
        "limits": "Whole-item exact matches only. Private tests and held-out execution are outside the audit.",
    }


def _verified_views(fixture, row, *, extra_views):
    task_id = fixture.id
    episode = row["episode"]
    if (row["verified"] is not True or episode["task_id"] != task_id
            or episode["submitted"] is not True or episode["public_passed"] is not True
            or episode["termination"] != "submitted"):
        raise ValueError(f"{task_id}: reference must be verified, submitted, and public-passing")
    expected_files = dict(fixture.files)
    candidate_files = episode["candidate_files"]
    source_paths, observations, blocks = [], [], []
    public_suffix = f"\n\nPublic test command:\n{fixture.public_test}"
    visible_prompts = {
        fixture.prompt + public_suffix,
        fixture.prompt + f"\n\nRun `{fixture.public_test}` for a public smoke check." + public_suffix,
    }
    for planned, step in zip(fixture.reference_actions, episode["steps"], strict=True):
        action = step["action"]
        expected = data.render_reference_action(planned, fixture.public_test)
        if planned.kind == "edit" and action.get("action") == "write":
            expected = {"action": "write", "path": planned.path,
                        "content": expected_files[planned.path].replace(planned.before, planned.after, 1)}
        observation = step["observation"]
        prompt = step["messages"][1]
        if (action != expected or _json(step["raw_response"]) != action
                or prompt["role"] != "user" or prompt["content"] not in visible_prompts
                or step.get("action_failed") or observation.startswith("Action failed:")):
            raise ValueError(f"{task_id}: replay step does not match the trusted fixture")
        if planned.kind == "read" and observation != expected_files[planned.path]:
            raise ValueError(f"{task_id}: replay read does not match the fixture file")
        if planned.kind == "edit":
            before = expected_files[planned.path]
            if before.count(planned.before) != 1:
                raise ValueError(f"{task_id}: authored edit target is ambiguous")
            expected_files[planned.path] = before.replace(planned.before, planned.after, 1)
            source_paths.append(planned.path)
        if planned.kind != "run":
            continue
        status, _, body = observation.partition("\n")
        match = re.fullmatch(r"exit code (-?\d+)", status)
        if match is None or (int(match[1]) == 0) != planned.expect_success:
            raise ValueError(f"{task_id}: unexpected recorded command result")
        if fixture.domain == "commands":
            if planned.command == fixture.public_test:
                phase = "post_workflow_public_test"
            elif not planned.expect_success:
                phase = "pre_workflow_failed_invocation"
            elif planned.command.endswith(" --help"):
                phase = "tool_help"
            else:
                phase = "workflow_invocation"
        else:
            phase = "post_edit" if source_paths else "pre_edit"
        blocks.append(f"[{phase}] {planned.command}\n{observation.rstrip()}")
        observations.append(body)
    if (any(candidate_files.get(path) != text for path, text in expected_files.items())
            or any(not isinstance(text, str) for text in candidate_files.values())):
        raise ValueError(f"{task_id}: submitted files do not match trusted fixture and authored edits")
    extra_paths = candidate_files.keys() - expected_files.keys()
    if extra_paths and (fixture.domain != "commands" or any(path.endswith(".py") for path in extra_paths)):
        raise ValueError(f"{task_id}: unexpected submitted source files")
    if fixture.domain == "commands":
        source_paths = sorted(path for path in fixture.files if path.endswith(".py") and path != data.SMOKE_FILE)
    if not source_paths or not blocks:
        raise ValueError(f"{task_id}: replay lacks verified source or command observations")
    sources = {path: candidate_files[path] for path in source_paths}
    trees = {path: ast.dump(ast.parse(text, filename=path), annotate_fields=False, include_attributes=False)
             for path, text in sources.items()}
    smoke = fixture.files[data.SMOKE_FILE].rstrip()
    texts = [
        f"{fixture.prompt}\n\nPublic test command: {fixture.public_test}\n{data.SMOKE_FILE}\n{smoke}",
        "\n\n".join(f"{path}\n{text.rstrip()}" for path, text in sources.items()),
        "\n\n".join(f"{path}\n{tree}" for path, tree in trees.items()),
        "\n\n".join(blocks),
    ]
    views = dict(zip(VIEW_KINDS, texts, strict=True))
    if extra_views:
        views.update(_derived_views(fixture.files, sources))
    return views, [*sources.values(), *observations]


def _derived_views(initial_files, sources):
    patch, roundtrips = [], []
    for path, text in sources.items():
        patch.extend(unified_diff(initial_files[path].splitlines(keepends=True), text.splitlines(keepends=True),
                                  fromfile=f"a/{path}", tofile=f"b/{path}"))
        tree = ast.parse(text, filename=path, type_comments=True)
        rewritten = ast.unparse(tree)
        reparsed = ast.parse(rewritten, filename=path, type_comments=True)
        if ast.dump(tree) != ast.dump(reparsed):
            raise ValueError(f"{path}: AST roundtrip changed the verified source tree")
        if rewritten != text.strip():
            roundtrips.append(f"{path}\n{rewritten}")
    derived = {}
    if patch:
        derived["verified_patch"] = "".join(patch).rstrip()
    if roundtrips:
        derived["ast_roundtrip"] = "\n\n".join(roundtrips)
    return derived


def _reference_records(directory, *, limit, max_chars, expected_sha=None, extra_views=False):
    manifest_raw = (directory / "manifest.json").read_bytes()
    refs_raw = (directory / "references.jsonl").read_bytes()
    refs_sha = _sha(refs_raw)
    if expected_sha is not None and refs_sha != expected_sha:
        raise ValueError("reference JSONL SHA-256 differs from the requested pin")
    manifest = _json(manifest_raw)
    args = manifest["arguments"]
    if (manifest["schema_version"] != 1 or manifest["status"] != "complete"
            or manifest["stage"] != "references" or args["stage"] != "references" or args["split"] != "train"):
        raise ValueError("expected a completed train reference run")
    fixtures = data.load_split("train", seed=args["seed"], limit=args["limit"], domain=args["domain"])
    task_ids = [fixture.id for fixture in fixtures]
    expected_tasks = [{"id": f.id, "split": f.split, "domain": f.domain, "family": f.family} for f in fixtures]
    raw_rows = refs_raw.splitlines()
    if (not fixtures or manifest["task_ids"] != task_ids or manifest["tasks"] != expected_tasks
            or manifest["summary"]["verified"] != len(fixtures) or len(raw_rows) != len(fixtures)):
        raise ValueError("manifest rows differ from the trusted train fixture selection or count")
    records, replay_content = {}, []
    for index, (fixture, raw) in enumerate(zip(fixtures, raw_rows, strict=True)):
        row = _json(raw)
        if (row["task_id"], row["domain"]) != (fixture.id, fixture.domain):
            raise ValueError(f"reference row {index + 1} differs from the declared train order or domain")
        views, content = _verified_views(fixture, row, extra_views=extra_views and index < limit)
        replay_content.extend(content)
        if index >= limit:
            continue
        texts = [text[:max_chars] for text in views.values()]
        records[fixture.id] = {
            "family": fixture.family, "domain": fixture.domain,
            "kinds": list(views), "texts": texts, "teachers": [],
            "view_sha256": [_text_sha(text) for text in texts],
            "view_char_truncated": [len(full) != len(text) for full, text in zip(views.values(), texts, strict=True)],
            "reference_row_sha256": _sha(raw),
        }
    recorded_sources = manifest["source_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", recorded_sources["data.py"]):
        raise ValueError("manifest is missing a valid fixture source SHA-256")
    current_data_sha = _file_sha(Path(data.__file__))
    return records, {
        "directory": str(directory.resolve()),
        "manifest_sha256": _sha(manifest_raw),
        "references_sha256": refs_sha,
        "verified_count": len(fixtures),
        "recorded_source_sha256": recorded_sources,
        "current_fixture_sha256": current_data_sha,
        "fixture_source_sha256_matches_run": current_data_sha == recorded_sources["data.py"],
        "verification": "Fixture metadata, authored steps, visible prompts, submitted source, and recorded statuses checked. Existing replay verification retained.",
    }, _split_audit(replay_content)


def _teacher_source(directory):
    directory = directory.resolve(strict=True)
    config = _json((directory / "config.json").read_bytes())
    if (directory / "adapter_config.json").exists() or config.get("quantization_config"):
        raise ValueError(f"expected a standalone, unquantized teacher in {directory}")
    if config["model_type"] not in {"lfm3", "qwen3_5", "qwen3_5_text"}:
        raise ValueError(f"unsupported teacher architecture {config['model_type']!r}")
    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    files = ["config.json", *(name for name in TOKENIZER_FILES if (directory / name).is_file())]
    if single.is_file():
        weights = [single.name]
    else:
        weight_map = _json(index.read_bytes())["weight_map"]
        weights = sorted(set(weight_map.values()))
        if not weights or any(Path(name).name != name or not name.endswith(".safetensors") for name in weights):
            raise ValueError(f"invalid safetensors shard names in {index}")
        files.append(index.name)
    if "tokenizer.json" not in files:
        raise ValueError(f"local tokenizer.json is missing in {directory}")
    for name in (*files, *weights):
        if not (directory / name).is_file() or (directory / name).stat().st_size == 0:
            raise ValueError(f"missing or empty teacher file {directory / name}")
    revision = directory.name if directory.parent.name == "snapshots" else config.get("_commit_hash")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        revision = None
    return directory, config, revision, files, weights


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _extract_teacher(source, records, *, device, dtype, max_tokens):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory, config, revision, files, weights = source
    started = monotonic()
    paths = {name: directory / name for name in (*files, *weights)}
    identities = {name: _file_identity(path) for name, path in paths.items()}
    hashes = {name: _file_sha(path) for name, path in paths.items()}
    target = torch.device(device)
    on_cuda = target.type == "cuda"
    if on_cuda:
        # Peak counters require CUDA initialization before the first model load.
        torch.cuda.init()
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(target)
    options = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(directory, **options)
    # Transformers selects the text config and converts the language_model prefix for Qwen3.5.
    model, load_info = AutoModelForCausalLM.from_pretrained(
        directory, **options, use_safetensors=True, attn_implementation="sdpa",
        dtype=getattr(torch, dtype), device_map={"": str(target)}, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if load_info.get(key):
            raise ValueError(f"{directory}: incomplete teacher weight load ({key})")
    model.eval()
    hidden_size = model.config.get_text_config().hidden_size
    vectors, queries, text_tokens, truncated = {}, 0, 0, 0
    with torch.inference_mode():
        for task_id, record in records.items():
            rows = []
            for text in record["texts"]:
                ids = tokenizer(text, add_special_tokens=True, verbose=False)["input_ids"]
                if not ids:
                    raise ValueError(f"{directory}: empty tokenization for {task_id}")
                truncated += len(ids) > max_tokens
                input_ids = torch.tensor([ids[:max_tokens]], device=target)
                mask = torch.ones_like(input_ids)
                hidden = model.model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
                pooled = (hidden.float() * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
                vector = pooled[0].tolist()
                if not _valid_vector(vector, hidden_size):
                    raise ValueError(f"{directory}: invalid pooled hidden state for {task_id}")
                rows.append(vector)
                queries += 1
                text_tokens += input_ids.shape[1]
            vectors[task_id] = rows
    if on_cuda:
        torch.cuda.synchronize(target)
    if any(_file_identity(path) != identities[name] for name, path in paths.items()):
        raise ValueError(f"{directory}: teacher files changed during extraction")
    return vectors, {
        "directory": str(directory), "revision": revision, "model_type": config["model_type"],
        "model_class": type(model).__name__, "transformers_version": transformers.__version__,
        "torch_version": str(torch.__version__), "files_sha256": hashes,
        "config_sha256": hashes["config.json"], "weights_sha256": {name: hashes[name] for name in weights},
        "hidden_size": hidden_size, "queries": queries, "text_tokens": text_tokens,
        "token_truncated_queries": truncated, "seconds": monotonic() - started,
        "process_peak_rss_bytes": _peak_rss_bytes(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(target) if on_cuda else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(target) if on_cuda else None,
    }


def _valid_vector(vector, size):
    return (type(size) is int and size > 0 and isinstance(vector, list) and len(vector) == size
            and all(type(value) is float and math.isfinite(value) for value in vector))


def _validated_records(payload):
    metadata, records = payload["metadata"], payload["records"]
    allowed_kinds = metadata["view_kinds"]
    if (payload["schema_version"] != SCHEMA_VERSION or metadata["split"] != "train"
            or allowed_kinds not in (list(VIEW_KINDS), list(VIEW_KINDS + EXTRA_VIEW_KINDS)) or not isinstance(records, dict)
            or not records or list(records) != metadata["task_ids"] or not metadata["teachers"]):
        raise ValueError("unsupported or inconsistent teacher cache schema")
    sizes = [teacher["hidden_size"] for teacher in metadata["teachers"]]
    train = {fixture.id: fixture for fixture in data.load_split("train")}
    for task_id, record in records.items():
        fixture = train.get(task_id)
        texts, teachers, kinds = record["texts"], record["teachers"], record["kinds"]
        if (fixture is None or (record["family"], record["domain"]) != (fixture.family, fixture.domain)
                or not isinstance(kinds, list) or kinds[:len(VIEW_KINDS)] != list(VIEW_KINDS)
                or kinds != [kind for kind in allowed_kinds if kind in kinds]
                or not isinstance(texts, list) or len(texts) != len(kinds)
                or any(not isinstance(text, str) or not text.strip() or len(text) > metadata["max_chars"] for text in texts)
                or record["view_sha256"] != [_text_sha(text) for text in texts]
                or not isinstance(teachers, list) or len(teachers) != len(sizes)):
            raise ValueError(f"{task_id}: invalid cached task metadata, views, or teacher count")
        if any(not isinstance(rows, list) or len(rows) != len(texts)
               or not all(_valid_vector(row, size) for row in rows)
               for size, rows in zip(sizes, teachers, strict=True)):
            raise ValueError(f"{task_id}: invalid or misaligned cached teacher vectors")
    return records


def load_cache(path) -> dict[str, dict]:
    """Load validated train records in their original task, teacher, and view order."""
    try:
        return _validated_records(_json(Path(path).read_bytes()))
    except (KeyError, TypeError) as error:
        raise ValueError("missing or invalid teacher cache fields") from error


def _write_new_json(output, payload):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temporary, output)
        finally:
            temporary.unlink()


def _positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, type=Path, help="Completed local train reference run directory")
    parser.add_argument("--references-sha256", help="Optional SHA-256 pin of references.jsonl")
    parser.add_argument("--teacher", action="append", type=Path, default=[], help="Local HF model directory, in cache order. Repeat per teacher.")
    parser.add_argument("--output", type=Path, help="Create a new JSON cache here")
    parser.add_argument("--limit", type=_positive, default=18, help="Maximum task count, in reference order (default %(default)s)")
    parser.add_argument("--max-chars", type=_positive, default=4096, help="Maximum characters per view (default %(default)s)")
    parser.add_argument("--max-tokens", type=_positive, default=512, help="Maximum tokens per teacher query (default %(default)s)")
    parser.add_argument("--extra-views", action="store_true", help="Include verified patches and AST roundtrips where available")
    parser.add_argument("--device", default="cuda:0", help="Single CUDA device or cpu (default %(default)s)")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), help="Teacher weight dtype, defaults to BF16 on CUDA and FP32 on CPU")
    parser.add_argument("--validate-only", action="store_true", help="Check reference lineage and optional teacher files without importing or running models")
    args = parser.parse_args(argv)
    if not args.validate_only and (not args.teacher or args.output is None):
        parser.error("cache creation requires --teacher and --output")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", args.device):
        parser.error("--device must be cpu or one CUDA device")
    if not args.validate_only and os.path.lexists(args.output):
        parser.error(f"output already exists: {args.output}")
    started = monotonic()
    try:
        builder_sha = _file_sha(Path(__file__))
        view_kinds = VIEW_KINDS + EXTRA_VIEW_KINDS if args.extra_views else VIEW_KINDS
        records, reference, split_audit = _reference_records(
            args.references, limit=args.limit, max_chars=args.max_chars, expected_sha=args.references_sha256,
            extra_views=args.extra_views,
        )
        view_counts = {kind: sum(kind in record["kinds"] for record in records.values()) for kind in view_kinds}
        sources = [_teacher_source(path) for path in args.teacher]
        if len({source[0] for source in sources}) != len(sources):
            raise ValueError("repeat --teacher with distinct model directories")
        if args.validate_only:
            print(json.dumps({"selected_train_tasks": len(records), "domains": sorted({r["domain"] for r in records.values()}),
                              "view_kinds": list(view_kinds), "view_counts": view_counts, "teacher_directories_checked": len(sources),
                              "reference": reference, "split_audit": split_audit}, sort_keys=True))
            return
        if not args.output.parent.is_dir():
            raise ValueError(f"output parent is not a directory: {args.output.parent}")
        dtype = args.dtype or ("float32" if args.device == "cpu" else "bfloat16")
        teachers = []
        for source in sources:
            print(f"Hashing and extracting teacher {len(teachers) + 1}/{len(sources)} from {source[0]}",
                  file=sys.stderr, flush=True)
            vectors, teacher = _extract_teacher(source, records, device=args.device, dtype=dtype, max_tokens=args.max_tokens)
            teachers.append(teacher)
            for task_id, rows in vectors.items():
                records[task_id]["teachers"].append(rows)
            gc.collect()
            if args.device.startswith("cuda"):
                import torch

                with torch.cuda.device(args.device):
                    torch.cuda.empty_cache()
        metadata = {
            "split": "train", "task_ids": list(records), "reference": reference, "split_audit": split_audit,
            "teacher_order": [str(source[0]) for source in sources], "teachers": teachers,
            "view_kinds": list(view_kinds), "view_counts": view_counts,
            "max_chars": args.max_chars, "max_tokens": args.max_tokens,
            "derived_view_notes": "Patches compare fixture and verified submitted source. AST roundtrips preserve the parsed tree without a replay check.",
            "device": args.device, "dtype": dtype, "pooling": POOLING,
            "tokenization": "Separate local tokenizer per teacher, special tokens enabled, right cut, no padding",
            "seconds_before_serialization": monotonic() - started, "process_peak_rss_bytes": _peak_rss_bytes(),
            "builder_sha256": builder_sha,
        }
        payload = {"schema_version": SCHEMA_VERSION, "metadata": metadata, "records": records}
        _validated_records(payload)
        _write_new_json(args.output, payload)
    except (OSError, ValueError, KeyError, IndexError, TypeError, SyntaxError, RuntimeError) as error:
        parser.exit(1, f"teacher cache error: {error}\n")
    print(f"Created {args.output} with {len(records)} train tasks, {sum(view_counts.values())} views, and {len(teachers)} teachers")


if __name__ == "__main__":
    main()
