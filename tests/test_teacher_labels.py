"""CPU checks for frozen train lineage and single-action GGUF labeling."""

import hashlib
import json
from time import monotonic

import pytest

from mopd import teacher_labels
from mopd.agent import MAX_TOKENS, Generation, SYSTEM_PROMPT, render_prompt
from mopd.data import load_split

_REVISION = "06c1bf24df22f0045948928730f4ac8169a81f30"


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _run(tmp_path, **changes):
    fixtures = load_split("train", limit=5)
    test = {"action": "test"}
    command = {"action": "exec", "command": "python -V"}
    submit = {"action": "submit"}
    interactions = (
        [(test, "exit code 1\nfirst visible failure"), (command, "exit code 2"), (submit, "submitted")],
        [(test, "exit code 0"), (command, "exit code 1\nno following step")],
        [(command, "exit code -1\nvisible error"), (submit, "submitted")],
        [(test, "exit code 0"), (submit, "submitted")],
        [],
    )
    rows = []
    for fixture, interaction in zip(fixtures, interactions, strict=True):
        task = fixture.to_task()
        steps, history = [], []
        for action, observation in interaction:
            raw_response = json.dumps(action)
            steps.append(dict(messages=render_prompt(task, history), raw_response=raw_response,
                              observation=observation, action=action))
            history.append((raw_response, observation))
        rows.append({"task_id": task.id, "candidate": 0, "policy": "pass@1", "private_passed": True,
                     "episode": {"task_id": task.id, "steps": steps, "public_feedback": "GRADE_SENTINEL"}})
    manifest = {
        "schema_version": 1, "status": "complete", "stage": "evaluate",
        "arguments": {"split": "train", "policy": "pass@1"}, "task_ids": [f.id for f in fixtures],
        "tasks": [{"id": f.id, "split": f.split} for f in fixtures],
        "model": {"id": "student/model", "revision": "a" * 40}, "summary": {"secret": "GRADE_SENTINEL"},
    }
    manifest.update(changes)
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_jsonl(run / "candidates.jsonl", rows)
    for grade_file in ("private_grades.jsonl", "results.jsonl", "selections.jsonl"):
        (run / grade_file).symlink_to(tmp_path / "never-read-grades")
    return run, rows, manifest


def _prepare_collection(tmp_path, monkeypatch, run, responses, *, limit=12, startup_timeout_at=None):
    response = iter(responses)
    calls, started = [], []

    class FakeGGUF:
        def __init__(self, **options):
            assert options["ctx_size"] == 4096
            assert options["request_timeout"] == 2
            assert options["enable_thinking"] is False
            self.running = False

        def __enter__(self):
            assert not self.running
            if len(started) == startup_timeout_at:
                raise TimeoutError("llama-server deadline reached during /health")
            self.running = True
            started.append(self)
            return self

        def __exit__(self, *exc):
            assert self.running
            self.running = False

        def generate_until(self, messages, *, max_new_tokens, temperature, seed, deadline):
            assert self.running and max_new_tokens == 128 and temperature == 0 and seed == 0
            assert monotonic() < deadline <= monotonic() + 2
            assert "GRADE_SENTINEL" not in json.dumps(messages)
            calls.append(messages)
            result = next(response)
            if isinstance(result, Exception):
                raise result
            return Generation(result, [42], [24])

    monkeypatch.setattr(teacher_labels, "GGUFBackend", FakeGGUF)
    server = tmp_path / "llama-server"
    server.write_bytes(b"server")
    model = tmp_path / "qwen-00001-of-00002.gguf"
    model.write_bytes(b"first shard")
    model.with_name("qwen-00002-of-00002.gguf").write_bytes(b"second shard")
    output = tmp_path / "labels.jsonl"
    args = ["--trajectories", str(run), "--output", str(output), "--server-path", str(server),
            "--model-path", str(model), "--teacher-revision", _REVISION, "--limit", str(limit),
            "--ctx-size", "4096", "--deadline-seconds", "2", "--max-tokens", "128"]
    return output, calls, started, args


def _collect(tmp_path, monkeypatch, run, responses, *, limit=12):
    output, calls, started, args = _prepare_collection(tmp_path, monkeypatch, run, responses, limit=limit)
    teacher_labels.main(args)
    assert all(not server.running for server in started)
    return output, calls, started, args


@pytest.mark.parametrize("startup_timeout_at", [0, 1], ids=["initial-start", "restart"])
def test_startup_timeout_aborts_collection_without_artifacts(tmp_path, monkeypatch, capsys, startup_timeout_at):
    run, _, _ = _run(tmp_path)
    output, calls, started, args = _prepare_collection(
        tmp_path, monkeypatch, run, [TimeoutError("generation deadline reached")],
        startup_timeout_at=startup_timeout_at,
    )
    with pytest.raises(SystemExit) as error:
        teacher_labels.main(args)
    assert error.value.code == 2
    assert "teacher model startup timed out: llama-server deadline reached during /health" in capsys.readouterr().err
    assert len(calls) == len(started) == startup_timeout_at
    assert all(not server.running for server in started)
    assert not output.exists()
    assert not output.with_suffix(".summary.json").exists()


def test_collect_exact_prefixes_restarts_on_timeout_and_records_schema_rejection(tmp_path, monkeypatch):
    run, rows, _ = _run(tmp_path)
    target = '{"action":"edit","path":"file","old":"a","new":"b"}'
    output, calls, started, args = _collect(
        tmp_path, monkeypatch, run, [target, TimeoutError(), '{"action":"submit","extra":"GRADE_SENTINEL"}',
                                      '{"action":"submit"}'],
    )
    labels, provenance = teacher_labels.validate_teacher_labels(output, trajectories=run)
    summary = json.loads(output.with_suffix(".summary.json").read_bytes())
    assert summary["method"] == "hard_action_transfer"
    assert summary["teacher_actions_executed"] is summary["teacher_logits_used"] is False
    assert summary["counts"] == {"labeled": 2, "timeout": 1, "rejected": 1, "backend_error": 0}
    assert len(started) == 2 and len(calls) == summary["eligible_prefixes"] == 4
    assert [attempt["turn"] for attempt in summary["attempts"]] == [1, 1, 1, 1]
    assert [attempt["selection_reason"] for attempt in summary["attempts"]] == [
        "after_first_visible_failure", "last_sampled_prefix", "after_first_visible_failure", "last_sampled_prefix",
    ]
    for call, row in zip(calls, rows[:4], strict=True):
        messages = row["episode"]["steps"][1]["messages"]
        assert call[0]["content"].startswith(SYSTEM_PROMPT)
        assert call[0] != messages[0] and call[1:] == messages[1:]
    assert labels[0]["messages"] == rows[0]["episode"]["steps"][1]["messages"]
    assert labels[0]["target"] == target
    assert labels[1]["task_id"] == rows[3]["task_id"]
    assert "GRADE_SENTINEL" not in json.dumps(summary)
    assert provenance["source"]["trace_sha256"] == hashlib.sha256((run / "candidates.jsonl").read_bytes()).hexdigest()
    assert provenance["teacher"]["gguf_sha256"]["qwen-00002-of-00002.gguf"] == hashlib.sha256(b"second shard").hexdigest()
    with pytest.raises(SystemExit) as error:
        teacher_labels.main(args)
    assert error.value.code == 2
    assert teacher_labels.validate_teacher_labels(output)[0] == labels


@pytest.mark.parametrize("mutate, message", [
    (lambda manifest, rows: manifest.update(status="running"), "completed baseline or evaluate"),
    (lambda manifest, rows: manifest["arguments"].update(split="dev"), "train-only"),
    (lambda manifest, rows: manifest["arguments"].update(policy="adaptive"), "pass@1"),
    (lambda manifest, rows: manifest["tasks"][-1].update(split="test"), "live train fixtures"),
    (lambda manifest, rows: rows.reverse(), "task IDs differ"),
    (lambda manifest, rows: rows[-1].update(candidate=1), "original pass@1"),
    (lambda manifest, rows: rows[0]["episode"]["steps"][0]["messages"][0].update(content="wrong system"), "prompt contract"),
    (lambda manifest, rows: rows[0]["episode"]["steps"][1]["messages"].pop(), "prompt contract"),
    (lambda manifest, rows: rows[0]["episode"]["steps"][1]["messages"][-1].update(content="wrong obs"), "prompt contract"),
])
def test_source_validation_rejects_non_train_or_invalid_prefixes(tmp_path, mutate, message):
    run, rows, manifest = _run(tmp_path)
    mutate(manifest, rows)
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_jsonl(run / "candidates.jsonl", rows)
    with pytest.raises(ValueError, match=message):
        teacher_labels._source_prefixes(run)


@pytest.mark.parametrize("manifest_routes, argument_route", [
    (True, True), (True, False), (False, True), (False, False),
], ids=["both", "manifest-only", "argument-only", "empty"])
def test_source_validation_rejects_routed_manifests(tmp_path, manifest_routes, argument_route):
    run, rows, manifest = _run(tmp_path)
    fixture = load_split("train", limit=1)[0]
    adapter = str(tmp_path / "adapter")
    manifest["task_ids"] = [fixture.id]
    manifest["tasks"] = [{"id": fixture.id, "split": fixture.split, "domain": fixture.domain,
                          "family": fixture.family}]
    manifest["adapter"] = None
    manifest["routes"] = {fixture.domain: {"path": adapter, "sha256": {
        "adapter_config.json": "a" * 64, "adapter_model.safetensors": "b" * 64,
    }}} if manifest_routes else {}
    manifest["arguments"]["route"] = [[fixture.domain, adapter]] if argument_route else []
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _write_jsonl(run / "candidates.jsonl", rows[:1])

    if manifest_routes or argument_route:
        with pytest.raises(ValueError, match="routed manifests are unsupported"):
            teacher_labels._source_prefixes(run)
    else:
        source, prefixes = teacher_labels._source_prefixes(run)
        assert source["task_count"] == 1
        assert [prefix["task_id"] for prefix in prefixes] == [fixture.id]


def test_dev_task_with_forged_train_metadata_is_rejected(tmp_path):
    run, _, manifest = _run(tmp_path)
    dev_task = load_split("dev", limit=1)[0]
    manifest["task_ids"][0] = manifest["tasks"][0]["id"] = dev_task.id
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="live train fixtures"):
        teacher_labels._source_prefixes(run)


def test_validator_checks_source_and_labels_beyond_digests(tmp_path, monkeypatch):
    run, rows, _ = _run(tmp_path, stage="baseline", arguments={"split": "train"})
    output, calls, _, _ = _collect(tmp_path, monkeypatch, run, ['{"action":"test"}'], limit=1)
    assert len(calls) == 1
    labels, _ = teacher_labels.validate_teacher_labels(output)
    summary_path = output.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_bytes())

    rows[1]["private_passed"] = False
    _write_jsonl(run / "candidates.jsonl", rows)
    with pytest.raises(ValueError, match="source lineage"):
        teacher_labels.validate_teacher_labels(output)
    rows[1]["private_passed"] = True
    _write_jsonl(run / "candidates.jsonl", rows)

    labels[0]["messages"][1]["content"] = "tampered task"
    _write_jsonl(output, labels)
    with pytest.raises(ValueError, match="digest differs"):
        teacher_labels.validate_teacher_labels(output)
    summary["labels_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="original student prefix"):
        teacher_labels.validate_teacher_labels(output)


_MISSING = object()


@pytest.mark.parametrize("field, value", [
    ("options", _MISSING),
    ("options", []),
    ("options.ctx_size", _MISSING),
    ("options.ctx_size", True),
    ("options.ctx_size", 0),
    ("options.gpu_layers", -1),
    ("options.gpu_layers", "automatic"),
    ("options.gpu_layers", False),
    ("options.cpu_moe_layers", -1),
    ("options.cpu_moe_layers", 1.0),
    ("options.startup_timeout", 0.0),
    ("options.startup_timeout", 300),
    ("options.startup_timeout", float("inf")),
    ("options.request_timeout", True),
    ("options.request_timeout", "2.0"),
    ("options.request_timeout", float("nan")),
    ("options.enable_thinking", True),
    ("options.enable_thinking", 0),
    ("options.extra", 0),
    ("temperature", _MISSING),
    ("temperature", 0),
    ("temperature", 0.5),
    ("seed", False),
    ("seed", 1),
    ("max_new_tokens", True),
    ("max_new_tokens", 1.0),
    ("max_new_tokens", 0),
    ("max_new_tokens", MAX_TOKENS + 1),
])
def test_validator_rejects_invalid_teacher_runtime(tmp_path, monkeypatch, field, value):
    run, _, _ = _run(tmp_path)
    output, _, _, _ = _collect(tmp_path, monkeypatch, run, ['{"action":"test"}'], limit=1)
    summary_path = output.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_bytes())
    teacher = summary["teacher"]
    if field.startswith("options."):
        teacher = teacher["options"]
        field = field.removeprefix("options.")
    if value is _MISSING:
        teacher.pop(field)
    else:
        teacher[field] = value
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid teacher GGUF runtime"):
        teacher_labels.validate_teacher_labels(output)


def test_zero_valid_actions_preserves_summary_and_refuses_training(tmp_path, monkeypatch):
    run, _, _ = _run(tmp_path)
    output, _, _, _ = _collect(tmp_path, monkeypatch, run, ["{'action': 'test'}"], limit=1)
    assert output.read_bytes() == b""
    assert json.loads(output.with_suffix(".summary.json").read_bytes())["counts"]["rejected"] == 1
    with pytest.raises(ValueError, match="no valid labels"):
        teacher_labels.validate_teacher_labels(output)
