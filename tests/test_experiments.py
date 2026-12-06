"""CPU-only checks for experiment policies, CLI training, and evidence."""

import dataclasses
import hashlib
import json
from threading import RLock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch
from tokenizers.decoders import ByteLevel

from mopd import agent, data, experiments, model, swe_traces, teacher_labels, training

REVISION = "a" * 40
TEACHER_REVISION = "b" * 40
MODEL = "student/model"
MESSAGES = [{"role": "system", "content": agent.SYSTEM_PROMPT}, {"role": "user", "content": "task"}]


def _save_adapter(path):
    path.mkdir()
    (path / "adapter_model.safetensors").write_bytes(b"placeholder")
    (path / "adapter_config.json").write_text("{}")


def _args(stage, run, adapter=None):
    options = [stage, "--run-dir", str(run), "--model", MODEL, "--revision", REVISION, "--device", "cuda:0",
               "--quantization", "4bit", "--local-files-only", "--seed", "3", "--steps", "1", "--learning-rate", "0.01"]
    if adapter is not None:
        options.extend(["--adapter", str(adapter)])
    if stage in {"onpolicy-distill", "cross-onpolicy"}:
        options.extend(["--split", "train", "--limit", "1", "--max-tokens", "16", "--max-turns", "4",
                        "--max-seconds", "1", "--temperature", "0"])
    return options


def _task(monkeypatch):
    task = agent.Task("task-1", "task", {data.SMOKE_FILE: ""}, "", "coding")
    fixture = SimpleNamespace(id=task.id, family="family", domain=task.domain, split="train", to_task=lambda: task)
    monkeypatch.setattr(data, "load_split", lambda *args, **kwargs: [fixture])
    return task


@pytest.mark.parametrize("catalog", [None, "v1", "v2"])
def test_references_cli_loads_catalog_and_preserves_implicit_manifest(tmp_path, monkeypatch, catalog):
    task = _task(monkeypatch)
    load = Mock(wraps=data.load_split)
    monkeypatch.setattr(data, "load_split", load)
    replay = Mock(return_value=agent.Episode(task.id, 0, submitted=True, public_passed=True))
    monkeypatch.setattr(data, "materialize_reference", replay)
    run = tmp_path / "references"
    args = ["references", "--run-dir", str(run), "--split", "train", "--limit", "1", "--domain", "coding",
            "--seed", "4", "--max-tokens", "16", "--max-turns", "4", "--max-seconds", "1"]
    if catalog is not None:
        args.extend(["--catalog", catalog])
    assert experiments.main(args) == 0
    load.assert_called_once_with("train", seed=4, limit=1, domain="coding", catalog=catalog or "v1")
    manifest = experiments._read_json(run / "manifest.json")
    assert ("catalog" in manifest["arguments"]) is (catalog is not None)
    assert manifest["arguments"].get("catalog") == catalog
    assert manifest["task_ids"] == [task.id]
    replay.assert_called_once()


def test_report_pairs_archived_v1_with_explicit_v1_only(tmp_path):
    runs = []
    for name, catalog in (("archived", {}), ("explicit", {"catalog": "v1"}), ("frontier", {"catalog": "v2"})):
        run = tmp_path / name
        run.mkdir()
        runs.append(run)
        experiments._write_json(run / "manifest.json", {
            "status": "complete", "stage": "baseline", "summary": {}, "source_sha256": {"data.py": "data-pin"},
            "arguments": {"split": "train", "seed": 3, "max_tokens": 16, "max_turns": 4,
                          "max_seconds": 1, "temperature": 0, **catalog},
        })
        experiments._write_json(run / "results.jsonl", {"policy": "pass@1", "task_id": "same", "private_passed": True})
    paired, = experiments._report(runs)["paired_selected_private_pass_deltas"]
    assert paired["baseline"] == f"{runs[0]}:pass@1" and paired["comparison"] == f"{runs[1]}:pass@1"
    assert paired["delta"] == 0


def test_v2_onpolicy_cli_rejects_v1_only_platonic_cache(tmp_path, monkeypatch, capsys):
    run = tmp_path / "onpolicy"
    load = Mock()
    monkeypatch.setattr(data, "load_split", load)
    args = _args("onpolicy-distill", run, tmp_path / "adapter") + [
        "--catalog", "v2", "--teacher", "coding=unused", "--kl", "reverse",
        "--platonic-cache", "unused", "--platonic-cache-sha256", "1" * 64,
    ]
    with pytest.raises(SystemExit) as stopped:
        experiments.main(args)
    assert stopped.value.code == 1
    assert "--platonic-cache requires the v1 fixture catalog" in capsys.readouterr().err
    load.assert_not_called()


def _step(ids, *, action=None, observation=""):
    return agent.Step(MESSAGES, "raw action text", ids, [3], action, observation)


def _render_step_history(task, steps):
    history = []
    for step in steps:
        step.messages = agent.render_prompt(task, history)
        step.raw_response = json.dumps(step.action)
        history.append((step.raw_response, step.observation))


@pytest.mark.parametrize("policy", ["adaptive", "fixed"])
def test_evaluation_retries_use_visible_feedback_only_for_adaptive_policy(monkeypatch, policy):
    task = _task(monkeypatch)
    fixture, = data.load_split("train")
    task.prompt = "x" * agent.MAX_TASK_CHARS
    prompts = []
    episodes = iter([
        agent.Episode(task.id, 0, steps=[_step([1], action={"action": "test"},
                                              observation="exit code 1\nvisible test failure")],
                      public_feedback="unused verifier text", error="internal error details"),
        agent.Episode(task.id, 32, submitted=True, candidate_files=task.files, public_passed=True),
        agent.Episode(task.id, 64, submitted=True, candidate_files=task.files, public_passed=True),
    ])

    def rollout(backend, attempt, *, feedback="", **kwargs):
        assert attempt == task
        prompts.append(agent.render_prompt(attempt, feedback=feedback))
        return next(episodes)

    monkeypatch.setattr(agent, "run_episode", rollout)
    trusted_grade = Mock(side_effect=[False, True])
    private_grade = Mock()
    monkeypatch.setattr(data, "grade_public", trusted_grade)
    monkeypatch.setattr(data, "grade_episode", private_grade)
    args = SimpleNamespace(max_tokens=6, max_turns=6, max_seconds=10, temperature=0.0)
    rows, _ = experiments._policy_candidates(object(), fixture, args, Mock(), policy=policy, k=3, seed=0)

    first_prompt = agent.render_prompt(task)
    assert prompts[0] == first_prompt
    if policy == "adaptive":
        retry_prompt = prompts[1][1]["content"]
        assert "visible test failure" in retry_prompt
        assert "unused verifier text" not in retry_prompt
        assert "internal error details" not in retry_prompt
        assert "failed the trusted public checks" in prompts[2][1]["content"]
        assert "visible test failure" not in prompts[2][1]["content"]
    else:
        assert prompts == [first_prompt] * 3
    assert [row["public_grade_status"] for row in rows] == ["unsubmitted", "fail", "pass"]
    assert experiments._selection(rows) == 2
    assert trusted_grade.call_count == 2
    private_grade.assert_not_called()


@pytest.mark.parametrize(("mode", "status", "selected", "private_status"), [
    ("disabled", "unsubmitted", 1, "unsubmitted"),
    ("pass", "pass", 0, "pass"),
    ("fail", "fail", 1, "unverified_snapshot"),
    ("tampered", "smoke_file_changed", 1, "unverified_snapshot"),
])
def test_evaluate_snapshot_recovery_uses_trusted_public_selection(tmp_path, monkeypatch, mode, status, selected,
                                                                private_status):
    run = tmp_path / "evaluate"
    fixture = data.Fixture(
        id="test-recovery", split="dev", family="test", domain="commands", prompt="Fix the answer.",
        files={"answer.txt": "initial", data.SMOKE_FILE: "assert open('answer.txt').read() == 'fixed'\n"},
        public_test=f"python {data.SMOKE_FILE}",
        private_test="assert open('answer.txt').read() == 'fixed', 'PRIVATE_EXPECTATION'\n",
        reference_actions=(),
    )
    task = fixture.to_task()
    monkeypatch.setattr(data, "load_split", lambda *args, **kwargs: [fixture])
    trusted_public = Mock(wraps=data.grade_public)
    private_grade = Mock(wraps=data.grade_candidate)
    monkeypatch.setattr(data, "grade_public", trusted_public)
    monkeypatch.setattr(data, "grade_candidate", private_grade)

    first, explicit, verifier = [MagicMock() for _ in range(3)]
    sandbox = Mock(side_effect=[first, explicit, verifier])
    monkeypatch.setattr(agent, "Sandbox", sandbox)
    kept_files = dict(task.files)
    if mode == "tampered":
        kept_files[data.SMOKE_FILE] = "assert True\n"
    workspace = first.__enter__.return_value
    workspace.write.side_effect = kept_files.__setitem__
    workspace.snapshot.side_effect = lambda: (dict(kept_files), ["answer.txt"], 0)
    workspace.execute.return_value = agent.CommandResult(0, "workspace says pass", False)
    explicit.__enter__.return_value.snapshot.return_value = (task.files, [], 0)
    verifier.__enter__.return_value.execute.return_value = agent.CommandResult(0, "", False)

    answer = "wrong" if mode == "fail" else "fixed"
    actions = [{"action": "write", "path": "answer.txt", "content": answer}, {"action": "test"}, {"action": "submit"}]
    scripted = iter(actions)
    generation = Mock(side_effect=lambda *args, **kwargs: agent.Generation(
        json.dumps(next(scripted)), [101, 102], [3],
    ))
    monkeypatch.setattr(model, "ModelBackend", Mock(return_value=SimpleNamespace(generate=generation)))
    args = ["evaluate", "--run-dir", str(run), "--model", MODEL, "--revision", REVISION, "--device", "cuda:0",
            "--quantization", "4bit", "--split", "dev", "--limit", "1", "--seed", "3", "--temperature", "0",
            "--max-tokens", "10", "--max-turns", "4", "--max-seconds", "10", "--policy", "fixed", "--k", "2",
            "--grade-all-attempts"]
    if mode != "disabled":
        args.append("--recover-snapshot")
    assert experiments.main(args) == 0

    recovered, submitted = experiments._read_rows(run / "candidates.jsonl")
    selection, = experiments._read_rows(run / "selections.jsonl")
    result, = experiments._read_rows(run / "results.jsonl")
    grades = list(experiments._read_rows(run / "private_grades.jsonl"))
    episode = recovered["episode"]
    assert episode["termination"] == "turn_limit" and not episode["submitted"] and submitted["episode"]["submitted"]
    assert episode["recovered_snapshot"] is (mode != "disabled")
    assert episode["recovery_status"] == ("disabled" if mode == "disabled" else "captured")
    assert episode["public_passed"] is None and episode["public_feedback"] == ""
    assert recovered["public_grade_status"] == status
    assert selection["selected"] == result["selected"] == selected
    assert result["private_passed"] is (mode == "pass")
    assert [grade["status"] for grade in grades] == [private_status, "fail"]
    assert trusted_public.call_count == (2 if mode in {"pass", "fail"} else 1)
    assert private_grade.call_count == (2 if mode == "pass" else 1)
    if mode == "pass":
        call = private_grade.call_args_list[0]
        assert call.args == (fixture, kept_files) and call.kwargs["executable_files"] == ["answer.txt"]
    prompt_calls = [call.args[0] for call in generation.call_args_list]
    assert "PRIVATE_EXPECTATION" not in json.dumps([recovered, submitted, selection, grades, prompt_calls])
    assert [step["action"] for step in episode["steps"]] == actions[:2]
    assert [recovered[key] for key in ("turns", "action_turns", "generated_tokens", "prompt_tokens")] == [2, 2, 4, 2]
    assert generation.call_count == sandbox.call_count == 3
    assert workspace.snapshot.call_count == int(mode != "disabled")
    workspace.execute.assert_called_once_with(task.public_test)


@pytest.mark.parametrize(("start", "grade_calls"), [(8, 1), (10, 0)])
def test_recovered_snapshot_public_grade_shares_attempt_deadline(monkeypatch, start, grade_calls):
    task = _task(monkeypatch)
    fixture, = data.load_split("train")
    episode = agent.Episode(task.id, 0, candidate_files=task.files, recovered_snapshot=True)
    clock = Mock(side_effect=[start, 10])
    monkeypatch.setattr(experiments, "monotonic", clock)
    grade = Mock(return_value=True)
    monkeypatch.setattr(data, "grade_public", grade)

    assert experiments._public_status(fixture, episode, True, 5, deadline=10) == "budget_exhausted"
    assert grade.call_count == grade_calls
    if grade_calls:
        grade.assert_called_once_with(fixture, episode.candidate_files, max_seconds=2, executable_files=[])


class _TinyBackend:
    def __init__(self, *, trainable):
        self.device = torch.device("cpu")
        self.execution_lock = RLock()
        self.trainable = trainable
        self.vocab_size = 5
        self.eos_ids = [0]
        self.model = torch.nn.Embedding(5, 5).eval().requires_grad_(trainable)
        self.tokenizer = SimpleNamespace(
            backend_tokenizer=SimpleNamespace(decoder=ByteLevel()), all_special_ids=[0],
            get_added_vocab=lambda: {"<eos>": 0},
            convert_ids_to_tokens=lambda ids: [{1: "Ã", 2: "©", 3: "x", 4: "Ã©"}[token] for token in ids],
        )

    def prompt_ids(self, messages):
        assert messages == MESSAGES
        return [3] if self.trainable else [4]

    def action_ids(self, text, *, append_eos):
        assert self.trainable is False and append_eos is False
        return {"éx": [4, 3], "x": [4]}[text]

    def action_logits(self, input_ids, positions):
        return self.model(input_ids).cumsum(dim=1)[0, positions]

    save_adapter = staticmethod(_save_adapter)


def test_cross_cli_scores_aligned_actions_and_preserves_inputs(tmp_path, monkeypatch):
    run = tmp_path / "cross"
    adapter = tmp_path / "start"
    _save_adapter(adapter)
    snapshot = tmp_path / "snapshots" / TEACHER_REVISION
    snapshot.mkdir(parents=True)
    task = _task(monkeypatch)
    valid = [1, 2, 3, 0]
    episodes = iter(([_step([1]), _step([0, 3])], [_step(valid), _step([3]), _step([0])], [_step(valid)]))
    order = []
    backends = {}

    def make_backend(model_id, **kwargs):
        order.append(model_id)
        backend = _TinyBackend(trainable=kwargs["trainable"])
        backends[model_id] = backend
        return backend

    def rollout(*args, **kwargs):
        order.append("rollout")
        return agent.Episode(task.id, kwargs["seed"], steps=next(episodes), candidate_files=task.files)

    monkeypatch.setattr(model, "ModelBackend", make_backend)
    monkeypatch.setattr(agent, "run_episode", rollout)
    args = _args("cross-onpolicy", run, adapter) + ["--teacher-model", str(snapshot), "--teacher-revision",
                                                   TEACHER_REVISION, "--steps", "3"]
    assert experiments.main(args) == 0
    assert order == [MODEL, "rollout", "rollout", snapshot, "rollout"]
    assert backends[snapshot].model.weight.grad is None

    manifest = experiments._read_json(run / "manifest.json")
    teacher = manifest["cross_teacher"]
    assert teacher == {"model": {"id": str(snapshot), "revision": TEACHER_REVISION, "local_files_only": True},
                       "device": "cuda:0", "quantization": "4bit", "enable_thinking": False, "trainable": False}
    assert manifest["train_spec"]["cross_teacher"] == teacher
    loads = list(experiments._read_rows(run / "model_loads.jsonl"))
    assert loads[0]["adapter"]["path"] == str(adapter)
    assert all(loads[1][key] == value for key, value in teacher.items())
    assert loads[1]["adapter"] is None
    assert (manifest["summary"]["optimizer_steps"], manifest["summary"]["aligned_bytes"],
            manifest["summary"]["aligned_spans"]) == (2, 6, 4)

    candidates = list(experiments._read_rows(run / "candidates.jsonl"))
    original = candidates[1]["episode"]["steps"][0]
    assert (original["messages"], original["prompt_ids"], original["token_ids"]) == (MESSAGES, [3], valid)
    updates = list(experiments._read_rows(run / "updates.jsonl"))
    assert updates[0]["optimizer_step"] is False and updates[0]["skip_reason"] == "no_supported_actions"
    assert (updates[1]["aligned_actions"], updates[1]["skipped_actions"], updates[1]["metrics"]["target_tokens"]) == (1, 2, 3)
    alignment = list(experiments._read_rows(run / "cross_alignment.jsonl"))
    assert "invalid UTF-8" in alignment[0]["reason"] and alignment[0]["side"] == "student"
    assert "special tokens" in alignment[1]["reason"]
    assert alignment[2]["status"] == "aligned" and alignment[2]["terminal_eos_excluded"] is True
    assert (alignment[2]["aligned_bytes"], alignment[2]["aligned_spans"], alignment[2]["teacher_target_tokens"]) == (3, 2, 2)
    assert "retokenization changed" in alignment[3]["reason"] and alignment[3]["side"] == "teacher"
    assert alignment[4]["reason"] == "terminal_eos_only"


def test_cross_cli_fails_before_saving_when_all_updates_are_skipped(tmp_path, monkeypatch):
    run = tmp_path / "cross"
    adapter = tmp_path / "start"
    _save_adapter(adapter)
    task = _task(monkeypatch)
    episodes = iter(([_step([1]), _step([0])], [_step([])]))
    backend = _TinyBackend(trainable=True)
    save_adapter = Mock(wraps=backend.save_adapter)
    monkeypatch.setattr(backend, "save_adapter", save_adapter)
    monkeypatch.setattr(model, "ModelBackend", Mock(return_value=backend))
    monkeypatch.setattr(agent, "run_episode", lambda *args, **kwargs: agent.Episode(
        task.id, kwargs["seed"], steps=next(episodes), candidate_files=task.files))
    args = _args("cross-onpolicy", run, adapter) + ["--teacher-model", "teacher/model", "--teacher-revision",
                                                   TEACHER_REVISION, "--steps", "2"]

    with pytest.raises(SystemExit) as stopped:
        experiments.main(args)

    assert stopped.value.code == 1
    save_adapter.assert_not_called()
    assert not (run / "adapter").exists()
    manifest = experiments._read_json(run / "manifest.json")
    assert manifest["status"] == "failed" and "zero optimizer updates" in manifest["error"]
    updates = list(experiments._read_rows(run / "updates.jsonl"))
    assert [(row["optimizer_step"], row["skip_reason"]) for row in updates] == [
        (False, "no_supported_actions"), (False, "no_sampled_actions"),
    ]
    alignment = list(experiments._read_rows(run / "cross_alignment.jsonl"))
    assert [(row["update"], row["status"]) for row in alignment] == [(0, "skipped"), (0, "skipped"), (1, "skipped")]
    assert "invalid UTF-8" in alignment[0]["reason"]
    assert [row["reason"] for row in alignment[1:]] == ["terminal_eos_only", "no_sampled_tokens"]


@pytest.mark.parametrize(("change", "error"), [
    ("split", "cross-onpolicy requires --split train"),
    ("adapter", "cross-onpolicy requires --adapter"),
    ("revision", "--teacher-revision must be a full Hugging Face model commit SHA"),
])
def test_cross_cli_requires_train_adapter_and_pinned_teacher(tmp_path, change, error):
    adapter = tmp_path / "adapter"
    _save_adapter(adapter)
    run = tmp_path / "run"
    args = _args("cross-onpolicy", run, None if change == "adapter" else adapter)
    args += ["--teacher-model", "teacher/model", "--teacher-revision", "main" if change == "revision" else TEACHER_REVISION]
    if change == "split":
        args.extend(["--split", "dev"])
    with pytest.raises(SystemExit) as stopped:
        experiments.main(args)
    assert stopped.value.code == 1
    manifest = experiments._read_json(run / "manifest.json")
    assert manifest["status"] == "failed" and error in manifest["error"]
    assert not (run / "model_loads.jsonl").exists()


@pytest.mark.parametrize("stage", ["offline-distill", "onpolicy-distill"])
@pytest.mark.parametrize(("policy", "tool", "observation", "debugging", "selected", "reason"), [
    ("domain", "test", "exit code 1", False, "coding", "task_domain"),
    ("feedback", "test", "exit code 1", True, "debugging", "visible_command_or_test_failure"),
    ("feedback", "exec", "exit code -9", False, "coding", "debugging_teacher_unavailable"),
    ("feedback", "exec", "workspace operation exceeded its time limit", True, "debugging",
     "visible_command_or_test_failure"),
    ("feedback", "test", "exit code 0", True, "coding", "no_visible_failure"),
    ("prefix-feedback", "test", "exit code 1", True, ("coding", "coding", "debugging"),
     "visible_command_or_test_failure"),
    ("prefix-feedback", "exec", "exit code -9", False, ("coding", "coding", "coding"),
     "debugging_teacher_unavailable"),
    ("prefix-feedback", "exec", "workspace operation exceeded its time limit", True, ("coding", "coding"),
     "visible_command_or_test_failure"),
    ("prefix-feedback", "test", "exit code 0", True, ("coding", "coding", "coding"), "no_visible_failure"),
])
def test_same_token_cli_routes_from_tool_observations(
    tmp_path, monkeypatch, stage, policy, tool, observation, debugging, selected, reason,
):
    task = _task(monkeypatch)
    load = Mock(wraps=data.load_split)
    monkeypatch.setattr(data, "load_split", load)
    adapter = tmp_path / "start"
    coding = tmp_path / "coding"
    debug = tmp_path / "debugging"
    for path in (adapter, coding, debug):
        _save_adapter(path)
    run = tmp_path / "distill"
    args = _args(stage, run, adapter) + ["--kl", "reverse", "--teacher", f"coding={coding}"]
    if policy != "domain":
        args.extend(["--teacher-routing", policy])
    if debugging:
        args.extend(["--teacher", f"debugging={debug}"])
    action = {"action": "exec", "command": "command"} if tool == "exec" else {"action": "test"}
    steps = [_step([1], action={"action": "exec", "command": "true"}, observation="exit code 0\nexit code 2"),
             _step([2, 0], action=action, observation=observation)]
    submitted = observation != "workspace operation exceeded its time limit"
    if submitted:
        steps.append(_step([], action={"action": "read", "path": "missing"}, observation="Action failed: missing file"))
        steps.append(_step([3, 0], action={"action": "submit"}, observation="Submitted.\nPublic test exit code 1"))
    _render_step_history(task, steps)
    for index, step in enumerate(steps):
        step.prompt_ids = [3, index]
    sampled_steps = [(index, step) for index, step in enumerate(steps) if step.token_ids]
    failed = observation != "exit code 0"
    public_passed = submitted and failed
    episode = agent.Episode(task.id, 3, steps=steps, candidate_files=task.files,
                            submitted=submitted, public_passed=public_passed)
    if stage == "offline-distill":
        rollout = tmp_path / "rollout"
        rollout.mkdir()
        source_args = {"split": "train", "catalog": "v2", "policy": "pass@1", "enable_thinking": False,
                       "quantization": "4bit"}
        experiments._write_json(rollout / "manifest.json", {
            "schema_version": experiments.SCHEMA_VERSION, "status": "complete", "stage": "evaluate",
            "arguments": source_args, "model": {"id": MODEL, "revision": REVISION}, "task_ids": [task.id],
            "adapter": experiments._adapter_identity(adapter), "source_sha256": {},
        })
        (rollout / "candidates.jsonl").write_text(json.dumps({"task_id": task.id, "domain": task.domain,
                                                            "public_passed": public_passed,
                                                            "episode": dataclasses.asdict(episode)}) + "\n")
        args.extend(["--trajectories", str(rollout)])
    else:
        args.extend(["--catalog", "v2"])
        monkeypatch.setattr(agent, "run_episode", lambda *args, **kwargs: episode)
        monkeypatch.setattr(data, "grade_public", lambda *args, **kwargs: public_passed)

    backend = Mock(prompt_ids=lambda messages: [3, (len(messages) - 2) // 2], save_adapter=_save_adapter)
    metrics = training.StepMetrics(1.0, 1.0, sum(len(step.prompt_ids) for _, step in sampled_steps),
                                   sum(len(step.token_ids) for _, step in sampled_steps), 1.0, 5.0, 0, 0)
    trainer = Mock(mopd_step=Mock(return_value=metrics))
    monkeypatch.setattr(model, "ModelBackend", Mock(return_value=backend))
    monkeypatch.setattr(training, "ActionTrainer", Mock(return_value=trainer))
    assert experiments.main(args) == 0
    if stage == "onpolicy-distill":
        load.assert_called_once_with("train", seed=3, limit=1, domain=None, catalog="v2")
        candidate, = experiments._read_rows(run / "candidates.jsonl")
        assert candidate["public_passed"] is public_passed
    else:
        load.assert_not_called()
    update, = experiments._read_rows(run / "updates.jsonl")
    assert (update["teacher_routing"], update["teacher_reason"]) == (policy, reason)
    if policy == "prefix-feedback":
        assert "teacher" not in update
        assert update["feedback_step"] == (1 if failed else None)
        assert update["action_teachers"] == [
            {"step": index, "teacher": teacher, "target_tokens": len(step.token_ids),
             **({"retained_failure_step": 1} if failed and index > 1 else {})}
            for (index, step), teacher in zip(sampled_steps, selected, strict=True)
        ]
        assert sum(route["target_tokens"] for route in update["action_teachers"]) == update["metrics"]["target_tokens"]
    else:
        assert update["teacher"] == selected
        assert "action_teachers" not in update
        if policy == "feedback" and failed:
            assert update["feedback_step"] == 1
        else:
            assert "feedback_step" not in update
    assert backend.load_teacher_adapter.call_count == 1 + debugging
    trainer.mopd_step.assert_called_once_with(
        [training.ActionExample(step.prompt_ids, step.token_ids) for _, step in sampled_steps],
        selected, direction="reverse",
    )


@pytest.mark.parametrize("later_tokens", [[2, 0], []])
def test_prefix_feedback_remembers_first_failure_on_step_without_sampled_tokens(later_tokens):
    steps = [
        _step([], action={"action": "exec", "command": "command"}, observation="Action failed: exec failed"),
        _step(later_tokens, action={"action": "test"}, observation="exit code 1"),
    ]
    _render_step_history(agent.Task("task", "task", {}, ""), steps)
    trainer = Mock()
    args = SimpleNamespace(teacher_routing="prefix-feedback", kl="forward")
    result, metadata = experiments._distill_update(
        trainer, [dataclasses.asdict(step) for step in steps], "coding", {"coding", "debugging"}, args,
    )

    assert metadata["feedback_step"] == 0
    if later_tokens:
        trainer.mopd_step.assert_called_once_with([training.ActionExample([3], later_tokens)], ("debugging",),
                                                  direction="forward")
        assert result is trainer.mopd_step.return_value
        assert metadata["action_teachers"] == [
            {"step": 1, "teacher": "debugging", "target_tokens": 2, "retained_failure_step": 0},
        ]
    else:
        trainer.mopd_step.assert_not_called()
        assert result is None
        assert metadata["skip_reason"] == "no_sampled_actions"
        assert metadata["action_teachers"] == []


@pytest.mark.parametrize("later_failure", [False, True])
def test_prefix_feedback_routes_only_for_retained_failures(monkeypatch, later_failure):
    task = agent.Task("task", "Tool observation:\nexit code 1", {}, "")
    monkeypatch.setattr(agent, "MAX_CONTEXT_CHARS", len(agent.SYSTEM_PROMPT) + len(task.prompt) + 240)
    steps = [
        _step([1], action={"action": "test"}, observation="exit code 1"),
        _step([2], action={"action": "read", "path": "x" * 150}, observation="exit code 1"),
        _step([3], action={"action": "exec", "command": "check"},
              observation="exit code 2" if later_failure else "exit code 0"),
        _step([4], action={"action": "submit"}, observation="Submitted."),
    ]
    _render_step_history(task, steps)
    assert [step.messages[2]["content"] for step in steps[1:]] == [step.raw_response for step in steps[:-1]]
    assert [len(step.messages) for step in steps] == [2, 4, 4, 4]
    assert steps[2].messages[1]["content"] == steps[2].messages[3]["content"] == task.prompt

    trainer = Mock()
    args = SimpleNamespace(teacher_routing="prefix-feedback", kl="forward")
    result, metadata = experiments._distill_update(
        trainer, [dataclasses.asdict(step) for step in steps], "coding", {"coding", "debugging"}, args,
    )

    selected = ("coding", "debugging", "coding", "debugging" if later_failure else "coding")
    trainer.mopd_step.assert_called_once_with(
        [training.ActionExample(step.prompt_ids, step.token_ids) for step in steps], selected, direction="forward",
    )
    assert result is trainer.mopd_step.return_value
    assert metadata["feedback_step"] == 0
    assert [route.get("retained_failure_step") for route in metadata["action_teachers"]] == [
        None, 0, None, 2 if later_failure else None,
    ]


def _write_external_actions(path, summary, lineage):
    row = {"task_id": "upstream", "messages": MESSAGES, "target": '{"action":"submit"}',
           "provenance": {**lineage, "source_row": 0, "turn": 0, "upstream_outcome": "resolved"}}
    path.write_text(json.dumps(row) + "\n")
    path.with_suffix(".summary.json").write_text(json.dumps({**summary, "counts": {"exported_examples": 1}}))
    return row


@pytest.mark.parametrize("source", ["gym", "smith", "smith-all"])
def test_external_input_accepts_legacy_pairs_and_all_smith_tasks(tmp_path, source):
    traces, tasks = (swe_traces.GYM_TRACES, swe_traces.GYM_TASKS) if source == "gym" else (
        swe_traces.SMITH_TRACES, swe_traces.SMITH_TASKS,
    )
    task_source = ([shard.provenance() for shard in swe_traces.SMITH_TASK_SHARDS]
                   if source == "smith-all" else tasks.provenance())
    lineage = {"trajectory_source": traces.provenance(), "task_source": task_source}
    deny_source = swe_traces.VERIFIED.provenance()
    path = tmp_path / "actions.jsonl"
    row = _write_external_actions(path, {**lineage, "deny_source": deny_source}, lineage)
    evidence = {}
    assert experiments._external_input(SimpleNamespace(external_actions=path, steps=1), evidence) == [row]
    assert evidence["training_input"]["task_source"] == task_source
    assert evidence["training_input"]["deny_source"] == deny_source


def test_external_input_rejects_tampering_with_same_line_count(tmp_path):
    lineage = {"trajectory_source": swe_traces.SMITH_TRACES.provenance(),
               "task_source": [shard.provenance() for shard in swe_traces.SMITH_TASK_SHARDS]}
    summary = {**lineage, "deny_source": swe_traces.VERIFIED.provenance()}
    path = tmp_path / "actions.jsonl"
    row = _write_external_actions(path, summary, lineage)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    summary_path = path.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text())
    summary["audit"] = {"exported_sha256": digest}
    summary_path.write_text(json.dumps(summary))
    args = SimpleNamespace(external_actions=path, steps=1)
    evidence = {}
    assert experiments._external_input(args, evidence) == [row]
    assert evidence["training_input"]["trace_sha256"] == digest

    path.write_text(json.dumps({**row, "target": '{"action":"test"}'}) + "\n")
    with pytest.raises(ValueError, match="external action SHA-256"):
        experiments._external_input(args, {})


@pytest.mark.parametrize(("scope", "field", "change"), [
    pytest.param("summary", "task_source", lambda shards: shards[:-1], id="missing-shard"),
    pytest.param("summary", "task_source", lambda shards: shards[::-1], id="reordered-shards"),
    pytest.param("summary", "task_source", lambda shards: [*shards[:-1], shards[0]], id="duplicate-shard"),
    pytest.param("summary", "task_source", lambda shards: [*shards[:-1], {**shards[-1], "sha256": "0" * 64}],
                 id="wrong-shard-hash"),
    pytest.param("summary", "trajectory_source", lambda _: swe_traces.GYM_TRACES.provenance(), id="mixed-pair"),
    pytest.param("summary", "deny_source", lambda _: {}, id="wrong-deny-source"),
    pytest.param("row", "task_source", lambda shards: shards[0], id="row-with-legacy-task-source"),
])
def test_external_input_rejects_inconsistent_smith_lineage(tmp_path, scope, field, change):
    lineage = {"trajectory_source": swe_traces.SMITH_TRACES.provenance(),
               "task_source": [shard.provenance() for shard in swe_traces.SMITH_TASK_SHARDS]}
    summary = {**lineage, "deny_source": swe_traces.VERIFIED.provenance()}
    changed = summary if scope == "summary" else lineage
    changed[field] = change(changed[field])
    path = tmp_path / "actions.jsonl"
    _write_external_actions(path, summary, lineage)
    with pytest.raises(ValueError, match="lineage"):
        experiments._external_input(SimpleNamespace(external_actions=path, steps=1), {})


@pytest.mark.parametrize(("resume", "options"), [
    pytest.param(False, [], id="fresh"),
    pytest.param(True, [], id="starting-adapter"),
    pytest.param(True, ["--base-kl-weight", "0"], id="starting-adapter-zero-kl"),
])
def test_sft_cli_optionally_loads_starting_adapter(tmp_path, monkeypatch, resume, options):
    adapter = tmp_path / "start"
    _save_adapter(adapter)
    run = tmp_path / "sft"
    args = _args("sft", run, adapter if resume else None) + ["--external-actions", str(tmp_path / "actions.jsonl")]
    external = {"task_id": "upstream", "messages": MESSAGES, "target": "{}", "provenance": {}}
    monkeypatch.setattr(experiments, "_external_input", Mock(return_value=[external]))
    backend = Mock(prompt_ids=lambda messages: [3], action_ids=lambda target, append_eos: [1, 0],
                   save_adapter=_save_adapter)
    load = Mock(return_value=backend)
    monkeypatch.setattr(model, "ModelBackend", load)
    metrics = training.StepMetrics(1.0, 1.0, 1, 2, 1.0, 2.0, 0, 0)
    trainer = Mock(sft_step=Mock(return_value=metrics))
    monkeypatch.setattr(training, "ActionTrainer", Mock(return_value=trainer))
    assert experiments.main(args + options) == 0
    assert load.call_args.kwargs["adapter_path"] == (adapter if resume else None)
    assert load.call_args.kwargs["trainable"] is True
    trainer.sft_step.assert_called_once_with([training.ActionExample([3], [1, 0])])


@pytest.mark.parametrize("other_source", ["--references", "--external-actions", None])
def test_sft_cli_requires_exactly_one_demo_source(tmp_path, other_source):
    run = tmp_path / "sft"
    args = _args("sft", run)
    if other_source:
        args += ["--teacher-labels", "labels.jsonl", other_source, "other"]
    with pytest.raises(SystemExit) as stopped:
        experiments.main(args)
    assert stopped.value.code == 2
    assert not run.exists()


@pytest.fixture
def sft_reference_run(tmp_path):
    path = tmp_path / "references"
    path.mkdir()
    rows = [
        {"task_id": task, "domain": "coding", "verified": True, "episode": {
            "submitted": True, "public_passed": True,
            "steps": [{"messages": [MESSAGES[0], {"role": "user", "content": task}],
                       "raw_response": target, "action": json.loads(target)} for target in targets],
        }}
        for task, targets in (("reference-1", ['{"action":"test"}', '{"action":"submit"}']),
                              ("reference-2", ['{"action":"submit"}']))
    ]
    experiments._write_json(path / "manifest.json", {
        "schema_version": 1, "status": "complete", "stage": "references",
        "arguments": {"split": "train", "catalog": "v2"}, "source_sha256": {},
        "task_ids": [row["task_id"] for row in rows],
    })
    (path / "references.jsonl").write_text("".join(experiments._json(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_sft_cli_base_kl_keeps_verified_reference_exposure_and_default_evidence(tmp_path, monkeypatch, sft_reference_run):
    from peft import LoraConfig, get_peft_model

    class ReferenceBackend(_TinyBackend, model.ModelBackend):
        pass

    def make_backend(*args, **kwargs):
        backend = ReferenceBackend(trainable=True)
        backend.model = get_peft_model(torch.nn.Sequential(backend.model), LoraConfig(
            r=2, lora_alpha=2, target_modules=["0"], init_lora_weights=False,
        )).eval()
        backend.prompt_ids = Mock(side_effect=lambda messages: [3, int(messages[-1]["content"][-1])])
        backend.action_ids = Mock(side_effect=lambda text, *, append_eos: {
            '{"action":"test"}': [1, 2, 0], '{"action":"submit"}': [2, 0],
        }[text])
        backends.append(backend)
        return backend

    backends = []
    load = Mock(side_effect=make_backend)
    monkeypatch.setattr(model, "ModelBackend", load)
    manifests, updates = [], []
    for index, options in enumerate(([], ["--base-kl-weight", "0"], ["--base-kl-weight", "0.1"])):
        run = tmp_path / f"sft-{index}"
        args = _args("sft", run) + ["--references", str(sft_reference_run), "--steps", "3", "--chunk-tokens", "2"]
        assert experiments.main(args + options) == 0
        assert len(list(experiments._read_rows(run / "model_loads.jsonl"))) == 1
        manifests.append(experiments._read_json(run / "manifest.json"))
        updates.append(list(experiments._read_rows(run / "updates.jsonl")))

    assert load.call_count == 3
    assert all(backend_load.kwargs["adapter_path"] is None for backend_load in load.call_args_list)
    for backend in backends[1:]:
        assert backend.prompt_ids.call_args_list == backends[0].prompt_ids.call_args_list
        assert backend.action_ids.call_args_list == backends[0].action_ids.call_args_list
    for manifest, rows in zip(manifests, updates, strict=True):
        assert manifest["summary"]["optimizer_steps"] == 3
        assert manifest["summary"]["target_tokens"] == 12
        assert [row["task_id"] for row in rows] == ["reference-1", "reference-2", "reference-1"]
        assert [row["metrics"]["target_tokens"] for row in rows] == [5, 2, 5]
    control, zero, regularized = manifests
    assert "base_kl_weight" not in control["arguments"]
    assert "base_kl" not in control["summary"]
    assert "base_kl" not in control["train_spec"]
    assert control["train_spec"] == zero["train_spec"]
    assert control["train_spec_sha256"] == zero["train_spec_sha256"]
    for default_row, zero_row in zip(*updates[:2], strict=True):
        assert "base_kl_loss" not in default_row["metrics"]
        assert "base_kl_loss" not in zero_row["metrics"]
        assert default_row["metrics"]["loss"] == zero_row["metrics"]["loss"]
        assert default_row["metrics"]["gradient_norm"] == zero_row["metrics"]["gradient_norm"]
    assert regularized["train_spec"]["base_kl"] == {
        "weight": 0.1, "direction": "forward", "teacher": "native_base", "scope": "same_reference_action_tokens",
    }
    assert regularized["train_spec"]["arguments"]["base_kl_weight"] == 0.1
    assert regularized["train_spec"]["training_input"] == control["train_spec"]["training_input"]
    assert regularized["summary"]["base_kl"]["loss"] > 0
    assert regularized["summary"]["base_kl"]["teacher_seconds"] > 0
    assert all(row["metrics"]["base_kl_loss"] > 0 and row["metrics"]["base_kl_teacher_seconds"] > 0
               for row in updates[2])


@pytest.mark.parametrize(("source", "weight", "code", "message"), [
    ("--references", "-0.1", 2, "finite nonnegative number"),
    ("--references", "nan", 2, "finite nonnegative number"),
    ("--references", "inf", 2, "finite nonnegative number"),
    ("--external-actions", "0.1", 1, "requires --references"),
    ("--teacher-labels", "0.1", 1, "requires --references"),
])
def test_sft_cli_rejects_unsupported_base_kl_before_loading(tmp_path, monkeypatch, capsys, source, weight, code, message):
    load = Mock()
    monkeypatch.setattr(model, "ModelBackend", load)
    with pytest.raises(SystemExit) as stopped:
        experiments.main(_args("sft", tmp_path / "sft") + [source, "unused", "--base-kl-weight", weight])
    assert stopped.value.code == code
    assert message in capsys.readouterr().err
    load.assert_not_called()


def test_sft_cli_base_kl_rejects_unverified_references(tmp_path, monkeypatch, sft_reference_run):
    load = Mock()
    monkeypatch.setattr(model, "ModelBackend", load)
    run = tmp_path / "sft"
    trace = sft_reference_run / "references.jsonl"
    rows = list(experiments._read_rows(trace))
    rows[-1]["verified"] = False
    trace.write_text("".join(experiments._json(row) + "\n" for row in rows), encoding="utf-8")
    args = ["--references", str(sft_reference_run), "--base-kl-weight", "0.1"]
    with pytest.raises(SystemExit) as stopped:
        experiments.main(_args("sft", run) + args)
    assert stopped.value.code == 1
    assert "unverified trace" in experiments._read_json(run / "manifest.json")["error"]
    load.assert_not_called()


def test_sft_cli_base_kl_rejects_starting_adapter_before_loading(tmp_path, monkeypatch, capsys, sft_reference_run):
    load, adapter_identity = Mock(), Mock()
    monkeypatch.setattr(model, "ModelBackend", load)
    monkeypatch.setattr(experiments, "_adapter_identity", adapter_identity)
    run = tmp_path / "sft"
    args = _args("sft", run, tmp_path / "unused-adapter")
    with pytest.raises(SystemExit) as stopped:
        experiments.main(args + ["--references", str(sft_reference_run), "--base-kl-weight", "0.1"])
    assert stopped.value.code == 1
    assert "--base-kl-weight requires fresh LoRA when positive (omit --adapter)" in capsys.readouterr().err
    adapter_identity.assert_not_called()
    load.assert_not_called()


@pytest.fixture
def collect_teacher_labels(tmp_path, monkeypatch):
    fixtures = data.load_split("train", limit=2)
    source = tmp_path / "rollouts"
    source.mkdir()
    tasks = [{"id": fixture.id, "domain": fixture.domain, "split": fixture.split} for fixture in fixtures]
    experiments._write_json(source / "manifest.json", {
        "schema_version": 1, "status": "complete", "stage": "evaluate",
        "arguments": {"split": "train", "policy": "pass@1"}, "model": {"id": MODEL, "revision": REVISION},
        "task_ids": [task["id"] for task in tasks], "tasks": tasks,
    })
    candidates = []
    for fixture in fixtures:
        task = fixture.to_task()
        history = ('{"action":"test"}', "exit code 1\nvisible failure")
        episode = agent.Episode(task.id, 3, steps=[
            agent.Step(agent.render_prompt(task), history[0], [4], [2], {"action": "test"}, history[1]),
            agent.Step(agent.render_prompt(task, [history]), '{"action":"submit"}', [4], [3],
                       {"action": "submit"}, "submitted"),
        ])
        candidates.append({"task_id": task.id, "candidate": 0, "policy": "pass@1", "episode": episode})
    (source / "candidates.jsonl").write_text("".join(experiments._json(row) + "\n" for row in candidates), encoding="utf-8")
    server = tmp_path / "llama-server"
    gguf = tmp_path / "qwen4.gguf"
    server.write_bytes(b"test server")
    gguf.write_bytes(b"test GGUF")
    output = tmp_path / "labels.jsonl"

    def collect(targets):
        backend = MagicMock()
        backend.__enter__.return_value = backend
        backend.generate_until.side_effect = [agent.Generation(target, [1], [4]) for target in targets]
        monkeypatch.setattr(teacher_labels, "GGUFBackend", Mock(return_value=backend))
        teacher_labels.main(["--trajectories", str(source), "--output", str(output), "--server-path", str(server),
                             "--model-path", str(gguf), "--teacher-revision", TEACHER_REVISION, "--limit", "2"])
        return output, tasks

    return collect


@pytest.mark.parametrize("use_trl", [False, True])
@pytest.mark.parametrize("steps", [1, 3])
def test_sft_cli_consumes_teacher_actions_on_original_prefixes(tmp_path, monkeypatch, collect_teacher_labels,
                                                              use_trl, steps):
    targets = ('{"action":"read","path":"answer.txt"}', '{"action":"test"}')
    labels, tasks = collect_teacher_labels(targets)
    rows, provenance = teacher_labels.validate_teacher_labels(labels)
    backend = _TinyBackend(trainable=True)
    backend.prompt_ids = Mock(return_value=[3, 4, 3, 2])
    target_ids = {targets[0]: [1, 0], targets[1]: [2, 1, 0]}
    backend.action_ids = Mock(side_effect=lambda text, *, append_eos: target_ids[text])
    monkeypatch.setattr(model, "ModelBackend", Mock(return_value=backend))
    loss_name = "_trl_cross_entropy" if use_trl else "_cross_entropy"
    loss = Mock(wraps=getattr(training, loss_name))
    monkeypatch.setattr(training, loss_name, loss)

    run = tmp_path / "sft"
    args = _args("sft", run) + ["--teacher-labels", str(labels), "--steps", str(steps)]
    if use_trl:
        args.append("--use-trl-sft")
    assert experiments.main(args) == 0

    expected = [rows[index % len(rows)] for index in range(steps)]
    assert backend.prompt_ids.call_args_list == [call(row["messages"]) for row in expected]
    assert all(row["messages"][0] == MESSAGES[0] and "visible failure" in row["messages"][-1]["content"]
               for row in expected)
    assert backend.action_ids.call_args_list == [call(row["target"], append_eos=True) for row in expected]
    assert [entry.args[1].tolist() for entry in loss.call_args_list] == [target_ids[row["target"]] for row in expected]

    updates = list(experiments._read_rows(run / "updates.jsonl"))
    assert [update["task_id"] for update in updates] == [row["task_id"] for row in expected]
    assert [update["teacher_label_provenance"] for update in updates] == [row["provenance"] for row in expected]
    assert all(update["optimizer_step"] and update["metrics"]["prompt_tokens"] == 4 for update in updates)
    manifest = experiments._read_json(run / "manifest.json")
    assert manifest["status"] == "complete" and manifest["summary"]["optimizer_steps"] == steps
    assert manifest["tasks"] == tasks[:steps]
    assert manifest["training_input"] == manifest["train_spec"]["training_input"] == provenance
    assert manifest["train_spec"]["use_trl_sft"] is use_trl


@pytest.mark.parametrize("empty", [False, True])
def test_sft_cli_rejects_forged_or_empty_teacher_labels_before_loading(tmp_path, monkeypatch, collect_teacher_labels, empty):
    target = "invalid JSON" if empty else '{"action":"test"}'
    labels, _ = collect_teacher_labels([target, target])
    expected_error = "no valid labels"
    if not empty:
        # Rehash the tampered second prefix, beyond the single requested step.
        first, second = experiments._read_rows(labels)
        second["messages"][-1]["content"] = "forged observation"
        labels.write_text(experiments._json(first) + "\n" + experiments._json(second) + "\n", encoding="utf-8")
        summary_path = labels.with_suffix(".summary.json")
        summary = experiments._read_json(summary_path)
        summary["labels_sha256"] = hashlib.sha256(labels.read_bytes()).hexdigest()
        experiments._write_json(summary_path, summary)
        expected_error = "does not match its original student prefix"
    load = Mock()
    monkeypatch.setattr(model, "ModelBackend", load)
    run = tmp_path / "sft"
    with pytest.raises(SystemExit) as stopped:
        experiments.main(_args("sft", run) + ["--teacher-labels", str(labels)])

    assert stopped.value.code == 1
    load.assert_not_called()
    manifest = experiments._read_json(run / "manifest.json")
    assert manifest["status"] == "failed" and expected_error in manifest["error"]
    assert not (run / "model_loads.jsonl").exists()
