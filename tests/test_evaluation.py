import gzip
import hashlib
import json
import runpy
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mopd import benchmarks, gguf
from mopd.evaluation import paired_task_delta, pass_at_k

REVISION = "a" * 40


def test_pass_at_k_and_paired_task_bootstrap():
    assert pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert pass_at_k(5, 2, 2) == pytest.approx(0.7)
    assert pass_at_k(5, 2, 4) == 1
    assert pass_at_k(5, 0, 4) == 0
    with pytest.raises(ValueError, match="1 <= k <= n"):
        pass_at_k(2, 1, 3)

    # Each task moved by exactly 0.25. Independent resampling of each run would add variance.
    baseline = {"one": 0.0, "two": 0.75}
    comparison = {"two": 1.0, "one": 0.25}
    paired = paired_task_delta(baseline, comparison, resamples=100, seed=42)
    assert paired["delta"] == paired["low"] == paired["high"] == 0.25
    assert paired == paired_task_delta(baseline, comparison, resamples=100, seed=42)
    with pytest.raises(ValueError, match="identical"):
        paired_task_delta(baseline, {"one": 0.25})


@pytest.fixture
def cli():
    def invoke(*args):
        benchmarks.main([str(arg) for arg in args])
    return invoke


@pytest.mark.parametrize("name", ["humaneval-plus", "livecodebench"])
def test_offline_pipeline(tmp_path, monkeypatch, capsys, cli, name):
    live = name == "livecodebench"
    task_id = "1234_a" if live else "HumanEval/0"
    row = (
        {"question_id": task_id, "question_content": "Return seven.", "starter_code": "def answer(): ..."}
        if live else {"task_id": task_id, "prompt": "def answer():\n    \"\"\"Return seven.\"\"\""}
    )
    row.update(private_test_cases="PRIVATE TEST", canonical_solution="REFERENCE ANSWER", plus_input="PRIVATE INPUT")
    raw = (json.dumps(row) + "\n").encode()
    source = tmp_path / "official"
    source.write_bytes(raw if live else gzip.compress(raw))
    spec = replace(benchmarks.CODE_BENCHMARKS[name], task_count=1, source_sha256=benchmarks.file_sha256(source))
    monkeypatch.setitem(benchmarks.CODE_BENCHMARKS, name, spec)
    public = tmp_path / "public.json"
    cli("prepare", name, "--source", source, "--output", public)
    assert "Return seven." in public.read_text()
    assert all(secret not in public.read_text() for secret in ("PRIVATE TEST", "REFERENCE ANSWER", "PRIVATE INPUT"))

    def factory(model, *, revision):
        assert model in ("Qwen/Qwen3.5-4B", "LiquidAI/LFM3-test") and revision == REVISION
        answer = 7 if model.startswith("Qwen/") else 8
        seeds = []

        def generate(messages, *, max_new_tokens, temperature, seed):
            assert messages == [{"role": "user", "content": json.loads(public.read_text())["tasks"][task_id]}]
            assert max_new_tokens == 17 and temperature == 0.2
            assert seed not in seeds
            seeds.append(seed)
            return SimpleNamespace(
                text=f"<think>reasoning</think>\n```python\ndef answer():\n    return {answer + len(seeds) - 1}\n```",
                token_ids=[1, 2, 3], prompt_ids=[4, 5],
            )

        def generate_until(*args, **kwargs):
            pytest.fail("unbudgeted runs should use the original generate API")

        return SimpleNamespace(generate=generate, generate_until=generate_until,
                               last_generation_metrics=SimpleNamespace(peak_allocated_bytes=42))

    monkeypatch.setitem(sys.modules, "fixture_backend", SimpleNamespace(factory=factory))

    def run_model(model, slug, correct):
        run = tmp_path / f"{slug}-run.json"
        samples = tmp_path / f"{slug}-samples.{('json' if live else 'jsonl')}"
        grades = tmp_path / f"{slug}-grades.json"
        cli("generate", "--tasks", public, "--output", run, "--model", model, "--revision", REVISION,
            "--backend", "fixture_backend:factory", "--n", 2, "--max-new-tokens", 17)
        cli("export", "--run", run, "--output", samples)
        artifact = json.loads(run.read_text())
        candidate = artifact["tasks"][task_id][0]
        assert candidate["token_ids"] == [1, 2, 3] and candidate["prompt_ids"] == [4, 5]
        assert "status" not in candidate and "max_seconds" not in artifact["generation"]
        if live:
            [export] = json.loads(samples.read_text())
            assert export["question_id"] == task_id
            assert all(code.startswith("def answer():") for code in export["code_list"])
            results = [{**export, "graded_list": [correct, False]}]
        else:
            export = [json.loads(line) for line in samples.read_text().splitlines()]
            assert all(row["task_id"] == task_id and row["solution"].startswith("def answer():") for row in export)
            results = {"hash": benchmarks._HE_GRADER_MD5, "eval": {task_id: [
                {**export[0], "base_status": "pass", "plus_status": "pass" if correct else "fail"},
                {**export[1], "base_status": "fail", "plus_status": "pass"},
            ]}}
        grades.write_text(json.dumps(results))
        return run, grades

    baseline, baseline_grades = run_model("Qwen/Qwen3.5-4B", "first", True)
    comparison, comparison_grades = run_model("LiquidAI/LFM3-test", "second", False)

    def select(run, slug, passed):
        votes = tmp_path / f"{slug}-votes.json"
        selection = tmp_path / f"{slug}-selection.json"
        votes.write_text(json.dumps({"run_sha256": benchmarks.file_sha256(run),
                                    "verifier": {"name": "public", "revision": REVISION},
                                    "passed": {task_id: passed}}))
        cli("select", "--run", run, "--votes", votes, "--output", selection)
        frozen = json.loads(selection.read_bytes())
        assert frozen["verifier"] == {"name": "public", "revision": REVISION}
        assert frozen["votes_sha256"] == hashlib.sha256(votes.read_bytes()).hexdigest()
        return selection

    baseline_selection = select(baseline, "first", [False, False])
    comparison_selection = select(comparison, "second", [False, True])
    assert json.loads(baseline_selection.read_text())["selected"] == {task_id: 0}
    assert json.loads(comparison_selection.read_text())["selected"] == {task_id: 1}
    cli("summarize", "--run", baseline, "--grades", baseline_grades, "--selection", baseline_selection,
        "--compare-run", comparison, "--compare-grades", comparison_grades,
        "--compare-selection", comparison_selection, "--k", 1, "--k", 2, "--resamples", 10)
    summary = json.loads(capsys.readouterr().out)
    assert summary["baseline"]["scores"] == {"pass@1": 0.5, "pass@2": 1.0, "selected_pass": 1.0}
    assert summary["comparison"]["scores"] == {"pass@1": 0.0, "pass@2": 0.0, "selected_pass": 0.0}
    assert summary["baseline"]["selection"]["public_pass_rate"] == 0.0
    assert summary["comparison"]["selection"]["public_pass_rate"] == 1.0
    assert summary["baseline"]["selection_sha256"] == benchmarks.file_sha256(baseline_selection)
    assert summary["baseline"]["selection"]["votes_sha256"] == benchmarks.file_sha256(tmp_path / "first-votes.json")
    assert summary["paired_task_bootstrap"]["pass@1"]["delta"] == -0.5
    usage = summary["baseline"]["usage"]
    assert (usage["mean_turns"], usage["mean_prompt_tokens"], usage["mean_completion_tokens"]) == (1, 2, 3)
    assert usage["mean_wall_seconds"] > 0 and usage["peak_vram_bytes"] == 42
    assert usage["vram_measured_candidates"] == 2

    with pytest.raises(SystemExit) as wrong_grades:
        cli("summarize", "--run", baseline, "--grades", comparison_grades)
    assert wrong_grades.value.code == 2
    error = capsys.readouterr().err
    assert ("code_list mismatch" if live else "differ from exported candidates") in error


@pytest.fixture
def budget_clock(monkeypatch):
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(benchmarks, "monotonic", lambda: clock.now)
    monkeypatch.setattr(benchmarks, "perf_counter", lambda: clock.now)
    return clock


def budget_tasks(monkeypatch, name):
    spec = replace(benchmarks.CODE_BENCHMARKS[name], task_count=1)
    monkeypatch.setitem(benchmarks.CODE_BENCHMARKS, name, spec)
    return {"schema": 1, "benchmark": benchmarks._benchmark_identity(name), "tasks": {"task": "Return seven."}}


def test_humaneval_grades_accept_both_pinned_hashes(monkeypatch):
    run = budget_tasks(monkeypatch, "humaneval-plus")
    run["tasks"] = {"HumanEval/0": [{"code": "return 7"}, {"code": "return 8"}]}
    entries = [
        {"solution": "return 7", "base_status": "pass", "plus_status": "pass"},
        {"solution": "return 8", "base_status": "pass", "plus_status": "fail"},
    ]
    for dataset_hash in ("fe585eb4df8c88d844eeb463ea4d0302", "924d06df44399bb3c99d9196cb43018f"):
        grades = {"hash": dataset_hash, "eval": {"HumanEval/0": entries}}
        assert benchmarks._official_grades(run, grades) == {"HumanEval/0": [True, False]}
        with pytest.raises(ValueError, match="differ from exported candidates"):
            benchmarks._official_grades(run, {**grades, "eval": {"HumanEval/0": entries[::-1]}})

    with pytest.raises(ValueError, match="full pinned HumanEval\\+ dataset"):
        benchmarks._official_grades(run, {**grades, "hash": "0" * 32})


@pytest.mark.parametrize("name", ["humaneval-plus", "livecodebench"])
def test_deadline_export_preserves_positions_and_cost(tmp_path, monkeypatch, capsys, cli, budget_clock, name):
    public_tasks = budget_tasks(monkeypatch, name)
    public = tmp_path / "public.json"
    public.write_text(json.dumps(public_tasks))
    solution = "def answer():\n    return 7"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    adapter_hashes = {}
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        path = adapter / filename
        path.write_text(filename)
        adapter_hashes[filename] = benchmarks.file_sha256(path)
    deadlines = []

    class ModelBackend:
        device = "cuda:0"
        last_generation_metrics = SimpleNamespace(prompt_tokens=99, generated_tokens=99, peak_allocated_bytes=99)

        def __init__(self, name, *, revision, quantize, enable_thinking, local_files_only, adapter_path):
            assert name == "LiquidAI/LFM3-test" and revision == REVISION
            assert quantize and not enable_thinking and not local_files_only
            assert adapter_path == str(adapter)

        def generate(self, *args, **kwargs):
            pytest.fail("the native backend should use its cooperative deadline")

        def generate_until(self, messages, *, max_new_tokens, temperature, seed, deadline):
            assert messages == [{"role": "user", "content": "Return seven."}]
            assert max_new_tokens == 17 and temperature == 0.2
            assert deadline == budget_clock.now + 2
            deadlines.append(deadline)
            index = len(deadlines) - 1
            if index < 2:
                budget_clock.now += 2.25
                if index == 1:
                    self.last_generation_metrics = SimpleNamespace(
                        prompt_tokens=4, generated_tokens=6, peak_allocated_bytes=42,
                    )
                raise TimeoutError("mock native stop")
            budget_clock.now += 2.0 if index == 2 else 0.5
            self.last_generation_metrics = SimpleNamespace(peak_allocated_bytes=10)
            return SimpleNamespace(text=solution, prompt_ids=[1, 2], token_ids=[3, 4, 5])

    monkeypatch.setitem(sys.modules, "mopd.model", SimpleNamespace(ModelBackend=ModelBackend))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(get_device_name=lambda device: "mock device"), version=SimpleNamespace(cuda="mock CUDA"),
    ))
    run = tmp_path / "run.json"
    samples = tmp_path / ("samples.json" if name == "livecodebench" else "samples.jsonl")
    grades = tmp_path / "grades.json"
    cli("generate", "--tasks", public, "--output", run, "--model", "LiquidAI/LFM3-test", "--revision", REVISION,
        "--backend-options", json.dumps({"adapter_path": str(adapter)}),
        "--n", 4, "--max-new-tokens", 17, "--max-seconds", 2)
    cli("export", "--run", run, "--output", samples)

    artifact = json.loads(run.read_text())
    assert artifact["generation"]["max_seconds"] == 2.0
    assert artifact["public_tasks_sha256"] == hashlib.sha256(public.read_bytes()).hexdigest()
    assert artifact["benchmark"] == public_tasks["benchmark"]
    assert artifact["model"]["revision"] == REVISION
    assert artifact["model"]["backend_options"]["adapter_sha256"] == adapter_hashes
    first, second, late, success = artifact["tasks"]["task"]
    assert [sample["status"] for sample in (first, second, late, success)] == ["timeout", "timeout", "timeout", "ok"]
    assert len({sample["seed"] for sample in (first, second, late, success)}) == 4
    assert first["usage"] == dict(turns=1, prompt_tokens=0, completion_tokens=0, wall_seconds=2.25, peak_vram_bytes=None)
    assert second["usage"] == dict(turns=1, prompt_tokens=4, completion_tokens=6, wall_seconds=2.25, peak_vram_bytes=42)
    assert second["prompt_ids"] == second["token_ids"] == []
    for sample in (late, success):
        assert sample["prompt_ids"] == [1, 2] and sample["token_ids"] == [3, 4, 5]
        assert sample["code"] == solution
    assert late["usage"]["wall_seconds"] == 2.0 and success["usage"]["wall_seconds"] == 0.5

    if name == "livecodebench":
        [export] = json.loads(samples.read_text())
        solutions = export["code_list"]
        results = [{**export, "graded_list": [True] * 4}]
    else:
        export = [json.loads(line) for line in samples.read_text().splitlines()]
        solutions = [sample["solution"] for sample in export]
        results = {"hash": benchmarks._HE_GRADER_MD5, "eval": {"task": [
            {**sample, "base_status": "pass", "plus_status": "pass"} for sample in export
        ]}}
    assert solutions == [benchmarks._TIMEOUT_SOLUTION] * 3 + [solution]
    with pytest.raises(RuntimeError, match="generation timed out"):
        exec(solutions[2], {})  # noqa: S102 -- Run the fixed timeout placeholder only.
    grades.write_text(json.dumps(results))
    cli("summarize", "--run", run, "--grades", grades, "--k", 1, "--k", 4)
    summary = json.loads(capsys.readouterr().out)["baseline"]
    assert summary["scores"] == {"pass@1": 0.25, "pass@4": 1.0}
    assert summary["usage"]["total_wall_seconds"] == 7.0
    assert summary["usage"]["mean_completion_tokens"] == 3.0
    assert summary["run_sha256"] == benchmarks.file_sha256(run)
    assert summary["grades_sha256"] == benchmarks.file_sha256(grades)
    selected = benchmarks.freeze_public_selection(artifact, summary["run_sha256"], {
        "verifier": {"name": "test", "revision": REVISION}, "run_sha256": summary["run_sha256"],
        "passed": {"task": [True, False, True, True]},
    })
    assert selected["selected"] == {"task": 3}


@pytest.mark.parametrize("name", ["humaneval-plus", "livecodebench"])
def test_gguf_code_prefix_cli_accounts_for_the_fence_and_exports_code(tmp_path, monkeypatch, cli, name):
    public_tasks = budget_tasks(monkeypatch, name)
    public = tmp_path / "tasks.json"
    public.write_text(json.dumps(public_tasks))
    server, model = tmp_path / "llama-server", tmp_path / "model.gguf"
    server.write_text("test server")
    model.write_text("test model")

    class FixtureBackend(gguf.GGUFBackend):
        def __enter__(self):
            self._address = (1, "fake request")
            return self

    monkeypatch.setattr(gguf, "GGUFBackend", FixtureBackend)
    rendered = "<|im_start|>assistant\n"
    template = rendered + "<think" + "ing>" + "</think" + ">"
    prefix = "\n```python\n"
    prompt_ids, prefix_ids = [101, 102, 103], [201, 202, 203, 204]
    solution = "def answer():\n    return 7"
    settings = {"n": 1, "max_new_tokens": 768, "temperature": 0.0, "seed": 37}
    options = {"server_path": str(server), "model_path": str(model)}

    def run_arm(use_prefix):
        run = tmp_path / f"run-{use_prefix}.json"
        samples = tmp_path / f"samples-{use_prefix}.{'json' if name == 'livecodebench' else 'jsonl'}"
        backend_options = {**options, "code_prefix": True} if use_prefix else options
        forced_ids = prefix_ids if use_prefix else []
        total_prompt_ids = prompt_ids + forced_ids
        sampled_ids = [301] * (settings["max_new_tokens"] - len(forced_ids))
        generated_text = f"{solution}\n```" if use_prefix else f"```python\n{solution}\n```"
        requests = []
        completion_payloads = []

        def request(address, path, deadline, body):
            requests.append(path)
            if path == "/apply-template":
                assert body == {
                    "messages": [{"role": "user", "content": public_tasks["tasks"]["task"]}],
                    "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
                }
                return {"prompt": template}
            if path == "/tokenize":
                content = rendered if requests.count("/tokenize") == 1 else rendered + prefix
                assert body == {"content": content, "add_special": True, "parse_special": True}
                return {"tokens": prompt_ids if content == rendered else total_prompt_ids}
            if path == "/detokenize":
                assert body == {"tokens": forced_ids}
                return {"content": prefix}
            assert path == "/completion"
            assert body["prompt"] == total_prompt_ids and body["n_predict"] == len(sampled_ids)
            completion_payloads.append(body)
            return {"content": generated_text, "tokens": sampled_ids,
                    "tokens_predicted": len(sampled_ids), "tokens_evaluated": len(total_prompt_ids)}

        monkeypatch.setattr(gguf, "_request", request)
        cli("generate", "--tasks", public, "--output", run, "--model", "fixture/model", "--revision", REVISION,
            "--backend", "mopd.gguf:GGUFBackend", "--backend-options", json.dumps(backend_options),
            "--n", 1, "--max-new-tokens", 768, "--temperature", 0, "--seed", 37)
        assert requests == ["/apply-template", "/tokenize"] + (
            ["/tokenize", "/detokenize"] if use_prefix else []
        ) + ["/completion"]
        artifact, run_sha = benchmarks._read_run(run)
        assert run_sha == hashlib.sha256(run.read_bytes()).hexdigest()
        assert artifact["generation"] == settings
        assert artifact["public_tasks_sha256"] == benchmarks.file_sha256(public)
        assert artifact["model"]["backend_options"] == {
            **backend_options, "server_sha256": benchmarks.file_sha256(server),
            "gguf_sha256": {model.name: benchmarks.file_sha256(model)},
        }
        [sample] = artifact["tasks"]["task"]
        assert sample["text"] == (prefix + generated_text if use_prefix else generated_text)
        assert sample["prompt_ids"] == prompt_ids and sample["token_ids"] == forced_ids + sampled_ids
        assert sample["usage"]["prompt_tokens"] == len(prompt_ids) and sample["usage"]["completion_tokens"] == 768
        cli("export", "--run", run, "--output", samples)
        export = json.loads(samples.read_text())
        if name == "livecodebench":
            assert export == [{"question_id": "task", "code_list": [solution]}]
        else:
            assert export == {"task_id": "task", "solution": solution}
        [completion_payload] = completion_payloads
        return completion_payload

    baseline, treatment = run_arm(False), run_arm(True)
    assert treatment == {**baseline, "prompt": prompt_ids + prefix_ids, "n_predict": 764}


def test_gguf_restarts_outside_sample_budget(tmp_path, monkeypatch, cli, budget_clock):
    public = tmp_path / "tasks.json"
    public.write_text(json.dumps(budget_tasks(monkeypatch, "livecodebench")))
    server = tmp_path / "llama-server"
    shard = tmp_path / "model-00001-of-00002.gguf"
    other_shard = tmp_path / "model-00002-of-00002.gguf"
    for path in (server, shard, other_shard):
        path.write_text(path.name)
    events = []

    class GGUFBackend:
        def __init__(self, server_path, model_path, request_timeout):
            assert (server_path, model_path) == (str(server), str(shard))
            assert request_timeout == 3
            self.active = False
            self.samples = 0

        def __enter__(self):
            assert not self.active
            self.active = True
            budget_clock.now += 5
            events.append("open")
            return self

        def __exit__(self, *args):
            self.active = False
            budget_clock.now += 1
            events.append("close")

        def generate_until(self, messages, *, max_new_tokens, temperature, seed, deadline):
            assert self.active and deadline == budget_clock.now + 3
            self.samples += 1
            if self.samples % 2:
                self.active = False
                budget_clock.now = deadline
                events.append("timeout")
                raise TimeoutError("mock transport timeout retired server")
            budget_clock.now += 0.5
            events.append("success")
            return SimpleNamespace(text="def answer(): return 7", prompt_ids=[8], token_ids=[9])

    monkeypatch.setitem(sys.modules, "mopd.gguf", SimpleNamespace(GGUFBackend=GGUFBackend))
    output = tmp_path / "run.json"
    cli("generate", "--tasks", public, "--output", output, "--model", "fixture/model", "--revision", REVISION,
        "--backend", "mopd.gguf:GGUFBackend", "--backend-options",
        json.dumps({"server_path": str(server), "model_path": str(shard)}), "--n", 3, "--max-seconds", 3)
    artifact = json.loads(output.read_text())
    assert artifact["model_load_wall_seconds"] == 5.0
    assert artifact["model_restart_wall_seconds"] == [6.0]
    assert events == ["open", "timeout", "close", "open", "success", "timeout", "close"]
    assert artifact["model"]["backend_options"]["server_sha256"] == benchmarks.file_sha256(server)
    assert artifact["model"]["backend_options"]["gguf_sha256"] == {
        path.name: benchmarks.file_sha256(path) for path in (shard, other_shard)
    }
    assert [sample["status"] for sample in artifact["tasks"]["task"]] == ["timeout", "ok", "timeout"]
    assert [sample["usage"]["wall_seconds"] for sample in artifact["tasks"]["task"]] == [3.0, 0.5, 3.0]


def test_budget_fallback_and_retired_backend(monkeypatch, budget_clock):
    public_tasks = budget_tasks(monkeypatch, "humaneval-plus")
    settings = dict(n=1, max_new_tokens=1, temperature=0.2, seed=0)

    def generate(messages, *, max_new_tokens, temperature, seed):
        budget_clock.now += 1.5
        return SimpleNamespace(text="def answer(): return 7", prompt_ids=[1, 2], token_ids=[3])

    backend = SimpleNamespace(generate=generate)
    [sample] = benchmarks.generate_candidates(public_tasks, backend, max_seconds=1, **settings)["task"]
    assert sample["status"] == "timeout" and sample["usage"]["wall_seconds"] == 1.5
    assert sample["prompt_ids"] == [1, 2] and sample["token_ids"] == [3]
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and positive"):
            benchmarks.generate_candidates(public_tasks, backend, max_seconds=invalid, **settings)

    def retired(*args, **options):
        raise RuntimeError("server is inactive")

    def timeout(*args, **options):
        backend.generate = retired
        raise TimeoutError("backend retired")

    backend.generate = timeout
    with pytest.raises(TimeoutError, match="backend retired"):
        benchmarks.generate_candidates(public_tasks, backend, **settings)
    backend.generate = timeout
    with pytest.raises(RuntimeError, match="generation infrastructure failed.*after a backend timeout.*server is inactive"):
        benchmarks.generate_candidates(public_tasks, backend, **{**settings, "n": 2}, max_seconds=1)


def test_swe_export_and_pinned_contract(tmp_path, capsys, cli):
    patches = tmp_path / "patches.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    patches.write_text('{"instance_id":"repo__project-1","model_patch":"diff --git a/a b/a\\n"}\n')
    cli("export-swe", "--patches", patches, "--model", "org/model", "--revision", REVISION,
        "--output", predictions)
    assert json.loads(predictions.read_text()) == {
        "instance_id": "repo__project-1", "model_name_or_path": f"org/model@{REVISION}",
        "model_patch": "diff --git a/a b/a\n",
    }
    cli("contract", "swe-verified")
    contract = json.loads(capsys.readouterr().out)
    assert len(contract["dataset_revision"]) == 40
    assert "--predictions_path" in contract["grader_argv"]


def test_livecodebench_contract_pins_official_grader_loader(monkeypatch, capsys, cli):
    observed = []
    datasets = SimpleNamespace(load_dataset=lambda name, **kw: observed.append((name, kw)))
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    def simulate_entrypoint(module, *, run_name):
        assert module == "lcb_runner.runner.custom_evaluator" and run_name == "__main__"
        datasets.load_dataset("livecodebench/code_generation_lite", split="test", version_tag="v6")

    monkeypatch.setattr(runpy, "run_module", simulate_entrypoint)
    cli("contract", "livecodebench")
    contract = json.loads(capsys.readouterr().out)
    argv = contract["grader_argv"]
    assert argv[3:] == ["--scenario", "codegeneration", "--release_version", "v6",
                       "--custom_output_file", "samples.json"]
    exec(argv[2], {})  # noqa: S102 -- Fixed wrapper with stubbed grader and dataset modules.
    assert observed == [("livecodebench/code_generation_lite", {
        "split": "test", "version_tag": "v6", "revision": contract["dataset_revision"],
    })]
