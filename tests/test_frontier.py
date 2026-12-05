import json
import os
from dataclasses import replace
from unittest.mock import Mock, call

import pytest

from mopd import data, sandbox
from mopd.agent import Generation
from mopd.benchmarks import _sample_seed
from scripts import pmopd_frontier as frontier


def fixture(name, family, domain):
    before = "def f():\n    return 0\n"
    return data.Fixture(
        id=name, split="train", family=family, domain=domain, prompt=f"Fix {name}.",
        files={"f.py": before, data.SMOKE_FILE: "# PUBLIC_TEST", "notes.txt": "other fixture file"},
        public_test="python smoke_test.py", private_test="# PRIVATE_TEST",
        reference_actions=(data.ReferenceAction("read", path="f.py"),
                           data.ReferenceAction("edit", path="f.py", before=before, after="# REFERENCE_ANSWER")),
    )


def test_frontier_cli_resumes_unselected_paired_calibration(tmp_path, monkeypatch, capsys):
    fixtures = [fixture("alpha", "math", "coding"), fixture("beta", "math", "debugging"),
                fixture("gamma", "strings", "coding")]
    by_id = {case.id: case for case in fixtures}
    load = Mock(return_value=fixtures)
    monkeypatch.setattr(data, "load_split", load)
    monkeypatch.setitem(data.CATALOGS, "v2", {"train": len(fixtures)})
    server = {"path": "server", "sha256": "server-pin"}
    models = {arm: {"path": arm, "sha256": f"{arm}-pin"} for arm in frontier.ARMS}
    assets = Mock(return_value=(server, models))
    monkeypatch.setattr(frontier, "assets", assets)
    image = "sha256:" + "1" * 64
    monkeypatch.setattr(frontier, "runtime", lambda: {
        "backend_options": dict(frontier.equivalence.BACKEND), "cpu_ids": sorted(os.sched_getaffinity(0)),
        "environment": {"MOPD_SANDBOX_IMAGE": image}, "sandbox_image": {"id": image},
    })
    pass_code = "def f():\n    return 1\n"
    fail_code = "def f():\n    return 2\n"
    outcomes = {
        ("base", "alpha", 0): ("```python\n# unfinished", 512),
        ("base", "alpha", 1): (f"```python\n{pass_code}```", 21),
        ("sft", "alpha", 2): ("def f(): pass", 4),
        ("sft", "beta", 0): (f"```python\n{pass_code}```", 20),
        ("sft", "beta", 1): (f"```python\n{pass_code}```", 20),
    }
    seeds = {_sample_seed(37, case.id, i): (case.id, i) for case in fixtures for i in range(3)}
    generated, graded, workspaces = [], [], []

    class Backend:
        def __init__(self, server_path, model_path, **options):
            assert server_path == "server"
            assert options == frontier.equivalence.BACKEND and options["code_prefix"] is False
            self.arm = model_path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def generate(self, messages, *, seed, **options):
            task_id, attempt = seeds[seed]
            assert options == {"temperature": 0.45, "max_new_tokens": 512, "grammar": frontier.GRAMMAR}
            message, = messages
            assert message["role"] == "user"
            assert by_id[task_id].prompt in message["content"] and by_id[task_id].files["f.py"] in message["content"]
            assert "complete replacement module" in message["content"]
            assert all(secret not in message["content"] for secret in ("PRIVATE_TEST", "REFERENCE_ANSWER", "PUBLIC_TEST"))
            key = (self.arm, task_id, attempt)
            generated.append(key)
            text, cap = outcomes.get(key, (f"```python\n{fail_code}```", 15))
            return Generation(text, [19] * cap, [8, 9])

    def grade(case, files, *, max_seconds):
        assert case is by_id[case.id] and max_seconds == 30
        assert os.environ["MOPD_SANDBOX_IMAGE"] == image
        assert all(files[name] == content for name, content in case.files.items() if name != "f.py")
        assert set(files) == set(case.files) and files["f.py"] in {pass_code, fail_code}
        assert all(files is not previous for previous in workspaces)
        workspaces.append(files)
        graded.append((case.id, files["f.py"]))
        if len(graded) == 1:
            raise sandbox.SandboxError("Docker unavailable")
        return files["f.py"] == pass_code

    monkeypatch.setattr(frontier, "GGUFBackend", Backend)
    monkeypatch.setattr(data, "grade_candidate", grade)
    run_dir = tmp_path / "frontier"
    args = ["--assets-root", str(tmp_path), "--run-dir", str(run_dir)]
    assert frontier.main([*args, "--check"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["tasks"] == 3 and checked["models"] == models
    assert not run_dir.exists() and not generated

    with pytest.raises(SystemExit) as interrupted:
        frontier.main(args)
    assert interrupted.value.code == 1 and "Docker unavailable" in capsys.readouterr().err
    plan_path = run_dir / "plan.json"
    first_path = run_dir / "base-alpha-0.json"
    assert set(run_dir.iterdir()) == {plan_path, first_path}
    first_bytes = first_path.read_bytes()
    first = json.loads(first_bytes)
    assert first["parsed_status"] == "incomplete" and first["private_passed"] is None
    assert first["prompt_ids"] == [8, 9] and len(first["completion_ids"]) == 512
    assert first["identity"]["plan_sha256"] == checked["plan_sha256"]
    assert all(secret not in plan_path.read_text() for secret in ("PRIVATE_TEST", "REFERENCE_ANSWER", "PUBLIC_TEST"))
    assert generated == [("base", "alpha", 0), ("base", "alpha", 1)]

    assert frontier.main(args) == 0
    assert first_path.read_bytes() == first_bytes
    assert len(graded) == 17
    assert generated == [("base", "alpha", 0), ("base", "alpha", 1)] + [
        (arm, case.id, i) for arm in frontier.ARMS for case in fixtures for i in range(3)
        if (arm, case.id, i) != ("base", "alpha", 0)
    ]
    sft_first = json.loads((run_dir / "sft-alpha-0.json").read_bytes())
    for key in ("pair_id", "seed", "prompt_sha256"):
        assert sft_first["identity"][key] == first["identity"][key]
    report_path = run_dir / "report.json"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    overall = report["overall"]
    base, sft = overall["arms"]["base"], overall["arms"]["sft"]
    assert base == {"tasks": 3, "samples": 9, "pass_at_3_count": 1, "pass_at_1": 1 / 9, "pass_at_3": 1 / 3,
                    "valid_format": 8, "incomplete": 1, "invalid_format": 0, "cap_hits": 1, "passing_samples": 1}
    assert sft["pass_at_1"] == 2 / 9 and sft["pass_at_3"] == 1 / 3 and sft["invalid_format"] == 1
    assert overall["paired_sft_minus_base_any_pass"] == {"gains": 1, "losses": 1, "ties": 1, "delta": 0.0}
    assert report["by_family"]["math"]["arms"]["sft"]["pass_at_3"] == 0.5
    assert report["by_family"]["strings"]["arms"]["base"]["pass_at_3"] == 0
    assert report["base_pass_at_3_band"] == {"minimum": 0.2, "maximum": 0.7, "observed": 1 / 3, "within_band": True}

    assert frontier.main(args) == 0
    assert len(generated) == 19 and len(graded) == 17 and report_path.read_bytes() == report_bytes
    assert load.call_args_list == [call("train", catalog="v2")] * 4
    assert assets.call_args_list == [call(tmp_path)] * 4

    fixtures[0] = replace(fixtures[0], private_test="# CHANGED_PRIVATE_TEST")
    with pytest.raises(SystemExit):
        frontier.main(args)
    assert "frozen plan differs" in capsys.readouterr().err
    fixtures[0] = by_id["alpha"]
    sft_first["private_passed"] = True
    (run_dir / "sft-alpha-0.json").write_text(json.dumps(sft_first))
    with pytest.raises(SystemExit):
        frontier.main(args)
    assert "sample evidence changed" in capsys.readouterr().err
    assert len(generated) == 19 and len(graded) == 17


@pytest.mark.parametrize(("text", "parsed"), [
    ("```python\n  # preserve\n\n```", ("valid", "  # preserve\n\n")),
    ("```python\n  \n```", ("invalid", None)),
    ("```python\npass```", ("invalid", None)),
    ("```python\npass\n``` extra", ("invalid", None)),
    ("```python\n``", ("invalid", None)),
    ("```python\npass\n`", ("incomplete", None)),
    ("```python\npass", ("incomplete", None)),
    ("```py", ("incomplete", None)),
    ("", ("incomplete", None)),
])
def test_frontier_requires_one_full_nonempty_python_fence(text, parsed):
    assert frontier.parse_response(text) == parsed


def test_frontier_rejects_out_of_scope_fixtures():
    case = fixture("tiny", "math", "coding")
    with pytest.raises(ValueError, match="train coding or debugging"):
        frontier.describe_fixture(replace(case, domain="commands"))
    with pytest.raises(ValueError, match="train coding or debugging"):
        frontier.describe_fixture(replace(case, split="dev"))
    with pytest.raises(ValueError, match="one reference edit"):
        frontier.describe_fixture(replace(case, reference_actions=case.reference_actions * 2))
