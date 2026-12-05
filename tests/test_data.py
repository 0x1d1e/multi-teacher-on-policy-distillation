import json
import os
import subprocess
import time
from collections import Counter
from dataclasses import asdict, replace
from unittest.mock import patch

import pytest

from mopd import data
from mopd.agent import Episode, render_prompt
from mopd.experiments import _selection
from mopd.sandbox import (
    DEFAULT_IMAGE,
    CommandResult,
    Sandbox,
    SandboxError,
    SandboxTimeout,
)


def test_split_families_are_deterministic_and_held_out():
    seen = set()
    for split, size in data.SPLIT_SIZES.items():
        first = data.load_split(split, seed=79)
        assert len(first) == size
        assert first == data.load_split(split, seed=79)
        assert first[:3] == data.load_split(split, seed=79, limit=3)
        assert {fixture.domain for fixture in first[:3]} == {"coding", "debugging", "commands"}
        families = {fixture.family for fixture in first}
        assert len(families) * 4 == size
        assert not seen.intersection(families)
        assert all(fixture.private_test not in str(asdict(fixture.to_task())) for fixture in first)
        seen.update(families)


def test_v2_dev_expands_the_catalog():
    v1 = data.load_split("dev", seed=79, catalog="v1")
    v2 = data.load_split("dev", seed=79, catalog="v2")
    assert len(v1) == 16
    assert v1 == data.load_split("dev", seed=79)
    assert len(v2) == 48
    family_counts = Counter(fixture.family for fixture in v2)
    assert len(family_counts) == 12
    assert set(family_counts.values()) == {4}
    by_id = {fixture.id: fixture for fixture in v2}
    assert len(by_id) == 48
    assert [by_id[fixture.id] for fixture in v1] == v1
    assert v2 == data.load_split("dev", seed=79, catalog="v2")
    assert v2[:3] == data.load_split("dev", seed=79, limit=3, catalog="v2")
    for domain in ("coding", "debugging", "commands"):
        domain_fixtures = data.load_split("dev", seed=79, domain=domain, catalog="v2")
        assert {fixture.id for fixture in domain_fixtures} == {fixture.id for fixture in v2 if fixture.domain == domain}
    v1_ids = {fixture.id for fixture in v1}
    new_families = {fixture.family: fixture.domain for fixture in v2 if fixture.id not in v1_ids}
    assert Counter(new_families.values()) == {"coding": 4, "debugging": 2, "commands": 2}
    test = data.load_split("test", seed=79, catalog="v2")
    assert test == data.load_split("test", seed=79, catalog="v1")
    assert family_counts.keys().isdisjoint(fixture.family for fixture in test)
    train = data.load_split("train", seed=79, catalog="v2")
    assert len(train) == 240
    assert family_counts.keys().isdisjoint(fixture.family for fixture in train)


def test_v2_train_contracts_are_distinct_and_single_module():
    train = data.load_split("train", seed=79, catalog="v2")
    assert train == data.load_split("train", seed=79, catalog="v2")
    assert train != data.load_split("train", seed=80, catalog="v2")
    assert train[:12] == data.load_split("train", seed=79, limit=12, catalog="v2")
    assert len({fixture.id for fixture in train}) == len({fixture.prompt for fixture in train}) == len(train)
    assert len({fixture.files[data.SMOKE_FILE] for fixture in train}) == len(train)
    assert len({fixture.private_test for fixture in train}) == len(train)
    families = Counter(fixture.family for fixture in train)
    assert len(families) == 12
    assert set(families.values()) == {20}
    assert [fixture.domain for fixture in train[:4]] == ["coding", "debugging"] * 2
    for domain in ("coding", "debugging"):
        subset = data.load_split("train", seed=79, domain=domain, catalog="v2")
        assert {fixture.id for fixture in subset} == {fixture.id for fixture in train if fixture.domain == domain}
        assert Counter(fixture.family for fixture in subset) == {family: 10 for family in families}
    for split, catalog in (("train", "v1"), ("dev", "v1"), ("dev", "v2"), ("test", "v1"), ("test", "v2")):
        other = data.load_split(split, catalog=catalog)
        assert families.keys().isdisjoint(fixture.family for fixture in other)
    for fixture in train:
        edit, = (action for action in fixture.reference_actions if action.kind == "edit")
        assert edit.path.endswith(".py") and edit.path != data.SMOKE_FILE
        assert fixture.files.keys() == {data.SMOKE_FILE, edit.path}
        assert fixture.files[edit.path] == edit.before
        assert edit.before != edit.after
        assert fixture.private_test not in str(asdict(fixture.to_task()))


def test_unknown_fixture_catalog_is_rejected():
    with pytest.raises(ValueError, match="unknown fixture catalog 'unknown'"):
        data.load_split("dev", catalog="unknown")


def test_private_assertions_stay_on_host_and_public_selection_stays_public():
    fixture = replace(
        next(row for row in data.load_split("train") if row.family == "invoice"),
        private_test=(
            "from billing import invoice_total\n"
            "assert invoice_total(['3.70']) == 'secret-expected-1'\n"
            "assert invoice_total(['5.81']) == 'secret-expected-2'\n"
        ),
    )
    private_marker = "secret-expected-"
    task = fixture.to_task()
    episode = Episode(task_id=task.id, seed=0, candidate_files=task.files, submitted=True, public_passed=True)
    assert private_marker not in json.dumps(render_prompt(task, []))
    assert private_marker not in json.dumps(episode.candidate_files)
    candidates = [
        {"episode": replace(episode, public_passed=False), "public_passed": False},
        {"episode": episode, "public_passed": True},
    ]
    assert _selection(candidates) == 1

    class Workspace:
        def __init__(self, files, **kwargs):
            assert private_marker not in json.dumps(files)
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute_supervised(self, argv):
            assert all(private_marker not in arg for arg in argv)
            module, name, first, args = json.loads(argv[-1])
            assert (module, name, first) == ("billing", "invoice_total", False)
            self.calls.append(args)
            assert args == [["list", ["3.70" if len(self.calls) == 1 else "5.81"]]]
            answer = f"secret-expected-{len(self.calls)}"
            return CommandResult(0, json.dumps(["ok", answer, args]), False, child_returncode=0)

    with patch("mopd.sandbox.Sandbox", Workspace):
        assert data.grade_episode(fixture, episode)
    with (
        patch.object(Workspace, "execute_supervised",
                     return_value=CommandResult(0, "MOPD private checks complete", False, child_returncode=0)),
        patch("mopd.sandbox.Sandbox", Workspace),
    ):
        assert not data.grade_episode(fixture, episode)
    assert _selection(candidates) == 1


@pytest.mark.parametrize(("response", "passed"), [
    ("", False), ("null", False),
    ('["ok",null,[["dict",[["A",0]]],null,null]]', False),
    ('["ok",false,[["dict",[["A",0]]],null,null]]', False),
    ('["ok",0,[["dict",[["A",0]]],null,null]]', True),
])
def test_public_grade_rejects_malformed_or_wrong_type_candidate_responses(response, passed):
    fixture = next(row for row in data.load_split("train") if row.id == "train-cached-values-01")
    # This fixture expects integer zero, and plain Python equality accepts False.
    candidate_response = CommandResult(0, response, False, child_returncode=0)
    with patch("mopd.sandbox.Sandbox") as sandbox:
        workspace = sandbox.return_value.__enter__.return_value
        workspace.execute_supervised.return_value = candidate_response
        assert data.grade_public(fixture, fixture.files) is passed
        workspace.execute_supervised.assert_called_once()


def test_public_grade_distinguishes_candidate_and_startup_timeouts():
    fixture = next(row for row in data.load_split("train") if row.family == "invoice")
    with patch("mopd.sandbox.Sandbox") as sandbox:
        workspace = sandbox.return_value.__enter__.return_value
        workspace.execute_supervised.side_effect = SandboxTimeout("candidate exhausted its workspace deadline")
        assert not data.grade_public(fixture, fixture.files)
        sandbox.return_value.__enter__.side_effect = SandboxTimeout("startup timed out")
        with pytest.raises(SandboxTimeout, match="startup timed out"):
            data.grade_public(fixture, fixture.files)
        sandbox.return_value.__enter__.side_effect = None
        workspace.execute_supervised.side_effect = SandboxError("Docker transport unavailable")
        with pytest.raises(SandboxError, match="transport unavailable"):
            data.grade_public(fixture, fixture.files)


@pytest.mark.parametrize(("script", "output"), [
    ("from billing import invoice_total\nassert invoice_total([]) == '0.00'\n",
     '["ok", "0.00", [["list", []]]]'),
    ("from subprocess import check_output\nassert check_output(['python', 'report.py'], text=True) == 'complete'\n",
     "complete"),
], ids=["function-call", "command"])
def test_private_grade_distinguishes_unconfirmed_docker_exit_from_child_failure(script, output):
    fixture = replace(next(row for row in data.load_split("train") if row.family == "invoice"), private_test=script)
    with patch("mopd.sandbox.Sandbox") as sandbox:
        workspace = sandbox.return_value.__enter__.return_value
        workspace.execute.return_value = CommandResult(125, "Docker exec failed", False)
        command = workspace.execute_supervised
        command.side_effect = SandboxError("Docker exec did not confirm the child status (Docker exit 125)")
        with pytest.raises(SandboxError, match="did not confirm the child status"):
            data.grade_candidate(fixture, fixture.files)
        command.assert_called_once()
        assert isinstance(command.call_args.args[0], list)

        command.side_effect = None
        command.return_value = CommandResult(1, output, False, child_returncode=1)
        assert not data.grade_candidate(fixture, fixture.files)
        command.return_value = CommandResult(0, output, False, child_returncode=0)
        assert data.grade_candidate(fixture, fixture.files)


@pytest.fixture(scope="module")
def local_sandbox_image():
    image = os.environ.get("MOPD_SANDBOX_IMAGE", DEFAULT_IMAGE)
    try:
        preflight = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("local Docker sandbox unavailable")
    if preflight.returncode:
        pytest.skip("configured local Docker sandbox image unavailable")


@pytest.mark.parametrize("fixture", data.load_split("dev", catalog="v2"), ids=lambda fixture: fixture.id)
def test_v2_dev_reference_passes_public_and_private_grading(local_sandbox_image, fixture):
    data.materialize_reference(fixture)


def _frontier_sandbox_samples():
    train = data.load_split("train", catalog="v2")
    for index, family in enumerate(sorted({fixture.family for fixture in train})):
        domain = "coding" if index % 2 == 0 else "debugging"
        yield next(row for row in train if row.family == family and row.domain == domain)


@pytest.mark.parametrize("fixture", list(_frontier_sandbox_samples()), ids=lambda fixture: fixture.id)
def test_v2_train_baselines_fail_and_references_pass_in_sandbox(local_sandbox_image, fixture):
    assert not data.grade_public(fixture, fixture.files), fixture.id
    episode = data.materialize_reference(fixture)
    edit = next(action for action in fixture.reference_actions if action.kind == "edit")
    assert episode.candidate_files == {**fixture.files, edit.path: edit.after}


def test_exit_before_public_assertions_does_not_earn_a_grade(local_sandbox_image):
    fixture = next(row for row in data.load_split("train") if row.family == "invoice")
    files = {**fixture.files, "billing.py": "import os\nos._exit(0)\n"}
    with Sandbox(files, deadline=time.monotonic() + 15) as workspace:
        assert workspace.execute(fixture.public_test).returncode == 0
    assert not data.grade_public(fixture, files)
    assert not data.grade_candidate(fixture, files)


def test_pinned_ingestion_rejects_unknown_and_canonical_overlap():
    patch_text = "--- a/example\n+++ b/example\n@@ -1 +1 @@\n-old = 1\n+new = 2\n"
    inverse = "--- a/elsewhere\n+++ b/elsewhere\n@@ -23 +71 @@\n-new = 2\n+old = 1\n"
    clean = "--- a/example\n+++ b/example\n@@ -1 +1 @@\n-one = 7\n+two = 10\n"
    assert data.canonical_patch_hash(patch_text) == data.canonical_patch_hash(inverse)
    assert data.canonical_problem_hash(" Ｔest &amp; fix\n") == data.canonical_problem_hash("test & fix")
    pin = data.SWE_SMITH_PIN

    def identity(task):
        return {"platform": "hf", "repo": pin.repo, "revision": pin.revision, "task_id": task}

    def native(repo, task, problem, patch):
        slug = f"{repo}.12345678"
        return {"repo": f"swesmith/{slug}", "instance_id": f"{slug}.{task}",
                "problem_statement": problem, "patch": patch}

    verified = data.EvaluationIndex(
        frozenset({"pallets/flask"}), frozenset({"pallets__flask-1"}),
        frozenset({data.canonical_problem_hash("known issue")}),
        frozenset({data.canonical_patch_hash(patch_text)}),
    )
    sources = [
        native("local__demo", "a", "original issue", clean),
        native("local__demo", "b", "known   ISSUE", clean),
        native("local__demo", "c", "another issue", inverse),
        native("Pallets__Flask", "d", "unseen problem", clean),
    ]
    requests = [
        {"source": {"platform": "kaggle", "repo": "source/mirror", "revision": 3, "task_id": "mirror-a"},
         "upstream": identity(sources[0]["instance_id"])},
        {"source": identity(sources[1]["instance_id"])},
        {"source": identity(sources[2]["instance_id"])},
        {"source": identity(sources[3]["instance_id"])},
        {"source": {**identity(sources[0]["instance_id"]), "revision": "a" * 40}},
        {"source": identity("unknown")},
        {"source": identity(sources[0]["instance_id"]), "problem_statement": "spoofed"},
        {"source": identity(sources[0]["instance_id"])},
        {"source": identity("pallets__flask-1")},
    ]
    with (
        patch.object(data, "load_verified_index", return_value=verified),
        patch.object(data, "_pinned_rows", return_value=sources),
    ):
        result = data.ingest_training_rows(requests, verified_path="verified", upstream_paths={pin.repo: ["train"]})
    assert len(result.accepted) == 1
    assert result.accepted[0].upstream.task_id == sources[0]["instance_id"]
    assert result.accepted[0].repo == "local/demo"
    assert [(row.index, row.reason) for row in result.rejected] == [
        (1, "duplicate canonical problem or patch"), (2, "duplicate canonical problem or patch"),
        (3, "upstream repository belongs to the evaluation set"), (4, "unknown upstream dataset or revision"),
        (5, "task ID absent from the supplied pinned upstream shards"),
        (6, "declared problem_statement differs from the upstream task"),
        (7, "duplicate source or upstream identity"), (8, "overlap with a pinned evaluation task ID"),
    ]


def test_unpinned_parquet_is_rejected_before_parsing(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "fake.parquet"
    path.write_text("substituted artifact")
    with pytest.raises(ValueError, match="not a pinned"):
        data.load_verified_index(path)
