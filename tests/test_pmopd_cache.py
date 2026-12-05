import ast
import json
from types import SimpleNamespace

import pytest

from mopd import data, pmopd_cache


def _reference_run(directory):
    directory.mkdir()
    fixtures = data.load_split("train", seed=37, limit=3)
    tasks, rows = [], []
    for fixture in fixtures:
        tasks.append({"id": fixture.id, "split": fixture.split, "domain": fixture.domain, "family": fixture.family})
        files = dict(fixture.files)
        steps = []
        for planned in fixture.reference_actions:
            action = data.render_reference_action(planned, fixture.public_test)
            if planned.kind == "read":
                observation = files[planned.path]
            elif planned.kind == "edit":
                files[planned.path] = files[planned.path].replace(planned.before, planned.after, 1)
                observation = "File edited."
            elif planned.kind == "run":
                observation = "exit code 0" if planned.expect_success else "exit code 1\nfixture failure"
            else:
                observation = "Submitted."
            steps.append({
                "action": action, "raw_response": json.dumps(action), "observation": observation,
                "messages": [{}, {"role": "user", "content": f"{fixture.prompt}\n\nPublic test command:\n{fixture.public_test}"}],
            })
        rows.append({
            "task_id": fixture.id, "domain": fixture.domain, "verified": True,
            "episode": {"task_id": fixture.id, "submitted": True, "public_passed": True, "termination": "submitted",
                        "candidate_files": files, "steps": steps},
        })
    (directory / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "status": "complete", "stage": "references", "summary": {"verified": len(fixtures)},
        "arguments": {"stage": "references", "split": "train", "seed": 37, "domain": None, "limit": len(fixtures)},
        "task_ids": [f.id for f in fixtures], "tasks": tasks, "source_sha256": {"data.py": "0" * 64},
    }))
    (directory / "references.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    return rows


def test_reference_checks_validate_rows_outside_pilot(tmp_path):
    refs = tmp_path / "references"
    rows = _reference_run(refs)
    records, reference, audit = pmopd_cache._reference_records(refs, limit=3, max_chars=4096)
    assert list(records) == [row["task_id"] for row in rows]
    assert reference["fixture_source_sha256_matches_run"] is False
    assert audit["exact_content_overlap_count"] == audit["family_overlap_count"] == 0
    debug, = [record for record in records.values() if record["domain"] == "debugging"]
    assert "[pre_edit]" in debug["texts"][3] and "[post_edit]" in debug["texts"][3]
    assert debug["texts"][2].splitlines()[1].startswith("Module(")
    extended, _, _ = pmopd_cache._reference_records(refs, limit=3, max_chars=4096, extra_views=True)
    debug, = [record for record in extended.values() if record["domain"] == "debugging"]
    patch = debug["texts"][debug["kinds"].index("verified_patch")]
    assert "--- a/" in patch and "+++ b/" in patch
    coding, = [record for record in extended.values() if record["domain"] == "coding"]
    source = coding["texts"][coding["kinds"].index("verified_source")].split("\n", 1)[1]
    roundtrip = coding["texts"][coding["kinds"].index("ast_roundtrip")].split("\n", 1)[1]
    assert ast.dump(ast.parse(roundtrip)) == ast.dump(ast.parse(source))
    commands, = [record for record in extended.values() if record["domain"] == "commands"]
    assert "verified_patch" not in commands["kinds"]
    with pytest.raises(ValueError, match="requested pin"):
        pmopd_cache._reference_records(refs, limit=1, max_chars=4096, expected_sha="0" * 64)

    rows[-1]["episode"]["candidate_files"][data.SMOKE_FILE] = "assert True\n"
    (refs / "references.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(ValueError, match="submitted files"):
        pmopd_cache._reference_records(refs, limit=1, max_chars=4096)


@pytest.mark.parametrize(("device", "index"), [("cuda", 2), ("cuda:0", 0)])
def test_extraction_initializes_cuda_before_reset(tmp_path, monkeypatch, device, index):
    import torch
    from transformers import AutoTokenizer

    calls = []
    monkeypatch.setattr(torch.cuda, "init", lambda: calls.append("init"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda target: calls.append(target))

    def stop_at_tokenizer(*args, **kwargs):
        assert calls == ["init", torch.device("cuda", index)]
        raise RuntimeError("reached tokenizer")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", stop_at_tokenizer)
    source = (tmp_path, {}, None, [], [])
    with pytest.raises(RuntimeError, match="reached tokenizer"):
        pmopd_cache._extract_teacher(source, {}, device=device, dtype="bfloat16", max_tokens=2)


@pytest.mark.parametrize(("extra", "query_count"), [(False, 12), (True, 16)])
def test_cpu_cli_preserves_teacher_and_view_axes(tmp_path, monkeypatch, extra, query_count):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    refs = tmp_path / "references"
    rows = _reference_run(refs)
    output = tmp_path / "cache.json"
    dirs = [tmp_path / "first", tmp_path / "second"]
    for directory in dirs:
        directory.mkdir()
        (directory / "config.json").write_text('{"model_type":"lfm3"}')
        (directory / "tokenizer.json").write_text("{}")
        (directory / "model.safetensors").write_bytes(b"mocked weights")

    def tokenizer_for(path, **options):
        assert options == {"local_files_only": True, "trust_remote_code": False}
        offset = dirs.index(path) + 1
        return lambda text, **kwargs: {"input_ids": [len(text), offset, 255]}

    def model_for(path, **options):
        assert options["use_safetensors"] and options["output_loading_info"]
        assert options["device_map"] == {"": "cpu"}
        size = dirs.index(path) + 2

        def decode(*, input_ids, attention_mask, use_cache):
            assert torch.is_inference_mode_enabled() and use_cache is False
            assert attention_mask.tolist() == [[1, 1]]
            offsets = torch.arange(size)
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1) + offsets)

        config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(hidden_size=size))
        return SimpleNamespace(eval=lambda: None, model=decode, config=config), {}

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_for)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", model_for)
    arguments = ["--references", str(refs), "--output", str(output), "--device", "cpu", "--max-tokens", "2"]
    for directory in dirs:
        arguments.extend(["--teacher", str(directory)])
    if extra:
        arguments.append("--extra-views")
    pmopd_cache.main(arguments)

    original = output.read_bytes()
    payload = json.loads(original)
    assert [(t["queries"], t["text_tokens"], t["token_truncated_queries"])
            for t in payload["metadata"]["teachers"]] == [(query_count, 2 * query_count, query_count)] * 2
    records = pmopd_cache.load_cache(output)
    assert list(records) == [row["task_id"] for row in rows]
    record = next(iter(records.values()))
    for teacher, vectors in enumerate(record["teachers"], start=1):
        assert [len(vector) for vector in vectors] == [teacher + 1] * (6 if extra else 4)
        assert [vector[0] for vector in vectors] == [(len(text) + teacher) / 2 for text in record["texts"]]

    with pytest.raises(SystemExit, match="2"):
        pmopd_cache.main(arguments)
    assert output.read_bytes() == original
    payload["records"][rows[0]["task_id"]]["teachers"][0][0][0] = float("nan")
    output.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="invalid or misaligned"):
        pmopd_cache.load_cache(output)
