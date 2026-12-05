# Record scope

This repository is the public record of the MOPD work: the package source, training and
evaluation drivers, tests, protocol, and result write-ups.

## Included

- `mopd/`, `scripts/`, `tests/`, `pyproject.toml`, `uv.lock`
- `protocol.md`, `pilot-results.md`, `pmopd-results.md`
- `lfm3_mopd_with_trl.ipynb`

## Intentionally excluded

- `runs/` (about 126 GB): model weights and GGUF exports, Hugging Face caches, virtual
  environments, benchmark harness checkouts, and per-attempt logs. They are local
  artifacts, not source.
- Sealed holdout material: the frozen plan, private task content, per-task evidence, and
  raw adapters. Only aggregate outcomes are reported in `pmopd-results.md`.
- `.venv/` and other local environments.

Excluded artifacts are reproducible from the source here plus the pinned model and
adapter revisions recorded in `protocol.md` and the result documents.
