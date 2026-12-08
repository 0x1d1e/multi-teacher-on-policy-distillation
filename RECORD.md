<p><a href="README.md">README</a> · <a href="docs/CONCEPTS.md">Concepts</a> · <a href="docs/ARCHITECTURE.md">Architecture</a> · <a href="protocol.md">Protocol</a> · <a href="pilot-results.md">Pilot Results</a> · <a href="pmopd-results.md">P-MOPD Results</a></p>

# Record Scope

This repository is the public record of the MOPD project: package source, training and evaluation runners, tests, protocol, and stage evidence records.

## Included

- `mopd/`, `scripts/`, `tests/`, `pyproject.toml`, `uv.lock`
- `docs/` (`CONCEPTS.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `assets/{banner,results_chart,pipeline}.svg`)
- `records/*.json`, `protocol.md`, `pilot-results.md`, `pmopd-results.md`
- `lfm3_mopd_with_trl.ipynb`

## Excluded

- `runs/`: local model snapshots, GGUF/Strata packs, adapter weights, and raw attempt logs.
- Sealed holdout material: frozen test plan, private task content, per-task evidence, and raw adapters. Only aggregate outcomes are committed.
- `.venv/` and local environment directories.

Excluded artifacts are reproducible from this repository plus the pinned model revisions in [`protocol.md`](protocol.md) and [`records/`](records/).
