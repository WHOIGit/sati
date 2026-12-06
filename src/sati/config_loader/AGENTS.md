# src/sati/config_loader — Honbu Config & Resolution Adapter

## Purpose

Thin SATI adapter over Honbu's `load_config` and `resolve` pipelines plus SATI's two-step `prepare` dataset-identity pre-resolve and reuse check.

- `conductor.py` — `resolve_sati_config`, `resolve_configuration`, `compose_and_resolve`, `pre_resolve_prepared_identity`, `prepared_product_reusable`, `check_authored_invariants`, and `PreparedIdentity`.

## Ownership

Owns SATI-specific config loading glue and `prepare`'s dataset-identity pre-resolve seam. Does not own the schema (`config_schemas/`), packaged defaults (`config_defaults/`), project spine (`sati/project.py`), hashing (`sati/hashing.py`), or general Hydra composition/resolution (`honbu.flow`).

## Local Contracts

- All Hydra composition, search-path precedence (`--config-dir` → `./configs` → packaged defaults), and 8-phase resolution live in `honbu.flow`; SATI does not duplicate them.
- `pre_resolve_prepared_identity` computes `dataset_hash`, `prepared_dataset_hash`, and `prepared_dataset_id` from raw source (or reads existing `<data.prepared.uri>/manifests/_metadata.json`), runs `check_authored_invariants` before injecting those `RESOLVED_ONLY` fields into the resolve mapping, and keeps `loaded.composed` pure. It is never called during read-only `inspect config`.
- `prepared_product_reusable` verifies `<target>/manifest.json` (`state == "completed"`, matching `prepared_dataset_hash`) plus all four canonical Parquet manifests, their metadata sidecar, `yolo/data.yaml`, and the resolved config before short-circuiting `sati prepare`.
- Training replay anchors bundled outputs to the supplied run directory. A staged worker with a missing prepared URI derives it from the final dataset and slicing settings and verifies any recorded identities. Loose resolved YAML retains its configured output target.
- Resolution never writes to disk; Honbu's `open_run` writes `config/{composed.yaml,resolved.yaml,cli.txt,hashes/*.json}` and `manifest.json` after collision/scope validation.

## Verification

- `nix develop -c .venv/bin/python -m pytest tests/test_config_loader.py tests/test_hashing.py tests/test_checkpoints_lifecycle.py`
