# src/sati/sweeps — config-driven sweeps through `sati train`

## Purpose

SATI's side of Honbu training sweeps (`honbu.sweeps` owns expansion, gate checks, preparation, and sequential execution):

- `orchestrate.py` — `plan_sweep_run` (render sweep directory, place children at `<sweep_dir>/<config_id>`, preview without dataset I/O, size work), `validate_sweep_prepared_products` (upfront cached product validation before writes), `stage_sweep` (validate products + prepare pure worker bundles + `commands.txt`), `run_children` (locked sequential `sati train --resolved <child> --resume` subprocesses), `session_from_sweep_dir` (continue a prepared sweep without recomposition), destination/lock overlap checks, and plan formatting.

## Ownership

Owns sweep-directory placement, upfront prepared-product validation, output/lock destination checks, and child subprocess dispatch. Does not own terminal I/O or confirmation prompts (`sati.cli`), the sweep schema (`config_schemas/root.py: SatiSweepBlock`), advisory run locks (`sati.lock`), or result-row provenance (`sati.train: sweep_membership`).

## Local Contracts

- Torch-free: nothing here imports training/Ultralytics, so `sati train --plan` / `--init` and `sati inspect config` / `inspect sweep` stay Torch-free.
- Preview (`plan_sweep_run`) is strictly dataset-independent and reports `prepared_product_validation` as deferred to staging.
- Before `prepare_sweep` writes anything, `validate_sweep_prepared_products` resolves and validates a compatible prepared product for every unique `(data.source, data.prepared.uri, slicing, prepared_cache_root)` combination; staged child `config/resolved.yaml` stays pure and resolves omitted `data.prepared.uri` at worker startup via `sati.config_loader.conductor`.
- Caller overrides of `training_outputs.dir` / `dir_template` and `--clobber` are refused on active sweeps. `--fork-from` snapshots cannot recompose group axes and pass `parent` to `prepare_sweep` so every child keeps `manifest.parent`.
- Reserved sweep destinations (`sweep.outputs.{metrics,figures}`, metadata, `.sati-locks`) and child writable paths must remain disjoint at plan, stage, continuation, and child replay time.
- Children run sequentially via `subprocess_runner([sys.executable, "-m", "sati.cli", "train"])` (spelled `sati train ...` in `commands.txt`), skipping any child whose lock (`sati.lock`) another process holds.
- `sati render sweep` and automated sweep report/figure rendering are deferred until dojo's figure contract stabilizes.

## Work Guidance

- Keep SATI sweep orchestration aligned with Honbu's `honbu.sweeps` and dojo's `src/dojo/sweeps/` conventions.

## Verification

- `nix develop -c .venv/bin/python -m pytest tests/test_sweeps.py`

## Child DOX Index

(none)
