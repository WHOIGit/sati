# configs

## Purpose

Authored local Hydra config roots and supporting config inputs for SATI runs.

## Ownership

Owns `configs/experiment/` and top-level campaign roots (such as `configs/ichthyolith-tuning*.yaml`) selected via positional `[CONFIG]` or `-c`/`--config` from the repository CWD, local config-group directories (`configs/model/`, `configs/slicing/`, `configs/augmentation/`, `configs/sweep/`), materialized defaults from `sati init`, and supporting inputs such as split TOML files and `rendering/style.toml`.

## Local Contracts

- Experiment YAML files are full config roots with `# @package _global_` and their own `defaults` list.
- Runnable experiments must validate against `sati.config_schemas.RootConfig`.
- Proposed-schema examples must say so in file comments and must not be presented as runnable until matching schema/loader support exists.
- Local config groups (`configs/<group>/<option>.yaml`) take precedence over `sati/config_defaults/` of the same name and extend it with options the package does not ship. Mirror the packaged option's field shape using `null` (not Hydra `???`) for fields an experiment root or CLI override supplies, so Pydantic enforces required values while Hydra struct mode accepts plain overrides without `+`. Packaged `model/` options carry `# @package model.ultralytics` (architecture + weights only) and `augmentation/` options carry `# @package training.yolo_augment` so both work as group sweep axes without shadowing root fields.
- Split TOML files use SATI split keys: `training`, `validation`, `holdout`; values are source image filenames, source image stems, or SATI fullframe ids as strings.

## Work Guidance

- Keep dataset-specific experiments under `configs/experiment/v1/<dataset-name>/`.
- Prefer relative paths from the repository root so configs remain portable within the checkout.

## Verification

- Runnable SATI experiment configs: compose from the repository root with `sati inspect config <path>` or `sati.config_loader.compose_and_resolve(...)`; no explicit `--config-dir` is required.
- Proposed-schema examples: review comments and referenced files; full validation waits for schema support.

## Child DOX Index

(none)
