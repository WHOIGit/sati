# SATI

Slice-Aware Training and Inference for object detection in very large images.

SATI tiles large input images into overlapping slices for training and
inference, then merges per-slice predictions back into full-image coordinates.
It targets YOLO-family models via `ultralytics` and is designed for scientific
imagery where objects are small relative to the full frame.

`src/sati/` holds the core library and CLI (`sati`).
`src/synth_dataset_builder/` holds the synthetic dataset pipeline (`sati-synth`).
Python dependencies are managed by `pyproject.toml`.

## Command and configuration workflow

SATI uses Honbu-backed Hydra composition with a config-first CLI. Packaged
starter defaults live under `src/sati/config_defaults/`; materialize local
overrides under `./configs/` with `sati init`:

```bash
# Materialize the starter config tree (plus rendering/style.toml) into ./configs/.
sati init
# Initialize another project under ./survey/configs/.
sati init survey --minimal

# Prepare the reusable dataset product named by a config (positional [CONFIG] or -c/--config).
sati prepare experiment/v1/manual/baseline
sati prepare configs/my_experiment.yaml

# Train it, with ordinary Hydra inline overrides (or fork/resume a prior run).
sati train my_experiment training.epochs=10
sati train --fork-from runs/.../my_run training.epochs=20
sati train --resolved runs/.../my_run --resume

# Dual-mode eval / infer / export:
# 1) Augment an existing training run directory (writes under <run_dir>/{eval,infer,exports}/<name>/):
sati eval runs/.../my_run
sati eval runs/.../my_run/config/resolved.yaml --name no_bridge recombination.cross_level.enable_cut_bridging=false
sati infer runs/.../my_run --input ./new-images --name survey_a
sati export runs/.../my_run --format onnx

# 2) Or run standalone with an explicit canonical checkpoint:
sati eval -c configs/my_experiment.yaml --checkpoint runs/.../checkpoints/best.abc123.pt
sati infer --checkpoint runs/.../checkpoints/best.abc123.pt --input ./new-images
sati export --checkpoint runs/.../checkpoints/best.abc123.pt --format onnx

# Read-only introspection:
sati inspect dataset my_experiment
sati inspect checkpoint runs/.../my_run
sati inspect config-drift
sati inspect config-compare @packaged @default --level by_hash --command train
```

Configuration root sources on `prepare`, `convert`, and `train` are mutually
exclusive:

- Positional `[CONFIG]` (resolved from CWD, `--config-dir`, `./configs/`, or
  packaged defaults) or `-c`/`--config <path.yaml>` composes an authored root
  and permits inline overrides.
- `--resolved <run_dir | resolved.yaml>` replays a persisted run configuration
  with its recorded IDs, hashes, and paths.
- `--fork-from <run_dir>` (on `train`, with optional `--fork-artifact`) branches
  a new run from `config/composed.yaml` and auto-wires `model.weights` to the
  parent checkpoint unless overridden.

Dash-free `key=value` tokens are Hydra overrides. Dash-prefixed options control
command I/O and lifecycle: `--checkpoint`, `--input`, `--output`, `--name`,
`--format`, `--to`, `--resume`, `--clobber`, and config-source flags.

Every mutating invocation writes a collision-safe Honbu run bundle:

```text
manifest.json          # atomic live lifecycle state, hashes, artifacts, invocations
config/
  composed.yaml        # authored configuration snapshot
  resolved.yaml        # portable resolved configuration (immutable worker record)
  hashes/              # per-hash JSON artifacts with verifiable sources
  cli.txt              # invocation command line
```

Augmenting invocations (`eval`, `infer`, `export` against `[RUN_DIR]`) leave
the parent run's `state` and index-1 `config/resolved.yaml` intact, writing
new configurations under `config/<N>/` when needed.

An explicit `training.lr` selects AdamW and sets its base learning rate. A null rate uses Ultralytics optimizer selection. During fitting, the manifest publishes the latest completed epoch and best tile-validation metrics from the native epoch log.

Training additionally exposes stable `checkpoints/`, `metrics/metrics.csv`,
and optional `figures/ultralytics/`; native Ultralytics output is isolated
under `backend/ultralytics/`. Run `sati inspect --help` for all read-only
introspection commands (`config`, `config-compare`, `config-drift`, `dataset`,
`slices`, `results`, `checkpoint`).

---

## Installation

### Nix / NixOS

A `flake.nix` is provided. Enter the dev shell with:

```bash
nix develop
```

This pins Python 3.12, provides system libraries needed by opencv-python
(`libGL`, `glib`, `libxcb`, `libx11`, `libxext`), creates `.venv`, and
runs `pip install -e '.[dev,synth]'` automatically on first entry.

`ultralytics` (YOLO training and inference) requires PyTorch, which must be
installed separately because the correct CUDA wheel depends on your driver
version. After the initial `nix develop`, install torch outside the shell:

```bash
# Example for CUDA 12.8 (cu128) — see https://pytorch.org/get-started/locally/
# for the selector matching your driver.
.venv/bin/pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
```

Re-entering `nix develop` after torch is installed will detect it and
automatically run `pip install -e '.[ultralytics]'`.

### Manual (virtualenv)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,synth]"
```

Install PyTorch for your CUDA version, then the YOLO extra:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[ultralytics]"
```

---

## Testing

```bash
nix develop -c .venv/bin/python -m pytest tests/
nix develop -c ruff check src tests
```

Tests that require `ultralytics` or a GPU are skipped automatically when
those are not available.
