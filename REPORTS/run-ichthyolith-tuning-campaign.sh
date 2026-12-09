#!/usr/bin/env bash
# Five-stage ichthyolith tuning sweep campaign on coco-ichthyoliths-2026-11-18.
#
# Preview all stages (read-only, nothing written):
#   nix develop -c bash REPORTS/run-ichthyolith-tuning-campaign.sh --plan
#
# Run interactively (or with Hydra overrides after --):
#   nix develop -c bash REPORTS/run-ichthyolith-tuning-campaign.sh
#   nix develop -c bash REPORTS/run-ichthyolith-tuning-campaign.sh -- prepared_cache_root=/mnt/cache
#
# Detached on a remote GPU host (e.g. L40):
#   systemd-run --user --unit=sati-ichthyolith-tuning --collect --working-directory="$PWD" \
#     nix develop -c bash REPORTS/run-ichthyolith-tuning-campaign.sh
# or:
#   setsid nohup nix develop -c bash REPORTS/run-ichthyolith-tuning-campaign.sh \
#     > runs/ichthyolith-tuning/campaign.log 2>&1 < /dev/null &
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/ichthyolith-tuning/campaign

PY="${SATI_PYTHON:-.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="python3"
fi

# --plan is read-only and does not need the campaign lock.
for arg in "$@"; do
  if [[ "$arg" == "--plan" ]]; then
    exec "$PY" -u REPORTS/ichthyolith_tuning_campaign.py "$@"
  fi
done

exec flock --nonblock --verbose --no-fork runs/ichthyolith-tuning/campaign/runner.lock \
  "$PY" -u REPORTS/ichthyolith_tuning_campaign.py "$@"
