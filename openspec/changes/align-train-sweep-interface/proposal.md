## Why

SATI's v2 sweep design invents a second configuration and dispatch interface. Operators already compose training jobs through Honbu and use dojo to plan and resume sweeps.

## What Changes

Replace the unshipped standalone sweep CLI with config-driven training sweeps. Preserve the trained detector's prepared-product and full-frame evaluation contracts.

## Capabilities

### New Capabilities

- `training-sweeps` covers sweep authoring, preparation, continuation, inspection and comparison.

### Modified Capabilities

None.

## Impact

Future integration affects train, inspect, render, result metadata and the Honbu dependency. Existing single-run commands retain their meanings. Cached post-hoc recombination remains a separate workflow.
