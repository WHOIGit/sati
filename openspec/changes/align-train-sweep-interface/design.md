## Context

SATI already composes train configs and has a standalone worker lifecycle. Dojo implements the train dispatch and sweep report around Honbu. DESIGN-DOC-v2 §8 defines SATI's future interface.

## Goals / Non-Goals

Use the shared operator grammar and deterministic child directories. Keep cached recombination in its existing post-hoc evaluation design.

## Decisions

- Preview after config composition and fork weight wiring. Render the sweep root once and apply the child template to scalar and recomposed group children. Preserve parent lineage in each child.
- Include final training behavior in the existing train hash. Exclude the sweep directive, output paths and membership from the child hash. Reject axes the gate cannot distinguish.
- Validate prepared products before staging. Cache checks for equivalent data/slicing inputs. Keep inspection dataset-independent and identify checks deferred to staging.
- Continue the index by directory without recomposition. Track definition changes and stale reports independently from outstanding fits. Use tile validation.map50_95 for the default ranking. Full-frame rankings require an evaluated checkpoint for each scored child.

## Risks / Trade-offs

The sibling Honbu checkout has unpublished execution-control APIs. Upgrade to a published, pinned revision and verify the clean install when implementing dispatch. Staging adds dataset I/O to establish exact worker inputs.
