# Implementation tasks

## 1. Configuration and detector boundary

- [x] Replace flat recombination schema and packaged defaults with strict intra_level/cross_level blocks. Implement stage controls, modes, defaults and validation of enabled consumers. Reject retired keys/selectors and accept enabled child flags under bypassed parents.
- [x] Move confidence_threshold to prediction. Trace infer, eval, direct recombination and rendering callers. Test cutoff inclusion at equality, bypass behavior, backend NMS arguments and training/validation isolation.
- [x] Update supported authored YAMLs including inherited experiment roots and the ichthyolith standard. Retire the legacy strategy comparison arm and update its references. Test default composition, nested overrides and replay on the new schema. Remove legacy dispatch, growth-cap outputs and related assumptions throughout inspection and result generation.

## 2. Fusion

- [x] Implement intra-level matching, deterministic constrained stitching, resolution and singleton passthrough. Carry source viewports/provenance and one resolved class and score. Test three-tile stitching, the minimum overlap, same-slice conflicts, nested teeth and 8 px pullback.
- [x] Implement cross-level lift, native-scale cut recomputation, whole matching, bridging and guarded diagonal absorption, resolution weighting and strict-cut final removal. Test coarse whole bridging two fine cuts, a diagonal tip beside a nested small box, missing-corner viewport approximation and differing stage tolerances.
- [x] Exercise the supported disabling values in each applicable stage and test all four stage enable combinations. Check stable equal-score ties, verification of transitive unions, class disagreement with one vote per level observation, all geometry/class/score modes and retained provenance. Compare complete ordered outputs of the index and exhaustive oracle for both stages.
- [x] Exercise infer/eval, rendering and inspect through normal entry points. Verify bypass rows, lifted coordinates, contributing IDs and the existing Parquet column layout.

## 3. Effective identities

- [x] Implement a single configuration-based effective-settings projection with explicit consumer dependencies. Feed both scoped merge hashes (`RECOMBINATION_HASH_VERSION = "7"`), versionless command config hashing and hash inspection. Preserve full resolved configs for replay and publish exact hash sources in sidecars.
- [x] Test source and digest equality under disabled parents and disabled substeps, including multiple disabled levels. Test active shared consumers, re-enabling a rule, frame-independent identity, both bypasses, cutoff ownership, declared unhashed NMS settings and unchanged compatibility hashes. Verify pure config sources and command scoping.

## 4. Verification and documentation

- [x] Update ICHTHYOLITH-STANDARD.md, design documents and applicable DOX contracts for shipped behavior and retired experiment references during implementation.
- [x] Run the full test suite and Ruff in nix develop and run OpenSpec strict validation. Defer real-model evaluation and threshold tuning to separate work.
