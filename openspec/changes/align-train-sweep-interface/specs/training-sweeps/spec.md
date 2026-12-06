## ADDED Requirements

### Requirement: Compose sweeps through train

SATI SHALL accept a named, enabled Honbu SweepBlock containing axes or covariant axes in an ordinary training config. The block SHALL be a directive, excluded from the child's behavioral identity. Normal single-run source selection, Hydra overrides and config search precedence SHALL apply.

#### Scenario: Authored roots and group axes
- **WHEN** the same root is selected by positional config or exact `-c FILE`
- **THEN** both forms produce the same children, including repackaged Hydra group selections, and each child's config ID matches its equivalent single run

#### Scenario: Inactive block
- **WHEN** the block is disabled or has no axes
- **THEN** train runs the base experiment once and warns about any disabled axes

### Requirement: Preview and stage runnable children

Train SHALL delegate expansion to Honbu, preview before writing, require confirmation or `--yes/-y` for outstanding work, accept `--plan` for read-only preview and `--init` for staging without fitting. The default gate SHALL be runtime.config_id. A staged worker bundle SHALL identify its own compatible prepared dataset.

#### Scenario: Preview and stage
- **WHEN** two rates and two seeds are selected
- **THEN** the plan lists four child IDs, destinations and dispositions without writes or training imports, and confirmed staging writes four ordinary worker bundles plus shell-quoted commands.txt

#### Scenario: Geometry changes
- **WHEN** children select distinct slicing or dataset configurations
- **THEN** staging verifies the product for each final configuration before writing children and refuses a missing or incompatible product; seed-only variants can share one product

#### Scenario: Invalid selection
- **WHEN** axes collide at the gate, a user overrides sweep-owned child paths, or sweep clobber is requested
- **THEN** the command refuses before writing

### Requirement: Continue, inspect and compare

SATI SHALL execute children sequentially through train --resolved CHILD --resume, with continue-on-error by default and a failing exit status for outstanding failures. Directory continuation SHALL retain the staged definition. SATI SHALL preserve per-child fork lineage and selected weights, and support membership growth, retirement and reactivation.

#### Scenario: Resume and grow
- **WHEN** an interrupted sweep is continued by directory and later expanded through its authored config
- **THEN** completed children are preserved, the interrupted child resumes, and only newly required work is staged; overrides against the sweep directory refuse

#### Scenario: Inspect and render
- **WHEN** inspect sweep DIR --compare is requested
- **THEN** it returns a read-only comparison (text or JSON) ranking available tile validation.map50_95 descending by default, identifies missing scores as unranked, and supports explicit objective and direction

#### Scenario: Report and provenance
- **WHEN** a sweep is rendered or finishes with a stale report
- **THEN** metrics/summary.csv, summary Parquet and ranking figures describe active membership, seed replicates are summarized across seeds, and subsequent unchanged execution preserves the report; child evaluation rows and sidecars carry sweep_id and sweep_hash, single runs carry nulls
