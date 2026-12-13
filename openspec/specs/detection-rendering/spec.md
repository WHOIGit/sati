# Detection Rendering Specification

## Purpose

Current detection-overlay artifacts: the pipeline-state tree, its layout and
naming, which recombination state each image depicts, the canvas each is drawn
on, and the boundary between owned geometry and delegated style.

## Requirements

### Requirement: Pipeline-state artifact tree
Inference SHALL be able to write detection overlays into an `artifacts/` output
leaf laid out as `artifacts/<image-stem>/fullframes/`, containing one image per
recombination pipeline state at two scopes: per level, uncombined and combined; and
stacked across all levels on one canvas, uncombined and combined; plus the final
full-resolution detections. Level-indexed images SHALL use the frame's realized
level indices, so a stack that starts below full resolution emits no level-zero
image.

#### Scenario: Three-level frame
- **WHEN** a frame's realized stack has levels one through three
- **THEN** the tree contains a raw and a combined image for each of those three
  levels, plus a raw stacked image, a combined stacked image, and a final image

#### Scenario: Stack starts below full resolution
- **WHEN** the first realized level is numbered one
- **THEN** no level-zero image is written

#### Scenario: Two inputs share an image stem
- **WHEN** inference is given a directory containing two images whose stems are equal
- **THEN** it fails naming both files, because the stem identifies both the frame's
  result rows and its artifact directory and neither may be silently shared

### Requirement: Each artifact depicts one pipeline state
Per-level images SHALL show confidence-filtered slice predictions (uncombined)
and resolved intra-level detections (combined) in that level's coordinates. Stacked images
SHALL show those same two stages across all levels in full-resolution
coordinates, distinguishing boxes by contributing level. The final image SHALL
show resolved cross-level detections.

#### Scenario: Attributing a lost box
- **WHEN** a detection appears in a level's uncombined image but not in that
  level's combined image
- **THEN** within-level combining removed it, and no other stage is implicated

#### Scenario: Stacked images are distinct states
- **WHEN** both stacked images are written
- **THEN** the uncombined one contains every level's confidence-filtered slice
  predictions and the combined one contains every level's resolved intra-level detections

### Requirement: Artifacts are drawn on their own state's canvas
Level-indexed images SHALL be drawn on that level's realized pixel dimensions, and
the stacked and final images on the full-resolution frame. Box geometry SHALL be
expressed in the coordinate space of its own canvas, so no artifact requires a
scale correction applied to its boxes.

#### Scenario: Level canvas dimensions
- **WHEN** a level's realized dimensions are smaller than full resolution
- **THEN** that level's images have those dimensions and its boxes are in level
  coordinates

### Requirement: Rendering moves no identity
Rendering SHALL NOT alter any detection, metric, result row, or compatibility
identity, and its style configuration SHALL be referenced by a portable path so
that restyling an overlay leaves every behavioral hash unchanged.

#### Scenario: Restyled overlay
- **WHEN** two runs differ only in overlay style
- **THEN** every hash and every result row is identical

#### Scenario: Rendering disabled
- **WHEN** rendering is disabled
- **THEN** results and identities are unchanged from an enabled run

### Requirement: Rendering is an optional capability
Full-frame overlay rendering (`artifacts/`, enabled via `--render-preview` or
`infer_outputs.artifacts.enabled=true`) SHALL default off and require the
optional `sati[render]` extra, failing with a configuration error naming the
missing extra only when explicitly enabled without it. Preparation, training,
evaluation, and default inference SHALL succeed without `sati[render]`.

#### Scenario: Rendering requested without the extra installed
- **WHEN** overlay rendering is explicitly enabled and `sati[render]` is absent
- **THEN** the command fails with a configuration error naming the required extra

#### Scenario: Inference without rendering
- **WHEN** inference runs with default settings and `sati[render]` is absent
- **THEN** inference completes and writes results normally

### Requirement: ROI localisation chips
Inference SHALL support cropping full-resolution ROI chips around each
`final_merge` detection into `localisations/<image-stem>/` (disabled by default;
enabled via `--render-localisations [PADDING]` or
`infer_outputs.localisations.enabled=true`) without requiring `sati[render]`.
`rendering.localisations.padding` SHALL treat `0` as tight, positive `int` as
pixels per side, and positive `float` as box-size fraction per side, clamped to
frame bounds and excluded from all hashes.

#### Scenario: Cropping padded ROI chips without the render extra
- **WHEN** `sati infer` runs with `--render-localisations 0.2` (or integer pixel
  padding) and `sati[render]` is absent
- **THEN** padded full-resolution chips are written under
  `localisations/<image-stem>/` numbered in reading order matching `det_id`, and
  all compatibility and behavioral hashes remain unchanged

### Requirement: Style is delegated, structure is owned
The system SHALL own artifact structure — which images exist, their layout, naming,
canvas, level selection, and the confidence filter — and SHALL delegate visual
style, label templating, and output encoding to the rendering library's own
configuration, overriding only the input document, image root, and output path.

#### Scenario: Unknown style key
- **WHEN** the referenced style configuration contains a key the rendering library
  rejects
- **THEN** the rendering library's validation error surfaces unchanged rather than
  being re-validated

### Requirement: Numbered labels
Each overlay annotation SHALL carry `det_id`, the 1-based reading-order rank of
its box's top-left corner (rounded `y1`, then rounded `x1`) within that
artifact, and `category_initial`, the upper-cased first letter of its category,
so a style template such as `{det_id:03}{category_initial}:{score:.2f}` can
number boxes.

#### Scenario: Numbered final overlay
- **WHEN** the style template references `det_id` and `category_initial`
- **THEN** each box is labelled with its reading-order number and class initial,
  reproducible from the frame's `final_merge` rows
