## MODIFIED Requirements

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

