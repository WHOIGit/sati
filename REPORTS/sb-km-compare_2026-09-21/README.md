# SB vs KM detection comparison — 2026-09-21

SB and KM detections compared across the 12 `infer-me-september` frames.

## Summary

1. **KM is better at finding denticles.**
2. **KM finds 2.7× more large objects** (≥1024 px).
3. **The models agree on WHERE objects are and disagree on WHAT they are.**
   Median IoU 0.915 on matched pairs, but class agreement only 43%.

## Files

```
REPORTS/sb-km-compare_2026-09-21/
├── README.md
├── stats.json                  every number above, machine-readable
└── figures/
    ├── 01-size-bins.png
    ├── 02-class-confusion.png
    ├── 03-denticle-by-frame.png
    └── 04-class-distribution.png
```

Per-image overlays (SB cyan / KM green; all / teeth / denticles / other):


## Finding 1 — SB mislabels denticles, outside of U1553

![Class assignment](figures/02-class-confusion.png)

Of the 344 KM denticles that matched an SB box:

| SB's label | count | share |
|---|---|---|
| `denticle` — correct | 64 | 18.6% |
| `tooth` | 156 | 45.3% |
| `fragment` | 102 | 29.7% |
| `other` | 22 | 6.4% |

SB calls nearly half of KM's denticles teeth and another 30% fragments. Overall
SB reports **123 denticles against KM's 376**. The confusion is near
one-directional — SB tooth → KM denticle happens 156 times, the reverse 4 — so
SB's inflated tooth count (788 vs KM's 391) is largely absorbed denticles.

![Denticle detections per frame](figures/03-denticle-by-frame.png)

**The deficit is confined to non-U1553 sites.** On the one U1553 frame SB calls
*more* denticles than KM (59 vs 45, SB/KM 1.31); across the other 11 it calls
far fewer (64 vs 331, SB/KM 0.19), worst at ODP-886 (33 vs 285, SB/KM 0.12).
Five of the six `brainy-rooster` validation frames are U1553, which is why SB's
eval reports `denticle` as its **best** class (AP50-95 0.753 vs 0.362 for tooth)
— the metric is measured almost entirely on the one site where the denticle head
works. *Caveat: the U1553 side rests on a single frame.*


## Finding 2 — object size

![Detections by object size](figures/01-size-bins.png)

| long side (px) | SB | KM | matched | SB-only | KM-only | SB matched % |
|---|---|---|---|---|---|---|
| 16–32 | 0 | 3 | 0 | 0 | 3 | — |
| 32–64 | 14 | 21 | 0 | 14 | 21 | 0% |
| 64–128 | 125 | 93 | 60 | 65 | 33 | 48% |
| 128–256 | 575 | 496 | 425 | 150 | 71 | 74% |
| 256–512 | 455 | 360 | 298 | 157 | 62 | 65% |
| 512–1024 | 86 | 126 | 62 | 24 | 64 | 72% |
| 1024–inf | 46 | 124 | 30 | 16 | 94 | 65% |

The two ends run opposite ways:

- **Large (≥512 px): KM finds far more** — 250 vs 132, and 124 vs 46 in the
  1024–inf bin with 94 KM-only boxes.
- **Mid (128–512 px): SB finds more** — 1,030 vs 856, with the highest mutual
  agreement (74%).
- **Small (<64 px): poor** 14 SB vs 24 KM, and **zero matched pairs**

## Finding 3 — geometry agrees, taxonomy doesn't

| | SB | KM |
|---|---|---|
| detections ≥0.25 | 1,301 | 1,223 |
| matched (IoU ≥0.5) | 875 | 875 |
| unmatched | 426 (33%) | 348 (28%) |
| median IoU on matched | 0.915 | |
| class agreement | 377 / 875 = **43%** | |
| …excluding SB `fragment` | 377 / 650 = **58%** | |

Where both models fire on the same object the boxes are nearly identical, but
they disagree on the label 42–57% of the time. This is a classification problem,
not a localisation one.

`SB fragment` accounts for 225 matched pairs and has no KM equivalent — KM does
not model fragments, so those pairs can never agree, which is most of the gap
between 43% and 58%. A definitional mismatch, not a model error.

### Class distribution

![Class distribution per model](figures/04-class-distribution.png)

| class | SB | share | KM | share |
|---|---|---|---|---|
| tooth | 788 | **60.6%** | 391 | 32.0% |
| denticle | 123 | 9.5% | 376 | 30.7% |
| other | 84 | 6.5% | 456 | 37.3% |
| fragment | 306 | 23.5% | — | not modelled |
| **total** | **1,301** | | **1,223** | |

The two models carve up a near-identical number of objects very differently.
**SB is dominated by one class — 60.6% tooth** — while KM spreads almost evenly
across its three (32 / 31 / 37%). Given Finding 1, SB's tooth share is inflated
by denticles it has absorbed, and its 9.5% denticle share against KM's 30.7% is
the same defect seen from the aggregate.
