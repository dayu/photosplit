# White-lid scan design and test review

Reviewed 2026-12-02 against the working tree based on `d22b555`. Three reviewers examined the design, detector, and test coverage in parallel.

**Conclusion.** The detector uses the same paper-edge and exposed-lid measurements across layouts, print sizes, and orientations. It recovered every visible print within 1 mm in 597 of 660 simulated white-lid scans. The clearest remaining failure is a pair of touching 3.5×5 prints with the outline of one 5×7. Both the stacked and side-by-side pairs could merge without a warning.

## Findings and fixes

| Finding | Change and regression coverage |
|---|---|
| The old geometry check could pass a clipped print with every true corner outside the scan. It missed 5.8 mm of visible paper in one packed layout. | Tests now clip both rectangles to the scan and measure missing paper and excess crop in both directions. Edge refinement preserves the visible extent where picture pixels reach the scan border. [Geometry check](tests/synth.py) · [Packed-scan tests](tests/test_gaps.py) |
| A smooth photo could dominate the edge-band color estimate. A strip of actual lid crossing the scan could be dismissed because its ends touched scan borders. | The detector distinguishes a strip along one border from a separator joining different borders. A crossing strip can supply the lid color even when prints cover all four corners. [Lid-color regressions](tests/test_gap_colors.py) |
| A proposed cut could drift off a half-millimeter gap. A winding white stripe inside a photo could look like a gap because its width stayed constant. | The detector can fit the cut to measured strip midpoints and check the straightness of both paper edges as well as their separation. [Hairline-gap and stripe tests](tests/test_gaps.py) |
| The first pass filled an exposed patch of lid enclosed by four prints and returned one region. | Gaps approaching the enclosed patch from at least three directions can reopen it. Tests cover unequal print sizes, mirrored layouts, missing DPI, and a single photo containing a pale patch. [Enclosed-lid regressions](tests/test_gap_layouts.py) |
| Sampling the shadow beside a paper edge made one real crop shift by 13.6 mm after rotation. | When a verified gap is wide enough, the detector samples its interior beyond the 1 mm shadow margin. The largest observed rotation or mirror difference fell to 2.0 mm. [Detector](src/photosplit/detect.py) · [Shadow-sampling test](tests/test_gaps.py) |

## Verification

The simulated benchmark covered eleven layouts with varied gaps, tilts, margins, and DPI availability. A case passed only when each print matched one crop and their visible footprints agreed within 1 mm. A flagged miss means the detector reported the scan as doubtful. [Benchmark](tools/check_packed.py)

| Lid | Passed | Flagged misses | Unflagged misses |
|---|---:|---:|---:|
| White | 597 | 61 | 2 |
| Gray | 607 | 51 | 2 |
| Dark | 253 | 383 | 24 |

Both original real scans returned all five prints. Of 84 variations, 80 returned five. The four misses came from blurring or halving the resolution of the scan with a faint seam, each with and without DPI metadata. All four were flagged. Real-scan geometry was checked against the transformed original detections. Ten of 16 rotations and mirrors reproduced every crop within 1 mm. On the clockwise seam scan, shadow-aware sampling improved the maximum difference from 13.6 to 0.76 mm with DPI supplied, but increased it from 0.55 to 1.99 mm with DPI unknown. [Measurements and limitations](DESIGN.md#how-well-it-holds)

The test suite recorded **1,696 passes**, one skip, and two expected failures. To repeat the packed-scan benchmark, run `uv run python tools/check_packed.py fake real`. The real-image checks use the local fixtures in `samples/real/`.

## Remaining limits

Alongside the silent touching-pair merges, a white paper border can blend into the gap, and a broad lid-colored stripe across a single picture can split it during the first pass. The real-scan benchmark uses two original scans, so its transformations measure repeatability on those originals. Absolute crop accuracy was measured on the simulations, where the paper edges are known. [Documented failure cases](DESIGN.md#what-it-does-not-do)
