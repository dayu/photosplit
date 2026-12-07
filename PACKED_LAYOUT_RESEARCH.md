# Finding boundaries between touching prints

A narrow search for a color change across an expected print edge is worth doing on these scans. In `7.jpg`, the lower two photographs on the left show similar foliage. At a scan width of 600 pixels their shared edge has a median color change of 85.5 levels, compared with 35.25 on nearby parallel lines. An off-the-shelf grayscale line detector covers only 18% of this edge at that resolution. The recurring arrangement tells the detector where to take the color measurement.

## What the published methods offer

| Method | Application to these scans |
| --- | --- |
| **Herley’s recursive flatbed segmentation** | Counts foreground pixels in each row and column. Exposed background can divide a scan into smaller problems. The author discusses configurations the recursive cuts cannot separate and suggests refining corners at full resolution. This is a good fit for the exposed lid below the shorter stack. A touching interior edge needs another signal. [Microsoft Research report, sections III–V](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2004-01.pdf) |
| **Guerzhoy and Zhou’s rectangle hypotheses** | Generate candidate rectangles from edges and corners, adjust their positions, then verify them against image evidence. The authors tested 90 scanner previews. For images containing three touching photos they counted 38 correct detections, two spurious detections, five misses and two inaccurate boundaries. They explicitly observed touching pairs merging into a single rectangle. This supports testing the dimensions and coverage of a complete proposed split. [CRV paper, sections 5–7 and Table 1](https://www.cs.toronto.edu/~guerzhoy/crv08.pdf) |
| **Line Segment Detector (LSD) and multiscale LSD** | LSD groups aligned gradients and tests the statistical significance of each resulting segment. Salaün and colleagues propagate coarse segments to finer resolutions, recheck gradient alignment and merge supported fragments. Their evaluation measures 3D reconstruction. For scans, the transferable idea is to search coarsely and refine a candidate against finer pixels. A significant segment can also be a building edge inside a print. [LSD paper and reference implementation](https://www.ipol.im/pub/art/2012/gjmr-lsd/) · [Multiscale LSD, section III](https://imagine.enpc.fr/~renaud.marlet/publi/ICPR-2016-Salaun-et-al.pdf) |
| **Probabilistic Hough transform** | Edge pixels vote for compatible straight lines. Minimum segment length and maximum gap control how much missing evidence a segment can span. It supplies a second line proposer to measure on these images. The user still needs to know which lines separate two physical prints. [OpenCV Hough transform tutorial](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html) |
| **Matching recurring layouts** | Vitagliano and colleagues represent individual regions and their spatial relationships as a graph and compare layouts across files. They evaluated spreadsheets. For a collection of photos, the analogous representation is the number and orientation of prints in each stack, their relative positions and their aspect ratios. Geometry can survive a change of photographic content or scan resolution. [Mondrian paper and domain of evaluation](https://arxiv.org/abs/2109.06630) |

## Measurements on the three failed scans

I marked internal boundaries by eye on 600-pixel-wide previews and ran OpenCV 5.1.0 locally on grayscale copies resized directly from each original to widths of 300, 600 and 1200 pixels. For each marked boundary I measured the fraction of its length supported by the union of nearby line segments. A segment qualified when both endpoints lay within three pixels of the reference line and its projected length reached ten pixels, in 600-pixel coordinates. Coverage below pools the three scales. The two vertical measurements allow for movement of the stack divider where the upright prints meet.

| Scan and proposer | Left upper join | Left lower join | Right join | Vertical upper | Vertical lower |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5, LSD | 99% | 97% | 99% | 91% | 89% |
| 5, Hough | 96% | 94% | 81% | 90% | 97% |
| 6, LSD | 100% | 85% | 100% | 75% | 98% |
| 6, Hough | 100% | 94% | 89% | 97% | 99% |
| 7, LSD | 66% | 40% | 100% | 87% | 73% |
| 7, Hough | 89% | 27% | 100% | 100% | 100% |

On the lower-left join of `7.jpg`, LSD covered 21%, 18% and 31% at the three individual widths. Hough covered 0%, 0% and 27%. The 1200-pixel-wide scan produced 5,472 LSD segments and 4,744 Hough segments across the entire image. Coverage measures how much evidence lies near a *known* join. These percentages do not measure crop accuracy or how many spurious cuts a detector would make.

**Reproduction details.** Decode each original in grayscale, resize with area interpolation, run standard-refinement OpenCV LSD with its defaults, and map endpoints to width 600. For Hough, apply Canny with thresholds 50 and 120, then `HoughLinesP` with one-pixel distance bins and half-degree angle bins. For a resized width W, round 0.04W, 0.045W and 0.013W to get the vote threshold, minimum line length and maximum gap. The left horizontal marks ran from x = 10 to ten pixels before the stack divider. Approximate divider x, two left y values, right-join y values at both ends and bottom of the right stack were respectively (343, 245, 492, 364/364, 711), (360, 245, 493, 348/346, 713) and (342, 245, 492, 345/345, 693). The right mark ran from ten pixels beyond the divider to x = 580. Vertical marks stopped ten pixels short of the right join and both ends of the stack. For scan 6 the upper vertical mark used x = 362 and the lower mark ran from x = 358 to 361.

**Direct color check.** On the 600-pixel-wide color copy, compare rows y−2 and y+1. For each x from 10 through 329 take the largest absolute difference across the three channels, then take the median across x. Search within three rows of each marked left join for its peak. The first number in each pair below is this peak and the second is the median score of parallel rows 4–15 pixels away in both directions. Values are on the 0–255 scale.

| Scan | Upper join, peak / nearby | Lower join, peak / nearby |
| --- | ---: | ---: |
| 5 | 132 / 10 | 71.5 / 12 |
| 6 | 93.5 / 3 | 57 / 13.5 |
| 7 | 73.5 / 23.25 | 85.5 / 35.25 |

## Applying a recurring layout

For this family the useful prior is *three landscape prints beside two portrait prints*. The number and orientation of prints constrain where each divider can lie. The local color and line measurements supply its exact position and tilt. The gap below the shorter stack provides independent support that the proposed arrangement describes physical objects. A single print of a collage can contain the same interior lines.

For a future layout library, derive candidate patterns from reviewed crop boxes, store coordinates relative to the scan dimensions, and keep the range of observed aspect ratios. Rank patterns by evidence on the new scan, including the weakest required divider, the outside paper edges and the dimensions of all proposed prints. Keep the ordinary result when the evidence is ambiguous. Evaluate new patterns on separately acquired scans, including single collages and different numbers of prints. The measurements here cover three closely related originals and support a targeted repair for this family.

## Repair and verification on this collection

The detector now checks this arrangement when the ordinary pass reports a possible join and its crops cover most of the glass. It measures the row boundaries from color changes, uses their heights to estimate the column widths, and measures the vertical divider separately between successive junctions. Each line must stand out against nearby parallel lines. Two working copies, up to 440 and 1,280 pixels wide, must agree on the proposed corners. Print proportions and the exposed lid below the shorter stack provide independent checks. The CLI and web editor both use this detector. [Layout implementation](src/photosplit/layout.py) · [Detector integration](src/photosplit/detect.py)

| Original | Crops before | Crops after | Largest corner-coordinate difference on a 600-pixel-wide preview |
| --- | ---: | ---: | ---: |
| 5.jpg | 1 | 5 | 2.04 px |
| 6.jpg | 1 | 5 | 3.92 px |
| 7.jpg | 1 | 5 | 2.30 px |

The reference corners were marked by eye on the previews before changing the detector. The last column is the largest absolute difference in either x or y across all five crops. On scan 6 the vertical divider steps sideways where the right-hand prints meet. A rectangular crop that preserves the visible image can include a sliver of its neighbor there. The original-file comparison used automatic DPI handling. Scans 3 and 4 each continued to yield five crops. [Reference corners and regression tests](tests/test_touching_layout.py)

Each failed original also produced five crops with explicit 600 dpi, at widths of 600 and 900 pixels, on a quarter-turned copy made at width 1,800, and on a mirrored copy made at width 1,200. Across those 15 variations the largest coordinate difference from the preview marks was 4.12 pixels. As a negative control, stretching the upper-left picture across the first two cells of each real scan erased one boundary while preserving the other joins and the exposed lid. The layout check declined all three altered scans. The synthetic regression cases also exercise an extra object on the lid and a single rectangular collage. [Regression cases](tests/test_touching_layout.py)

## Follow-up on scans 8–10

| Original | Earlier crops | Corrected crops | Largest corner-coordinate difference on a 600-pixel-wide preview |
| --- | ---: | ---: | ---: |
| 8.jpg | 3 | 5 | 3.22 px |
| 9.jpg | 1 | 5 | 2.05 px |
| 10.jpg | 1 | 5 | 3.69 px |

The rounded-corner detector starts with a seam fragment. It looks for exposed glass opening around **both ends**, then measures the image between the openings. A cropped-off end or a corner enclosed by neighboring prints can deprive it of that evidence. With automatic DPI, the gap pass on scan 9 tried twelve fragments and accepted zero anchored seams. On scan 8 the later gap pass accepted two. Finding those seams still left a second decision about which regions to crop. [Corner and seam detector](src/photosplit/detect.py)

- **Scan 8.** The old layout fit alternated between the left and right walls of a real gutter. One coordinate missed its paper edge by 10.34 preview pixels. The reconciliation step also refused to split a crop marked as crossing a picture because that warning did not qualify as evidence of a join. The repair measures both walls of a continuous strip of glass and compares the combined area of unreliable old cuts with the measured prints. Reliable old crops retain their own bounds. With a visible gutter, a corner opening or step at one join and an uninterrupted wall at another make the proposed split ambiguous. [Layout fit](src/photosplit/layout.py) · [Reconciliation](src/photosplit/detect.py)
- **Scan 9.** On the 1,280-pixel working copy, the bottom edge of the short stack varied by two pixels from its fitted line. Too few samples met the fixed 1.5-pixel tolerance, although the smaller copy passed. Scaling the edge tolerance with the working image recovered this scan on its own.
- **Scan 10.** A shaded strip at the right edge of the glass counted as paper. It caused the coarse fit to report unexplained material and the fine fit to place samples on two different edges. The repair admits neutral shading along the rim when its pixels connect to the exposed glass below the short stack.

Widening the lid-color tolerance everywhere to 24 intensity levels made the layout fit fail on earlier scan 7. Applying a rim correction solely by color lost a pale sky in a generated five-print scene. Requiring a connection to exposed glass recovered the sky. In a separate paired trial, measuring both sides of a gutter recovered five separate sheets but also split two pictures printed on one sheet. Checking the gutter wall at the apparent join kept the five-sheet recovery and declined the ambiguous four-sheet layout. [Paired trials and reproduction recipe](SCAN_TEST_SAMPLES.md)

Tests on the originals used hand-read preview marks for all four corners of each print. Each scan also produced five crops at explicit 600 dpi, at widths of 600, 900 and 2,540 pixels, after mirroring at width 1,200, and after a quarter turn at width 1,800. Across those 18 variations, the largest absolute difference in either coordinate was 3.78 preview pixels. Erasing an interior seam or placing another object on the exposed glass made the layout check decline all six altered scans. Scans 3–7 retained five crops each. Against the pre-repair detector their largest change in any corner coordinate was under 0.15 original scan pixels, with identical doubts.

A further check on transformed copies of scan 4 exposed a different problem. Its recessed middle print can leave a wide pocket of glass enclosed by its neighbors. Treating one wall as the shared divider gave five boxes but up to 8.68 mm of excess crop on the copy turned by one degree. The final detector checks the width of a persistent lid-colored band before accepting a shared divider, including pockets disconnected from the outer glass. All 282 records from the earlier real-scan benchmark then matched the pre-repair results, as did all 168 quick synthetic benchmark records. These comparisons exclude execution time and include each recorded geometry score, count and warning verdict. [Real and portable regression cases](tests/test_touching_layout.py) · [Packed benchmark](tools/check_packed.py)
