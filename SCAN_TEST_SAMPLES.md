# Building crop regression cases from real flatbed scans

Start with two families of cases. Transform an entire marked scan to preserve its actual paper edges, shadows and glass. Then reuse only the photograph interiors to render arrangements with a known number of physical sheets. The first family tests whether a crop survives changes of scale and orientation. The second tests whether a cut follows a physical edge or a convincing line *inside* one sheet. The 12-case pilot below found both joined prints and cuts through intact sheets. [Real-scan transforms](tools/check_packed.py) · [Physical print renderer](tests/synth.py) · [Pilot recipe](#reproducing-the-pilot)

## What the existing images contribute

| Original | Evidence worth preserving | Targeted variation |
| --- | --- | --- |
| 8.jpg | Two-sided vertical gutter, rounded horizontal joins, pale indoor pictures | Keep the real joins. Independently vary gutter width, shade and the similarity of facing pictures. |
| 9.jpg | Touching columns and a subtly varying lower edge on the shorter stack | Change sampling scale and subpixel alignment. Check the lower edge against its marks at every scale. |
| 10.jpg | A thin shaded strip at the glass rim close to the right print | Vary rim width and contrast. Include a true print touching the rim and a separate object on the shelf. |
| 3.jpg through 7.jpg | Earlier layouts, including a step in the column boundary on 6.jpg | Retain earlier successes. SHA-256 confirms 3.jpg and 4.jpg are byte-identical to `packed_touch_a.jpg` and `packed_touch_b.jpg`, respectively. Give each pair one source ID. |

On 600-pixel-wide previews of 8–10, the median RGB values of the exposed lower-right shelf were (239, 238, 236), (237, 236, 234) and (238, 237, 235). I sampled columns 390–554 and rows 715–734 after a Pillow BOX resize. Sample the clean glass from a marked patch and preserve its spatial variation when replaying a source. For other scenes, the brightest area can be a picture highlight. The stored DPI on all three originals is 120. Track the DPI passed to the detector separately from any independently verified physical scale used to score the crop. [Current edge marks](tests/test_touching_layout.py) · [DPI handling](src/photosplit/cli.py) · [Existing mark and DPI conventions](tests/real_truth.py)

## Pilot with real photograph interiors

I rendered a matched four-sheet and five-sheet scan from each of 8–10, at both 0 and 2 mm between the columns. In each four-sheet case, the two upper-left pictures are printed together on a single 4.9 × 7 inch sheet. In each five-sheet case they appear on two 4.9 × 3.5 inch sheets. The picture content and the apparent horizontal line stay in the same place. The real sheets have rounded corners. Each result below used the pre-repair detector at commit `402f9cc`, without DPI supplied, on a 400-dpi render.

| Source of picture interiors | 0 mm, five sheets | 0 mm, four sheets | 2 mm, five sheets | 2 mm, four sheets |
| --- | --- | --- | --- | --- |
| 8.jpg | 1 crop, joined | 1 crop, joined | 1 crop, joined | 1 crop, joined |
| 9.jpg | 5 correct | 5 crops, intact sheet split | 2 crops, joined | 2 crops, joined |
| 10.jpg | 5 correct | 5 crops, intact sheet split | 2 crops, joined | 2 crops, joined |

All ten incorrect results carried a relevant doubt. In the two false splits no output preserved the whole upper-left sheet. The judge measured 88.87 mm outside the best single crop. The count alone conceals that distinction. These are development stress cases from three known donors with one rendering model. The two correct results and ten failures describe this pilot only. [Geometry verdict definitions](tests/judge.py)

Rerunning the same cases after repairing scans 8–10 changed one verdict. The five-sheet render from scan 9 with a 2 mm gutter recovered all five sheets with maximum paper loss of 0.14 mm and excess crop of 0.20 mm. Its four-sheet counterpart kept its flagged join. The repaired detector scored three correct, seven flagged joins and two flagged cuts through an intact sheet. Both false cuts occur at zero gutter, where the wall used to distinguish those matched cases is hidden. [Repair measurements](PACKED_LAYOUT_RESEARCH.md#follow-up-on-scans-810)

## Which seam detector passed the pilot?

Each row used the same 12 full scans through `detect_photos`, with DPI withheld. A pass requires one crop per physical sheet and at most 1.5 mm of paper loss or excess on every crop. The four-sheet controls retain the picture transition at exactly the position of the true join in their five-sheet partners.

| Method added to the previous detector | Correct scans | Merged sheets | Split an intact sheet |
| --- | ---: | ---: | ---: |
| Previous detector alone | 3 | 7 | 2 |
| Continuous column gutter | 3 | 7 | 2 |
| Gutter and learned endpoint filter | 4 | 7 | 1 |
| Gutter and agreement between learned and geometric endpoints | 10 | 2 | 0 |
| Gutter and geometric endpoints | **12** | **0** | **0** |

The gutter alone recovered two columns on the 2 mm versions from scan 8. Each column still contained several prints. The selected method measures how far lid-colored pixels reach into the paper along each wall. A short opening that deepens toward the middle is evidence for a rounded corner on each side of a join. Matching that opening on the opposite wall locates the entire seam. A continuous outside edge through a change of picture permits one sheet to contain both pictures. Two image scales must agree on the crop positions. With an exposed gutter, a column with ambiguous ends can remain whole while the other column is split. Where the existing photographic fit agrees on the seams, the detector keeps its long-edge measurements. The greatest paper loss across the pilot was 0.152 mm and the greatest excess was 0.222 mm, rounded upward. [Layout measurements](src/photosplit/layout.py) · [Crop reconciliation](src/photosplit/detect.py) · [Regression test](tests/test_packed_pilot.py)

The experimental CPU classifier used a 17 × 12 linear filter plus bias, totaling 820 bytes in float32. Its 3,200 training patches combined public sample picture textures with simulated joined corners, single corners, bright bands, lines, and plain edges. Its training data excluded scans 8–10. Requiring the classifier to agree with the geometric endpoints lost both zero-gap cases from scan 8. The selected detector adds no model or inference dependency. [Candidate comparison](tools/compare_pilot.py)

Run the regression gate with `.venv/bin/pytest tests/test_packed_pilot.py`. To reproduce a comparison, run `.venv/bin/python tools/compare_pilot.py METHOD` with `legacy`, `gutter`, `classifier`, `combined`, or `corners`. Columns give the method, donor, gutter in mm, physical sheet count, returned crop count, geometry verdict, maximum paper loss in mm and maximum excess in mm. The private pilot uses the hash-pinned local JPEGs. The classifier and additional public-texture stress cases use the repository's downloaded sample photos. [Sample setup](README.md) · [Earlier failures in red](out/pilot-errors/overview.jpg) · [Verified crops on the same inputs](out/pilot-results/overview.jpg) · [Per-case comparison](out/pilot-results/pilot-comparison.csv)

### Trying the common layout after a doubtful crop

The automatic fallback checks scans where a single doubtful crop covers most of the page, or a warned cut or unmeasured edge leaves a panel clipped or divided. It tries three landscape prints beside two portraits when the stronger physical seam checks cannot resolve the layout. Both image resolutions must locate the same row boundaries within 0.9% of the page height. The fit also checks the shelf, gutters, print dimensions and coverage of the original crops. It preserves a plausible four-sheet grouping. A successful inference adds a scan-level review message.

| Cases | Before fallback | With fallback |
|---|---:|---:|
| Numbered original scans | 8/8 | 8/8 |
| Pilot cases constructed from the originals | 12/12 | 12/12 |
| Additional layout variants | 12/12 | 12/12 |
| Stress cases with rounded corners | 16/16 | 16/16 |
| Stress cases with square corners | 2/8 | 4/8 |

Of the four remaining square-corner errors, two five-sheet cases retain a crop spanning the top two left photos. In two four-sheet cases the fallback splits a single sheet along its internal picture boundary. Those two four-sheet cases already failed with the previous detector. Run `.venv/bin/python tools/compare_pilot.py common --stress` for the automatic detector and substitute `guided` for the preceding version. [Detected and expected rectangles for the four failures](out/automatic-layout-fallback/remaining-errors.jpg) · [The two recovered cases before and after](out/automatic-layout-fallback/recovered-crops.jpg) · [Per-case results](out/automatic-layout-fallback/results.csv)

### Using similar print sizes to locate seams

The earlier three-plus-two fit already searched around the one-third, two-thirds and halfway positions. In a traced pale-photo scan it found all three picture transitions. It discarded them when an outer edge could not be traced across enough rows. Another initial crop covered just 79% of its sheet and already carried an edge-measurement warning. Treating that box as a reliable boundary prevented recovery of the missing end.

The new fit estimates the position of the column divider from the two stack heights and the expected number of prints in each. It refines the divider against the exposed shelf, measures picture transitions within 6% of page height on either side of the predicted row positions, and checks the sizes of all five proposed panels after accounting for orientation. The largest corresponding side can be up to 25% longer than the smallest. At each proposed join it checks for an opening onto the lid at both walls or a consistent lateral shift of both print edges. A line inside one sheet can therefore remain inside one crop even when the page proportions predict a seam there. [Implementation](src/photosplit/layout.py) · [Regression cases](tests/test_packed_pilot.py)

A count of five can still hide a merge plus a split. The detector now rechecks a warned crop that spans two proposed sheets. To overturn an earlier photographic cut through one sheet, the new fit can use stronger evidence. All four outer tips of the proposed sheet must be visibly rounded, and both paper edges must continue through the disputed line. A square outer corner or an opening in either wall withholds this override. The size-guided fit targets nearly axis-aligned stacks in the canonical view, including mirrored and quarter-turned pages.

| 320 dpi stress cases, same 1.5 mm tolerance | Previous detector | Size-guided detector |
|---|---:|---:|
| Rounded corners, 1.25 or 3.25 mm | 0/16 | 16/16 |
| Square corners | 0/8 | 2/8 |
| Total | 0/24 | **18/24** |

The six remaining errors all carried a review warning. Among the square-corner scans, a 0.6 mm displacement reveals the lower two cuts. The upper-left transition on a five-sheet scan can still be merged because both walls continue straight through it. With aligned walls even more seams are ambiguous. The 24 cases reuse the same five interiors. They do not represent 24 separate scanner acquisitions. [Size-guided per-case results](out/size-guided-layout/stress-results.csv)

[Seam-search bands and matched four- and five-sheet crops](out/size-guided-layout/seam-search.jpg) · [Size-guided errors outlined in red](out/size-guided-layout/remaining-errors.jpg)

Run `.venv/bin/python tools/compare_pilot.py guided --stress --errors out/size-guided-layout/replay` to reproduce the preceding size-guided run. The earlier `corners` mode keeps the global size-guided recovery disabled for comparison. The `--layout-variants` option exercises 12 additional four- and five-sheet layouts with other public photographs, widths, row heights, corner radii, offsets and page orientations. These have also been used in diagnosis.

The 12 additional layouts improved from 2 correct to 12 correct at 1.5 mm. This includes two four-sheet controls where the photographic fit originally split an intact sheet. In both scans, all four outer tips were rounded and both paper walls remained solid through the picture transition. The largest excess across these 12 was 0.811 mm. This is generated development evidence from known photographs. [Additional layout results](out/size-guided-layout/additional-layouts.csv)

The final suite passed 3,618 tests, with the same two skips and six expected failures. All 168 quick synthetic and 282 real benchmark records matched the preceding detector on every field except timing. The original 12 pilot cases passed. The CLI's 15 exported crops on scans 8–10 were byte-identical, and all 18 size, orientation and DPI variants retained their measured accuracy.

### Generalization and regression checks before size-guided recovery

A separate 24-case stress set used five public photographs, including pale studio and fog scenes. Both column widths and row heights differ from the pilot. The generator crosses physical sheet count (4 or 5), inter-column gap (0 or 1.4 mm), lower-sheet displacement (0 or 0.6 mm) and corner radius (0, 1.25 or 3.25 mm) at 320 dpi. **Both the baseline and the selected method failed all 24** with the same crop counts and geometry scores. Eleven merged prints and thirteen lost paper or split a sheet. Every failure carried a relevant review warning. The chosen photographs are shared across the 24 cases, so these results describe one difficult family.

Tracing the aligned five-sheet case with 3.25 mm corners showed that too few rows on the left wall had a detectable paper-to-lid transition. A pale photo interior fell within the same color threshold as portions of exposed glass. Separate trials fitting the wall from fewer visible rows and tightening the lid-color tolerance still missed physical endpoints at one or both evaluation scales. A square touching corner also supplies no rounded opening. Three additional tests using a separate, high-contrast construction pass for unequal rows, rotation, reflection, a printed stripe, and one hidden endpoint beside a real gutter. These sets distinguish the benefit of visible paper geometry from the unresolved pale-edge problem. There is no fresh physical scanner acquisition in this evaluation. [Stress generator](tools/compare_pilot.py) · [Per-case stress results](out/pilot-results/stress-comparison.csv) · [Overview of residual errors in red](out/pilot-results/stress-errors-overview.jpg) · [Full-size comparisons](out/pilot-results/stress-errors) · [Geometry controls](tests/test_touching_layout.py)

Run `.venv/bin/python tools/compare_pilot.py corners --stress --errors out/pilot-results/stress-errors` to reproduce the additional set. On a failure preview, the left image shows detector output with incorrect crops outlined in red. The right image shows expected sheet outlines in green. Stress filenames encode the method, corner radius in mm, gap in mm, displacement in mm, physical sheet count, and verdict, in that order.

The full suite passed 3,611 tests, including 12 new pilot tests and three additional geometry controls. The two existing skips and six expected failures persisted. All 168 quick synthetic records and 282 real benchmark records matched the previous detector on every reported field except timing. The 15 JPEG crops exported by the CLI on the original scans 8–10 were byte-identical to the previous exports. Eighteen additional size, mirror, rotation and DPI checks on those originals kept the same crop counts and marked accuracy. Coordinates and warnings on originals 3–7 also matched their saved baseline. The broader real benchmark retains its pre-existing errors, including one unflagged join.

On this CPU, three interleaved single-threaded runs per image across the three originals and 12 pilot renders gave median detection times of 5.36 CPU seconds before and 5.98 after. The median paired increase was 0.49 seconds per image using each image's median. Image decoding and crop export were excluded. Timing the trained filter separately on one 1,050-row wall at 850-pixel scan width took a median 0.62 ms across 200 runs. Full-scan time includes wall finding, validation at two scales, and the other detector stages.

## Which cases to add first

1. **Replay the marked originals.** Add 8–10 to the real benchmark's *marked* job enumeration. Today the expanded marked transforms are selected by membership in `MARKED_CROPS`, which names two earlier sources. Start with the original, quarter turns, a mirror, two resizes and a JPEG re-encode. Apply the same forward transform to the hand marks. For a partially off-glass print, clip the source polygon to the original glass **before** adding padding or rotating. Otherwise a test can require recovery of paper that was never scanned. Include the file as read by the CLI and a separate run with known DPI where available. [Existing job enumeration and transforms](tools/check_packed.py) · [Source-visible geometry comparison](handoff/reports/repair-20261205/result.md) · [OpenCV geometric transforms](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)
2. **Add the pilot's paired sheet counts.** Use `PhotoSpec.picture`, `corner_radius_mm`, `shadow_sides` and `make_scan` to put donor interiors inside new paper outlines. Save placement parameters as truth before detection. Check a three-print column by itself, a two-by-two layout, a removed print and an extra print on the shelf. Also render one collage whose outer shape and interior lines resemble the layout. Keep actual photos with windows, horizons and pale borders among the donors. For ambiguous images, report the cut and whether the user received a relevant warning. [Renderer](tests/synth.py) · [Existing seam, collage and shelf controls](tools/check_packed.py) · [Current layout controls](tests/test_touching_layout.py)
3. **Vary the evidence close to disappearance.** Use independent gaps in each stack and between stacks. Begin with 0, 0.5 and 2 mm. Cross square and rounded corners, offsets between rows, opposing-paper color differences, scanner-rim shading, and glass-edge clipping. Include touching cases with both corner openings visible, one opening visible and both clipped. For output scale, include an actual-size case above 300 dpi and a downsampled stress case with its own tolerance. For each parameter record whether it is a measurement from a source or a deliberate stress value. [Seam and contact benchmark families](tools/check_packed.py) · [Scanner shading and corner model](tests/synth.py)
4. **Cover interactions deliberately.** Keep matched controls fixed while changing one physical condition. Use a reproducible pairwise covering array for the remaining combinations. Explicitly add three-way cases for gutter width × facing picture contrast × output scale, and rim shading × outer margin × scale. Record which combinations have been covered. A fresh random seed exercises content variation but gives no accounting of which boundary conditions were visited. [NIST Practical Combinatorial Testing](https://www.nist.gov/publications/practical-combinatorial-testing)
5. **Group by original acquisition.** Give every variant a source hash, acquisition or print-set ID, donor print IDs, seed, render parameters, label version, true scale if known, supplied DPI, expected sheet IDs and visible polygons. Build composites using donors from one evaluation partition. Report metrics by source and layout as well as per case. Treat scans already used in diagnosis as permanent regression cases. Reserve the next independently acquired batch, preferably including new prints and another arrangement or scanner, for a final check after freezing the change. [Grouped evaluation guidance](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

For quick regression runs, pin a small set with examples of each failure and its matched control. Generate the larger matrix on demand using the existing checker's sharding and JSON records. Compare old and candidate results on the **same case IDs**. List every formerly correct case that fails, newly silent failure, newly split intact sheet and increased per-print paper loss beyond the agreed tolerance. Keep checks for overlarge crops, extra objects and legitimate review warnings. For original scans, review marks independently of the detector and record their uncertainty. For private source images, track recipes and marks in the repo and use local originals or public/synthetic substitutes for CI. [Checker and case records](tools/check_packed.py) · [Visible-paper judge](tests/judge.py) · [Real annotation convention](tests/real_truth.py)

## Reproducing the pilot

The pilot used Python 3.12.3, Pillow 13.0.0, NumPy 2.5.5 and OpenCV 5.1.0. Use the current 8–10 entries in `MARKS`, read directly from the source previews, with `tests/synth.py` and `tests/judge.py`. Use a checkout of the detector at `402f9cc` to reproduce the table, or the candidate detector for a paired comparison. From the directory holding the original JPEGs, put that detector's `src` directory and the current `tests` directory on `PYTHONPATH`. The following program runs the twelve cases without writing images.

```python
import cv2
import numpy as np
from PIL import Image

from judge import judge
from photosplit.detect import detect_photos
from synth import PhotoSpec, fit_picture, make_scan
from test_touching_layout import MARKS

cv2.setNumThreads(1)
dpi = 400

for donor in (8, 9, 10):
    with Image.open(f"{donor}.jpg") as image:
        height = round(image.height * 1200 / image.width)
        small = np.asarray(image.resize((1200, height), Image.Resampling.BOX))

    faces = []
    for mark in MARKS[donor]:
        corners = np.asarray(mark) * 2
        # Stay 16 pixels inside every marked side, discarding donor seams.
        x0 = max(corners[[0, 3], 0]) + 16
        x1 = min(corners[[1, 2], 0]) - 16
        y0 = max(corners[[0, 1], 1]) + 16
        y1 = min(corners[[2, 3], 1]) - 16
        faces.append(small[y0:y1, x0:x1])

    for gap_mm in (0, 2):
        for single_upper_sheet in (False, True):
            right_x = 4.9 + gap_mm / 25.4 + 1.75
            placements = []
            if single_upper_sheet:
                pair = np.concatenate([fit_picture(f, 1960, 1400) for f in faces[:2]])
                placements.append(((2.45, 3.5), (4.9, 7), pair))
            else:
                for i in (0, 1):
                    placements.append(((2.45, 1.75 + 3.5 * i), (4.9, 3.5), faces[i]))
            placements.append(((2.45, 8.75), (4.9, 3.5), faces[2]))
            for i in (0, 1):
                placements.append(((right_x, 2.45 + 4.9 * i), (3.5, 4.9), faces[3 + i]))

            specs = [PhotoSpec(center, size, picture=face, corner_radius_mm=2.5)
                     for center, size, face in placements]
            pixels, truth = make_scan(specs, canvas_inches=(8.5, 10.55),
                                      dpi=dpi, seed=173, shadow=False)
            found = detect_photos(pixels, None)
            verdict = judge(found.photos, found.doubts, [box.corners() for box in truth],
                            pixels.shape, 1.5 * dpi / 25.4)
            print(donor, gap_mm, len(truth), len(found.photos), verdict.kind, verdict.flagged)
```

## Recognition accuracy audit, 2026-12-08

The baseline is commit `37e335c`. A successful page exports one crop per physical sheet, retaining its visible paper and borders. A split through one sheet, a join of two sheets, an extra crop or an edge outside tolerance fails the entire page. In the measurements below, the tolerance is 1 mm for simulated pages and 1.5 mm for physically scaled hand marks. Marks made on 600-pixel previews have a separate pixel tolerance. Distances are maxima over visible polygons. A 2 mm border lost on two adjacent sides therefore produces about 2.83 mm of missing extent at the corner.

### Original scans and changed copies

The originals present in the workspace give 65 physical prints on 16 distinct pages after deduplication. All 16 returned the expected count with the CLI's default DPI selection. Eight have corner marks. The two with physically scaled marks passed at 1.5 mm. The other six passed the existing 4 px criterion on a 600 px preview, with maximum coordinate errors ranging from 2.05 to 3.92 px. The other eight pages have count checks. The historical `8-failed.jpg` is a numbered preview of `8.jpg`. The originals have been used during development. [Physical marks](tests/real_truth.py) · [Preview marks and checks](tests/test_touching_layout.py)

Two of the original pages supply 114 geometry records including changes of orientation, cropping, recompression, blank margins and supplied DPI. Corrected scoring gives 33 right, 57 joins, 23 oversized and one with missing paper. Of the 81 wrong records, 25 have the correct number of crops. All 20 records with added 8 mm margins fail. They cover several transformations and DPI settings of the same two acquisitions. In the A scan, a crop of the middle of the page with known DPI produced one crop for three visible sheets. The only doubt described contact with the scanner edge. The benchmark counts this as a silent join. Its definition of silence concerns warnings relevant to the error. [Real benchmark and transform recipes](tools/check_packed.py)

The scorer now clips the hand marks to the paper visible on the original glass before it pads or rotates the scan. For the 32 affected records, holding all predictions fixed changed the number scored as missing paper from 27 to zero. Of those 27, 23 had joined sheets, two had excess crop and two met tolerance. The scorer also counts an extra, entirely off-glass box as an erroneous output. It produces a blank file on export. [Per-record rescoring](out/recognition-audit-20261208/rotated-truth.json) · [Scoring tests](tests/test_judge.py)

### Full synthetic benchmark at 600 DPI

| Case family | Wrong pages | All pages |
| --- | ---: | ---: |
| Packed grids | 10 | 660 |
| Edge-to-edge seam cases | 2 | 48 |
| Two columns separated along one line | 37 | 80 |
| **Total** | **49** | **788** |

The frozen baseline and the final working tree agree on all 788 case verdicts, counts, warning classifications, and maximum missing and excess distances. The 49 failures comprise 43 joins, four oversized crops and two pages with missing or split paper. In the two-column family, all 12 pages with no contact passed, as did all 12 with only corner contact. When the columns touched along a length, 37 of the other 56 pages failed. Fixing all 37 in isolation would leave 12 errors and give about a fourfold improvement on this particular mixture.

Every one of these 49 errors had a relevant doubt. Applying the default CLI doubt criterion accepted only 271/788 pages, all correct. The other 517 pages included 468 geometrically correct pages. In the 114 marked real-image records the same criterion accepted zero pages, so the error rate *among accepted pages* there is undefined. The CLI still writes its best crops on a doubtful page and returns status 1. These acceptance counts describe what would pass a downstream check for status 0. [Paired comparison and totals](out/recognition-audit-20261208/summary.json) · [600 DPI records](out/recognition-audit-20261208/packed-600.jsonl) · [Real records](out/recognition-audit-20261208/real.jsonl)

```sh
.venv/bin/python tools/check_packed.py fake --full --fake-dpi 600 --workers 8 --json /tmp/packed-600.jsonl
.venv/bin/python tools/check_packed.py real --workers 8 --json /tmp/packed-real.jsonl
.venv/bin/python tools/compare_capture.py
```

### Change one capture condition at a time

The baseline comparison uses two pairs of square-cornered prints, three seeds, no shadow, a known 600 DPI and fixed picture content across each gap sweep. The first pair contains two 3.5 × 5 inch prints. The second contains a 2.5 × 4 and a 3.5 × 4 inch print. With no gap their joint outline is a standard 4 × 6 inch rectangle.

| Measured gap | Correct pages | Joined pages | Joins without a relevant doubt | Correct pages sent to review |
| --- | ---: | ---: | ---: | ---: |
| 0 mm | 0/6 | 6 | 3 | 0 |
| 0.13 mm | 3/6 | 3 | 3 | 3 |
| 1 mm | 3/6 | 3 | 3 | 3 |
| 3 mm | 6/6 | 0 | 0 | 3 |

On the zero-gap pages, a template from a different verified page brought the three silent joins to review. All six pages still contained a joined crop. On three further pages with a 2 mm white paper border, changing the simulated light lid level from 250 to 236 recovered the border on every page. Maximum missing extent fell from 2.865 mm to 0.052 mm. The printed pictures, paper and DPI stayed fixed. On the separate archived 600 DPI controls both touching pairs and the white border failed silently. A correct count on the white-border control hid 2.86 mm of missing extent. [Capture comparison and replay script](tools/compare_capture.py) · [Capture results](out/recognition-audit-20261208/capture-baseline.csv) · [Archived border comparison](out/known-failures-600dpi/white-border-comparison.png)

### Which changes are worth pursuing?

**Handle blank glass and partial layouts first.** On the two marked originals with 8 mm added on all sides, both known and unknown DPI passed the existing outside-glass check. The occupied windows still included excess margin. The layout checks returned no accepted alternative. Running the full detector again on those same windows gave 0/4 pages within 1.5 mm. Cropping at the exact original scan boundary, known only from test construction, gave 3/4. For the next change, test how well the proposed window and each crop follow the paper, including clipped edges, missing sheets and the exposed shelf. The five-box recovery candidate on B included 38.75 mm of extra material with DPI withheld and 38.87 mm with DPI supplied. Retain a single-sheet collage with an interior stripe as a negative control. [Window coordinates, branch trace and measured outcomes](out/recognition-audit-20261208/window-probe.jsonl)

**Show the disputed seam when a batch layout disagrees.** We transferred a four-slot or five-slot template from a different donor pilot to the same 24 matched stress pages at 320 DPI. Automatic detection passed 20/24. With the four-slot template, four-sheet results improved from 10/12 to 12/12 and five-sheet results fell from 10/12 to 8/12. The five-slot template gave the same 20/24 total as automatic detection. A magnified view of both endpoints and an explicit split/keep choice would let the operator resolve exactly which paper was on the glass. [Per-page template results](out/recognition-audit-20261208/template-transfer.csv)

**Measure the cost of a new warning.** On the 1 mm unequal-pair controls, the gap search proposed both paper boxes. Their union fit the standard 4 × 6 size, and the measurements at the ends of the strip left its interpretation uncertain. The production detector kept the union. A trial rule added a doubt on all three incorrect 600 DPI pages. On six correctly cropped single sheets printed with two pictures and a lid-colored divider, it added two false alarms at the same resolution. All three pairs still exported as one crop. We discarded this rule. [Capture trial outputs](out/recognition-audit-20261208/rejected-warning.csv) · [Single-sheet controls](out/recognition-audit-20261208/single-sheet-controls.csv)

One production fix handles an empty background sample in the coarse lid model. Two packed 150 DPI examples formerly raised an exception. They now return crops with relevant doubts, with eight crops for seven sheets and one crop for three. Both pages still fail the geometry check. The same two layouts at 300 and 600 DPI produced the same geometry before and after the fix. [Regression case](tests/test_review_cases.py)

### How to test a hundredfold reduction

Freeze the baseline, candidate, scoring tolerances and operating rules before the blind test. Keep each scanner session, print set and all derivatives together. Sample the actual scanning workflow, recording paper count and visible polygons independently of the predictions. Run both versions on the same pages. Report wrong pages / all pages, silently wrong pages / all pages, wrong automatically accepted pages / automatically accepted pages, and the share sent for review. Report failures after human review and actual correction time separately if the claim includes review. Keep a random sample of accepted pages in the manual audit.

For a previously established 1% wrong-page rate, the hundredfold target is 0.01%. With zero errors on independent representative pages, the one-sided 95% upper bound is `1 - 0.05**(1/n)`. Reaching 0.01% requires 29,956 such pages. If the baseline is also estimated, use a confidence interval for the paired risk ratio accounting for session clustering. Freeze a minimum automatic acceptance rate when making a claim about unattended exports. The stress counts above measure behavior under controlled changes. They cannot supply that deployment denominator.
