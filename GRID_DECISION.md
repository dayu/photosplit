# Gap-grid hybrid: decision

Decision: the gap-grid hybrid does not become a production step. The detector
instead measures short wedges of lid itself (`_short_strips`, `_short_wedges`
in `src/photosplit/detect.py`), which is the part of the grid prototype that
made the difference. That change gets the same gain on the white lid as the
hybrid, with fewer silent failures on the contact set, at about 4% more
processor time instead of about 60%.

"Silent" means a wrong result with no doubt. "Right" means every print found
within the judge's tolerance. The four detectors compared:

- port: the merged code with Codex's taper split and corner-opening seam
  (commit 428ad84).
- port + hybrid: port, with Codex's hybrid run after the detector (commit
  25d9812, switched on by `PHOTOSPLIT_GRID=hybrid`). A box is split only
  when it holds exactly two grid cells, a measured wedge matches their facing
  sides, and the production outer-edge check (`_leaves_outer_edge`) passes.
  Each split gets the "cut crosses a picture" doubt.
- short wedges: port, plus the short-wedge search (branch grid, commit
  c7be5a9).
- short wedges + hybrid: both (commit 4da34d5).

All four were measured with the same tools (tools from c7be5a9, which are
identical to the tools of the port benchmark, 3842fd9).

## Full fake benchmark on bax (light lid, 24,912 scans)

| Detector | Right | Silent |
| --- | --- | --- |
| port | 20,924 | 1,854 |
| port + hybrid | 20,963 | 1,844 |
| short wedges | 20,955 | 1,845 |
| short wedges + hybrid | 20,970 | 1,843 |

Rows that changed, port then port + hybrid then short wedges:

| Set (scans) | Right | Silent |
| --- | --- | --- |
| Two prints meeting at a corner, all (288) | 254 / 280 / 284 | 8 / 1 / 0 |
| of which 1.5 mm overlap (96) | 62 / 90 / 92 | 8 / 1 / 0 |
| of which tilt -1 degree (96) | 64 / 90 / 92 | 8 / 1 / 0 |
| One print in three has a pale sky (660) | 416 / 418 / 416 | 84 / 83 / 83 |
| Every print has a pale sky (660) | 259 / 263 / 260 | 103 / 103 / 103 |
| 18 levels darker to the left (660) | 521 / 523 / 521 | 70 / 69 / 70 |
| Real shadow, strong side left (660) | 595 / 596 / 595 | 39 / 38 / 39 |
| Lid 246 (660) | 587 / 588 / 587 | 48 / 48 / 48 |
| Dark background, classic (660) | 268 / 269 / 268 | 58 / 58 / 58 |

No other row changed. No row has more silent failures than port for either
change. Every extra right result of the hybrid outside the contact set
carries a doubt, so the user still checks those scans by hand.

Silent failures that differ between short wedges and port + hybrid (the
`--list-silent` lists):

- The hybrid fixes two silent joins that short wedges keep:
  `layout=three in a column, gap=0.0, tilt=1.0, margin=10, seed=2,
  shadow=real, strong side left` and `layout=3 sideways + 2 upright,
  gap=1.0, tilt=1.0, margin=0, seed=1, uneven=18 levels darker to the left`.
- Short wedges fixes one silent loss that the hybrid keeps:
  `tilt=-1, overlap=1.5, transpose=True, known=True, width=3.5, dpi=150,
  lid=246` (contact set).

Why short wedges misses the two joins (traced on molokai): in both, the
wedge is found and measured. In the first, the line drawn through the wedge
does not cut the region when the scan is looked at again (`_detect` reports
no cut). In the second, the line drawn past the narrow end of the wedge cuts
the neighbouring print in the other column, and the joined box itself stays
whole, so `matching_pair` sees one part and refuses. The grid avoids both
because it labels cells between all strips instead of cutting regions.

Short wedges + hybrid against short wedges, same bax benchmark: the two joins
above become right, and nothing else changes in the silent lists. Right
rises by 15, and all 15 carry a doubt: contact 284 > 288 (the four scans at
300 dpi with unknown resolution that were wrong with a doubt), every print
has a pale sky 260 > 264, one print in three has a pale sky 416 > 418,
18 levels darker to the left 521 > 523, and one each in 12 levels darker
toward the bottom, lid 246, real shadow strong side left and dark
background classic.

## Gap-grid check (tools/check_gap_grid.py), molokai

146 simulated scans, passed within 1 mm (doubts not counted), detector alone
and with the grid hybrid:

| Detector | Alone | With hybrid |
| --- | --- | --- |
| port | 129 | 137 |
| short wedges | 138 | 139 |

The one case the hybrid still adds to short wedges is a bordered pair on a
dark background (`bordered, dark, 1.5 mm`). Both fail the same seven
others: two fresh collages with a pale rim, one bordered pair on the light
lid, the 2x3 wallets at seed 7 and 0.5 mm, and three of the four "new
contact" scans at 1.25 degrees and 1.5 mm overlap (the grid alone also
fails these).

Real scans: 84 of 84 packed variants and 6 of 6 other real scans for all
four. The grid alone gets 31 of 84 packed variants.

## Processor time, molokai

CPU seconds of one process, on 162 scans (the gap-grid fixtures: contact,
layouts, single prints, new contact, every third packed real variant and
the other real scans):

| | Median per scan | Total |
| --- | --- | --- |
| port detector | 2.11 s | 442 s |
| short-wedges detector | 2.20 s | 460 s |
| grid pass of the hybrid | 1.16 s | 269 s |

Short wedges cost 2.5% (median per scan) and 4% (total). The hybrid adds a
second full pass of 61% to 63% of the detector's time. The handoff already
lists processor time at 1.5 to 2 times the baseline as a known problem.

## Why not the hybrid

- On white-lid sets it removes 10 silent failures of 24,912 against port.
  Short wedges removes 9, and on the contact set, where the gain is, it
  removes all 8 against 7 for the hybrid.
- On top of short wedges, on the full bax benchmark, it fixes two silent
  joins in 24,912 scans and turns 13 wrong results that carried a doubt
  into right results that still carry one, for about 60% more processor
  time per scan. That is not a modest rise.
- The grid is a second detector with its own lid model and line search. Its
  result is used only when it agrees with a measured wedge, so every case
  it fixes is one where the detector already measured the wedge and failed
  to cut. Those two cuts are better fixed in the detector's own cut.

## Tests

Full suite on the grid branch (c7be5a9), molokai, -n 12: 2828 passed,
4 skipped, 21 xfailed, 1 failed. The failure is
`tests/test_project.py::test_gitignore_covers_images_in_any_case_and_the_data_folders`,
which also fails on port and merged: the private repo's `.gitignore` is a
short stand-in.
