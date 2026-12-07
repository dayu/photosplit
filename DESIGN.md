# Design: photosplit

photosplit is a Python command-line program. It takes a flatbed scan that
contains several printed photos, finds each photo, straightens it, and saves
it as its own file.

The original design was agreed on 2026-11-30. The detector has since been
tested on simulated scans, six public flatbed scans and eight numbered
packed scans from the user's scanner. The [two-stack recovery](#recovering-two-packed-stacks)
section describes the automatic layout checks used on the numbered scans.

## What it does

The input is a flatbed scan of physical prints. Capture at the scanner’s
actual resolution, typically 400–600 dpi. The detector accepts mixed sizes
and uses familiar formats such as 4×6 and 5×7 inches as evidence during
edge recovery and size checks. Visible lid between sheets supports free
placement on a light or dark backing. The packed two-stack fit uses light
lid and searches for measurable paper boundaries.

Each output contains one detected sheet with its visible paper border,
deskewed in the scan’s orientation. The web editor also supports quarter
turns. Exports preserve the source format, bit depth and applicable color
profile. The source scan is read-only.

## How you run it

```
uv run photosplit scans/ -o out/
uv run photosplit scan01.jpg
uv run photosplit scans/ --dpi 300
```

| Argument | Meaning |
| --- | --- |
| `INPUT` | One scan file, or a folder of scans. Subfolders are not searched. |
| `-o DIR` | Output folder. Default: a folder named `out/` next to the scans. |
| `--dpi N` | Scan resolution in dots per inch, for files that don't record it or record a value that cannot be right. |

Accepted file types are JPEG (`.jpg`, `.jpeg`), PNG (`.png`), and TIFF
(`.tif`, `.tiff`). The optional local web editor opens with `photosplit-web`.

## Assumptions about the scans

- The background is the scanner lid, white or light gray. A dark background
  (lid open, or dark paper behind the photos) works for spaced prints.
- A gap of about 3 mm between prints and around the glass usually exposes
  the paper edges. For packed prints, step 13 also looks for narrower gaps
  and visible seams. The scan can end at or inside a print.
- Each photo is tilted by a small angle, normally under 20 degrees.

## Output

Each photo is saved in the same format as its scan. The name is the scan's
name plus a number: `scan01_1.jpg`, `scan01_2.jpg`. Photos are numbered top to
bottom, then left to right. Photos whose centers are at about the same height
(within half a photo height) count as one row.

- JPEG outputs use quality 95.
- Each output keeps the scan's resolution value and color profile.
- A 16-bit TIFF scan gives 16-bit TIFF outputs.
- CLI reruns restore fingerprint-matched web reviews and check ownership of
  previously reviewed outputs. `--redetect` requests a fresh detection.

A preview image for each scan goes in `out/preview/`. It is a small copy of
the scan with a numbered rectangle drawn around each photo found. The
rectangle is green for a normal result and red for a doubtful one.

## How the program finds the photos

Detection uses classic image processing with OpenCV. There is no AI model, so
the program runs offline and needs no graphics card.

1. Read the scan. Read its resolution and color profile from the file.
2. Make a small working copy (about 100 dots per inch) so detection is fast.
   A scan below 100 dots per inch is used at its own resolution, and every
   distance in the steps below is worked out at that resolution.
3. Work out the background color from a band along the four scan edges, from
   1 mm to 5 mm inside the edge. The band is split into lines that run along
   an edge. The largest group of lines with about the same color (each
   within 8 levels of one chosen line, on a scale of 0 to 255) is the
   background. A dark bar or shadow strip on one edge, or a photo near the
   edge, does not change it. Bars about 3 mm or deeper on several edges can
   be taken for the background. The whole scan then comes back as one
   region and is reported as doubtful.
   This also tells the program whether the background is light or dark.
   The band shows the lid only when lid lies along the scan edges. When
   prints cover the edges, the largest group of lines is a picture. Two
   real scans on a white lid gave dark brown (RGB 69, 62, 57, from night
   photos along the left edge) and dark blue (51, 66, 113). The program
   then reports a dark background although the lid is white, and marks
   the white gaps as part of a photo. Step 13 finds the lid color again
   from the gaps and corrects this.
4. Mark every pixel that differs from the background color. Also mark sharp
   edges, which catches the thin shadow line a scanner leaves around a photo.
   This is what lets a white-bordered photo be found on a white lid.
5. Clear marked strips that run along a scan edge. A strip is cleared when it
   starts at the edge, is marked along at least 80% of that edge, and is up
   to 6 mm deep (less when several edges have bars, see step 3). These are the dark bars and shadows a scanner leaves at its
   edges.
6. Close small gaps in the marked areas and fill their insides, so a photo
   with a pale sky still counts as one solid region. Then remove shapes
   thinner than 0.1 inch (dust, hairs and stray lines). A photo that lies
   flat against a scan border has no marked edge on that side, so a pale
   part that runs out to the border stays open and is not filled. So after
   the thin shapes are removed, the program looks at each scan border in
   turn. Where a region meets that border at several places, it closes the
   border from the first to the last of them and fills again. Only the
   parts of a region that are still there after the thin shapes are
   removed count, so a hair or a trail of dust that runs to the border does
   not count as the region meeting it. The closing is dropped when it
   leaves a notch of glass next to the newly filled part, inside the
   outline's convex hull (the smallest shape without dents that holds it).
   That notch is what a gap between two prints looks like when a hair or a
   scrap of paper lies across it: the gap runs on past the hair. A pale
   part of one photo ends at the photo's own outer edge and leaves no
   notch. Glass that runs out to a scan border does not count as a notch,
   and for a region that meets both sides of a scan corner the hull takes
   in that corner. A pale corner of a photo that lies in a scan corner is
   then open to the border and is not taken for a notch.
   Two prints on the same border whose corners touch or overlap leave a
   V-shaped gap that opens onto the border. Their edges join along a seam
   that can be much longer than 0.1 inch, so the notch beyond it is not
   next to the gap. The closing is therefore also dropped when a notch at
   least 0.1 inch thick lies anywhere straight in from the newly filled
   part: in the same columns for the top and bottom borders, or the same
   rows for the left and right ones. The prints then keep the "not close
   to a rectangle" doubt.
   The regions are formed again in this way with the cells of step 7
   added. Next to a pale part of a photo those cells can reach 4 to 10 mm
   out onto the glass. Two more rules apply then. A notch counts for the
   rule above only where the regions of the pixel tests also leave one,
   because the cells can stick out past a photo and leave a notch between
   them. And the closing is dropped when cells that meet the same border
   lie outside the tilted rectangle around the pixel test region and the
   newly filled part, past the rim of cells next to any photo, and number
   at least 12. Without that rule the closed region would pass as a
   rectangle and the photo would take in that strip of glass.
7. Test the empty area. The empty glass looks the same everywhere, so it
   can be tested far more strictly than one pixel at a time. The program
   splits the working copy into cells of about 1 mm. For each cell it
   measures the mean brightness, the color cast (red minus green, blue
   minus green), and the texture (how much each pixel differs from its
   neighbors, at two scales). Starting from the background band of step 3,
   the empty area grows inward one ring of cells at a time, so a lid that
   is lighter on one side than the other is followed. Each cell is then
   compared with the empty cells around it. A cell that differs by more
   than the background itself varies is part of a photo, even when the
   difference is under one level of brightness. This finds a white print
   border or a pale sky that the pixel test of step 4 misses, when its
   brightness, color cast or paper grain differs from the lid.
8. Fit the smallest tilted rectangle around each region.
9. Drop regions smaller than 1.25 inches on the short side or 2 inches on the
   long side. These are dust, paper scraps, or notes. A photo booth strip
   1.6 inches wide and a print of 1.9 x 2.8 inches are kept, a square note of
   1.5 inches is dropped. Also drop a narrow band that runs across the whole
   scan, from one scan border to the opposite one, with a short side under a
   fifth of its long side. Such a band is a mark of the scanner.
10. Repeat the edge search at full resolution along each side of the
   rectangle, to get the exact edges and angle. The search covers 5 mm inside
   the side and 1.8 mm outside it. A second search looks up to 10 mm outside
   the side for a paper edge that the rectangle missed, such as the edge of a
   pale sky on a light lid. The tilt comes from the sides that agree with
   each other within 0.3 degrees. A side that disagrees is not used. The
   section "Where the paper edge is" says how the edge is picked at one side.
   When marked picture pixels reach a scan border along at least 70% of
   a side, the crop keeps the visible extent of the rough region.
   This keeps a line inside the picture from cutting off scanned paper.
   A tilted print that runs off the scan crosses the scan edge, so near
   one end of such a side its paper edge lies on the scan, with a wedge of
   lid between it and the scan edge. Closing the rough mask fills the thin
   end of that wedge, so the visible extent can hold up to about 1.5 mm
   of lid (the closing width of step 6 plus one working-copy pixel). Once
   the tilt is known, the paper edge is looked for there: a sharp line
   parallel to the side, from the rough side in to that width, along most
   of the stretch where such a line lies on the scan. Each depth is tried
   in turn, because the stretch is longer the deeper the line lies. The
   line counts only when the working-copy pixels outside it, beyond the
   width of a shadow, are mostly lid. A line in the picture of a print
   that runs straight off the scan has paper outside it and is not used.
   The few places measured on such a short stretch cannot tell a deckled
   edge from a straight one, so the side goes through the outermost place
   but one, with 0.15 mm of room, as a wavy side does.
11. Check each side against the empty-area model. Averaged along the whole
    side, a strip of the print differs from the lid even where single
    places along the side do not. A side that sits on a line inside the
    print (the end of a pale sky, or the inner edge of a white border) is
    moved out to where the strip stops differing from the lid. On a light
    lid a print also casts a shadow, which differs from the lid too. A side
    that the edge search measured is not moved when the strip just outside
    it is darker than the lid by 2 levels or more, and by 1.5 times as much
    as the band further out. A shadow is darkest at the paper and gets
    lighter going out. A pale band of the print has about the same
    brightness in both places.
12. Compare each rectangle with the print sizes. A rectangle that has the
    size of a print in one direction and is short in the other may have
    lost a part of the picture that looks like the background. The section
    "A photo that is short in one direction" says how that side is found
    and moved out.
13. Look for gaps between prints that lie close together, on every scan.
    Prints packed onto the glass leave gaps of about 1 mm, or none: too
    thin for the working copy, so the prints come out of the steps above
    as one region. The prints may also cover the scan edges, so that the
    band in step 3 shows a picture and not the lid. The search works on a
    copy at 150 dots per inch. The section "Gaps between prints that lie
    close together" says how the gaps are found and when a region is cut
    along them.
14. If the resulting crops still suggest joined prints or a cut across a
    picture, check whether the whole page has the outline of two packed
    stacks. The detector can use that outline to locate individual seams
    even when square corners leave no visible gap. [Recovering two packed stacks](#recovering-two-packed-stacks)

## Gaps between prints that lie close together

A gap is a straight line between two paper edges. It shows in one of two
ways.

- Lid: a strip of the lid color no wider than 10 mm. A pixel has the lid
  color when every channel is within 20 levels of it. Lid in a wider area
  is the open lid around the prints, or a pale part of a picture: a pixel
  counts only when less than half of the 20 mm square around it has the
  lid color.
- A seam, where two prints lie edge to edge: a line about 0.2 mm wide that
  is lighter (the paper edge) or darker (the shadow) than the pictures on
  both sides, measured 0.25 mm away across the line, at up to 300 dots per
  inch. A horizon or other change in brightness differs from one side only
  and is not a seam. How much a pixel must differ follows the scan: as much
  as the strongest 5% of its pixels do, between 8 and 20 levels, because a
  soft or small scan shows a seam more weakly. On a real scan at 300 dots
  per inch the seam reached 15 levels on 99% of its length, and rows inside
  the pictures on at most 9% of theirs.

Film grain, leaves and other fine detail give specks of both kinds. So a
lid or seam pixel only counts on a straight run of such pixels at least
2 mm long, across or down.

Step 3 supplies the lid color when the winning group of band lines has a
spread of at most five levels and includes a line from each of the four
scan edges. A smooth picture covering three edges can also give a spread
of zero. A band whose lines change slowly from one to the next is taken
for a lid under a weaker lamp only when every line keeps the hue of the
band color, within the lid group tolerance. A band made of pale sky along
three edges and gray lid along the fourth changes hue and is a picture.
When the edges disagree or vary too much, the detector compares
candidate colors using the total length of narrow interior strips of each
color. Candidates include the even background estimate, even groups along
individual edges, white (level 238), and the most frequent color of thin
bright lines. Those lines must be at least 20 levels lighter than pixels
1 or 2.5 mm away on both sides. A strip running along one scan border
could be a scanner bar and contributes no length. A strip crossing from
one border to a different border counts, even if the prints cover all
four corners. Only such a crossing strip can overturn an even band
estimate. A line contained in a single photo is insufficient evidence to
change the lid color for the whole scan. During recovery of a previously
joined region the same holds for the color of the thin bright lines when the band holds an even group of lines of its
own, such as the lid strip along one scan edge, and the bright color is
further from gray than two lid colors may differ (8 levels): only lines
that cross from one border to another count for it. On
`packed_touch_a.jpg` at 300 dots per inch, a striped picture gave ten
parallel pink lines 3 to 20 mm apart inside one print, 463 mm in all,
against 272 mm of lid lines, and the pink became the lid. A white or gray
bright color, such as a paper-white collage divider, is weighed as
before: limited to crossing lines, the divider of a 5x7 collage beside
other prints lost to the lid color, and then, 16 levels from the lid,
cut the collage in two.

When the gap evidence replaces the edge estimate, the detector measures
the lid color and its spread inside strips with two verified paper edges.
It follows the continuous lid across each strip and samples pixels more
than 1 mm from its boundary, beyond the paper-edge shadow. If every strip
is too narrow to provide such pixels, the visible lid along the gap lines
supplies the estimate. The same rule applies when the scan is rotated.

Prints that lie edge to edge and run off three scan edges can leave a
strip of bare lid, often about 2 mm wide, along the fourth. With no gap
between the prints, the gap lines are the seams, darker than the lid by
40 levels or so, and the lid strip would count as paper: the box of the
print next to it ran out to the scan edge. So the band is also searched
for such a strip, edge by edge: lines of pixels along the edge, from 1 mm
deep inward, that are light, close to gray and even along the whole edge
(a spread of at most 5 levels around the line smoothed over 5 mm, so a
lid that gets darker toward one side still counts), in one color. The
strip must end within 10 mm, the widest lid strip the gap search takes
for a gap, where the paper begins: a pale sky that runs off the scan goes
on further in. A strip counts when it has the hue of the gap color
(within 8 levels) and is not darker than it by more than 8 levels: the
gaps are the same lid, or the lid in shade, which keeps its hue. Of
strips with different hues, the one closest to the gaps is the lid. When
no gap has an unshadowed middle, the strip gives the lid color of the
second look and is its band. The gap lines then show the lid in shade:
within 5 mm of a line, a pixel that the gap color does not mark (with the
brightness changes on the lines as their noise) stays lid, so
a cut along a seam does not count as a cut through a picture.

A lid can get darker toward one side, by up to 18 levels in the tests.
When the band shows the lid, that change is taken out of the copy first.
When the band shows a picture, it is not, and the gaps on the darker side
then lose the lid color: the gap lines stop short of the scan edge. So,
once a lid color has been picked from the gap lines, a plane is fitted
through bare lid only. Bare lid is the lid strip along a scan edge (see
above), more than 1 mm from the paper, and the middle of each gap line
that is an even strip of lid between two paper edges, more than 1 mm from
either edge. The lid next to a paper edge lies in its shadow, and the
narrow end of a wedge between two tilted prints holds shadow only. A
light stripe in a picture is not bounded by two straight edges, or it is
too narrow to have such a middle. The plane tilts only in a direction in
which the bare lid spans at least 1.6 inches (80% of the smallest print
side). Beyond the bare lid it keeps the level of the nearest bare lid, so
it does not guess a tilt where nothing was measured. It is used when it
changes the lid level by more than two lid colors may differ (8 levels),
the color is close to gray (within 8 levels of gray of its own
brightness), and the plane keeps that hue at all four scan corners. When
the bare lid includes the middle of gaps, the change is measured from the
lightest to the darkest bare lid. When it is only the strip along one
scan edge, the plane carries the change along that edge across the whole
scan, and the change is measured from the middle level of the strip to
its lightest or darkest end. A lid that the tests call even varies by up
to about 9 levels along one scan edge, and the plane of such a strip
moved the lid inside the scan the wrong way and lost paper. When no bare
lid shows at all (no lid strip, and no gap is even, often because the
lid leaves the gap color on its darker side), the plane is fitted on the
lid pixels of the gap lines, and it keeps the tilt it has there. It is
then used when it moves the lid level somewhere by more than 8 levels
and is nowhere lighter than the gap color by more than 4 levels: a weaker
lamp only darkens the lid, and a plane through the pictures beside a
narrow gap tends to rise above it.
A scanner sets its white on a white strip, so a white lid comes out close
to gray, and a weaker lamp scales its color. A plane through a pale sky
beside a gap, or through a brown picture, changes hue or is not gray. The
same plane is added to the lid level of the second look.

The gap lines. A rough search reads every row and every column of the
masks at half size, with tilts up to 4 degrees in steps of 0.25, and keeps
the long runs of marks. The same is done around the tilt of each region
that the steps above found, for prints that lie at an angle. Each place is
then looked at again at full size, with tilts up to 0.2 degrees more and
lines up to 8 pixels to each side. A gap line is at least 1.6 inches long
(80% of the 2 inches that a print is wide at least), at least 90% of it is
lid or seam, and it has no break longer than 5 mm. A line that is mostly
seam must stand alone: the lines 1.5 mm to each side of it hold, on
average, at most 40% of seam pixels. In grass or leaves every line is full
of them. A gap line is followed on past its ends while the gap goes on,
moving sideways by up to 3 mm in all, because a paper edge bows a little
and a gap bends where the next print lies at another tilt. What is
followed must meet the same two rules.

A softened seam can leave a measurable fragment of the line where two
prints meet, and a small opening between rounded print corners at each end
of it. The detector looks for two opposing openings onto exposed scanner
lid in a strip along the fragment. The strip reaches 4 mm to each side:
the fragment can lie as far from the seam as the gap search lets a line
drift (3 mm), and the paper edges at a tip that far off are seen against
the lid beyond their shadow (1 mm). On the seam sets a fragment lay up to
2.7 mm from the seam, on a dark line in a picture beside it.

An opening is found from its shape, with no length of its own. Its tip is
where the lid between two paper corners closes: on the side toward the
seam no lid touches it. From there both paper edges must move away from
the tip row by two pixels or more (one more than the pixel to which an
edge is found) before the lid reaches the edge of the strip on that side,
and within as many columns as the strip is high on each side, since a
rounded corner that fits into the strip has opened fully that far from
where it touches the seam. Toward the seam the two papers touch, so as
far as the lid was followed outward, no lid may lie beside the tip row on
the other side. A straight stripe, one slanting edge, or a line of lid
color that meets the open lid along a straight paper edge does not move
both edges. Specks of lid color in a lid that gets darker toward one side
fail the last rule. On the real scan `packed_five_seam.jpg` one
opening is lopsided: one edge moves away by 3 to 4 pixels within 18
columns before the next column of prints closes it, the other by more
than 15. A test of the lid at fixed distances (for example at most 1 mm
wide at the tip and open 1.5 mm beyond it) loses this opening when those
lengths are halved or doubled. A circle fitted to each edge does not work
either: the edges of this opening are no arcs that touch the seam.

The two tips predict a straight line. Where the fragment ends, or where it
lies within the strip, tells nothing: on the synthetic seam sets a fragment
stopped 6 to 90 mm short of a tip where the seam was faint, on the real
scan it ran on 7 mm past a tip, and beside a dark line in a picture it
followed that line. So the line through the tips only has to stay inside
the strip along the fragment. The line between the tips is then checked
on its own. Its window reaches as far to each side as the tips are
uncertain: half the width of the lid at the wider tip, plus the distance
(0.4 mm) at which the ridge measure compares a row with its neighbors,
because a color step has its full contrast that far from it. On the seam
sets this is 0.5 to 0.7 mm. In each column of the window, a narrow ridge
or a color change must rise above 8 levels and 1.5 times the median of the
same measure in the pictures beside the seam: the rows of the strip that
lie beyond the window, the ridge measure and the 1 mm shadow of a paper
edge. A column where the window holds lid counts too, because there the
prints are apart as well; this matters where the corners of four prints
meet around a small patch of lid that is not connected to the open lid.
The parallel lines of the strip beyond that shadow, each as wide as the
window, measure how often the same pictures show a ridge by chance. The
seam is split into stretches twice as long as the longest break of a gap
line (2 x 5 mm). In each stretch the seam must show in more columns than
the median parallel line, and in more than half of the columns where that
line shows nothing. Then no stretch much longer than 5 mm lacks the seam.
The fit stays within 0.35 mm of each tip. When the endpoints also span a
side of a split region, the final crop uses the fitted edge, including when
the outer edges of the print run off the glass. Two photos whose facing
sides both follow such a seam are two sheets: the openings at its ends are
where the rounded corners of two papers meet. The check of cuts through a
photo of the first look (`_judge_cuts`) and the step that joins parts of
one sheet both leave them apart, even when together they have the size
of a print and their boxes meet with no strip between them.

Three values here are set by hand and have not been checked by halving
and doubling them: the two pixels an edge must move, the half of the
columns above chance, and the stretch of twice `GAP_BREAK_MM`. Halving and
doubling showed that little changes with the 8-level floor for a ridge,
the 0.35 mm limit at the tips (it moves boxes by up to 1 mm) or the 4 mm
allowance in `_seam_side`. The reach of the strip comes from
`GAP_FOLLOW_DRIFT_MM` and `SHADOW_MAX_MM`, so a change to either one also
changes the seam fit: with a reach of 3 mm, 6 seam scans were lost.

Cuts carried on where prints touch. Two columns of prints are often
parted by one straight cut, and along part of it the papers touch, or
leave a strip of lid about 1 mm wide that lies in the shade of both
paper edges. On `packed_touch_a.jpg` and `packed_touch_b.jpg` such a
strip is 21 to 27 levels darker than the lid, so it is not lid, and it
is too wide for the seam test, which compares pixels 0.25 mm away. The
gap line then stops where that stretch begins, and two prints stay one
photo. If one region may contain multiple prints and at least two other
regions have no indication of a join, the detector tries the separation
again. In this pass each end of a gap line at least 1.6 inches long is
followed on straight ahead (`_continued_cuts`, `_walk_on`).

A walk starts only from a line that starts at a gap: its other end lies
within 4 mm (the 3 mm a gap may drift and the 1 mm of an edge and its
shadow) of the scan border, of open lid that reaches the scan border, or
of another gap line at 30 degrees or more to it (`_anchored`). A pale
stripe in one picture ends inside the picture at both ends, and so do
the stripes beside it. A walk does not start from a line that runs past
a gap or seam that crosses it, or from a tip that lies in such a gap:
past that gap lies another print, and the line may have run on into its
picture along a horizon or a pale edge that lines up with the gap. A
line crosses when lines reach at least 5 mm to both sides of it at one
place; the test uses the angle of each line, so a slanted gap counts too
(`_crossings`).

The walk passes over openings onto the lid no longer than a gap is wide
(10 mm), where rounded corners meet, and over gap lines that end on it
from one side, as the gaps between the prints of one column do. It ends
at the scan edge, at a longer opening (the open lid around the prints),
at a gap of lid that crosses its way, or at a gap line on the same
straight line, within the 3 mm a gap may drift. The open lid is looked
for within those 3 mm on each side: the line is measured on its own
length only, and a slight error of its angle grows on the way. Without
that, a turned or mirrored copy of `packed_touch_b.jpg` walked on 1.7 mm
inside one print, past the corner of the print beside it. The stretch
becomes a gap line when all of these hold:

- A paper edge shows along at least 75% of it: there the line is narrow
  lid (open lid, or a large pale area of a picture, shows no edge), or
  the strongest change in color across the line, between pixels 0.5 mm
  to each side and within 3 mm of the line, is at least 8 levels (the
  smallest seam step) and lies on one straight line, within the 1 mm of
  a paper edge and its shadow. That edge starts within 2 mm of the end
  of the gap line and runs at most 3 degrees off it: the angle of a gap
  line is measured on its own length only and may be off by a degree or
  two, but the side of a pale block in a picture lies at any angle.
  Where a picture runs on across the line, the strongest change lies
  anywhere. A sharp edge gives the same change at every offset within
  0.5 mm of it, so the edge is placed in the middle of those offsets,
  the same from either side.
- Its far end is held: by a gap line on the same straight line, by a gap
  of lid that crosses it, or by a corner of the outline. At a corner the
  lid shows past the end on one side of the line, and on the other side
  the paper goes on with no lid across it from 2 mm before the end to
  2 mm past it, 2.5 and 5 mm from the line: one print ends there and the
  print beside it goes on.
- Prints on both sides of the cut end on it, at places more than 4 mm
  apart (`_staggered`). Where two columns of prints touch, each column
  shows where its own prints end: a gap line between two of its prints
  ends on the cut from that side, within 4 mm of it, anywhere from just
  past the start of the line walked from to 4 mm past the far end; or
  the outline turns where one print ends at the open lid, at the far
  end or at the start of the line walked from (a wedge of lid between
  two prints that opens beside a corner). Two columns end their prints
  at different places unless their gaps line up. A line in one picture
  that lies on the straight line of the gaps beside it (a collage
  divider, a pale or gray line, a horizon, two pictures that meet) shows
  the edges of its own print: gaps that end on it from one side only,
  or a gap that crosses it, where the print's side edge runs across. So
  a gap that crosses the far end counts for neither side.
- Where the line walked from, or the line that holds the far end, is
  mostly seam, a gap line ends on the stretch itself. A dark line in one
  picture can be found as a seam in pieces, and the stretch between the
  pieces shows the same line.

A stretch ends where the paper edge was measured at its far end, not at
the end of the line that holds it: that line's own end lies off where
its measured angle is off, and `_Gaps.draw` draws it on to meet the
stretch. A stretch no longer than 10 mm is left out, as `_Gaps.draw`
tries every gap line that far past its ends anyway. A stretch that is
mostly narrow lid counts as lid like any gap line. At the scan edge
nothing holds a stretch, so a cut along prints that run off the scan is
only carried on between two gap lines or to a crossing gap. The stretches between two gap lines are found first, so that a
later walk sees them as part of the gap it crosses. Within one round
every walk sees the same lines, so the result does not hang on the order
in which the lines were found, which changes when a scan is turned or
mirrored. A stretch that lies along other gap lines for more than 30% of
its length is dropped (`_runs_along`): within 2 mm of them, or within
the 3 mm a gap may drift of a line along it that is not on its own
straight line. The two edges of one widening strip of lid are found as
two lines a few mm apart, and a stretch on the line of the one, beside
the other, would cut a sliver off a print. A carried line is drawn on as
a cut only at its far end: it starts on the gap line it continues.

The detector compares the completed partition with the original one
(`_recovered_prints`). The new partition must separate more boxes, and
each original region with no indication of a join must still have a
matching rectangle. Matching rectangles agree on all four corners within
half a gap width and keep the original crop. Each original joined region
that disappears must contain at least two new parts, and its contents
must reach all four of its previous sides. At least two distinct
matching rectangles free of join doubts provide measured print dimensions
independent of the proposed cut. Each new box must lie with its center
inside a previously doubtful region and agree in both dimensions with
a reference within half a gap width. A doubt about whether two new pieces
belong to one sheet vetoes the retry. When the doubt comes solely from a
pair with a preserved neighbouring print, the detector keeps both crops
and carries the doubt onto both of them. A doubt with an unrecorded
source vetoes the retry. If the second pass also finds a cut crossing a
retained picture, that crop keeps the warning. For a box cut off by the scan
border the comparison uses its visible width and height in the scan's
orientation. Fully visible prints can be compared after a quarter turn.

The detector checks the actual crop footprints at the resolution of the
gap search. It rejects substantial overlap between crops and gaps in their
coverage where a patch of paper deeper than the width of an edge shadow
would be lost. Lid inside the old bounding rectangle can be left outside
the crops. For every proposed piece, a face shared with another new piece
must show a narrow strip of shaded lid along at least half of that face.
The strip must retain the lid hue, be darker than the usual lid tolerance
but within twice that tolerance, and be lighter than paper on both sides.
At least one continuous run must exceed the longest break the ordinary
gap search already bridges. On each carried gap segment, at least 75% of
the positions missing ordinary narrow lid must show the shaded ridge.
A continuous run of this shaded, missing lid must exceed 5 mm. A ridge
elsewhere on the side, or beside ordinary lid that already spans the
segment, cannot account for the break. A verified extension can itself
establish a shaded common side when the two spans overlap by at least
75% of each length and their centerlines lie within a paper shadow's
width. This checks the position and the length of the shared edge. The
detector keeps a flagged join when the only evidence for a continuation is
picture contrast.

At or below the 150 dpi gap-search resolution, the edge of a touching pair
can occupy a single pixel. For a light scan containing several rectangles,
`_low_resolution_pairs` examines an oversized crop whose existing cut crosses
a picture. It proposes a line near the middle only when the brightness changes
in every section along the line and there is a ridge in at least half. The
candidate paper edges must follow that proposal. An opening between the two
sheets or a measured displacement or change in slope along their outside
edges must corroborate it. Each outside edge needs a straight-line fit
supported by half of its sampled pixels and a consistent displacement across
several brightness levels. The output keeps the previous crop unless the new pieces cover its
four extents and its visible paper.

A nested set of doubtful boxes may require a shaded gap before the remaining
pair can be measured. Each carried gap must first pass the ordinary shaded-lid
checks. The final replacements must have unique original regions and matching
reference crops. Each new print must connect to a retained crop through a
measured paper opening, shaded dividing strip, or change in the exterior
paper edge. A persistent line inside one photograph alone cannot establish
that connection. The full visible-paper test runs again on the returned boxes.

During this retry, four straight measured sides may form a slightly
skewed quadrilateral. When opposite sides agree within the normal tilt
tolerance but the two pairs disagree, the detector intersects the four
measured paper edges and uses the smallest rotated rectangle enclosing
all four resulting corners. A wavy edge, a seam selected in place of an
edge, or a separate measured edge farther out than the width of a shadow
prevents this fit. For the lower-right print on `packed_touch_a.jpg` it
keeps both lower paper corners and excludes excess lid.

Cutting. The gap lines and the lid within 5 mm of them are taken out of
the regions for a moment. What is left of a region falls into pieces. Only
pieces big enough to be a print count: at least 1.6 inches both ways.
Every other pixel of the region goes to the nearest such piece of the same
region, a smaller piece as a whole, and the region is cut where two pieces
meet. So a line that does not part two prints changes nothing: a line
inside a picture, a line along the outer edge of a print, or the end of a
line that runs on into the next print. Cuts that form a closed shape
inside a region, without reaching its outline, are dropped: that is
something in a picture, such as a window frame. Prints that lie close
together often touch at a corner, where the gap closes. So a gap line is
tried as a cut for 10 mm past each end, when it meets the outline of its
region or another gap line there. It is not drawn on into a picture.
A smaller piece of at least 25 square mm that went to a big piece also
counts as a region dropped as too small when the program checks whether a
photo lost a dropped part or a print was cut into pieces (a doubt in both
cases), because it may be a part of a print that the cut did not part.

Filling a region can also cover a patch of exposed lid surrounded by
prints. The gap search can reopen that patch if it contains a roughly
10 mm square of lid, lies entirely inside the filled region and away from
the scan boundary, and gap or seam endpoints approach it from at least
three directions. This gives cuts an inner boundary to reach. A first-pass
box around such a patch is marked as possibly joined. An isolated pale
patch in a picture supplies too little evidence to reopen it.

A region that the steps above took for one photo, with no doubt that it
is several, is only cut along an even strip of lid: on at least 70% of
the line the lid is closed in on both sides. Each edge position and the
strip width must follow a straight fit within 0.25 mm in median deviation.
The two edge slopes may differ when the gap is a wedge. The median color
deviation must also stay within 3 levels. A proposed line can drift off a
gap only a few pixels wide. If at least 70% of its cross-sections contain
a single narrow strip, a line fitted through the strip midpoints gets
the same straightness and color checks. A bright streak in
a picture, such as sunlight on water, has ragged sides. Seams are not used
in such a region: a washing line across a photo looks the same as a seam.

After a cut, the lid of the gap is taken out of the regions, so each
print's region ends at its own paper edge. The middle of each gap is kept
out of the edge search like a cleared strip, so the edge search of one
print does not take the next print's edge. A seam is left open, because it
is the edge of both prints.

Two looks. The scan is looked at once as in steps 3 to 12, and a second
time with the regions cut along the gaps. When the gaps show another lid
color than the band, the second look uses that color as the background.
The look whose photos are less doubted is kept. A photo counts 1 when
nothing says it may be several photos or a part of one, -1 when a doubt
says it may be several photos joined or is not a rectangle, and 0 when its
only such doubt is that a cut ran over a picture or along a seam. The
higher mean wins, and with the same mean the look with more photos. When
the first look took a picture for the lid, the second look is kept unless
it is the worse one and still holds a region that may be several photos.

When one output box still contains a tapering strip of lid, both paper
edges can be measured independently along the visible strip. The detector
projects their midpoint toward the narrow end until it meets a region
outline or another gap. The extra reach is as long as the two edges take
to converge by 2 mm of sideways overlap past the tip, plus one fit
tolerance. A strip counts as tapering when its taper is larger than three
standard errors of the fitted edges at the two ends (from the scatter of
the edge pixels around each line), and at least two pixels of the mask.

A wedge can be too short to be a gap line. Its length is its width at the
open end over the convergence of the edges: at a tilt of 1 degree, a wedge
0.7 mm wide is about 40 mm long, and the 1.6 inch gap-line minimum misses
it. So, on a light lid, a box that holds no measured wedge is also searched
for narrow strips of lid: runs of lid closed at both ends, no wider than
10 mm, on at least 18 mm of rows or columns (`_short_strips`). Each is
measured as a wedge in the same way, and the same checks below apply. This
idea comes from Codex's gap-grid prototype (`tools/gap_grid_prototype.py`),
whose strip fit found these wedges; the rest of the prototype (labeling the
cells between all lid strips and seams) did not become part of the
detector. Each proposed rectangle must then have a facing
side at the measured position and tilt of its own paper edge. This lets two
slightly overlapping corners split while a tapered stripe printed inside one
picture can be rejected. The ordinary contact warning still applies.

One sheet can also hold a picture of two prints, with its own paper edge
around them. Two prints that touch at a corner leave only wedges of bare
lid inside their joint box. So the split is refused when, along half of
one side of the box, the strip 1 to 1.5 mm inside the side differs from the
strip outside it and lies off both parts by more than a shadow width. The
difference must be as large as a pixel must differ from the lid to be
marked, with the lid spread scaled down for the averaged pixels.

This step runs after the two looks and before parts of one sheet are
joined. The pairs it cut are two sheets and are not joined again.

Run `uv run python tools/check_packed.py fake --set contact` for the
corner-contact set. It varies print width, tilt, overlap, row or column
placement, and presence of DPI metadata; `--full` adds 300 dpi and a lid
of 246. Both crops are within 1 mm on all 72 scans of the quick run. Of
the 288 scans of `--full`, 284 are right and none is wrong with no doubt.
The 4 wrong scans have a 1 degree tilt, 1.5 mm of overlap, 300 dpi and no
known resolution; they come back joined, with a doubt. Every right scan
carries the doubt that the cut crosses a picture, because the corners
overlap.

This follows the recursive X-Y cut that splits pages of text into blocks
along white space, with a tilt for each line, lines that may end at
another line, and seams as well as white space.

### Prints that must not be joined

Two photos side by side are parts of one sheet only when the strip
between them ends where the photos end. When one photo runs on past the
other, their joint outline holds a corner beside the shorter one. One
sheet covers that corner with paper; two sheets leave bare lid there. So
the corner is read in cells 2 mm wide, kept 2 mm (a shadow width plus 1
mm) off every paper edge, and compared with the lid just outside the
outline, color by color. When every cell matches that lid, the two photos
are two sheets and are not joined, whatever their sizes say. The cells
match by the larger of the usual gap tolerance, the measured lid noise
scaled down for a median over a cell, and twice what the lid outside
differs from cell to cell. On a lid as light as the scanner can read, a
blown-out part of a picture looks the same, and the corner is not read.

After the photos are final, each photo on a light lid gets three more
checks. Each adds the doubt that the photo may be two prints that lie
against each other; none moves a box.

- A corner of bare lid. At each corner a square is read from 2 mm to 6 mm
  in from both sides, further in than the rounding of a print corner, and
  further still past a white border. When every cell matches the lid
  outside both sides next to it, the box may not be one rectangle of
  paper. Two things show it is one print after all: a faint line (the
  paper edge or its shadow) along either side next to the square, or no
  paper anywhere else along one of the two sides at the same depth (a
  picture with the color of the lid all along that side). Corners on the
  scan border or next to another photo are not read.
- A seam where equal prints would meet. People scan stacks of one size.
  When the photo has the outline of two or three equal prints in a row,
  or of a block of four (each part a listed print size, both sides within
  2 mm; without the resolution, the ratio of a 4x6 or 5x7 print), the line
  where they would meet is looked for within 2 mm of its place. The photo
  is cut into six stretches along that line, and each stretch is averaged
  along it, which takes out the grain of the pictures. In each stretch a
  row counts when its color lies off the straight path between the colors
  0.4 mm to either side (a thin line of its own color, such as a paper
  edge), or when those two colors differ (one picture ends, the other
  begins; half the difference counts). Either must be at least 18 levels
  and 6 times its median over the rows looked at, and the seam must count
  in every stretch at the same row, give or take a pixel. Such rows can
  also be the two sides of a pale stripe in one picture, such as a pole or
  a collage divider. So the rows that count, up to 5 mm to either side,
  are taken as a strip, and the paper edges and pictures on either side
  are read as for a gap (one sheet, or one picture across the strip, is no
  seam). One picture must run on across the strip along nine tenths of
  its length, not only along half of it: two pictures of the same kind,
  such as two meadows under a blue sky, match along most of the seam and
  differ only where a horizon sits at another height or a house stands on
  one side. A picture that changes sharply along a straight line at that
  very place, such as a level horizon with nothing standing on it, gets
  the doubt too. Two pictures that match along almost the whole seam (two
  even skies) are not told from one print.
- Two white borders side by side. When all four sides show a white border
  of the same width, within 2 mm, and a plain band twice that width runs
  across the photo where equal prints would meet, the photo may be two
  prints with white borders edge to edge. A print with a white divider of
  that width in its picture gets the doubt too.

Some joins are only marked as doubtful:

- When the second look splits a box into parts, a part belongs to the box
  when its middle lies inside and more than half of its area lies inside.
  A large part whose middle happens to fall inside one print's box is not
  taken for a piece of it.
- A box that has the border doubt only (it touches the scan border) is
  still checked for a seam across it.
- In that seam check, one picture running across the line clears it only
  when the rows between the two parts are one even band (at least half of
  them within 8 levels along the whole line), such as a divider or a
  stripe, and the 1 mm beside the band is picture on at least one side.
  Two prints of one scene look alike along the seam, but a dark line in
  one of them beside the seam puts picture into those rows. Plain paper on
  both sides, such as two white borders, matches anything and clears
  nothing.
- When the gaps do not split a box, but an even gap line that is mostly lid
  crosses at least 90% of it, leaves at least 1.25 inches on both sides,
  and parts a print of a known size off the box (within 2 mm, plus half
  of the widest gap, 5 mm), the box gets the doubt that it may hold two
  prints. A stripe of lid color in one picture can lie anywhere.
- When two photos were separated along a straight line and may be one
  photo, and that line carried on runs across another photo next to them
  in its way (within 10 mm of them), parting it into two parts of at
  least 2 inches, that photo gets the doubt that it may be two photos
  (`_cut_runs_on`), unless it has a doubt of its own. Only one of the two
  can be right: either the cut lies along a line in one picture, or the
  prints along the line touch on the other side too. Two touching prints
  above one wide print with a divider of lid color in line with the
  place where they touch came back as one unflagged photo above two
  halves of the wide print.

Two parts of a cut count as lying edge to edge, with no lid between them,
when their facing sides are closer than the cut is wide less one scan
pixel (`_touching_px`). The cut through the working copy is two
working-copy pixels wide, and a side that no paper edge moved stays on the
cut. So two such parts lie two or three working-copy pixels apart (0.51 or
0.76 mm at 150 dpi) whatever lies under the cut, and which of the two
depends only on how the scan falls onto the working copy. A limit in
millimetres between those two widths gives different answers at 150, 300
and 600 dpi; a limit in pixels below the cut does not.

A light line that ends at a gap counts against two sheets only when it lies
inside the strip. A white fence slat that reaches the paper edge of a print
runs on past the strip into the picture, and it no longer joins two prints
that lie 6 mm apart.

### Recovering two packed stacks

The built-in layout is part of ordinary detection. For one to five crops
on light glass, the detector checks the union of the measured outlines
against the scan area and, where the margins contain exposed glass,
against the occupied group. A candidate frame requires at least 86%
coverage. An existing five-crop result is reconsidered when a cut crosses
a picture. Group coordinates are translated back to the full scan before
testing border contact, comparing old and new crops, or exporting pixels.
The dimensions below refer to the frame under examination.

**Overall form.** The detector tries rotated and mirrored views so the
taller stack can be measured on the left. It checks for a page at least
320 pixels on its shorter side with a physical long-to-short ratio between
1.08 and 1.5. It looks for two stacks with measurable top and bottom edges
and a flat, light patch of exposed lid below the shorter stack. The taller
stack must end past 95% of the page height. The shorter stack must end past
81% and more than 2% of the page height above the taller one. Two stacks
ending flush therefore fail this check.

| Evidence | How it determines the crop |
| --- | --- |
| Straight picture boundaries | For three landscapes beside two portraits, search within 6% of the page height around the thirds of the taller stack and the midpoint of the shorter one. Score straight lines by the colour change relative to nearby texture. A line must stand out from parallel lines in at least three of four sections. Fit the column divider between row junctions so a small sideways shift or a narrow gutter can give each print its own edge. Check crop corners at two resolutions and compare the five print sizes. |
| Rounded paper corners | Follow each column wall and measure how far the exposed lid reaches into it. Two rounded corners leave an opening that widens and then narrows. Pair openings on opposite walls to locate a seam independently of the row spacing or picture content. Two resolutions must agree on the grouping and place the corners within 0.4% of the corresponding page dimension. A measured gutter allows one ambiguous column to stay whole while the other is split. |
| Similar print sizes and physical edges | Estimate column widths from stack heights and locate the divider against the exposed lid. Look for actual row boundaries near the predicted positions. Each proposed panel must have a long-to-short ratio between 1.15 and 1.8, and the largest corresponding side may be at most 25% longer than the smallest. A matching sideways shift of both walls or rounded-tip evidence on both walls supports a cut. An unsupported boundary can stay inside a crop. Four rounded outer corners and continuous paper through the disputed line can overturn a split based on a picture change. |

**When to infer five prints.** If those measurements produce no candidate,
the detector can try the common five-print arrangement on a scan with one
to four crops. A single doubtful page-sized crop qualifies. With multiple
crops, at least one must carry a crossing-cut or unmeasured-edge warning.
The detector repeats the size-guided fit and requires the measured row
positions at two resolutions to agree within 0.9% of page height. It
rejects a broad pocket of bare glass at the divider. With multiple
original crops, the replacement must repair a clipped or divided panel.
If every proposed panel already lies at least 92% inside some original
crop, the detector keeps the existing grouping. This is how a plausible
four-sheet result can survive a strong picture boundary at the predicted seam.

**How competing crops are resolved.** When the straight-line fit and a
complete rounded-corner fit agree within 1.2% of each page dimension, the
detector keeps the straight-line measurements. A complete, conflicting
rounded-corner fit takes precedence. Revising an existing five-crop result
requires evidence of continuous paper through a disputed split, or a warned
crop that overlaps each of two proposed prints by more than 15% of its own
area. Proposed crops must account for visible
paper across the page and meet the minimum physical size when DPI is known.
The detector preserves reliable individual crops. For doubtful regions the
replacement must cover at least 85%
of each old region, and the old regions together must cover at least 96% of
each replacement. A crop with an unmeasured pale end can first be extended
when three sides agree with a unique measured panel. Recovered boxes carry
a review warning. Inferring five prints also adds a scan-level warning
because a single sheet can contain a straight boundary between two pictures.
[Layout measurements](src/photosplit/layout.py) · [Crop selection and reconciliation](src/photosplit/detect.py)

The automatic fallback passed all eight numbered originals, all 12 pilot
cases and all 12 additional layout variants. It raised the stress result
from 18/24 to 20/24. Two square-corner cases still split one sheet carrying
two pictures, and two still join two separate sheets. The experimental
linear endpoint filter, compact CNN, fine-tuned ResNet-50 and Segment
Anything trials are documented separately. The automatic detector uses
the image measurements above. [Regression cases and reproduction commands](SCAN_TEST_SAMPLES.md#trying-the-common-layout-after-a-doubtful-crop) · [Model trials](out/seam-model-trial/report.md) · [Remaining errors outlined in red](out/automatic-layout-fallback/remaining-errors.jpg)

### Reusing a reviewed batch layout

The output folder holds one optional reviewed layout. Its slots store center,
width, height and tilt relative to the occupied group. The record also keeps
the group span in pixels, pixel aspect ratio and effective DPI when known. Confirmation writes the file atomically. Per-scan correction
files take precedence for the same source bytes. A different page always
gets independent detection first.

Registration tries the group envelope and compatible individual prints as
translation, scale and rotation references. It scores distinct matches by
center, size and angle. When both DPIs are known, it also checks the implied
physical scale against the reference. With fewer than two anchors the transformed envelope
must agree with the observed extent. Unmatched source prints keep their
measured outlines. An unmatched slot triggers a local search on original
pixels. A window edge cannot qualify as a newly measured paper edge.

When a crop spans several slots, separate crops must cover the original
extent and have supporting measurements. Otherwise the intact crop carries
a doubt. A reviewed tall sheet can also reunite two adjoining panels when
their common seam was inferred, the fitted edges coincide, and the paper
measurements allow one sheet. Empty positions, changes of layout and extra
prints never impose a fixed output count.

### Plan for the remaining home-scanner review work

1. Compare independent and layout-assisted detection on held-out scanner
   sessions. Keep transforms of a donor together. Record exact page counts,
   worst missing paper and excess glass in millimeters, intact sheets split,
   joins, and correct pages flagged for review. Time actual corrections.
2. Retain both interpretations of disputed seams in the editor. Add
   magnified endpoints and per-seam split/keep decisions. Store the evidence
   and review decision separately so a later nudge preserves source evidence.
3. Extend physical-coordinate fitting to tilted prints with unequal
   horizontal and vertical DPI. Add page-qualified output, DPI and profile
   handling for every TIFF page. The current incomplete-page report provides
   a regression case for that work.

The padding regression extends the four- and five-sheet pilot scans to
11.7 inches at 400 dpi. All 12 donor/count/gap combinations meet the
one-to-one 1.5 mm paper tolerance. Procedural tests also cover a padded
rectangular collage, changed placement, empty positions and extra prints.
A separate 400/600 dpi check with two, three and four spaced prints, seeds
43 and 47 and color-photo donors passed all 12 pages at 1 mm with no doubts.
On the two 600 dpi touching-pair controls, a matching reviewed layout
flagged the joined crop in both cases. Independent detection accepted
both joins and the separate white-border control still lost visible paper.
[Home scanner review](HOME_SCANNER_REVIEW.md) · [Batch tests](tests/test_batch_layout.py) · [Pilot tests](tests/test_packed_pilot.py)

### The two real scans behind the original gap search

Both are 2539 pixels wide and about 3150 high, scanned at about 300 dots
per inch (the files say 120, which the program does not use). Each holds
five 3.5x5 prints on a white lid: three lying sideways down the left, two
upright down the right. The prints run off the top, left and right edges
of the scan. Lid shows only in the gaps and in a strip about 2 mm deep
along the bottom.

- First scan. The lid in the gaps is RGB 233, 231, 229. The gaps are 4 to
  68 pixels wide (0.3 to 6 mm) and close up near the left scan edge, where
  the prints touch for 3 to 10 mm. Each print has its own tilt, up to 2
  degrees, so the gap between the two columns bends. The band of step 3
  gives dark brown, and steps 3 to 12 find one region.
- Second scan. The lid in the gaps is 231, 228, 226. The top two prints on
  the left lie edge to edge: no lid between them except at their rounded
  corners, only a seam. The seam is 183 to 212 levels bright, darker than
  the lid, and bows by about 0.6 mm over its length. One print has a
  white border, so the strip between the two right prints is border, gap
  and border together.

What each scan needs from the search: the lid color from somewhere other
than the band, gaps thinner than a working-copy pixel, a cut that carries
on where a gap closes at the scan edge, one line for each gap with its own
tilt, a seam, and a line that follows a bowed paper edge.

Both scans give 5 photos, with and without `--dpi 300`. Every photo is
doubtful because it touches the scan border. In the second scan the two
prints at the seam also carry the doubt that the cut ran along a seam.

### How well it holds

These numbers come from `tools/check_packed.py` and
`tools/check_gap_grid.py`, run on 2026-12-03. The full fake set ran on an
ARM host, the rest on an x86 host.

Real scans. Each of the two packed scans is changed in 21 ways (turned,
mirrored, cropped, scaled, tinted, gray, compressed, noisy, blurred, with
added lid) and run with known and unknown resolution. All 84 copies give
five photos. 8 of the 16 turned or mirrored copies repeat every box of the
original within 1 mm; the largest difference is 2.0 mm, on the scan with
the seam. The other six real scans keep their expected counts. No real
scan had hand-marked corners in that run. The later two-stack evaluation
compares detected crops with marked sheet outlines.

Fake scans. `--full` has 27,216 scans on a light lid. 24,363 are right,
and 5,585 of those carry a doubt. 183 are wrong with no doubt: 53 lose part
of a print, 63 join prints and 67 are too large. Of the 2,304 seam scans
(prints edge to edge with rounded corners, and single prints with a line
where a seam would be), 20 are wrong with no doubt: 19 joined pairs and
one box that is too large. Most of those joins have a straight line in one
picture 1 to 2.5 mm from the seam, a pale sky or real photos along the
seam, or a seam much fainter than the real one.

The classic sweep has eleven layouts, five nominal gaps (0, 0.5, 1, 2 and
4 mm), three tilt settings (0, 1 and 2.5 degrees), two margins, and known
or unknown resolution: 660 scans per lid. The generator adds clearance for
each tilt, so real gaps in tilted layouts can be wider than the nominal
gap. A case is right when every print matches one crop and their visible
outlines are at most 1 mm apart, also at the scan border.

| Lid | Right | Wrong with a doubt | Wrong without a doubt |
|---|---:|---:|---:|
| White (level 236) | 657 | 3 | 0 |
| Gray (level 205) | 642 | 16 | 2 |
| Dark (level 12) | 268 | 335 | 57 |

On the 236 cases of `tools/check_gap_grid.py`, the program passes 229
(real packed 84 of 84, contact 72 of 72, new contact 21 of 24, layouts 22
of 22, single prints 10 of 10, collages 10 of 12, bordered 2 of 4,
junctions 2 of 2, other real scans 6 of 6).

A letter-size scan at 300 dots per inch with a few prints takes about
2 seconds. A packed scan takes 3 to 4 seconds, because it is looked at
twice.

### What it does not do

- Two prints edge to edge that together have the shape of one print, with
  no other print around them: the region looks like one photo. It gets a
  doubt only when the seam or a double white border shows (see "Prints
  that must not be joined"). Two prints of unequal sizes, or two pictures
  that match along the seam (two pale skies), come back as one photo
  without a doubt.
- Prints enclosing lid can remain joined when too few visible separators
  reach the patch or the patch is too small to establish it as open lid.
- On a tightly cropped scan with unknown DPI, the flatbed-size estimate
  can make a strip wider than the 10 mm limit. With all four sides covered
  by prints, this can hide the only evidence of the lid color.
- A seam too faint to see: a scan at 150 dots per inch or a soft scan of
  prints edge to edge. The region stays whole and is doubtful.
- A lid-colored stripe running all the way across one picture can already
  divide the region in the first pass. For example, a 3.2 mm winding white
  stripe split a single print before the gap straightness check ran.
- Prints with white borders packed close together come back without their
  borders: the borders and the gap are one strip of lid color.
- A white border thinner than about 3 mm, or a pale sky on a print that
  runs off the glass, can be cut off with no doubt. On a fresh sweep of
  4,331 fake scans that no rule was tuned on, 84 of the 118 silent losses
  are on scans with white borders.
- A dark background behind packed prints (the lid open, or dark paper
  behind them). A dark gap next to a dark picture shows no line, and a
  dark lid color is only taken from a band that is sure, so not when the
  prints cover the scan edges. This is about the real background. A white
  lid that step 3 took for dark, because dark pictures lie along the scan
  edges, is handled.

## Where the paper edge is

Along each side the program measures the brightness at about 100 places,
going in from the lid. At each place it takes the first clear change and then
the strongest change within 1 mm of it. The first change is often the start
of the print's shadow, and the strongest change is the paper edge behind it.
A straight line is fitted through the places.

Three cases need more than that.

A print with a narrow pale rim. The strongest change is then the inner end of
the rim, where the dark picture starts, and the rim would be cut off. The
shadow shows where the paper really starts: the scan gets darker where the
shadow begins and lighter again where it ends at the paper. The program uses
those ends of the shadow as the paper edge of a side when at least a fifth
of the places show one, they lie on one straight line, and that line is
parallel to the line where the shadow starts. The rise must bring back at
least 30% of the brightness that the shadow took, and the shadow may not be
darker than a fifth of the lid's brightness. When the strongest changes
themselves lie on one clean line (70% of the places or more), the ends of the
shadow may move the side out but not in.

A weak paper edge with a stronger line in the picture close behind it. The
strongest changes then jump between the two and give no line. The program
tries again with the strongest change of the first unbroken run of changes
at each place.

A wavy edge, as old prints with a deckle cut have. The places then lie on no
line at all. The edge counts as wavy when it is clear at 80% of the places or
more, fewer than 60% of them lie on one straight line and fewer than 90% on
two, and they are spread over at least 0.5 mm and at least 16 pixels inside a
band 2 mm wide. The side is measured again at about 400 places, and the box
side is put at the outermost place but one, plus 0.15 mm. One place is left
out so that a dust speck does not move the side. The tip of one wave can
reach past the box by a part of a millimeter. The photo gets a warning that
names the wavy sides. The tilt
comes from the straight sides when there are two or more, because a wavy
edge gives its tilt less exactly. The 16 pixels mean that a wavy edge is
only known as one from about 600 dots per inch up. Below that it is treated
as a straight edge.

What this cannot do:

- A dark line along the very edge of a picture, a few tenths of a millimeter
  wide, with a lighter part of the picture behind it, looks like a shadow in
  front of pale paper. When it is straight and parallel to the edge, the box
  can start behind it. On sample scan 15 this cuts 0.25 mm from one print.
- A rim that is darker than the lid, by about as much as the shadow next to
  it, cannot be told from the shadow and is cut off (up to 1 mm).
- Where the picture has the brightness of the shadow at the paper edge,
  nothing marks the edge inside the shadow. The box then reaches up to
  0.2 mm into the shadow.

## Straightening and cropping

The tilt is the angle between the rectangle and the nearest straight position,
so it is always between -45 and +45 degrees. The program turns the photo by
that angle and crops it in one step.

- The program never makes quarter turns. A landscape photo placed sideways
  stays sideways.
- The crop follows the photo's real edge. Nothing is trimmed after the crop,
  so the whole photo is kept, including a white print border.
- Turning uses the Lanczos method, which keeps the result as sharp as
  possible.
- A photo is cropped without any recomputing of pixels when its tilt moves
  no corner of the box by half a pixel or more. Cutting by whole pixels
  already shifts the position by up to half a pixel, so a smaller tilt cuts
  off nothing.

## How the 4x6 and 5x7 sizes are used

The program converts each photo's size from pixels to inches using the scan
resolution and compares it with 4x6 and 5x7, in either direction.

Prints of other sizes are accepted. A photo more than 8% away from both
sizes gets a size warning and is saved as it was found. This covers sizes
such as 3.5x5, 3.5x3.5, 2.5x3.5, 3x4, 4x5, 5x5, 9x13 cm and 8x10. A 13x18 cm
print is within 8% of 5x7 and gets no warning.

A whole print must have a long side strictly less than twice its short side.
When a measured strip leaves two plausible prints and the complete rectangle
around them would reach 2:1, the detector can clear the doubt that they share
one sheet. Both ends of the strip must fit within the 1 mm paper-edge shadow
allowance, since a wider strip can hide a missed piece of paper. The doubt
also stays when a print reaches the scanner border, where the original
sheet could extend beyond the glass. A final crop at or
above 2:1 is saved whole and marked doubtful for review. This check works
without a DPI value on square pixels and uses the physical side lengths when
the file records different resolutions across and down.

A photo that passes the size check gets a ratio warning when its long side
divided by its short side is more than 2% away from the ratio of that print
size (1.5 for 4x6, 1.4 for 5x7). On a 4x6 print this is a side cut short by 2
to 3 mm.

If the file has no resolution value and `--dpi` is not given, the size check
is skipped for that scan and the report says so. The minimum size rule then
becomes "smaller than 2% of the scan area". A region is also dropped when a
side is under the minimum of step 9 (1.25 and 2 inches) at the lowest
resolution the scan can have: the one that makes the scan's long side 18
inches (see below). So a strip of 6.5 mm cut off a print is never kept as
a photo of its own. The rule for a region that is far bigger than 5x7
becomes "covers more than 42% of the scan area". The other
checks that compare a photo with its print size are skipped too, and so is
the rule in the next section.

A resolution value that would make the scan longer than 18 inches cannot be
right, because the glass of an A3 scanner is 16.5 inches long. Programs that
do not know the resolution often write 72 or 96. Such a value is not used.
The report says so, and the scan is handled like one with no value: `--dpi`
applies when it is given, otherwise the size check is skipped. The photo
files keep the value of the scan unless `--dpi` replaced it.

A file can record one value across and another value down. When the two
differ by 1% or less, the value across is used for both, and the photo files
keep the two values of the scan. When they differ by more, the pixels are not
square. The sizes are then shown in inches but not checked, as for a scan
with no value.

## A photo that is short in one direction

A part of a picture that has the color of the background is not found as
part of the photo: a pale sky or snow on a light lid, a night sky on a dark
sheet. The rectangle then ends where the picture starts to differ from the
background. The print size shows this. The rectangle has the size of a
print in one direction and is short in the other. The prints this rule
knows are 4x6 and 5x7 inches and the metric sizes 10x15 cm and 13x18 cm,
which are 1.6 to 3 mm away from the inch sizes.

The rule runs when one direction is within 1 mm of the print size and the
other is short by more than 1.5 mm and by at most half of the print side.
The sides are measured to about 0.1 mm and a lab cuts its prints to within
about 1 mm, so these limits leave a normal print alone. A rectangle that
has another known print size (3x4, 3.5x5, 4x4, 4x5 or 5x5 inches, or 9x13
cm) and is more than 1.25 inches short is taken to be that print, and the
rule does not run. One of the two sides across the short direction may be
cut. The program looks in the scan for which one.

A side was cut when one of these holds:

- A line runs outside it, parallel to it, within 1 mm of the place where
  the print size says the paper ends. The line may be faint: a weak shadow
  line, or a small step in brightness between the lid and the paper. The
  brightness is averaged along the whole side, so a line shows there that
  no single place shows. Each stretch of the side is first brought to the
  same level, so that a dust speck does not look like a line. Lines outside
  both sides count too, when their distances add up to the missing length.
- The paper edges of both neighboring sides run on past it, as a shadow
  line or as a step.
- It is the only one of the two sides that could not be measured as a
  straight edge (step 10), no neighbor's shadow line stops at it, and it
  shows no strong edge of its own along 15% of its length or more. A
  picture that fades into the background has no edge there. A paper edge
  behind lid-colored patches of the picture still shows between the
  patches, and such a side is not moved.

In the last two cases the whole missing length goes to one side. So the
opposite side must be a sharp paper edge that is straight along at least
80% of its length.

That side is then moved out. When a line was found, the side goes to the
line. Otherwise it goes out by the missing length, so that the rectangle has
the print size. The angle and the other three sides stay. The photo gets a
warning that names the side. The side is not moved when the added strip
would leave the scan or reach another photo or object. The photo is doubtful
then.

Both sides are real paper edges when all of these hold:

- Each was measured as a straight edge, and the edge is sharp: the
  brightness jumps at the side by at least 4 times what it changes from one
  pixel to the next inside the picture.
- No neighboring edge runs on past them.
- On a light background: a neighboring side has a shadow line, and that
  line is seen to stop at the corner. This is asked for because a cut side
  with no shadow line anywhere looks the same as a real paper edge. A
  blurred edge is not taken for a shadow line, and neither is the color
  that a JPEG file smears from the picture into the lid. A line further
  out does not count against a side that is proven this way. It is
  something else on the lid.
- On a dark background there are no shadow lines, so nothing can prove a
  paper edge. No line may run outside either side, and the rectangle must
  have one of the other known print sizes, such as 4x5.

The print then has another size, such as 4x5, which is as wide as a 4x6
print and 1 inch shorter. The rectangle stays as it is, with the size or
ratio warning it gets anyway.

In every other case the program does not guess. The rectangle stays and the
photo is doubtful. The report names the two sides, one of which may be cut
short.

A rectangle that is short of one print size in both directions has
background-colored parts on two neighboring sides, or it is a smaller
print. Its sides are moved out only when lines outside it give one and the
same print size in both directions, each within 1 mm. This also brings
back a white border on a white lid when the paper edge shows as a faint
step on all four sides. A rectangle that already has the size of a whole
known print, such as 4x6, is never moved this way.

What the rule cannot do:

- A photo with background-colored parts on two neighboring sides, and no
  line where the paper ends, looks the same as a smaller print. It keeps
  its size or ratio warning and gets no doubt. This happens on a light lid
  with no shadow line and on a dark background.
- On a light background with no shadow line, or a very faint one, a clean
  print of a size like 4x5 is reported as doubtful. Its rectangle is right.
- A rectangle less than about 2 mm short cannot be checked at its corners.

Two more doubts cover photos that the rule above leaves alone:

- A side was moved out to a print size where it found no paper edge, and
  the rectangle before the move already had the size of a smaller whole
  print. The photo may be that smaller print.
- At least two prints on the scan share one print size, this photo has
  that size in one direction, and more than half of it is missing in the
  other. The sides across the short direction lie inside
  the scan. The report names them, one of which may be cut short. This
  does not run on a dark background.
  On a light background it is doubtful unless a line was found.
- On a dark background, a 4x6 or 5x7 print that someone trimmed by a few
  millimeters is reported as doubtful, because it looks the same as a
  print with a straight backing-colored band. Its rectangle is right.
- On a dark background, a straight backing-colored band that is as deep as
  the difference to another known print size (1 inch on a 4x6 print, give
  or take 1 mm) passes for that print.
- A faint straight line on a dark backing, at the place where a 4x6 print
  would end, makes a clean 4x5 print doubtful.
- A region that fills less than 90% of its rectangle is not measured at
  full resolution, and the rule does not run. The photo is reported as
  doubtful and saved with its rough rectangle. On sample scan 31 the saved
  file misses 17 mm of a night sky.

## Warnings and doubtful scans

A warning is a note on one photo. The result is probably fine, except for
the ratio warning, which can mean that a few millimeters of the photo are cut
off.

- The tilt was more than 20 degrees.
- The size is not close to 4x6 or 5x7.
- The sides are not in the ratio of a 4x6 or 5x7 print. One side may be cut
  short or reach too far.
- A side looked like the background and was moved out to the print size
  (4x6, 5x7, 10x15 cm or 13x18 cm). The warning names the side.
- An edge is wavy and the box follows its outermost points. The warning names
  the sides.
- The size check was skipped because the resolution is unknown.

A scan is doubtful when the result may be wrong. The program still saves its
best guess.

- No photo was found.
- A crop's physical long side is at least twice its short side. The final
  crop gets a review warning even when the DPI is unknown. For an already
  measured ambiguous strip, this shape can also support keeping two crops
  if each has a ratio below two, the outlines lie clear of the scan border,
  and the facing edges are within the paper-shadow allowance.
- The detector inferred seams from the common three-landscape, two-portrait
  arrangement. The report flags the scan and the preview marks recovered
  crops in red. [Fallback criteria](#recovering-two-packed-stacks)
- A region is not close to a rectangle (it fills less than 90% of its fitted
  rectangle). This usually means two photos touch. For a region no bigger
  than one photo the report names a second cause: a white border that looks
  the same as a light lid, or a dark part of the photo that looks the same as
  a dark background.
- A photo touches the border of the scan, so part of it was off the glass. A
  photo that reaches a strip cleared along a scan edge (step 5) counts as
  touching the border.
- A region is far bigger than 5x7 and may be two photos found as one. Far
  bigger means the short side is over 5.75 inches or the long side is over
  8.05 inches (1.15 times the sides of a 5x7 print). When the resolution is
  unknown, it means the region covers more than 42% of the scan area, and the
  report says to use `--dpi` for an exact size check.
  One large print, such as 8x10, is not doubtful. A region counts as one
  large print when all of these hold: it fills at least 97% of its rectangle,
  it does not touch the scan border, it does not lie within 10 mm of all
  four scan borders, all four sides were measured as straight edges, it does
  not have the size of two 4x6 or two 5x7 prints side by side (6x8, 4x12,
  7x10 or 5x14 inches, within 4%), and no thin straight line crosses it from
  side to side. Two prints that lie against each other leave such a line
  between them. A line that is lighter than a light lid, or lighter than a
  dark background and the picture around it, is part of a picture and does
  not count. Without a resolution the ratio of the sides is compared with
  those four sizes. A large print keeps its size warning. A picture with a
  thin dark line from side to side still makes an 8x10 print doubtful.
- A photo edge could not be measured at full resolution. That side keeps its
  rough position from the working copy. There is no doubt when the side was
  moved out to the print size (see above).
- One edge is not parallel to the other edges (more than 0.3 degrees off), no
  parallel edge was found in its place, and it was not used. The report names
  the edge: top, bottom, left or right. There is no doubt when that side was
  moved out to the print size.
- A photo has the size of a 4x6, 5x7, 10x15 cm or 13x18 cm print in one
  direction and is more than 1.5 mm short in the other, and the scan does
  not show which of the two sides is cut, or whether one is. The report
  names the two sides.
- The other prints on the scan share a size, this photo has that size in
  one direction, and it keeps less than half of it in the other. On a
  light lid, with both short sides inside the scan, a pale sky may have
  been taken for lid there. The report names the two sides.
- A side that looked like the lid was moved out to a print size, with no
  paper edge there, and the box before the move already had the size of a
  smaller whole print. The photo may be that smaller print.
- A photo was cut from the next one along a straight line, and the ends of
  that line do not show two separate sheets. The two may be parts of one
  photo. Two prints a thin gap apart (about 1 mm at 150 dpi) whose joint
  outline is a print size get this doubt by design: the scan does not show
  that the gap is real.
- A straight line, or an even strip of lid, crosses a photo from side to
  side and may be a gap between two prints that lie against each other.
  An even strip of lid that crosses at least 90% of the box, leaves at
  least 1.25 inches on both sides and parts a print of a listed size off
  the box gives this doubt even when the box was not cut there.
- The edges disagree about the tilt: no two of them are within 0.3 degrees of
  each other. The tilt then comes from the rough rectangle.
- A cut from step 13 runs over a picture or along a seam (anything but
  lid) for more than 5 mm, more than 5 mm from the scan edge, within 10 mm
  of the photo. The prints touch there, or lie edge to edge.
- On a light background, a faint line runs outside the photo edge. This
  counts on two sides or more, or on one side when the photo is also more
  than 1 mm short of its print size in that direction. A white border may be
  cut off. A line is a narrow dip of 0.8 levels or more, or a sharp step of
  1.5 levels or more. A lid that gets darker toward the print without a line
  does not count: real scanner lids do that, by 5 to 10 levels over a few
  millimeters.
- The second search found the photo edge further out on some sides only, and
  the photo is still more than 2.5 mm short of its print size across another
  side, or is not close to 4x6 or 5x7. On a light background a white border
  may be cut off on the other sides. On a dark background a dark part of the
  photo may be cut off there. A photo of a whole print size still gets
  this doubt when a side that the second search did not move shows no
  white border, while a side it moved does: the box may hold the picture
  of a larger print without its border.
- A photo is more than 1.5 mm larger than its print size in one direction,
  and a straight line runs inside the photo on one of those two sides, where
  the print size would end. Something may lie against the photo on that side.
  The report names the edge.
- The gaps show a lid color other than the band, so the band is a picture
  (a pale sky that runs off the glass, for example), and a run of band
  color at least 2 mm long lies along a scan edge outside every photo.
  Each photo box is grown by 2 mm on every side first, and the working
  copy is smoothed with a 5 pixel median, so a photo's own edge, the darker
  lid next to it and noise do not count. A pixel counts when it is within
  8 levels of the band and closer to the band than to the lid. A part of a photo may be cut off there, or a photo
  may be missing.

White-bordered photos on a white lid are the known weak case. When the shadow
line is too faint, the border and the lid look the same and the scan is
reported as doubtful in most cases. With no shadow line at all and a lid as
bright as the paper, nothing marks the paper edge. The photo can then come
back without its border and without a doubt. In a test of 64 such scans this
happened in 10, all at 150 dots per inch with a border of 0.15 inches. The
fix is to scan again with a dark sheet of paper behind the photos.

## Report and exit code

The program prints one line per scan: the number of photos found, each photo's
size and corrected tilt, and any warnings. A resolution value that was not
used is named at the end of the line. When the size rule of step 9 dropped a
region larger than 1 square inch, such as a note, the line ends with "ignored
1 small region". Dust is not counted.

| Exit code | Meaning |
| --- | --- |
| 0 | Every scan was processed with no doubtful result. |
| 1 | At least one scan was doubtful. |
| 2 | Wrong arguments, or a file could not be read or processed. The other scans are still processed. |

## Project setup

- Location: `/data/scan`, as a uv project with Python 3.12.
- Package name: `photosplit`.
- Dependencies: `opencv-python-headless`, `numpy`, `Pillow`, and `tifffile`
  (for 16-bit TIFF files). `pytest` and `pytest-xdist` for development.
  `uv run pytest` runs the tests on one worker per CPU core (about 1 minute
  on a large machine). `uv run pytest -n 0` runs them one at a time.
- A git repository, with a `.gitignore` that keeps `samples/`, `out/`, and
  image files out of version history.

```
/data/scan
├── DESIGN.md
├── pyproject.toml
├── src/photosplit/
│   ├── cli.py        reads the arguments, runs each scan, prints the report
│   ├── model.py      shared data types
│   ├── imagefile.py  reads and writes images with resolution and color profile
│   ├── detect.py     finds the photo rectangles in a scan
│   ├── batch_layout.py  stores and aligns a reviewed arrangement
│   ├── layout.py     measures the walls, seams and print sizes of two packed stacks
│   ├── crop.py       straightens and crops one photo
│   └── preview.py    draws the preview image
├── tests/
├── tools/
│   ├── make_samples.py   downloads photos and builds simulated sample scans
│   ├── check_samples.py  compares results with samples/truth.json
│   └── random_clean.py   counts false alarms on random clean scans
└── samples/          simulated sample scans, not in git
    ├── photos/       downloaded photos, with sources.json
    └── real/         downloaded real scans, with sources.json
```

## Tests

Automated tests with pytest build fake scans: pictures pasted on a background
at known positions and angles. The tests check that the program finds every
picture, with the angle within 0.5 degrees and the edges within a few pixels.
The fake scans cover a light background, a dark background, a white-bordered
picture, two pictures that touch, a picture cut off by the border, and a small
scrap that must be ignored.

`tests/test_size_recovery.py` covers the photo that is short in one
direction. It builds prints with a background-colored band of 3 to 40 mm
on each side in turn, with a normal, a faint and no shadow line, at 150, 300
and 600 dots per inch. Each must come back as the full print within 1 mm or
be doubtful. The bands are straight, slanted, wavy, fading or in patches,
on 4x6, 5x7, 10x15 cm and 13x18 cm prints, on a light and on a dark
background. It also checks that clean prints of other sizes are left alone,
with and without dust, and that one 8x10 print is not taken for two joined
prints.

`tests/test_other_sizes.py` covers prints of other sizes, black-and-white
prints, and prints whose picture has the background color along one side.

`tests/test_gaps.py` covers prints that lie close together: five prints
packed over the edges of the scan, two prints edge to edge along a seam, a
gray lid, a lid that shows nowhere along the scan edges, a block of prints
lying at an angle, two small prints that together look like one larger
print, and gaps that end at another print. It also checks that one photo
with a ragged bright streak, or with thin straight lines from side to
side, stays whole during the gap search. The packed-scan checks compare
the visible areas of both rectangles after clipping them to the scan. A
missing strip along the scan border counts even if every original corner
lies outside the image. `tests/test_gap_colors.py` also covers a narrow
strip joining opposite borders and smooth pictures dominating the edge band.
`tests/test_gap_layouts.py` checks separators ending at enclosed lid and a
single print with a pale patch and two straight lines. The gap tests also
exercise 16-bit grayscale and RGB pixels and verify which parts of a
shadowed strip can supply a lid-color sample.

The white-lid tests repeat these cases over many settings. Each one
judges a result with `tests/judge.py`, which counts a wrong photo as
flagged only when it carries a doubt other than "touches the border of
the scan". `tests/test_gap_seeds.py` repeats the main gap cases over seeds,
at 300 dpi, on brighter lids and with the shadow of a real print. Where
two 3.5x5 prints lie 1 mm apart at 150 dpi (the outline of one 5x7), some
cases expect both prints right with the doubt that they may be parts of
one photo, as the user decided for gaps this thin. The `tests/test_wl_*.py`
files cover white borders, stripes against gaps, left-out paper, uneven
lids, the scan border, seams and print sizes on a white lid.
`tests/test_seam_corners.py` covers prints with rounded corners edge to
edge, `tests/test_clipped_sides.py` tilted prints that run off the scan,
`tests/test_lid_strip.py` the strip of bare lid along a scan edge, and
`tests/test_checker_findings.py` faults that independent checks found.
The two-stack regressions cover paper edges, single sheets with two pictures,
rotated layouts, and automatic recovery from square-corner failures.
[Two-stack geometry tests](tests/test_touching_layout.py) · [Pilot and fallback tests](tests/test_packed_pilot.py)

`tools/check_packed.py` is a wider check of the same, run by hand. Its
quick run builds 168 synthetic packed scans at 300 and 600 dpi. The
synthetic benchmark excludes scans at 200 dpi or below. With the sample
photos installed, `--full` builds 10,524 scans. It also makes
changed copies of the real packed scans in `samples/real/` (turned,
resized, darker, tinted, blurred). It reports crop accuracy and doubts on
the simulated scans, and checks counts and orientation consistency on the
real scans.

`tests/test_lid_model.py` covers the empty-area model: bands and white
borders that differ from the lid by a level or two in brightness, color cast
or texture, uneven lids, and a wide soft shadow beside a print that must not
be taken for part of it.

`tests/test_real_world.py` rebuilds what the real scans showed as fake scans:
small old prints, a black band across the scan, a narrow pale rim, a lid that
gets darker toward the print, wavy edges at 600 and 1200 dots per inch, and a
resolution value that cannot be right.

The program is also run on 37 sample scans in `/data/scan/samples/`. The
sample scans are simulated: `tools/make_samples.py` pastes downloaded photos
(and three drawn pictures, for the pale sky and night cases) on drawn scanner
backgrounds and records where every photo really is in
`samples/truth.json`. There are 96 downloaded photos, 33 of them black and
white. Scans 15 to 37 hold black-and-white prints in other sizes (3.5x5,
3.5x3.5, 2.5x3.5, 3x4, 4x5, 5x5, 8x10, 9x13 cm, 10x15 cm, 13x18 cm), color
prints in other sizes, and color prints with a lid-colored or backing-colored
side. `tools/check_samples.py` compares the program's results with the truth
file: the number of photos, the tilt within 0.5 degrees, the corners within 3
pixels at 300 dots per inch, the warnings and doubts, the saved crops, and the preview. Every crop the
program reports and every preview must exist and be readable, also on a scan
whose boxes are not compared.
`tests/test_detect.py` runs the same comparison without the crops.

Three keys in the truth file loosen that comparison, each with its reason
written next to it.

- `doubt_allowed` on a scan (05, 30, 31 and 33): little or nothing in the
  pixels marks one print side there. A doubt is not an error, and a photo that carries a doubt
  is not compared with the truth. A photo without a doubt must be the whole
  print.
- `allow_warnings` on a photo with a background-colored side: the warning
  that the side was moved out to the print size may be there.
- `edge_limit_px` on two photos (5 pixels on photo 3 of scan 15, 4 pixels on
  photo 2 of scan 19): the picture itself hides the paper edge there, as the
  list in "Where the paper edge is" describes.

In addition to the two packed scans above, six public flatbed scans
are in `samples/real/`, with their
sources and licenses in `sources.json`. They show 15 prints on white lids:
color 4x6 prints, a black-and-white photo booth strip, small old
black-and-white prints, and prints with wavy edges. `sources.json` holds the
expected number of photos and the doubtful flag for each, written after
looking at every preview and crop. `tests/test_real_scans.py` checks them and
is skipped when the folder is absent. Results:

| Scan | Prints | Found | Doubtful | Note |
| --- | --- | --- | --- | --- |
| mitosis_6scan | 2 | 2 | no | |
| mitosis_3scan | 3 | 3 | yes | One print runs off the scan. |
| samu_example1_single | 1 | 1 | no | |
| samu_example2_single | 1 | 1 | no | White border kept. |
| paloha_example_scan | 4 | 4 | no | Records 72 dpi, which is not used. The black band is dropped. |
| cay00_test_scan | 4 | 4 | yes | The narrow gap separates the close pair. |

No real scan on a dark backing and no real scan of 5x7 prints was found.
The two original user-supplied packed scans are part of the later eight-scan
two-stack evaluation.

`tools/random_clean.py` runs the program on random clean scans, with 4x6,
5x7 and the other sizes mixed, light and dark backgrounds, 150 and 300 dots
per inch. The same seeds always give the same scans. The last run was 200
scans with 362 prints (seeds 0 to 199). Every print was found. 2 prints
got a doubt, one on a light and one on a dark background. Both were found
whole, within 0.4 mm. No print was moved out to its print size. No print
without a doubt had a corner more than 1.0 mm off, and one had a corner more
than 0.5 mm off (0.55 mm).

## Choices made without asking

These were not discussed. Each can be changed.

- For multipage TIFF, the first page is processed and the page count is
  reported as an incomplete result.
- Grayscale scans are accepted and give grayscale outputs.
- Scans are processed one at a time, with no parallel processing.
- Files with other extensions in the input folder are skipped without a
  message.
- The numbers in this document (8% size tolerance, 90% rectangle fill, 100
  dots per inch working copy, the 1 mm and 1.5 mm limits for a photo that is
  short in one direction, 97% fill for one large print, the limits for a
  wavy edge and for the end of a shadow) are starting values. Six real
  scans were used to set some of them. They will be adjusted against the
  user's own scans.
- The smallest photo is 1.25 inches on the short side and 2 inches on the
  long side. The first design said 2 inches on the short side. Real scans
  held smaller prints.
- A resolution value in the file is not used when it would make the scan
  longer than 18 inches.
- Two resolution values within 1% of each other count as one value.
- A rotation tag in the file is not applied. The pixels are read as they are
  stored, so the resolution values stay with the right sides.

## Not included

- Turning sideways photos upright.
- Color correction, dust removal, or sharpening.
- Splitting photos that overlap, or that touch with no straight gap or
  seam between them.
- A graphical window.
