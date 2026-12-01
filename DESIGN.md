# Design: photosplit

photosplit is a Python command-line program. It takes a flatbed scan that
contains several printed photos, finds each photo, straightens it, and saves
it as its own file.

Status: the program is built. It is tested on simulated scans and on six real
scans downloaded from public repositories. Scans from the user's own scanner
have not been tried. The design was agreed on 2026-11-30.

## What it does

The input is a scan of several 4x6 or 5x7 inch photos laid on a flatbed
scanner. The photos sit at small angles. None is upside down.

The output is one image file per photo, cropped to the photo's edge and turned
so its sides are straight.

The program only crops and straightens. It does not change colors, brightness,
or sharpness, and it does not remove dust. It never changes the original scan.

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
(`.tif`, `.tiff`). There is no graphical window.

## Assumptions about the scans

- The background is the scanner lid, white or light gray. A dark background
  (lid open, or dark paper behind the photos) also works and is easier.
- Photos do not overlap or touch. There is a gap of about 3 mm or more between
  photos and between a photo and the edge of the glass.
- Each photo is tilted by a small angle, normally under 20 degrees.

## Output

Each photo is saved in the same format as its scan. The name is the scan's
name plus a number: `scan01_1.jpg`, `scan01_2.jpg`. Photos are numbered top to
bottom, then left to right. Photos whose centers are at about the same height
(within half a photo height) count as one row.

- JPEG outputs use quality 95.
- Each output keeps the scan's resolution value and color profile.
- A 16-bit TIFF scan gives 16-bit TIFF outputs.
- Running the program again overwrites earlier outputs with the same names.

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

A photo that passes the size check gets a ratio warning when its long side
divided by its short side is more than 2% away from the ratio of that print
size (1.5 for 4x6, 1.4 for 5x7). On a 4x6 print this is a side cut short by 2
to 3 mm.

If the file has no resolution value and `--dpi` is not given, the size check
is skipped for that scan and the report says so. The minimum size rule then
becomes "smaller than 2% of the scan area". The rule for a region that is far
bigger than 5x7 becomes "covers more than 42% of the scan area". The other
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
- The edges disagree about the tilt: no two of them are within 0.3 degrees of
  each other. The tilt then comes from the rough rectangle.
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
  photo may be cut off there.
- A photo is more than 1.5 mm larger than its print size in one direction,
  and a straight line runs inside the photo on one of those two sides, where
  the print size would end. Something may lie against the photo on that side.
  The report names the edge.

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

Six real flatbed scans are in `/data/scan/samples/real/`, with their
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
| cay00_test_scan | 4 | 3 | yes | Two prints lie 1 to 2 mm apart and come back as one region. |

No real scan on a dark backing and no real scan of 5x7 prints was found.
Scans from the user's own scanner have not been tried.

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

- A TIFF file with several pages: only the first page is read.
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
- Splitting photos that touch or overlap.
- A graphical window.
