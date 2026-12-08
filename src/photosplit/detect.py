"""Find the photo rectangles in a flatbed scan.

The work is done in two passes. A small working copy of the scan (about 100
dots per inch) gives one rough tilted rectangle per photo. Each rectangle is
then corrected at full resolution: the program looks for the paper edge in a
narrow strip along each of the four sides and fits a straight line to it.

Some rules keep one photo's result from being spoiled by what lies next to
it. Dark bars and shadow strips along the scan edges are left out of the
background color and removed before regions are formed. Closing gaps may
complete the outline of one photo but may not join two photos. Narrow
things attached to a photo (a scrap, marks in the gap) are left out of the
rough rectangle. The edge search stays away from the other regions.

The four sides are checked against each other. The tilt comes from the
sides that agree, and a side that follows some other line is not used. A
second search further out looks for a paper edge that the rough rectangle
missed, such as the edge of a pale sky on a light lid. A photo whose edge
cannot be measured, or whose size says that a side is cut short or reaches
too far, is reported as doubtful.

The print sizes are used once more after that. A box that has the size of
a print (4x6 or 5x7 inches, 10x15 or 13x18 cm) in one direction and is
short in the other may have lost a part of the picture that looks like the
lid. The program then looks for the missing paper edge where the print size
says it is, and at the corners for paper edges that run on past the box. It
moves a side out only when the scan shows which side was cut.

Coordinates and angles follow photosplit.model: x to the right, y downward,
the center of the top-left pixel is (0.5, 0.5), and a positive angle means the
photo looks turned clockwise on screen.
"""

from __future__ import annotations

import contextvars
import functools
import math
from dataclasses import dataclass, replace
import warnings

import cv2
import numpy as np

from .layout import rounded_layout, size_guided_layout, touching_layout
from .batch_layout import BatchLayout
from .model import MAX_SCAN_INCHES, DetectResult, PhotoBox

# ---------------------------------------------------------------------------
# Thresholds. The values named in DESIGN.md are starting values.
# ---------------------------------------------------------------------------

# Resolution of the small working copy.
WORK_DPI = 100.0
# Longer side of the working copy when the resolution is unknown.
WORK_LONG_SIDE_NO_DPI = 1100

# The background is measured on a band along the four scan edges. The band
# starts this far inside the edge, because scanners leave dark bars and
# shadows at the very edge, and ends at LID_BAND_DEPTH_MM.
LID_BAND_SKIP_MM = 1.0
LID_BAND_DEPTH_MM = 5.0
# Lines of the band whose colors lie within this many levels of each other
# count as the same color. The largest such group is the background.
LID_GROUP_LEVELS = 8.0
# When two groups of band lines are about as large (the smaller one has at
# least this share of the lines of the larger one), the line count does
# not decide. A light color that covers more of the scan is then the lid.
LID_TIE_SHARE = 0.75
# The plane through the band is fitted in rounds. Each round leaves out
# the pixels that lie further from the plane than this many times the
# usual distance (a print that covers a part of a band line).
LID_PLANE_ROUNDS = 12
LID_PLANE_OUTLIER = 3.0
# The lid surface follows the bare lid at this scale. A paper edge is
# sharper than this, a slow change of the lid brightness is not.
LID_SURFACE_MM = 1.0
# Bare lid counts as reached from the band only through openings at least
# twice this wide, so that a short break in a faint paper edge does not
# let the lid surface run into a pale picture.
LID_PASSAGE_MM = 0.5
# The lid surface follows a soft shadow that takes up to this share of
# the lid brightness. The same limit holds for a lid brighter than the
# plane through the band.
LID_FOLLOW_SHARE = 0.3
# The color of the followed lid may be off by at least this many levels,
# also on a scan with no noise at all.
LID_MIN_CAST_LEVELS = 1.0
# A change of the lid brightness along the band that takes this long or
# longer is slow, as from a weaker lamp or a lid that does not lie flat.
# A picture changes faster. See _band_noise.
LID_SLOW_MM = 5.0
# Such a slow change makes the band lines differ from the band color by
# a few levels more than the lines differ from each other. A band whose
# spread is larger than twice LID_GROUP_LEVELS changes by more than a lid
# does, and is taken for a picture whatever its noise.
LID_SLOW_MAX_SPREAD = 2.0 * LID_GROUP_LEVELS
# The lid right outside a box is looked at from this distance to
# LID_RING_MM[1] from its sides (see _lid_darker_around).
LID_RING_MM = (0.5, 2.0)
# A bar or shadow along a scan edge is removed when it starts at the edge,
# covers at least EDGE_BAR_MIN_COVER of each line along that edge, and is
# less than EDGE_BAR_MAX_MM deep. Anything deeper is not a scanner bar.
EDGE_BAR_MAX_MM = 6.0
EDGE_BAR_MIN_COVER = 0.8
# Extra working-copy pixels cleared beyond a bar, for its soft inner rim.
EDGE_BAR_PAD_PX = 1
# How deep past a bar its end is checked: the lines there must be marked
# clearly less than the bar (see _edge_bars).
EDGE_BAR_PAST_MM = 1.0
# A background darker than this (0..255) counts as dark.
DARK_BACKGROUND_LEVEL = 100.0

# A working-copy pixel is marked when a channel differs from the background
# by more than a threshold (levels, 0..255). The threshold follows how
# uneven the background is: DIFF_NOISE_FACTOR times the spread of the
# background band, kept between DIFF_MIN_THRESHOLD and DIFF_THRESHOLD.
DIFF_THRESHOLD = 10.0
DIFF_MIN_THRESHOLD = 4.0
DIFF_NOISE_FACTOR = 5.0
# A working-copy pixel is marked as a sharp edge when the brightness changes
# by more than this many levels per pixel.
EDGE_THRESHOLD = 2.0
# On a noisy scan the edge threshold is raised to this many times the usual
# brightness change on the bare background (measured on the background
# band), so that noise is not marked as edges.
EDGE_NOISE_FACTOR_WORK = 4.0
# Gaps up to about this size in the marked areas are closed.
CLOSE_INCHES = 0.05
# Marked shapes thinner than this are removed (dust, hairs, stray lines).
OPEN_INCHES = 0.1

# Before the rough rectangle is fitted, parts of a region narrower than
# this are left out: a paper scrap or dust that touches the photo, or stray
# marks in the gap next to it. The rest must still hold this share of the
# region, otherwise the whole region is used (two photos that touch).
BULGE_INCHES = 0.2
BULGE_KEEP_FRACTION = 0.90

# Regions smaller than this are dropped: the short side under the first
# value, or the long side under the second. Real scans of old prints hold a
# photo booth strip 1.6 inches wide and a print of 1.9 x 2.8 inches, so the
# short side alone may be well under 2 inches. A square sticky note of 1.5
# inches is still dropped, by its long side.
MIN_SHORT_SIDE_INCHES = 1.25
MIN_LONG_SIDE_INCHES = 2.0
# Each of two prints that were found as one region is at least this wide.
JOINED_PART_MIN_INCHES = 2.0

# Gaps between prints that lie close together (see _find_gaps). The lid
# between prints packed onto the glass can be about 1 mm wide, or not show
# at all: too thin for the working copy. The gaps are looked for at a
# higher resolution, as straight lines.
GAP_DPI = 150.0
# A pixel is lid when every channel lies within this many levels of the lid
# color.
GAP_LID_TOLERANCE = 20.0
# The lid color is the background color from the band along the scan
# edges, when the band is as even as a bare lid: a spread of
# GAP_BAND_SURE_SPREAD levels or less and support on all four sides.
# Otherwise the lid can be one of the even groups of band lines (up
# to GAP_LID_CANDIDATES), or white at GAP_WHITE_LID_LEVEL: the color that
# makes the longest gap lines by itself, without seams. Up to
# GAP_LID_PLACES places are looked at for each color.
GAP_LID_CANDIDATES = 3
# One more candidate is the color of the thin straight bright lines of the
# scan: pixels lighter than those this far to both sides (each distance in
# turn). See _bright_line_color.
GAP_BRIGHT_SIDE_MM = (1.0, 2.5)
GAP_BRIGHT_BIN_LEVELS = 4.0
GAP_LID_PLACES = 30
GAP_BAND_SURE_SPREAD = 5.0
GAP_WHITE_LID_LEVEL = 238.0
# A gap between two prints is narrow. Lid in a strip wider than this is the
# open lid around the prints, or a pale part of a picture.
GAP_MAX_MM = 10.0
# Two prints that lie edge to edge leave no lid between them, only a seam:
# a line about 0.2 mm wide that is lighter (paper edge) or darker (shadow)
# than the pictures on both sides. A pixel is on a seam when it differs
# from both sides, measured GAP_SEAM_SIDE_MM away across the line, at up to
# GAP_SEAM_DPI. How much it must differ follows the scan: as much as the
# strongest GAP_SEAM_SHARE of all pixels do, between GAP_SEAM_MIN_LEVELS
# and GAP_SEAM_MAX_LEVELS. On a real scan at 300 dots per inch the seam
# reached 15 levels on 99% of its length; rows inside the pictures reached
# it on at most 9% of theirs.
GAP_SEAM_SIDE_MM = 0.25
GAP_SEAM_DPI = 300.0
GAP_SEAM_SHARE = 0.05
GAP_SEAM_MIN_LEVELS = 8.0
GAP_SEAM_MAX_LEVELS = 20.0
# A seam stands alone. A line that is mostly seam counts only when the
# lines GAP_SEAM_ALONE_MM to each side of it hold, on average, at most
# GAP_SEAM_ALONE_SHARE of seam pixels. Fine detail in a picture, such as
# grass, fills every line with them.
GAP_SEAM_ALONE_MM = 1.5
GAP_SEAM_ALONE_SHARE = 0.4
# A gap line is followed on past its ends while the gap goes on, moving
# sideways by at most this much in all: a paper edge bows a little.
GAP_FOLLOW_DRIFT_MM = 3.0
# A lid or seam pixel counts only on a straight run of such pixels at
# least this long, across or down. Fine detail in a picture gives specks.
GAP_RUN_MM = 2.0
# A gap line is at least this long, and at least GAP_MIN_SHARE of it is lid
# or seam, with no break longer than GAP_BREAK_MM.
GAP_MIN_LENGTH_INCHES = 0.8 * JOINED_PART_MIN_INCHES
GAP_MIN_SHARE = 0.9
GAP_BREAK_MM = 5.0
# A rough search finds where gap lines may be (see _scan_rows): every line
# that runs across or down, with tilts up to GAP_SCAN_RANGE degrees in
# steps of GAP_SCAN_STEP, on strips GAP_STRIP_PX pixels wide (about 1.4 mm
# at GAP_DPI), with GAP_SCAN_SHARE in place of GAP_MIN_SHARE. The same is
# done around the tilt of each region that the first look found, for prints
# that lie at an angle. At most GAP_MAX_PROPOSALS places are looked at
# again: with tilts up to GAP_TILT_RANGE degrees in steps of GAP_TILT_STEP
# and lines up to GAP_OFFSET_PX pixels to each side.
GAP_SCAN_RANGE = 4.0
GAP_SCAN_STEP = 0.25
GAP_SCAN_SHARE = 0.75
GAP_SCAN_KEEP = 400
GAP_STRIP_PX = 8
GAP_MAX_PROPOSALS = 80
GAP_TILT_RANGE = 0.2
GAP_TILT_STEP = 0.1
GAP_OFFSET_PX = 8
# A line is the same gap as a longer line when more than GAP_SAME_SHARE of
# it lies within GAP_SAME_MM of that line.
GAP_SAME_MM = 2.0
GAP_SAME_SHARE = 0.3
# A region that the first look took for one photo, without a doubt, is only
# cut along a gap that is an even strip of lid (see _gap_is_even).
GAP_EVEN_SHARE = 0.7
GAP_EVEN_WIDTH_MM = 0.25
GAP_EVEN_LEVELS = 3.0
# Prints that lie close together often touch at a corner, and the gap
# closes there. So a gap line is tried as a cut for this much past each
# end, when it meets the outline of its region or another gap line there.
GAP_REACH_MM = 10.0
# A gap line is carried on where the prints touch (see _continued_cuts)
# when a paper edge shows on at least CUT_EDGE_SHARE of the stretch: the
# strongest change in color across the line, between pixels
# CUT_EDGE_SIDE_MM to each side.
CUT_EDGE_SHARE = GAP_SCAN_SHARE
CUT_EDGE_SIDE_MM = 0.5
# Where such a line ends at the open lid, the outline must turn: the paper
# beside it goes on, with no lid across it, from this far before the end
# to this far past it (see _outline_turns).
CUT_CORNER_MM = 2.0
# The paper edge measured along such a stretch runs along the gap line, at
# most this many degrees off it. The angle of a gap line is measured on its
# own length only, so it may be off by a degree or two; an edge at a
# larger angle, such as the side of a pale block in a picture, is another
# edge.
CUT_EDGE_MAX_DEGREES = 3.0
# A gap line at least this many degrees from the line of a walk can cross
# its way (see _crossings); a line closer to it runs along it.
GAP_CROSS_MIN_DEGREES = 30.0
# At the narrow end of a measured wedge, allow this much lateral paper
# overlap. The two recovered rectangle angles must confirm the two edges.
GAP_MAX_OVERLAP_MM = 2.0
# The wedge of lid between two prints that touch at a corner can be shorter
# than a gap line (GAP_MIN_LENGTH_INCHES): its length is its width at the
# open end over the convergence of the two paper edges, so at a tilt of 1
# degree a wedge 0.7 mm wide is 40 mm long. Inside a box that holds no
# measured wedge, narrow strips of lid at least WEDGE_MIN_LENGTH_MM long
# are measured as wedges as well (see _short_wedges). The length is the
# shortest strip that the gap-grid prototype fitted (tools/gap_grid_prototype.py).
WEDGE_MIN_LENGTH_MM = 18.0
# Each edge of a wedge is found to a whole pixel of the mask at each end,
# so a taper of less than two pixels is not told from a parallel strip.
WEDGE_MIN_TAPER_PX = 2.0
# A cut through the point of contact of a tapered gap may not leave out the
# outer paper edge of the box it cuts (see _leaves_outer_edge): the middle
# OUTER_EDGE_SPAN of each side is followed in OUTER_EDGE_SAMPLES stretches,
# and OUTER_EDGE_SHARE of OUTER_EDGE_RUN stretches in a row (half a side)
# showing an edge outside every part keep the box whole.
OUTER_EDGE_SPAN = 0.94
OUTER_EDGE_SAMPLES = 80
OUTER_EDGE_RUN = 40
OUTER_EDGE_SHARE = 0.75
# A piece between gap lines counts as a print when both sides of its
# bounding box are at least this share of JOINED_PART_MIN_INCHES.
GAP_PIECE_SHARE = 0.8
# A cut that runs over something that is not lid for more than
# GAP_CROSS_MM, more than GAP_CROSS_BORDER_MM from the scan edge, crosses a
# print or follows a seam: the prints touch there, or the gap bends. The
# photos within GAP_MAX_MM of that place are doubtful.
GAP_CROSS_MM = 5.0
GAP_CROSS_BORDER_MM = 5.0
# A cut through a region that the first look took for one photo is checked
# against the paper edges (see _two_sheets). Two sheets show a step in the
# outline where the gap ends, or a gap that is wider at one end: either by
# GAP_STEP_MM or more, and by at least GAP_STEP_PX pixels. The outer sides
# of the two parts end at the same place when they differ by GAP_MAX_MM or
# less there.
GAP_STEP_MM = 0.5
GAP_STEP_PX = 2.5
# The end of a gap is measured when the gap is at least GAP_END_MIN_MM wide
# there. The paper edges next to the gap are measured on GAP_END_FLANK_MM
# of each part, GAP_END_KEEP_OFF_MM away from the gap.
GAP_END_MIN_MM = 0.75
GAP_END_FLANK_MM = 5.0
GAP_END_KEEP_OFF_MM = 1.0
# The lid inside the gap is read from GAP_END_INSIDE_MM (far, near) inside
# the outline.
GAP_END_INSIDE_MM = (2.0, 0.6)
# A brightness difference counts when it is at least GAP_END_MIN_LEVELS and
# GAP_END_SIGMAS times the noise measured on the lid just outside.
GAP_END_MIN_LEVELS = 1.0
GAP_END_SIGMAS = 3.0
# The shadow of the paper edge runs on across the end of a stripe in a
# picture, and stops at the end of a gap between two sheets. The share of
# the shadow that shows across the end must be clearly above or below
# GAP_END_SHADOW_SHARE, by GAP_END_SHARE_SIGMAS times its own error.
GAP_END_SHADOW_SHARE = 0.5
GAP_END_SHARE_SIGMAS = 2.0
# Two photos of a result are joined as parts of one sheet when the strip
# between them is at most this wide (see _join_one_sheet).
GAP_JOIN_MAX_MM = 2.0 * GAP_MAX_MM
# The pictures on both sides of a strip are compared between
# GAP_SAME_NEAR_MM (near, far) from the strip; see _same_picture.
GAP_SAME_NEAR_MM = (1.0, 2.5)
GAP_SAME_FACTOR = 2.0
# Where one of two photos runs on past the other, the corner beside the
# shorter one is read in cells of BARE_CORNER_CELL_MM, kept off every paper
# edge by SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM (see _bare_corner).
BARE_CORNER_CELL_MM = 2.0
# The parts of a cut region count as lost when they cover less than this
# share of the photo that the first look found.
GAP_PARTS_MIN_COVER = 0.85
# A band that runs across the whole scan, from one scan border to the
# opposite one, is a scanner mark and not a print when its short side is
# under this share of its long side. A print that wide and that narrow does
# not exist.
BAND_MAX_RATIO = 0.2
# With unknown resolution: regions smaller than this share of the scan area
# are dropped. So is a region whose sides are under the minimum sides even
# at the lowest resolution the scan can have: its long side over
# MAX_SCAN_INCHES (see _least_dpi).
MIN_AREA_FRACTION_NO_DPI = 0.02
# Regions dropped as too small are kept for _left_out_doubts when they
# cover more than this many square millimeters: larger than a speck of
# dust, as large as a line of print on a page.
LEFT_OUT_MIN_SQ_MM = 25.0
# A dropped region lies beside a side of a photo when at least this share
# of its length along the side lies within the side (see _left_out_doubts).
LEFT_OUT_BESIDE_SHARE = 0.8
# The pieces beside a side must cover most of its length. A lid-colored
# stripe across a print leaves a piece as long as the side, a collage grid
# or a fence several pieces that together are; a note that lies next to a
# photo is shorter.
LEFT_OUT_SPAN_SHARE = 0.7
# A region dropped by the size rules is named in the report as ignored when
# it covers more than this many square inches. Smaller ones are dust.
IGNORED_REPORT_SQ_INCHES = 1.0

# The two print sizes the check knows, short side first, in inches.
PRINT_SIZES_INCHES = ((4.0, 6.0), (5.0, 7.0))
# A photo more than this far from both print sizes gets a size warning.
SIZE_TOLERANCE = 0.08
# A photo that passes the size check gets a ratio warning when its long side
# divided by its short side is more than this far from the ratio of its
# print size (1.5 for 4x6, 1.4 for 5x7). On a 4x6 print this is a side cut
# short by 2 to 3 mm, which the size check alone cannot see.
RATIO_TOLERANCE = 0.02
# A complete single print must have a long-to-short side ratio strictly below this.
MAX_PRINT_ASPECT = 2.0
# A photo tilted by more than this many degrees gets a tilt warning.
TILT_WARNING_DEGREES = 20.0
# A region filling less than this share of its rectangle is doubtful.
MIN_FILL = 0.90
# A region with a side more than this many times the 5x7 side is "far bigger
# than 5x7". The smallest pair of joined prints is two 4x6 prints side by
# side, 6 x 8 inches, and the rule has to catch it: 6 is 1.2 times 5.
TOO_BIG_RATIO = 1.15
# With unknown resolution: a region covering more than this share of the
# scan area is too big to be one photo. This takes the scan to be a whole
# flatbed glass of about 8.5 x 11.7 inches, as the 2% minimum size rule does.
# A 5x7 print covers about 35% of that glass. The smallest pair of joined
# prints, two 4x6 prints side by side, covers about 48%.
TOO_BIG_AREA_FRACTION_NO_DPI = 0.42
# A region that is too big is still taken as one large print (8x10, for
# example) when it fills at least this share of its rectangle, all four
# sides were measured, it does not have the size of two known prints laid
# side by side, and no straight line crosses it where two prints would
# meet.
BIG_PRINT_MIN_FILL = 0.97
# Two known prints side by side are twice a print side long, within this
# share. The sides are measured much more exactly than that. The room is
# for prints in centimeter sizes, such as two 13 x 18 cm prints.
JOINED_SIZE_TOLERANCE = 0.04
# The seam between two prints is a thin line, up to about half this window
# wide. The box is cut into 12 stretches (FAINT_LINE_SEGMENTS). In at
# least SEAM_MIN_STRETCHES of them the line must stand out from the
# picture on both sides by SEAM_MIN_LEVELS, and by SEAM_FACTOR times what
# usually stands out in the picture. Tried on 49 downloaded photos as
# single 8x10 prints: thin lines in the pictures reached 15 levels by this
# measure. A gap of 0.5 mm between two prints gave 22 levels or more.
SEAM_WINDOW_MM = 2.0
SEAM_MIN_STRETCHES = 9
SEAM_MIN_LEVELS = 18.0
SEAM_FACTOR = 6.0
# A seam where two prints meet edge to edge is looked for in this many
# stretches along its length, and must show in each (see _pair_seam).
SEAM_SECTIONS = 6
# A seam fitted between two rounded corner openings (see _anchored_seam).
# Its limits come from what is measured on the scan: where the lid closes
# between two paper corners and how both paper edges move away from it
# (_corner_openings), the width of the lid at the two tips, and how often
# the pictures beside the seam show a ridge or step by chance
# (_fit_seam_between). The rest follow from GAP_FOLLOW_DRIFT_MM,
# GAP_BREAK_MM and SHADOW_MAX_MM.
# Along the seam, a ridge or a step must rise above SEAM_PEAK_LEVELS and
# SEAM_PEAK_FACTOR times the median of the same measure in the pictures
# beside it. The fitted line holds the points within SEAM_FIT_TOLERANCE_MM.
# Its ends move at most SEAM_TIP_MM from the tips.
SEAM_PEAK_LEVELS = 8.0
SEAM_PEAK_FACTOR = 1.5
SEAM_FIT_TOLERANCE_MM = 0.6
SEAM_TIP_MM = 0.35
# A fitted seam sets a side of a print when both of its ends lie within
# SEAM_SIDE_DEPTH_MM of that side, across it, and within twice that of the
# corners, along it (see _seam_side).
SEAM_SIDE_DEPTH_MM = 4.0
# Halving and doubling SEAM_PEAK_LEVELS, SEAM_TIP_MM and
# SEAM_SIDE_DEPTH_MM on the seam sets of tools/check_packed.py hardly
# changes the results (see DESIGN.md, "Gaps between prints that lie close
# together").
# Where such a seam crosses a picture that seems to run on across it, the
# picture must run on along most of the seam: this share (in percent) of
# its length (see _same_picture, everywhere).
SEAM_SAME_PERCENTILE = 90.0
# A region this close to the scan border (working-copy pixels) touches it.
BORDER_TOUCH_PX = 2

# Full-resolution edge search: how far outside and inside the rough side the
# program looks for the real paper edge. The inward distance is 5 mm, for a
# rough side that a speck or shadow next to the photo pushed out.
SEARCH_OUT_INCHES = 0.07
SEARCH_IN_INCHES = 0.2
# Second search, further out: from SEARCH_OUT_INCHES to this distance
# outside the rough side. A pale sky or white border that looks like the
# lid can cut the rough side short, and the size check only sees a cut of
# more than 8% (8 to 10 mm on the short side of a print). A line found out
# here is taken as the paper edge only when it is parallel to the photo
# and runs along at least FAR_MIN_SIDE_FRACTION of the side.
SEARCH_FAR_INCHES = 0.4
FAR_MIN_SIDE_FRACTION = 0.5
# When the far search moved some sides but not all, the photo is doubtful
# if it is still more than this much short of its print size across a side
# that was not moved, or if it is close to no print size. The same pale
# edge may be cut off on the other sides.
FAR_SHORT_MM = 2.5
# The far search stays this many pixels away from the edge found close by
# and from every other region. A JPEG file leaves faint ripples up to 16
# pixels away from a strong edge, and they would pass for a faint line.
RIPPLE_PX = 18
# Part of each side, at both ends, that is left out of the edge search.
CORNER_SKIP_FRACTION = 0.05
# Number of places along one side where the edge position is measured.
EDGE_SAMPLES_PER_SIDE = 96
# Smallest brightness change (levels per pixel of a 300 dpi scan) that counts
# as an edge at full resolution.
EDGE_MIN_GRADIENT = 2.5
# The edge threshold is at least this many times the noise next to the photo.
EDGE_NOISE_FACTOR = 6.0
# The shadow next to a print is at most this wide. The paper edge is the
# strongest change within this distance of the first change found.
SHADOW_MAX_MM = 1.0
# Where the scan gets lighter again right behind a shadow, the shadow has
# ended and the paper starts. A rise counts as the end of a shadow when it
# brings back at least this share of the brightness lost between the lid
# and the darkest place of the dip. Old paper is duller than a lid, so not
# all of it comes back.
RIM_RECOVER_SHARE = 0.3
# A shadow on the lid keeps at least this share of the lid's brightness,
# because a scanner lights the glass from more than one direction. The
# darkest shadows in real scans kept 35% and 47%. Anything darker in front
# of the rise is a dark line of the picture, and the rise behind it is not
# the paper edge.
RIM_SHADOW_MIN_SHARE = 0.2
# The rise behind a shadow counts from this share of the edge threshold.
# It may be weak, because the darkening before it is already clear.
RIM_RISE_FACTOR = 0.5
# The ends of the shadow give the paper edge of a side when at least this
# share of the measured places show one, on one straight line, and that
# line is parallel to the line where the shadow starts. The picture
# decides how many places show it. A dark line in the picture, close to
# its edge, also looks like a dip with a rise behind it, but such a line
# is seldom parallel to the paper edge to a part of a pixel.
RIM_MIN_SIDE_FRACTION = 0.2
# The strongest changes of a side lie on one clean line when at least this
# share of them does. The ends of the shadow may then move the side out,
# but not in. With fewer, the strongest changes jump between two lines
# (the shadow and the inner end of a pale rim) and the ends decide.
RIM_CLEAN_LINE_SHARE = 0.7
# A wavy edge, as old prints with a deckle cut have. All of these hold:
# - The edge is clear at WAVY_MIN_COVER of the measured places or more.
# - Fewer than WAVY_MAX_STRAIGHT of the places lie on one straight line,
#   and fewer than WAVY_MAX_TWO_LINES on two straight lines together. Two
#   lines are a straight edge with a second line next to it: a shadow, the
#   glare of the lamp, or the inner end of a pale rim.
# - At least WAVY_MIN_COVER of the places lie in a band WAVY_BAND_MM wide.
# - Inside that band they are spread over WAVY_MIN_SPREAD_MM or more, and
#   over WAVY_MIN_SPREAD_PX pixels or more (from the 10th to the 90th of
#   100 places in order).
# - The edge is clearer than WAVY_EDGE_FACTOR times the edge threshold at
#   the usual place.
# The numbers come from real scans at 1200 dpi. Wavy edges had 30 to 53%
# of their places on one line, 25 to 81% on two, and a spread of 0.54 to
# 0.93 mm (26 to 44 pixels). Straight edges of modern prints had 90% or
# more on one line. One of them had 56% on one line and 97% on two, 0.35
# mm apart, from the glare of the lamp. On fake scans at 150 to 300 dpi
# the places of a straight edge spread over up to 11 pixels, because of
# JPEG ripples and lines in the picture. That is as many millimeters as a
# wavy edge has, which is why the spread is also asked for in pixels. So
# a wavy edge is only known as one from about 600 dpi up.
# The side is then measured again at WAVY_SAMPLES places, and the box side
# is put at the outermost of them but one, plus WAVY_MARGIN_MM. One place
# is left out so that a dust speck does not move the side, so the tip of
# one wave can reach a part of a millimeter past the box. A straight side
# that is taken for a wavy one loses nothing: its box side lies a little
# further out.
WAVY_MIN_COVER = 0.8
WAVY_MAX_STRAIGHT = 0.6
WAVY_MAX_TWO_LINES = 0.9
WAVY_BAND_MM = 2.0
WAVY_MIN_SPREAD_MM = 0.5
WAVY_MIN_SPREAD_PX = 16.0
WAVY_EDGE_FACTOR = 1.5
WAVY_SAMPLES = 384
WAVY_MARGIN_MM = 0.15
# The edge search stays this far away from every other region.
NEIGHBOR_KEEP_OFF_MM = 0.5
# Edge points further than this from the fitted line are ignored
# (pixels of a 300 dpi scan).
LINE_INLIER_PX = 1.5
# A side needs at least this share of its measured places on one line.
MIN_SIDE_INLIER_FRACTION = 0.3
# When the usual fit finds no such line, a second fit tries this many
# slopes up to VOTE_MAX_SLOPE (as a tangent, about 0.7 degrees) and takes
# the line that the most places lie on. It finds a paper edge that shows
# along a part of the side only, where the picture has lid-colored patches
# at its edge.
VOTE_MAX_SLOPE = 0.012
VOTE_SLOPES = 13
# A side counts as not found when this share of its measured places shows
# an edge further out than the fitted line, by more than the width of a
# shadow. The photo may then reach further out than the line. JPEG ripples
# of the fitted edge do not count (see RIPPLE_PX and RIPPLE_RATIO).
MAX_OUTSIDE_FRACTION = 0.15
# The four sides of a photo are parallel or at right angles. Sides whose
# measured tilts lie within this many degrees of each other agree. A side
# that disagrees followed something else (a shadow, a line in the picture)
# and is not used.
SIDE_ANGLE_TOLERANCE = 0.3
SIDE_NAMES = ("top", "bottom", "left", "right")
# A side that disagrees gets a second search, for a line parallel to the
# sides that agree. Such a line must show as a sharp change at this share
# of the measured places.
PARALLEL_MIN_SIDE_FRACTION = 0.7
# In that second search, a line this many times stronger than the outermost
# line, and at most RIPPLE_PX further in, is taken instead: the outermost
# line is then a JPEG ripple of the stronger one.
RIPPLE_RATIO = 5.0
# A JPEG ripple is a faint wave on the lid. The lid has the same
# brightness on both sides of it. Where the brightness between a weak
# outer line and a strong inner line differs from the lid by this many
# levels or more, the outer line is a real edge: the paper edge of a print
# with a pale rim, or the start of a wide shadow. It is then not passed
# over for the stronger line.
RIPPLE_BAND_LEVELS = 4.0

# Check for a faint line outside the photo, on a light background. Such a
# line is the paper edge of a white border that looked the same as the lid.
FAINT_LINE_NEAR_MM = 1.3
# A JPEG file leaves faint ripples next to a strong edge, and they run
# parallel to the photo just like a border would. JPEG stores brightness
# in blocks of 8 pixels and color in blocks of 16 pixels. A ripple stays
# inside the block that holds the edge, and the edge itself is a pixel or
# two wide. So ripples of the brightness end FAINT_LINE_NEAR_PX pixels
# from the photo and ripples of the color end RIPPLE_PX pixels from it.
# These are pixel counts of the file format. They do not grow with the
# resolution.
# The check starts at least FAINT_LINE_NEAR_PX pixels outside the photo.
# From there up to RIPPLE_PX pixels a line counts only when every color
# channel shows it at the same place and in the same direction, as the
# shadow of a paper edge does. A ripple of the color moves the channels
# apart. A gray scan has no color blocks, so there every line counts.
FAINT_LINE_NEAR_PX = 10
FAINT_LINE_FAR_INCHES = 0.5
FAINT_LINE_SEGMENTS = 12
FAINT_LINE_WINDOW_MM = 2.5
FAINT_LINE_MIN_LEVELS = 0.8
FAINT_LINE_SIGMAS = 6.0
FAINT_LINE_MIN_SIDES = 2
# A step in the lid is measured over the window and over this part of it.
FAINT_LINE_STEP_PARTS = 3
# A step counts from this many levels. A file with 8 bits stores a slow
# change of the lid as stairs of one level, and each stair is a sharp step.
FAINT_STEP_MIN_LEVELS = 1.5
# A faint line outside one side is enough when the photo is also more than
# this much short of its print size in that direction.
FAINT_LINE_SHORT_MM = 1.0
# Other photos and objects are kept out of the faint-line check, with this
# much room around them.
FAINT_LINE_KEEP_OFF_MM = 1.5

# Check for something lying against a photo. It runs when the photo is more
# than EXTRA_MIN_MM larger than its print size in one direction. The
# program then looks for a straight line inside the photo where the print
# size would end, give or take EXTRA_LINE_TOLERANCE_MM.
EXTRA_MIN_MM = 1.5
EXTRA_LINE_TOLERANCE_MM = 1.0

# Check for a print that was cut short. It runs when the box has the size
# of a print in one direction and is short in the other. The prints it
# knows are 4x6 and 5x7 inches and the metric sizes 10x15 and 13x18 cm,
# which are 1.6 to 3 mm away from the inch sizes. Each entry: name, short
# side and long side in inches.
CUT_PRINT_SIZES = (
    ("4x6", 4.0, 6.0),
    ("5x7", 5.0, 7.0),
    ("10x15 cm", 10.0 / 2.54, 15.0 / 2.54),
    ("13x18 cm", 13.0 / 2.54, 18.0 / 2.54),
)
# The sides are measured to about 0.1 mm, and a lab cuts its prints to
# within about 1 mm of the nominal size. So a side within PRINT_MATCH_MM
# of the print size counts as that size, and a side more than CUT_MIN_MM
# short counts as short. The second number is larger, so that a print
# which is 1 mm small in both directions is left alone.
PRINT_MATCH_MM = 1.0
CUT_MIN_MM = 1.5
# A box that kept less than this share of the print side is not looked at.
# A pale sky can fill a third of a picture and more.
CUT_MAX_SHARE = 0.5
# Other print sizes, short side first, in inches. A box of such a size
# (both sides within PRINT_MATCH_MM) that is more than CUT_MAX_INCHES short
# of a larger print is taken to be that other print and is not looked at.
# On a dark background, where no shadow line can prove a paper edge, only
# a box of such a size passes as a whole print of another size.
OTHER_PRINT_SIZES_INCHES = (
    (2.5, 3.5), (3.0, 4.0), (3.5, 3.5), (3.5, 5.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0),
    (9.0 / 2.54, 13.0 / 2.54),
)
CUT_MAX_INCHES = 1.25
# More sizes that the check for a cut print knows on a light background,
# short side first, in inches.
MORE_PRINT_SIZES_INCHES = ((3.0, 5.0), (8.0, 10.0))
# A print size is also learned from the scan itself. People scan stacks of
# one size. When this many other prints on the scan have one and the same
# size (both sides within PRINT_MATCH_MM), a box that has that size in one
# direction and is short in the other is checked like a box that is short
# of a listed size.
LEARNED_SIZE_MIN_PRINTS = 2
# Check for a side that ends inside lid-colored paper, for a print of any
# size. A line outside a side that has no shadow of its own is the paper
# edge of this print when it stops where the print stops. The line is
# looked at beyond both corners of the side: from FREE_END_GAP_MM past the
# corner, which is clear of the shadow of the neighboring side, over a
# length of FREE_END_REACH_MM.
FREE_END_GAP_MM = 1.5
FREE_END_REACH_MM = 4.0
# The line must show in at least FREE_LINE_SHARE of up to
# FREE_LINE_STRETCHES stretches of that length along the side. Without
# that, there is no line to follow past the corners, and only a
# neighboring paper edge that runs on can show that the side is cut.
FREE_LINE_STRETCHES = 8
FREE_LINE_SHARE = 0.7
# The rule leaves a line alone when another print lies within this
# distance beyond it. The line may then be the paper edge of that print,
# whose white border is not part of its region. A white border is rarely
# wider than this.
FREE_CLEAR_MM = 10.0
# The lid is searched at full resolution up to this distance from the
# side, which covers a white border. Further out it is searched on a copy
# of the scan at FREE_FAR_DPI, which is enough to see a line and takes a
# fraction of the time.
FREE_NEAR_MM = 6.0
FREE_FAR_DPI = 150.0
# A shadow wider than SHADOW_MAX_MM can end in a slope that looks like a
# line on the lid (see _shadow_start). The shadow counts when it is
# darker than the lid beyond the line by at least FREE_SHADOW_SIGMAS
# times the noise of the lid, and has lost at least FREE_SHADOW_FALL of
# that depth at the line. A side that lies closer than FREE_STEP_MIN_MM
# to the paper edge where the shadow starts is left where it is. That is
# within the blur of the edge.
FREE_SHADOW_SIGMAS = 4.0
FREE_SHADOW_FALL = 0.5
FREE_STEP_MIN_MM = 0.3
# The fade is judged up to this distance before the line, so that the
# blurred step of a real paper edge at the line does not count as one.
FREE_LINE_MARGIN_MM = 0.5
# A shadow has no step. It counts as one when nowhere does it get lighter
# by more than FREE_SHADOW_STEP of its depth within FREE_STEP_WIDTH_MM,
# which is the blur of a paper edge.
FREE_STEP_WIDTH_MM = 0.2
FREE_SHADOW_STEP = 0.5
# Check of the white border. A white border has the same width on every
# side of a print. Its width is measured on each side of the box: the
# distance from the side to the first straight line inside the box that
# runs parallel to it, with plain paper in between. The line is looked for
# between these two distances, along the middle BORDER_SIDE_SHARE of the
# side (the ends of the side lie in the borders of the neighboring sides).
BORDER_MIN_MM = 1.0
BORDER_MAX_MM = 12.0
BORDER_SIDE_SHARE = 0.6
# The paper between the side and the line is plain when at most this
# share of the places along the side shows a sharp change there.
BORDER_PLAIN_SHARE = 0.2
# Two sides have the same border when their widths differ by less than
# this. A lab cuts a print to about half a millimeter.
BORDER_MATCH_MM = 0.6
# A side shows no border at all when the strip inside it, as deep as the
# border of the other sides, is not paper: fewer than BORDER_BARE_SHARE of
# its places have the color of the border paper on the other sides. The
# color may differ by BORDER_PAPER_LEVELS, or by three times the spread of
# the paper on those sides when that is more. A side where the strip is
# paper, but no line ends it, has a border whose end does not show (a
# pale sky reaches it), and is left alone.
BORDER_BARE_SHARE = 0.5
BORDER_PAPER_LEVELS = 4.0
# A side that could not be measured counts as the cut side only when the
# opposite side is a straight paper edge along at least this share of its
# places. A band of the picture that ends in a wavy or slanted line gives
# fewer.
CUT_STRAIGHT_SHARE = 0.8
# Such a side must also show no strong edge of its own: a change of
# CUT_STRONG_FACTOR times the edge threshold, on one straight line, at
# CUT_PARTIAL_SHARE of its places or more. A paper edge with lid-colored
# patches in front of it shows one. A picture that fades into the lid
# color does not.
CUT_STRONG_FACTOR = 3.0
CUT_PARTIAL_SHARE = 0.15
CUT_PARTIAL_IN_MM = 1.5
# A large print is not accepted when its box lies within this distance of
# all four scan borders. Dark bars along all four scan edges can be taken
# for the background, and the whole lid then looks like one large print.
BIG_PRINT_FRAME_MM = 10.0
# The gap between two prints shows the background. A line that is lighter
# than a light lid, or lighter than both the picture around it and a dark
# background, by more than this many levels is part of a picture.
SEAM_LID_MARGIN_LEVELS = 10.0
# A strip at a corner is cut into pieces at least this long (pixels), up
# to CUT_CORNER_PIECES of them. The median over the pieces is used, so a
# dust speck in one piece does not look like a line.
CUT_CORNER_PIECE_PX = 4
CUT_CORNER_PIECES = 8
# A line found outside the box counts as the missing paper edge when it
# lies within this distance of the place the print size gives.
CUT_LINE_TOLERANCE_MM = 1.0
# The lid outside a side is looked at from this distance on. Closer in
# lies the shadow of the side itself.
CUT_NEAR_MM = 1.3
# Window for telling a narrow line from the slow changes of the lid.
CUT_WINDOW_MM = 2.5
# A paper edge that runs on past a corner is looked for in a strip this
# far to either side of it. The strip starts SHADOW_MAX_MM beyond the
# corner and ends CUT_CORNER_END_MM before the place where the print
# would end. It must be at least CUT_CORNER_MIN_MM long, so a box less
# than about 2 mm short cannot be checked this way.
CUT_CORNER_REACH_MM = 3.0
CUT_CORNER_WINDOW_MM = 1.5
CUT_CORNER_MIN_MM = 0.7
CUT_CORNER_END_MM = 0.2
# The shadow next to a paper edge is measured between these distances
# outside the edge, and compared with the lid further out. A blurred edge
# also darkens the lid next to it, but it lightens the paper just inside
# by the same amount. So that amount, measured at the same distances
# inside the edge, is taken off.
SHADOW_FOOT_FROM_MM = 0.15
SHADOW_FOOT_DEPTH_MM = 0.25
SHADOW_REFERENCE_FROM_MM = 1.2
SHADOW_REFERENCE_TO_MM = 3.0
# A side has a shadow when what is left is this many levels, and this
# share of the brightness step at the edge.
SHADOW_MIN_LEVELS = 1.5
SHADOW_MIN_SHARE = 0.03
# A paper edge is sharp: the brightness changes within SHARP_NEAR_MM of
# the side by SHARP_FACTOR times what it usually changes per pixel over the
# next SHARP_INSIDE_MM of the picture. A picture that fades into the color
# of the background changes as much inside as at the place where the side
# was found, so that side is not taken for a real paper edge.
SHARP_NEAR_MM = 0.4
SHARP_INSIDE_MM = 2.0
SHARP_FACTOR = 4.0
SHARP_MIN_LEVELS = 0.25

# The empty-area model. The bare background looks the same everywhere, so
# it can be tested much more strictly than one pixel at a time. The model
# holds what the background looks like: its color at each place (it changes
# slowly across a scan), its color cast (the differences between the
# channels) and its texture (how much a pixel differs from its neighbors),
# each with the spread that areas of bare background show.
# The working copy is cut into cells of LID_CELL_PX pixels (1 mm). Cells
# are grouped into coarse cells of LID_COARSE_CELLS x LID_COARSE_CELLS
# cells (4 mm), which are used to follow the slow change of the background.
LID_CELL_PX = 4
LID_COARSE_CELLS = 4
# The background color at a place is read from a flat surface fitted to
# the empty coarse cells up to this many coarse cells away (12 mm).
LID_FIT_REACH = 3
# A fit needs at least this many empty coarse cells.
LID_FIT_MIN_CELLS = 6
# The fitted surface may tilt as much as the background does along the
# band, and at least this much per coarse cell: brightness and color in
# levels, texture as a share of the texture of the background.
LID_MIN_TILT = 0.1
LID_MIN_TILT_SHARE = 0.03
# An area is not empty when it differs from the model by more than
# LID_SIGMAS times the spread that bare background shows for areas of the
# same size. The spread is measured on the background itself, so it holds
# what the scanner and a JPEG file do to neighboring pixels.
LID_SIGMAS = 5.0
# The spread is at least the 99th of 100 values divided by this number.
# For plain noise that is the same as the usual spread. A JPEG file with
# strong compression stores the background in stairs, which gives a few
# large values, and the limit then follows those.
LID_TAIL_FACTOR = 2.58
# Smallest differences that count, whatever the spread: brightness and
# color cast in levels, texture in levels and as a share of the texture
# of the background. A scan with a clipped white lid has no spread at all.
LID_MIN_LEVELS = 0.4
LID_MIN_CAST = 0.3
LID_MIN_TEXTURE = 0.06
LID_MIN_TEXTURE_SHARE = 0.15
# The fine texture is measured at about this resolution (dots per inch).
# A scan with more is made smaller first. Film grain and paper texture
# show at this size, and the cost stays the same for large scans.
LID_TEXTURE_DPI = 300.0
# The model changes the regions only when it adds at least this many
# cells that do not lie right next to a region.
LID_MIN_NEW_CELLS = 12

# Side search with the model, at full resolution. The scan is averaged
# along a side, which gives one value per distance from the side for the
# brightness, the color cast and the texture. The paper edge is the
# place where these values stop matching the background further out: a
# sharp step with a different level on the photo side of it.
# A step is measured over AREA_STEP_MM on each side of a place. Each
# side is read at the place itself, along a straight line through its
# values. A slow change gives the same value from both sides and cancels
# out, a step does not. The band next to a side may be shallower than
# that, down to half of it.
AREA_STEP_MM = 1.25
# A step counts from AREA_SIGMAS times the spread of the step values
# along the same curve, and from these heights: brightness and color cast
# in levels, texture as a share of the texture of the background.
AREA_SIGMAS = 6.0
AREA_MIN_LEVELS = 0.35
AREA_MIN_CAST = 0.25
AREA_MIN_TEXTURE_SHARE = 0.08
# The level on the photo side of the step must differ from the background
# by at least this share of the step, over the long stretch. A thin line
# on the lid (a scratch, a hair) has the same lid on both sides.
AREA_PLATEAU_SHARE = 0.6
# The step itself must make up at least this share of the difference
# between the two levels. On a real lid the color can shift by a level
# over a millimeter or two next to a print, with no edge in between.
AREA_SHARP_SHARE = 0.5
# Between the side and the step, at least this share of the distances
# must differ from the background beyond the step.
AREA_BAND_SHARE = 0.7
# The search starts this far outside a side that was measured, and at
# least RIPPLE_PX pixels outside it. Closer in lie the shadow of the side
# and the ripples that a JPEG file leaves next to a strong edge.
AREA_NEAR_MM = 1.3
# A side that was not measured is looked for from this far inside its
# rough position.
AREA_INSIDE_MM = 3.0
# Beyond the region that the model found, the search goes on this far.
AREA_BEYOND_MM = 2.0
# On a light lid a print casts a shadow outside its paper edge. It is
# darkest at the paper and gets lighter going out. A band that the empty-area
# model finds outside a measured side is taken for that shadow, and the side
# stays, when the strip from BAND_SHADOW_START_MM out to the band is darker than
# the lid by BAND_SHADOW_MIN_LEVELS or more and by BAND_SHADOW_RATIO times as much as
# the band itself. A pale band of the print has about the same brightness
# in both places.
BAND_SHADOW_START_MM = 0.4
BAND_SHADOW_MIN_LEVELS = 2.0
BAND_SHADOW_RATIO = 1.5

# A step beside a print is compared with the steps that bare lid of the
# same scan shows. The same curves are measured on up to AREA_CONTROL_STRIPS
# strips of bare lid that have the size and direction of the strip beside
# the side. A step counts only when it is larger than every step on those
# strips. With fewer than AREA_CONTROL_MIN strips there is nothing to
# compare with, and a side stays where it is.
AREA_CONTROL_STRIPS = 12
AREA_CONTROL_MIN = 3

MM_PER_INCH = 25.4

# ---------------------------------------------------------------------------
# Fixed texts for warnings and doubts.
# ---------------------------------------------------------------------------

WARN_TILT = "tilt over 20 degrees"
WARN_SIZE = "size is not close to 4x6 or 5x7"
WARN_RATIO = (
    "sides are not in the ratio of a 4x6 or 5x7 print, one side may be cut "
    "short or reach too far"
)
WARN_SIZE_SKIPPED = "size check skipped, resolution unknown"
# A side with a wavy cut. The text names the side or sides.
WARN_WAVY = "wavy edge ({side}), the box follows its outermost points"
# A side that looked like the lid was moved out. The text names the side
# (or both sides) and the print size.
WARN_EXTENDED = (
    "the {side} edge looks like the lid, the box was extended there to the "
    "{size} print size"
)

DOUBT_NO_PHOTO = "no photo found"
# What to do about a white border that looks the same as a light lid.
ADVICE_DARK_SHEET = "scan again with a dark sheet behind the photos"

DOUBT_NOT_RECTANGLE = "region is not close to a rectangle, two photos may touch"
# On a light background, for a region no bigger than one photo. The usual
# cause there is a white border that was found only in part.
DOUBT_NOT_RECTANGLE_LIGHT = (
    "region is not close to a rectangle, two photos may touch or a white "
    f"border looks the same as the lid ({ADVICE_DARK_SHEET})"
)
# On a dark background, for a region no bigger than one photo. The usual
# cause there is a dark part of the picture at the photo's edge.
DOUBT_NOT_RECTANGLE_DARK = (
    "region is not close to a rectangle, two photos may touch or a dark part "
    "of the photo looks the same as the background (scan again on a light "
    "background)"
)
DOUBT_TOUCHES_BORDER = "photo touches the border of the scan"
DOUBT_CUT_CROSSES = (
    "the line that separates this photo from the next one crosses a picture, "
    "the photos may touch"
)
DOUBT_PRINT_ASPECT = "the long side is at least twice the short side, check that this is one whole print"
DOUBT_TOO_BIG = "region is far bigger than 5x7, two photos may be joined"
DOUBT_ENCLOSED_LID = (
    "several gaps meet a patch of scanner lid inside this region, photos may be joined"
)
# A straight line or strip of lid crosses a region that otherwise looks
# like one photo, and the scan does not show whether it is a gap between
# two prints.
DOUBT_GAP_INSIDE = (
    "a straight line crosses this photo from side to side, it may be two "
    "photos that lie against each other"
)
# The region was cut along such a line.
DOUBT_MAY_BE_ONE = (
    "this photo was separated from the next one along a straight line, the "
    "two may be parts of one photo"
)
DOUBT_INFERRED_LAYOUT = (
    "the crop positions follow the three-landscape, two-portrait arrangement, "
    "some photo edges have no visible gap"
)
# A photo that the line of such a cut, carried on, crosses from side to side.
DOUBT_CUT_RUNS_ON = (
    "the line that separates the two photos next to this one runs on across it, "
    "it may be two photos that lie against each other"
)
# A corner of the box is bare lid (see _lid_notch).
DOUBT_LID_CORNER = (
    "a corner of this photo is bare scanner lid, it may be two photos that lie side by side"
)
# Used in place of DOUBT_TOO_BIG when the resolution is unknown.
DOUBT_TOO_BIG_NO_DPI = (
    "region covers a large part of the scan, two photos may be joined "
    "(use --dpi for an exact size check)"
)
DOUBT_FAINT_BORDER = (
    "faint line outside the photo edge, a white border may be cut off "
    f"({ADVICE_DARK_SHEET})"
)
DOUBT_EDGE_NOT_MEASURED = "a photo edge could not be measured, the crop may be off"
# A side that looked like the lid was moved out to a paper edge that was
# found further out. The text names the side or sides.
WARN_EXTENDED_LINE = (
    "the {side} edge looks like the lid, the box was extended there to a "
    "paper edge found further out"
)
# A box that had the size of a whole print was extended to a larger print
# size. The text names the side and the size.
DOUBT_EXTENDED_NO_EDGE = (
    "the {side} edge looks like the lid and the box was extended there to the "
    "{size} print size, but it had the size of a smaller print, the photo may be smaller"
)
# A side that lost its white border was moved out by the border width of
# the other sides. The text names the side or sides.
WARN_EXTENDED_BORDER = (
    "the white border was not found on the {side} side, the box was extended "
    "there by the border width of the other sides"
)
# One side followed a line that is not parallel to the other sides. The
# text names the side: top, bottom, left or right.
DOUBT_SIDE_DROPPED = (
    "the {side} edge is not parallel to the other edges and was not used, "
    "the crop may be off on that side"
)
# No two sides agree, so the tilt could not be corrected.
DOUBT_TILT_NOT_MEASURED = (
    "the photo edges disagree about the tilt, the tilt comes from the rough "
    "outline and the crop may be off"
)
# The far search moved some sides out and the photo is still not full size.
DOUBT_EDGE_PARTLY_FOUND_LIGHT = (
    "the photo edge was found further out on some sides only, a white "
    f"border may be cut off on the other sides ({ADVICE_DARK_SHEET})"
)
DOUBT_EDGE_PARTLY_FOUND_DARK = (
    "the photo edge was found further out on some sides only, a dark part "
    "of the photo may be cut off on the other sides (scan again on a light "
    "background)"
)
# The photo is larger than its print size and the real paper edge seems to
# run inside the crop. The text names the side.
DOUBT_EXTRA_STRIP = (
    "the {side} edge may be too far out, something may lie against the "
    "photo on that side"
)
# The box has the size of a print in one direction only, and the scan does
# not show which of the two other sides is cut. The text names the print
# size and the two sides.
DOUBT_CUT_SHORT = (
    "the photo is smaller than a {size} print in one direction, it may be "
    "cut short on the {first} or {second} side"
)
# The box is a little smaller than a print in both directions, and the
# scan does not show four real paper edges. The text names the print size.
DOUBT_CUT_SHORT_BOTH = (
    "the photo is smaller than a {size} print in both directions, it may be "
    "cut short on two sides"
)
# A region too small to be a photo lies beside one side of a photo. It may
# be the rest of that print beyond a lid-colored stripe or band of its
# picture. The text names the side.
DOUBT_PIECE_LEFT_OUT = (
    "something beside the {side} was left out as too small, it may be "
    "a part of this photo"
)
# The box of one photo holds the middle of another photo: a region ran
# between the prints, so the lid color was likely misread.
DOUBT_PHOTOS_INSIDE = (
    "a photo box holds another photo, the background color may be misread "
    "and photos may be cut short"
)
# Regions too small to be photos lie close together and are as large as a
# photo together: a print whose picture is cut into pieces by lid-colored
# lines, such as a collage or a fence.
DOUBT_PIECES_LEFT_OUT = (
    "small pieces that lie together and are as large as a photo were left "
    "out, a photo may be missing"
)
# The gaps showed that the band along the scan edges is a picture, and a
# stretch of that picture at the scan edge lies in no photo (see
# _picture_left_at_edge).
DOUBT_EDGE_PICTURE_LEFT = (
    "the scan edge shows a picture outside every photo, a part of a photo "
    "may be cut off or a photo may be missing"
)



# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _level_scale(pixels: np.ndarray) -> float:
    """Return the factor that brings pixel values to the 0..255 range."""
    return 1.0 / 257.0 if pixels.dtype == np.uint16 else 1.0


def _normalize_rect(points: np.ndarray) -> tuple[tuple[float, float], float, float, float]:
    """Turn 4 rectangle corners into (center, width, height, angle).

    The angle is in [-45, 45] and width is the side that ends up horizontal.
    """
    center = points.mean(axis=0)
    e1 = points[1] - points[0]
    e2 = points[2] - points[1]
    len1, len2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    ang = math.degrees(math.atan2(e1[1], e1[0])) % 180.0
    if ang < 45.0:
        width, height, angle = len1, len2, ang
    elif ang >= 135.0:
        width, height, angle = len1, len2, ang - 180.0
    else:
        width, height, angle = len2, len1, ang - 90.0
    return (float(center[0]), float(center[1])), width, height, angle


def _channel_max(image: np.ndarray) -> np.ndarray:
    """image.max(axis=-1), the same values, made faster.

    NumPy is slow when it reduces a last axis of three colors. Taking the
    larger of the channels one at a time gives the same result, because
    the largest of some numbers does not depend on the order.
    """
    if image.shape[-1] == 1:
        return image[..., 0].copy()
    out = np.maximum(image[..., 0], image[..., 1])
    for c in range(2, image.shape[-1]):
        np.maximum(out, image[..., c], out=out)
    return out


def _channel_mean(image: np.ndarray) -> np.ndarray:
    """image.mean(axis=-1), the same values to the last bit, made faster.

    For a float image whose channels are the last axis in memory, NumPy
    adds the channels in their order and then divides by their count.
    The same sum and division are done here one channel at a time. Any
    other image goes to NumPy.
    """
    if not (image.ndim >= 2 and image.dtype in (np.float32, np.float64)
            and image.flags.c_contiguous and 1 <= image.shape[-1] <= 4):
        return image.mean(axis=-1)
    out = image[..., 0] + image[..., 1] if image.shape[-1] > 1 else image[..., 0].copy()
    for c in range(2, image.shape[-1]):
        out += image[..., c]
    return np.true_divide(out, np.intp(image.shape[-1]), out=out, casting="unsafe")


def _stretch_sums(block: np.ndarray) -> np.ndarray:
    """block.sum(axis=2) of a (rows, stretches, length, channels) block, made faster.

    With two or more channels as the last axis, NumPy adds the places of
    a stretch one after the other. So does this, a place at a time, with
    the same values to the last bit. Any other block goes to NumPy.
    """
    if (block.ndim != 4 or block.shape[3] < 2 or block.shape[2] < 2
            or block.dtype not in (np.float32, np.float64)):
        return block.sum(axis=2)
    out = block[:, :, 0] + block[:, :, 1]
    for j in range(2, block.shape[2]):
        out += block[:, :, j]
    return out


def _sample_strip(image: np.ndarray, origin, along, across, length: int, t0: int, t1: int,
                  interp: int = cv2.INTER_LINEAR, scale=(1.0, 1.0),
                  border_value=None) -> np.ndarray | None:
    """Cut a straightened strip out of an image.

    The strip has `length` columns and t1 - t0 rows. The center of its pixel
    (column j, row i) lies at origin + (j + 0.5) * along + (t0 + i + 0.5) *
    across, in full-resolution model coordinates. `scale` converts those
    coordinates to the coordinates of `image` (used for the working copy).
    Outside the image the border pixels repeat, or border_value is used when
    it is given. Returns None when the strip is empty.
    """
    rows = t1 - t0
    if length < 1 or rows < 1:
        return None
    sx, sy = scale
    ox, oy = origin
    ax, ay = along
    nx, ny = across
    # Matrix from strip pixel index (j, i) to image pixel index.
    m = np.array([
        [ax * sx, nx * sx, (ox + 0.5 * ax + (t0 + 0.5) * nx) * sx - 0.5],
        [ay * sy, ny * sy, (oy + 0.5 * ay + (t0 + 0.5) * ny) * sy - 0.5],
    ], dtype=np.float64)
    # Only the part of the image under the strip is handed to OpenCV.
    ends = np.array([[0, 0, 1], [length, 0, 1], [length, rows, 1], [0, rows, 1]], dtype=np.float64)
    pts = ends @ m.T
    h, w = image.shape[:2]
    x0 = int(np.clip(math.floor(pts[:, 0].min()) - 2, 0, w - 1))
    x1 = int(np.clip(math.ceil(pts[:, 0].max()) + 3, x0 + 1, w))
    y0 = int(np.clip(math.floor(pts[:, 1].min()) - 2, 0, h - 1))
    y1 = int(np.clip(math.ceil(pts[:, 1].max()) + 3, y0 + 1, h))
    sub = np.ascontiguousarray(image[y0:y1, x0:x1])
    m[0, 2] -= x0
    m[1, 2] -= y0
    if border_value is None:
        return cv2.warpAffine(sub, m, (length, rows), flags=interp | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(sub, m, (length, rows), flags=interp | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def _fit_line(s: np.ndarray, t: np.ndarray, tol: float) -> tuple[float, float, np.ndarray] | None:
    """Fit t = a + b * s while ignoring points that lie off the line.

    Returns (a, b, mask of the points used) or None when too few points agree.
    """
    n = len(s)
    if n < 6:
        return None
    # Start from the median slope over pairs of points that are far apart.
    half = n // 2
    ds = s[half:] - s[:n - half]
    ok = np.abs(ds) > 1e-6
    if not ok.any():
        return None
    b = float(np.median((t[half:] - t[:n - half])[ok] / ds[ok]))
    a = float(np.median(t - b * s))
    inliers = np.abs(t - a - b * s) <= 2.0 * tol
    for _ in range(3):
        if inliers.sum() < 6:
            return None
        b, a = np.polyfit(s[inliers], t[inliers], 1)
        inliers = np.abs(t - a - b * s) <= tol
    if inliers.sum() < 6:
        return None
    return float(a), float(b), inliers


def _fit_line_by_votes(s: np.ndarray, t: np.ndarray, tol: float
                       ) -> tuple[float, float, np.ndarray] | None:
    """Fit t = a + b * s when fewer than half of the points lie on the line.

    _fit_line starts from medians, so it needs most of the points on the
    line. Here every slope up to about 0.7 degrees is tried, and for each
    the offset that the most points share. The best start is then refined
    the same way as in _fit_line. Returns (a, b, mask of the points used)
    or None.
    """
    if len(s) < 6:
        return None
    best_count, best_a, best_b = 0, 0.0, 0.0
    for b in np.linspace(-VOTE_MAX_SLOPE, VOTE_MAX_SLOPE, VOTE_SLOPES):
        offsets = np.sort(t - b * s)
        # Number of points within 2 * tol above each point.
        count = np.searchsorted(offsets, offsets + 2.0 * tol, side="right") - np.arange(len(s))
        k = int(np.argmax(count))
        if count[k] > best_count:
            best_count, best_a, best_b = int(count[k]), float(offsets[k] + tol), float(b)
    a, b = best_a, best_b
    inliers = np.abs(t - a - b * s) <= tol
    for _ in range(3):
        if inliers.sum() < 6 or np.ptp(s[inliers]) < 1e-6:
            return None
        b, a = np.polyfit(s[inliers], t[inliers], 1)
        inliers = np.abs(t - a - b * s) <= tol
    if inliers.sum() < 6:
        return None
    return float(a), float(b), inliers


# ---------------------------------------------------------------------------
# Pass 1: rough rectangles on the working copy
# ---------------------------------------------------------------------------


class _Region:
    """One rough region found on the working copy, in full-resolution units."""

    def __init__(self, label, center, width, height, angle, fill, touches, contour):
        self.label = label
        self.center = center
        self.width = width
        self.height = height
        self.angle = angle
        self.fill = fill
        self.touches = touches
        self.contour = contour  # (N, 2) outline points, full-resolution coordinates
        # Outline of the larger region that the empty-area model found
        # around this one, or None. The rectangle above then comes from
        # the pixel tests alone, which give sharper sides, and the model
        # says how far out the side search has to look.
        self.outer = None


def _work_dpi(nominal_dpi: float) -> float:
    """Resolution of the working copy that _working_copy makes.

    A scan with fewer dots per inch than WORK_DPI is not made larger, so
    its working copy keeps the scan's own resolution.
    """
    return min(WORK_DPI, nominal_dpi)


# Results that depend on the scan alone and that several steps of one
# detect_photos call need: the working copy, the lid band and the lid
# surface. Each is made once per call and kept here until the call ends
# (see _keeps_scan_results). Outside such a call nothing is kept.
_SCAN_RESULTS: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "photosplit_scan_results", default=None)


def _keeps_scan_results(function):
    """Let one call of function keep the results in _SCAN_RESULTS."""
    @functools.wraps(function)
    def run(*args, **kwargs):
        token = _SCAN_RESULTS.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _SCAN_RESULTS.reset(token)
    return run


def _kept(key: tuple, same, make):
    """A result kept for this detect_photos call, or a new one.

    key: names the step and the plain values it was given. same: a
    function that tells from the kept inputs whether they are this call's
    inputs (arrays are compared by identity or by value, so a new array
    never gets an old result). make: makes the inputs and the result,
    returning (inputs, result). The arrays of a kept result are made
    read-only, so no step can change what another step reads.
    """
    kept = _SCAN_RESULTS.get()
    if kept is None:
        return make()[1]
    for inputs, result in kept.get(key, ()):
        if same(inputs):
            return result
    inputs, result = make()
    for value in result if isinstance(result, tuple) else (result,):
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    kept.setdefault(key, []).append((inputs, result))
    return result


def _working_copy(pixels: np.ndarray, nominal_dpi: float) -> np.ndarray:
    """Return a small float32 copy, shape (h, w, channels), values 0..255.

    Within one detect_photos call the same copy comes back each time,
    read-only.
    """
    return _kept(("work", float(nominal_dpi)), lambda kept: kept is pixels,
                 lambda: (pixels, _make_working_copy(pixels, nominal_dpi)))


def _make_working_copy(pixels: np.ndarray, nominal_dpi: float) -> np.ndarray:
    h, w = pixels.shape[:2]
    scale = _work_dpi(nominal_dpi) / nominal_dpi
    ww, wh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    if (ww, wh) == (w, h):
        small = pixels
    else:
        small = cv2.resize(pixels, (ww, wh), interpolation=cv2.INTER_AREA)
    work = small.astype(np.float32) * _level_scale(pixels)
    if work.ndim == 2:
        work = work[:, :, None]
    return work


def _band_lines(work: np.ndarray, work_dpi: float) -> list[tuple[slice, slice]]:
    """Slices through the edge band, in top, bottom, left, right order at each depth."""
    h, w = work.shape[:2]
    px_per_mm = work_dpi / MM_PER_INCH
    last = max(2, min(int(round(LID_BAND_DEPTH_MM * px_per_mm)), min(h, w) // 4))
    first = min(int(round(LID_BAND_SKIP_MM * px_per_mm)), last - 1)
    lines = []
    for depth in range(first, last):
        lines += [(slice(depth, depth + 1), slice(None)),
                  (slice(h - 1 - depth, h - depth), slice(None)),
                  (slice(None), slice(depth, depth + 1)),
                  (slice(None), slice(w - 1 - depth, w - depth))]
    return lines


def _band_plane(work: np.ndarray, mask: np.ndarray, start: np.ndarray,
                min_span: float | None = None) -> np.ndarray | None:
    """Fit a plane per channel through the lid pixels of a mask.

    A white lid is often a little darker toward one side: the lamp is
    weaker there, or the lid does not lie flat. The plane follows that.

    start: the lid color. The first fit uses only the pixels of the mask
    close to that color, so a print that covers a part of the band does
    not pull the plane. Each further round uses the pixels close to the
    plane of the round before. So the fit spreads along a slope of the lid
    and stays off the prints.

    Returns the plane as an image of the size of work, or None when the
    mask holds too few lid pixels. The plane does not tilt in a direction
    in which the mask spans less than half of the scan, because the tilt
    is not known there, or less than min_span pixels when that is given.
    """
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    step = max(1, len(xs) // 20000)
    ys, xs = ys[::step], xs[::step]
    size = float(max(h, w))
    columns = [np.ones(len(xs), np.float32)]
    use_x = xs.max() - xs.min() >= (w / 2 if min_span is None else min_span)
    use_y = ys.max() - ys.min() >= (h / 2 if min_span is None else min_span)
    if use_x:
        columns.append((xs - w / 2.0) / size)
    if use_y:
        columns.append((ys - h / 2.0) / size)
    design = np.stack(columns, axis=1).astype(np.float32)
    values = work[ys, xs].astype(np.float32)
    keep = _channel_max(np.abs(values - start[None, :])) <= LID_GROUP_LEVELS
    coefficients = None
    for _ in range(LID_PLANE_ROUNDS):
        if keep.sum() < 50:
            break
        coefficients = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        off = _channel_max(np.abs(values - design @ coefficients))
        limit = max(LID_PLANE_OUTLIER * 1.4826 * float(np.median(off[keep])), 1.0)
        again = off <= limit
        if np.array_equal(again, keep):
            break
        keep = again
    if coefficients is None:
        return None
    # A plane that fits the lid no better than the one color is not used.
    # On a lid that is clipped to pure white in parts, the one color fits
    # most pixels exactly and a tilted plane fits none of them.
    flat = _channel_max(np.abs(values[keep] - start[None, :]))
    if float(np.median(off[keep])) >= float(np.median(flat)):
        return None
    plane = np.empty(work.shape, np.float32)
    # One row first, then every row from it: the same values, faster.
    plane[0] = coefficients[0][None, :]
    plane[1:] = plane[0]
    index = 1
    if use_x:
        ramp = ((np.arange(w, dtype=np.float32) - w / 2.0) / size)[None, :, None]
        plane += ramp * coefficients[index][None, None, :]
        index += 1
    if use_y:
        ramp = ((np.arange(h, dtype=np.float32) - h / 2.0) / size)[:, None, None]
        plane += ramp * coefficients[index][None, None, :]
    return plane


def _lid_band(work: np.ndarray,
              work_dpi: float = WORK_DPI) -> tuple[np.ndarray, float, np.ndarray]:
    """Find the bare background in the band along the four scan edges.

    The band is cut into lines of pixels that run along an edge, one line
    per pixel of depth and per edge. Each line gets its median color. A dark
    bar, a shadow strip, or a photo close to an edge changes the lines it
    covers, and the background is what is left: the largest group of lines
    with about the same color. The outermost lines are not looked at.

    When two groups are about as large, the count of lines does not
    decide: the background is the color that covers more of the scan.
    Dark prints that cover the top and the left scan edge give as many
    lines as the white lid at the bottom and the right.

    A light background may be darker toward one side. So a plane is
    fitted through the group (_band_plane), and the group becomes every
    line that lies close to that plane. A line then belongs to the
    background by its distance from the lid level at its own place.

    Returns (background color, spread of the background, mask of the
    pixels on the lines of the group). The color is the median over those
    pixels. The spread is measured around the plane, line by line, and the
    median line counts, so a line that a photo covers in part does not
    raise it and a slope of the lid does not raise it either.

    work_dpi: resolution of the working copy.
    """
    return _kept(("band", float(work_dpi)), lambda kept: kept is work,
                 lambda: (work, _measure_lid_band(work, work_dpi)))


def _measure_lid_band(work: np.ndarray,
                      work_dpi: float) -> tuple[np.ndarray, float, np.ndarray]:
    h, w = work.shape[:2]
    lines = _band_lines(work, work_dpi)
    channels = work.shape[2]
    colors = np.array([np.median(work[line].reshape(-1, channels), axis=0) for line in lines])
    apart = np.abs(colors[:, None, :] - colors[None, :, :]).max(axis=2)
    same = apart <= LID_GROUP_LEVELS
    sizes = same.sum(axis=1)
    first = int(np.argmax(sizes))
    group = same[first]
    # The largest group that shares no line with the first one.
    others = np.where(same[first], 0, (same & ~group[None, :]).sum(axis=1))
    second = int(np.argmax(others))
    if (others[second] >= LID_TIE_SHARE * sizes[first]
            and float(colors[second].mean()) >= DARK_BACKGROUND_LEVEL):
        # About as many lines on both sides. A white lid covers more of
        # the scan than dark prints that lie along two scan edges. The
        # switch is made toward a light color only: the white lid is the
        # usual case, and on a dark backing the order of the lines decides
        # as before.
        shares = [float((_channel_max(np.abs(work - colors[i][None, None, :]))
                         <= LID_GROUP_LEVELS).mean()) for i in (first, second)]
        if shares[1] > shares[0]:
            group = same[second]

    def mask_of(members: np.ndarray) -> np.ndarray:
        out = np.zeros((h, w), dtype=bool)
        for line, used in zip(lines, members):
            if used:
                out[line] = True
        return out

    mask = mask_of(group)
    color = np.median(work[mask], axis=0)
    # The lid is taken out of the band lines as one color or as a plane.
    # Only the lines are needed, so only they are computed.
    flat_color, flat_plane = color, None
    if float(color.mean()) >= DARK_BACKGROUND_LEVEL:
        plane = _band_plane(work, mask_of(np.ones(len(lines), bool)), color)
        if plane is not None:
            level = np.array([np.median((work[line] - plane[line]).reshape(-1, channels), axis=0)
                              for line in lines])
            near = np.abs(level).max(axis=1) <= LID_GROUP_LEVELS
            # A plane that loses lines does not describe the lid.
            if near.sum() >= group.sum():
                group, flat_plane = near, plane
                mask = mask_of(group)
        color = np.median(work[mask], axis=0)

    def flat(line) -> np.ndarray:
        return work[line] - (flat_color[None, None, :] if flat_plane is None
                             else flat_plane[line])

    off = [np.median(np.abs(flat(line).reshape(-1, channels)), axis=0).max()
           for line, used in zip(lines, group) if used]
    return color, 1.4826 * float(np.median(off)), mask


def _band_noise(work: np.ndarray, band: np.ndarray, work_dpi: float = WORK_DPI) -> float:
    """How far the lid in the band differs from its own level close by.

    The spread of _lid_band is measured around one color or a plane. A lid
    that is darker toward a scan edge, or in a soft strip, is not a plane,
    and that spread then grows with the change of brightness. Here each
    band line is compared with itself, smoothed along its length over
    LID_SLOW_MM. A slow change of the lid is gone after that, and the
    noise of the lid is left. A picture has detail at that scale and stays
    uneven.

    band: the mask that _lid_band returned. Returns the noise in levels,
    measured like the spread of _lid_band: the median over the lines of the
    median distance, times 1.4826.
    """
    channels = work.shape[2]
    sigma = max(1.0, LID_SLOW_MM * work_dpi / MM_PER_INCH)
    off = []
    for line in _band_lines(work, work_dpi):
        if not band[line].all():
            continue
        values = work[line].reshape(1, -1, channels).astype(np.float32)
        smooth = cv2.GaussianBlur(values, (0, 0), sigmaX=sigma, sigmaY=0.1)
        # OpenCV drops the last axis of a one-channel image. Without it
        # back, a gray scan compared every place with every other place.
        smooth = smooth.reshape(values.shape)
        off.append(float(np.median(np.abs(values - smooth).reshape(-1, channels), axis=0).max()))
    return 1.4826 * float(np.median(off)) if off else float("inf")


def _band_keeps_hue(work: np.ndarray, band: np.ndarray, color: np.ndarray,
                    work_dpi: float = WORK_DPI) -> bool:
    """True when every line of the band has the hue of the band color.

    A weaker lamp or a lid that does not lie flat makes the lid darker and
    keeps its hue. A band whose lines change hue by more than two lid
    colors may differ (LID_GROUP_LEVELS) holds something else, such as a
    pale sky of prints that run off the scan along with the bare lid at
    another scan edge, and its spread is not a slow change of the lid.
    """
    for line in _band_lines(work, work_dpi):
        if band[line].all():
            values = work[line].reshape(-1, work.shape[2])
            if _hue_apart(np.median(values, axis=0), color) > LID_GROUP_LEVELS:
                return False
    return True


def _lid_surface(work: np.ndarray, bg: np.ndarray, spread: float, band: np.ndarray,
                 work_dpi: float = WORK_DPI, tilted: bool = True
                 ) -> tuple[np.ndarray, np.ndarray]:
    """The lid level at every place of the working copy.

    A white lid is not one color. The lamp is weaker toward one side, a
    lid that does not lie flat gets darker toward the open side, and the
    lid is darker for some millimeters around every print. All of these
    are slow changes. A paper edge is a sharp step. So the lid is followed
    from the band inward across everything that has no sharp step:

    1. A plane is fitted through the band (_band_plane).
    2. The pixels with a sharp brightness change are found, with the same
       test that _marks uses.
    3. The lid is every pixel that can be reached from the bare band
       without crossing a sharp change, through openings at least
       2 * LID_PASSAGE_MM wide.
    4. On the lid the surface follows the pixels, smoothed over
       LID_SURFACE_MM. Elsewhere (under the prints) it is carried on from
       the nearest lid, and far from any lid it is the plane.

    bg, spread, band: what _lid_band returned. tilted: False when the band
    is not along the scan edges (lid seen in gaps only); no plane is
    fitted then.

    Returns (surface, plane), both of the shape of work. On a dark
    background both are the one background color: a dark backing has
    night pictures next to it that show no step, and it is not followed.

    Within one detect_photos call the same inputs give the same arrays
    back, read-only.
    """
    def same(kept) -> bool:
        kept_work, kept_bg, kept_band = kept
        return kept_work is work and (kept_band is band or np.array_equal(kept_band, band)) \
            and np.array_equal(kept_bg, bg)

    return _kept(("surface", float(work_dpi), float(spread), bool(tilted)), same,
                 lambda: ((work, np.array(bg, copy=True), band),
                          _measure_lid_surface(work, bg, spread, band, work_dpi, tilted)))


def _measure_lid_surface(work: np.ndarray, bg: np.ndarray, spread: float, band: np.ndarray,
                         work_dpi: float, tilted: bool) -> tuple[np.ndarray, np.ndarray]:
    h, w = work.shape[:2]
    channels = work.shape[2]
    flat_color = np.empty(work.shape, np.float32)
    # One row first, then every row from it: the same values, faster.
    flat_color[0] = bg[None, :]
    flat_color[1:] = flat_color[0]
    if float(bg.mean()) < DARK_BACKGROUND_LEVEL:
        return flat_color, flat_color
    if not tilted:
        # The lid shows in narrow gaps only. There is no open lid to
        # follow, and the band holds the paper edges of the prints.
        return flat_color, flat_color
    whole = np.zeros((h, w), bool)
    for line in _band_lines(work, work_dpi):
        whole[line] = True
    plane = _band_plane(work, whole, bg)
    if plane is None:
        plane = flat_color
    px_per_mm = work_dpi / MM_PER_INCH
    rest = work - plane
    threshold = float(np.clip(DIFF_NOISE_FACTOR * spread, DIFF_MIN_THRESHOLD, DIFF_THRESHOLD))

    def largest(image: np.ndarray) -> np.ndarray:
        """The largest distance from zero over the channels, per pixel."""
        out = np.abs(image[:, :, 0])
        for c in range(1, channels):
            np.maximum(out, np.abs(image[:, :, c]), out=out)
        return out

    def total(image: np.ndarray) -> np.ndarray:
        out = image[:, :, 0].copy()
        for c in range(1, channels):
            out += image[:, :, c]
        return out

    like_lid = largest(rest) <= threshold
    gray = total(work) / channels
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    grad = np.sqrt(gx * gx + gy * gy)
    noise = float(np.median(grad[band])) if band.any() else 0.0
    edge_threshold = max(EDGE_THRESHOLD, EDGE_NOISE_FACTOR_WORK * noise)
    sharp = (grad > edge_threshold).astype(np.uint8)
    # A shadow or a weaker lamp makes the lid darker and keeps its color.
    # A pixel with another color than the lid is not lid, however smooth
    # the way to it is (a pale sky that fades into the lid color).
    # How far a color may be off is measured on the band, where the lid
    # is bare: DIFF_NOISE_FACTOR times the noise there. The noise is read
    # from the pixels that are off the most (9 of 10 are off by less),
    # because a lid that is clipped to pure white in parts has no noise
    # at all in those parts.
    scale = total(work * plane) / np.maximum(total(plane * plane), 1.0)
    cast = largest(work - scale[:, :, None] * plane)
    bare = band & like_lid
    usual = float(np.percentile(cast[bare], 90.0)) / 1.645 if bare.any() else 0.0
    same_color = cast <= min(threshold, max(DIFF_NOISE_FACTOR * usual, LID_MIN_CAST_LEVELS))
    # A soft shadow takes a part of the brightness of the lid, not most
    # of it. A smooth gray area that is much darker is a picture.
    same_color &= np.abs(scale - 1.0) <= LID_FOLLOW_SHARE
    free = (cv2.dilate(sharp, np.ones((3, 3), np.uint8)) == 0) & same_color
    reach = max(1, int(round(LID_PASSAGE_MM * px_per_mm)))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    # A print can have a side with no shadow line, and a picture can have
    # the lid color next to that side. The way from the lid into the
    # picture is then smooth. So the lid is not followed inside the
    # outline of a print: the smallest rectangle around each group of
    # sharp changes. Two or three sides of a print give its rectangle.
    # Lines that lie in the strip of a scanner bar do not count.
    outline = sharp.copy()
    bar = int(round(EDGE_BAR_MAX_MM * px_per_mm))
    if 2 * bar < min(h, w):
        outline[:bar], outline[h - bar:], outline[:, :bar], outline[:, w - bar:] = 0, 0, 0, 0
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * reach + 1, 4 * reach + 1))
    outline = cv2.morphologyEx(outline, cv2.MORPH_CLOSE, wide)
    inside = np.zeros((h, w), np.uint8)
    for contour in cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        cv2.fillConvexPoly(inside, np.round(box).astype(np.int32), 1)
    free &= inside == 0
    core = cv2.erode(free.astype(np.uint8), disk, borderValue=0)
    count, labels = cv2.connectedComponents(core, connectivity=4)
    seeds = np.bincount(labels[band & like_lid & (core > 0)], minlength=count)
    seeds[0] = 0
    reached = (seeds >= disk.sum())[labels]
    lid = (cv2.dilate(reached.astype(np.uint8), disk) > 0) & free
    if not lid.any():
        return plane, plane
    # Carry the lid level on under the prints: a smoothed mean over the
    # lid pixels near each place, from near to far.
    sigma = max(1.0, LID_SURFACE_MM * px_per_mm)
    surface = np.zeros(work.shape, np.float32)
    have = np.zeros((h, w), np.float32)
    weight = lid.astype(np.float32)
    values = rest * weight[:, :, None]
    for shrink in (1, 4, 16):
        if shrink > 1:
            size = (max(1, w // shrink), max(1, h // shrink))
            small_weight = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
            small_values = cv2.resize(values, size, interpolation=cv2.INTER_AREA)
        else:
            size, small_weight, small_values = (w, h), weight, values
        small_values = small_values.reshape(size[1], size[0], channels)
        total = cv2.GaussianBlur(small_weight, (0, 0), sigma)
        level = cv2.GaussianBlur(small_values, (0, 0), sigma).reshape(size[1], size[0], channels)
        level /= np.maximum(total, 1e-6)[:, :, None]
        if shrink > 1:
            total = cv2.resize(total, (w, h), interpolation=cv2.INTER_LINEAR)
            level = cv2.resize(level, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, channels)
        take = np.clip(total / 0.25, 0.0, 1.0) * (1.0 - have)
        surface += level * take[:, :, None]
        have += take
    surface += plane
    return surface, plane


def _lid_darker_around(drop: np.ndarray, box: PhotoBox, full_shape, work_dpi: float,
                       threshold: float) -> bool:
    """True when the lid right around a box is darker than the lid level.

    Prints hold the lid up a little, and the lid is then darker next to
    them. A block of prints that lie close together holds it up more, and
    the narrow gaps between them are darker still. Such gaps are not lid
    by their color, and the block can look like one large print with
    straight sides. A single large print does not need the dark ring.

    drop: how much darker the lid surface is than the plane through the
    band, in levels, at each place of the working copy (see _lid_surface).
    threshold: the level difference at which a pixel is not lid (_marks).
    The ring from LID_RING_MM[0] to LID_RING_MM[1] outside the box counts,
    as a median, so a neighbouring print that lies in a part of the ring
    does not decide.
    """
    h, w = drop.shape
    full_h, full_w = full_shape[:2]
    scale = np.array([w / full_w, h / full_h])
    per_mm = work_dpi / MM_PER_INCH
    ring = np.zeros((h, w), np.uint8)
    for distance, value in ((LID_RING_MM[1], 1), (LID_RING_MM[0], 0)):
        grown = 2.0 * distance * per_mm / float(scale[0])
        outline = PhotoBox(center=box.center, width=box.width + grown, height=box.height + grown,
                           angle=box.angle).corners() * scale - 0.5
        cv2.fillPoly(ring, [np.round(outline).astype(np.int32)], value)
    values = drop[ring > 0]
    return bool(len(values)) and float(np.median(values)) > threshold


def _edge_bars(marked: np.ndarray, work_dpi: float = WORK_DPI, work: np.ndarray | None = None,
               threshold: float | None = None) -> list[int]:
    """Clear dark bars and shadow strips that run along a scan edge, in place.

    A line of pixels along an edge belongs to a bar when most of it is
    marked. A bar is the run of such lines that starts at the edge. A run
    that goes deeper than EDGE_BAR_MAX_MM is not a bar (a photo may fill the
    scan there) and is left alone. work_dpi: resolution of the working copy.
    work, threshold: the working copy and the level difference that marks a
    pixel (see _marks), to tell where a bar ends by its color.

    Returns how many pixels were cleared at the top, bottom, left and right.
    """
    h, w = marked.shape
    limit = min(int(round(EDGE_BAR_MAX_MM * work_dpi / MM_PER_INCH)), min(h, w) // 4)
    past = max(1, int(round(EDGE_BAR_PAST_MM * work_dpi / MM_PER_INCH)))
    views = (marked, marked[::-1], marked.T, marked.T[::-1])
    colors = (None,) * 4 if work is None else (work, work[::-1], work.transpose(1, 0, 2),
                                               work.transpose(1, 0, 2)[::-1])
    cleared = []
    for view, color in zip(views, colors):
        cover = (view[:limit + 1 + past] > 0).mean(axis=1)
        full = cover[:limit + 1] >= EDGE_BAR_MIN_COVER
        depth = 0 if full.all() else int(np.argmin(full))
        # A bar ends: the lines past it are much less marked than the bar,
        # or they have another color. Photos that fill most of an edge are
        # marked about as much at every depth and keep their colors across
        # one line, so where their lines dip below EDGE_BAR_MIN_COVER is
        # chance, and they are no bar.
        if depth and (float(cover[:depth].mean()) - float(cover[depth:depth + past].mean())
                      < 1.0 - EDGE_BAR_MIN_COVER) and not (
                color is not None and threshold is not None
                and float(np.abs(np.median(color[:depth].reshape(-1, color.shape[2]), axis=0)
                                 - np.median(color[depth + 1:depth + 1 + past]
                                             .reshape(-1, color.shape[2]), axis=0)).max())
                > threshold):
            depth = 0
        cleared.append(depth + EDGE_BAR_PAD_PX if depth else 0)
    # Clear after measuring, so one bar does not change the next measurement.
    for view, depth in zip(views, cleared):
        view[:depth] = 0
    return cleared


def _border_closings(filled: np.ndarray, solid: np.ndarray, work_dpi: float = WORK_DPI,
                     seen: np.ndarray | None = None, rim: int = 1) -> np.ndarray | None:
    """Find the pieces of scan border that close a photo lying against it.

    A photo pushed flat against the border of the scan has no marked edge
    on that side: the scan ends there. A pale part of the photo that runs
    out to the border is then open to the outside, and filling the outline
    leaves it out. This returns the border pixels that close such a gap, or
    None when there are none.

    filled: the filled outlines, before thin shapes are removed.
    solid: the same after thin shapes are removed.
    seen: when filled holds the cells of the empty-area model, the 0/255
        mask of the regions that the pixel tests gave; otherwise None.
    rim: with seen, the width in pixels of a square that reaches over the
        rim of cells the model marks next to any photo (see _model_regions).

    For each filled shape and each scan border, the piece runs from the
    first to the last place where the shape meets that border. Only places
    where the shape is still there after thin shapes are removed count, so
    a hair or a trail of dust that runs to the border is not a place where
    the shape meets it.

    The pieces of a shape are used only when the closed shape has no notch
    of lid next to the newly filled part. The pale part of one photo is
    bounded on its far side by the photo's own outer edge. A gap between
    two prints that a hair or a scrap of paper joins leaves a notch of lid
    on the far side of that hair or scrap, where the gap runs on past it.
    They are also dropped when a notch at least as thick as the thin shapes
    lies straight in from the newly filled part, however far away: two
    prints whose corners touch or overlap join along a seam of their edges,
    and the notch lies beyond that seam.

    With seen given, the pieces of a shape are also used only when the
    model adds nothing that meets a scan border outside the tilted
    rectangle around what the pixel tests found there and the newly filled
    part, apart from the rim. Next to a pale part of a photo that runs out
    to the border, the model's cells can reach some millimetres out into
    the lid along the border. An open gap keeps such a shape from passing
    as a rectangle; closed, it would pass, and the photo would take in
    that lid.
    """
    count, labels = cv2.connectedComponents(filled, connectivity=8)
    if count <= 1:
        return None
    h, w = filled.shape
    sides = ((0, slice(None)), (slice(None), w - 1), (h - 1, slice(None)), (slice(None), 0))
    wanted: dict[int, list[tuple[tuple, int, int]]] = {}
    meets: dict[int, set[int]] = {}
    for number, side in enumerate(sides):
        line = labels[side]
        thick = np.flatnonzero(solid[side])
        for label in np.unique(line[thick]):
            if label == 0:
                continue
            meets.setdefault(int(label), set()).add(number)
            at = thick[line[thick] == label]
            first, last = int(at[0]), int(at[-1])
            if np.all(line[first:last + 1] == label):
                continue
            wanted.setdefault(int(label), []).append((side, first, last))
    if not wanted:
        return None

    # A hair or scrap that closes the gap off is thinner than the thin
    # shapes that are removed, so a notch beyond it lies within that
    # distance of the newly filled part.
    k = max(3, int(round(OPEN_INCHES * work_dpi)) | 1)
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Scan corners, each after the two sides (top, right, bottom, left) it
    # joins.
    corners = {(0, 1): (w - 1, 0), (1, 2): (w - 1, h - 1),
               (2, 3): (0, h - 1), (0, 3): (0, 0)}
    runs = np.zeros_like(filled)
    found = False
    for label, gaps in wanted.items():
        shape = np.where(labels == label, 255, 0).astype(np.uint8)
        closed = shape.copy()
        for side, first, last in gaps:
            closed[side][first:last + 1] = 255
        whole = _fill_outlines(closed)
        hole = cv2.bitwise_and(whole, cv2.bitwise_not(shape))
        if not hole.any():
            continue
        # A shape that meets both sides of a scan corner may hold a pale
        # corner of the photo, open to both sides. The hull then takes in
        # that corner, so that the pale corner runs out to the scan border
        # and is not taken for a notch.
        extra = [c for pair, c in corners.items() if set(pair) <= meets[label]]
        notch = _notches(whole, extra)
        if cv2.bitwise_and(notch, cv2.dilate(hole, near)).any():
            continue
        # Two prints whose corners touch or overlap close the gap between
        # them along a seam of their own edges, which can be much longer
        # than the thin shape distance. Beyond the seam, in line with the
        # gap, their far edges then leave a notch at least as thick as the
        # thin shapes that are removed. A pale part of one photo has the
        # photo's straight far edge there instead. The model's cells can
        # stick out of a photo and leave a notch between them, and the
        # regions of the pixel tests can miss a pale part of a photo that
        # the model has, so with seen a notch counts here only where both
        # leave one.
        if seen is not None:
            core = cv2.bitwise_or(cv2.bitwise_and(whole, seen), hole)
            notch = cv2.bitwise_and(notch, _notches(core, extra))
        deep = cv2.morphologyEx(notch, cv2.MORPH_OPEN, thin)
        if cv2.bitwise_and(deep, _swept_in(hole, gaps)).any():
            continue
        if seen is not None and _reaches_out_at_border(whole, core, rim, gaps):
            continue
        for side, first, last in gaps:
            runs[side][first:last + 1] = 255
        found = True
    return runs if found else None


def _notches(shape: np.ndarray, extra_points) -> np.ndarray:
    """Return the notches of lid in a 0/255 shape as a 0/255 mask.

    A notch is lid inside the convex hull of the shape and of extra_points
    (x, y), less the one pixel slivers that drawing a tilted edge leaves,
    and less lid that runs out to a scan border: that lid is open to the
    outside there, like a pale part of a photo that is being closed.
    """
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = np.concatenate(contours).reshape(-1, 2)
    if extra_points:
        points = np.concatenate([points, np.array(extra_points, dtype=points.dtype)])
    hull = np.zeros_like(shape)
    cv2.fillPoly(hull, [cv2.convexHull(points)], 255)
    notch = cv2.morphologyEx(cv2.bitwise_and(hull, cv2.bitwise_not(shape)), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    return _without_border_shapes(notch)


def _reaches_out_at_border(whole: np.ndarray, core: np.ndarray, rim: int, gaps) -> bool:
    """Tell whether a closed shape reaches past what the pixel tests found.

    whole: the closed and filled shape, with the cells of the empty-area
    model. core: the part of it that the pixel tests found, with the newly
    filled part. gaps: the (side, first, last) border pieces that closed
    it. Past means outside the tilted rectangle around core, widened by a
    rim x rim square, in pieces that meet a scan border along which the
    shape was closed and hold at least LID_MIN_NEW_CELLS cells of the model
    in all.
    """
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    box = cv2.boxPoints(cv2.minAreaRect(np.concatenate(contours)))
    known = np.zeros_like(whole)
    cv2.fillPoly(known, [np.round(box).astype(np.int32)], 255)
    known = cv2.dilate(known, cv2.getStructuringElement(cv2.MORPH_RECT, (rim, rim)))
    beyond = cv2.bitwise_and(whole, cv2.bitwise_not(known))
    _, labels = cv2.connectedComponents(beyond, connectivity=8)
    at = np.unique(np.concatenate([labels[side] for side, _, _ in gaps]))
    at_border = np.isin(labels, at[at > 0])
    return int(at_border.sum()) >= LID_CELL_PX * LID_CELL_PX * LID_MIN_NEW_CELLS


def _swept_in(hole: np.ndarray, gaps) -> np.ndarray:
    """Sweep the parts of a hole that open onto each border piece straight in.

    hole: 0/255 mask of the newly filled part of one shape.
    gaps: (side, first, last) border pieces, as _border_closings makes them.

    Returns a 0/255 mask holding, for each piece, every row or column of
    the scan that the hole parts at that piece cross: the columns for the
    top and bottom borders, the rows for the left and right ones.
    """
    _, labels = cv2.connectedComponents(hole, connectivity=8)
    out = np.zeros_like(hole)
    for side, first, last in gaps:
        at = np.unique(labels[side][first:last + 1])
        parts = np.isin(labels, at[at > 0])
        if isinstance(side[0], int):
            out[:, parts.any(axis=0)] = 255
        else:
            out[parts.any(axis=1), :] = 255
    return out


def _without_border_shapes(mask: np.ndarray) -> np.ndarray:
    """Return a 0/255 mask without the shapes that meet a scan border."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    x, y, sw, sh = (stats[:, i] for i in range(4))
    at_border = (x == 0) | (y == 0) | (x + sw == w) | (y + sh == h)
    at_border[0] = True
    return np.where(at_border[labels], 0, mask).astype(np.uint8)


def _solid_shapes(mask: np.ndarray, work_dpi: float = WORK_DPI,
                  seen: np.ndarray | None = None, rim: int = 1) -> np.ndarray:
    """Fill the inside of every outline, then remove thin shapes.

    A shape that lies against a scan border is closed along that border
    first where _border_closings finds a gap that belongs to the shape.
    seen and rim are passed on to _border_closings.
    """
    # Thin shapes are dust, hairs, and lines that enclose nothing.
    k = max(3, int(round(OPEN_INCHES * work_dpi)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    filled = _fill_outlines(mask)
    solid = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)
    runs = _border_closings(filled, solid, work_dpi, seen, rim)
    if runs is None:
        return solid
    return cv2.morphologyEx(_fill_outlines(cv2.bitwise_or(filled, runs)), cv2.MORPH_OPEN, kernel)


def _fill_outlines(mask: np.ndarray) -> np.ndarray:
    """Fill the inside of every outer outline in a 0/255 mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def _marks(work: np.ndarray, bg: np.ndarray, spread: float,
           band: np.ndarray | None = None,
           work_dpi: float = WORK_DPI) -> tuple[np.ndarray, list[int]]:
    """Mark the pixels that stand out from the background, one at a time.

    band: mask of the bare background band, from _lid_band, when the caller
        has it already.
    work_dpi: resolution of the working copy.
    Returns (0/255 image of the marked pixels, pixels cleared along the
    top, bottom, left and right scan edges because a bar or shadow strip
    lay there).
    """
    threshold = float(np.clip(DIFF_NOISE_FACTOR * spread, DIFF_MIN_THRESHOLD, DIFF_THRESHOLD))
    # bg is one color, or the lid level at every place (_lid_surface).
    diff = _channel_max(np.abs(work - (bg if bg.ndim == 3 else bg[None, None, :]))) > threshold
    # Edges are looked for in the brightness only. JPEG files carry color at
    # half resolution, which leaves color speckle next to every strong edge;
    # in the single channels that speckle looks like edges and can bridge
    # the gap between two photos.
    gray = _channel_mean(work)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    grad = np.sqrt(gx * gx + gy * gy)
    # The background band is bare, so its brightness changes are noise.
    if band is None:
        band = _lid_band(work, work_dpi)[2]
    noise = float(np.median(grad[band]))
    edge_threshold = max(EDGE_THRESHOLD, EDGE_NOISE_FACTOR_WORK * noise)
    marked = ((diff | (grad > edge_threshold)) * 255).astype(np.uint8)
    # Bars along the scan edges go before anything is closed or filled. A
    # frame of bars would otherwise count as the outline of one huge region.
    cleared = _edge_bars(marked, work_dpi, work, threshold)
    return marked, cleared


def _regions_from_marks(marked: np.ndarray, px_per_inch: float | None,
                        work_dpi: float = WORK_DPI, seen: np.ndarray | None = None,
                        rim: int = 1) -> np.ndarray:
    """Turn marked pixels into solid regions. Returns a 0/255 mask.

    px_per_inch: resolution of the working copy, or None when the scan
        resolution is unknown.
    work_dpi: resolution of the working copy that the gap closing and the
        thin shape removal use. It is WORK_DPI when the resolution is unknown.
    seen, rim: when marked holds the cells of the empty-area model too,
        the regions that the pixel tests gave and the width of the rim of
        model cells around them; see _border_closings.
    """
    # Close small gaps, then fill the inside of every outline.
    k = max(3, int(round(CLOSE_INCHES * work_dpi)) | 1)
    closed = cv2.morphologyEx(marked, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = _solid_shapes(closed, work_dpi, seen, rim)
    if px_per_inch is not None:
        mask = _split_joined_photos(mask, marked, px_per_inch, work_dpi, seen, rim)
    return mask


def _rect_sides(shape: np.ndarray) -> tuple[float, float]:
    """Return (short side, long side) of the tilted rectangle around a 0/1 shape."""
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (_, _), (w, h), _ = cv2.minAreaRect(np.concatenate(contours))
    return min(w, h) + 1.0, max(w, h) + 1.0


def _split_joined_photos(mask: np.ndarray, marked: np.ndarray, px_per_inch: float,
                         work_dpi: float = WORK_DPI, seen: np.ndarray | None = None,
                         rim: int = 1) -> np.ndarray:
    """Undo joins that only the gap closing made.

    Closing gaps is there to complete the outline of one photo. With a
    narrow gap between two photos, a few stray marks in the gap (JPEG
    speckle, dust) are enough for the closing to bridge it, and the fill
    then turns both photos and the gap into one region.

    The check: build the solid shapes again without any closing, and with
    thin links removed first. A region is replaced by those shapes when it
    is too big to be one print and holds two or more shapes that are each
    big enough to be a photo. A shape of a photo's size that lies mostly
    outside the rectangles of those shapes is kept as well. A region that
    fits one print is never split, because a photo with a pale band across
    it also gives two shapes.

    seen, rim: as for _regions_from_marks.
    """
    thin = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bodies = _solid_shapes(cv2.morphologyEx(marked, cv2.MORPH_OPEN, thin), work_dpi, seen, rim)
    count, body_labels, stats, _ = cv2.connectedComponentsWithStats(bodies, connectivity=8)
    min_side = JOINED_PART_MIN_INCHES * px_per_inch
    big = []
    for b in range(1, count):
        x, y, w, h, area = stats[b]
        if area < min_side * min_side:
            continue
        shape = (body_labels[y:y + h, x:x + w] == b).astype(np.uint8)
        if _rect_sides(shape)[0] >= min_side:
            big.append(b)
    if len(big) < 2:
        return mask

    _, region_labels, region_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    bodies_in_region: dict[int, list[int]] = {}
    for b in big:
        x, y, w, h = stats[b, :4]
        inside = body_labels[y:y + h, x:x + w] == b
        region = int(np.bincount(region_labels[y:y + h, x:x + w][inside]).argmax())
        if region > 0:
            bodies_in_region.setdefault(region, []).append(b)

    limit_short, limit_long = (side * (1.0 + SIZE_TOLERANCE) * px_per_inch
                               for side in max(PRINT_SIZES_INCHES))
    out = mask
    for region, found in bodies_in_region.items():
        if len(found) < 2:
            continue
        x, y, w, h = region_stats[region, :4]
        shape = (region_labels[y:y + h, x:x + w] == region).astype(np.uint8)
        short, long = _rect_sides(shape)
        if short <= limit_short and long <= limit_long:
            continue
        if out is mask:
            out = mask.copy()
        out[region_labels == region] = 0
        out[np.isin(body_labels, found)] = 255
        # A body of a photo's size (MIN_SHORT_SIDE_INCHES by
        # MIN_LONG_SIDE_INCHES) that is not a big body comes back too, when
        # at least half of it lies outside the rectangles of the big
        # bodies. It may be a print whose pale part looks like the lid, and
        # it must not vanish without a trace. Inside such a rectangle it is
        # a part of that print's picture, and it would come back as a photo
        # inside a photo. Smaller bodies stay out: put back, they can join
        # a print again in the steps that follow.
        boxes = np.zeros(mask.shape, np.uint8)
        for b in found:
            points = cv2.findNonZero((body_labels == b).astype(np.uint8))
            cv2.fillPoly(boxes, [np.round(cv2.boxPoints(cv2.minAreaRect(points)))
                                 .astype(np.int32)], 1)
        for b in np.unique(body_labels[region_labels == region]):
            if b == 0 or b in found:
                continue
            bx, by, bw, bh = stats[b, :4]
            if max(bw, bh) < MIN_LONG_SIDE_INCHES * px_per_inch:
                continue
            shape = (body_labels[by:by + bh, bx:bx + bw] == b).astype(np.uint8)
            short, long = _rect_sides(shape)
            small = (short < MIN_SHORT_SIDE_INCHES * px_per_inch
                     or long < MIN_LONG_SIDE_INCHES * px_per_inch)
            inside = float(boxes[by:by + bh, bx:bx + bw][shape > 0].mean())
            if not small and inside < 0.5:
                out[(region_labels == region) & (body_labels == b)] = 255
    return out


def _without_bulges(part: np.ndarray, work_dpi: float = WORK_DPI) -> np.ndarray:
    """Return a region without its narrow parts, as a 0/1 image.

    A photo is a rectangle at least 2 inches wide, so leaving out everything
    narrower than BULGE_INCHES only rounds its corners, which does not move
    the fitted rectangle. When that would remove more than a small share of
    the region, the region is returned as it is. work_dpi: resolution of
    the working copy.
    """
    k = max(3, int(round(BULGE_INCHES * work_dpi)) | 1)
    padded = cv2.copyMakeBorder(part, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if count < 2:
        return part
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[largest, cv2.CC_STAT_AREA] < BULGE_KEEP_FRACTION * int(part.sum()):
        return part
    return (labels == largest).astype(np.uint8)


def _with_pieces_open(label_img: np.ndarray, small: list, box: PhotoBox,
                      dpi: float) -> np.ndarray:
    """The label image for the print size check of one box, with its pieces open.

    small: the regions that the minimum-size rule dropped, as _rough_regions
    gives them. Such a region is no print, so it is no other print either.
    When it lies beyond a side of the box, it may be the rest of this
    print, cut off along a pale stripe of its picture. The size check must
    then see it: a neighboring paper edge that runs on into it, or its far
    edge as the line where the print ends. So it counts as lid there.

    A piece of this print is no longer than the box's longer side. It lies
    within one box width beside the box, or one box height above or below
    it: the size check only looks at a box that kept at least
    CUT_MAX_SHARE (a half) of the print side. Anything longer or further
    away, such as a scanner bar, keeps its label.
    """
    match = PRINT_MATCH_MM * dpi / MM_PER_INCH
    grow = 1.0 / CUT_MAX_SHARE - 1.0
    longest = max(box.width, box.height) + 2.0 * match
    grown = PhotoBox(center=box.center, width=box.width * (1.0 + 2.0 * grow),
                     height=box.height * (1.0 + 2.0 * grow), angle=box.angle).corners()
    outline = grown.astype(np.float32)
    pieces = [label for label, center, width, height, _ in small
              if max(width, height) <= longest and cv2.pointPolygonTest(
                  outline, (float(center[0]), float(center[1])), False) >= 0]
    if not pieces:
        return label_img
    opened = label_img.copy()
    opened[np.isin(label_img, np.array(pieces, np.float32))] = 0.0
    return opened


def _rough_regions(mask: np.ndarray, full_shape, dpi: float | None,
                   cleared: tuple[int, int, int, int] = (0, 0, 0, 0),
                   dropped: list | None = None, work_dpi: float = WORK_DPI,
                   small: list | None = None):
    """Return (regions, label image) for the solid regions of the mask.

    dropped: when given, gets (center (x, y), outline points, counted)
        in full-resolution pixels of each region that the minimum-size
        rule dropped and that covers more than LEFT_OUT_MIN_SQ_MM.
        _left_out_doubts checks whether they are parts of a photo. counted
        is True for a region of more than IGNORED_REPORT_SQ_INCHES, which
        the report counts.
    small: when given, gets (label, center, width, height, angle) of every
        region that the minimum-size rule dropped, in full-resolution
        pixels and degrees.

    cleared: pixels cleared along the top, bottom, left and right scan
        edges. A region that reaches a cleared strip touches the border,
        because part of it may lie under the bar that was there.

    work_dpi: resolution of the working copy.
    """
    # A cleared strip ends about BORDER_TOUCH_PX beyond the bar itself, so
    # it is its own margin.
    top, bottom, left, right = (max(side - BORDER_TOUCH_PX, 0) for side in cleared)
    wh, ww = mask.shape
    full_h, full_w = full_shape[:2]
    sx, sy = ww / full_w, wh / full_h
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for label in range(1, count):
        x, y, bw, bh, area = stats[label]
        if bw < 3 or bh < 3:
            continue
        part = (labels[y:y + bh, x:x + bw] == label).astype(np.uint8)
        contours, _ = cv2.findContours(_without_bulges(part, work_dpi), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        pts = max(contours, key=len).reshape(-1, 2).astype(np.float32)
        # Pixel index to working-copy coordinates (pixel centers), then to
        # full-resolution coordinates.
        pts[:, 0] = (pts[:, 0] + x + 0.5) / sx
        pts[:, 1] = (pts[:, 1] + y + 0.5) / sy
        rect = cv2.minAreaRect(pts)
        center, width, height, angle = _normalize_rect(cv2.boxPoints(rect))
        # The outline runs through pixel centers, so it is one working pixel
        # short of the region's real extent.
        width += 1.0 / sx
        height += 1.0 / sy
        fill = min(1.0, float(area) / (sx * sy) / max(width * height, 1.0))

        short, long = min(width, height), max(width, height)
        if dpi is not None:
            too_small = short < MIN_SHORT_SIDE_INCHES * dpi or long < MIN_LONG_SIDE_INCHES * dpi
            per_inch = dpi
        else:
            # No scan is longer than the glass of an A3 scanner, so a side
            # under the minimum at the lowest resolution the scan can have
            # is under it at the true resolution too: a sliver of a print
            # cut off by a stripe in its picture, not a print.
            least = _least_dpi(full_shape)
            too_small = (width * height < MIN_AREA_FRACTION_NO_DPI * full_w * full_h
                         or short < MIN_SHORT_SIDE_INCHES * least
                         or long < MIN_LONG_SIDE_INCHES * least)
            # Without a resolution, assume the scan is about as long as a flatbed.
            per_inch = max(full_h, full_w) * WORK_DPI / WORK_LONG_SIDE_NO_DPI
        if too_small:
            if dropped is not None and width * height > LEFT_OUT_MIN_SQ_MM * (
                    per_inch / MM_PER_INCH) ** 2:
                dropped.append((center, pts.astype(np.float64),
                                width * height > IGNORED_REPORT_SQ_INCHES * per_inch ** 2))
            if small is not None:
                small.append((label, center, width, height, angle))
            continue

        at_left, at_top = x <= left + BORDER_TOUCH_PX, y <= top + BORDER_TOUCH_PX
        at_right = x + bw >= ww - right - BORDER_TOUCH_PX
        at_bottom = y + bh >= wh - bottom - BORDER_TOUCH_PX
        across = (at_left and at_right) != (at_top and at_bottom)
        if across and short < BAND_MAX_RATIO * long:
            # A narrow band from one scan border to the opposite one.
            continue
        touches = bool(at_left or at_top or at_right or at_bottom)
        regions.append(_Region(label, center, width, height, angle, fill, touches,
                               pts.astype(np.float64)))
    return regions, labels


# ---------------------------------------------------------------------------
# The empty-area model
# ---------------------------------------------------------------------------


class _LidModel:
    """What the empty area of one scan looks like, cell by cell.

    A cell is a square of LID_CELL_PX working-copy pixels, about 1 mm.

    values: what each cell shows, shape (cells down, cells across, F): the
        mean of each color channel, then the fine texture and the coarse
        texture. Texture is the mean difference between a pixel and the
        pixels around it, at about 300 dpi (fine) and at the resolution
        of the working copy (coarse).
    expect: what bare background would show in each cell, same shape.
    known: False where no bare background lies close enough to tell.
    diffs: values minus expect, as brightness, color cast (red minus green
        and blue minus green, color scans only), fine and coarse texture.
    limits: how far the diffs of one empty cell may be off.
    not_empty: cells that fail the test and are part of something.
    scale: factors from full-resolution coordinates to cell indexes.
    """

    def __init__(self, values, expect, known, diffs, limits, not_empty, scale):
        self.values = values
        self.expect = expect
        self.known = known
        self.diffs = diffs
        self.limits = limits
        self.not_empty = not_empty
        self.scale = scale


def _texture_map(pixels: np.ndarray, size: tuple[int, int], nominal_dpi: float) -> np.ndarray:
    """Fine texture of a scan in levels, one value per working-copy pixel.

    size: (width, height) of the working copy.
    The texture of a pixel is how much it differs from the mean of the 3x3
    pixels around it. A scan with far more than LID_TEXTURE_DPI is made
    smaller first.
    """
    plane = pixels if pixels.ndim == 2 else cv2.extractChannel(pixels, 1)
    step = int(round(nominal_dpi / LID_TEXTURE_DPI))
    if step > 1:
        h, w = plane.shape
        plane = cv2.resize(plane, (max(w // step, 8), max(h // step, 8)),
                           interpolation=cv2.INTER_AREA)
    rough = cv2.absdiff(plane, cv2.blur(plane, (3, 3)))
    if rough.dtype == np.uint8:
        # Eighths of a level, so that the mean over an area keeps its
        # fraction when it is stored in 8 bits again.
        rough = cv2.convertScaleAbs(rough, alpha=8.0)
        scale = 1.0 / 8.0
    else:
        scale = _level_scale(pixels)
    interp = cv2.INTER_AREA if rough.shape[1] >= size[0] else cv2.INTER_LINEAR
    return cv2.resize(rough, size, interpolation=interp).astype(np.float32) * scale


def _fit_planes(values: np.ndarray, empty: np.ndarray, reach: int,
                steepest: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the background at every cell from the empty cells around it.

    values: shape (rows, columns, F). empty: mask of the cells that count.
    For each cell a flat, tilted surface is fitted to the empty cells up to
    `reach` cells away, and read at the cell itself. The tilt lets the
    surface follow a slow change of the background into a place where no
    empty cell is, such as the part of a photo next to the lid.

    steepest: for each of the F values, the largest tilt per cell that the
    surface may have, or None for no limit. A background changes slowly.
    Without a limit the surface would follow the first cell that lies
    half on a photo, and the empty area would creep into the photo.

    Returns (expected values, number of empty cells that each fit used,
    tilt of each surface per cell, in the direction where it is smaller).
    """
    rows, columns = empty.shape
    k = 2 * reach + 1
    weight = empty.astype(np.float32)
    ys, xs = np.mgrid[0:rows, 0:columns].astype(np.float32)

    def total(image):
        return cv2.boxFilter(image, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)

    count = total(weight)
    n = np.maximum(count, 1e-6)
    mean_x, mean_y = total(weight * xs) / n, total(weight * ys) / n
    # Spread of the empty cells around their middle. The small number
    # added keeps the tilt near zero when the cells lie on one line.
    var_x = total(weight * xs * xs) / n - mean_x * mean_x + 0.25
    var_y = total(weight * ys * ys) / n - mean_y * mean_y + 0.25
    cov = total(weight * xs * ys) / n - mean_x * mean_y
    det = var_x * var_y - cov * cov
    dx, dy = xs - mean_x, ys - mean_y
    out = np.empty(values.shape, np.float32)
    tilt = np.empty(values.shape, np.float32)
    for f in range(values.shape[2]):
        v = values[:, :, f] * weight
        mean_v = total(v) / n
        with_x = total(v * xs) / n - mean_x * mean_v
        with_y = total(v * ys) / n - mean_y * mean_v
        tilt_x = (with_x * var_y - with_y * cov) / det
        tilt_y = (with_y * var_x - with_x * cov) / det
        tilt[:, :, f] = np.minimum(np.abs(tilt_x), np.abs(tilt_y))
        if steepest is not None:
            limit = float(steepest[f])
            tilt_x, tilt_y = np.clip(tilt_x, -limit, limit), np.clip(tilt_y, -limit, limit)
        out[:, :, f] = mean_v + tilt_x * dx + tilt_y * dy
    return out, count, tilt


def _model_diffs(off: np.ndarray, channels: int) -> np.ndarray:
    """Turn (values minus expected values) into the numbers that are tested.

    Returns brightness, then for a color scan the two color casts (red
    minus green, blue minus green), then the fine and the coarse texture.
    """
    parts = [off[:, :, :channels].mean(axis=2)]
    if channels == 3:
        parts += [off[:, :, 0] - off[:, :, 1], off[:, :, 2] - off[:, :, 1]]
    parts += [off[:, :, channels], off[:, :, channels + 1]]
    return np.dstack(parts)


def _spread_limits(sample: np.ndarray, floors: np.ndarray) -> np.ndarray:
    """Limits for the diffs of an empty area, from a sample of bare background.

    sample: shape (number of areas, number of diffs).
    The limit is LID_SIGMAS times the spread of the sample, and at least
    the floor. The spread is measured, not worked out from the noise of
    single pixels: neighboring pixels of a scan are not independent, and
    a JPEG file adds its own blocks.
    """
    if len(sample) < 8:
        return floors.copy()
    off = np.abs(sample - np.median(sample, axis=0))
    spread = np.maximum(1.4826 * np.median(off, axis=0),
                        np.percentile(off, 99.0, axis=0) / LID_TAIL_FACTOR)
    return np.maximum(LID_SIGMAS * spread, floors).astype(np.float32)


def _lid_model(work: np.ndarray, pixels: np.ndarray, band: np.ndarray, marked: np.ndarray,
               cleared, dark: bool, nominal_dpi: float) -> _LidModel | None:
    """Build the empty-area model of a scan.

    work: the working copy. band: mask of the bare background band along
    the scan edges, from _lid_band. marked: the pixels that the pixel
    tests marked. cleared: pixels cleared along the four scan edges.

    The model starts from the band, where the background is known to be
    bare. From there the empty area grows inward, one ring of coarse cells
    at a time: a coarse cell joins when it matches what the empty cells
    around it say the background looks like at that place. So the model
    follows a lid that is lighter on one side than on the other, and it
    stops at anything that differs by more than bare background does.
    Each 1 mm cell is then tested against the background read from the
    empty coarse cells around it.

    Returns None when the scan or its usable background sample is too small.
    """
    h, w = work.shape[:2]
    channels = work.shape[2]
    n, m = LID_CELL_PX, LID_COARSE_CELLS
    hc, wc = h // n, w // n
    if min(hc, wc) < 4 * m:
        return None
    gray = work[:, :, 0] if channels == 1 else cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    coarse_texture = cv2.absdiff(gray, cv2.blur(gray, (3, 3)))
    fine_texture = _texture_map(pixels, (w, h), nominal_dpi)
    layers = [work[:hc * n, :wc * n], np.dstack([fine_texture, coarse_texture])[:hc * n, :wc * n]]
    values = np.dstack([cv2.resize(np.ascontiguousarray(layer), (wc, hc),
                                   interpolation=cv2.INTER_AREA).reshape(hc, wc, -1)
                        for layer in layers])
    features = values.shape[2]

    def all_of(mask: np.ndarray) -> np.ndarray:
        """Cells whose pixels are all set in a 0/255 pixel mask."""
        return cv2.resize(mask[:hc * n, :wc * n], (wc, hc), interpolation=cv2.INTER_AREA) == 255

    # Cells that the pixel tests left alone and that lie in no cleared strip.
    clean = all_of(cv2.bitwise_not(marked))
    top, bottom, left, right = (-(-side // n) for side in cleared)
    clean[:top], clean[hc - bottom:] = False, False
    clean[:, :left], clean[:, wc - right:] = False, False
    seed = all_of(band.astype(np.uint8) * 255) & clean
    if seed.sum() < 4 * LID_FIT_MIN_CELLS:
        return None
    color = np.median(values[seed][:, :channels], axis=0)
    seed &= _channel_max(np.abs(values[:, :, :channels] - color[None, None, :])) <= LID_GROUP_LEVELS

    # Coarse cells: the mean over the cells that count.
    rows, columns = -(-hc // m), -(-wc // m)
    pad = (0, rows * m - hc, 0, columns * m - wc)

    def coarse_mean(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weight = mask.astype(np.float32)
        share = cv2.resize(cv2.copyMakeBorder(weight, *pad, cv2.BORDER_CONSTANT, value=0),
                           (columns, rows), interpolation=cv2.INTER_AREA)
        out = np.empty((rows, columns, features), np.float32)
        for f in range(features):
            part = cv2.copyMakeBorder(values[:, :, f] * weight, *pad, cv2.BORDER_CONSTANT, value=0)
            out[:, :, f] = cv2.resize(part, (columns, rows), interpolation=cv2.INTER_AREA)
        return out / np.maximum(share, 1e-6)[:, :, None], share * (m * m)

    seed_mean, seed_count = coarse_mean(seed)
    is_seed = seed_count >= 3
    if not is_seed.any():
        # Sparse exposed lid can leave individual matching cells without
        # a single coarse cell on which to measure the background slope.
        return None
    texture = np.median(values[seed][:, channels:], axis=0)
    floors = np.array([LID_MIN_LEVELS] + [LID_MIN_CAST] * (2 if channels == 3 else 0)
                      + [max(LID_MIN_TEXTURE, LID_MIN_TEXTURE_SHARE * float(t)) for t in texture],
                      np.float32)
    clean_mean, clean_count = coarse_mean(clean)
    coarse = np.where(is_seed[:, :, None], seed_mean, clean_mean)
    # A coarse cell can be empty only when most of it is unmarked.
    usable = clean_count >= 0.5 * m * m
    empty = is_seed.copy()
    expect, count, tilt = _fit_planes(coarse, empty, LID_FIT_REACH)
    # How steep the background gets, measured on the band: twice the tilt
    # that 9 of 10 fits show there, and at least a small number. The band
    # is narrow, so only the tilt along it is known well, which is the
    # smaller one of the two directions.
    lowest = np.array([LID_MIN_TILT] * channels + list(LID_MIN_TILT_SHARE * texture), np.float32)
    steepest = np.maximum(2.0 * np.percentile(tilt[is_seed], 90.0, axis=0), lowest)
    expect, count, _ = _fit_planes(coarse, empty, LID_FIT_REACH, steepest)
    diffs = _model_diffs(coarse - expect, channels)
    limits = _spread_limits(diffs[is_seed], floors)

    # The four quarters of a coarse cell (2 mm each) are tested too. A
    # coarse cell that lies half on a pale part of a photo can pass as a
    # whole, and the empty area would grow into the photo through it. One
    # of its quarters lies on the photo altogether and does not pass.
    q = m // 2
    quarter_values = np.empty((rows * 2, columns * 2, features), np.float32)
    weight = clean.astype(np.float32)
    share = cv2.resize(cv2.copyMakeBorder(weight, *pad, cv2.BORDER_CONSTANT, value=0),
                       (columns * 2, rows * 2), interpolation=cv2.INTER_AREA)
    for f in range(features):
        part = cv2.copyMakeBorder(values[:, :, f] * weight, *pad, cv2.BORDER_CONSTANT, value=0)
        quarter_values[:, :, f] = cv2.resize(part, (columns * 2, rows * 2),
                                             interpolation=cv2.INTER_AREA)
    quarter_values /= np.maximum(share, 1e-6)[:, :, None]
    quarter_known = share * (q * q) >= 0.5 * q * q

    def quarters_pass(expected: np.ndarray, allowed: np.ndarray | None):
        """Test the quarters against the expected values of their cells.

        Returns the diffs of the quarters when allowed is None, otherwise
        a mask of the coarse cells whose known quarters all pass.
        """
        each = cv2.resize(expected, (columns * 2, rows * 2), interpolation=cv2.INTER_NEAREST)
        off = _model_diffs(quarter_values - each.reshape(rows * 2, columns * 2, features),
                           channels)
        if allowed is None:
            return off
        fine = (np.abs(off) <= allowed[None, None, :]).all(axis=2) | ~quarter_known
        return fine.reshape(rows, 2, columns, 2).all(axis=(1, 3))

    seed_quarters = np.repeat(np.repeat(is_seed, 2, axis=0), 2, axis=1) & quarter_known
    quarter_limits = _spread_limits(quarters_pass(expect, None)[seed_quarters], floors)

    ring = np.ones((3, 3), np.uint8)
    for _ in range(rows + columns):
        near = cv2.dilate(empty.astype(np.uint8), ring) > 0
        more = (near & ~empty & usable & (count >= LID_FIT_MIN_CELLS)
                & (np.abs(diffs) <= limits[None, None, :]).all(axis=2))
        if more.any():
            more &= quarters_pass(expect, quarter_limits)
        if not more.any():
            break
        empty |= more
        expect, count, _ = _fit_planes(coarse, empty, LID_FIT_REACH, steepest)
        diffs = _model_diffs(coarse - expect, channels)

    # The 1 mm cells against the background read from the coarse cells.
    def to_cells(image: np.ndarray, interp: int) -> np.ndarray:
        return cv2.resize(image, (columns * m, rows * m), interpolation=interp)[:hc, :wc]

    expect = to_cells(expect, cv2.INTER_LINEAR).reshape(hc, wc, features)
    known = to_cells((count >= LID_FIT_MIN_CELLS).astype(np.uint8), cv2.INTER_NEAREST) > 0
    # The spread of bare background is measured away from the rim of the
    # empty area. A coarse cell at the rim may hold a part of a photo.
    inner = cv2.erode(empty.astype(np.uint8), ring, borderValue=1)
    if inner.sum() < 4 * LID_FIT_MIN_CELLS:
        inner = empty.astype(np.uint8)
    bare = (to_cells(inner, cv2.INTER_NEAREST) > 0) & clean
    diffs = _model_diffs(values - expect, channels)
    limits = _spread_limits(diffs[bare], floors)
    # The same test for the mean over 3x3 cells, which shows a smaller
    # difference. Marked cells are left out of the mean, so that a photo
    # does not spill into the cells next to it.
    weight = clean.astype(np.float32)
    share = np.maximum(cv2.blur(weight, (3, 3)), 1e-6)
    area = np.dstack([cv2.blur(diffs[:, :, f] * weight, (3, 3)) / share
                      for f in range(diffs.shape[2])])
    area_limits = _spread_limits(area[bare], floors)
    off = np.abs(diffs) > limits[None, None, :]
    off |= ((np.abs(area) > area_limits[None, None, :])
            & (diffs * np.sign(area) > 0.5 * area_limits[None, None, :]))
    if not dark:
        # A real lid gets darker toward a print, by several levels over
        # a few millimeters, and lighter where the lamp glares. So on a
        # light background the brightness of one area proves nothing. It
        # is used along whole sides instead, where a sharp step can be
        # told from such a slope (see _band_edges).
        off[:, :, 0] = False
    not_empty = off.any(axis=2) & known & clean
    full_h, full_w = pixels.shape[:2]
    return _LidModel(values, expect, known, diffs, limits, not_empty,
                     (w / full_w / n, h / full_h / n))


def _model_regions(mask: np.ndarray, marked: np.ndarray, model: _LidModel, regions, labels,
                   full_shape, dpi: float | None, cleared, px_per_inch: float | None,
                   work_dpi: float = WORK_DPI, small: list | None = None):
    """Add what the empty-area model found to the regions of the pixel tests.

    mask, regions, labels: the regions that the pixel tests gave.
    marked: the marked pixels they were made from.
    work_dpi: resolution of the working copy.
    small: the labels of the regions that the size rules dropped. When
        the regions are formed again, the list is filled anew.

    The cells that the model calls not empty are marked too, and the
    regions are formed again. A region that became larger this way is
    kept only when it is close to a rectangle, no bigger than one print,
    and holds at most one of the old regions. Otherwise the old regions
    stay as they were, so the model can add to a clean scan but not spoil
    it.

    Where the old region was a clean rectangle by itself, its rectangle is
    kept: its sides come from sharp edges. The larger outline is stored in
    region.outer, and the side search uses it to know how far to look.

    Returns (regions, label image).
    """
    wh, ww = mask.shape
    n = LID_CELL_PX
    hc, wc = model.not_empty.shape
    marks = np.zeros((wh, ww), np.uint8)
    marks[:hc * n, :wc * n] = cv2.resize(model.not_empty.astype(np.uint8) * 255, (wc * n, hc * n),
                                         interpolation=cv2.INTER_NEAREST)
    both = cv2.bitwise_or(marked, marks)
    # A cell next to a photo holds a part of its shadow or of its blurred
    # edge, and in a JPEG file the ripples of the edge reach RIPPLE_PX
    # pixels of the scan. Such a rim alone changes nothing.
    k = 2 * max(2 * n, int(math.ceil(RIPPLE_PX * ww / full_shape[1])) + n) + 1
    grown = _regions_from_marks(both, px_per_inch, work_dpi, seen=mask, rim=k)
    rim = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if cv2.countNonZero(cv2.bitwise_and(grown, cv2.bitwise_not(rim))) < n * n * LID_MIN_NEW_CELLS:
        return regions, labels
    full_h, full_w = full_shape[:2]
    # Where each old region lies in a label image of the new mask.
    old_pixels = [labels == old.label for old in regions]

    def acceptable(region: _Region) -> bool:
        if region.fill < MIN_FILL:
            return False
        if dpi is not None:
            return not _is_too_big(region.width, region.height, dpi)
        return region.width * region.height <= TOO_BIG_AREA_FRACTION_NO_DPI * full_w * full_h

    def old_inside(new_labels: np.ndarray) -> dict[int, list[_Region]]:
        """The old regions that lie in each region of a new mask, by label."""
        inside: dict[int, list[_Region]] = {}
        for old, pixels_of in zip(regions, old_pixels):
            seen = new_labels[pixels_of]
            seen = seen[seen > 0]
            if seen.size:
                inside.setdefault(int(np.bincount(seen).argmax()), []).append(old)
        return inside

    first, first_labels = _rough_regions(grown, full_shape, dpi, cleared, work_dpi=work_dpi)
    holds = old_inside(first_labels)
    kept = {region.label for region in first
            if acceptable(region) and len(holds.get(region.label, [])) <= 1}
    # Everything else goes back to what the pixel tests gave. That also
    # covers a region that the size rules dropped from the new mask.
    undo = ~np.isin(first_labels, list(kept)) & (grown > 0)
    final = grown.copy()
    final[undo] = mask[undo]
    if not (final != mask).any():
        return regions, labels
    if small is not None:
        small.clear()
    out, out_labels = _rough_regions(final, full_shape, dpi, cleared, work_dpi=work_dpi,
                                     small=small)
    holds = old_inside(out_labels)
    for index, region in enumerate(out):
        inside = holds.get(region.label, [])
        if len(inside) == 1 and inside[0].fill >= MIN_FILL and acceptable(region):
            old = inside[0]
            sharper = _Region(region.label, old.center, old.width, old.height, old.angle,
                              old.fill, old.touches, old.contour)
            sharper.outer = region.contour
            out[index] = sharper
    return out, out_labels


# ---------------------------------------------------------------------------
# Pass 2: exact edges at full resolution
# ---------------------------------------------------------------------------


def _side_frames(center, width, height, angle):
    """Return the 4 sides of a rectangle as (middle point, along, inward, length)."""
    a = math.radians(angle)
    u = np.array([math.cos(a), math.sin(a)])
    v = np.array([-math.sin(a), math.cos(a)])
    c = np.array(center, dtype=np.float64)
    return [
        (c - v * height / 2.0, u, v, width),     # top
        (c + v * height / 2.0, u, -v, width),    # bottom
        (c - u * width / 2.0, v, u, height),     # left
        (c + u * width / 2.0, v, -u, height),    # right
    ]


def _cross_gradient(pixels: np.ndarray, origin, along, inward, use: int, t0: int, t1: int,
                    step: int, signed: bool = False, samples: int = EDGE_SAMPLES_PER_SIDE):
    """Measure the brightness change across one side of a rectangle.

    The strip from t0 to t1 pixels in from the side (negative is outside) is
    cut out and averaged over short stretches along the side, which lowers
    the noise. Returns (change per pixel, shape (t1 - t0 - 2 * step, number
    of stretches), length of one stretch in pixels). Row i of the result
    lies t0 + step + i + 0.5 pixels in from the side.

    With signed=True two more values come back, both with the same shape:
    the change of the mean brightness with its sign (positive means lighter
    further in), and the mean brightness itself.
    """
    strip = _sample_strip(pixels, origin, along, inward, use, t0, t1)
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    bin_len = max(4, use // samples)
    bins = use // bin_len
    rows = strip.shape[0]
    binned = strip[:, :bins * bin_len].reshape(rows, bins, bin_len, -1)
    if binned.shape[3] > 1:
        # The same values as binned.mean(axis=2), made faster: with the
        # colors as the last axis, NumPy adds the places of a stretch one
        # after the other and then divides by their count.
        prof = binned[:, :, 0].copy()
        for k in range(1, bin_len):
            prof += binned[:, :, k]
        prof = np.true_divide(prof, np.intp(bin_len), out=prof, casting="unsafe")
    else:
        prof = binned.mean(axis=2)
    if step > 1:
        prof = cv2.blur(prof, (1, step))
        if prof.ndim == 2:
            # OpenCV drops the last axis of a one-channel image.
            prof = prof[:, :, None]
    change = prof[2 * step:] - prof[:-2 * step]
    # Strongest channel.
    grad = _channel_max(np.abs(change)) / 2.0
    if signed:
        return grad, bin_len, _channel_mean(change) / 2.0, _channel_mean(prof[step:-step])
    return grad, bin_len


def _rim_edge(grad: np.ndarray, rise: np.ndarray, level: np.ndarray, first: int,
              window: int, threshold: float, flat: int) -> int | None:
    """Find the place where a shadow ends at lighter paper, or None.

    grad, rise, level: at one place along the side, for each distance from
        it: the change across the side without and with its sign, and the
        brightness. first: the first clear change, counted from outside.
        window: how many rows from there are looked at. flat: how many
        rows the darkest part of a shadow may be wide.

    A shadow lies on the lid, right against the paper. Going in from the
    lid the scan gets darker where the shadow starts. Where it gets lighter
    again, the shadow has ended and the paper starts. A stronger change
    further in is then the inner end of a pale rim, and the rim is part of
    the photo.

    The rise counts when the first change is a darkening, the rise follows
    that darkening directly, the dip is not darker than
    RIM_SHADOW_MIN_SHARE of the lid, and the rise brings back at least
    RIM_RECOVER_SHARE of the brightness lost since the lid. A rise with
    nothing darker before it does not count: the side that faces the lamp
    of a scanner has a glare on the lid, which gets lighter up to the
    paper edge.

    A dark line along the very edge of a picture, with a lighter part of
    the picture behind it, gives the same pixels. The caller checks the
    places found along the whole side against each other for that reason.
    """
    if rise[first] >= 0.0:
        return None
    weak = RIM_RISE_FACTOR * threshold
    last = min(first + window, len(grad) - 1)
    # The darkening that starts at the first change.
    dark_end = first
    while dark_end < last and rise[dark_end + 1] < -weak:
        dark_end += 1
    rising = rise[dark_end:min(dark_end + flat + 1, last) + 1] > weak
    if not rising.any():
        return None
    start = dark_end + int(np.argmax(rising))
    stop = start
    while stop < last and rise[stop + 1] > weak:
        stop += 1
    lid = float(level[max(first - 1, 0)])
    darkest = float(level[first:start + 1].min())
    after = float(level[min(stop + 1, len(level) - 1)])
    if (lid - darkest > 0.0 and darkest >= RIM_SHADOW_MIN_SHARE * lid
            and after - darkest >= RIM_RECOVER_SHARE * (lid - darkest)):
        return start + int(np.argmax(grad[start:stop + 1]))
    return None


def _shadow_end_line(s: np.ndarray, ends: np.ndarray, starts: np.ndarray, bins: int,
                     enough: int, tolerance: float) -> tuple[float, float] | None:
    """Find the paper edge of a side from the places where its shadow ends.

    s: position of each measured place along the side.
    ends: distance from the side where a shadow ends at lighter paper, or
        nan where the place shows no such end (see _rim_edge).
    starts: distance where the first darkening is strongest at each place.

    Only where a shadow ends at lighter paper does the scan show where the
    paper starts. Elsewhere the strongest change may lie in the shadow, or
    on the inner end of a pale rim. So the ends give the edge when enough
    places show one and they lie on one straight line.

    A dark line in the picture, close to its edge, also gives a dip with a
    rise behind it. The check for that: the paper edge is parallel to the
    line where its shadow starts, and the starts form a line along the
    whole side. Ends that run at a slant to the starts are not used.

    Returns (offset, slope) of the edge line, as _fit_line gives them, or
    None when the ends are not used.
    """
    has = ~np.isnan(ends)
    few = max(6, int(RIM_MIN_SIDE_FRACTION * bins))
    if has.sum() < few:
        return None
    end_fit = _fit_line(s[has], ends[has], tolerance)
    start_fit = _fit_line(s, starts, tolerance)
    if (end_fit is None or start_fit is None or end_fit[2].sum() < few
            or start_fit[2].sum() < enough):
        return None
    apart = abs(math.degrees(math.atan(end_fit[1])) - math.degrees(math.atan(start_fit[1])))
    if apart > SIDE_ANGLE_TOLERANCE:
        return None
    # The tilt comes from the line with more places on it.
    slope = end_fit[1] if end_fit[2].sum() >= 0.5 * bins else start_fit[1]
    agreed = np.nonzero(has)[0][end_fit[2]]
    return float(np.median(ends[agreed] - slope * s[agreed])), float(slope)


def _wavy_edge(s: np.ndarray, t: np.ndarray, g: np.ndarray, fit, bins: int,
               tolerance: float, threshold: float, nominal_dpi: float):
    """Tell whether the places measured along a side follow a wavy edge.

    s, t, g: for each place, its position along the side, its distance
        from the side, and the strength of the change there.
    fit: the straight line through the places, from _fit_line, or None.

    Returns the line through the middle of the wavy edge, in the form
    _fit_line gives, or None when the edge is not wavy. The limits are
    explained at WAVY_MIN_COVER.
    """
    px_per_mm = nominal_dpi / MM_PER_INCH
    wide = _fit_line(s, t, 0.5 * WAVY_BAND_MM * px_per_mm)
    if wide is None or wide[2].sum() < WAVY_MIN_COVER * bins:
        return None
    if float(np.median(g[wide[2]])) < WAVY_EDGE_FACTOR * threshold:
        return None
    low, high = np.percentile((t - wide[0] - wide[1] * s)[wide[2]], [10, 90])
    if high - low < max(WAVY_MIN_SPREAD_MM * px_per_mm, WAVY_MIN_SPREAD_PX):
        return None
    # Two straight lines next to each other are not a wavy edge.
    on_first = fit[2] if fit is not None else np.zeros(len(s), dtype=bool)
    on_both = int(on_first.sum())
    if (~on_first).sum() >= 6:
        second = _fit_line(s[~on_first], t[~on_first], tolerance)
        if second is not None:
            on_both += int(second[2].sum())
    if on_both >= WAVY_MAX_TWO_LINES * len(s):
        return None
    return wide


def _moving_median(padded: np.ndarray, window: int, axis: int) -> np.ndarray:
    """The median over each run of `window` values along an axis.

    Gives what np.median over np.lib.stride_tricks.sliding_window_view
    gives, value for value. For an odd window with no nan the median is
    one of the values, the middle one, and a partial sort finds it at a
    fifth of the cost of np.median.
    """
    views = np.lib.stride_tricks.sliding_window_view(padded, window, axis=axis)
    if window % 2 == 0 or np.isnan(padded).any():
        return np.median(views, axis=-1)
    middle = np.array(views)  # a copy of every window, sorted in place
    middle.partition(window // 2, axis=-1)
    return middle[..., window // 2]


def _sharp_changes(grad: np.ndarray, window: int, threshold: float) -> np.ndarray:
    """Tell where the change across a side is sharp. Returns a mask like grad.

    Sharp means more than the threshold above the usual change within
    `window` rows to either side. This leaves out the smooth shading inside
    a picture, which changes just as much but everywhere. The usual change
    is the median, so a second line close by does not hide the first.
    """
    padded = np.pad(grad, ((window, window), (0, 0)), mode="reflect")
    return grad - _moving_median(padded, 2 * window + 1, axis=0) > threshold


def _edge_points(pixels: np.ndarray, middle, along, inward, length: float,
                 nominal_dpi: float, label_img: np.ndarray | None = None,
                 own_label: int = 0, far_end: float | None = None,
                 span: tuple[float, float] | None = None,
                 samples: int = EDGE_SAMPLES_PER_SIDE,
                 far_start: float | None = None,
                 ) -> tuple[np.ndarray, float, bool] | None:
    """Find the paper edge along one side of a rough rectangle.

    label_img: the working-copy label image as float32, with own_label the
        label of this photo. The search stays clear of every other region,
        so the edge of a neighboring photo is never taken for this one's.
        It also stays inside the scan and out of the strips cleared along
        the scan edges (label -1).
    far_end: None for the usual search close to the rough side. A number
        asks for the far search instead: it covers the lid from
        SEARCH_FAR_INCHES outside the side up to far_end pixels from the
        side (negative means outside).
    span: None for the usual search. Two numbers ask for a line parallel
        to the rough side instead, between these two distances from the
        side in pixels (negative means outside). The line must be sharp and
        show along most of the side. The outermost such line is taken.

    samples: number of places along the side where the edge is measured.
    far_start: for the far search only. The search starts at most this
        many pixels outside the side. Further out lies another print.

    Returns (edge points in full-resolution coordinates, slope of the fitted
    line relative to the rough side, True for a wavy edge), or None when no
    clear edge was found. For a wavy edge the points are the places
    measured along it. They do not lie on one line.
    """
    step = max(1, int(round(nominal_dpi / 300.0)))
    far = far_end is not None
    parallel = span is not None
    if far:
        out_px = int(round(SEARCH_FAR_INCHES * nominal_dpi))
        if far_start is not None:
            out_px = min(out_px, int(math.floor(far_start)))
        in_px = int(math.floor(far_end))
        min_share = FAR_MIN_SIDE_FRACTION
        if out_px + in_px < 8 * step:
            return None
    else:
        out_px = max(4, int(round(SEARCH_OUT_INCHES * nominal_dpi)))
        in_px = max(4, int(round(SEARCH_IN_INCHES * nominal_dpi)))
        min_share = PARALLEL_MIN_SIDE_FRACTION if parallel else MIN_SIDE_INLIER_FRACTION
    use = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION))
    if use < 24:
        return None
    origin = middle - along * (use / 2.0)
    grad, bin_len, rise, level = _cross_gradient(pixels, origin, along, inward, use, -out_px,
                                                 in_px, step, signed=True, samples=samples)
    n, bins = grad.shape
    rows = out_px + in_px
    window = max(2, int(round(SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH)))
    usable = np.ones(grad.shape, dtype=bool)
    if label_img is not None:
        # Leave out everything from another region outward, with some room.
        full_h, full_w = pixels.shape[:2]
        scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
        keep_off = max(1, int(round(NEIGHBOR_KEEP_OFF_MM * nominal_dpi / MM_PER_INCH)))
        if far:
            keep_off = max(keep_off, RIPPLE_PX)
        # The labels are read keep_off rows further out than the strip. A
        # region that ends just beyond the strip is then kept away from
        # as well.
        labels = _sample_strip(label_img, origin, along, inward, use, -out_px - keep_off, in_px,
                               interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
        labels = labels[:, :bins * bin_len].reshape(rows + keep_off, bins, bin_len)
        other = ((labels > 0) & (labels != own_label)).any(axis=2).astype(np.uint8)
        # Also leave out what is off the scan or in a cleared edge strip.
        off_scan = (labels[keep_off:] < 0).any(axis=2).astype(np.uint8)
        if far:
            other[keep_off:] |= off_scan
        near_other = cv2.dilate(other, np.ones((2 * keep_off + 1, 1), np.uint8))
        # The room is not kept on this photo's own region. A rough region
        # is a little larger than the paper. So the paper edge of this
        # photo lies on its own region, and the edge of the other photo
        # lies on the other region, also where a narrow gap leaves less
        # room between the two than is kept.
        own = (labels == own_label).all(axis=2)
        other = ((near_other > 0) & ~own).astype(np.uint8) | other
        other = other[keep_off:]
        other |= off_scan
        # Row 0 is the outermost row. A row is blocked when it, or any row
        # further in, lies on another region.
        blocked = np.maximum.accumulate(other[::-1], axis=0)[::-1].astype(bool)
        usable = ~blocked[:n]
        grad = np.where(usable, grad, 0.0)
    # Noise level from the outer rows, which lie on the bare background.
    # The far search has only such rows.
    outer = n if far else max(2, (out_px - step) // 2)
    quiet = grad[:outer][usable[:outer]]
    if quiet.size < 16:
        quiet = grad[usable]
    noise = float(np.median(quiet)) if quiet.size else 0.0
    threshold = max(EDGE_MIN_GRADIENT, EDGE_NOISE_FACTOR * noise)

    above = grad > threshold
    tolerance = LINE_INLIER_PX * max(1.0, nominal_dpi / 300.0)
    if parallel:
        # A row of grad is one distance from the side. A row is a line when
        # there is a sharp change within the line tolerance of it at most
        # places along the side.
        clear = np.where(_sharp_changes(grad, window, threshold), grad, 0.0).astype(np.float32)
        half = int(math.ceil(tolerance))
        near = cv2.dilate(clear, np.ones((2 * half + 1, 1), np.uint8))
        enough = (near > 0).mean(axis=1) >= PARALLEL_MIN_SIDE_FRACTION
        strength = np.where(enough, clear.sum(axis=1), 0.0)
        depth = -out_px + step + np.arange(n) + 0.5
        inside = enough & (depth >= span[0] - tolerance) & (depth <= span[1] + tolerance)
        if not inside.any():
            return None
        # As in the usual search: the outermost line, then the strongest
        # line within the width of a shadow.
        best = int(np.argmax(inside))
        best += int(np.argmax(strength[best:best + window + 1]))
        deeper = strength[best + 1:best + 1 + RIPPLE_PX]
        if deeper.size and deeper.max() >= RIPPLE_RATIO * max(float(strength[best]), 1e-6):
            jump = best + 1 + int(np.argmax(deeper))
            # Only a ripple is passed over: the lid looks the same on both
            # sides of it.
            before = level[max(best - 2 * step - 2, 0):max(best - 2 * step, 1)]
            between = level[best + 2 * step:max(jump - 2 * step, best + 2 * step + 1)]
            # With nothing to compare, the outer line is taken for a ripple.
            if not (before.size and between.size) or abs(
                    float(np.median(between)) - float(np.median(before))) < RIPPLE_BAND_LEVELS:
                best = jump
        lo = max(0, best - half)
        picked = lo + np.argmax(grad[lo:best + half + 1], axis=0)
        found = near[best] > 0
    else:
        picked = np.argmax(above, axis=0)
        found = above.any(axis=0)
    def place(r: int, j: int) -> float:
        """Distance of a picked row from the side, to a part of a pixel."""
        # Parabola through the peak and its neighbors.
        shift = 0.0
        if 0 < r < n - 1:
            g0, g1, g2 = grad[r - 1, j], grad[r, j], grad[r + 1, j]
            denom = g0 - 2.0 * g1 + g2
            if denom < 0:
                shift = float(np.clip(0.5 * (g0 - g2) / denom, -0.5, 0.5))
        return -out_px + step + r + shift + 0.5

    s_list, t_list, g_list, rim_list, near_list, row_list = [], [], [], [], [], []
    for j in np.nonzero(found)[0]:
        r = int(picked[j])
        if not parallel:
            # The paper edge is the strongest change close to the first one.
            first = r
            r += int(np.argmax(grad[r:r + window + 1, j]))
            if not far:
                # Two more readings of the same place. Where the first
                # darkening is strongest: the unbroken run of clear changes
                # that starts at the first change. And where a shadow ends
                # at lighter paper, if it does.
                run_end = first
                while run_end < min(first + window, n - 1) and above[run_end + 1, j]:
                    run_end += 1
                near_row = first + int(np.argmax(grad[first:run_end + 1, j]))
                near_list.append((place(near_row, j), float(grad[near_row, j]), near_row))
                rim_row = _rim_edge(grad[:, j], rise[:, j], level[:, j], first, window,
                                    threshold, 2 * step)
                rim_list.append(math.nan if rim_row is None else place(rim_row, j))
        s_list.append((j + 0.5) * bin_len)
        t_list.append(place(r, j))
        g_list.append(float(grad[r, j]))
        row_list.append((r, j))
    if len(s_list) < max(6, int(min_share * bins)):
        return None
    s = np.array(s_list)
    t = np.array(t_list)
    if parallel:
        # The places were picked on one parallel line already.
        points = origin[None, :] + s[:, None] * along[None, :] + t[:, None] * inward[None, :]
        return points, 0.0, False
    enough = max(6, int(min_share * bins))
    fit = _fit_line(s, t, tolerance)
    strongest = (t, g_list, row_list)
    if not far and len(s) >= WAVY_MIN_COVER * bins and (
            fit is None or fit[2].sum() < WAVY_MAX_STRAIGHT * bins):
        # A clear edge nearly everywhere, but not on one line.
        wide = _wavy_edge(s, t, np.array(g_list), fit, bins, tolerance, threshold, nominal_dpi)
        if wide is not None:
            if samples < WAVY_SAMPLES:
                # Once more at more places, to catch every tip of the edge.
                fine = _edge_points(pixels, middle, along, inward, length, nominal_dpi,
                                    label_img, own_label, samples=WAVY_SAMPLES)
                if fine is not None and fine[2]:
                    return fine
            points = (origin[None, :] + s[wide[2], None] * along[None, :]
                      + t[wide[2], None] * inward[None, :])
            return points, wide[1], True
    if not far:
        shadow_end = _shadow_end_line(s, np.array(rim_list),
                                      np.array([near[0] for near in near_list]), bins,
                                      enough, tolerance)
        middle_s = use / 2.0
        if (shadow_end is not None and fit is not None
                and fit[2].sum() >= RIM_CLEAN_LINE_SHARE * len(s)
                and shadow_end[0] + shadow_end[1] * middle_s
                > fit[0] + fit[1] * middle_s - 0.5 * tolerance):
            # The strongest changes lie on one clean line, and that line is
            # the same as the line of the ends or lies further out. Further
            # out means that the ends found are rises inside the picture,
            # behind a dark line along its edge. The box must not move in
            # to them. So against a clean line the ends are used only
            # where they move a side out, to keep a pale rim.
            shadow_end = None
        if shadow_end is not None:
            # The line itself, at every place that was measured. The places
            # it rests on may all lie at one end of the side.
            offset, slope = shadow_end
            t = offset + slope * s
            points = origin[None, :] + s[:, None] * along[None, :] + t[:, None] * inward[None, :]
            return points, slope, False
    if (fit is None or fit[2].sum() < enough) and near_list:
        # A line in the picture, close behind a weak paper edge, takes
        # part of the places. The first changes alone may still be a line.
        t = np.array([near[0] for near in near_list])
        g_list = [near[1] for near in near_list]
        row_list = [(near[2], row[1]) for near, row in zip(near_list, row_list)]
        fit = _fit_line(s, t, tolerance)
    voted = False
    if not far and (fit is None or fit[2].sum() < enough):
        # A paper edge that shows along a part of the side only. Lid
        # colored patches of the picture take the other places.
        t, g_list, row_list = strongest
        fit = _fit_line_by_votes(s, t, tolerance)
        voted = True
    if fit is None:
        return None
    offset, slope, inliers = fit
    if inliers.sum() < enough:
        return None
    if not far:
        # Places with an edge further out than the line. A weak change close
        # to the line is a JPEG ripple of the edge on the line.
        g = np.array(g_list)
        out = offset + slope * s - t
        ripple = (out <= RIPPLE_PX) & (g * RIPPLE_RATIO < float(np.median(g[inliers])))
        for k in np.nonzero(ripple & (out > window))[0]:
            # A ripple leaves the lid as it was. A change that stays, up to
            # the line, is the edge of something.
            r, j = row_list[k]
            before = level[max(r - 2 * step - 2, 0):max(r - 2 * step, 1), j]
            between = level[r + 2 * step:max(r + int(out[k]) - 2 * step, r + 2 * step + 1), j]
            if before.size and between.size and abs(
                    float(np.median(between)) - float(np.median(before))) >= RIPPLE_BAND_LEVELS:
                ripple[k] = False
        # A line that holds only a part of the places is the paper edge
        # when the other places lie further in. With clear edges further
        # out, even a little, it is one stretch of a wavy edge or a line
        # in the picture.
        limit = tolerance if voted else window
        if ((out > limit) & ~ripple).sum() > MAX_OUTSIDE_FRACTION * bins:
            # The photo may reach further out than this line.
            return None
    points = origin[None, :] + s[inliers, None] * along[None, :] + t[inliers, None] * inward[None, :]
    return points, slope, False


def _agreeing_sides(turns: dict[int, float], rough_turn: float) -> list[int]:
    """Pick the sides that agree about the tilt of the photo.

    turns: for each side that was found, the turn it asks for in degrees.
    rough_turn: the turn that would lead back to the tilt of the rough
        rectangle.

    The answer is the largest group of sides whose turns lie within
    SIDE_ANGLE_TOLERANCE of one side's turn. With one side off, this is
    what the median of the four sides picks. Between two groups of the same
    size, the one closer to the rough rectangle wins. One side alone is no
    agreement: the list is then empty.
    """
    best: list[int] = []
    best_key = None
    for turn in turns.values():
        group = [i for i, other in turns.items() if abs(other - turn) <= SIDE_ANGLE_TOLERANCE]
        middle = float(np.median([turns[i] for i in group]))
        key = (len(group), -abs(middle - rough_turn))
        if best_key is None or key > best_key:
            best, best_key = group, key
    return best if len(best) >= 2 else []


class _Refined:
    """A rough rectangle after the correction at full resolution.

    found, dropped and far hold one flag per side, in the order of
    SIDE_NAMES. found: the side was measured at full resolution and used.
    dropped: an edge was measured there, but its tilt disagrees with the
    other sides, so it was not used. far: the side was moved out to a line
    that the far search found. A side that was not used keeps the extent of
    the rough region.

    tilt_agreed is False when two or more sides were measured and no two of
    them agree about the tilt.

    far_move: one number per side, in pixels. How far the line of the far
    search lies outside the place where the side was measured close by, or
    outside the rough side when nothing was measured there. 0 for a side
    that the far search did not move.
    """

    def __init__(self, center, width, height, angle, found, dropped, far, tilt_agreed=True,
                 wavy=None, far_move=None):
        self.center = center
        self.width = width
        self.height = height
        self.angle = angle
        self.found = found
        self.dropped = dropped
        self.far = far
        self.tilt_agreed = tilt_agreed
        # One flag per side: the edge is wavy and the side lies at its
        # outermost points.
        self.wavy = wavy if wavy is not None else [False] * 4
        self.far_move = far_move if far_move is not None else [0.0] * 4


def _fold_tilt(angle: float, width: float, height: float):
    """Fold a tilt back into -45..45 degrees.

    Returns (angle, width, height, order). A fold is a quarter turn of the
    frame, which swaps width and height and renames the sides: the old left
    side becomes the new top side, and so on. order[k] is the old number of
    the side that has number k afterwards, in the order of SIDE_NAMES.
    """
    if angle > 45.0:
        return angle - 90.0, height, width, (2, 3, 1, 0)
    if angle < -45.0:
        return angle + 90.0, height, width, (3, 2, 0, 1)
    return angle, width, height, (0, 1, 2, 3)


def _seam_side(region, seams, nominal_dpi: float):
    """A verified seam spanning the facing side of this cut region, if any.

    region: anything with center, width, height and angle (a _Region or a
    PhotoBox). seams: (start, end) points of shared edges fitted between
    rounded corner openings (see _anchored_seam). Returns (side, the two
    ends, the tilt of the seam folded to the tilt of the region, the
    number of the seam), or None.
    """
    allowance = SEAM_SIDE_DEPTH_MM * nominal_dpi / MM_PER_INCH
    for number, (a, b) in enumerate(seams):
        ends = np.array([a, b])
        for i, (middle, along, inward, length) in enumerate(_side_frames(
                region.center, region.width, region.height, region.angle)):
            depths = (ends - middle) @ inward
            positions = np.sort((ends - middle) @ along)
            # Both ends have to be near this side's corners. A T-junction
            # touching a side at just one point cannot set the print tilt.
            if (np.max(np.abs(depths)) <= allowance
                    and np.max(np.abs(positions - [-length / 2, length / 2])) <= 2 * allowance):
                angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                angle = region.angle + (angle - region.angle + 45) % 90 - 45
                return i, ends, angle, number
    return None


def _enclose_paper_edges(frames, side_points, turns, signs, far_points, nominal_dpi):
    """Enclose four independently measured straight edges of a skewed print."""
    lines = []
    for i, (_, along, inward, _) in frames:
        slope = signs[i] * math.tan(math.radians(turns[i]))
        normal = inward - slope * along
        offset = np.median(side_points[i] @ normal)
        if far_points[i] is not None:
            # A separate paper edge found further out takes precedence.
            distance = offset - np.median(far_points[i] @ normal)
            if distance > SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH:
                return None
        lines.append((normal, offset))
    points = []
    for horizontal, vertical in ((0, 2), (0, 3), (1, 3), (1, 2)):
        normals, offsets = zip(lines[horizontal], lines[vertical])
        points.append(np.linalg.solve(normals, offsets))
    center, (width, height), tilt = cv2.minAreaRect(np.asarray(points, np.float32))
    return center, _fold_tilt(tilt, width, height)


def _refine(pixels: np.ndarray, region: _Region, nominal_dpi: float,
            label_img: np.ndarray | None = None, marked: np.ndarray | None = None,
            keep_out: np.ndarray | None = None, seams=(), recover: bool = False) -> _Refined:
    """Correct a rough rectangle at full resolution.

    The tilt is corrected by the median over the sides that agree. When two
    or more sides were measured and no two of them agree, the tilt of the
    rough rectangle is used and every measured side counts as dropped.

    keep_out: None, or points on the outlines of other prints, shape
    (n, 2). The far search stops before the nearest of them, by the width
    of a shadow (SHADOW_MAX_MM) plus the room kept to a neighbor
    (NEIGHBOR_KEEP_OFF_MM). The shadow of the other print lies in that
    strip, and the lines beyond belong to that print.

    seams: shared edges fitted between rounded corner openings (see
    _anchored_seam), as (start, end) points. When one spans the corners of
    a side of this region, that side and the tilt follow it (see _seam_side).
    """
    center, width, height, angle = region.center, region.width, region.height, region.angle
    seam = _seam_side(region, seams, nominal_dpi)
    side_points: list[np.ndarray | None] = [None] * 4
    far_points: list[np.ndarray | None] = [None] * 4
    far_move = [0.0] * 4
    dropped = [False] * 4
    wavy = [False] * 4
    tilt_agreed = True
    # In these frames a small turn of the rectangle shows as the same slope
    # sign on the top and right sides, the opposite sign on the bottom and
    # left sides.
    signs = (1.0, -1.0, -1.0, 1.0)
    clipped = [False] * 4
    if region.touches and marked is not None:
        # Where most of a side lies off the glass, the scanner records
        # picture content up to the last row or column. There is too
        # little paper edge left to fit a line. Keep the visible extent
        # of the region on this side instead of fitting an interior line.
        h, w = pixels.shape[:2]
        work_pixel = nominal_dpi / _work_dpi(nominal_dpi)
        x, y = region.contour.T
        # Closing the rough mask can bridge a millimetre of bare lid
        # between the print and the glass edge. Count only outline pixels
        # that differed from the measured lid before closing.
        mh, mw = marked.shape
        paper = marked[(y * mh / h).astype(int), (x * mw / w).astype(int)] != 0
        x, y = x[paper], y[paper]
        counts = (np.count_nonzero(y < work_pixel), np.count_nonzero(y > h - work_pixel),
                  np.count_nonzero(x < work_pixel), np.count_nonzero(x > w - work_pixel))
        clipped = [count * work_pixel >= (1 - MIN_SIDE_INLIER_FRACTION) * length
                   for count, length in zip(counts, (width, width, height, height))]
    # Two rounds: the second starts from the corrected rectangle.
    for round_number in range(2):
        frames = [(i, frame) for i, frame in enumerate(_side_frames(center, width, height, angle))
                  if not clipped[i]]
        turns: dict[int, float] = {}
        wavy = [False] * 4
        for i, (middle, along, inward, length) in frames:
            found = _edge_points(pixels, middle, along, inward, length, nominal_dpi,
                                 label_img, region.label)
            if found is None:
                side_points[i] = None
                continue
            side_points[i] = found[0]
            wavy[i] = found[2]
            turns[i] = signs[i] * math.degrees(math.atan(found[1]))
        # A wavy edge gives its tilt less exactly. With two straight sides
        # or more, the tilt comes from those alone.
        straight = {i: value for i, value in turns.items() if not wavy[i]}
        if len(straight) >= 2:
            turns = straight
        turn = 0.0
        if len(turns) == 1:
            # One side cannot be checked against another. Its position is
            # used, its tilt is not, unless other sides lie on the scan
            # border: the rough rectangle then follows the straight border
            # of the scan, and the tilt of the print shows only on the side
            # that was measured.
            agree = list(turns)
            if any(clipped):
                turn = next(iter(turns.values()))
        else:
            agree = _agreeing_sides(turns, region.angle - angle)
            if agree:
                turn = float(np.median([turns[i] for i in agree]))
            elif turns:
                # No two sides agree: back to the tilt of the rough rectangle.
                turn = region.angle - angle
        if (recover and round_number == 1 and seam is None and len(turns) == 4
                and not any(wavy) and set(agree) in ({0, 1}, {2, 3})
                and max(turns.values()) - min(turns.values()) <= GAP_SCAN_RANGE
                and abs(turns[0] - turns[1]) <= SIDE_ANGLE_TOLERANCE
                and abs(turns[2] - turns[3]) <= SIDE_ANGLE_TOLERANCE):
            # The two opposite pairs are straight and agree internally, but
            # their tilts differ. Fit their four paper corners before cropping.
            skew = _enclose_paper_edges(frames, side_points, turns, signs, far_points, nominal_dpi)
            if skew is not None:
                center, (angle, width, height, order) = skew
                return _Refined(center, width, height, angle, [True] * 4, [False] * 4,
                                [far_points[i] is not None for i in order],
                                far_move=[far_move[i] for i in order])
        tilt_agreed = len(turns) < 2 or bool(agree)
        # A wavy side keeps its place even when its tilt disagrees.
        dropped = [i in turns and i not in agree and not wavy[i] for i in range(4)]

        if round_number == 0:
            # Look further out for a paper edge the rough rectangle missed.
            # The second round then measures that side from close by.
            for i, (middle, along, inward, length) in frames:
                end = -max(4, int(round(SEARCH_OUT_INCHES * nominal_dpi)))
                close = 0.0
                if side_points[i] is not None:
                    close = float(np.median((side_points[i] - middle[None, :]) @ inward))
                    end = min(end, close - RIPPLE_PX)
                start = None
                if keep_out is not None and len(keep_out):
                    # Stop before the nearest other print that lies
                    # outside this side.
                    off = keep_out - middle[None, :]
                    out = -(off @ inward)
                    beside = (np.abs(off @ along) <= length / 2.0) & (out > 0.0)
                    if beside.any():
                        start = float(out[beside].min()) - (
                            SHADOW_MAX_MM + NEIGHBOR_KEEP_OFF_MM) * nominal_dpi / MM_PER_INCH
                found = _edge_points(pixels, middle, along, inward, length, nominal_dpi,
                                     label_img, region.label, far_end=end, far_start=start)
                if found is None:
                    continue
                far_turn = signs[i] * math.degrees(math.atan(found[1]))
                if abs(far_turn - turn) <= SIDE_ANGLE_TOLERANCE:
                    move = close - float(np.median((found[0] - middle[None, :]) @ inward))
                    if side_points[i] is not None and _paper_edge_found(
                            pixels, (middle + inward * close, along, inward, length), move,
                            nominal_dpi):
                        # The far line belongs to something else.
                        continue
                    far_move[i] = move
                    side_points[i] = far_points[i] = found[0]
                    dropped[i] = False
                    wavy[i] = False
        else:
            for i, (middle, along, inward, length) in frames:
                if dropped[i]:
                    # Second chance for a side that disagrees: a line
                    # parallel to the sides that agree, in the stretch the
                    # dropped line runs through. The frames already have
                    # their tilt.
                    depth = (side_points[i] - middle[None, :]) @ inward
                    found = _edge_points(pixels, middle, along, inward, length, nominal_dpi,
                                         label_img, region.label,
                                         span=(float(depth.min()), float(depth.max())))
                    if found is not None:
                        side_points[i] = found[0]
                        dropped[i] = False
                if far_points[i] is not None and (dropped[i] or side_points[i] is None):
                    # The far line of the first round was parallel and
                    # clear. It stays when the close search loses it.
                    side_points[i] = far_points[i]
                    dropped[i] = False
                    wavy[i] = False
                elif far_points[i] is not None:
                    # The close search may also go back to the edge of the
                    # picture, which is stronger than the paper edge. The
                    # far line then stays as well. Within the width of a
                    # shadow the close search measures the same edge.
                    shift = float(np.median((side_points[i] - middle[None, :]) @ inward)
                                  - np.median((far_points[i] - middle[None, :]) @ inward))
                    if shift > SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH:
                        side_points[i] = far_points[i]
                        wavy[i] = False

        angle += turn
        if seam is not None:
            # A clipped outer side follows the glass and can force a rough
            # box horizontal. Use the independently fitted shared edge.
            side, points, angle, _ = seam
            side_points[side] = points
            dropped[side] = wavy[side] = False
        for i in range(4):
            if dropped[i]:
                side_points[i] = None

        a = math.radians(angle)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        cu, cv = region.contour @ u, region.contour @ v
        fallback = [cv.min(), cv.max(), cu.min(), cu.max()]
        axes = [v, v, u, u]
        # Sides placed at their outermost place, as a wavy side is.
        outermost = list(wavy)
        if round_number == 1:
            for i in range(4):
                if clipped[i] and side_points[i] is None:
                    # The tilt is known now. Where the print runs off the
                    # scan at a slant, part of this side still lies on it.
                    side_points[i] = _clipped_side_edge(pixels, region, i, fallback, u, v,
                                                        nominal_dpi, label_img, marked)
                    outermost[i] = side_points[i] is not None
        margin = WAVY_MARGIN_MM * nominal_dpi / MM_PER_INCH
        pos = []
        for i in range(4):
            if side_points[i] is None:
                pos.append(float(fallback[i]))
            elif outermost[i]:
                # The outermost place but one, so that a speck does not
                # count, and a little room for the tips between the places.
                along_axis = np.sort(side_points[i] @ axes[i])
                pos.append(float(along_axis[1] - margin if i in (0, 2)
                                 else along_axis[-2] + margin))
            else:
                pos.append(float(np.median(side_points[i] @ axes[i])))
        top, bottom, left, right = pos
        width, height = right - left, bottom - top
        if width <= 1 or height <= 1:
            return _Refined(region.center, region.width, region.height, region.angle,
                            [False] * 4, [False] * 4, [False] * 4)
        mid = u * (left + right) / 2.0 + v * (top + bottom) / 2.0
        center = (float(mid[0]), float(mid[1]))

    angle, width, height, order = _fold_tilt(angle, width, height)
    return _Refined(center, width, height, angle,
                    [side_points[i] is not None for i in order],
                    [dropped[i] for i in order],
                    [far_points[i] is not None for i in order], tilt_agreed,
                    [wavy[i] and side_points[i] is not None for i in order],
                    [far_move[i] if far_points[i] is not None else 0.0 for i in order])


def _clipped_side_edge(pixels: np.ndarray, region: _Region, side: int, extent, u, v,
                       nominal_dpi: float, label_img: np.ndarray | None,
                       marked: np.ndarray):
    """Measure the paper edge on the part of a clipped side that lies on the scan.

    A side that lies mostly off the scan keeps the extent of the rough
    region (see _refine). A tilted print that runs off the scan crosses the
    scan edge, so near one end of such a side the paper edge lies on the
    scan, with a wedge of lid between it and the scan edge. Closing the
    rough mask bridges the thin end of that wedge, so the rough extent can
    lie up to the closing width (CLOSE_INCHES, plus one working-copy pixel)
    outside the paper. The paper edge is looked for as a line parallel to
    the side, from the rough side in to that width. Further in lies the
    picture: a line there is no reason to move the side, since a print that
    runs straight off the scan has the edge of its picture, or of a white
    border, there.

    How much of the side lies on the scan depends on the depth of the
    line. So the depths are tried from the rough side in, one line
    tolerance at a time, each on the stretch where a line at that depth
    lies on the scan, and the first line found is taken. It is the paper
    edge only when what lies outside it on the scan, beyond its shadow, is
    lid (see _lid_outside; marked: the 0/255 working-copy mask of the pixel
    tests). A line in the picture of a print that runs off the scan has
    paper outside it.

    A wavy (deckled) edge also shows such a line, through the inner part
    of its waves, and on a short stretch the few places measured do not
    tell a wavy edge from a straight one. So _refine places the side as a
    wavy side: at the outermost place but one, with a little room.

    extent: the rough positions of the four sides along v, v, u and u (top,
    bottom, left, right), u and v: the axes of the tilt found. Returns the
    edge points, or None when no such line shows.
    """
    h, w = pixels.shape[:2]
    work_dpi = _work_dpi(nominal_dpi)
    close = max(3, int(round(CLOSE_INCHES * work_dpi)) | 1)
    reach = (close + 1) * nominal_dpi / work_dpi
    tolerance = LINE_INLIER_PX * max(1.0, nominal_dpi / 300.0)
    axis, other = (v, u) if side < 2 else (u, v)
    inward = axis if side in (0, 2) else -axis
    low, high = (extent[2], extent[3]) if side < 2 else (extent[0], extent[1])
    start = axis * extent[side] + other * low
    step = other * (high - low)
    depth = 0.0
    while depth <= reach:
        # The stretch where a line a tolerance less deep lies on the scan:
        # line + t * step for t in [t0, t1]. A line at this depth lies on
        # the scan there as well.
        line = start + max(depth - tolerance, 0.0) * inward
        t0, t1 = 0.0, 1.0
        for k, size in ((0, w), (1, h)):
            for bound, sign in ((0.0, 1.0), (size - 1.0, -1.0)):
                # sign * (line[k] + t * step[k] - bound) >= 0
                a, b = sign * step[k], sign * (line[k] - bound)
                if abs(a) < 1e-9:
                    if b < 0:
                        t1 = -1.0
                elif a > 0:
                    t0 = max(t0, -b / a)
                else:
                    t1 = min(t1, -b / a)
        length = (t1 - t0) * float(np.hypot(*step))
        if length > 0:
            middle = start + step * (t0 + t1) / 2.0
            found = _edge_points(pixels, middle, other, inward, length, nominal_dpi, label_img,
                                 region.label, span=(depth - tolerance, depth + tolerance))
            # The search may settle up to a shadow width further in than
            # asked.
            if found is not None:
                found_depth = float(np.median((found[0] - middle[None, :]) @ inward))
                if found_depth > reach or not _lid_outside(
                        marked, pixels.shape, middle, other, inward, length, found_depth,
                        SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH):
                    return None
                return found[0]
        depth += tolerance
    return None


def _lid_outside(marked: np.ndarray, shape, middle, along, inward, length: float,
                 depth: float, shadow: float) -> bool:
    """Tell whether the strip outside a line found on a side is mostly lid.

    The strip runs along the side (middle, along, length) from the side
    itself in toward the line, depth pixels in, as far as it lies on the
    scan. Lid means a working-copy pixel that the pixel tests did not mark.
    The shadow of a paper edge, up to shadow pixels wide, lies next to the
    line and is marked, so the strip ends that far from the line. When that
    leaves no working-copy pixel, the outermost one counts alone.
    """
    h, w = shape[:2]
    mh, mw = marked.shape
    pixel = w / mw
    s = np.arange(-length / 2.0, length / 2.0, pixel)
    t = np.arange(pixel / 2.0, max(depth - shadow, pixel), pixel)
    points = (middle[None, None, :] + s[:, None, None] * along[None, None, :]
              + t[None, :, None] * inward[None, None, :]).reshape(-1, 2)
    on = ((points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0)
          & (points[:, 1] < h))
    if not on.any():
        return True
    x = (points[on, 0] * mw / w).astype(int)
    y = (points[on, 1] * mh / h).astype(int)
    return bool(np.count_nonzero(marked[y, x]) * 2 <= x.size)


def _paper_edge_found(pixels: np.ndarray, frame, move: float, nominal_dpi: float) -> bool:
    """Tell whether a side that was measured close by lies on the paper edge already.

    frame: the side where the close search measured it. move: how far
    outside it the far search found a line, in pixels.

    The far search is there for a print with a white border: the close
    search stops at the edge of the picture, and the paper edge lies
    further out. Then picture lies inside the measured side. When blank
    paper lies inside it, the side is the paper edge. The strip outside
    it is bare lid, and the far line is the edge of another print or a
    mark on the lid.

    Blank paper: the strip 1 to 2 shadow widths inside the side changes
    as little along the side as the strip between the side and the far
    line does, and every channel is within GAP_LID_TOLERANCE levels of
    that strip (see _strip_look). A white border under 2 shadow widths
    is not seen this way.
    """
    room = max(2, int(round(SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH)))
    if move < 3 * room or frame[3] * 0.8 < FAINT_LINE_SEGMENTS:
        return False
    inside, inside_change = _strip_look(pixels, frame, room, 2 * room)
    outside, outside_change = _strip_look(pixels, frame, -int(move) + room, -room)
    return bool(inside_change <= 2.0 * outside_change + 1.0
                and np.abs(inside - outside).max() <= GAP_LID_TOLERANCE)


def _box_outline(box, per_side: int = 48) -> np.ndarray:
    """Points along the four sides of a box, shape (4 * per_side, 2)."""
    share = (np.arange(per_side) + 0.5) / per_side - 0.5
    return np.concatenate([middle[None, :] + share[:, None] * length * along[None, :]
                           for middle, along, _inward, length
                           in _side_frames(box.center, box.width, box.height, box.angle)])


def _depth_in_box(points: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """How deep points lie inside a box.

    Returns (depth, side). depth is the distance in pixels to the nearest
    side of the box, positive inside the box and negative outside it,
    where it is the distance to the furthest side that the point lies
    outside of. side is the number of that side.
    """
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    inward = np.stack([(points - middle[None, :]) @ inside
                       for middle, _along, inside, _length in frames])
    return inward.min(axis=0), inward.argmin(axis=0)


def _far_side_on_neighbor(box, side: int, other, tolerance: float) -> tuple[float, int] | None:
    """Tell whether one side of a box lies on or inside another box.

    Returns None when it does not. Otherwise (depth, side of the other
    box): how deep the side lies behind the facing side of the other box,
    in pixels. A depth within the tolerance of 0 means that both sides lie
    on the same line.

    A far line must show along FAR_MIN_SIDE_FRACTION of a side. So the
    other box must lie along a good part of this side to be the owner of
    the line. MIN_SIDE_INLIER_FRACTION of the side is asked for.
    """
    middle, along, _inward, length = _side_frames(box.center, box.width, box.height,
                                                  box.angle)[side]
    share = (np.arange(48) + 0.5) / 48 - 0.5
    points = middle[None, :] + share[:, None] * (1.0 - 2.0 * CORNER_SKIP_FRACTION) * length \
        * along[None, :]
    depth, facing = _depth_in_box(points, other)
    on = depth >= -tolerance
    if on.mean() < MIN_SIDE_INLIER_FRACTION:
        return None
    facing = int(np.bincount(facing[on], minlength=4).argmax())
    return float(np.median(depth[on])), facing


def _border_misfit(refined: _Refined, side: int) -> float:
    """How badly a far line fits the border on the other sides, in pixels.

    The far search moved the side out by some distance. The answer is the
    difference to the nearest distance that it moved another side of the
    same print, or the distance itself when it moved no other side.
    """
    moves = [refined.far_move[k] for k in range(4) if k != side and refined.far[k]]
    return min([abs(refined.far_move[side] - move) for move in moves]
               + [abs(refined.far_move[side])])


def _refine_regions(pixels: np.ndarray, regions, nominal_dpi: float, label_img: np.ndarray,
                    marked: np.ndarray | None, seams=(), recover: bool = False) -> dict[int, _Refined]:
    """Correct every rough rectangle, then settle which print owns a far line.

    The far search of one print takes the outermost line within its
    reach. Next to a print with a white border that can be the paper edge
    of the neighbor: the rough region of the neighbor covers its picture
    only, so its border looks like free lid. A side that the far search
    moved is therefore compared with the corrected boxes of the other
    prints. It may not lie inside another box, or on its side.

    - Both prints took the other one's edge, so the boxes overlap: each
      side goes back to the line that the other print found. That line
      is its own paper edge.
    - The side lies on the side of the other box. A white border has the
      same width on all sides of a print. So the line is this print's
      own edge when it lies as far out as the line on another side of
      this print does. The prints then touch and both keep the line, or
      a gap narrower than a shadow lies between them. The side is then
      set to the border width of the other side of this print.
      Otherwise the line belongs to the other print, when that print
      measured its side close by or the line fits its border better.
      This print is searched again, and the far search stops short of
      the other box.

    seams: shared edges between rounded corner openings, see _refine.

    Returns the result of _refine for each region label. Regions that are
    not close to a rectangle are left out.
    """
    refined = {region.label: _refine(pixels, region, nominal_dpi, label_img, marked,
                                     seams=seams, recover=recover)
               for region in regions if region.fill >= MIN_FILL}
    by_label = {region.label: region for region in regions}
    tolerance = SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH
    # Twice at most: a new search can only move a side in.
    for _round in range(2):
        again: dict[int, list[int]] = {}
        for label, own in refined.items():
            for side in range(4):
                if not own.far[side]:
                    continue
                for other_label, other in refined.items():
                    if other_label == label:
                        continue
                    hit = _far_side_on_neighbor(own, side, other, tolerance)
                    if hit is None:
                        continue
                    depth, facing = hit
                    back = (_far_side_on_neighbor(other, facing, own, tolerance)
                            if other.far[facing] else None)
                    if depth > tolerance and back is not None and back[1] == side \
                            and back[0] > tolerance:
                        # Each took the other one's edge.
                        _move_side(own, side, -depth)
                        _move_side(other, facing, -back[0])
                        own.far_move[side] -= depth
                        other.far_move[facing] -= back[0]
                        continue
                    if abs(depth) <= tolerance:
                        misfit = _border_misfit(own, side)
                        if misfit <= tolerance:
                            # The line may still be the edge of the other
                            # print, a narrow gap away. The border is as
                            # wide as on the other sides of this print.
                            others = [own.far_move[k] for k in range(4)
                                      if k != side and own.far[k]]
                            if others:
                                excess = own.far_move[side] - min(
                                    others, key=lambda move: abs(own.far_move[side] - move))
                                if excess > 0.0:
                                    _move_side(own, side, -excess)
                                    own.far_move[side] -= excess
                            continue
                        if other.far[facing]:
                            theirs = _border_misfit(other, facing)
                            if theirs > tolerance and theirs >= misfit:
                                # Not clearly the other print's line.
                                continue
                    again.setdefault(label, []).append(other_label)
        if not again:
            break
        for label, others in again.items():
            keep_out = np.concatenate([_box_outline(refined[other]) for other in others])
            refined[label] = _refine(pixels, by_label[label], nominal_dpi, label_img, marked,
                                     keep_out, seams, recover=recover)
    return refined


def _labels_with_boxes(labels: np.ndarray, refined: dict[int, _Refined], full_shape
                       ) -> np.ndarray:
    """Add the corrected boxes to the label image of the working copy.

    Every free pixel (label 0) inside a corrected box gets the label of
    that box. Pixels that have a label keep it. Returns a new image.
    """
    out = labels.copy()
    full_h, full_w = full_shape[:2]
    scale = np.array([labels.shape[1] / full_w, labels.shape[0] / full_h])
    for label, box in refined.items():
        corners = cv2.boxPoints((box.center, (box.width, box.height), box.angle)) * scale[None, :]
        inside = np.zeros(labels.shape, np.uint8)
        cv2.fillConvexPoly(inside, np.round(corners).astype(np.int32), 1)
        out[(inside > 0) & (out == 0)] = label
    return out


def _inner_line(pixels: np.ndarray, middle, along, inward, length: float, depth: float,
                nominal_dpi: float) -> bool:
    """True when a straight line runs inside the photo, parallel to one side.

    depth: how far in from the side to look, in pixels. The line may lie
        EXTRA_LINE_TOLERANCE_MM to either side of that.
    """
    step = max(1, int(round(nominal_dpi / 300.0)))
    px_per_mm = nominal_dpi / MM_PER_INCH
    reach = EXTRA_LINE_TOLERANCE_MM * px_per_mm
    # Stay clear of the side itself and its shadow.
    t0 = int(round(max(depth - reach, SHADOW_MAX_MM * px_per_mm))) - step
    t1 = int(round(depth + reach)) + step
    use = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION))
    if use < 24 or t1 - t0 < 6 * step:
        return False
    origin = middle - along * (use / 2.0)
    return _line_across(pixels, origin, along, inward, use, t0, t1, nominal_dpi)


def _line_across(pixels: np.ndarray, origin, along, inward, use: int, t0: int, t1: int,
                 nominal_dpi: float) -> bool:
    """True when a straight line runs through a strip, parallel to its long side.

    The strip starts at origin, is `use` pixels long, and covers the rows
    from t0 to t1 pixels in the inward direction.
    """
    step = max(1, int(round(nominal_dpi / 300.0)))
    grad, _ = _cross_gradient(pixels, origin, along, inward, use, t0, t1, step)
    threshold = max(EDGE_MIN_GRADIENT, EDGE_NOISE_FACTOR * float(np.median(grad)))
    # A line shows as a sharp change at the same distance from the side at
    # most places along it.
    window = max(2, int(round(SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH)))
    sharp = _sharp_changes(grad, window, threshold).astype(np.uint8)
    half = int(math.ceil(LINE_INLIER_PX * max(1.0, nominal_dpi / 300.0)))
    near = cv2.dilate(sharp, np.ones((2 * half + 1, 1), np.uint8))
    return bool((near.mean(axis=1) >= PARALLEL_MIN_SIDE_FRACTION).any())


def _extra_strip_side(pixels: np.ndarray, box: PhotoBox, dpi: float) -> str | None:
    """Name the side that may lie on something next to the photo, or None.

    The check runs when the photo is larger than its print size in one
    direction. It looks at both sides of that direction for a straight line
    inside the photo, where the print size would end. A line on one side
    only is the real paper edge, with a scrap or strip lying outside it. A
    line on both sides is part of the picture, such as a white border.
    """
    gaps = _print_size_gaps(box.width, box.height, dpi)
    if gaps is None:
        return None
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    for gap, pair in ((gaps[1], (0, 1)), (gaps[0], (2, 3))):
        if gap * MM_PER_INCH <= EXTRA_MIN_MM:
            continue
        lines = [_inner_line(pixels, *frames[i], gap * dpi, dpi) for i in pair]
        if lines[0] != lines[1]:
            return SIDE_NAMES[pair[lines.index(True)]]
    return None


def _short_across(box: PhotoBox, dpi: float, sides: list[bool], limit_mm: float,
                  every_size: bool = False) -> bool:
    """True when the photo is short of its print size across a flagged side.

    sides: one flag per side, in the order of SIDE_NAMES. The top and bottom
        sides go with the height, the left and right sides with the width.
    Short means more than limit_mm under the print size the photo is close
    to. A photo that is close to no print size is not judged here.

    every_size: compare with every listed print size and not with 4x6 and
        5x7 alone. A box that has the size of a whole listed print is
        then short of nothing.
    """
    if every_size:
        if _is_whole_print(box.width, box.height, dpi):
            return False
        sizes = [(short, long) for _, short, long in _recovery_sizes()]
    else:
        sizes = list(PRINT_SIZES_INCHES)
    for size in sizes:
        gaps = _print_size_gaps(box.width, box.height, dpi, (size,))
        if gaps is None:
            continue
        short_width = gaps[0] * MM_PER_INCH < -limit_mm
        short_height = gaps[1] * MM_PER_INCH < -limit_mm
        if (short_height and (sides[0] or sides[1])) or (
                short_width and (sides[2] or sides[3])):
            return True
    return False


def _outside_curves(pixels: np.ndarray, frame, near: int, far: int, label: int,
                    label_img: np.ndarray, scale, keep_off: int,
                    min_rows: int, level_from: int | None = None) -> np.ndarray | None:
    """Average the scan along one side: one color for each distance from it.

    frame: (middle, along, inward, length) of the side.
    The result has shape (rows, channels). Row i lies near + i + 0.5 pixels
    outside the side (a negative distance is inside the box). The middle
    80% of the side is cut into stretches and each row is the median over
    the stretches, so a speck or a short mark does not show. Other regions
    and anything off the scan are left out, with keep_off pixels of room.
    The rows stop where too little of the side is left. Returns None when
    fewer than min_rows rows remain.

    level_from: None, or the first row that lies on the bare lid. Each
        stretch is then brought to the same level first, by its own median
        over the rows from there on. A lid is often a few levels lighter at
        one end of a side than at the other. Without this step a dust
        speck in one stretch moves the median over the stretches to the
        next stretch, which is a little lighter or darker, and the curve
        shows a dip that looks like a line.
    """
    middle, along, inward, length = frame
    use = int(length * 0.8)
    seg_len = use // FAINT_LINE_SEGMENTS
    if seg_len < 8:
        return None
    use = seg_len * FAINT_LINE_SEGMENTS
    origin = middle - along * (use / 2.0)
    outward = -inward
    strip = _sample_strip(pixels, origin, along, outward, use, near, far)
    if strip is None:
        return None
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    channels = strip.shape[2]
    # Leave out other photos and objects, and anything off the scan.
    other = _sample_strip(label_img, origin, along, outward, use, near, far,
                          interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
    bad = ((other != 0) & (other != label)).astype(np.uint8)
    k = 2 * keep_off + 1
    bad = cv2.dilate(bad, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    good = (bad == 0).astype(np.float32)

    rows = strip.shape[0]
    vals = _stretch_sums((strip * good[:, :, None]).reshape(
        rows, FAINT_LINE_SEGMENTS, seg_len, channels))
    cnt = good.reshape(rows, FAINT_LINE_SEGMENTS, seg_len).sum(axis=2)
    seg_ok = cnt >= 0.5 * seg_len
    means = np.where(seg_ok[:, :, None], vals / np.maximum(cnt, 1.0)[:, :, None], np.nan)
    row_ok = seg_ok.sum(axis=1) >= 0.75 * FAINT_LINE_SEGMENTS
    # Use the unbroken run of good rows that starts next to the photo,
    # and stay clear of whatever ends the run.
    stop = rows if row_ok.all() else int(np.argmin(row_ok)) - keep_off
    if stop < max(min_rows, 1):
        return None
    means = means[:stop]
    if level_from is not None and level_from < stop:
        # A stretch that is left out in every row from level_from on has
        # no level of its own. It gets none (nan), and the median skips
        # it below; np.nanmedian would warn about such an empty stretch.
        lower = means[level_from:]
        empty = np.isnan(lower).all(axis=0, keepdims=True)
        base = np.nanmedian(np.where(empty, 0.0, lower), axis=0, keepdims=True)
        base[empty] = np.nan
        base = np.where(np.isnan(base), np.nan, base - np.nanmedian(base, axis=1, keepdims=True))
        means = means - np.nan_to_num(base)
    return np.nanmedian(means, axis=1).astype(np.float32)


def _faint_line_sides(pixels: np.ndarray, box: PhotoBox, label: int, labels: np.ndarray,
                      nominal_dpi: float) -> list[bool]:
    """Tell which sides have a faint line running outside the photo.

    Returns one flag per side, in the order of SIDE_NAMES.

    For each side the brightness of the background is averaged along the
    side, giving one value per distance from the photo. A narrow dip or a
    step in that curve is a line that runs parallel to the side.
    """
    full_h, full_w = pixels.shape[:2]
    scale = (labels.shape[1] / full_w, labels.shape[0] / full_h)
    px_per_mm = nominal_dpi / MM_PER_INCH
    near = max(FAINT_LINE_NEAR_PX, int(round(FAINT_LINE_NEAR_MM * px_per_mm)))
    far = int(round(FAINT_LINE_FAR_INCHES * nominal_dpi))
    window = max(5, int(round(FAINT_LINE_WINDOW_MM * px_per_mm)) | 1)
    keep_off = max(1, int(round(FAINT_LINE_KEEP_OFF_MM * px_per_mm)))
    sides = [False] * 4
    if far - near < 2 * window:
        return sides
    label_img = labels.astype(np.float32)

    frames = _side_frames(box.center, box.width, box.height, box.angle)
    for index, frame in enumerate(frames):
        curves = _outside_curves(pixels, frame, near, far, label, label_img, scale,
                                 keep_off, 2 * window, level_from=0)
        if curves is None:
            continue
        stop, channels = curves.shape
        half = window // 2
        found = False
        # Rows where a color ripple of a JPEG file can lie.
        ripple_rows = max(RIPPLE_PX - near, 0) if channels > 1 else 0
        # For each kind of detail: the rows in the ripple zone where each
        # channel shows a line, as +1 or -1 for its direction.
        close: list[list[np.ndarray]] = [[], []]
        for c in range(channels):
            curve = curves[:, c]
            # A narrow dip: the curve minus a smoothed copy of itself.
            padded = np.pad(curve, half, mode="reflect", reflect_type="odd")
            smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
            # A step: the mean just beyond each place minus the mean before
            # it. A real scanner lid gets darker toward a print, smoothly
            # and by several levels, and such a slope also gives a
            # difference between the two means. So the difference is taken
            # twice, over a long and over a short stretch. A slope gives
            # both in the ratio of the two lengths and cancels out. A step
            # gives the same height in both and stays.
            total = np.concatenate([[0.0], np.cumsum(curve, dtype=np.float64)])
            d = np.arange(half, stop - half + 1)
            short = max(2, half // FAINT_LINE_STEP_PARTS)
            if short < half:
                long_step = (total[d + half] - 2.0 * total[d] + total[d - half]) / half
                short_step = (total[d + short] - 2.0 * total[d] + total[d - short]) / short
                step = (short_step - long_step * short / half) / (1.0 - short / half)
            else:
                # At a very low resolution the two stretches are the same
                # length, and a step cannot be told from a slope: none is
                # found.
                step = np.zeros(len(d))
            for kind, (detail, least, first) in enumerate((
                    (curve - smooth, FAINT_LINE_MIN_LEVELS, 0),
                    (step - np.median(step), FAINT_STEP_MIN_LEVELS, half))):
                sigma = 1.4826 * float(np.median(np.abs(detail - np.median(detail))))
                need = max(least, FAINT_LINE_SIGMAS * sigma)
                # detail[i] belongs to row first + i of the curve.
                zone = max(min(ripple_rows - first, len(detail)), 0)
                if detail[zone:].size and float(np.abs(detail[zone:]).max()) >= need:
                    found = True
                lines = np.zeros(ripple_rows, dtype=np.int8)
                lines[first:first + zone] = np.where(np.abs(detail[:zone]) >= need,
                                                     np.sign(detail[:zone]), 0)
                close[kind].append(lines)
        for lines in close:
            both = np.stack(lines)
            if ripple_rows and (np.abs(both.sum(axis=0)) == channels).any():
                found = True
        sides[index] = found
    return sides


# ---------------------------------------------------------------------------
# Side search with the empty-area model
# ---------------------------------------------------------------------------


def _nanmedian(values: np.ndarray, axis: int) -> np.ndarray:
    """Median that skips nan. A slice with nothing but nan gives nan without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=axis)


def _side_profile(pixels: np.ndarray, frame, near: int, far: int, label: int,
                  label_img: np.ndarray, scale, keep_off: int,
                  old_mask: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray] | None:
    """Average the scan along one side, for the area tests.

    frame: (middle, along, inward, length) of the side.
    Returns (curves, blind), or None when too little of the lid is free.
    curves has one row per pixel of distance: row i lies near + i + 0.5
    pixels outside the side. Its columns are the brightness, for a color
    scan the two color casts (red minus green, blue minus green), and the
    texture (how much a pixel differs from the 3x3 pixels around it).
    Each value is the median over 12 stretches of the side, so a speck or
    a short mark does not show, and the stretches are brought to the same
    level first, as in _outside_curves. Other regions and anything off the
    scan are left out, and the rows stop before them.

    blind: one flag per row, True where the pixel tests marked less than
    half of the row. old_mask holds the pixels they marked on the working
    copy. Without it every row counts as blind.
    """
    middle, along, inward, length = frame
    use = int(length * 0.8)
    seg_len = use // FAINT_LINE_SEGMENTS
    rows = far - near
    if seg_len < 8 or rows < 4:
        return None
    use = seg_len * FAINT_LINE_SEGMENTS
    origin = middle - along * (use / 2.0)
    outward = -inward
    strip = _sample_strip(pixels, origin, along, outward, use, near, far)
    strip = strip.astype(np.float32) * _level_scale(pixels)
    gray = strip if strip.ndim == 2 else cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    texture = cv2.absdiff(gray, cv2.blur(gray, (3, 3)))
    layers = np.dstack([strip, texture])
    count = layers.shape[2]
    other = _sample_strip(label_img, origin, along, outward, use, near, far,
                          interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
    bad = ((other != 0) & (other != label)).astype(np.uint8)
    if bad.any():
        k = 2 * keep_off + 1
        bad = cv2.dilate(bad, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    good = (bad == 0).astype(np.float32)
    sums = _stretch_sums((layers * good[:, :, None]).reshape(rows, FAINT_LINE_SEGMENTS, seg_len,
                                                               count))
    cnt = good.reshape(rows, FAINT_LINE_SEGMENTS, seg_len).sum(axis=2)
    seg_ok = cnt >= 0.5 * seg_len
    means = np.where(seg_ok[:, :, None], sums / np.maximum(cnt, 1.0)[:, :, None], np.nan)
    row_ok = seg_ok.sum(axis=1) >= 0.75 * FAINT_LINE_SEGMENTS
    stop = rows if row_ok.all() else int(np.argmin(row_ok)) - keep_off
    if stop < 4:
        return None
    means = means[:stop]
    base = _nanmedian(means, axis=0)[None]
    base = np.where(np.isnan(base), np.nan, base - _nanmedian(base, axis=1)[:, None])
    curves = _nanmedian(means - np.nan_to_num(base), axis=1)
    channels = count - 1
    parts = [curves[:, :channels].mean(axis=1)]
    if channels == 3:
        parts += [curves[:, 0] - curves[:, 1], curves[:, 2] - curves[:, 1]]
    parts.append(curves[:, channels])
    blind = np.ones(stop, dtype=bool)
    if old_mask is not None:
        seen = _sample_strip(old_mask, origin, along, outward, use, near, far,
                             interp=cv2.INTER_NEAREST, scale=scale, border_value=0)
        blind = (seen[:stop] > 0).mean(axis=1) < 0.5
    return np.stack(parts, axis=1).astype(np.float64), blind


def _band_edges(curves: np.ndarray, px_per_mm: float,
                blind: np.ndarray | None = None, explain: list | None = None,
                lid_steps: np.ndarray | None = None,
                steps_out: list | None = None) -> list[float]:
    """Find where a band of the photo ends and the bare background starts.

    curves: from _side_profile, one row per pixel of distance from a side,
    going outward. Returns the places in rows, counted from the start of
    the curves, nearest first.

    A place counts when all of these hold.
    - The values jump there, by more than bare background does anywhere
      along the same curves (AREA_SIGMAS times the spread of the step
      values) and by more than the smallest height that counts. The jump
      is sharp: a slow change, such as a lid that gets darker toward a
      print, is no jump (see AREA_STEP_MM).
    - The level stays different on the photo side of the jump. A thin
      line on the lid has the same lid on both sides.
    - The jump makes up at least half of the difference between the two
      levels. A soft change over a millimeter or two is no paper edge.
    - From the start of the curves up to the jump, most rows differ from
      the background beyond the jump in the same way. So the band is
      joined to the photo.
    - For a jump in the brightness: the brightness makes no other move
      of half that size in the same direction. Several such moves are
      the stairs of a slow change that a file with 8 bits stores in whole
      levels.
    - blind, when given: the rows just inside the jump are rows that the
      pixel tests left unmarked. What those tests see is theirs to judge.

    explain: a list that gets one entry for each place found.
    lid_steps: None, or the largest step that bare lid of this scan shows
        in each of the curves (see _bare_lid_steps). A jump must be larger.
    steps_out: a list that gets the largest step of each curve, as one
        array. This is how the steps of bare lid are measured.
    """
    rows, feats = curves.shape
    half = max(4, int(round(AREA_STEP_MM * px_per_mm)))
    # The edge itself is blurred over a pixel or two. Those rows are skipped.
    gap = max(1, int(round(0.15 * px_per_mm)))
    # A band next to the side can be shallower than the stretch, but a
    # line needs some rows.
    least = max(4, half // 2)
    # The exact place of a jump is looked for this far to either side.
    reach = max(2, int(round(0.75 * px_per_mm)))
    if rows < 2 * gap + least + half:
        return []
    place = np.arange(rows) + 0.5
    total = np.concatenate([np.zeros((1, feats)), np.cumsum(curves, axis=0)])
    moment = np.concatenate([np.zeros((1, feats)), np.cumsum(curves * place[:, None], axis=0)])
    d = np.arange(gap + least, rows - gap - half + 1)

    def lines(a: np.ndarray, b: np.ndarray):
        """Fit a straight line to the rows a..b of each curve.

        Returns (mean of the rows, slope, middle of the rows, number of
        rows, sum of the squared distances from the middle).
        """
        n = (b - a).astype(np.float64)
        mean = (total[b] - total[a]) / n[:, None]
        middle = 0.5 * (a + b)
        spread = np.maximum(n * (n * n - 1.0) / 12.0, 1e-9)
        slope = ((moment[b] - moment[a]) - (n * middle)[:, None] * mean) / spread[:, None]
        return mean, slope, middle, n, spread

    out_long, out_slope, out_middle, out_n, out_spread = lines(d + gap, d + gap + half)
    in_mean, in_slope, in_middle, in_n, in_spread = lines(np.maximum(d - gap - half, 0), d - gap)
    inner = in_mean + in_slope * (d - in_middle)[:, None]
    outer = out_long + out_slope * (d - out_middle)[:, None]
    in_weight = 1.0 / in_n + (d - in_middle) ** 2 / in_spread
    out_weight = 1.0 / out_n + (d - out_middle) ** 2 / out_spread
    # The step at d: both sides read at d itself, each along its own
    # line. A slow change, however steep, gives the same value from both
    # sides. A paper edge gives the step between band and lid.
    sharp = inner - outer
    if steps_out is not None:
        steps_out.append(np.abs(sharp).max(axis=0))
    # The levels on both sides, as medians over the stretch. A line on the
    # lid, a few rows wide, does not move a median.
    windows = np.lib.stride_tricks.sliding_window_view
    padded = np.concatenate([np.full((half, feats), np.nan), curves])
    in_level = _nanmedian(windows(padded, half, axis=0)[1:], axis=-1)[d - gap - 1]
    out_level = np.median(windows(curves, half, axis=0), axis=-1)[d + gap]
    long_step = in_level - out_level
    # Spread of the step values where there is no step. A real step
    # changes the values up to a stretch away on both sides, which can be
    # most of a short curve. So the spread is taken from the quarter of
    # the places with the smallest values (for plain noise a quarter of
    # the values lie under 0.32 times the spread).
    off = np.abs(sharp - np.median(sharp, axis=0))
    spread = np.percentile(off, 25.0, axis=0) / 0.32
    # Once more without the places around what looks like a step.
    wide = np.ones((2 * (half + gap) + 1, 1), np.uint8)
    near_step = cv2.dilate((off > 3.0 * spread[None, :]).astype(np.uint8), wide) > 0
    for f in range(feats):
        quiet = off[~near_step[:, f], f]
        if quiet.size >= 8:
            spread[f] = np.percentile(quiet, 25.0) / 0.32
    # The noise from row to row gives a second measure. Rows next to each
    # other share a part of their noise, so rows further apart are looked
    # at too. The largest one counts.
    row_noise = np.zeros(feats)
    for lag in range(1, min(gap + 2, rows // 4) + 1):
        change = curves[lag:] - curves[:-lag]
        row_noise = np.maximum(row_noise, 1.4826 * np.median(
            np.abs(change - np.median(change, axis=0)), axis=0) / math.sqrt(2.0))
    spread = np.maximum(spread[None, :], row_noise[None, :] * np.sqrt(in_weight + out_weight)[:, None])
    floors = np.array([AREA_MIN_LEVELS] + [AREA_MIN_CAST] * (feats - 2)
                      + [max(0.02, AREA_MIN_TEXTURE_SHARE * float(np.median(curves[:, -1])))])
    need = np.maximum(AREA_SIGMAS * spread, floors[None, :])
    if lid_steps is not None:
        # At least as much as bare lid of this scan does by itself.
        need = np.maximum(need, lid_steps[None, :] * (1.0 + 1e-6))
        floors = np.maximum(floors, lid_steps)
    # For the texture half of that is looked at first. Whether it is
    # enough is decided below, for each place.
    soft = need.copy()
    soft[:, -1] = np.maximum(0.5 * AREA_SIGMAS * spread[:, -1], floors[-1])
    hit = ((np.abs(sharp) >= soft)
           & (long_step * np.sign(sharp) >= AREA_PLATEAU_SHARE * np.abs(sharp))
           & (np.abs(sharp) >= AREA_SHARP_SHARE * np.abs(long_step)))
    # Stairs. A file with 8 bits can store a slow change of the lid as
    # steps of one level, each of them sharp, one behind the other. So a
    # jump in the brightness counts only when the brightness makes no
    # other move of half its size in the same direction, anywhere on the
    # curve. A band of a print gives one jump, with a level stretch on
    # either side.
    bright = curves[:, 0]
    if rows >= 8:
        three = np.median(windows(bright, 3), axis=-1)
        move = np.zeros(rows + 1)
        move[3:rows - 2] = three[:-3] - three[3:]
        for k in np.nonzero(hit[:, 0])[0]:
            same_way = move * np.sign(sharp[k, 0]) >= 0.5 * abs(sharp[k, 0])
            same_way[max(d[k] - gap - 3, 0):d[k] + gap + 4] = False
            if same_way.any():
                hit[k, 0] = False
    score = np.where(hit, np.abs(sharp) / need, 0.0).max(axis=1)
    places = np.nonzero(score > 0)[0]
    edges = []
    start = 0
    for i in range(1, len(places) + 1):
        if i < len(places) and places[i] - places[i - 1] <= half:
            continue
        group = places[start:i]
        start = i
        top = group[score[group] >= 0.9 * score[group].max()]
        k = int(top[len(top) // 2])
        edge = float(np.mean(d[top]))
        inside = int(math.floor(edge)) - gap
        if inside < least:
            continue
        # The jump against the step values everywhere else on the curves.
        # On a real lid the color cast can wander by a level within a few
        # millimeters. Such a lid gives step values of that size all
        # along, and one more of them is no paper edge.
        jumped = hit[k]
        apart = np.abs(d - d[k]) > half + gap + reach
        if apart.sum() < 8:
            jumped = jumped & (np.abs(sharp[k]) >= need[k])
        else:
            rest = np.abs(sharp[apart] - np.median(sharp[apart], axis=0))
            usual = np.maximum(1.4826 * np.median(rest, axis=0),
                               np.percentile(rest, 90.0, axis=0) / 1.645)
            enough = np.maximum(AREA_SIGMAS * usual, need[k])
            # The texture of one row is a rough number. So for the
            # texture half the jump is enough when the band as a whole
            # differs from the lid behind it by far more than the rows
            # of either scatter.
            band, lid = curves[:inside, -1], curves[d[k] + gap:d[k] + gap + inside, -1]
            if len(lid) >= least:
                scatter = 1.4826 * max(float(np.median(np.abs(band - np.median(band)))),
                                       float(np.median(np.abs(lid - np.median(lid)))))
                error = 2.0 * scatter * math.sqrt(1.0 / len(band) + 1.0 / len(lid))
                gain = (float(np.mean(band)) - float(np.mean(lid))) * np.sign(sharp[k, -1])
                if gain >= max(AREA_SIGMAS * error, floors[-1]):
                    enough[-1] = max(0.5 * AREA_SIGMAS * usual[-1], soft[k, -1])
            jumped = jumped & (np.abs(sharp[k]) >= enough)
        if not jumped.any():
            continue
        # Rows of the band, against the background beyond the jump.
        off = (curves[:inside] - out_level[k][None, :]) * np.sign(long_step[k])[None, :]
        like_band = (jumped[None, :] & (off >= 0.5 * np.abs(long_step[k])[None, :])).any(axis=1)
        if like_band.mean() < AREA_BAND_SHARE:
            continue
        if blind is not None and blind[max(inside - half, 0):inside].mean() < 0.5:
            continue
        # The jump was measured with the rows next to it left out. Its
        # exact place is where the curves change fastest. With a faint
        # shadow line in front of the paper, that is the paper edge and
        # not the outer end of the shadow.
        low, high = max(int(edge) - reach, 1), min(int(edge) + reach, rows - 1)
        if high > low:
            change = (np.abs(curves[low + 1:high + 1] - curves[low - 1:high - 1])
                      / need[k][None, :]).sum(axis=1)
            # A change far from the measured place must be clearly
            # stronger to win. Noise alone then stays where it was.
            away = (np.arange(low, high) + 0.5 - edge) / (gap + 1.0)
            edge = low + int(np.argmax(change / (1.0 + away * away))) + 0.5
        edges.append(edge)
        if explain is not None:
            # For tests and for looking into a result: which values jumped,
            # by how much, and how much was needed.
            explain.append({"row": edge, "jumped": jumped.copy(), "step": sharp[k].copy(),
                            "needed": need[k].copy()})
    return edges


def _bare_lid_steps(pixels: np.ndarray, frame, near: int, far: int, model: _LidModel,
                    label_img: np.ndarray, scale, keep_off: int,
                    px_per_mm: float) -> np.ndarray | None:
    """Measure the largest steps that bare lid shows on strips like the one beside a side.

    frame, near, far: the side and the rows outside it that _side_profile
    read. Strips of the same size and direction are laid on bare lid of
    the same scan: nothing with a label within keep_off pixels, and the
    model knows the background there. label_img must hold the boxes of
    all prints with their white borders (see _model_boxes). Each strip gives the same
    curves as the strip beside the side, and _band_edges measures the
    steps of those curves in the same way.

    Returns the largest step of each curve over all strips. Where the
    scan has too little bare lid for strips of the full length, strips of
    half the length are used. Their curves are averaged over less lid, so
    their steps are larger and the answer is on the safe side. Returns
    None when fewer than AREA_CONTROL_MIN strips fit.
    """
    middle, along, inward, length = frame
    outward = -inward
    rows = far - near
    full_h, full_w = pixels.shape[:2]
    cell = 1.0 / model.scale[0]
    corners = np.array([[0.0, 0.0], [full_w, 0.0], [0.0, full_h], [full_w, full_h]])
    a_lo, a_hi = (corners @ along).min(), (corners @ along).max()
    o_lo, o_hi = (corners @ outward).min(), (corners @ outward).max()
    known = model.known.astype(np.float32)
    for use in (int(length * 0.8), int(length * 0.4)):
        if use // FAINT_LINE_SEGMENTS < 8:
            break
        # Strip corners, with the room to keep, in steps of one cell.
        n_along = int(math.ceil((use + 2 * keep_off) / cell))
        n_out = int(math.ceil((rows + 2 * keep_off) / cell))
        places = []
        for o in np.arange(o_lo + keep_off, o_hi - rows - keep_off, max(rows, 1.0)):
            taken = -math.inf
            for a in np.arange(a_lo + keep_off, a_hi - use - keep_off, max(use / 4.0, 1.0)):
                if a < taken:
                    continue
                origin = along * (a - keep_off) + outward * (o - keep_off)
                other = _sample_strip(label_img, origin, along * cell, outward * cell, n_along,
                                      0, n_out, interp=cv2.INTER_NEAREST, scale=scale,
                                      border_value=-1.0)
                if (other != 0).any():
                    continue
                seen = _sample_strip(known, origin, along * cell, outward * cell, n_along, 0,
                                     n_out, interp=cv2.INTER_NEAREST, scale=model.scale,
                                     border_value=0.0)
                if (seen <= 0).any():
                    continue
                places.append((a, o))
                taken = a + use
        if len(places) < AREA_CONTROL_MIN:
            continue
        # Spread over the scan when there are more than needed.
        pick = np.unique(np.linspace(0, len(places) - 1, AREA_CONTROL_STRIPS).round().astype(int))
        steps: list = []
        for a, o in (places[i] for i in pick):
            start = along * (a + use / 2.0) + outward * o
            profile = _side_profile(pixels, (start, along, inward, use / 0.8), 0, rows, 0,
                                    label_img, scale, keep_off)
            if profile is not None and len(profile[0]) == rows:
                _band_edges(profile[0], px_per_mm, steps_out=steps)
        if len(steps) >= AREA_CONTROL_MIN:
            return np.max(steps, axis=0)
    return None


def _model_rows(model: _LidModel, frame, depth: float, label: int, label_img: np.ndarray,
                scale) -> np.ndarray | None:
    """Read the model along one side: one row of diffs per cell of distance.

    Row i holds the mean of the model's diffs (see _LidModel) over the
    cells that lie i to i + 1 cells outside the side, along its middle
    80%. The rows stop before another region, the scan border, or a place
    where the model does not know the background. Returns None when no
    row is left.
    """
    middle, along, inward, length = frame
    per_cell = 1.0 / model.scale[0]
    use = int(length * 0.8 / per_cell)
    rows = int(depth / per_cell)
    if use < 8 or rows < 3:
        return None
    step_along, step_out = along * per_cell, -inward * per_cell
    origin = middle - step_along * (use / 2.0)
    other = _sample_strip(label_img, origin, step_along, step_out, use, 0, rows,
                          interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
    known = _sample_strip(model.known.astype(np.float32), origin, step_along, step_out, use, 0,
                          rows, interp=cv2.INTER_NEAREST, scale=model.scale, border_value=0.0)
    good = ((other == 0) | (other == label)) & (known > 0)
    row_ok = good.mean(axis=1) >= 0.75
    stop = rows if row_ok.all() else int(np.argmin(row_ok))
    if stop < 3:
        return None
    diffs = model.diffs
    parts = [_sample_strip(np.ascontiguousarray(diffs[:, :, f:f + 4]), origin, step_along,
                           step_out, use, 0, rows, interp=cv2.INTER_NEAREST, scale=model.scale,
                           border_value=0.0).reshape(rows, use, -1)
             for f in range(0, diffs.shape[2], 4)]
    values = np.dstack(parts)[:stop]
    weight = good[:stop].astype(np.float32)
    return (values * weight[:, :, None]).sum(axis=1) / np.maximum(weight.sum(axis=1), 1.0)[:, None]


def _looks_like_shadow(curve: np.ndarray, start: int, end: float, px_per_mm: float) -> bool:
    """Tell whether a band outside a measured side is the print's shadow.

    curve: brightness from _side_profile, starting BAND_SHADOW_START_MM outside
    the side. start: the row where the band search began. end: where the
    band ends, in rows counted from start.
    """
    gap = max(1, int(round(0.15 * px_per_mm)))
    half = max(4, int(round(AREA_STEP_MM * px_per_mm)))
    stop = start + int(round(end))
    lid_rows = curve[stop + gap:stop + gap + half]
    band_rows = curve[start:max(stop - gap, start + 1)]
    if start < 1 or len(lid_rows) < 3 or len(band_rows) < 1:
        return False
    lid = float(np.median(lid_rows))
    close = lid - float(np.mean(curve[:start]))
    band = lid - float(np.median(band_rows))
    return band > 0.0 and close >= BAND_SHADOW_MIN_LEVELS and close >= BAND_SHADOW_RATIO * band


def _model_sides(pixels: np.ndarray, box: PhotoBox, region: _Region, model: _LidModel,
                 label_img: np.ndarray, old_mask: np.ndarray, nominal_dpi: float,
                 found: list[bool], explain: list | None = None,
                 dark: bool = False, lid_img: np.ndarray | None = None) -> list[int]:
    """Move sides to the place where the scan stops matching the lid model.

    found: one flag per side, True when the edge search measured it.

    A side that the edge search measured may sit on a line inside the
    print: the end of a pale sky, or the inner end of a white border. The
    paper edge then lies further out and shows no line that single places
    along the side could show. Averaged along the whole side it does: the
    brightness, the color cast or the texture stay different from the
    bare background up to the paper edge and change there in one sharp
    step (see _band_edges).

    A side that the edge search could not measure is looked for the same
    way, from a little inside its rough position.

    The model's cells are read first, which costs little. Only a side
    where they show a change gets the look at full resolution. The band
    must also differ more from the model's background than the lid beyond
    it does. That tells a band of this photo from the pale side of a
    neighbor.

    Sides are moved in place. Returns the numbers of the sides moved.

    explain: a list that gets one line of text per side, saying how far
    the search came. It is there for tests and for looking into a result.

    lid_img: None, or a label image in which every print covers its whole
    paper. A step then counts only when it is larger than the steps that
    bare lid of the same scan shows (see _bare_lid_steps). A lid with
    lighter and darker patches makes steps of its own.
    """

    def note(side: int, text: str) -> None:
        if explain is not None:
            explain.append(f"{SIDE_NAMES[side]}: {text}")

    px_per_mm = nominal_dpi / MM_PER_INCH
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    cell = 1.0 / model.scale[0]
    keep_off = max(1, int(round(FAINT_LINE_KEEP_OFF_MM * px_per_mm)))
    half = max(4, int(round(AREA_STEP_MM * px_per_mm)))
    limits = model.limits.astype(np.float64)
    # A change from one row of cells to the next but one counts from half
    # the smallest step that the look at full resolution takes.
    least = np.array([0.5 * AREA_MIN_LEVELS] + [0.5 * AREA_MIN_CAST] * (len(limits) - 3)
                     + [0.5 * float(limits[-2]), 0.5 * float(limits[-1])])
    moved = []
    for side in range(4):
        frame = _side_frames(box.center, box.width, box.height, box.angle)[side]
        side_frame = frame
        across = box.height if side < 2 else box.width
        inside = 0.0 if found[side] else AREA_INSIDE_MM * px_per_mm
        if inside:
            # Start inside the rough position.
            frame = (frame[0] + frame[2] * inside, frame[1], frame[2], frame[3])
        depth = min(CUT_MAX_SHARE * across, 2.0 * SEARCH_FAR_INCHES * nominal_dpi + inside)
        if region.outer is not None:
            reach = float(((region.outer - frame[0][None, :]) @ -frame[2]).max())
            depth = max(depth, reach + AREA_BEYOND_MM * px_per_mm)
        rows = _model_rows(model, frame, depth + 3.0 * cell, region.label, label_img, scale)
        if rows is None:
            note(side, "the model does not know the lid there")
            continue
        ahead = np.abs(rows[2:] - rows[:-2])
        noise = limits / LID_SIGMAS * math.sqrt(2.0 / max(frame[3] * 0.8 / cell, 1.0))
        steps = np.nonzero((ahead >= np.maximum(least, 4.0 * noise)[None, :]).any(axis=1))[0]
        # Next to a measured side lie its shadow and, in a JPEG file, the
        # ripples of the strong edge. Those rows are left out.
        near = 0 if inside else max(RIPPLE_PX, int(round(AREA_NEAR_MM * px_per_mm)))
        steps = steps[steps >= int(near / cell)]
        if not steps.size:
            note(side, "the cells show no change")
            continue
        # Some more of the lid behind the last change, to measure what
        # bare lid looks like on these curves.
        far = int(min(depth, (steps[-1] + 3.0) * cell)) + 4 * half + 4
        profile = _side_profile(pixels, frame, near, far, region.label, label_img, scale,
                                keep_off, old_mask)
        if profile is None:
            note(side, "too little free lid")
            continue
        why: list = []
        edges = _band_edges(profile[0], px_per_mm, profile[1], why)
        if not edges:
            note(side, "no band end at full resolution")
            continue
        if found[side] and not dark and _edge_is_sharp(
                pixels, side_frame, region.label, label_img, scale, nominal_dpi) and _shadow_depth(
                pixels, side_frame, region.label, label_img, scale, nominal_dpi) > 0.0:
            # A sharp edge with a shadow line outside it is a paper edge.
            note(side, "the side has the shadow of a paper edge")
            continue
        if lid_img is not None:
            # The same curves on bare lid of this scan.
            lid_steps = _bare_lid_steps(pixels, frame, near, far, model, lid_img, scale,
                                        keep_off, px_per_mm)
            if lid_steps is None:
                note(side, "no bare lid to compare the step with")
                continue
            why = []
            edges = _band_edges(profile[0], px_per_mm, profile[1], why, lid_steps)
            if not edges:
                note(side, "bare lid of this scan shows steps as large")
                continue
        if found[side] and not dark:
            start = max(1, int(round(BAND_SHADOW_START_MM * px_per_mm)))
            if start < near:
                closer = _side_profile(pixels, frame, start, far, region.label, label_img,
                                       scale, keep_off, old_mask)
                if closer is not None and _looks_like_shadow(
                        closer[0][:, 0], near - start, edges[-1], px_per_mm):
                    note(side, "the band is the shadow of the print")
                    continue
        distance = near + edges[-1]
        # The band against the lid beyond it, in the model's cells.
        last = int(distance / cell)
        band = rows[int(near / cell):max(last, int(near / cell) + 1)]
        beyond = rows[last + 1:last + 4]
        if not len(beyond) or (np.abs(band.mean(axis=0)) / limits).max() <= (
                np.abs(beyond.mean(axis=0)) / limits).max():
            note(side, "the lid beyond the band end differs more from the model than the band")
            continue
        shift = distance - inside
        if found[side] and shift <= 0.0:
            continue
        _move_side(box, side, shift)
        moved.append(side)
        cues = ("brightness", "red cast", "blue cast", "texture") if len(limits) == 5 else (
            "brightness", "texture")
        note(side, "moved by %.1f pixels, jump in %s" % (shift, " and ".join(
            name for name, jumped in zip(cues, why[-1]["jumped"] if why else ()) if jumped)))
    return moved


def _model_boxes(pixels: np.ndarray, regions, refined: dict[int, _Refined], model: _LidModel,
                 labels: np.ndarray, old_mask: np.ndarray, nominal_dpi: float,
                 dark: bool) -> dict[int, tuple[PhotoBox, list[int]]]:
    """Run _model_sides for every print, with the steps of bare lid as the measure.

    labels: the label image of the working copy, with the corrected boxes
    (see _labels_with_boxes).

    The sides are searched twice. The first time every step counts that
    _band_edges accepts. The boxes of that search hold every white border
    that the search can see. They are added to the labels, and what then
    has no label is bare lid. The second time a step must also be larger
    than the steps on that bare lid.

    Returns, for each region label that was searched, the box after the
    moves and the numbers of the sides that were moved.
    """
    label_img = labels.astype(np.float32)

    def search(lid_img):
        out = {}
        for region in regions:
            start = refined.get(region.label)
            if start is None or not start.tilt_agreed:
                continue
            if lid_img is not None and not first[region.label][1]:
                # Nothing moved without the stricter measure.
                out[region.label] = first[region.label]
                continue
            box = PhotoBox(center=start.center, width=start.width, height=start.height,
                           angle=start.angle, fill=region.fill, touches_border=region.touches)
            moved = _model_sides(pixels, box, region, model, label_img, old_mask, nominal_dpi,
                                 list(start.found), dark=dark, lid_img=lid_img)
            out[region.label] = (box, moved)
        return out

    first = search(None)
    if not any(moved for _box, moved in first.values()):
        return first
    with_borders = _labels_with_boxes(labels, {label: box for label, (box, _m) in first.items()},
                                      pixels.shape)
    return search(with_borders.astype(np.float32))


def _side_shift(before, after, side: int) -> float:
    """How far one side of a box lies outside the same side of an earlier box, in pixels."""
    old = _side_frames(before.center, before.width, before.height, before.angle)[side]
    new = _side_frames(after.center, after.width, after.height, after.angle)[side]
    return float((old[0] - new[0]) @ old[2])


def _strip_look(pixels: np.ndarray, frame, first: int, end: int) -> tuple[np.ndarray, float]:
    """Describe the strip that lies first to end pixels inside one side of a box.

    Returns (level, change). level: the color of the strip, one value per
    channel. change: how much the brightness differs along the side, in
    levels. The middle 80% of the side is cut into stretches, as in
    _outside_curves, and the change is the difference between the lightest
    and the darkest stretch but one. Blank paper gives a small change, a
    picture a large one.
    """
    middle, along, inward, length = frame
    seg_len = max(1, int(length * 0.8) // FAINT_LINE_SEGMENTS)
    use = seg_len * FAINT_LINE_SEGMENTS
    strip = _sample_strip(pixels, middle - along * (use / 2.0), along, inward, use, first, end)
    strip = strip.astype(np.float32) * _level_scale(pixels)
    parts = strip.reshape(end - first, FAINT_LINE_SEGMENTS, seg_len, -1).mean(axis=(0, 2))
    gray = np.sort(parts.mean(axis=1))
    return np.median(parts, axis=0), float(gray[-2] - gray[1])


def _even_border_sides(pixels: np.ndarray, box: PhotoBox, label: int, label_img: np.ndarray,
                       nominal_dpi: float, widths: list[float]) -> tuple[list[int], bool]:
    """Use the white border found on some sides to place the other sides.

    widths: one number per side, in pixels. How far the far search and the
    empty-area model moved the side out from the edge of the picture. 0
    for a side that was not moved.

    A white border has the same width on all sides of a print. When two
    or more sides were moved out by the same distance, the print has a
    border of that width, and a side that was not moved still lies on the
    edge of the picture. That happens where another print or a cut lies
    close by: the far search and the model keep away from both.

    Such a side is moved out by the border width when something marks the
    paper edge there: a line in the lid, averaged along the side (see
    _curve_lines), or the start of another print or of a cut. All of them
    must lie at the border width, give or take the width of a shadow.

    A side that was not moved may also lie on the paper edge already: the
    edge search found it there. Then blank paper lies inside it, as inside
    the sides that were moved, and the side stays. The strips inside the
    moved sides show what the paper of this print looks like and how much
    it differs from side to side (see _strip_look).

    The box is changed in place. Returns (numbers of the sides moved, True
    when a side should have a border and nothing marks its paper edge).
    """
    px_per_mm = nominal_dpi / MM_PER_INCH
    tolerance = SHADOW_MAX_MM * px_per_mm
    known = [width for width in widths if width > tolerance]
    if len(known) < 2 or max(known) - min(known) > tolerance:
        return [], False
    border = float(np.median(known))
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    # The middle half of the border, clear of both of its edges.
    first, end = int(round(0.25 * border)), int(round(0.75 * border))
    if end - first < 2:
        return [], False
    looks = [_strip_look(pixels, frame, first, end) for frame in frames]
    paper = [looks[side] for side in range(4) if widths[side] > tolerance]
    level = np.median([look[0] for look in paper], axis=0)
    # How far the paper of one side may be off: as far as the moved sides
    # are from each other, plus the change along a side, plus one level
    # for the steps of an 8 bit file.
    change = max(look[1] for look in paper)
    apart = max(float(np.abs(look[0] - level).max()) for look in paper)
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    keep_off = max(1, int(round(NEIGHBOR_KEEP_OFF_MM * px_per_mm)))
    window = max(5, int(round(FAINT_LINE_WINDOW_MM * px_per_mm)) | 1)
    moved, short = [], False
    for side in range(4):
        if widths[side] > tolerance:
            continue
        if (float(np.abs(looks[side][0] - level).max()) <= 2.0 * apart + change + 1.0
                and looks[side][1] <= 2.0 * change + 1.0):
            # Blank paper inside this side: it lies on the paper edge.
            continue
        frame = frames[side]
        middle, along, inward, length = frame
        # A side at the border of the scan: the paper edge is not on the scan.
        ends = [middle + along * (sign * length / 2.0) - inward * border for sign in (-1.0, 1.0)]
        if any(not (0.0 <= x <= full_w and 0.0 <= y <= full_h) for x, y in ends):
            continue
        # Where another print, a cut or the border of the scan begins.
        use = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION))
        reach = int(math.ceil(border + tolerance + 2 * keep_off)) + 1
        other = _sample_strip(label_img, middle - along * (use / 2.0), along, -inward, use, 0,
                              reach, interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
        blocked = ((other != 0) & (other != label)).mean(axis=1) >= MIN_SIDE_INLIER_FRACTION
        stop = int(np.argmax(blocked)) if blocked.any() else None
        if stop is not None and stop < border - tolerance:
            # No room for a border of this width.
            short = True
            continue
        shift = None
        if stop is not None:
            shift = min(border, float(stop))
        else:
            # _curve_lines needs two windows of lid. Where another print
            # lies close beyond the border, there is less lid than that,
            # and the window is made to fit, down to the width of a shadow.
            # The boxes of the other prints hold their whole paper, so
            # only their shadow is kept off. A line further out than the
            # border width does not count below.
            near = max(int(round(tolerance)), int(border) - window)
            least = max(5, int(round(tolerance)) | 1)
            curves = _outside_curves(pixels, frame, near, near + 3 * window, label,
                                     label_img, scale, int(math.ceil(tolerance)), 2 * least,
                                     level_from=0)
            if curves is not None:
                fit = min(window, len(curves) // 2)
                fit -= 1 - fit % 2
                places = [near + place for place, _height in _curve_lines(curves, fit)]
                if any(abs(place - border) <= tolerance for place in places):
                    shift = border
        if shift is None:
            short = True
            continue
        _move_side(box, side, shift)
        moved.append(side)
    return moved, short


def _trim_to_border(boxes: dict, widths: dict, nominal_dpi: float) -> None:
    """Pull back a side that reaches past the border width onto another print.

    boxes: for each region label, (box, ...) as _even_border_sides left it.
    widths: for each region label, how far each side lies outside the edge
        of the picture, in pixels (0 for a side on the picture edge).

    A white border has the same width on all sides of a print. The sides
    that do not lie on another print give that width, when two or more of
    them agree within the width of a shadow. Otherwise all the other sides
    of the print must agree. A side that lies on or inside the box of
    another print, and further out than the border width by more than a
    shadow width, took the paper edge of that print. It is moved in to the
    border width. The boxes are changed in place.
    """
    tolerance = SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH

    def agreed(values):
        values = [value for value in values if value > tolerance]
        if len(values) < 2 or max(values) - min(values) > tolerance:
            return None
        return float(np.median(values))

    for label, entry in boxes.items():
        box = entry[0]
        touching = [any(_far_side_on_neighbor(box, side, other[0], tolerance) is not None
                        for other_label, other in boxes.items() if other_label != label)
                    for side in range(4)]
        free = agreed([width for k, width in enumerate(widths[label]) if not touching[k]])
        for side in range(4):
            if not touching[side]:
                continue
            border = free if free is not None else agreed(
                [width for k, width in enumerate(widths[label]) if k != side])
            if border is None:
                continue
            excess = widths[label][side] - border
            if excess > tolerance:
                _move_side(box, side, -excess)
                widths[label][side] -= excess


# ---------------------------------------------------------------------------
# A print that was cut short: the print size tells where to look
# ---------------------------------------------------------------------------


def _is_other_print_size(width: float, height: float, dpi: float) -> bool:
    """True when a box has one of the sizes in OTHER_PRINT_SIZES_INCHES."""
    match = PRINT_MATCH_MM / MM_PER_INCH
    short, long = sorted((width / dpi, height / dpi))
    return any(abs(short - print_short) <= match and abs(long - print_long) <= match
               for print_short, print_long in OTHER_PRINT_SIZES_INCHES)


def _size_name(short: float, long: float) -> str:
    """Name of a print size given in inches, such as 3.5x5."""
    return f"{short:g}x{long:g}"


def _recovery_sizes(dark: bool = False, learned=()) -> list[tuple[str, float, float]]:
    """List the print sizes that a box is compared with: name, short, long.

    On a dark background these are the sizes of CUT_PRINT_SIZES alone. On
    a light background every listed size counts, and so do the sizes that
    were learned from the other prints on the scan.

    learned: sizes of other prints on this scan, as (short side, long
        side, number of prints that have it), in inches.
    """
    sizes = list(CUT_PRINT_SIZES)
    if dark:
        return sizes
    match = PRINT_MATCH_MM / MM_PER_INCH
    for short, long in OTHER_PRINT_SIZES_INCHES + MORE_PRINT_SIZES_INCHES:
        name = "9x13 cm" if (short, long) == OTHER_PRINT_SIZES_INCHES[-1] else _size_name(
            short, long)
        sizes.append((name, short, long))
    for short, long, count in learned:
        if count >= LEARNED_SIZE_MIN_PRINTS and not any(
                abs(short - s) <= match and abs(long - l) <= match for _, s, l in sizes):
            sizes.append((_size_name(round(short, 2), round(long, 2)), short, long))
    return sizes


def _is_whole_print(width: float, height: float, dpi: float, dark: bool = False,
                    learned=()) -> bool:
    """True when a box has the size of a whole print in both directions.

    The sizes are those of _recovery_sizes. A size that one other print on
    the scan has also counts: two prints that agree in both directions to
    PRINT_MATCH_MM are prints of one size. A size a little smaller than a
    size of CUT_PRINT_SIZES in both directions needs LEARNED_SIZE_MIN_PRINTS
    other prints: two prints of one size that were both cut short, or that
    both lost a white border, agree on such a size too.
    """
    match = PRINT_MATCH_MM / MM_PER_INCH
    short, long = sorted((width / dpi, height / dpi))
    sizes = [(s, l) for _, s, l in _recovery_sizes(dark)]
    if not dark:
        sizes += [(s, l) for s, l, count in learned
                  if count >= LEARNED_SIZE_MIN_PRINTS or not any(
                      match < cs - s <= SIZE_TOLERANCE * cs and match < cl - l <= SIZE_TOLERANCE * cl
                      for _, cs, cl in CUT_PRINT_SIZES)]
    return any(abs(short - s) <= match and abs(long - l) <= match for s, l in sizes)


def _learned_sizes(sizes: list[tuple[float, float] | None], index: int, dpi: float
                   ) -> list[tuple[float, float, int]]:
    """Sizes of the other prints on a scan, for the print with number `index`.

    sizes: (width, height) in pixels of each print whose four sides were
        measured, None for the others.
    Returns (short side, long side, number of other prints that have this
    size), in inches. Prints count as one size when both sides agree
    within PRINT_MATCH_MM.
    """
    match = PRINT_MATCH_MM * dpi / MM_PER_INCH
    others = [tuple(sorted(size)) for k, size in enumerate(sizes)
              if k != index and size is not None]
    found: list[tuple[float, float, int]] = []
    for short, long in others:
        same = [o for o in others if abs(o[0] - short) <= match and abs(o[1] - long) <= match]
        mean = (float(np.mean([o[0] for o in same])) / dpi,
                float(np.mean([o[1] for o in same])) / dpi)
        if not any(abs(mean[0] - f[0]) * dpi <= match and abs(mean[1] - f[1]) * dpi <= match
                   for f in found):
            found.append((mean[0], mean[1], len(same)))
    return found


def _may_have_lost_border(pixels: np.ndarray, box: PhotoBox, label: int,
                          label_img: np.ndarray, dpi: float, size_dpi: float) -> str | None:
    """Name the listed print size that a box may be, less a white border all around.

    The box has that size less a white border (_lost_border_size, with
    size_dpi), and no side has a shadow line of its own. A side with a
    shadow line is a paper edge, so its border cannot be lost.
    Returns None otherwise.
    """
    name = _lost_border_size(*sorted((box.width / size_dpi, box.height / size_dpi)))
    if name is None:
        return None
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    if any(_shadow_depth(pixels, frame, label, label_img, scale, dpi) > 0.0 for frame in frames):
        return None
    return name


def _even_border_moves(moved: list[int], grown_w: float, grown_h: float, dpi: float) -> bool:
    """True when two neighboring sides were moved out by one border width.

    moved: the sides that were moved. grown_w, grown_h: how much the box
    grew, in pixels. Two neighboring sides that both moved out by the same
    distance (within CUT_LINE_TOLERANCE_MM), a width that a white border
    can have, are what a print that lost its border all around shows when
    the paper edge can be seen on those two sides only. The other two sides
    then lack the border as well, and the box is still short.
    """
    px_per_mm = dpi / MM_PER_INCH
    if len(moved) != 2 or (moved[0] < 2) == (moved[1] < 2):
        return False
    return (abs(grown_w - grown_h) <= CUT_LINE_TOLERANCE_MM * px_per_mm
            and BORDER_MIN_MM <= (grown_w + grown_h) / 2.0 / px_per_mm <= BORDER_MAX_MM)


def _lost_border_size(short: float, long: float) -> str | None:
    """Name the listed print size that a size in inches is, less a white border.

    That is, the size is short of the listed size by the same length in
    both directions (within CUT_LINE_TOLERANCE_MM), and half of that
    length is a width that a white border can have. Returns None when no
    listed size fits.
    """
    for name, print_short, print_long in _recovery_sizes(False):
        miss_short = (print_short - short) * MM_PER_INCH
        miss_long = (print_long - long) * MM_PER_INCH
        if (min(miss_short, miss_long) > PRINT_MATCH_MM
                and abs(miss_short - miss_long) <= CUT_LINE_TOLERANCE_MM
                and BORDER_MIN_MM <= (miss_short + miss_long) / 4.0 <= BORDER_MAX_MM):
            return name
    return None


def _doubt_size_names(learned=()) -> set[str]:
    """Names of the sizes that give a doubt without any other sign of a cut.

    These are the sizes of CUT_PRINT_SIZES and a size that the other
    prints on the scan agree on. A box that is short of another listed
    size gets a doubt only when the scan also shows a sign of a cut.
    """
    listed = len(_recovery_sizes(False))
    return {name for name, _, _ in CUT_PRINT_SIZES} | {
        name for name, _, _ in _recovery_sizes(False, learned)[listed:]}


def _measured_size(region: _Region, refined: _Refined | None,
                   model_found: tuple[PhotoBox, list[int]] | None,
                   border_found: tuple[PhotoBox, list[int], bool] | None
                   ) -> tuple[float, float] | None:
    """Size of a print in pixels, for comparing the prints on a scan.

    refined: what the edge search found for the region. model_found: the
    box and moved sides from _model_boxes, when the region was searched
    there. border_found: the box from _even_border_sides, when there was
    one. The size is that of the box as _detect starts to check it.

    Returns (width, height), or None when the print runs off the scan or
    one of its sides was not measured.
    """
    if refined is None or not refined.tilt_agreed or region.touches:
        return None
    found = list(refined.found)
    box = refined
    if model_found is not None:
        box, moved = model_found
        for side in moved:
            found[side] = True
    if not all(found):
        return None
    if border_found is not None:
        box = border_found[0]
    return box.width, box.height


def _far_short_of_learned(width: float, height: float, dpi: float, learned=()
                          ) -> tuple[str, tuple[int, int]] | None:
    """A size of the other prints that a box matches in one direction and
    lacks more than CUT_MAX_SHARE of in the other.

    learned: as _learned_sizes gives it. Only a size that at least
    LEARNED_SIZE_MIN_PRINTS other prints have counts. Returns (name of the
    size, the two sides that may be cut, in the order of SIDE_NAMES), or
    None.
    """
    match = PRINT_MATCH_MM * dpi / MM_PER_INCH
    for short, long, count in learned:
        if count < LEARNED_SIZE_MIN_PRINTS:
            continue
        for print_w, print_h in ((short * dpi, long * dpi), (long * dpi, short * dpi)):
            if abs(width - print_w) <= match and print_h - height > CUT_MAX_SHARE * print_h:
                return _size_name(round(short, 2), round(long, 2)), (0, 1)
            if abs(height - print_h) <= match and print_w - width > CUT_MAX_SHARE * print_w:
                return _size_name(round(short, 2), round(long, 2)), (2, 3)
    return None


def _print_shortfalls(width: float, height: float, dpi: float, dark: bool = True,
                      learned=(), direction: tuple[int, int] | None = None
                      ) -> list[tuple[float, tuple[int, int], str]]:
    """List the prints that a box matches in one direction only.

    Each entry is (missing pixels, the two sides that may be cut, name of
    the print size). The sides are numbers in the order of SIDE_NAMES:
    (0, 1) when the height is short, (2, 3) when the width is short. The
    entry with the least missing comes first, and only entries that are
    short in the same direction as that one are kept. Two entries happen
    when a side lies between an inch size and a metric size, such as
    100.8 mm between 10 cm and 4 inches.

    direction: when given, only the entries with these two sides.
    """
    px_per_mm = dpi / MM_PER_INCH
    match = PRINT_MATCH_MM * px_per_mm
    low = CUT_MIN_MM * px_per_mm
    other = _is_other_print_size(width, height, dpi) or _is_whole_print(
        width, height, dpi, dark, learned)
    found = []
    agreed: list = []
    for name, short, long in _recovery_sizes(dark, learned):
        for print_w, print_h in ((short * dpi, long * dpi), (long * dpi, short * dpi)):
            if abs(width - print_w) <= match:
                missing, full, pair = print_h - height, print_h, (0, 1)
            elif abs(height - print_h) <= match:
                missing, full, pair = print_w - width, print_w, (2, 3)
            else:
                continue
            if not low < missing <= CUT_MAX_SHARE * full:
                continue
            if other and missing > CUT_MAX_INCHES * dpi:
                # A whole print of another size, such as 5x5.
                continue
            if (float(missing), pair, name) not in found:
                found.append((float(missing), pair, name))
                if any(count >= LEARNED_SIZE_MIN_PRINTS and abs(short - s) * dpi <= match
                       and abs(long - l) * dpi <= match for s, l, count in learned):
                    agreed.append(found[-1])
    if direction is not None:
        found = [entry for entry in found if entry[1] == direction]
        agreed = [entry for entry in agreed if entry[1] == direction]
    if agreed:
        # The other prints on the scan have this size. It counts for more
        # than the listed sizes that also fit.
        found = agreed
    found.sort()
    return [entry for entry in found if entry[1] == found[0][1]]


def _curve_lines(curves: np.ndarray, window: int) -> list[tuple[float, float]]:
    """Find lines in brightness curves that were measured across the lid.

    curves: shape (rows, channels), one row per pixel of distance.
    A line is a narrow dip or bump, or a step, that stands out from the
    slow changes of the lid. Returns (place, height in levels) for each
    line. The place counts in rows from the start of the curves.
    """
    rows, channels = curves.shape
    half = window // 2
    if rows < 2 * window:
        return []
    # Height of the line at each place, as a multiple of what is needed.
    score = np.zeros(rows + 1)
    levels = np.zeros(rows + 1)
    for c in range(channels):
        curve = curves[:, c].astype(np.float64)
        padded = np.pad(curve, half, mode="reflect", reflect_type="odd")
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
        dip = curve - smooth
        sigma = 1.4826 * float(np.median(np.abs(dip - np.median(dip))))
        # The smoothed copy follows part of the noise, most of all on a
        # short curve. The change from one row to the next gives a second
        # measure of the noise, and the larger of the two counts.
        change = np.diff(curve)
        row_noise = 1.4826 * float(np.median(np.abs(change - np.median(change)))) / math.sqrt(2.0)
        need = max(FAINT_LINE_MIN_LEVELS, FAINT_LINE_SIGMAS * max(sigma, row_noise))
        dip = np.abs(dip)
        is_dip = dip >= need
        better = is_dip & (dip / need > score[:rows])
        score[:rows][better] = (dip / need)[better]
        levels[:rows][better] = dip[better]
        # A step: the mean just beyond each place minus the mean before it.
        total = np.concatenate([[0.0], np.cumsum(curve)])
        d = np.arange(half, rows - half + 1)
        step = (total[d + half] - 2.0 * total[d] + total[d - half]) / half
        step = step - np.median(step)
        sigma = 1.4826 * float(np.median(np.abs(step - np.median(step))))
        # A step is the difference of two means over `half` rows each.
        sigma = max(sigma, row_noise * math.sqrt(2.0 / half))
        need = max(FAINT_LINE_MIN_LEVELS, FAINT_LINE_SIGMAS * sigma)
        step = np.abs(step)
        # A dip also shows in the step curve, as a bump on either side of
        # it. Those bumps are not lines of their own.
        near_dip = cv2.dilate(is_dip.astype(np.uint8), np.ones((2 * window + 1, 1), np.uint8))
        is_step = (step >= need) & (near_dip.ravel()[np.minimum(d, rows - 1)] == 0)
        better = is_step & (step / need > score[d])
        score[d[better]] = (step / need)[better]
        levels[d[better]] = step[better]
    lines = []
    places = np.nonzero(score > 0)[0]
    start = 0
    for i in range(1, len(places) + 1):
        # Places close together are one line.
        if i == len(places) or places[i] - places[i - 1] > half:
            group = places[start:i]
            best = int(group[np.argmax(score[group])])
            lines.append((best + 0.5, float(levels[best])))
            start = i
    return lines


def _shadow_rows(dpi: float) -> tuple[int, int, int, int]:
    """Rows of a curve across the lid that hold a shadow and the bare lid.

    Returns (first shadow row, end of the shadow rows, first lid row, end
    of the lid rows), counted in pixels outward from the paper edge.
    """
    px_per_mm = dpi / MM_PER_INCH
    first = max(1, int(round(SHADOW_FOOT_FROM_MM * px_per_mm)))
    end = first + max(1, int(round(SHADOW_FOOT_DEPTH_MM * px_per_mm)))
    lid_first = max(end + 1, int(round(SHADOW_REFERENCE_FROM_MM * px_per_mm)))
    lid_end = max(lid_first + 3, int(round(SHADOW_REFERENCE_TO_MM * px_per_mm)))
    return first, end, lid_first, lid_end


def _shadow_depth(pixels: np.ndarray, frame, label: int, label_img: np.ndarray, scale,
                  dpi: float) -> float:
    """Measure the shadow that runs along the outside of one side.

    Returns how much darker the lid is next to the side than further out,
    in levels, or 0.0 when no shadow shows. What the blur of the edge adds
    is taken off first: it is measured on the paper side of the edge, where
    a shadow does not reach.
    """
    px_per_mm = dpi / MM_PER_INCH
    first, end, lid_first, lid_end = _shadow_rows(dpi)
    inside = max(2, int(round(SHADOW_MAX_MM * px_per_mm)))
    keep_off = max(1, int(round(NEIGHBOR_KEEP_OFF_MM * px_per_mm)))
    curves = _outside_curves(pixels, frame, -inside, lid_end, label, label_img, scale,
                             keep_off, inside + lid_end)
    if curves is None:
        return 0.0
    # The side is known to a part of a pixel. At 150 dpi half a pixel of
    # picture in the first row of the lid reads like a shadow. So the rows
    # are counted from the place where the curve itself jumps, when that
    # is one row away from the side.
    jumps = np.abs(np.diff(curves[inside - 2:inside + 2], axis=0)).max(axis=1)
    shift = int(np.argmax(jumps)) - 1
    if shift:
        curves = curves[1:] if shift > 0 else np.concatenate([curves[:1], curves])
    lid = np.median(curves[inside + lid_first:], axis=0)
    paper = curves[:max(1, inside // 2)].mean(axis=0)
    darker = lid[None, :] - curves[inside + first:inside + end]
    # The same distances inside the edge, nearest row first. Blur pulls
    # these rows toward the lid color. A change the other way is part of
    # the picture and is left out.
    toward_lid = np.sign(lid - paper)[None, :]
    blur = (curves[inside - end:inside - first][::-1] - paper[None, :]) * toward_lid
    # The correction may only lower the reading. A picture that gets
    # lighter or darker toward its own edge looks like blur here, and no
    # shadow is reported where the lid itself is not darker.
    corrected = np.minimum(darker, darker - toward_lid * np.maximum(blur, 0.0))
    # A shadow darkens every channel. A JPEG file carries color at half
    # resolution, so the color of the picture bleeds a pixel or two into
    # the lid and darkens one channel there. The weakest channel counts.
    depth = float(corrected.mean(axis=0).min())
    step = float(np.abs(paper - lid).max())
    return depth if depth >= max(SHADOW_MIN_LEVELS, SHADOW_MIN_SHARE * step) else 0.0


def _edge_is_sharp(pixels: np.ndarray, frame, label: int, label_img: np.ndarray, scale,
                   dpi: float) -> bool:
    """True when the brightness jumps at a side, as it does at a paper edge.

    The jump at the side is compared with the change from one pixel to the
    next further inside the picture, both averaged along the side.
    """
    px_per_mm = dpi / MM_PER_INCH
    near = max(2, int(round(SHARP_NEAR_MM * px_per_mm)))
    inside = near + max(4, int(round(SHARP_INSIDE_MM * px_per_mm)))
    keep_off = max(1, int(round(NEIGHBOR_KEEP_OFF_MM * px_per_mm)))
    curves = _outside_curves(pixels, frame, -inside, near, label, label_img, scale, keep_off,
                             inside + near)
    if curves is None:
        return False
    # change[i] lies between rows i and i + 1. The side lies at inside - 1.
    change = np.abs(np.diff(curves, axis=0)).max(axis=1)
    jump = float(change[inside - 1 - near:inside + near].max())
    usual = float(np.median(change[:inside - 1 - near]))
    return jump >= SHARP_FACTOR * max(usual, SHARP_MIN_LEVELS)


def _lines_outside(pixels: np.ndarray, frame, reach: float, label: int,
                   label_img: np.ndarray, scale, dpi: float) -> list[float]:
    """Find lines that run outside one side, parallel to it.

    Returns the distance of each line from the side, in pixels. The lid is
    looked at from CUT_NEAR_MM up to `reach` pixels outside the side, or up
    to the next region or the scan border. A weak line close to the side
    is a JPEG ripple of the side and is left out.
    """
    px_per_mm = dpi / MM_PER_INCH
    near = max(2, int(round(CUT_NEAR_MM * px_per_mm)))
    window = max(5, int(round(CUT_WINDOW_MM * px_per_mm)) | 1)
    inside = max(2, int(round(SHADOW_MAX_MM * px_per_mm)))
    keep_off = max(1, int(round(FAINT_LINE_KEEP_OFF_MM * px_per_mm)))
    far = int(math.ceil(reach)) + 2 * window
    curves = _outside_curves(pixels, frame, -inside, far, label, label_img, scale, keep_off,
                             inside + near + 2 * window, level_from=inside + near)
    if curves is None:
        return []
    lid = curves[inside + near:]
    # Brightness step at the side itself, to judge ripples by.
    step = float(np.abs(curves[:max(1, inside // 2)].mean(axis=0)
                        - np.median(lid[:2 * window], axis=0)).max())
    found = []
    for place, height in _curve_lines(lid, window):
        distance = near + place
        if distance <= RIPPLE_PX and height * RIPPLE_RATIO < step:
            continue
        found.append(float(distance))
    # The end of a band that differs from the lid in its brightness, its
    # color cast or its texture, with no line at all (see _band_edges).
    start = max(near, RIPPLE_PX)
    profile = _side_profile(pixels, frame, start, far, label, label_img, scale, keep_off)
    if profile is not None:
        tolerance = CUT_LINE_TOLERANCE_MM * px_per_mm
        for place in _band_edges(profile[0], px_per_mm):
            distance = float(start + place)
            if all(abs(distance - other) > tolerance for other in found):
                found.append(distance)
    return found


def _corner_evidence(pixels: np.ndarray, frames, side: int, neighbor: int, cut: float,
                     shadow: float, label: int, label_img: np.ndarray, scale,
                     dpi: float) -> tuple[bool | None, bool]:
    """Look at a neighboring paper edge where it would run on past a side.

    side, neighbor: numbers of the side that may be cut and of a side next
        to it. cut: how far the side may be cut, in pixels.
    shadow: depth of the shadow along the neighbor (0.0 for none).

    When the side is cut short, the paper goes on beyond it, and so does
    the neighbor's edge: as a shadow line, or as a step between the lid and
    a part of the picture that is nearly as light. The strip looked at
    follows the neighbor's line from the corner outward. It starts beyond
    the shadow of the side itself and ends before the place where the
    print would end.

    Returns (runs on, ends). runs on: True when a line shows there, False
    when none shows, None when the strip could not be looked at. ends: True
    when the neighbor has a shadow along the box and that shadow clearly
    stops at the corner, which makes the side a real paper edge.
    """
    px_per_mm = dpi / MM_PER_INCH
    middle, along, inward, length = frames[side]
    out_side, out_neighbor = -inward, -frames[neighbor][2]
    # The neighbor lies at one end of the side.
    end = 1.0 if float(np.dot(out_neighbor, along)) > 0 else -1.0
    corner = middle + along * (end * length / 2.0)
    start = max(2, int(round(SHADOW_MAX_MM * px_per_mm)))
    stop = int(math.floor(cut - max(1.0, CUT_CORNER_END_MM * px_per_mm)))
    reach = max(8, int(round(CUT_CORNER_REACH_MM * px_per_mm)))
    least = max(4, int(round(CUT_CORNER_MIN_MM * px_per_mm)))
    if stop - start < least:
        return None, False
    origin = corner + out_side * start
    other = _sample_strip(label_img, origin, out_side, out_neighbor, stop - start, -reach, reach,
                          interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
    bad = ((other != 0) & (other != label)).any(axis=0)
    if bad.any():
        # Stop before another region or the scan border.
        keep_off = max(1, int(round(FAINT_LINE_KEEP_OFF_MM * px_per_mm)))
        stop = start + int(np.argmax(bad)) - keep_off
        if stop - start < least:
            return None, False
    strip = _sample_strip(pixels, origin, out_side, out_neighbor, stop - start, -reach, reach)
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    # The strip is cut into pieces along its length and the median over
    # the pieces is taken, each piece brought to the same level first. A
    # dust speck then does not show as a line.
    pieces = int(np.clip(strip.shape[1] // CUT_CORNER_PIECE_PX, 1, CUT_CORNER_PIECES))
    piece_len = strip.shape[1] // pieces
    means = strip[:, :pieces * piece_len].reshape(
        strip.shape[0], pieces, piece_len, strip.shape[2]).mean(axis=2)
    base = np.median(means, axis=0, keepdims=True)
    curves = np.median(means - (base - np.median(base, axis=1, keepdims=True)), axis=1)
    window = max(5, int(round(CUT_CORNER_WINDOW_MM * px_per_mm)) | 1)
    # The neighbor's line lies at row `reach`. Its shadow lies just outside.
    low = reach - 0.5 * px_per_mm
    high = reach + SHADOW_MAX_MM * px_per_mm
    runs_on = any(low <= place <= high for place, _ in _curve_lines(curves, window))
    ends = False
    if shadow > 0.0 and not runs_on:
        first, last, lid_first, lid_end = _shadow_rows(dpi)
        outside = curves[reach:]
        lid_rows = outside[lid_first:lid_end]
        lid = np.median(lid_rows, axis=0)
        depth = float((lid - outside[first:last].mean(axis=0)).max())
        noise = float(lid_rows.std(axis=0).max())
        ends = depth + 3.0 * noise < 0.5 * shadow
    return runs_on, ends


def _room_outside(frame, distance: float, label: int, label_img: np.ndarray, scale) -> bool:
    """True when a side can move out by `distance` pixels.

    The added strip must lie inside the scan, clear of every other region
    and of the strips cleared along the scan edges.
    """
    middle, along, inward, length = frame
    origin = middle - along * (length / 2.0)
    strip = _sample_strip(label_img, origin, along, -inward, int(round(length)), 0,
                          int(math.ceil(distance)), interp=cv2.INTER_NEAREST, scale=scale,
                          border_value=-1.0)
    return strip is not None and not bool(((strip != 0) & (strip != label)).any())


def _move_side(box: PhotoBox, side: int, distance: float) -> None:
    """Move one side of a box outward, in place. The other sides stay."""
    middle, along, inward, length = _side_frames(box.center, box.width, box.height,
                                                 box.angle)[side]
    shift = -inward * (distance / 2.0)
    box.center = (float(box.center[0] + shift[0]), float(box.center[1] + shift[1]))
    if side < 2:
        box.height += distance
    else:
        box.width += distance


def _straight_share(pixels: np.ndarray, frame, label: int, label_img: np.ndarray,
                    dpi: float) -> float:
    """Share of the places along a side that lie on one straight paper edge.

    0.0 when the side cannot be measured as a straight edge parallel to
    the box.
    """
    middle, along, inward, length = frame
    edge = _edge_points(pixels, middle, along, inward, length, dpi, label_img, label)
    if edge is None or edge[2] or abs(math.degrees(math.atan(edge[1]))) > SIDE_ANGLE_TOLERANCE:
        return 0.0
    use = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION))
    bins = use // max(4, use // EDGE_SAMPLES_PER_SIDE)
    return len(edge[0]) / max(bins, 1)


def _strong_edge_share(pixels: np.ndarray, frame, dpi: float) -> float:
    """Share of the places along a side that show a strong edge on one line.

    A picture that fades into the lid color has no strong, sharp edge at
    its side. A paper edge that is hidden only in places, by lid-colored
    patches of the picture, still shows one at the other places, all on
    one straight line. Strong means CUT_STRONG_FACTOR times the edge
    threshold, more than the brightness changes close by. The side is
    looked at up to CUT_PARTIAL_IN_MM inside the box.
    """
    middle, along, inward, length = frame
    step = max(1, int(round(dpi / 300.0)))
    px_per_mm = dpi / MM_PER_INCH
    out_px = max(4, int(round(SEARCH_OUT_INCHES * dpi)))
    in_px = max(4, int(round(CUT_PARTIAL_IN_MM * px_per_mm))) + step
    use = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION))
    if use < 24:
        return 0.0
    origin = middle - along * (use / 2.0)
    grad, bin_len = _cross_gradient(pixels, origin, along, inward, use, -out_px, in_px, step)
    bins = grad.shape[1]
    noise = float(np.median(grad[:max(2, (out_px - step) // 2)]))
    threshold = CUT_STRONG_FACTOR * max(EDGE_MIN_GRADIENT, EDGE_NOISE_FACTOR * noise)
    window = max(2, int(round(SHADOW_MAX_MM * px_per_mm)))
    strong = _sharp_changes(grad, window, threshold)
    has = strong.any(axis=0)
    if has.sum() < 6:
        return 0.0
    s = (np.nonzero(has)[0] + 0.5) * bin_len
    t = np.argmax(strong, axis=0)[has].astype(np.float64)
    fit = _fit_line_by_votes(s, t, LINE_INLIER_PX * max(1.0, dpi / 300.0))
    return 0.0 if fit is None else float(fit[2].sum()) / bins


def _settle_moved_sides(pixels: np.ndarray, box: PhotoBox, moved: list[int], label: int,
                        label_img: np.ndarray, dpi: float) -> None:
    """Measure sides that were moved out from close by, in place.

    Where the paper edge is sharp enough to be measured at its new place,
    the side is put on it. It moves by CUT_LINE_TOLERANCE_MM at most.
    """
    tolerance = CUT_LINE_TOLERANCE_MM * dpi / MM_PER_INCH
    for side in moved:
        middle, along, inward, length = _side_frames(box.center, box.width, box.height,
                                                     box.angle)[side]
        edge = _edge_points(pixels, middle, along, inward, length, dpi, label_img, label)
        if edge is None or edge[2] or abs(math.degrees(math.atan(edge[1]))) > SIDE_ANGLE_TOLERANCE:
            continue
        shift = float(np.median((edge[0] - middle[None, :]) @ inward))
        if abs(shift) <= tolerance:
            _move_side(box, side, -shift)


def _line_sums(first: list[float], second: list[float], missing: float,
               tolerance: float) -> list[tuple[float, float]]:
    """Ways to make up a missing length from lines outside two opposite sides.

    first, second: distances of the lines found outside each side. Returns
    (move of the first side, move of the second side) for every choice of
    one line, or one line on each side, that adds up to the missing length.
    """
    return [(a, b) for a in [0.0] + first for b in [0.0] + second
            if a + b > 0.0 and abs(a + b - missing) <= tolerance]


def _recover_both_directions(pixels: np.ndarray, box: PhotoBox, label: int,
                             label_img: np.ndarray, dpi: float, dark: bool = False,
                             measured: list[bool] | None = None, learned=(),
                             coarse: list | None = None,
                             wavy: list[bool] | None = None) -> tuple[list[int], str | None]:
    """Deal with a box that is short of one print size in both directions.

    This is a print with lid-colored parts on two neighboring sides, or a
    smaller print. Sides are moved only when the scan shows the missing
    paper edges: lines or band ends outside the box that give one and the
    same print size in both directions, each within CUT_LINE_TOLERANCE_MM.
    The sides are moved in place and the box gets a warning.

    Without such lines the box stays. It gets a doubt when it is close to
    that print size (within SIZE_TOLERANCE in both directions), because a
    4x6 print with two lid-colored sides must not pass as a clean result.
    A print that is a little smaller than 4x6 gets no doubt when all four
    sides are sharp paper edges with a shadow line, which a side inside a
    picture does not have. On a dark background there are no shadow
    lines, so such a box is always doubtful there. A box that is further
    from the print size is taken for a smaller print, with its size
    warning.

    dark: the background is dark. measured: one flag per side, False for a
    side that was not measured as a straight edge. None means all True.
    wavy: one flag per side, True for a side with a wavy cut.

    Returns (sides that were moved, text of the doubt or None).
    """
    px_per_mm = dpi / MM_PER_INCH
    match = PRINT_MATCH_MM * px_per_mm
    low = CUT_MIN_MM * px_per_mm
    tolerance = CUT_LINE_TOLERANCE_MM * px_per_mm
    # The listed size that the box may be, less a white border all around
    # (no side has a shadow line of its own, see _may_have_lost_border). A
    # wavy side is a deckle cut, which only a paper edge has, so such a
    # box kept its border.
    lost_name = None if dark or any(wavy or ()) else _may_have_lost_border(
        pixels, box, label, label_img, dpi, dpi)
    if _is_other_print_size(box.width, box.height, dpi) or (_is_whole_print(
            box.width, box.height, dpi, dark, learned) and (
            lost_name is None or _is_whole_print(box.width, box.height, dpi, dark))):
        # A whole print, such as a 4x6 print, which is also 1 inch short
        # of 5x7 in both directions. A size learned from the other prints
        # does not count when the box is a listed size less a white border
        # with no shadow line on any side: prints of one size that all
        # lost their white border agree on such a size, however many.
        return [], None
    candidates = []
    doubt_names = _doubt_size_names(learned)
    for name, short, long in _recovery_sizes(dark, learned):
        for print_w, print_h in ((short * dpi, long * dpi), (long * dpi, short * dpi)):
            miss_w, miss_h = print_w - box.width, print_h - box.height
            if (min(miss_w, miss_h) > match and max(miss_w, miss_h) > low
                    and miss_w <= CUT_MAX_SHARE * print_w and miss_h <= CUT_MAX_SHARE * print_h):
                # Being close to a size is a reason for a doubt only for
                # the sizes of _doubt_size_names, or when the box is short
                # by the same length in both directions, as a print that
                # lost its white border all around is. A border has a
                # width in millimeters, so on a small print that loss is a
                # larger share of the size than SIZE_TOLERANCE.
                close = (miss_w <= SIZE_TOLERANCE * print_w
                         and miss_h <= SIZE_TOLERANCE * print_h
                         and (dark or name in doubt_names
                              or abs(miss_w - miss_h) <= tolerance)) or name == lost_name
                candidates.append((miss_w, miss_h, name, close))
    if not candidates:
        return [], None
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    close_to = [name for _, _, name, close in candidates if close]

    def doubt() -> str | None:
        """The doubt for a box that is close to a print size, or None."""
        if not close_to:
            return None
        if not dark and (measured is None or all(measured)) and all(
                _edge_is_sharp(pixels, frame, label, label_img, scale, dpi)
                and _shadow_depth(pixels, frame, label, label_img, scale, dpi) > 0.0
                for frame in frames):
            # Four real paper edges: a print that is a little smaller.
            return None
        return DOUBT_CUT_SHORT_BOTH.format(size=close_to[0])

    reach_w = max(c[0] for c in candidates) + tolerance
    reach_h = max(c[1] for c in candidates) + tolerance
    lines: list[list[float]] = []
    if coarse is None:
        coarse = []
    for side in range(4):
        lines.append(_lines_far_outside(pixels, box, side, reach_h if side < 2 else reach_w,
                                        label, label_img, dpi, coarse))
    def lost_border() -> tuple[list[int], str | None]:
        """Try a white border lost on all four sides, else the doubt."""
        moved = [] if dark else _recover_lost_border(pixels, box, label, label_img, dpi,
                                                     candidates, lines)
        return (moved, None) if moved else ([], doubt())

    if not (lines[0] or lines[1]):
        # No line above or below: nothing to go by.
        return lost_border()
    answers = []
    for miss_w, miss_h, name, _ in candidates:
        down = _line_sums(lines[0], lines[1], miss_h, tolerance)
        across = _line_sums(lines[2], lines[3], miss_w, tolerance)
        if len(down) == 1 and len(across) == 1:
            answers.append((down[0] + across[0], name))
    if len(answers) != 1:
        return lost_border()
    moves, size_name = answers[0]
    lost = None if dark else _may_have_lost_border(pixels, box, label, label_img, dpi, dpi)
    if lost is not None and lost != size_name:
        # The lines give one print size, but the box is also another
        # print size less a white border all around. Nothing tells the
        # two apart.
        return [], DOUBT_CUT_SHORT_BOTH.format(size=lost)
    if not all(distance == 0.0 or _room_outside(frames[side], distance, label, label_img, scale)
               for side, distance in enumerate(moves)):
        return [], doubt()
    moved = [side for side, distance in enumerate(moves) if distance > 0.0]
    for side in moved:
        _move_side(box, side, moves[side])
    _settle_moved_sides(pixels, box, moved, label, label_img, dpi)
    box.warnings.append(WARN_EXTENDED.format(
        side=" and ".join(SIDE_NAMES[side] for side in moved), size=size_name))
    return moved, None


def _recover_lost_border(pixels: np.ndarray, box: PhotoBox, label: int, label_img: np.ndarray,
                         dpi: float, candidates: list, lines: list[list[float]]) -> list[int]:
    """Deal with a white border that was lost on all four sides.

    A white border has the same width all around. When the paper is about
    as light as the lid and casts no shadow line, the box can end at the
    picture on every side. The box is then short of a print size by the
    same length in both directions, twice the border width.

    candidates: (missing width, missing height, size name, close) for each
        print size the box is short of, see _recover_both_directions.
    lines: the lines found outside each side, see _lines_far_outside.

    The four sides are moved out by half the missing length when the two
    missing lengths agree within CUT_LINE_TOLERANCE_MM, half of it is a
    width that a white border can have (BORDER_MIN_MM to BORDER_MAX_MM), a
    line shows at that distance outside at least one side, and no side has
    a shadow line of its own (such a side is a paper edge). The box then
    gets a warning.

    Returns the sides that were moved: all four or none.
    """
    px_per_mm = dpi / MM_PER_INCH
    tolerance = CUT_LINE_TOLERANCE_MM * px_per_mm
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    fits = []
    for miss_w, miss_h, name, _ in candidates:
        border = (miss_w + miss_h) / 4.0
        if (abs(miss_w - miss_h) > tolerance
                or not BORDER_MIN_MM <= border / px_per_mm <= BORDER_MAX_MM):
            continue
        off = [abs(d - border) for side_lines in lines for d in side_lines]
        if off and min(off) <= tolerance:
            fits.append((min(off), border, name))
    if not fits:
        return []
    _, border, name = min(fits)
    if not all(_shadow_depth(pixels, frame, label, label_img, scale, dpi) == 0.0
               and _room_outside(frame, border, label, label_img, scale) for frame in frames):
        return []
    moved = [0, 1, 2, 3]
    for side in moved:
        _move_side(box, side, border)
    _settle_moved_sides(pixels, box, moved, label, label_img, dpi)
    box.warnings.append(WARN_EXTENDED.format(
        side=" and ".join(SIDE_NAMES[side] for side in moved), size=name))
    return moved


def _recover_print_size(pixels: np.ndarray, box: PhotoBox, label: int,
                        label_img: np.ndarray, dpi: float, dark: bool,
                        measured: list[bool], by_model: list[bool] | None = None,
                        learned=(), coarse: list | None = None,
                        wavy: list[bool] | None = None) -> tuple[list[int], str | None]:
    """Deal with a box that has the size of a print in one direction only.

    The direction that is short by less is asked (see
    _recover_print_size_toward). A box can be short of one print size in
    its width and of another in its height by as much, within twice
    PRINT_MATCH_MM: a 3x4 box is a 4x4 print cut in its width or a 3x5
    print cut in its height. Then the sizes do not tell the direction.
    When the scan says nothing against the box in the first direction,
    the other one is asked too.

    wavy: one flag per side, True for a side with a wavy cut (passed on to
        _recover_both_directions).

    Returns (sides that were moved, text of the doubt or None).
    """
    candidates = _print_shortfalls(box.width, box.height, dpi, dark, learned)
    if not candidates:
        return _recover_both_directions(pixels, box, label, label_img, dpi, dark, measured,
                                        learned, coarse, wavy)
    moved, doubt = _recover_print_size_toward(pixels, box, label, label_img, dpi, dark,
                                              measured, candidates, by_model, learned, coarse)
    if moved or doubt is not None:
        return moved, doubt
    other = (2, 3) if candidates[0][1] == (0, 1) else (0, 1)
    across = _print_shortfalls(box.width, box.height, dpi, dark, learned, other)
    if not across or across[0][0] - candidates[0][0] > 2.0 * PRINT_MATCH_MM * dpi / MM_PER_INCH:
        return [], None
    return _recover_print_size_toward(pixels, box, label, label_img, dpi, dark, measured,
                                      across, by_model, learned, coarse)


def _recover_print_size_toward(pixels: np.ndarray, box: PhotoBox, label: int,
                               label_img: np.ndarray, dpi: float, dark: bool,
                               measured: list[bool], candidates: list,
                               by_model: list[bool] | None = None, learned=(),
                               coarse: list | None = None) -> tuple[list[int], str | None]:
    """Deal with a box that has the size of a print in one direction only.

    candidates: the print sizes that the box is short of, all in one
        direction, as _print_shortfalls gives them.

    measured: one flag per side, in the order of SIDE_NAMES. False for a
        side that was not measured as a straight edge parallel to the
        others. Such a side keeps the rough position of the region.

    by_model: one flag per side, True for a side that the side search
        with the empty-area model placed (see _model_sides). Such a side
        lies where a band of the print stops and bare lid starts, so it
        counts as a real paper edge.

    The other direction is short, so one of two sides may be cut: a part
    of the picture there can look like the lid. The scan is asked which.

    A side is a real paper edge when it is a straight, sharp edge and no
    neighboring edge runs on past its corners. On a light background it
    must also be seen that a neighbor's shadow line stops at the corner,
    because a cut side with no shadow at all looks the same. A line
    further out does not count against a side that is proven this way.
    On a dark background nothing can prove it, so there must also be no
    line outside the side.

    A side was cut when one of these holds.
    - A line runs outside it where the print size says the paper ends.
      Lines outside both sides count too, when together they give the
      print size.
    - Both neighboring paper edges run on past it.
    - It is the only one of the two that is not a straight edge, no
      neighbor's shadow line stops at it, and the opposite side is a
      sharp paper edge that is straight along nearly all of its length.
    That side is moved out to the print size, in place, and the box gets a
    warning.

    When both sides are real paper edges, the print has another size and
    the box is left alone. On a dark background this is accepted only for
    a box that has one of the other known print sizes.

    In every other case the box is kept and a doubt is returned.

    Returns (sides that were moved, text of the doubt or None).
    """
    cut, pair, size_name = candidates[0]
    neighbors = (2, 3) if pair == (0, 1) else (0, 1)
    if not all(measured[n] for n in neighbors):
        # The direction that seems to match was not measured well.
        return [], None
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    tolerance = CUT_LINE_TOLERANCE_MM * dpi / MM_PER_INCH
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    shadows = {n: 0.0 if dark else _shadow_depth(pixels, frames[n], label, label_img, scale, dpi)
               for n in neighbors}

    weak = [not measured[side] for side in pair]
    lines, runs_on, ends_at, sharp, real = [], [], [], [], []
    shadow_ends: list[list[float]] = []
    if coarse is None:
        coarse = []
    for side in pair:
        shadow_ends.append([])
        found = _lines_far_outside(pixels, box, side, candidates[-1][0] + tolerance, label,
                                   label_img, dpi, coarse, shadow_ends[-1])
        corners = [_corner_evidence(pixels, frames, side, n, cut, shadows[n], label,
                                    label_img, scale, dpi) for n in neighbors]
        runs_on.append([bool(on) for on, _ in corners])
        ends_at.append(any(ends for _, ends in corners))
        sharp.append(measured[side]
                     and _edge_is_sharp(pixels, frames[side], label, label_img, scale, dpi))
        proven = (sharp[-1] and not any(runs_on[-1]) and ends_at[-1]) or bool(
            by_model is not None and by_model[side])
        if proven:
            # The shadow line of a neighbor stops here, so the paper does
            # too. A line further out is something else on the lid.
            found = []
        lines.append(found)
        real.append(proven or (dark and sharp[-1] and not any(runs_on[-1]) and not found))

    # Lines that make the box as large as a print.
    options = [(option, name) for missing, _, name in candidates
               for option in _line_sums(lines[0], lines[1], missing, tolerance)]
    moves = None
    if len(options) == 1:
        moves, size_name = options[0]
        # The side that stays must not look cut itself. A wide shadow
        # outside it may hide a pale rim of the picture, so it cannot be
        # sure either.
        if any(moves[k] == 0.0 and (weak[k] or all(runs_on[k]) or shadow_ends[k])
               for k in (0, 1)):
            moves = None
        # On a dark background nothing proves a paper edge. A box that has
        # another print size, with a line on the backing where the larger
        # print would end, may be either. It is not moved.
        if moves is not None and dark and _is_other_print_size(box.width, box.height, dpi) and all(
                real[k] or moves[k] > 0.0 and sharp[k] and not any(runs_on[k]) for k in (0, 1)):
            moves = None
    elif (not options and not lines[0] and not lines[1] and len(candidates) == 1
          and abs(box.width - box.height) > PRINT_MATCH_MM * dpi / MM_PER_INCH):
        # A box with two sides of one length (within PRINT_MATCH_MM) is
        # short of the print size in either direction just as well. With
        # no line to show where the paper ends, nothing says which, so
        # this rule is used only on a box that is not square.
        for k in (0, 1):
            stays = 1 - k
            if weak[stays] or any(runs_on[stays]) or not sharp[stays]:
                continue
            if not (all(runs_on[k]) or (weak[k] and not ends_at[k])):
                continue
            # The whole missing length goes to this side. So the other
            # side must be a paper edge along nearly all of its length,
            # and a side that was not measured must not show a paper edge
            # of its own in places.
            if _straight_share(pixels, frames[pair[stays]], label, label_img,
                               dpi) < CUT_STRAIGHT_SHARE:
                continue
            if weak[k] and not all(runs_on[k]) and _strong_edge_share(
                    pixels, frames[pair[k]], dpi) >= CUT_PARTIAL_SHARE:
                continue
            moves = (cut, 0.0) if k == 0 else (0.0, cut)
    if moves is None and not options and all(real) and (
            not dark or _is_other_print_size(box.width, box.height, dpi)):
        # Four real paper edges: a print of another size.
        return [], None
    if (moves is None and not options and not dark and not any(weak) and all(sharp)
            and not any(lines) and not any(any(on) for on in runs_on)
            and _is_whole_print(box.width, box.height, dpi, dark, learned)):
        # The box has the size of a whole print in both directions, such
        # as 4x5, and nothing on the scan says that it is a larger print:
        # no line where that print would end and no neighboring edge that
        # runs on. A band of a picture that ends within 1 mm of a print
        # size is rare, so the box is taken for the whole print.
        return [], None
    if moves is None and not dark and size_name not in _doubt_size_names(learned):
        # The size the box was compared with is one of the many other
        # sizes. They lie close together, and a print of no listed size
        # often has one of them in one direction. So the box gets a doubt
        # only when the scan shows something: a line outside one of the
        # two sides, a neighboring edge that runs on, or a side that is
        # no straight sharp edge. A box that has the size of a whole
        # listed print gets none.
        quiet = (not any(weak) and all(sharp) and not any(lines)
                 and not any(any(on) for on in runs_on))
        if quiet or _is_whole_print(box.width, box.height, dpi, dark, learned):
            return [], None
    if moves is None or not all(distance == 0.0 or _room_outside(
            frames[side], distance, label, label_img, scale)
            for side, distance in zip(pair, moves)):
        return [], DOUBT_CUT_SHORT.format(size=size_name, first=SIDE_NAMES[pair[0]],
                                          second=SIDE_NAMES[pair[1]])
    moved = [side for side, distance in zip(pair, moves) if distance > 0.0]
    # A box that has the size of a whole print already and is moved out to
    # a larger one: the box may now hold bare lid. With no line where the
    # larger print would end, nothing shows a paper edge there, and a line
    # that does show may be the white border of the next print, which the
    # labels do not cover.
    unsure = _is_whole_print(box.width, box.height, dpi, dark, learned)
    for side, distance in zip(pair, moves):
        if distance > 0.0:
            _move_side(box, side, distance)
    _settle_moved_sides(pixels, box, moved, label, label_img, dpi)
    names = " and ".join(SIDE_NAMES[side] for side in moved)
    box.warnings.append(WARN_EXTENDED.format(side=names, size=size_name))
    return moved, (DOUBT_EXTENDED_NO_EDGE.format(side=names, size=size_name) if unsure else None)


def _border_width(pixels: np.ndarray, frame, dpi: float) -> float:
    """Measure the white border along one side of a box, in pixels.

    Returns the distance from the side to the first straight line inside
    the box that runs parallel to it along most of the side, when the
    strip in between is plain. Returns 0.0 when the side shows no such
    border: the picture starts at the side itself.
    """
    middle, along, inward, length = frame
    step = max(1, int(round(dpi / 300.0)))
    px_per_mm = dpi / MM_PER_INCH
    first = max(2 * step, int(round(BORDER_MIN_MM * px_per_mm)))
    last = int(round(BORDER_MAX_MM * px_per_mm))
    use = int(length * BORDER_SIDE_SHARE)
    if use < 24 or last - first < 6 * step:
        return 0.0
    origin = middle - along * (use / 2.0)
    t0 = first - step
    grad, _ = _cross_gradient(pixels, origin, along, inward, use, t0, last + step, step)
    threshold = max(EDGE_MIN_GRADIENT, EDGE_NOISE_FACTOR * float(np.median(grad)))
    window = max(2, int(round(SHADOW_MAX_MM * px_per_mm)))
    sharp = _sharp_changes(grad, window, threshold).astype(np.uint8)
    half = int(math.ceil(LINE_INLIER_PX * max(1.0, dpi / 300.0)))
    near = cv2.dilate(sharp, np.ones((2 * half + 1, 1), np.uint8))
    is_line = near.mean(axis=1) >= PARALLEL_MIN_SIDE_FRACTION
    if not is_line.any():
        return 0.0
    first_row = int(np.argmax(is_line))
    # The line itself: the row with the most sharp changes close by.
    row = first_row + int(np.argmax(sharp[first_row:first_row + 2 * half + 1].sum(axis=1)))
    before = sharp[:max(row - half, 0)]
    if before.size and float(before.any(axis=0).mean()) > BORDER_PLAIN_SHARE:
        return 0.0
    # Its place to a part of a pixel: the middle of the change, weighted
    # by its strength, over the rows of the line.
    rows = np.arange(first_row, min(first_row + 2 * half + 1 + half, grad.shape[0]))
    weight = np.where(sharp[rows].any(axis=0)[None, :], grad[rows], 0.0).sum(axis=1)
    place = float((rows * weight).sum() / weight.sum()) if weight.sum() > 0 else float(row)
    # Row i of grad lies t0 + step + i + 0.5 pixels in from the side.
    return float(t0 + step + place + 0.5)


def _same_border(pixels: np.ndarray, frame, bordered, depth: float, dpi: float) -> bool:
    """Tell whether one side shows the white border measured on another side.

    _border_width finds no border where the picture inside the border is
    as pale as the paper, since it looks for the line where the picture
    starts. The strip just inside such a side is still blank paper. It has
    the color of the strip inside the side with a measured border (depth
    pixels wide), within LID_GROUP_LEVELS, and is as even as that strip.
    """
    step = max(1, int(round(dpi / 300.0)))
    first = max(2 * step, int(round(BORDER_MIN_MM * dpi / MM_PER_INCH)))
    end = int(math.floor(depth - 2 * step))
    if end - first < 1:
        return False
    level, change = _strip_look(pixels, frame, first, end)
    paper, paper_change = _strip_look(pixels, bordered, first, end)
    return (float(np.max(np.abs(level - paper))) <= LID_GROUP_LEVELS
            and change <= paper_change + LID_GROUP_LEVELS)


def _border_strip(pixels: np.ndarray, frame, depth: float, dpi: float) -> np.ndarray | None:
    """Colors of the strip just inside one side, one row for each place along it.

    The strip reaches from BORDER_MIN_MM inside the side to `depth` pixels,
    less the room for a blurred line at its end. Returns None when the
    strip is too thin.
    """
    middle, along, inward, length = frame
    px_per_mm = dpi / MM_PER_INCH
    step = max(1, int(round(dpi / 300.0)))
    first = max(2 * step, int(round(BORDER_MIN_MM * px_per_mm)))
    last = int(math.floor(depth - 2 * step))
    use = int(length * BORDER_SIDE_SHARE)
    if last - first < 1 or use < 24:
        return None
    origin = middle - along * (use / 2.0)
    strip = _sample_strip(pixels, origin, along, inward, use, first, last)
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    bin_len = max(4, use // EDGE_SAMPLES_PER_SIDE)
    bins = use // bin_len
    return strip[:, :bins * bin_len].reshape(
        strip.shape[0], bins, bin_len, -1).mean(axis=(0, 2))


def _recover_border_sides(pixels: np.ndarray, box: PhotoBox, label: int,
                          label_img: np.ndarray, dpi: float, measured: list[bool],
                          size_dpi: float | None = None, learned=(), whole: bool = False
                          ) -> tuple[list[int], str | None]:
    """Deal with a white border that was found on some sides only.

    The border width is measured on each side of the box. When the sides
    that show a border agree on its width and another side shows no
    border at all, with no shadow line of its own, that side is cut by
    the border width. The paper edge there has the lid color.

    When one side alone shows a border, the rule goes on only if a line
    shows outside another side where the border would end.

    Such a side is moved out, in place, when one of these holds.
    - A line shows outside the side where the border would end.
    - The three other sides agree on the width.
    - With the missing borders added, the box has the size of a whole
      print (size_dpi and learned are for this test).
    The box then gets a warning. In every other case the box is kept and
    a doubt is returned.

    whole: True when the box has the size of a whole print. Such a box is
        only changed when three sides agree on the border and the fourth
        shows none. Two opposite pale strips, such as a sky above and
        sand below, are no reason to doubt it.

    Returns (sides that were moved, text of the doubt or None).
    """
    px_per_mm = dpi / MM_PER_INCH
    match = BORDER_MATCH_MM * px_per_mm
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    widths = [_border_width(pixels, frame, dpi) if measured[side] else -1.0
              for side, frame in enumerate(frames)]
    have = sorted(width for width in widths if width > 0.0)
    if not have:
        return [], None
    # With two widths that differ, the lower median picks one of them.
    border = have[(len(have) - 1) // 2]
    agree = [side for side in range(4) if widths[side] > 0.0
             and abs(widths[side] - border) <= match]
    if len(agree) < len(have) or (whole and len(agree) < 3):
        # The sides disagree: lines in the picture, or a border that is
        # not the same all around.
        return [], None
    border = float(np.mean([widths[side] for side in agree]))
    strips = [_border_strip(pixels, frame, border, dpi) for frame in frames]
    if any(strips[side] is None for side in agree):
        return [], None
    paper_strips = np.concatenate([strips[side] for side in agree])
    paper = np.median(paper_strips, axis=0)
    spread = 1.4826 * float(np.median(np.abs(paper_strips - paper[None, :]).max(axis=1)))
    allowed = max(BORDER_PAPER_LEVELS, 3.0 * spread)
    # A white border is one sheet of light paper: each side has the color
    # of the others, give or take the noise of the paper along one side.
    # Plain parts of a picture, such as a sky above and grass at the sides
    # of a frame drawn in the picture, have different colors or are dark.
    side_colors = [np.median(strips[side], axis=0) for side in agree]
    noise = max(1.4826 * float(np.median(np.abs(strips[side] - color[None, :]).max(axis=1)))
                for side, color in zip(agree, side_colors))
    if float(paper.min()) < DARK_BACKGROUND_LEVEL or max(
            float(np.abs(a - b).max()) for a in side_colors for b in side_colors) > max(
            BORDER_PAPER_LEVELS, 3.0 * noise):
        return [], None
    # Sides that show no border: the picture starts at the side itself.
    # A side too short to read a strip on (see _border_strip) tells
    # nothing and is left alone.
    bare = [side for side in range(4) if widths[side] == 0.0
            and strips[side] is not None and float(
        (np.abs(strips[side] - paper[None, :]).max(axis=1) <= allowed).mean())
        < BORDER_BARE_SHARE]
    if not bare:
        return [], None
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    tolerance = CUT_LINE_TOLERANCE_MM * px_per_mm
    moves: dict[int, float] = {}
    unsure: list[int] = []
    blocked = False
    for side in bare:
        frame = frames[side]
        if _shadow_depth(pixels, frame, label, label_img, scale, dpi) > 0.0:
            # A paper edge: the print has no border on this side.
            continue
        if not (_room_outside(frame, border, label, label_img, scale) and _clear_of_prints(
                frame, border + FREE_CLEAR_MM * px_per_mm, label, label_img, scale)):
            blocked = True
            continue
        lines = [d for d in _lines_outside(pixels, frame, border + tolerance, label, label_img,
                                           scale, dpi) if abs(d - border) <= tolerance]
        if lines:
            # The line shows that the paper ends there. The width measured
            # on the other sides is the more exact of the two.
            moves[side] = border
        elif len(agree) >= 3:
            moves[side] = border
        else:
            unsure.append(side)
    if len(agree) == 1 and not moves:
        # One side alone shows a plain strip, and no line outside another
        # side says that a border ends there. The strip may be a part of
        # the picture, such as a pale sky above a straight horizon.
        return [], None
    if unsure and size_dpi is not None:
        grown_w = box.width + sum(moves.get(s, border) for s in (2, 3)
                                  if s in moves or s in unsure)
        grown_h = box.height + sum(moves.get(s, border) for s in (0, 1)
                                   if s in moves or s in unsure)
        if _is_whole_print(grown_w, grown_h, size_dpi, False, learned):
            for side in unsure:
                moves[side] = border
            unsure = []
    moved = sorted(moves)
    for side in moved:
        _move_side(box, side, moves[side])
    if moved:
        _settle_moved_sides(pixels, box, moved, label, label_img, dpi)
        box.warnings.append(WARN_EXTENDED_BORDER.format(
            side=" and ".join(SIDE_NAMES[side] for side in moved)))
    return moved, DOUBT_EDGE_PARTLY_FOUND_LIGHT if unsure or blocked else None


def _line_ends(pixels: np.ndarray, frame, distance: float, label: int,
               label_img: np.ndarray, scale, dpi: float
               ) -> tuple[float, list[bool | None]]:
    """Tell whether a line outside a side stops where the side stops.

    distance: how far the line lies outside the side, in pixels.

    The paper edge of a print is as long as the print is wide. A line that
    belongs to the lid, or to something else on it, usually runs on past
    the corners of the box. The lid is looked at on the same line beyond
    each end of the side. The same look is taken at stretches of the same
    length along the side itself, where the line must show.

    Returns (share of the stretches along the side that show the line,
    one value for each end of the side). The value is True when the line
    stops at that end, False when it runs on, None when the place cannot
    be looked at (another region or the scan border lies there).
    """
    px_per_mm = dpi / MM_PER_INCH
    middle, along, inward, length = frame
    window = max(5, int(round(CUT_CORNER_WINDOW_MM * px_per_mm)) | 1)
    gap = max(2, int(round(FREE_END_GAP_MM * px_per_mm)))
    reach = max(8, int(round(FREE_END_REACH_MM * px_per_mm)))
    tolerance = CUT_LINE_TOLERANCE_MM * px_per_mm
    t0 = int(round(distance)) - 2 * window

    def shows(origin, direction, t0: int) -> bool | None:
        """True when the line shows in the stretch that starts at origin."""
        t1 = t0 + 4 * window + 1
        other = _sample_strip(label_img, origin, direction, -inward, reach, t0, t1,
                              interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
        if other is None or bool(((other != 0) & (other != label)).any()):
            return None
        strip = _sample_strip(pixels, origin, direction, -inward, reach, t0, t1)
        strip = strip.astype(np.float32) * _level_scale(pixels)
        if strip.ndim == 2:
            strip = strip[:, :, None]
        return any(abs(place - (distance - t0)) <= tolerance
                   for place, _ in _curve_lines(strip.mean(axis=1), window))

    ends: list[bool | None] = []
    for end in (-1.0, 1.0):
        on = shows(middle + along * (end * (length / 2.0 + gap)), along * end, t0)
        ends.append(None if on is None else not on)
    use = length * (1.0 - 2.0 * CORNER_SKIP_FRACTION)
    count = int(np.clip(use // reach, 1, FREE_LINE_STRETCHES))
    # Along the side the rows start outside the side and its shadow.
    first = max(t0, max(2, int(round(CUT_NEAR_MM * px_per_mm))))
    seen = [shows(middle + along * (use * ((k + 0.5) / count - 0.5) - reach / 2.0), along,
                  first) for k in range(count)]
    seen = [on for on in seen if on is not None]
    share = sum(seen) / len(seen) if seen else 0.0
    return share, ends


def _clear_of_prints(frame, distance: float, label: int, label_img: np.ndarray, scale) -> bool:
    """True when no other region lies within `distance` pixels outside a side."""
    middle, along, inward, length = frame
    origin = middle - along * (length / 2.0)
    strip = _sample_strip(label_img, origin, along, -inward, int(round(length)), 0,
                          int(math.ceil(distance)), interp=cv2.INTER_NEAREST, scale=scale,
                          border_value=-1.0)
    return strip is not None and not bool(((strip > 0) & (strip != label)).any())


def _lines_far_outside(pixels: np.ndarray, box: PhotoBox, side: int, reach: float, label: int,
                       label_img: np.ndarray, dpi: float, coarse: list,
                       dropped: list | None = None) -> list[float]:
    """Find lines outside one side of a box, up to a long way out.

    Works like _lines_outside and returns the same, but a nearest line
    that is the outer end of a wide shadow (_shadow_start) is left out, or
    replaced by the paper edge where that shadow starts.
    Up to FREE_NEAR_MM the scan itself is searched. Beyond that a copy at
    FREE_FAR_DPI is searched, when the scan has a higher resolution.

    coarse: an empty list on the first call for a scan. It keeps the copy
        for the next calls.
    dropped: None, or a list that gets the distance of a line that was
        left out.
    """
    found = _lines_far_outside_all(pixels, box, side, reach, label, label_img, dpi, coarse)
    if found:
        full_h, full_w = pixels.shape[:2]
        scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
        frame = _side_frames(box.center, box.width, box.height, box.angle)[side]
        nearest = min(found)
        start = _shadow_start(pixels, frame, nearest, label, label_img, scale, dpi)
        if start is not None:
            found.remove(nearest)
            if start >= FREE_STEP_MIN_MM * dpi / MM_PER_INCH:
                # The side lies on a pale rim inside the paper. The paper
                # edge is where the shadow starts.
                found.append(start)
            elif dropped is not None:
                dropped.append(nearest)
    return found


def _lines_far_outside_all(pixels: np.ndarray, box: PhotoBox, side: int, reach: float,
                           label: int, label_img: np.ndarray, dpi: float, coarse: list
                           ) -> list[float]:
    """Find lines outside one side of a box, as _lines_far_outside, with shadow ends."""
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    near = FREE_NEAR_MM * dpi / MM_PER_INCH
    frame = _side_frames(box.center, box.width, box.height, box.angle)[side]
    factor = FREE_FAR_DPI / dpi
    if reach <= near or factor > 0.75:
        return _lines_outside(pixels, frame, reach, label, label_img, scale, dpi)
    # The near search looks a little past `near`, but a band that ends
    # there is cut off by the end of the search and seems to end too soon.
    # Such a line is left to the search on the copy.
    found = [d for d in _lines_outside(pixels, frame, near, label, label_img, scale, dpi)
             if d <= near]
    if not coarse:
        coarse.append(cv2.resize(pixels, None, fx=factor, fy=factor,
                                 interpolation=cv2.INTER_AREA))
    small = coarse[0]
    fx, fy = small.shape[1] / full_w, small.shape[0] / full_h
    small_frame = _side_frames((box.center[0] * fx, box.center[1] * fy), box.width * fx,
                               box.height * fy, box.angle)[side]
    small_scale = (label_img.shape[1] / small.shape[1], label_img.shape[0] / small.shape[0])
    tolerance = CUT_LINE_TOLERANCE_MM * dpi / MM_PER_INCH
    for distance in _lines_outside(small, small_frame, reach * fx, label, label_img,
                                   small_scale, dpi * fx):
        distance /= fx
        if distance > near - tolerance and all(abs(distance - d) > tolerance for d in found):
            found.append(distance)
    return found


def _shadow_start(pixels: np.ndarray, frame, distance: float, label: int,
                  label_img: np.ndarray, scale, dpi: float) -> float | None:
    """Tell whether a line outside a side is the outer end of a wide shadow.

    distance: how far the line lies outside the side, in pixels.

    A print that lies a little off the glass casts a soft shadow. The lid
    is darkest at the paper edge and gets lighter over a millimeter or
    more, up to the lid level. The line search can take that slow slope
    for a line. A real line, such as the paper edge of a pale band, has
    the band before it, which is about as light as the lid all the way.

    The rows from the side out to the line hold such a shadow when all of
    these hold, with the levels measured against the lid beyond the line.
    - Next to its start the shadow is darker than the lid by at least
      FREE_SHADOW_SIGMAS times the noise of the lid.
    - It is darkest there, and at the line it has lost at least
      FREE_SHADOW_FALL of that depth.
    - It still gets lighter right up to the line: the last quarter of the
      rows is lighter than the quarter before it, by more than the noise.
    - It gets lighter slowly. A step on the way, as at the paper edge of
      a strip of paper that is a little darker than the lid, is no shadow.

    The shadow starts at the side itself, or at a step further out when
    the side lies a little inside the paper, on a pale rim of the picture.
    The paper before such a step is lighter than the shadow behind it.

    Returns the distance of the start from the side, in pixels (0.0 when
    it starts at the side), or None when the line is no shadow end.
    """
    px_per_mm = dpi / MM_PER_INCH
    first, end, lid_first, lid_end = _shadow_rows(dpi)
    inside = max(2, int(round(SHADOW_MAX_MM * px_per_mm)))
    keep_off = max(1, int(round(NEIGHBOR_KEEP_OFF_MM * px_per_mm)))
    line = int(round(distance))
    curves = _outside_curves(pixels, frame, -inside, line + lid_end, label, label_img, scale,
                             keep_off, inside + line + lid_first + 3)
    if curves is None:
        return None
    # Row i lies i - inside + 0.5 pixels outside the side.
    lid_rows = curves[inside + line + lid_first:]
    lid = np.median(lid_rows, axis=0)
    # The rows are medians along the side, so their noise can be tiny. A
    # tenth of a level is the least that counts.
    noise = max(0.1, 1.4826 * float(np.median(np.abs(lid_rows - lid[None, :]))))
    # How much darker than the lid each row is. A shadow darkens every
    # channel, so the weakest channel counts, as in _shadow_depth.
    dark = (lid[None, :] - curves).min(axis=1)
    blur = max(1, int(round(SHADOW_FOOT_FROM_MM * px_per_mm)))
    # The rows next to the line are left out of the test that the shadow
    # still fades. A paper edge there is a step that blur spreads over a
    # few rows, and the line search places it to a pixel or two. Those
    # rows would look like a fade.
    margin = max(2, int(round(FREE_LINE_MARGIN_MM * px_per_mm)))
    width = max(2, int(round(FREE_STEP_WIDTH_MM * px_per_mm)))

    def fades(start: int) -> float | None:
        """Depth of a shadow that starts at row `start` and fades out at the line."""
        foot = float(dark[start + blur:start + end].mean())
        if foot < max(SHADOW_MIN_LEVELS, FREE_SHADOW_SIGMAS * noise):
            return None
        # No step on the way out. A paper edge drops by most of its height
        # within FREE_STEP_WIDTH_MM. A shadow spreads its fall over many
        # rows.
        body = dark[start + end:inside + line]
        if body.size > width and float((body[:-width] - body[width:]).max()) \
                > FREE_SHADOW_STEP * foot:
            return None
        shadow = dark[start + blur:inside + line]
        if shadow.size < 4 or (float(shadow[-max(1, shadow.size // 4):].mean())
                               > (1.0 - FREE_SHADOW_FALL) * foot
                               or float(shadow.max()) > 1.5 * foot):
            return None
        shadow = shadow[:shadow.size - margin]
        quarter = shadow.size // 4
        if quarter < 2:
            return None
        fall = float(shadow[-2 * quarter:-quarter].mean() - shadow[-quarter:].mean())
        if fall < FREE_SHADOW_SIGMAS * noise * math.sqrt(2.0 / quarter):
            return None
        return foot

    if fades(inside) is not None:
        return 0.0
    # A step further out. It lies between the side and the inner half of
    # the shadow.
    rows = np.arange(inside + blur, inside + line - margin - 2 * end)
    rows = rows[(rows - end >= 0) & (rows + end < len(dark))]
    if rows.size == 0:
        return None
    rise = np.array([dark[r + blur:r + end].mean() - dark[max(r - end, 0):r - blur + 1].mean()
                     for r in rows])
    step = int(rows[int(np.argmax(rise))])
    foot = fades(step)
    paper = float(dark[max(step - end, 0):step - blur + 1].mean())
    if foot is None or paper > 0.5 * foot:
        return None
    # The paper edge lies where the blurred step is half way down: the
    # first row from the paper side that is darker than half the foot.
    middle = 0.5 * (paper + foot)
    for row in range(max(step - end, 1), step + end):
        if dark[row] >= middle:
            # Row i covers the distances i - inside to i - inside + 1.
            share = (middle - dark[row - 1]) / max(dark[row] - dark[row - 1], 1e-6)
            return float(row - 1 - inside + 0.5 + float(np.clip(share, 0.0, 1.0)))
    return float(step - inside)


def _sides_inside_scan(box: PhotoBox, shape, dpi: float,
                       cleared: tuple[int, int, int, int] | None = None,
                       work_shape=None) -> list[bool]:
    """Tell for each side of a box whether it lies inside the scan.

    A side whose middle lies within SHADOW_MAX_MM of a scan edge, or past
    it, lies on that edge: the print runs off the scan there. cleared: the
    strips along the scan edges that were cleared as scanner bars (top,
    bottom, left, right), in pixels of the working copy of shape
    work_shape. They count as the edge of the scan: a print may run on
    under a bar. Returns one flag per side, in the order of SIDE_NAMES.
    """
    full_h, full_w = shape[:2]
    top = bottom = left = right = 0.0
    if cleared is not None and work_shape is not None:
        scale_y, scale_x = full_h / work_shape[0], full_w / work_shape[1]
        top, bottom = cleared[0] * scale_y, cleared[1] * scale_y
        left, right = cleared[2] * scale_x, cleared[3] * scale_x
    near = SHADOW_MAX_MM * dpi / MM_PER_INCH
    out = []
    for middle, _along, _inward, _length in _side_frames(box.center, box.width, box.height,
                                                         box.angle):
        x, y = float(middle[0]), float(middle[1])
        out.append(min(x - left, y - top, full_w - right - x, full_h - bottom - y) > near)
    return out


def _recover_to_lines(pixels: np.ndarray, box: PhotoBox, label: int, label_img: np.ndarray,
                      dpi: float, measured: list[bool], coarse: list | None = None
                      ) -> tuple[list[int], str | None]:
    """Deal with a side that may end inside lid-colored paper, for any print size.

    This rule needs no print size. It is used on a light background.

    A side with a shadow line is a paper edge and is left alone. For a
    side without one, the lid outside is searched for a line parallel to
    the side: the paper edge of a pale part of the picture, or of a white
    border. The search reaches as far as the print could go on, which is
    the length that the box kept in that direction (CUT_MAX_SHARE).

    The nearest line is the paper edge of this print when the scan shows
    that it belongs to the print: a neighboring paper edge runs on past
    the corner toward it, or the line stops at both ends of the side. The
    side is then moved out to the line, in place, and the box gets a
    warning. A line that runs on past both corners belongs to something
    else and is left alone. In every other case the box is kept and a
    doubt is returned.

    measured: one flag per side, False for a side that was not measured
        as a straight edge.
    coarse: see _lines_far_outside.

    Returns (sides that were moved, text of the doubt or None).
    """
    px_per_mm = dpi / MM_PER_INCH
    full_h, full_w = pixels.shape[:2]
    scale = (label_img.shape[1] / full_w, label_img.shape[0] / full_h)
    moved: list[int] = []
    stepped: list[int] = []
    doubt = None
    if coarse is None:
        coarse = []
    for side in range(4):
        if not measured[side]:
            continue
        frames = _side_frames(box.center, box.width, box.height, box.angle)
        frame = frames[side]
        if _shadow_depth(pixels, frame, label, label_img, scale, dpi) > 0.0:
            continue
        kept = box.height if side < 2 else box.width
        reach = kept * CUT_MAX_SHARE / (1.0 - CUT_MAX_SHARE)
        lines = [d for d in _lines_far_outside_all(pixels, box, side, reach, label, label_img,
                                                   dpi, coarse)
                 if d > CUT_MIN_MM * px_per_mm]
        if not lines:
            continue
        distance = min(lines)
        if not _clear_of_prints(frame, distance + FREE_CLEAR_MM * px_per_mm, label, label_img,
                                scale):
            continue
        start = _shadow_start(pixels, frame, distance, label, label_img, scale, dpi)
        if start is not None:
            # The line is the outer end of a wide shadow, which starts at
            # the paper edge. When it starts further out, the side lies on
            # a pale rim of the picture inside the paper edge.
            if start >= FREE_STEP_MIN_MM * px_per_mm and _room_outside(
                    frame, start, label, label_img, scale):
                _move_side(box, side, start)
                moved.append(side)
                stepped.append(side)
            continue
        share, ends = _line_ends(pixels, frame, distance, label, label_img, scale, dpi)
        is_line = share >= FREE_LINE_SHARE
        if is_line and ends == [False, False]:
            continue
        neighbors = (2, 3) if side < 2 else (0, 1)
        runs_on = [_corner_evidence(
            pixels, frames, side, n, distance,
            _shadow_depth(pixels, frames[n], label, label_img, scale, dpi), label, label_img,
            scale, dpi)[0] for n in neighbors]
        confirmed = any(on is True for on in runs_on) or (
            is_line and any(end is True for end in ends)
            and not any(end is False for end in ends))
        if confirmed and _room_outside(frame, distance, label, label_img, scale):
            _move_side(box, side, distance)
            moved.append(side)
        elif is_line:
            doubt = DOUBT_FAINT_BORDER
    if moved:
        # A side put on the step of a shadow is not measured again: the
        # edge search would find the pale rim inside it once more.
        _settle_moved_sides(pixels, box, [side for side in moved if side not in stepped],
                            label, label_img, dpi)
        box.warnings.append(WARN_EXTENDED_LINE.format(
            side=" and ".join(SIDE_NAMES[side] for side in moved)))
    return moved, doubt


# ---------------------------------------------------------------------------
# Checks, numbering, and the public function
# ---------------------------------------------------------------------------


def _print_size_gaps(width: float, height: float, dpi: float,
                     sizes=PRINT_SIZES_INCHES) -> tuple[float, float] | None:
    """Compare a box with the print size it is close to, either way up.

    sizes: the print sizes to compare with, short side first, in inches.

    Returns (width minus print width, height minus print height) in inches,
    or None when the box is not within the tolerance of one of the sizes
    (4x6 or 5x7 when no sizes are given).
    """
    short, long = sorted((width / dpi, height / dpi))
    for print_short, print_long in sizes:
        if (abs(short - print_short) <= SIZE_TOLERANCE * print_short
                and abs(long - print_long) <= SIZE_TOLERANCE * print_long):
            if width >= height:
                return (long - print_long, short - print_short)
            return (short - print_short, long - print_long)
    return None


def _size_is_known(width: float, height: float, dpi: float) -> bool:
    """True when the size is within the tolerance of 4x6 or 5x7, either way up."""
    return _print_size_gaps(width, height, dpi) is not None


def _exceeds_print_aspect(box: PhotoBox, pixel_height: float = 1.0) -> bool:
    """pixel_height is measured in units of one horizontal pixel."""
    width, height = ((box.width, box.height) if pixel_height == 1.0
                     else box.side_lengths(1.0, pixel_height))
    return max(width, height) >= MAX_PRINT_ASPECT * min(width, height)


def _aspect_rules_out_one(whole: PhotoBox, parts: list[PhotoBox], pixel_height: float,
                          nominal_dpi: float) -> bool:
    """Can the shape of two prints settle an already measured, ambiguous strip?"""
    if (len(parts) != 2 or whole.touches_border or not _exceeds_print_aspect(whole, pixel_height)
            or any(p.touches_border or _exceeds_print_aspect(p, pixel_height) for p in parts)):
        return False
    # A wider strip can hide paper that the facing crops missed. Keep it
    # doubtful if either end exceeds the allowance for a paper edge and its shadow.
    outward, _, ends = _facing_ends(*parts)
    tolerance = SHADOW_MAX_MM * nominal_dpi / MM_PER_INCH
    return all(0 <= float((other - own) @ outward) <= tolerance for own, other, _ in ends)


def _ratio_is_off(width: float, height: float, dpi: float) -> bool:
    """True when a box of a known print size has the wrong side ratio."""
    gaps = _print_size_gaps(width, height, dpi)
    if gaps is None:
        return False
    short, long = sorted((width / dpi, height / dpi))
    print_short, print_long = sorted((width / dpi - gaps[0], height / dpi - gaps[1]))
    return abs((long / short) / (print_long / print_short) - 1.0) > RATIO_TOLERANCE


def _is_too_big(width: float, height: float, dpi: float) -> bool:
    """True when the region is far bigger than the largest known print."""
    short, long = sorted((width / dpi, height / dpi))
    big_short, big_long = max(PRINT_SIZES_INCHES)
    return short > TOO_BIG_RATIO * big_short or long > TOO_BIG_RATIO * big_long


def _is_joined_size(width: float, height: float, dpi: float | None) -> bool:
    """True when a box has the size of two equal known prints side by side.

    Without a resolution there are no inches, and the ratio of the sides is
    compared instead.
    """
    short, long = sorted((width, height))
    for print_short, print_long in PRINT_SIZES_INCHES:
        joined_sizes = (sorted((print_short, 2.0 * print_long)),
                        sorted((print_long, 2.0 * print_short)))
        for joined_short, joined_long in joined_sizes:
            if dpi is None:
                ratio = (long / short) / (joined_long / joined_short)
                if abs(ratio - 1.0) <= JOINED_SIZE_TOLERANCE:
                    return True
            elif (abs(short / dpi - joined_short) <= JOINED_SIZE_TOLERANCE * joined_short
                    and abs(long / dpi - joined_long) <= JOINED_SIZE_TOLERANCE * joined_long):
                return True
    return False


def _seam_inside(pixels: np.ndarray, box: PhotoBox, dpi: float,
                 lid_level: float | None = None, dark: bool = False) -> bool:
    """True when a thin straight line crosses a box from one side to the other.

    Two prints that lie against each other leave such a line: the narrow
    gap between them, or the shadow in it. A step in brightness, such as a
    horizon, is not a seam. The line is looked for in both directions, at
    least JOINED_PART_MIN_INCHES away from the sides, because each of the
    two prints is at least that wide. This also keeps the inner edge of a
    white border out of the check.

    The box is cut into stretches. For each stretch the brightness is
    averaged, and what stands out from a smoothed copy is kept. A seam
    stands out in nearly all stretches at the same depth. A thin line in
    the picture, such as a wire or a window bar, rarely does.

    lid_level: brightness of the background (0..255), or None when it is
        not known. The gap between two prints shows the background or its
        shadow. So a stretch does not count where the line is lighter than
        a light lid, or lighter than both a dark background and the
        picture around it. Such a line is part of a picture.
    """
    px_per_mm = dpi / MM_PER_INCH
    margin = int(round(JOINED_PART_MIN_INCHES * dpi))
    window = max(5, int(round(SEAM_WINDOW_MM * px_per_mm)) | 1)
    half = window // 2
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    for index, depth in ((0, box.height), (2, box.width)):
        middle, along, inward, length = frames[index]
        seg_len = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION)) // FAINT_LINE_SEGMENTS
        t0, t1 = margin, int(depth) - margin
        if seg_len < 8 or t1 - t0 < 2 * window:
            continue
        use = seg_len * FAINT_LINE_SEGMENTS
        origin = middle - along * (use / 2.0)
        strip = _sample_strip(pixels, origin, along, inward, use, t0, t1)
        rows = strip.shape[0]
        means = strip.reshape(rows, FAINT_LINE_SEGMENTS, seg_len, -1).mean(
            axis=2, dtype=np.float32) * _level_scale(pixels)
        padded = np.pad(means, ((half, half), (0, 0), (0, 0)), mode="reflect")
        smooth = np.median(np.lib.stride_tricks.sliding_window_view(padded, window, axis=0),
                           axis=-1)
        off = np.abs(means - smooth).max(axis=2)
        if lid_level is not None:
            line, around = means.mean(axis=2), smooth.mean(axis=2)
            too_light = line > lid_level + SEAM_LID_MARGIN_LEVELS
            if dark:
                too_light &= line > around + SEAM_LID_MARGIN_LEVELS
            # The rows next to such a line hold a part of it.
            too_light = cv2.dilate(too_light.astype(np.uint8), np.ones((window, 1), np.uint8)) > 0
            off = np.where(too_light, 0.0, off)
        # Strongest channel, then the weakest of the stretches that count.
        ranked = np.sort(off, axis=1)
        stands_out = ranked[:, FAINT_LINE_SEGMENTS - SEAM_MIN_STRETCHES]
        usual = float(np.median(stands_out))
        if float(stands_out.max()) >= max(SEAM_MIN_LEVELS, SEAM_FACTOR * usual):
            return True
    return False


def _fills_the_scan(box: PhotoBox, full_w: int, full_h: int, nominal_dpi: float) -> bool:
    """True when a box lies close to all four borders of the scan.

    Dark bars along all four scan edges can be taken for the background.
    The whole lid, with every print on it, is then one region with four
    straight sides. It lies as close to each scan border as the bars are
    deep. A large print on the glass leaves more room on at least one
    side.
    """
    corners = box.corners()
    room = (corners[:, 0].min(), corners[:, 1].min(),
            full_w - corners[:, 0].max(), full_h - corners[:, 1].max())
    return max(room) <= BIG_PRINT_FRAME_MM * nominal_dpi / MM_PER_INCH


def _is_single_big_print(pixels: np.ndarray, box: PhotoBox, dpi: float | None,
                         nominal_dpi: float, lid_level: float | None = None,
                         dark: bool = False) -> bool:
    """True when a region too big for 5x7 is one large print, not two prints.

    The caller has checked that the region fills its rectangle and that
    all four sides were measured as straight paper edges.
    """
    full_h, full_w = pixels.shape[:2]
    return (not _is_joined_size(box.width, box.height, dpi)
            and not _fills_the_scan(box, full_w, full_h, nominal_dpi)
            and not _seam_inside(pixels, box, nominal_dpi, lid_level, dark))


# ---------------------------------------------------------------------------
# Gaps between prints that lie close together
# ---------------------------------------------------------------------------


class _Split:
    """What cutting the regions along the gaps gave.

    mask: the regions of the working copy, with the gaps taken out.
    middle: the middle of each gap where it shows lid.
    crossing: the places where a cut runs over something that is not lid.
    unproven: the places where a cut runs on past the end of a gap line
        as it was found, over something that does not have the lid color.
    absorbed: outlines, in full-resolution pixels, of the pieces too small
        to be a print that went to a larger piece across a gap line, from
        LEFT_OUT_MIN_SQ_MM up (see _Gaps.split).
    """

    def __init__(self, mask: np.ndarray, middle: np.ndarray, crossing: np.ndarray,
                 unproven: np.ndarray | None = None, absorbed: list | None = None):
        self.mask = mask
        self.middle = middle
        self.crossing = crossing
        self.unproven = np.zeros_like(crossing) if unproven is None else unproven
        self.absorbed = [] if absorbed is None else absorbed

    def unproven_between(self, start, end, full_shape) -> bool:
        """True when an unproven stretch of a cut lies on the line from start to end."""
        h, w = self.unproven.shape
        scale = np.array([w / full_shape[1], h / full_shape[0]])
        a, b = (np.round(np.asarray(point) * scale - 0.5).astype(int) for point in (start, end))
        line = np.zeros((h, w), np.uint8)
        cv2.line(line, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, 5)
        return bool((self.unproven & (line > 0)).any())

    def crosses_near(self, box: PhotoBox, full_shape, reach: float) -> bool:
        """True when a cut runs over picture within reach (pixels) of this photo."""
        h, w = self.crossing.shape
        full_h, full_w = full_shape[:2]
        near = PhotoBox(center=box.center, width=box.width + 2 * reach,
                        height=box.height + 2 * reach, angle=box.angle)
        outline = np.round(near.corners() * (w / full_w, h / full_h) - 0.5).astype(np.int32)
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [outline], 1)
        return bool((self.crossing & (inside > 0)).any())


@dataclass
class _GapWedge:
    """Both measured paper edges, from the wide end towards the contact."""
    mouth: np.ndarray  # two points, one on each edge, in scan coordinates
    tip: np.ndarray
    reach: float  # maximum continuation past tip, in scan pixels
    tolerance: float

    def matching_pair(self, photos: list[PhotoBox]) -> list[int]:
        """Indices of two prints whose facing sides agree with the measured edges."""
        edges = self.tip - self.mouth
        directions = edges / np.linalg.norm(edges, axis=1)[:, None]
        # Two halves of one rectangle have parallel outer sides. Require
        # the two recovered tilts to resolve the measured convergence.
        turn = np.linalg.norm(directions[0] - directions[1])
        matched = []
        for i in (0, 1):
            mid = (self.mouth[i] + self.tip[i]) / 2
            owners = []
            for index, box in enumerate(photos):
                for center, along, inward, length in _side_frames(
                        box.center, box.width, box.height, box.angle):
                    if inward @ (self.mouth[i] - self.mouth[1 - i]) <= 0:
                        continue
                    if (abs(inward @ directions[i]) < turn / 3
                            and abs(inward @ (mid - center)) <= self.tolerance
                            and abs(along @ (mid - center)) <= length / 2):
                        owners.append(index)
                        break
            if len(owners) != 1:
                return []
            matched.extend(owners)
        return matched if matched[0] != matched[1] else []


def _measure_wedge(lid: np.ndarray, start: np.ndarray, end: np.ndarray,
                   per_mm: float, scale: np.ndarray,
                   min_mm: float = GAP_MIN_LENGTH_INCHES * MM_PER_INCH) -> _GapWedge | None:
    """Fit both edges of a single strip of exposed lid that tapers to contact.

    min_mm: the shortest strip that is measured, in millimeters.
    """
    distance = float(np.linalg.norm(end - start))
    length = int(distance)
    if length < min_mm * per_mm:
        return None
    along = (end - start) / distance
    normal = np.array([-along[1], along[0]])
    reach = math.ceil(GAP_MAX_MM * per_mm)
    # Open lid, multiple streaks and samples off the scan cannot bound a gap.
    strip = _sample_strip(lid, start, along, normal, length, -reach, reach + 1,
                          cv2.INTER_NEAREST, border_value=1)
    left = strip.argmax(axis=0)
    right = 2 * reach - strip[::-1].argmax(axis=0)
    bounded = ((left > 0) & (right < 2 * reach) & (strip.sum(axis=0) == right - left + 1)
               & (right - left < GAP_MAX_MM * per_mm)
               & (left <= reach + GAP_OFFSET_PX) & (right >= reach - GAP_OFFSET_PX))
    at = np.flatnonzero(bounded)
    if len(at) < GAP_EVEN_SHARE * length:
        return None
    tol = max(1.0, GAP_EVEN_WIDTH_MM * per_mm)
    fitted = []
    uncertain = 0.0
    for side in (left, right + 1):
        fit = _fit_line(at + 0.5, side[at] - reach, tol)
        if fit is None or fit[2].sum() < GAP_EVEN_SHARE * length:
            return None
        intercept, slope, used = fit
        fitted.append([intercept, intercept + slope * length])
        # How far the fitted edge may lie off at each end of the strip:
        # the variance of a straight-line fit at a point, from the scatter
        # of the edge pixels around the line.
        s = at[used] + 0.5
        scatter = float(np.var(side[at][used] - reach - intercept - slope * s))
        spread_s = float(((s - s.mean()) ** 2).sum())
        uncertain += sum(scatter * (1.0 / len(s) + (end - s.mean()) ** 2 / max(spread_s, 1e-6))
                         for end in (0.0, length))
    offsets = np.array(fitted)
    widths = offsets[1] - offsets[0]
    narrow, wide = int(np.argmin(widths)), int(np.argmax(widths))
    taper = widths[wide] - widths[narrow]
    # A parallel strip has no preferred direction for extending a cut. The
    # taper must stand out from how far the fit of the four ends of the
    # two edges may lie off (three standard errors), and from the rounding
    # of both edges at each end to whole pixels of the mask.
    if (taper <= max(WEDGE_MIN_TAPER_PX, 3.0 * math.sqrt(uncertain))
            or not -2 * tol <= widths[narrow] <= GAP_MAX_OVERLAP_MM * per_mm):
        return None
    # The papers may overlap by up to GAP_MAX_OVERLAP_MM past the tip, and
    # the edges converge by taper over length: the line may go on for as
    # long as that takes. Allow one fit tolerance on its width where it
    # disappears in shadow. It ends where it leaves its region (_Gaps.draw).
    extra = min(float(sum(lid.shape)),
                length * (widths[narrow] + GAP_MAX_OVERLAP_MM * per_mm + tol) / taper)
    ends = np.array([start, start + length * along])
    points = (ends[None, :, :] + offsets[:, :, None] * normal) * scale
    scan_scale = np.linalg.norm(along * scale)
    return _GapWedge(points[:, wide], points[:, narrow], extra * scan_scale,
                     per_mm * scan_scale)


class _Gaps:
    """Straight gaps between prints, found at GAP_DPI.

    segments: (start, end, True when at least half of the line is lid,
        True when it is an even strip of lid, see _gap_is_even) of each
        gap line, with the points in full-resolution coordinates.
    anchored: seams fitted between opposing corner openings, in
        full-resolution coordinates (see _anchored_seam).
    extensions: fitted wedges (see _measure_wedge) by segment number, to
        try inside boxes that still enclose a gap.
    sure: None, or a mask of the working copy: the regions that the first
        look found without a doubt that they are several photos. Such a
        region is only cut along even strips of lid.
    lid: color of the lid in the gaps, one value per channel (0..255), or
        None when no gap shows lid.
    spread: how far the lid pixels in the gaps lie from that color.
    thin: mask at GAP_DPI of the lid pixels that lie in narrow strips.
    broad: the remaining lid-colored pixels, including the open lid.
    per_mm: pixels per millimeter of that mask.
    other_lid: True when the lid color is not the background color that the
        band along the scan edges gave. The band is then a picture.
    slope: None, or how far the lid level at each place of the GAP_DPI
        copy lies from lid, when the lid in the gaps gets darker toward
        one side (see _find_gaps).
    bare: None, or a mask at GAP_DPI of a strip of bare lid along a scan
        edge (_edge_lid_strips), when other_lid is True and such a strip
        shows the lid of the gaps.
    shade: None, or (color, spread) of the gap lines when the lid color
        comes from the strip (bare) because no gap shows lid clear of the
        shadows of its paper edges: the gaps show the lid in shade.
    """

    def __init__(self, segments, lid, spread: float, thin: np.ndarray, per_mm: float,
                 other_lid: bool, broad: np.ndarray):
        self.other_lid = other_lid
        self.recover = False
        self.sure = None
        self.anchored: list[tuple[np.ndarray, np.ndarray]] = []
        self.slope: np.ndarray | None = None
        self.bare: np.ndarray | None = None
        self.shade: tuple[np.ndarray, float] | None = None
        self.extensions: dict[int, _GapWedge] = {}
        self.continued: set[int] = set()
        self.unsure_partners: dict[int, set[int]] = {}
        self.segments = segments
        self.lid = lid
        self.spread = spread
        self.thin = thin
        self.broad = broad
        self.per_mm = per_mm

    def enclosed_lid(self, region: np.ndarray, full_shape) -> tuple[np.ndarray, np.ndarray]:
        """Reopen filled-in lid where gaps from different directions end.

        Outside lid is already absent from the region. A pale patch inside
        a print stays filled unless separators approach it from at least
        three sides. Return the patches and their full-resolution centers.
        """
        if len(self.segments) < 3:
            return np.zeros_like(region), np.empty((0, 2))
        h, w = region.shape
        scale = np.array([w / full_shape[1], h / full_shape[0]])
        broad = cv2.resize(self.broad.astype(np.uint8), (w, h),
                           interpolation=cv2.INTER_NEAREST)
        reach = max(1, int(round(GAP_MAX_MM * self.per_mm * w / self.thin.shape[1] / 2)))
        core = cv2.erode(broad, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
        count, labels, _, centers = cv2.connectedComponentsWithStats(broad, connectivity=8)
        keep = np.zeros(count, bool)
        keep[np.unique(labels[core > 0])] = True
        keep[0] = False
        keep[np.unique(labels[~region])] = False
        keep[labels[[0, -1], :]] = False
        keep[labels[:, [0, -1]]] = False
        approaches = np.zeros((count, 4), bool)
        for start, end, _, _ in self.segments:
            delta = end - start
            axis = int(abs(delta[1]) > abs(delta[0]))
            at_ends = []
            for point in (start, end):
                x, y = np.round(point * scale - 0.5).astype(int)
                near = labels[max(0, y - reach):y + reach + 1, max(0, x - reach):x + reach + 1]
                at_ends.append(np.unique(near))
            # A segment along the edge of the patch touches it at both
            # ends. Only a segment arriving from outside is a separator.
            for i, toward in enumerate((-delta[axis], delta[axis])):
                incoming = np.setdiff1d(at_ends[i], at_ends[1 - i], assume_unique=True)
                approaches[incoming, 2 * axis + int(toward > 0)] = True
        keep &= approaches.sum(axis=1) >= 3
        return keep[labels], (centers[keep] + 0.5) / scale

    def lid_at(self, shape: tuple[int, int]) -> np.ndarray:
        """The narrow lid strips at another (h, w) size: pixels that are mostly lid."""
        h, w = shape
        return cv2.resize(self.thin.astype(np.float32), (w, h),
                          interpolation=cv2.INTER_AREA) > 0.5

    def draw(self, shape: tuple[int, int], full_shape, region: np.ndarray | None = None,
             only_even: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Draw the gap lines on an image of the given (h, w) shape.

        Returns (the lines, the band GAP_MAX_MM wide along each line).

        only_even: draw only the lines that are even strips of lid.

        region: the regions of the image, when the lines are to cut them.
        Prints that lie close together often touch at a corner, and the gap
        closes there. So a line is then drawn on past each end, as far as
        GAP_REACH_MM, when it meets the outline of its region or another
        gap line on the way. A line that meets neither stays as it was
        found: it is not drawn on into a picture.

        A pale part of a picture next to a gap, such as a sky, has the
        color of the lid, and the lid in the gap is then not a narrow
        strip there. So a line is drawn on further than GAP_REACH_MM, as
        long as it runs over pixels of the lid color, until it meets the
        outline of its region.

        A line with a measured wedge (extensions) runs from the middle of
        its wide end to the middle of its narrow end, and may reach further
        at its narrow end, up to the estimated overlap of the two papers.
        """
        h, w = shape
        full_h, full_w = full_shape[:2]
        scale = np.array([w / full_w, h / full_h])
        per_mm = self.per_mm * w / self.thin.shape[1]
        reach = int(round(GAP_REACH_MM * per_mm))
        pale = None
        if region is not None:
            pale = cv2.resize((self.broad | self.thin).astype(np.float32), (w, h),
                              interpolation=cv2.INTER_AREA) > 0.5
        ends = []
        for index, (start, end, _, even) in enumerate(self.segments):
            wedge = self.extensions.get(index) if region is not None else None
            if wedge is not None:
                start, end = wedge.mouth.mean(axis=0), wedge.tip.mean(axis=0)
            if even or wedge is not None or not only_even:
                extra = reach if wedge is None else max(reach, round(wedge.reach * scale[0]))
                ends.append((start * scale - 0.5, end * scale - 0.5, extra,
                             index in self.continued))
        # Each line with its own number, to tell the lines apart.
        numbered = np.zeros((h, w), np.int32)
        for number, (a, b, _, _) in enumerate(ends, start=1):
            cv2.line(numbered, (int(round(a[0])), int(round(a[1]))),
                     (int(round(b[0])), int(round(b[1]))), number, 3, cv2.LINE_8)
        lines = (numbered > 0).astype(np.uint8)
        band = np.zeros((h, w), np.uint8)
        half = GAP_MAX_MM * per_mm / 2.0
        for number, (a, b, tip_reach, attached) in enumerate(ends, start=1):
            d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
            if region is not None:
                grown = []
                side = np.array([-d[1], d[0]])
                drift = GAP_FOLLOW_DRIFT_MM * per_mm
                moves = [0.0] + [sign * move for move in range(
                    1, int(math.ceil(SHADOW_MAX_MM * per_mm)) + 1) for sign in (-1.0, 1.0)]
                for point, step, limit in ((a, -d, reach), (b, d, tip_reach)):
                    if attached and point is a:
                        # A line carried on from the end of a gap line
                        # starts on that line: it is not drawn on there.
                        grown.append(point)
                        continue
                    met = None
                    for far in range(3, limit + 1):
                        x, y = np.round(point + far * step).astype(int)
                        if not (0 <= x < w and 0 <= y < h) or not region[y, x]:
                            met = point + far * step
                            break
                        if numbered[y, x] not in (0, number):
                            met = point + (far + 2) * step
                            break
                    if pale is not None and (met is None or (
                            0 <= int(round(met[0])) < w and 0 <= int(round(met[1])) < h
                            and region[int(round(met[1])), int(round(met[0]))])):
                        # Further on over pixels of the lid color, moving
                        # sideways a little where the straight line leaves
                        # them: the line was fitted to a short stretch, and
                        # a seam lies in the shadow next to the lid color.
                        off = 0.0
                        for far in range(3, h + w):
                            # The places beside are only needed until one
                            # is lid, so each is computed when it is tried.
                            spot = point + far * step + (off + moves[0]) * side
                            x, y = np.round(spot).astype(int)
                            if not (0 <= x < w and 0 <= y < h) or not region[y, x]:
                                met = spot
                                break
                            for move in moves:
                                spot = point + far * step + (off + move) * side
                                x, y = np.round(spot).astype(int)
                                if (0 <= x < w and 0 <= y < h and (pale[y, x] or far <= limit)
                                        and abs(off + move) <= drift):
                                    off += move
                                    break
                            else:
                                break
                    grown.append(point if met is None else met)
                a, b = grown
                cv2.line(lines, (int(round(a[0])), int(round(a[1]))),
                         (int(round(b[0])), int(round(b[1]))), 1, 3, cv2.LINE_8)
            across = np.array([-d[1], d[0]]) * half
            cv2.fillPoly(band, [np.round([a - across, b - across, b + across,
                                          a + across]).astype(np.int32)], 1)
        return lines > 0, band > 0

    def lid_near_lines(self, shape: tuple[int, int], full_shape) -> np.ndarray:
        """The narrow lid strips within half of GAP_MAX_MM of a gap line."""
        return self.draw(shape, full_shape)[1] & self.lid_at(shape)

    def split(self, mask: np.ndarray, full_shape, min_side: float,
              enclosed: np.ndarray | None = None) -> _Split | None:
        """Cut the regions of a working-copy mask along the gap lines.

        min_side: the smallest side of a print, in pixels of the mask.

        The gap lines and the lid next to them are taken out of the regions
        for a moment. What is left falls into pieces. Only pieces big enough
        to be a print count. Every other pixel of a region goes to the
        nearest such piece (a smaller piece as a whole), and the regions
        are cut where two pieces meet.
        So a line that does not part two prints changes nothing: a line
        inside a picture, a line along the outer edge of a print, or the
        end of a line that runs on into the next print. Cuts that form a
        closed shape inside a region, without reaching its outline, are
        dropped too: that is something in a picture, such as a window frame.

        Returns None when no region is cut.
        """
        h, w = mask.shape
        region = mask > 0
        if enclosed is None:
            enclosed, _ = self.enclosed_lid(region, full_shape)
        region &= ~enclosed
        lines, band = self.draw((h, w), full_shape, region)
        if self.sure is not None and self.sure.any():
            # A region that looked like one photo is only cut along even
            # strips of lid.
            sure_lines, sure_band = self.draw((h, w), full_shape, region, only_even=True)
            lines = np.where(self.sure, sure_lines, lines)
            band = np.where(self.sure, sure_band, band)
        lid = self.lid_at((h, w))
        per_mm = self.per_mm * w / self.thin.shape[1]
        k = 2 * int(math.ceil(GAP_MAX_MM * per_mm / 2.0)) + 1
        wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        zone = lines | (band & lid)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (region & ~zone).astype(np.uint8), connectivity=4)
        side = GAP_PIECE_SHARE * min_side
        big = [i for i in range(1, count)
               if stats[i, cv2.CC_STAT_WIDTH] >= side and stats[i, cv2.CC_STAT_HEIGHT] >= side
               and stats[i, cv2.CC_STAT_AREA] >= 0.5 * side * side]
        if len(big) < 2:
            return None
        seeds = np.where(np.isin(labels, big), labels, 0)
        least_area = LEFT_OUT_MIN_SQ_MM * per_mm * per_mm
        to_full = np.array([full_shape[1] / w, full_shape[0] / h])
        absorbed: list[np.ndarray] = []
        # Each pixel of a region gets the label of the nearest big piece of
        # the same region. A region with one big piece is left as it is.
        nearest = np.zeros((h, w), np.int32)
        count, region_labels, region_stats, _ = cv2.connectedComponentsWithStats(
            region.astype(np.uint8), connectivity=8)
        for index in range(1, count):
            x, y, bw, bh = region_stats[index, :4]
            box = (slice(y, y + bh), slice(x, x + bw))
            mine = region_labels[box] == index
            own = np.where(mine, seeds[box], 0)
            if len(np.unique(own)) < 3:
                continue
            _, to = cv2.distanceTransformWithLabels((own == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
            lut = np.zeros(int(to.max()) + 1, np.int32)
            lut[to[own > 0]] = own[own > 0]
            near = np.where(mine, lut[to], 0)
            # A small piece goes to one big piece as a whole, the one that
            # most of it is nearest to. So a cut can only run where the gap
            # lines are, not through a picture.
            small = np.where(mine & (seeds[box] == 0), labels[box], 0)
            for piece in np.unique(small)[1:]:
                at = small == piece
                near[at] = np.bincount(near[at]).argmax()
                if int(at.sum()) >= least_area:
                    # The piece lies beyond a gap line. It may be the end
                    # of a print past a stripe in its picture, or a print
                    # whose pale part looks like the lid: kept for
                    # _left_out_doubts.
                    points = cv2.findContours(at.astype(np.uint8), cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_SIMPLE)[0]
                    points = max(points, key=len).reshape(-1, 2).astype(np.float64)
                    absorbed.append((points + (x + 0.5, y + 0.5)) * to_full)
            nearest[box] = np.where(mine, near, nearest[box])
        # A cut lies where two neighbouring pixels of a region have different
        # pieces. Both pixels are marked, so the cut is two pixels wide.
        cut = np.zeros((h, w), bool)
        for axis in (0, 1):
            a = [slice(None), slice(None)]
            b = [slice(None), slice(None)]
            a[axis], b[axis] = slice(0, -1), slice(1, None)
            a, b = tuple(a), tuple(b)
            differ = ((nearest[a] != nearest[b]) & (nearest[a] > 0) & (nearest[b] > 0)
                      & region[a] & region[b])
            cut[a] |= differ
            cut[b] |= differ
        if not cut.any():
            return None
        # Drop the cuts that do not reach the outline of their region.
        outside = np.pad(~region, 1, constant_values=True).astype(np.uint8)
        outside = cv2.dilate(outside, np.ones((5, 5), np.uint8))[1:-1, 1:-1] > 0
        count, cut_labels = cv2.connectedComponents(cut.astype(np.uint8), connectivity=8)
        reaches = np.zeros(count, bool)
        reaches[np.unique(cut_labels[outside & cut])] = True
        reaches[0] = False
        cut = reaches[cut_labels]
        if not cut.any():
            return None
        out = mask.copy()
        near_cut = cv2.dilate(cut.astype(np.uint8), wide) > 0
        out[cut] = 0
        if enclosed.any():
            _, holes = cv2.connectedComponents(enclosed.astype(np.uint8))
            out[enclosed & np.isin(holes, holes[near_cut & enclosed])] = 0
        # The lid of the gap that a cut runs through goes too.
        out[near_cut & lid & zone] = 0
        # Where a cut runs over something that is not lid, away from the
        # scan border, the prints touch or the cut crosses a picture.
        border = int(round(GAP_CROSS_BORDER_MM * per_mm))
        inner = np.zeros((h, w), bool)
        inner[border:h - border, border:w - border] = True
        off_lid = cut & inner & ~(cv2.dilate(lid.astype(np.uint8),
                                             np.ones((3, 3), np.uint8)) > 0)
        count, off_labels, stats, _ = cv2.connectedComponentsWithStats(
            off_lid.astype(np.uint8), connectivity=8)
        long = np.zeros(count, bool)
        long[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH],
                              stats[1:, cv2.CC_STAT_HEIGHT]) > GAP_CROSS_MM * per_mm
        # The same for the stretches that no gap line covers as it was
        # found: there the cut was only drawn on.
        found = cv2.dilate(self.draw((h, w), full_shape)[0].astype(np.uint8),
                           np.ones((5, 5), np.uint8)) > 0
        pale = cv2.resize((self.broad | self.thin).astype(np.float32), (w, h),
                          interpolation=cv2.INTER_AREA) > 0.5
        count, bare_labels, stats, _ = cv2.connectedComponentsWithStats(
            (off_lid & ~found & ~pale).astype(np.uint8), connectivity=8)
        bare = np.zeros(count, bool)
        bare[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH],
                              stats[1:, cv2.CC_STAT_HEIGHT]) > GAP_CROSS_MM * per_mm
        return _Split(out, cut & lid, long[off_labels], bare[bare_labels], absorbed)


def _gap_copy(pixels: np.ndarray, nominal_dpi: float) -> np.ndarray:
    """Return a copy of the scan at GAP_DPI or less, float32 (h, w, channels), 0..255."""
    h, w = pixels.shape[:2]
    scale = min(1.0, GAP_DPI / nominal_dpi)
    size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
    small = pixels if size == (w, h) else cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) * _level_scale(pixels)
    return small[:, :, None] if small.ndim == 2 else small


def _seam_pixels(pixels: np.ndarray, nominal_dpi: float,
                 size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return masks of seam pixels for lines that run across and for lines that run down.

    Two prints that lie edge to edge leave no lid between them, only a
    seam: a thin line that is lighter (paper edge) or darker (shadow) than
    the pictures on both sides. A change in brightness, such as a horizon,
    is lighter on one side only and is not a seam.

    The seams are looked for at up to GAP_SEAM_DPI and then brought to
    size (width, height), so that a pixel is on a seam when any part of it
    was. How far a pixel must stand out is set by the scan itself: as far
    as the strongest GAP_SEAM_SHARE of its pixels do, kept between
    GAP_SEAM_MIN_LEVELS and GAP_SEAM_MAX_LEVELS. A soft or small scan
    shows a seam more weakly, and its pictures as well.
    """
    h, w = pixels.shape[:2]
    scale = min(1.0, GAP_SEAM_DPI / nominal_dpi)
    seam_size = (max(8, int(round(w * scale))), max(8, int(round(h * scale))))
    work = pixels if seam_size == (w, h) else cv2.resize(pixels, seam_size,
                                                         interpolation=cv2.INTER_AREA)
    if work.ndim == 3:
        work = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    if work.dtype == np.uint16:
        work = (work >> 8).astype(np.uint8)
    gray = work.astype(np.int16)
    d = max(2, int(round(GAP_SEAM_SIDE_MM * nominal_dpi * scale / MM_PER_INCH)))
    ridges = []
    for axis in (0, 1):
        g = gray if axis == 0 else gray.T
        n = g.shape[0]
        # Each side is two pixels, d and d + 1 away. Sums are compared, so
        # the result is twice the difference in levels.
        ridge = np.zeros(g.shape, np.int16)
        mid = 2 * g[d + 1:n - d - 1]
        before = g[1:n - 2 * d - 1] + g[0:n - 2 * d - 2]
        after = g[2 * d + 1:n - 1] + g[2 * d + 2:n]
        np.maximum(mid - np.maximum(before, after), np.minimum(before, after) - mid,
                   out=ridge[d + 1:n - d - 1])
        ridges.append(ridge if axis == 0 else ridge.T)
    sample = np.concatenate([ridge[::4, ::4].ravel() for ridge in ridges])
    level = 2.0 * float(np.clip(np.percentile(sample, 100.0 * (1.0 - GAP_SEAM_SHARE)) / 2.0,
                                GAP_SEAM_MIN_LEVELS, GAP_SEAM_MAX_LEVELS))
    masks = []
    for ridge in ridges:
        mask = (cv2.resize((ridge >= level).astype(np.float32), size,
                           interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        masks.append(mask > 0)
    run = GAP_RUN_MM * nominal_dpi * size[0] / w / MM_PER_INCH
    return (_on_straight_runs(masks[0], run, down=False),
            _on_straight_runs(masks[1], run, across=False))


def _on_straight_runs(mask: np.ndarray, run: float, across: bool = True,
                      down: bool = True) -> np.ndarray:
    """Keep the marked pixels that lie on a straight run of marks.

    run: the length in pixels that a run must have, across or down. A row
    or column next to the run may help to fill it, so a line may be tilted
    by some degrees. A gap between prints is such a run from end to end.
    Film grain, leaves and other fine detail in a picture are not: there
    the marks are specks.
    """
    marks = mask.astype(np.uint8)
    n = max(3, int(round(run)))
    out = np.zeros(mask.shape, bool)
    if across:
        wide = cv2.dilate(marks, np.ones((3, 1), np.uint8))
        out |= cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((1, n), np.uint8)) > 0
    if down:
        wide = cv2.dilate(marks, np.ones((1, 3), np.uint8))
        out |= cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((n, 1), np.uint8)) > 0
    return out & (mask > 0)


def _gap_lid_color(small: np.ndarray, thin: np.ndarray, all_lid: np.ndarray, even_lines: list,
                   lines: list, per_mm: float, core: bool) -> tuple[np.ndarray | None, float]:
    """The lid color in the gaps and its spread, see _find_gaps.

    core: True to read it in the middle of the even gaps (_gap_lid_core).
    """
    h, w = small.shape[:2]
    samples = _gap_lid_core(thin, all_lid, even_lines, per_mm) if core else None
    if samples is None or not samples.any():
        # Hairline gaps can consist entirely of shadow. Their line samples
        # still provide a color when no gap has an unshadowed interior.
        near = np.zeros((h, w), np.uint8)
        for start, end, _ in lines:
            cv2.line(near, (int(round(start[0])), int(round(start[1]))),
                     (int(round(end[0])), int(round(end[1]))), 1, 3)
        samples = (near > 0) & thin
    on_lines = small[samples]
    if not len(on_lines):
        return None, 0.0
    lid = np.median(on_lines, axis=0)
    return lid, 1.4826 * float(np.median(np.abs(on_lines - lid[None, :]).max(axis=1)))


def _hue_apart(first: np.ndarray, second: np.ndarray) -> float:
    """How far two colors differ once both have the same brightness, in levels.

    Each color is scaled to the brightness of the first one. A shadow or a
    weaker lamp scales the lid color and leaves this near zero.
    """
    first = np.asarray(first, np.float64)
    second = np.asarray(second, np.float64)
    if first.size < 2 or float(second.mean()) <= 0.0:
        return 0.0
    return float(np.abs(first - second * (first.mean() / second.mean())).max())


def _tint(color: np.ndarray) -> float:
    """How far a color is from gray of its own brightness, in levels."""
    color = np.asarray(color, np.float64)
    return float(np.abs(color - color.mean()).max())


def _on_four_sides(band: np.ndarray) -> bool:
    """True when a band mask holds a whole line along each of the four scan edges."""
    h, w = band.shape
    rows, cols = band.all(axis=1), band.all(axis=0)
    return bool(rows[:h // 2].any() and rows[h // 2:].any()
                and cols[:w // 2].any() and cols[w // 2:].any())


def _edge_lid_strips(small: np.ndarray, per_mm: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Strips of bare lid along the scan edges, at the size of small.

    Prints that cover three scan edges can leave a strip of lid along the
    fourth. Along each scan edge, lines of pixels that run along it are
    looked at from LID_BAND_SKIP_MM to GAP_MAX_MM deep. Bare lid is
    light, close to gray (LID_GROUP_LEVELS) and as even as a bare lid along
    the whole edge: a spread of GAP_BAND_SURE_SPREAD levels or less around
    the line itself smoothed over LID_SLOW_MM, so that a lid that gets
    darker toward one side counts (see _band_noise). The strip of an edge
    is the run of such lines from the outermost one inward, in one color
    (within LID_GROUP_LEVELS of the outermost line), two lines at least.
    It must end within GAP_MAX_MM, the widest strip of lid that the gap
    search takes for a gap, where the paper of the prints begins: a pale
    picture that runs off the scan, such as a sky, goes on further in.

    Returns (mask, color) for each edge with a strip. The mask holds the
    pixels of its lines within GAP_LID_TOLERANCE of the color.
    """
    h, w = small.shape[:2]
    channels = small.shape[2]
    last = max(2, min(int(round(GAP_MAX_MM * per_mm)), min(h, w) // 4))
    first = min(int(round(LID_BAND_SKIP_MM * per_mm)), last - 1)
    sigma = max(1.0, LID_SLOW_MM * per_mm)
    strips = []
    for side in range(4):
        start = None
        kept = []
        ended = False
        for depth in range(first, last):
            line = [(slice(depth, depth + 1), slice(None)),
                    (slice(h - 1 - depth, h - depth), slice(None)),
                    (slice(None), slice(depth, depth + 1)),
                    (slice(None), slice(w - 1 - depth, w - depth))][side]
            values = small[line].reshape(-1, channels).astype(np.float32)
            color = np.median(values, axis=0)
            smooth = cv2.GaussianBlur(values.reshape(1, -1, channels), (0, 0), sigmaX=sigma,
                                      sigmaY=0.1).reshape(values.shape)
            spread = 1.4826 * float(np.median(np.abs(values - smooth).max(axis=1)))
            if (spread > GAP_BAND_SURE_SPREAD or float(color.min()) < DARK_BACKGROUND_LEVEL
                    or _tint(color) > LID_GROUP_LEVELS
                    or (start is not None and np.abs(color - start).max() > LID_GROUP_LEVELS)):
                ended = True
                break
            if start is None:
                start = color
            kept.append(line)
        if len(kept) < 2 or not ended:
            continue
        mask = np.zeros((h, w), bool)
        for line in kept:
            mask[line] = np.abs(small[line] - start).max(axis=-1) <= GAP_LID_TOLERANCE
        strips.append((mask, np.median(small[mask], axis=0)))
    return strips


def _band_colors(work: np.ndarray, work_dpi: float,
                 measured: tuple[np.ndarray, float, np.ndarray]) -> tuple[list[np.ndarray], bool]:
    """Colors that may be the lid, from the band along the scan edges.

    Returns (colors, True when the one color is the background color).

    The background color is what _lid_band gives: the color of the largest
    group of band lines with the same color. When that group is as even as
    a bare lid (a spread of GAP_BAND_SURE_SPREAD levels or less) and has
    lines on all four sides, its color is the only candidate.

    When prints cover the scan edges, the largest group may be a picture.
    The lid may still show in a few lines of the band,
    such as a strip along one edge. So every group of two or more lines
    that is as even as a bare lid is a candidate, the most even first, up
    to GAP_LID_CANDIDATES of them, and white, the usual lid color, when no
    group is close to it. The original estimate is also a candidate when
    its band is even, including on a dark backing.
    """
    background, spread, band = measured
    background = np.asarray(background, np.float32)
    even = spread <= GAP_BAND_SURE_SPREAD
    if even and _on_four_sides(band):
        # One smooth picture can dominate three sides of a packed scan.
        # Trust its color outright only if the group includes a band line
        # along each of the four sides.
        return [background], True
    channels = work.shape[2]
    lines = [work[line].reshape(-1, channels) for line in _band_lines(work, work_dpi)]
    colors = np.array([np.median(line, axis=0) for line in lines])
    uneven = np.array([1.4826 * float(np.median(np.abs(line - color[None, :]).max(axis=1)))
                       for line, color in zip(lines, colors)])
    same = np.abs(colors[:, None, :] - colors[None, :, :]).max(axis=2) <= LID_GROUP_LEVELS
    groups = []
    left = np.ones(len(colors), bool)
    while True:
        sizes = (same & left[None, :]).sum(axis=1) * left
        best = int(np.argmax(sizes))
        if sizes[best] < 2:
            break
        group = same[best] & left
        left &= ~group
        color = np.median(colors[group], axis=0).astype(np.float32)
        if (float(np.median(uneven[group])) <= GAP_BAND_SURE_SPREAD
                and float(color.mean()) >= DARK_BACKGROUND_LEVEL):
            groups.append((float(np.median(uneven[group])), color))
    groups.sort(key=lambda g: g[0])
    out = [background] if even else []
    for _, color in groups[:GAP_LID_CANDIDATES]:
        if all(np.abs(color - existing).max() > GAP_LID_TOLERANCE / 2.0 for existing in out):
            out.append(color)
    white = np.full(channels, GAP_WHITE_LID_LEVEL, np.float32)
    if all(np.abs(color - white).max() > GAP_LID_TOLERANCE / 2.0 for color in out):
        out.append(white)
    return out, False


def _scan_rows(gap: np.ndarray, lid: np.ndarray, min_len: float, break_len: float):
    """Find where the lines of a mask that run across hold long runs of marks.

    gap: pixels that may lie in a gap. lid: the narrow lid among them.

    The masks are summed in strips GAP_STRIP_PX wide. For each tilt up to
    GAP_SCAN_RANGE degrees, each strip is moved up or down as a whole, and
    every row is searched for runs. This is a rough search: _runs_near
    looks at each place again. A run is left out when a longer run lies on
    the row above or below it, so each gap gives one run per tilt, and fine
    detail in a picture, where row after row is full of marks, gives few.

    Returns an array with one row for each run: lid pixels, length, x and
    y of the start, x and y of the end.
    """
    rows, cols = gap.shape
    n = GAP_STRIP_PX
    k = -(-cols // n)
    sums = []
    for mask in (gap, lid):
        marks = cv2.dilate(mask.astype(np.uint8), np.ones((3, 1), np.uint8))
        sums.append(np.pad(marks, ((0, 0), (0, k * n - cols))).reshape(rows, k, n).sum(
            axis=2, dtype=np.float32))
    middle = k * n / 2.0
    centers = (np.arange(k) + 0.5) * n
    strips = np.arange(k)[None, :]
    min_strips = max(2, int(GAP_SCAN_SHARE * min_len / n))
    close = np.ones((1, int(round(break_len / n)) + 1), np.uint8)
    tilts = np.arange(-GAP_SCAN_RANGE, GAP_SCAN_RANGE + 1e-9, GAP_SCAN_STEP)
    slopes = [math.tan(math.radians(tilt)) for tilt in tilts]
    shifts = [np.round((centers - middle) * slope).astype(int) for slope in slopes]
    # Zero rows above and below the sums: a strip moved past the top or
    # bottom of the mask reads zeros there.
    pad = max(int(np.abs(shift).max()) for shift in shifts)
    padded = [np.pad(sum_, ((pad, pad), (0, 0))) for sum_ in sums]
    padded_marked = (padded[0] >= n / 2.0).astype(np.uint8)
    out = []
    for slope, shift in zip(slopes, shifts):
        at = np.arange(pad, rows + pad)[:, None] + shift[None, :]
        marked = padded_marked[at, strips]
        closed = cv2.morphologyEx(marked, cv2.MORPH_CLOSE, close)
        edges = np.diff(np.pad(closed, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        # Starts and ends alternate along each row: one search finds both.
        run_rows, columns = np.nonzero(edges)
        rising = edges[run_rows, columns] == 1
        run_rows, starts, ends = run_rows[rising], columns[rising], columns[~rising]
        long = ends - starts >= min_strips
        if not long.any():
            continue
        run_rows, starts, ends = run_rows[long], starts[long], ends[long]
        # The running sums along a row are needed on the rows of runs only.
        # The runs come row by row, so each new row starts where the row
        # number changes.
        new_row = np.concatenate(([True], run_rows[1:] != run_rows[:-1]))
        used, row_of = run_rows[new_row], np.cumsum(new_row) - 1
        on_gap = padded[0][at[used], strips]
        total = np.pad(np.cumsum(np.minimum(on_gap, n), axis=1), ((0, 0), (1, 0)))
        share = (total[row_of, ends] - total[row_of, starts]) / (n * (ends - starts))
        good = share >= GAP_SCAN_SHARE
        if not good.any():
            continue
        run_rows, starts, ends = run_rows[good], starts[good], ends[good]
        # The length of the run on each cell, then the longest of the three
        # rows around it.
        lengths = np.zeros((rows, k), np.float32)
        for r, a, b in zip(run_rows, starts, ends):
            lengths[r, a:b] = b - a
        around = cv2.dilate(lengths, np.ones((3, 1), np.uint8))
        # Checked at three places of each run: its ends and its middle.
        size = ends - starts
        longest = ((around[run_rows, starts] <= size) & (around[run_rows, ends - 1] <= size)
                   & (around[run_rows, (starts + ends) // 2] <= size))
        if not longest.any():
            continue
        run_rows, starts, ends = run_rows[longest], starts[longest], ends[longest]
        new_row = np.concatenate(([True], run_rows[1:] != run_rows[:-1]))
        used, row_of = run_rows[new_row], np.cumsum(new_row) - 1
        lid_total = np.pad(np.cumsum(np.minimum(padded[1][at[used], strips], n), axis=1),
                           ((0, 0), (1, 0)))
        on_lid = lid_total[row_of, ends] - lid_total[row_of, starts]
        y_start = run_rows + 0.5 + (starts * n - middle) * slope
        y_end = run_rows + 0.5 + (ends * n - middle) * slope
        out.append(np.stack([on_lid, (ends - starts) * n, starts * n, y_start, ends * n, y_end],
                            axis=1))
    return np.concatenate(out) if out else np.zeros((0, 6))


def _line_proposals(gap: np.ndarray, lid: np.ndarray, centers: list[float], min_len: float,
                    break_len: float, same: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Places where a mask may hold a gap line, as (start, end) points.

    gap: pixels that may lie in a gap. lid: the narrow lid among them.
    centers: directions in degrees to look around, 0 for lines that run
    across or down. For each one the masks are turned by that much, and
    their rows and columns are searched with _scan_rows, at half size.

    The lines that are at least half lid come first, the longest first,
    then the others (seams), the longest first. A line whose ends lie
    within the distance same of an earlier line is the same line and is
    left out. At most GAP_MAX_PROPOSALS lines of lid and half as many
    seams are returned.
    """
    h, w = gap.shape[0] // 2, gap.shape[1] // 2
    # Half size: a pixel is marked when any of its four pixels was.
    gap, lid = (((m[0:2 * h:2, 0:2 * w:2] != 0) | (m[0:2 * h:2, 1:2 * w:2] != 0)
                 | (m[1:2 * h:2, 0:2 * w:2] != 0) | (m[1:2 * h:2, 1:2 * w:2] != 0)).astype(np.uint8)
                for m in (gap, lid))
    min_len, break_len, same = min_len / 2.0, break_len / 2.0, same / 2.0
    found = []
    for center in centers:
        if abs(center) < 1e-6:
            turned, back = (gap, lid), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        else:
            turn = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), center, 1.0)
            c, s = abs(turn[0, 0]), abs(turn[0, 1])
            size = (int(math.ceil(h * s + w * c)) + 2, int(math.ceil(h * c + w * s)) + 2)
            turn[:, 2] += (size[0] / 2.0 - w / 2.0, size[1] / 2.0 - h / 2.0)
            turned = tuple(cv2.warpAffine(m, turn, size, flags=cv2.INTER_NEAREST)
                           for m in (gap, lid))
            back = cv2.invertAffineTransform(turn)
        for flip in (False, True):
            images = [np.ascontiguousarray(m.T) if flip else m for m in turned]
            runs = _scan_rows(images[0], images[1], min_len, break_len)
            for mostly_lid in (True, False):
                # The longest runs of each kind are enough to go on with.
                kind = runs[(runs[:, 0] >= 0.5 * runs[:, 1]) == mostly_lid]
                kind = kind[np.argsort(-kind[:, 1], kind="stable")[:GAP_SCAN_KEEP]]
                for _, length, x0, y0, x1, y1 in kind:
                    start, end = np.array([x0, y0]), np.array([x1, y1])
                    if flip:
                        start, end = start[::-1], end[::-1]
                    found.append((mostly_lid, length, back[:, :2] @ start + back[:, 2],
                                  back[:, :2] @ end + back[:, 2]))
    found.sort(key=lambda f: (not f[0], -f[1]))
    # The lines kept so far: start, end, normal and direction of each.
    kept = np.zeros((2 * GAP_MAX_PROPOSALS, 8))
    out = []
    counts = {True: 0, False: 0}
    limit = {True: GAP_MAX_PROPOSALS, False: GAP_MAX_PROPOSALS // 2}
    for mostly_lid, _, start, end in found:
        if counts[mostly_lid] >= limit[mostly_lid]:
            continue
        direction = (end - start) / max(float(np.linalg.norm(end - start)), 1e-6)
        if out:
            k = kept[:len(out)]
            from_start, from_end = start - k[:, 0:2], end - k[:, 0:2]
            if (((np.abs((k[:, 4:6] * from_start).sum(axis=1)) <= same)
                 & (np.abs((k[:, 4:6] * from_end).sum(axis=1)) <= same)
                 & ((k[:, 6:8] * from_start).sum(axis=1) >= -same)
                 & ((k[:, 6:8] * (end - k[:, 2:4])).sum(axis=1) <= same)).any()):
                continue
        kept[len(out)] = (*start, *end, -direction[1], direction[0], *direction)
        out.append((2.0 * start, 2.0 * end))
        counts[mostly_lid] += 1
    return out


def _runs_near(gap: np.ndarray, lid: np.ndarray, start: np.ndarray, end: np.ndarray,
               min_len: float, break_len: float, flank: float):
    """Find the straight runs of gap pixels on and next to one proposed line.

    start, end: the proposed line. It is followed for a quarter of its
    length past each end as well.

    gap: pixels that may lie in a gap (narrow lid or seam). lid: the narrow
    lid alone. The masks are read along the line, along lines up to
    GAP_OFFSET_PX to each side of it, and with tilts up to GAP_TILT_RANGE
    degrees.

    A run is a stretch of a line with at least GAP_MIN_SHARE of gap pixels,
    at least min_len long, with no break longer than break_len. Runs on
    neighbouring lines are one gap, and its middle line is used. A run
    that is mostly seam must stand alone: see GAP_SEAM_ALONE_SHARE. flank
    is GAP_SEAM_ALONE_MM in pixels.

    Returns a list of (length, number of lines, lid pixels, start, end)
    for the tilt that gives the longest runs, with start and end as (x, y)
    in the coordinates of the masks.
    """
    h, w = gap.shape
    length = float(np.linalg.norm(end - start))
    theta = math.atan2(end[0] - start[0], -(end[1] - start[1]))
    foot = (start + end) / 2.0
    reach = int(min(0.75 * length, math.hypot(h, w))) + 1
    along = np.arange(-reach, reach + 1, dtype=np.float32)
    offsets = np.arange(-GAP_OFFSET_PX, GAP_OFFSET_PX + 1, dtype=np.float32)
    close = np.ones((1, int(round(break_len)) + 1), np.uint8)
    min_px = int(round(min_len))
    best, best_score = [], 0.0
    # The proposed tilt first: where it shows nothing, no other tilt will.
    tilts = sorted(np.arange(-GAP_TILT_RANGE, GAP_TILT_RANGE + 1e-9, GAP_TILT_STEP), key=abs)
    for tilt in tilts:
        angle = theta + math.radians(tilt)
        across = np.array([math.cos(angle), math.sin(angle)])
        direction = np.array([-across[1], across[0]])
        x = foot[0] + along[None, :] * direction[0] + offsets[:, None] * across[0]
        y = foot[1] + along[None, :] * direction[1] + offsets[:, None] * across[1]
        ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy = ix.clip(0, w - 1), iy.clip(0, h - 1)
        on_gap = (gap[iy, ix] & inside).astype(np.uint8)
        # One line up and down counts too: a thin line drifts between lines.
        on_gap = cv2.dilate(on_gap, np.ones((3, 1), np.uint8))
        most = int(on_gap.sum(axis=1).max())
        if tilt == tilts[0] and most < GAP_SCAN_SHARE * GAP_MIN_SHARE * min_px:
            break
        if most < GAP_MIN_SHARE * min_px:
            continue
        closed = cv2.morphologyEx(on_gap, cv2.MORPH_CLOSE, close)
        edges = np.diff(np.pad(closed, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        # Starts and ends alternate along each row: one search finds both.
        rows, columns = np.nonzero(edges)
        rising = edges[rows, columns] == 1
        rows, starts, ends = rows[rising], columns[rising], columns[~rising]
        long = ends - starts >= min_px
        if not long.any():
            continue
        rows, starts, ends = rows[long], starts[long], ends[long]
        # The running sums are needed on the rows of runs only. The runs
        # come row by row, so each new row starts where the row changes.
        new_row = np.concatenate(([True], rows[1:] != rows[:-1]))
        used, row_of = rows[new_row], np.cumsum(new_row) - 1
        total = np.pad(np.cumsum(on_gap[used], axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        share = (total[row_of, ends] - total[row_of, starts]) / (ends - starts)
        good = share >= GAP_MIN_SHARE
        if not good.any():
            continue
        rows, starts, ends = rows[good], starts[good], ends[good]
        passing = np.zeros(on_gap.shape, np.uint8)
        for r, a, b in zip(rows, starts, ends):
            passing[r, a:b] = 1
        count, groups = cv2.connectedComponents(passing, connectivity=8)
        which = groups[rows, starts]
        found = []
        for g in range(1, count):
            mine = np.flatnonzero(which == g)
            lengths = ends[mine] - starts[mine]
            near_longest = mine[lengths >= int(lengths.max()) - 2]
            pick = near_longest[len(near_longest) // 2]
            r, a, b = int(rows[pick]), int(starts[pick]), int(ends[pick])
            lid_px = int((lid[iy[r, a:b], ix[r, a:b]] & inside[r, a:b]).sum())
            if lid_px < 0.5 * (b - a):
                # Mostly seam. A seam stands alone: the lines next to it,
                # GAP_SEAM_ALONE_MM to each side, hold few seam pixels. In
                # fine detail, such as grass, every line is full of them.
                beside = 0.0
                for side in (-flank, flank):
                    fx = np.floor(x[r, a:b] + side * across[0]).astype(np.int32)
                    fy = np.floor(y[r, a:b] + side * across[1]).astype(np.int32)
                    ok = (fx >= 0) & (fx < w) & (fy >= 0) & (fy < h)
                    beside += float((gap[fy.clip(0, h - 1), fx.clip(0, w - 1)] & ok).mean())
                if beside / 2.0 > GAP_SEAM_ALONE_SHARE:
                    continue
            found.append((b - a, len(mine), lid_px,
                          np.array([x[r, a], y[r, a]], np.float64),
                          np.array([x[r, b - 1], y[r, b - 1]], np.float64)))
        score = sum(f[0] + 0.01 * f[1] for f in found)
        if score > best_score:
            best, best_score = found, score
    return best


def _gap_lines(thin: np.ndarray, seams: tuple[np.ndarray, np.ndarray], per_mm: float,
               proposals):
    """Find the straight gaps in the masks of narrow lid and of seams.

    proposals: the places to look at, as (start, end) points.

    Returns a list of (start, end, lid pixels on the line), in the
    coordinates of the masks. The longest gaps come first, and a line that
    lies on a gap already found is left out.
    """
    h, w = thin.shape
    min_len = GAP_MIN_LENGTH_INCHES * per_mm * MM_PER_INCH
    break_len = GAP_BREAK_MM * per_mm
    across, down = thin | seams[0], thin | seams[1]
    candidates = []
    for start, end in proposals:
        # A seam shows across its own direction.
        runs_across = abs(end[0] - start[0]) >= abs(end[1] - start[1])
        candidates += _runs_near(across if runs_across else down, thin, start, end, min_len,
                                 break_len, GAP_SEAM_ALONE_MM * per_mm)
    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    taken = np.zeros((h, w), np.uint8)
    width = max(3, int(round(GAP_SAME_MM * per_mm)))
    out = []
    for length, _, on_lid, start, end in candidates:
        steps = np.linspace(0.0, 1.0, max(2, int(length // 4)))
        points = start[None, :] + steps[:, None] * (end - start)[None, :]
        ix = np.clip(points[:, 0].astype(int), 0, w - 1)
        iy = np.clip(points[:, 1].astype(int), 0, h - 1)
        if taken[iy, ix].mean() > GAP_SAME_SHARE:
            continue
        cv2.line(taken, (int(round(start[0])), int(round(start[1]))),
                 (int(round(end[0])), int(round(end[1]))), 1, width)
        out.append((start, end, on_lid))
        # A paper edge bows a little, and a gap bends where the next print
        # lies at another tilt. Follow the gap on from both ends.
        runs_across = abs(end[0] - start[0]) >= abs(end[1] - start[1])
        mask = across if runs_across else down
        for tail, tip in ((start, end), (end, start)):
            further = _follow(mask, tail, tip, break_len, GAP_FOLLOW_DRIFT_MM * per_mm,
                              GAP_SEAM_ALONE_MM * per_mm)
            if further is not None:
                cv2.line(taken, (int(round(tip[0])), int(round(tip[1]))),
                         (int(round(further[0])), int(round(further[1]))), 1, width)
                # The part that was followed is lid as far as the line was.
                share = on_lid / max(float(np.linalg.norm(end - start)), 1.0)
                out.append((tip, further, share * float(np.linalg.norm(further - tip))))
    return out


def _follow(mask: np.ndarray, tail: np.ndarray, tip: np.ndarray, break_len: float,
            max_drift: float, flank: float) -> np.ndarray | None:
    """Follow a gap on past the end of its straight line.

    tail, tip: the line; it is followed on from tip. The line may end a
    little to the side of the gap, so the walk starts on the line next to
    it (up to GAP_OFFSET_PX away) that holds the most marks over the next
    break_len pixels. Each step goes one pixel forward and may move one or
    two pixels to the side, as far as max_drift in all. The walk ends when
    no mark was met for break_len pixels, or at the edge of the mask.

    What was followed must be a gap as well: at least GAP_MIN_SHARE of
    its steps met a mark, and it stands alone, with at most
    GAP_SEAM_ALONE_SHARE of marks on the lines flank pixels to each side.
    In fine detail a walk finds marks everywhere and would go on across a
    picture.

    Returns the last marked point, or None when the gap does not go on for
    at least break_len.
    """
    h, w = mask.shape
    direction = (tip - tail) / max(float(np.linalg.norm(tip - tail)), 1e-6)
    across = np.array([-direction[1], direction[0]])
    side_rows = int(round(flank))
    reach = GAP_OFFSET_PX + int(math.ceil(max_drift)) + 2 + side_rows
    steps = np.arange(1, int(math.hypot(h, w)) + 1, dtype=np.float32)
    offsets = np.arange(-reach, reach + 1, dtype=np.float32)
    x = tip[0] + steps[None, :] * direction[0] + offsets[:, None] * across[0]
    y = tip[1] + steps[None, :] * direction[1] + offsets[:, None] * across[1]
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    marks = mask[iy.clip(0, h - 1), ix.clip(0, w - 1)] & inside
    # The walk stops where the middle line leaves the mask.
    length = int(inside[reach].sum())
    ahead = max(1, min(int(round(break_len)), length))
    near = slice(reach - GAP_OFFSET_PX, reach + GAP_OFFSET_PX + 1)
    counts = marks[near, :ahead].sum(axis=1)
    if int(counts.max()) == 0:
        return None
    start = int(np.argmax(counts)) + reach - GAP_OFFSET_PX
    row, missed, last = start, 0, None
    path = np.zeros(length, int)
    met = np.zeros(length, bool)
    for step in range(length):
        hit = None
        for side in (0, -1, 1, -2, 2):
            at = row + side
            if (side_rows <= at < len(offsets) - side_rows and abs(at - start) <= max_drift
                    and marks[at, step]):
                hit = at
                break
        path[step] = row if hit is None else hit
        if hit is None:
            missed += 1
            if missed > break_len:
                break
            continue
        row, missed, last = hit, 0, (step, hit)
        met[step] = True
    if last is None or last[0] < break_len:
        return None
    steps_taken = np.arange(last[0] + 1)
    if met[:last[0] + 1].mean() < GAP_MIN_SHARE:
        return None
    beside = (marks[path[steps_taken] - side_rows, steps_taken].mean()
              + marks[path[steps_taken] + side_rows, steps_taken].mean()) / 2.0
    if beside > GAP_SEAM_ALONE_SHARE:
        return None
    return np.array([x[last[1], last[0]], y[last[1], last[0]]], np.float64)


def _continued_cuts(small: np.ndarray, lid: np.ndarray, broad: np.ndarray, lines: list,
                    per_mm: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Carry gap lines on where two prints touch, as far as the cut is sure.

    Along part of a straight cut between two columns of prints the papers
    can touch, or leave a strip of lid so narrow that it lies in shade and
    has neither the lid color nor the look of a seam. The gap line stops
    where that stretch begins. So each end of a gap line is followed on
    straight ahead (see _walk_on). The stretch is a cut when a paper edge
    shows along it and its far end is held too: by another gap line on
    the same straight line, by a gap of lid that crosses its way, or by a
    corner of the outline (see _outline_turns). A line in one picture,
    such as a collage divider or the side of a frame, ends where that
    print ends, at a straight outline. At the scan edge nothing holds the
    end.

    A line in a picture that passes for a seam, such as a dark line, can be
    found in pieces, and the stretch between two pieces shows the same
    line. So where the line walked from or the line that holds the far end
    is mostly seam, a stretch only counts where another gap line ends on it
    from one side, as the gap between two prints of one column ends on the
    cut between two columns.

    The stretches between two lines are found first. They join the lines
    that the later walks meet. Within one round each walk sees the same
    lines, so the result does not hang on the order of the lines, which
    changes when the scan is turned or mirrored.

    small: the copy at GAP_DPI. lid: its narrow and open lid. broad: the
    open lid alone. lines: the gap lines as (start, end, True when at
    least half of the line is lid), in the coordinates of these masks.

    Returns the new lines as (start, end).
    """
    mostly_lid = [bool(is_lid) for _, _, is_lid in lines]
    lines = [(np.asarray(start, np.float64), np.asarray(end, np.float64))
             for start, end, _ in lines]
    found: list[tuple[np.ndarray, np.ndarray]] = []
    found_lid: list[bool] = []
    h, w = lid.shape
    # The open lid that reaches the scan border: the lid around the prints.
    # A large pale area inside a picture does not reach it.
    count, labels = cv2.connectedComponents(broad.astype(np.uint8), connectivity=8)
    outer = np.zeros(count, bool)
    outer[np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))] = True
    outer[0] = False
    outside = outer[labels]
    for to_outline in (False, True):
        known = lines + found
        known_lid = mostly_lid + found_lid
        numbered = np.zeros((h, w), np.float32)
        for number, (start, end) in enumerate(known, start=1):
            a, b = np.floor(start).astype(int), np.floor(end).astype(int)
            cv2.line(numbered, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), number, 1)
        new: list[tuple[np.ndarray, np.ndarray, bool]] = []
        for index, (start, end) in enumerate(lines):
            for tail, tip in ((start, end), (end, start)):
                if not _anchored(lines, index, tail, outside, per_mm):
                    continue
                far = _walk_on(small, lid, broad, known, known_lid, numbered, index, tail,
                               tip, per_mm, to_outline)
                if far is None or _runs_along(tip, far, known, (h, w), per_mm):
                    continue
                new.append((tip.copy(), far, mostly_lid[index]))
        # Two walks toward each other find the same stretch: it is kept once.
        for number, (tip, far, is_lid) in enumerate(new):
            if any(_runs_along(tip, far, [(a, b)], (h, w), per_mm)
                   for a, b, _ in new[:number]):
                continue
            found.append((tip, far))
            found_lid.append(is_lid)
    return found


def _runs_along(tip: np.ndarray, far: np.ndarray, lines: list, shape: tuple[int, int],
                per_mm: float) -> bool:
    """True when the stretch from tip to far is a gap that was found before.

    A gap is found as two lines where a strip of lid widens or shades, one
    along each paper edge. A stretch on the straight line of the one can
    run beside the other, a few mm off: it then cuts a sliver off a print.
    So a stretch is that gap when, for more than GAP_SAME_SHARE of its
    length, it lies on other gap lines, within GAP_SAME_MM, as two lines of
    one gap do (see _gap_lines), or beside them, as far to each side as a
    gap may drift. Only lines that run more along the stretch than across
    it count beside it, and not a line on its own straight line (within
    the SHADOW_MAX_MM of an edge and its shadow): that is the gap the
    stretch carries on. The ends of the stretch lie on gap lines anyway
    and are left out.
    """
    h, w = shape
    length = float(np.linalg.norm(far - tip))
    beside_px = int(math.ceil(GAP_FOLLOW_DRIFT_MM * per_mm))
    margin = (beside_px + 1) / length if length else 1.0
    if margin >= 0.5:
        return False
    along = (far - tip) / length
    normal = np.array([-along[1], along[0]])
    on = np.zeros((h, w), np.uint8)
    beside = np.zeros((h, w), np.uint8)
    for start, end in lines:
        a, b = np.floor(start).astype(int), np.floor(end).astype(int)
        ends = (tuple(int(v) for v in a), tuple(int(v) for v in b))
        cv2.line(on, *ends, 1, max(3, int(round(GAP_SAME_MM * per_mm))))
        offset = max(abs(float(np.dot(start - tip, normal))), abs(float(np.dot(end - tip, normal))))
        runs = abs(float(np.dot(end - start, along))) > abs(float(np.dot(end - start, normal)))
        if runs and offset > SHADOW_MAX_MM * per_mm:
            cv2.line(beside, *ends, 1, 2 * beside_px + 1)
    count = max(2, int(length // 4))
    points = tip[None, :] + np.linspace(margin, 1.0 - margin, count)[:, None] * (far - tip)[None, :]
    ix = np.clip(points[:, 0].astype(int), 0, w - 1)
    iy = np.clip(points[:, 1].astype(int), 0, h - 1)
    return bool(max(on[iy, ix].mean(), beside[iy, ix].mean()) > GAP_SAME_SHARE)


def _chain(lines: list, mostly_lid: list, index: int, number: int,
           reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The ends of gap line number (from 0) together with the lines that
    go on along its straight line, end to end within reach, as one gap
    found in pieces does. Line index and lines that are no lid by the
    mostly_lid flags are left out."""
    a, b = lines[number]
    span = float(np.linalg.norm(b - a))
    if span < 1.0:
        return a, b
    along = (b - a) / span
    across = np.array([-along[1], along[0]])
    low, high = 0.0, span
    grown = True
    used = {number, index}
    while grown:
        grown = False
        for other, (c, d) in enumerate(lines):
            if other in used or not mostly_lid[other]:
                continue
            if max(abs(float((c - a) @ across)), abs(float((d - a) @ across))) > reach:
                continue
            tc, td = sorted((float((c - a) @ along), float((d - a) @ along)))
            if tc <= high + reach and td >= low - reach:
                low, high = min(low, tc), max(high, td)
                used.add(other)
                grown = True
    return a + low * along, a + high * along


def _crossings(lines: list, mostly_lid: list, index: int, tip: np.ndarray, along: np.ndarray,
               across: np.ndarray, per_mm: float) -> tuple[list[float], set[int]]:
    """Where gaps of lid cross the straight line of a walk from tip.

    A gap crosses when gap lines that are mostly lid reach at least
    GAP_REACH_MM to both sides of the line at one place, within the
    GAP_FOLLOW_DRIFT_MM a gap may drift: one line across, or two lines
    that end on it from the two sides. A line that only ends on it from
    one side is the gap between two prints of one column. The test uses
    the angle of each line, so a crossing gap at a slant counts too, up to
    GAP_CROSS_MIN_DEGREES from the line of the walk.

    Returns the places, as distances from tip along the walk (negative
    behind tip), sorted, and the numbers (from 1) of the lines that cross.
    """
    reach = GAP_FOLLOW_DRIFT_MM * per_mm + max(1.0, SHADOW_MAX_MM * per_mm)
    far = GAP_REACH_MM * per_mm
    slant = math.sin(math.radians(GAP_CROSS_MIN_DEGREES))
    ends = []
    for number, (a, b) in enumerate(lines):
        if number == index or not mostly_lid[number]:
            continue
        a, b = _chain(lines, mostly_lid, index, number, reach)
        span = float(np.linalg.norm(b - a))
        da, db = float((a - tip) @ across), float((b - tip) @ across)
        if span < 1.0 or abs(da - db) < slant * span:
            continue
        if min(da, db) > reach or max(da, db) < -reach:
            # It stays away on one side.
            continue
        meet = a + (b - a) * (da / (da - db))
        ends.append((float((meet - tip) @ along), max(da, db, 0.0), max(-da, -db, 0.0),
                     number + 1))
    places, numbers = [], set()
    for place, _, _, _ in ends:
        close = [(pos, neg, number) for other, pos, neg, number in ends
                 if abs(other - place) <= reach]
        if max(pos for pos, _, _ in close) >= far and max(neg for _, neg, _ in close) >= far:
            places.append(place)
            numbers |= {number for _, _, number in close}
    return sorted(places), numbers


def _ends_on(lines: list, skip: set[int], tip: np.ndarray, along: np.ndarray,
             across: np.ndarray, low: float, high: float, per_mm: float) -> bool:
    """True when a gap line ends from one side on a stretch of a walk.

    The stretch runs from tip + low * along to tip + high * along. A line
    counts when
    it lies at GAP_CROSS_MIN_DEGREES or more to the stretch and one of its
    ends lies on it, within the GAP_FOLLOW_DRIFT_MM a gap may drift, as
    the gap between two prints of one column ends on the cut between two
    columns. skip: the numbers (from 1) of lines that do not count.
    """
    reach = GAP_FOLLOW_DRIFT_MM * per_mm + max(1.0, SHADOW_MAX_MM * per_mm)
    slant = math.sin(math.radians(GAP_CROSS_MIN_DEGREES))
    for number, (a, b) in enumerate(lines, start=1):
        if number in skip:
            continue
        span = float(np.linalg.norm(b - a))
        da, db = float((a - tip) @ across), float((b - tip) @ across)
        if span < 1.0 or abs(da - db) < slant * span:
            continue
        for end, d in ((a, da), (b, db)):
            if abs(d) <= reach and low - reach <= float((end - tip) @ along) <= high + reach:
                return True
    return False


def _anchored(lines: list, index: int, tail: np.ndarray, outside: np.ndarray,
              per_mm: float) -> bool:
    """True when gap line number index starts at a gap: its tail end lies
    within the GAP_FOLLOW_DRIFT_MM a gap may drift (and the SHADOW_MAX_MM of
    an edge and its shadow) of the open lid that reaches the scan border
    (outside), the scan border or another gap
    line that meets it at GAP_CROSS_MIN_DEGREES or more. A line that ends
    inside a picture at both ends is a line in that picture, such as a pale
    stripe of sky, and so are the other lines along that stripe."""
    h, w = outside.shape
    reach = GAP_FOLLOW_DRIFT_MM * per_mm + max(1.0, SHADOW_MAX_MM * per_mm)
    x, y = float(tail[0]), float(tail[1])
    if min(x, y, w - x, h - y) <= reach:
        return True
    r = int(math.ceil(reach))
    xi, yi = int(math.floor(x)), int(math.floor(y))
    if outside[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1].any():
        return True
    own = lines[index][1] - lines[index][0]
    own = own / max(float(np.linalg.norm(own)), 1e-9)
    slant = math.sin(math.radians(GAP_CROSS_MIN_DEGREES))
    for number, (a, b) in enumerate(lines):
        d = b - a
        if number == index or abs(float(d[0] * own[1] - d[1] * own[0])) < slant * max(
                float(np.linalg.norm(d)), 1e-9):
            continue
        t = float(np.clip((tail - a) @ d / max(float(d @ d), 1e-9), 0.0, 1.0))
        if float(np.linalg.norm(a + t * d - tail)) <= reach:
            return True
    return False


def _walk_on(small: np.ndarray, lid: np.ndarray, broad: np.ndarray, lines: list,
             mostly_lid: list, numbered: np.ndarray, index: int, tail: np.ndarray,
             tip: np.ndarray, per_mm: float, to_outline: bool) -> np.ndarray | None:
    """Follow gap line number index on past its end tip; see _continued_cuts.

    The walk goes straight on until it meets another gap line on the same
    straight line (within GAP_FOLLOW_DRIFT_MM), a gap of lid that crosses
    its way (_crossings), the open lid, or the scan edge. It goes on past
    a gap line that only ends on it from one side, as the gaps between the
    prints of one column do. numbered: the lines drawn with their numbers,
    one pixel wide.

    A walk starts only where the gap line leaves the lid. Where a gap
    crosses the line between that place and tip, the line has run on past
    the gap into a picture, as along a horizon that lines up with the gap
    between two prints beside it: there is no walk. The same holds when
    such a gap crosses at the tip: the walk would start in another print.

    A paper edge must show along the stretch: at CUT_EDGE_SHARE of its
    steps or more, the line is narrow lid, or the strongest change in color
    across the line (between pixels CUT_EDGE_SIDE_MM to each side, within
    GAP_FOLLOW_DRIFT_MM of the line) is at least GAP_SEAM_MIN_LEVELS and
    lies on one straight line, within SHADOW_MAX_MM, that starts within
    GAP_SAME_MM of tip (where two lines are one gap), stays within
    GAP_FOLLOW_DRIFT_MM of the gap line and runs at most
    CUT_EDGE_MAX_DEGREES off it. Where a picture runs across, the
    strongest change lies anywhere.

    to_outline: also accept a stretch that ends at the open lid where the
    outline turns (_outline_turns). Otherwise only a stretch between two
    lines counts.

    Where the line walked from, or the line on the same straight line that
    holds the far end, is mostly seam, the stretch only counts when a gap
    line ends on it from one side on the way, as the gap between two prints
    of one column does.

    Returns the far end of the stretch, or None when it is no cut.
    """
    h, w = lid.shape
    length = float(np.linalg.norm(tip - tail))
    if length < GAP_MIN_LENGTH_INCHES * MM_PER_INCH * per_mm:
        return None
    drift = GAP_FOLLOW_DRIFT_MM * per_mm
    tol = max(1.0, SHADOW_MAX_MM * per_mm)
    side = max(1, int(round(CUT_EDGE_SIDE_MM * per_mm)))
    near = int(math.ceil(drift))
    half = near + side
    width = max(3, int(round(GAP_SAME_MM * per_mm)))
    along = (tip - tail) / length
    across = np.array([-along[1], along[0]])
    room = [(size - value) / step if step > 0 else -value / step
            for value, step, size in ((tip[0], along[0], w), (tip[1], along[1], h))
            if abs(step) > 1e-9]
    steps = int(min(room)) - 1
    if steps < GAP_BREAK_MM * per_mm:
        return None
    crossings, crossing = _crossings(lines, mostly_lid, index, tip, along, across, per_mm)
    # Behind tip a seam across the line counts as well: past it lies
    # another print just as past a gap of lid.
    any_gap, seams = _crossings(lines, [True] * len(lines), index, tip, along, across, per_mm)
    crossing |= seams
    if any(-length <= place <= drift + tol for place in any_gap):
        # The line runs past a gap that crosses it, or tip lies in one: past
        # that gap lies another print, and the line may have run on into
        # its picture, along a horizon or a pale edge that lines up with
        # the gap. A walk starts only before any crossing gap.
        return None
    ahead = [place for place in crossings if place > drift + tol]
    # Narrow lid only: open lid, or a large pale area of a picture that has
    # its color, shows no paper edge along the line.
    on_lid = _sample_strip((lid & ~broad).astype(np.uint8), tip, along, across, steps, -1, 2,
                           cv2.INTER_NEAREST).any(axis=0)
    # The open lid is looked for as far to each side as the cut may drift
    # from the straight line of the gap line: the line is measured on its
    # own length only, and a slight error of its angle grows on the way.
    opening = _sample_strip(broad.astype(np.uint8), tip, along, across, steps, -near,
                            near + 1, cv2.INTER_NEAREST).any(axis=0)
    met = _sample_strip(numbered, tip, along, across, steps, -(width // 2), width // 2 + 1,
                        cv2.INTER_NEAREST).astype(np.int32)
    # Lines that pass by the tip, such as a gap that ends there from the
    # side, do not end the walk.
    x, y = np.floor(tip).astype(int)
    passing = set(np.unique(numbered[max(0, y - width):y + width + 1,
                                     max(0, x - width):x + width + 1]).astype(int))
    passing |= {0, index + 1} | crossing
    crossed = int(math.floor(ahead[0])) if ahead else steps
    stop, other = steps, None
    for t in range(steps):
        if t >= crossed:
            # A gap that crosses the way: past it lies another print.
            stop, other = t, -1
            break
        if opening[t] and (t == 0 or not opening[t - 1]):
            # Where rounded corners meet, a cut shows a small opening onto
            # the lid, no longer than a gap is wide. A longer one is the
            # open lid around the prints.
            run = steps - t if opening[t:].all() else int(np.argmin(opening[t:]))
            if run > GAP_MAX_MM * per_mm or t + run == steps:
                if ahead and crossed <= t + run:
                    # The crossing gap opens onto the lid here.
                    stop, other = crossed, -1
                else:
                    stop, other = t, 0
                break
        for number in np.unique(met[:, t]):
            if int(number) in passing:
                continue
            a, b = lines[int(number) - 1][:2]
            if all(abs(float((p - tip) @ across)) <= drift + tol for p in (a, b)):
                stop, other = t, int(number)
                break
        if other is not None:
            break
    if other is None or (other == 0 and not to_outline):
        return None
    if stop <= GAP_REACH_MM * per_mm:
        # _Gaps.draw tries every gap line this far past its ends already.
        return None
    if not (mostly_lid[index] and (other <= 0 or mostly_lid[other - 1])) and not _ends_on(
            lines, {index + 1, other} | crossing, tip, along, across, 0.0, stop, per_mm):
        return None
    # The whole cut must show that prints meet on it from both sides: the
    # prints on each side end on it, at different places (_staggered). A
    # divider across one print or a collage, found in pieces where it has
    # the lid color, shows prints that end on one side only, or on both
    # sides at one place: the edges of the print with the line in it.
    if not _staggered(lines, {index + 1, other}, lid, broad, tail, tip, along, across, length,
                      float(stop), other, per_mm):
        return None
    # The strongest change in color across the line, at each step.
    block = _sample_strip(small, tip, along, across, stop, -half, half + 1)
    if block.ndim == 2:
        block = block[:, :, None]
    change = _channel_max(np.abs(block[2 * side:] - block[:-2 * side]))
    offsets = np.arange(-near, near + 1)
    change = change[offsets + half - side]
    best = change.argmax(axis=0)
    # A sharp edge gives the same change at every offset within
    # CUT_EDGE_SIDE_MM of it: the edge lies in the middle of those, on
    # whichever side of the line the walk looks from.
    last = len(offsets) - 1 - change[::-1].argmax(axis=0)
    place = (offsets[best] + offsets[last]) / 2.0
    strong = change[best, np.arange(stop)] >= GAP_SEAM_MIN_LEVELS
    shown = on_lid[:stop].copy()
    at = np.flatnonzero(strong)
    fit = _fit_line(at + 0.5, place[at].astype(np.float64), tol)
    if (fit is not None and max(abs(fit[0]), abs(fit[0] + fit[1] * stop)) <= drift
            and abs(fit[0]) <= GAP_SAME_MM * per_mm
            and abs(fit[1]) <= math.tan(math.radians(CUT_EDGE_MAX_DEGREES))):
        shown[at[fit[2]]] = True
    else:
        fit = None
    if shown.mean() < CUT_EDGE_SHARE:
        return None
    # At the far end, where the paper edge was measured. A line on the
    # same straight line is drawn on to meet it (see _Gaps.draw); its own
    # end may lie a little off, where its measured angle is a little off.
    shift = 0.0 if fit is None else fit[0] + fit[1] * stop
    if other != 0:
        # The cut meets the other line, or ends in the crossing gap.
        return tip + stop * along + shift * across
    if not _outline_turns(lid, tip + stop * along, along, across, per_mm):
        return None
    return tip + stop * along + shift * across


def _staggered(lines: list, skip: set[int], lid: np.ndarray, broad: np.ndarray, tail: np.ndarray,
               tip: np.ndarray, along: np.ndarray, across: np.ndarray, length: float, stop: float,
               other: int, per_mm: float) -> bool:
    """True when prints on both sides of a cut end on it, at different places.

    The cut runs from tail through tip to tip + stop * along. Where two
    columns of prints touch, each column shows where its own prints end:
    a gap line between two of its prints ends on the cut from that side,
    or the outline turns where a print ends at the open lid (see
    _outline_turns), or a gap crosses the cut where it ends. The prints of
    the two columns end at different places unless their gaps line up.
    A line in one picture shows prints that end on one side only, or on
    both sides at one place, where the print with the line in it has its
    own edges: the line runs from one side of that print to the other.

    A gap line counts when it lies at GAP_CROSS_MIN_DEGREES or more to
    the cut and one of its ends lies on it, within the GAP_FOLLOW_DRIFT_MM
    a gap may drift (and the SHADOW_MAX_MM of an edge and its shadow), and
    not where the line walked from starts. skip: the numbers (from 1) of
    the lines that do not count. other: -1 when a gap crosses at the far
    end, 0 when the cut ends at the open lid, else the number of the line
    there. The places must lie further apart than that drift. A gap
    that crosses the far end counts for neither side: the edges of a print
    with a line in it can cross there.
    """
    reach = GAP_FOLLOW_DRIFT_MM * per_mm + max(1.0, SHADOW_MAX_MM * per_mm)
    slant = math.sin(math.radians(GAP_CROSS_MIN_DEGREES))
    ends: dict[int, list[float]] = {-1: [], 1: []}
    for number, (a, b) in enumerate(lines, start=1):
        if number in skip:
            continue
        span = float(np.linalg.norm(b - a))
        da, db = float((a - tip) @ across), float((b - tip) @ across)
        if span < 1.0 or abs(da - db) < slant * span:
            continue
        for end, d, far in ((a, da, db), (b, db, da)):
            place = float((end - tip) @ along)
            if abs(d) <= reach < abs(far) and -length + 2 * reach <= place <= stop + reach:
                ends[1 if far > 0 else -1].append(place)
    if other == 0:
        side = _turn_side(lid, tip + stop * along, along, across, per_mm)
        if side:
            ends[side].append(stop)
    if _starts_at_turn(lid, broad, tail, along, across, per_mm):
        for t in range(int(math.ceil(reach)) + 1):
            x, y = np.floor(tail - t * along).astype(int)
            if 0 <= x < lid.shape[1] and 0 <= y < lid.shape[0] and broad[y, x]:
                side = _turn_side(lid, tail - t * along, -along, across, per_mm)
                if side:
                    ends[side].append(-length)
                break
    return any(abs(p - q) > reach for p in ends[-1] for q in ends[1])


def _turn_side(lid: np.ndarray, end: np.ndarray, along: np.ndarray, across: np.ndarray,
               per_mm: float) -> int:
    """The side (sign along across) on which the print ends where the outline
    turns at end (see _outline_turns), or 0 when it does not turn there."""
    h, w = lid.shape
    m = int(round(CUT_CORNER_MM * per_mm))
    looks = []
    for sign in (-1.0, 1.0):
        seen = []
        for depth in (0.25, 0.5):
            for t in range(-m, m + 1):
                x, y = np.floor(end + t * along + sign * depth * GAP_MAX_MM * per_mm
                                * across).astype(int)
                if not (0 <= x < w and 0 <= y < h):
                    return 0
                seen.append(bool(lid[y, x]))
        looks.append(seen)
    for i, sign in ((0, -1), (1, 1)):
        if looks[i][-1] and not any(looks[1 - i]):
            return sign
    return 0


def _starts_at_turn(lid: np.ndarray, broad: np.ndarray, tail: np.ndarray, along: np.ndarray,
                    across: np.ndarray, per_mm: float) -> bool:
    """True when a gap line that runs along from tail starts where the
    outline of the prints turns, as a wedge of lid between two prints that
    touch opens onto the lid beside a corner of one of them.

    The open lid is looked for behind tail, within the GAP_FOLLOW_DRIFT_MM
    a gap may drift (and the SHADOW_MAX_MM of an edge and its shadow);
    there the outline must turn (see _outline_turns).
    """
    h, w = lid.shape
    reach = GAP_FOLLOW_DRIFT_MM * per_mm + max(1.0, SHADOW_MAX_MM * per_mm)
    for t in range(int(math.ceil(reach)) + 1):
        x, y = np.floor(tail - t * along).astype(int)
        if not (0 <= x < w and 0 <= y < h):
            return False
        if broad[y, x]:
            return _outline_turns(lid, tail - t * along, -along, across, per_mm)
    return False


def _outline_turns(lid: np.ndarray, end: np.ndarray, along: np.ndarray, across: np.ndarray,
                   per_mm: float) -> bool:
    """True when the outline of the prints turns where a cut meets the open lid.

    end: where the cut, running along, meets the open lid. Just past end
    the lid shows on one side of the cut, and on the other side the paper
    goes on, with no lid across it from CUT_CORNER_MM before end to
    CUT_CORNER_MM past it, a quarter and a half of GAP_MAX_MM away from
    the cut: one print ends there and the print beside it goes on.
    Where a print only starts past a strip of lid there, it is another
    print, and the outline of the stretch is straight.
    """
    h, w = lid.shape
    m = int(round(CUT_CORNER_MM * per_mm))
    looks = []
    for sign in (-1.0, 1.0):
        seen = []
        for depth in (0.25, 0.5):
            for t in range(-m, m + 1):
                x, y = np.floor(end + t * along + sign * depth * GAP_MAX_MM * per_mm
                                * across).astype(int)
                if not (0 <= x < w and 0 <= y < h):
                    return False
                seen.append(bool(lid[y, x]))
        looks.append(seen)
    return any(looks[i][-1] and not any(looks[1 - i]) for i in (0, 1))


def _bright_line_color(small: np.ndarray, per_mm: float) -> np.ndarray | None:
    """The color of the thin straight bright lines of a scan, or None.

    On a light lid the gaps between prints are such lines: lighter than
    the pictures on both sides. Their color is a candidate for the lid
    color when the band along the scan edges does not show the lid, and
    the lid is not white either: a scan that came out dark, or a lid with
    a tint.

    A pixel is on a bright line when it is at least GAP_SEAM_MAX_LEVELS
    lighter than the pixels GAP_BRIGHT_SIDE_MM to both sides of it, across
    or down, and lies on a straight run of such pixels (GAP_RUN_MM). The
    color returned is that of the most common brightness among them, in
    steps of GAP_BRIGHT_BIN_LEVELS.
    """
    gray = _channel_mean(small)
    lines = np.zeros(gray.shape, bool)
    for side_mm in GAP_BRIGHT_SIDE_MM:
        k = max(2, int(round(side_mm * per_mm)))
        for axis in (0, 1):
            g = gray if axis == 0 else gray.T
            ridge = np.zeros(g.shape, bool)
            ridge[k:-k] = (g[k:-k] - np.maximum(g[:-2 * k], g[2 * k:])) >= GAP_SEAM_MAX_LEVELS
            ridge = ridge if axis == 0 else ridge.T
            lines |= _on_straight_runs(ridge, GAP_RUN_MM * per_mm, across=axis == 0,
                                       down=axis == 1)
    # Bright lines are few. Too few are no evidence.
    if int(lines.sum()) < GAP_MIN_LENGTH_INCHES * per_mm * MM_PER_INCH:
        return None
    # Lines in pictures have every color. The gaps all have one, so the
    # most common brightness among the lines is the lid's.
    colors = small[lines]
    levels = colors.mean(axis=1)
    counts = np.bincount((levels / GAP_BRIGHT_BIN_LEVELS).astype(int))
    smooth = np.convolve(counts, np.ones(3), mode="same")
    level = (int(np.argmax(smooth)) + 0.5) * GAP_BRIGHT_BIN_LEVELS
    near = np.abs(levels - level) <= 1.5 * GAP_BRIGHT_BIN_LEVELS
    return np.median(colors[near], axis=0).astype(np.float32)


def _center_in_lid(thin: np.ndarray, start: np.ndarray,
                   end: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a proposed line to the midpoint of a narrow, continuous lid strip."""
    length = float(np.linalg.norm(end - start))
    if length < 2:
        return None
    direction = (end - start) / length
    normal = np.array([-direction[1], direction[0]])
    along = np.arange(length)
    offsets = np.arange(-GAP_OFFSET_PX, GAP_OFFSET_PX + 1)
    centers = start + along[:, None] * direction
    x = np.floor(centers[:, 0, None] + offsets * normal[0]).astype(int)
    y = np.floor(centers[:, 1, None] + offsets * normal[1]).astype(int)
    h, w = thin.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    strip = thin[y.clip(0, h - 1), x.clip(0, w - 1)] & inside
    left = strip.argmax(axis=1)
    right = len(offsets) - 1 - strip[:, ::-1].argmax(axis=1)
    # Require exactly one bounded run per cross-section. Unrelated lid
    # specks or open lid beside a seam give no reliable strip midpoint.
    bounded = (left > 0) & (right < len(offsets) - 1) & (strip.sum(axis=1) == right - left + 1)
    if bounded.mean() < GAP_EVEN_SHARE:
        return None
    middle = (offsets[left[bounded]] + offsets[right[bounded]]) / 2.0
    slope, intercept = np.polyfit(along[bounded], middle, 1)
    return start + intercept * normal, end + (intercept + slope * length) * normal


def _gap_is_even(lid: np.ndarray, small: np.ndarray, start: np.ndarray, end: np.ndarray,
                 per_mm: float) -> bool:
    """True when a gap line shows lid between two straight edges.

    lid: all pixels of the lid color. small: the copy of the scan they come
    from. The gap between two prints is a strip of lid between two paper
    edges. Along it, the width of the strip changes evenly (it is a wedge
    when the prints are not parallel), and the lid has one color. A bright
    streak in a picture, such as sunlight on water, has ragged sides.

    The positions of both edges and their separation are measured at each
    pixel along the line. At least GAP_EVEN_SHARE must be bounded on both
    sides within GAP_MAX_MM. On those samples, each measurement must lie
    within GAP_EVEN_WIDTH_MM of a straight fit (as a median, with one fit
    for each stretch about as long as a print side). The lid in the middle
    must lie within GAP_EVEN_LEVELS of its usual color (as a median).
    """
    h, w = lid.shape
    length = float(np.linalg.norm(end - start))
    if length < 8.0:
        return False
    direction = (end - start) / length
    across = np.array([-direction[1], direction[0]])
    reach = int(round(GAP_MAX_MM * per_mm / 2.0))
    along = np.arange(0.0, length)
    offsets = np.arange(-reach, reach + 1)
    x = start[0] + along[None, :] * direction[0] + offsets[:, None] * across[0]
    y = start[1] + along[None, :] * direction[1] + offsets[:, None] * across[1]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    ix, iy = ix.clip(0, w - 1), iy.clip(0, h - 1)
    on_lid = lid[iy, ix] & inside
    # The lid run through the middle of each column: count outward from the
    # middle until the first pixel that is not lid.
    middle = on_lid[reach - 1:reach + 2].any(axis=0)
    up = np.cumprod(on_lid[reach::-1] | (np.arange(reach + 1) < 2)[:, None], axis=0).sum(axis=0)
    down = np.cumprod(on_lid[reach:] | (np.arange(reach + 1) < 2)[:, None], axis=0).sum(axis=0)
    closed = middle & (up <= reach) & (down <= reach)
    if closed.mean() < GAP_EVEN_SHARE:
        return False
    # A winding stripe can have constant width. Each paper edge must
    # follow a straight line too, and the two slopes may form a wedge.
    measurements = np.column_stack((up, down, up + down))
    # A long line runs past several prints, each with its own tilt. So the
    # straight fit is made piece by piece, each about one print side long.
    pieces = max(1, int(round(length / (GAP_MIN_LENGTH_INCHES * per_mm * MM_PER_INCH))))
    off = []
    for part in np.array_split(np.arange(len(along)), pieces):
        part = part[closed[part]]
        if len(part) >= 8:
            slope, intercept = np.polyfit(along[part], measurements[part], 1)
            fitted = along[part, None] * slope + intercept
            off.append(np.abs(measurements[part] - fitted))
    if not off:
        return False
    wobble = float(np.median(np.concatenate(off), axis=0).max())
    colors = small[iy[reach], ix[reach]][on_lid[reach]]
    if len(colors) < 8:
        return False
    uneven = float(np.median(np.abs(colors - np.median(colors, axis=0)[None, :]).max(axis=1)))
    return wobble <= GAP_EVEN_WIDTH_MM * per_mm and uneven <= GAP_EVEN_LEVELS


def _gap_lid_core(thin: np.ndarray, lid: np.ndarray, even_lines, per_mm: float) -> np.ndarray:
    """Pixels inside a measured lid strip and clear of either paper edge's shadow."""
    h, w = thin.shape
    core = np.zeros((h, w), bool)
    reach = int(round(GAP_MAX_MM * per_mm / 2.0))
    offsets = np.arange(-reach, reach + 1)
    for start, end in even_lines:
        length = float(np.linalg.norm(end - start))
        direction = (end - start) / length
        normal = np.array([-direction[1], direction[0]])
        centers = start + np.arange(length)[:, None] * direction
        x = np.floor(centers[:, 0, None] + offsets * normal[0]).astype(int)
        y = np.floor(centers[:, 1, None] + offsets * normal[1]).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        on_lid = thin[y, x] & inside
        # Follow only the continuous strip through the proposed line or
        # one pixel beside it. Nearby lid-colored picture details can
        # otherwise bias the estimate.
        seed = np.select([on_lid[:, reach], on_lid[:, reach - 1], on_lid[:, reach + 1]],
                         [0, -1, 1], default=0)
        lo = np.where((offsets < seed[:, None]) & ~on_lid, offsets, -reach - 1).max(axis=1)
        hi = np.where((offsets > seed[:, None]) & ~on_lid, offsets, reach + 1).min(axis=1)
        bounded = on_lid[np.arange(len(seed)), reach + seed] & (lo >= -reach) & (hi <= reach)
        strip = bounded[:, None] & (offsets > lo[:, None]) & (offsets < hi[:, None])
        core[y[strip], x[strip]] = True
    if core.any():
        distance = cv2.distanceTransform(lid.astype(np.uint8), cv2.DIST_L2, 5)
        core &= distance > SHADOW_MAX_MM * per_mm
    return core


def _corner_openings(strip: np.ndarray, per_mm: float, outward: int) -> list[np.ndarray]:
    """Tips of exposed lid that fans out to both sides of a seam.

    strip: the exposed lid, one row for each offset across the seam. The
    tip of an opening is where the lid between two paper corners closes:
    toward the seam (against `outward`) no lid touches it. From there both
    paper edges must move away from the tip row, each by two pixels or more
    before the lid reaches the edge of the strip on its side. Toward the
    seam the papers touch: as far as the lid was followed outward, no lid
    lies beside the tip row on that side. A straight stripe, one slanting
    edge, a line of lid color that meets the lid along a straight paper
    edge, or a speck of lid color in an uneven lid does not pass.

    Returns (column, row, half width of the lid at the tip), in strip
    pixels, for each tip.
    """
    height, width = strip.shape
    lid = strip.astype(bool)
    edges = np.diff(np.pad(lid.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    # Transpose before nonzero so each lower edge pairs with the upper
    # edge of the same run in that column.
    xs, tops = np.nonzero(edges.T == 1)
    bottoms = np.nonzero(edges.T == -1)[1]
    runs: dict[int, list[tuple[int, int]]] = {}
    for x, top, bottom in zip(xs.tolist(), tops.tolist(), bottoms.tolist()):
        runs.setdefault(x, []).append((top, bottom))
    tips = []
    for x, top, bottom in zip(xs.tolist(), tops.tolist(), bottoms.tolist()):
        back = x - outward
        if (top == 0 or bottom == height or not 0 <= back < width
                or lid[max(0, top - 1):bottom + 1, back].any()):
            continue
        middle = (top + bottom) / 2.0
        # Follow the lid outward. Each paper edge is measured until the lid
        # reaches the edge of the strip on its side. A rounded corner that
        # fits into the strip, with a radius of at most its half height,
        # has opened fully that far from where it touches the seam.
        ups, downs, low, high, column = [], [], top, bottom, x
        up_open = down_open = True
        while (0 <= column < width and abs(column - x) <= height // 2
               and (up_open or down_open)):
            touching = [run for run in runs.get(column, ()) if run[0] <= high and run[1] >= low]
            if not touching:
                break
            low, high = min(run[0] for run in touching), max(run[1] for run in touching)
            up_open = up_open and low > 0
            down_open = down_open and high < height
            if up_open:
                ups.append(middle - low)
            if down_open:
                downs.append(high - middle)
            column += outward
        # Each paper edge is found to a pixel. An edge that moved two
        # pixels or more away from the tip row has bent away from the seam.
        if not (ups and downs and min(max(ups) - ups[0], max(downs) - downs[0]) >= 2):
            continue
        # Toward the seam the two papers touch: as far as the lid was
        # followed outward, no lid lies beside the tip row on that side.
        length = abs(column - x)
        behind = x - outward * np.arange(1, length + 1)
        behind = behind[(behind >= 0) & (behind < width)]
        if len(behind) < length or lid[max(0, top - 1):bottom + 1, behind].any():
            continue
        tips.append((length, np.array([x + .5, middle, (bottom - top) / 2.0])))
    # Several tips of one opening, such as a seam of lid color broken into
    # pieces before the opening: keep the one nearest the seam.
    tips.sort(key=lambda tip: outward * tip[1][0])
    kept: list[tuple[int, np.ndarray]] = []
    for length, tip in tips:
        if not any(abs(tip[0] - other[0]) <= other_length and abs(tip[1] - other[1]) <= other[2] + 1
                   for other_length, other in kept):
            kept.append((length, tip))
    return sorted((tip for _, tip in kept), key=lambda tip: tip[0])


def _fit_seam_between(pixels: np.ndarray, a: np.ndarray, b: np.ndarray, per_mm: float,
                      slack: float, reach: int,
                      lid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit a straight approximation to the ridge or color step between two openings.

    slack: how far, in pixels, the seam may lie from the straight line
    through the tips a and b, as measured at the tips. reach: the half width
    in pixels of the strip in which the openings were found. The lines
    parallel to the seam in that strip show how often the pictures alone
    look like a seam. lid: the pixels of lid color, or None. Where the
    line crosses lid, such as the small patch where the corners of four
    prints meet, the prints are apart as well.
    """
    span = float(np.linalg.norm(b - a))
    direction = (b - a) / span
    normal = np.array([-direction[1], direction[0]])
    step = max(1, round(0.4 * per_mm))
    # A color step reaches its full contrast over step rows to either side
    # of it, so its strongest row may lie that far from it.
    window = int(np.ceil(slack)) + step
    # The paper edges along the seam can cast a shadow up to SHADOW_MAX_MM
    # wide. Rows further out than that show only the pictures.
    clear = window + step + int(np.ceil(SHADOW_MAX_MM * per_mm))
    extent = max(reach, clear + 2 * window + 1)
    strip = _sample_strip(pixels, a, direction, normal, int(span), -extent - step,
                          extent + step + 1)
    if strip is None:
        return None
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    before, middle, after = strip[:-2 * step], strip[step:-step], strip[2 * step:]
    ridge = np.abs(middle - (before + after) / 2)
    contrast = np.maximum(ridge, np.abs(before - after) / 2).max(axis=2)
    rows = np.arange(-extent, extent + 1)
    # The pictures beside the seam, per column: the rows of the strip that
    # neither the seam, its ridge measure nor its shadow reach.
    texture = np.median(contrast[np.abs(rows) > clear], axis=0)
    threshold = np.maximum(SEAM_PEAK_LEVELS, SEAM_PEAK_FACTOR * texture)

    if lid is None:
        on_lid = np.zeros_like(contrast, dtype=bool)
    else:
        on_lid = _sample_strip(lid.astype(np.uint8), a, direction, normal, int(span), -extent,
                               extent + 1, cv2.INTER_NEAREST, border_value=0).astype(bool)

    def shows(center: int):
        rows = slice(extent + center - window, extent + center + window + 1)
        near = contrast[rows]
        return near.argmax(axis=0) - window, near.max(axis=0) > threshold, on_lid[rows].any(axis=0)

    offset, good, crossed = shows(0)
    along = np.arange(len(good)) + .5
    tolerance = max(1., SEAM_FIT_TOLERANCE_MM * per_mm)
    fit = _fit_line(along[good], offset[good], tolerance)
    if fit is None:
        return None
    intercept, slope, _ = fit
    shifts = np.array([intercept, intercept + slope * span])
    if np.abs(shifts).max() > window:
        return None
    supported = (good & (np.abs(offset - intercept - slope * along) <= tolerance)) | crossed
    # How often a line of the same pictures shows a ridge or step by chance:
    # the parallel lines of the strip that lie clear of the seam.
    others = []
    center = clear + window + 1
    while center + window <= extent:
        others += [shows(side)[1] | shows(side)[2] for side in (center, -center)]
        center += 2 * window + 1
    # Evidence has to continue past the original fragment. A strong edge
    # at one end cannot compensate for an unsupported stretch at the other.
    # In each stretch twice as long as the longest break of a gap line,
    # the seam must show in more columns than chance gives, and in most of
    # the columns where chance gives nothing. Then no stretch much longer
    # than GAP_BREAK_MM lacks it.
    sections = max(1, int(round(span / (2.0 * GAP_BREAK_MM * per_mm))))
    for part in np.array_split(np.arange(len(good)), sections):
        chance = float(np.median([line[part].mean() for line in others])) if others else 0.0
        share = float(supported[part].mean())
        if share <= chance or share < chance + (1.0 - chance) / 2.0:
            return None
    shifts = np.clip(shifts, -SEAM_TIP_MM * per_mm, SEAM_TIP_MM * per_mm)
    return a + normal * shifts[0], b + normal * shifts[1]



def _anchored_seam(pixels: np.ndarray, exposed: np.ndarray, start: np.ndarray,
                   end: np.ndarray, per_mm: float,
                   lid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Extend a measured seam fragment between two opposing rounded paper corners.

    exposed: the lid that is connected to the scan border. lid: every pixel
    of lid color, or None.
    """
    length = float(np.linalg.norm(end - start))
    direction = (end - start) / length
    normal = np.array([-direction[1], direction[0]])
    h, w = exposed.shape
    bounds = (np.array([(0, 0), (w, 0), (0, h), (w, h)]) - start) @ direction
    origin = start + np.floor(bounds.min()) * direction
    # The fragment can lie as far from the seam as the gap search lets a
    # line drift. The paper edges at a tip that far off are seen against
    # the lid beyond the shadow they cast.
    reach = max(4, int(np.ceil((GAP_FOLLOW_DRIFT_MM + SHADOW_MAX_MM) * per_mm)))
    strip = _sample_strip(exposed, origin, direction, normal, int(np.ceil(np.ptp(bounds))) + 2,
                          -reach, reach + 1, cv2.INTER_NEAREST, border_value=0)
    left = _corner_openings(strip, per_mm, -1)
    right = _corner_openings(strip, per_mm, 1)
    start_x = (start - origin) @ direction
    end_x = start_x + length
    # Link a measured segment to the nearest pair of openings whose line
    # it follows. Where the fragment ends says little: the seam proposal
    # can stop many millimeters short of a tip where the seam is faint, or
    # run on past a tip through the opening and the lid beyond it. So the
    # fragment only has to overlap the stretch between the two tips; the
    # fit between the tips (_fit_seam_between) checks the whole stretch.
    pairs = []
    for a in left:
        for b in right:
            if b[0] <= a[0] or a[0] >= end_x or b[0] <= start_x:
                continue
            slope = (b[1] - a[1]) / (b[0] - a[0])
            offsets = a[1] - reach + (np.array([start_x, end_x]) - a[0]) * slope
            # The line through the tips stays inside the strip along the
            # fragment, clear of its edge by the lid at the tips.
            if np.abs(offsets).max() <= reach - max(a[2], b[2]) - 1:
                pairs.append((b[0] - a[0], a, b))
    for _, a, b in sorted(pairs, key=lambda pair: pair[0]):
        anchors = [origin + p[0] * direction + (p[1] - reach) * normal for p in (a, b)]
        line = _fit_seam_between(pixels, *anchors, per_mm, max(a[2], b[2]), reach, lid)
        if line is not None:
            return line
    return None


def _find_gaps(pixels: np.ndarray, nominal_dpi: float,
               tilts: tuple[float, ...] = (), recover: bool = False) -> _Gaps | None:
    """Find the straight gaps between prints that lie close together.

    Prints packed onto the glass leave gaps of about 1 mm, or none: too
    thin for the working copy. The prints may also cover the scan edges,
    so that the band along the edges shows a picture and not the lid.

    The gaps are looked for on a copy at GAP_DPI. A gap is a straight line
    of lid no wider than GAP_MAX_MM, or a seam where two prints lie edge to
    edge. When the band along the scan edges is not sure to show the lid,
    each color from _band_colors is tried, and the one that makes the
    longest gap lines by itself is used.

    tilts: the tilts in degrees of the regions that the first look found.
    Prints that lie at an angle have their gaps at that angle too.

    Returns None when there is no gap line.
    """
    full_h, full_w = pixels.shape[:2]
    centers = [0.0]
    for tilt in tilts:
        # Between -45 and 45: a line that runs down is found in the columns.
        tilt = (tilt + 45.0) % 90.0 - 45.0
        if all(abs(tilt - center) > GAP_SCAN_RANGE / 2.0 for center in centers):
            centers.append(tilt)
    small = _gap_copy(pixels, nominal_dpi)
    h, w = small.shape[:2]
    per_mm = nominal_dpi * w / full_w / MM_PER_INCH
    seams = _seam_pixels(pixels, nominal_dpi, (w, h))
    work = _working_copy(pixels, nominal_dpi)
    k = int(round(2.0 * GAP_MAX_MM * per_mm)) | 1
    min_len = GAP_MIN_LENGTH_INCHES * per_mm * MM_PER_INCH
    break_len, same = GAP_BREAK_MM * per_mm, GAP_SAME_MM * per_mm
    thins, lids = [], []
    lid_slope = None
    bare = None
    shade = None
    work_dpi = _work_dpi(nominal_dpi)
    measured = _lid_band(work, work_dpi)
    bg, spread, band = measured
    # A white lid is light in every channel. A blue sky is not.
    light = float(bg.min()) >= DARK_BACKGROUND_LEVEL
    if light and spread <= LID_SLOW_MAX_SPREAD and _band_keeps_hue(work, band, bg, work_dpi):
        # A light band that is even apart from a slow change of brightness
        # is a white lid with a weaker lamp toward one side.
        measured = (bg, min(spread, _band_noise(work, band, work_dpi)), band)
    colors, is_background = _band_colors(work, work_dpi, measured)
    if is_background and light:
        # The band shows the lid. The lid may be darker toward one side or
        # around the prints, so each pixel is compared with the lid level
        # at its own place: the slow change of the lid is taken out of the
        # copy (see _lid_surface).
        slow = _lid_surface(work, bg, spread, band, work_dpi)[0] - bg[None, None, :]
        slow = cv2.resize(slow, (w, h), interpolation=cv2.INTER_LINEAR)
        small = small - slow.reshape(h, w, -1)
    # The color of the bright lines, when it is a candidate, is the last
    # one. The lid is the lightest surface of a scan, and close to gray. A
    # bright line color further from gray than two lid colors may differ
    # (LID_GROUP_LEVELS) and darker than a color already seen (other than
    # the default white level) by more than GAP_LID_TOLERANCE, such as the
    # pink of a striped blind next to a lid strip along a scan edge, then
    # only counts with lines that cross the scan. A warm lid in the shade
    # of the prints beside it, a gray line, or a paper-white collage
    # divider is weighed as before.
    from_lines = None
    if not is_background:
        seen = [color for color in colors
                if np.abs(color - GAP_WHITE_LID_LEVEL).max() > 0.0]
        bright = _bright_line_color(small, per_mm)
        if (bright is not None and float(bright.mean()) >= DARK_BACKGROUND_LEVEL
                and all(np.abs(bright - color).max() > GAP_LID_TOLERANCE / 2.0
                        for color in colors)):
            colors.append(bright)
            if recover and _tint(bright) > LID_GROUP_LEVELS and any(
                    float(color.mean() - bright.mean()) > GAP_LID_TOLERANCE for color in seen):
                from_lines = len(colors) - 1
    for color in colors:
        lid = (_channel_max(np.abs(small - color[None, None, :])) <= GAP_LID_TOLERANCE)
        lids.append(lid)
        # Lid in strips narrower than a gap may be: less than half of what
        # lies around it, twice GAP_MAX_MM wide, is lid. The open lid around
        # the prints, and a pale sky or a dark night in a picture, are wider.
        thins.append(_on_straight_runs(lid & (cv2.blur(lid.astype(np.float32), (k, k)) < 0.5),
                                       GAP_RUN_MM * per_mm))
    thin, all_lid, other_lid = thins[0], lids[0], False
    if not is_background:
        # The lid is the color that makes the longest gap lines by itself,
        # without seams.
        no_seams = (np.zeros((h, w), bool), np.zeros((h, w), bool))
        lengths = []
        edge = GAP_CROSS_BORDER_MM * per_mm
        background, spread, _ = measured
        # A band as even as a bare lid along all four scan edges is lid
        # (see _band_colors). One smooth picture along three edges is not:
        # gaps of another hue, closer to gray than the band, may replace
        # it, as the white lid shows between prints with a pale sky. A
        # color of the same hue, only darker or lighter, is the lid under a
        # shadow such as the one along the glass edge, and a color further
        # from gray, such as the cream border of a print that runs off the
        # glass, is paper. With either the band stays the lid.
        four_sides = _on_four_sides(measured[2])

        def gap_length(color: np.ndarray, mask: np.ndarray,
                       only_lines: bool = False) -> tuple[float, list]:
            """Length of the gap lines that a lid color makes by itself, and the lines.

            only_lines: True for the color of the bright lines when the band
            showed an even color of its own. That color was seen at a scan
            edge, and the bright lines may all lie in one picture, such as
            a striped blind or a fence. Only lines that cross from one scan
            border to another then count for it, as against an even band.
            """
            replaces_even_band = only_lines or (
                spread <= GAP_BAND_SURE_SPREAD
                and np.abs(color - background).max() > GAP_LID_TOLERANCE / 2.0
                and (four_sides
                     or _hue_apart(background, color) <= LID_GROUP_LEVELS
                     or _tint(color) >= _tint(background)))
            places = _line_proposals(mask, mask, centers, min_len, break_len, same)
            total = 0.0
            counted = []
            for start, end, _ in _gap_lines(mask, no_seams, per_mm, places[:GAP_LID_PLACES]):
                # A line along one scan border may be an outer lid strip
                # or a scanner bar. A gap that crosses the bed can end at
                # two different borders when the prints fill the scan.
                x0, y0 = start
                x1, y1 = end
                if (max(x0, x1) < edge or min(x0, x1) > w - edge
                        or max(y0, y1) < edge or min(y0, y1) > h - edge):
                    continue
                # A smooth band is already positive evidence for the lid.
                # An isolated line inside a print cannot overturn it. A
                # separator reaching two scan borders can, even when a
                # smooth print fills most of the perimeter.
                if replaces_even_band and any(min(x, y, w - x, h - y) > edge for x, y in (start, end)):
                    continue
                total += float(np.linalg.norm(end - start))
                counted.append((start, end))
            return total, counted

        found = [gap_length(color, mask, index == from_lines)
                 for index, (color, mask) in enumerate(zip(colors, thins))]
        lengths = [total for total, _ in found]
        best = int(np.argmax(lengths))
        thin, all_lid = thins[best], lids[best]
        if found[best][1]:
            # Prints that cover three scan edges can leave a strip of bare
            # lid along the fourth (_edge_lid_strips). The gaps of the color
            # are then the same lid, or the lid in shade, which keeps its
            # hue and is darker. A strip of that hue, not darker than the
            # gaps by more than two lid colors may differ, is the lid.
            strips = [(mask, color) for mask, color in _edge_lid_strips(small, per_mm)
                      if _hue_apart(color, colors[best]) <= LID_GROUP_LEVELS
                      and float(color.mean()) >= float(colors[best].mean()) - LID_GROUP_LEVELS]
            if strips:
                # Strips of more than one hue: the one closest to the hue of
                # the gaps is the lid, and a strip of another hue, such as a
                # pale sky beside the lid strip, is not.
                closest = min(strips, key=lambda strip: _hue_apart(strip[1], colors[best]))[1]
                bare = np.zeros((h, w), bool)
                for mask, color in strips:
                    if _hue_apart(color, closest) <= LID_GROUP_LEVELS / 2.0:
                        bare |= mask
                # The lid next to a paper edge lies in its shadow, and the
                # narrow end of a wedge of lid holds shadow only. Only the
                # strip further than SHADOW_MAX_MM from the paper shows how
                # the lid level changes across the scan. The lid beyond the
                # strip is not followed: a pale picture can have the lid
                # color and touch it.
                near = (np.abs(small - closest).max(axis=-1) <= GAP_LID_TOLERANCE)
                open_lid = bare & (cv2.distanceTransform(near.astype(np.uint8), cv2.DIST_L2, 5)
                                   > SHADOW_MAX_MM * per_mm)
        if (float(colors[best].min()) >= DARK_BACKGROUND_LEVEL
                and _tint(colors[best]) <= LID_GROUP_LEVELS and found[best][1]):
            # The band shows no even lid, so the slow change of the lid
            # was not taken out of the copy above. A lid that gets darker
            # toward one side then leaves the color of the gaps there, and
            # the gap lines stop short of that side. A plane through the
            # lid follows the change (_band_plane). It is fitted on bare
            # lid only: a lid strip along a scan edge, more than
            # SHADOW_MAX_MM from the paper, and the middle of the gap lines
            # that are even strips of lid between two paper edges, clear of
            # the shadow of either edge (_gap_lid_core). The narrow end of
            # a wedge between two prints holds shadow only, and a light
            # stripe in a picture is not bounded by two straight edges or
            # is too narrow to have such a middle. The plane is used when
            # it changes the lid level by more than two lid colors may
            # differ (LID_GROUP_LEVELS, see below). The scanner
            # sets its white on a white strip, so a white lid comes out
            # close to gray, and a gap color further from gray than two lid
            # colors may differ is a picture. A weaker lamp scales the lid
            # color and keeps its hue, so a plane whose color changes hue
            # across the scan follows a picture, such as a pale sky beside
            # a gap, and is not used.
            even_counted = [(start, end) for start, end in found[best][1]
                            if _gap_is_even(all_lid, small, start, end, per_mm)]
            used = _gap_lid_core(thin, all_lid, even_counted, per_mm)
            inside = bool(used.any())
            if bare is not None:
                used = used | open_lid
            bare_found = bool(used.any())
            if bare_found:
                # The fit starts from the lid on those pixels: the gap color
                # can be the lid in shade. A lid stretch about as long as a
                # print side shows a tilt.
                plane = _band_plane(small, used, np.median(small[used], axis=0),
                                    GAP_MIN_LENGTH_INCHES * MM_PER_INCH * per_mm)
            else:
                # No bare lid shows: no gap is even, often because the lid
                # leaves the gap color on its darker side. The lid on the
                # gap lines is then all there is to fit on.
                on_lines = np.zeros((h, w), np.uint8)
                for start, end in found[best][1]:
                    cv2.line(on_lines, (int(round(start[0])), int(round(start[1]))),
                             (int(round(end[0])), int(round(end[1]))), 1, k)
                used = thin & (on_lines > 0)
                plane = _band_plane(small, used, colors[best]) if used.any() else None
            if plane is not None:
                if bare_found:
                    # Beyond the bare lid, the tilt is not known: the plane
                    # keeps the level of the nearest bare lid there.
                    plane = np.clip(plane, plane[used].min(axis=0), plane[used].max(axis=0))
                # Only the change across the scan: the level on the lines
                # stays as it is.
                slow = plane - np.median(plane[used], axis=0)[None, None, :]
                corners = [plane[y, x] for y in (0, h - 1) for x in (0, w - 1)]
                same_hue = all(_hue_apart(colors[best], corner) <= LID_GROUP_LEVELS
                               for corner in corners)
                if inside:
                    # The lid between prints shows how the lid changes
                    # inside the scan: the plane is used when it changes
                    # there by more than two lid colors may differ.
                    change = float((plane[used].max(axis=0) - plane[used].min(axis=0)).max())
                elif bare_found:
                    # A strip along one scan edge only shows the lid at that
                    # edge, and the plane carries its change across the
                    # whole scan: it must then move the lid by that much on
                    # one side of its middle level.
                    change = float(np.abs(slow).max())
                elif all(float((corner - colors[best]).max()) <= LID_GROUP_LEVELS / 2.0
                         for corner in corners):
                    # On the gap lines, the lid in the wedge between two
                    # tilted prints is in shade, and a picture beside a
                    # narrow gap can pass for lid. A weaker lamp only darkens
                    # the lid, and a plane that is lighter than the gap
                    # color somewhere by more than half of LID_GROUP_LEVELS
                    # follows the pictures.
                    change = float(np.abs(slow).max())
                else:
                    change = 0.0
                if same_hue and change > LID_GROUP_LEVELS:
                    flat = small - slow
                    lid_again = (np.abs(flat - colors[best][None, None, :]).max(axis=2)
                                 <= GAP_LID_TOLERANCE)
                    thin_again = _on_straight_runs(
                        lid_again & (cv2.blur(lid_again.astype(np.float32), (k, k)) < 0.5),
                        GAP_RUN_MM * per_mm)
                    lid_slope, small, all_lid, thin = slow, flat, lid_again, thin_again
        other_lid = lengths[best] > 0.0 and (
            spread > GAP_BAND_SURE_SPREAD
            or np.abs(colors[best] - background).max() > GAP_LID_TOLERANCE / 2.0)
    proposals = _line_proposals(thin | seams[0] | seams[1], thin, centers, min_len, break_len,
                                same)
    lines = _gap_lines(thin, seams, per_mm, proposals)
    if not lines:
        return None
    scale = np.array([full_w / w, full_h / h])
    segments = []
    even_lines = []
    for start, end, on_lid in lines:
        mostly_lid = on_lid >= 0.5 * float(np.linalg.norm(end - start))
        even = _gap_is_even(all_lid, small, start, end, per_mm)
        if not (mostly_lid and even):
            # The coarse seam proposal can drift from one side of a
            # hairline gap to the other. Use its measured center only
            # when the paper edges there pass the same straightness test.
            centered = _center_in_lid(thin, start, end)
            if centered is not None and _gap_is_even(all_lid, small, *centered, per_mm):
                start, end = centered
                mostly_lid = even = True
        segments.append((start * scale, end * scale, mostly_lid, even))
        if even:
            even_lines.append((start, end))
    lid, spread = _gap_lid_color(small, thin, all_lid, even_lines, lines, per_mm, other_lid)
    if (not other_lid and not is_background and lid is not None
            and _hue_apart(lid, measured[0]) > LID_GROUP_LEVELS
            and _tint(lid) < _tint(measured[0])):
        # The band is no even lid along all four scan edges, and the gaps
        # show another color than the band, closer to gray. A shadow or a
        # weaker lamp makes the lid darker and keeps its color, so the band
        # is a picture along the scan edges, such as a pale sky. A color
        # further from gray than the band is no lid either: lines through
        # a blue sky in a print on a white lid, or the cream border of a
        # print, have it.
        other_lid = True
        lid, spread = _gap_lid_color(small, thin, all_lid, even_lines, lines, per_mm, True)
    if (other_lid and bare is not None
            and not _gap_lid_core(thin, all_lid, even_lines, per_mm).any()):
        # No gap shows lid clear of the shadows of its paper edges, so the
        # gaps give the lid in shade. The strip of bare lid along a scan
        # edge gives the lid itself.
        shade = (lid, spread)
        on_strip = small[bare]
        lid = np.median(on_strip, axis=0)
        spread = 1.4826 * float(np.median(np.abs(on_strip - lid[None, :]).max(axis=1)))
    # Rounded corners leave tiny openings onto the exposed scanner lid.
    # Only investigate seams, and keep already verified strips as measured.
    fragments = [(a / scale, b / scale) for a, b, mostly_lid, even in segments
                 if not mostly_lid and not even and np.linalg.norm((b - a) / scale) >= min_len]
    anchored = []
    if fragments and lid is not None:
        lid_pixels = (np.abs(small - lid).max(axis=2) <= GAP_LID_TOLERANCE).astype(np.uint8)
        count, labels = cv2.connectedComponents(lid_pixels, connectivity=8)
        outside = np.zeros(count, np.uint8)
        outside[np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))] = 1
        outside[0] = 0
        exposed = outside[labels]
        for start, end in fragments:
            joined = _anchored_seam(small, exposed, start, end, per_mm, lid_pixels)
            if joined is not None:
                a, b = joined
                anchored.append((a * scale, b * scale))
                segments.append((a * scale, b * scale, False, False))
    on_lines = [(a / scale, b / scale, mostly_lid) for a, b, mostly_lid, _ in segments]
    continued = set()
    narrow = (all_lid | thin) & ~(all_lid & ~thin)
    walks = _continued_cuts(small, all_lid | thin, all_lid & ~thin, on_lines, per_mm) if recover else []
    for a, b in walks:
        continued.add(len(segments))
        # A stretch that is mostly narrow lid, such as the end of a gap that
        # the gap line stopped short of, counts as lid like any gap line.
        span = float(np.linalg.norm(b - a))
        on = _sample_strip(narrow.astype(np.uint8), a, (b - a) / max(span, 1e-6),
                           np.array([-(b - a)[1], (b - a)[0]]) / max(span, 1e-6),
                           max(1, int(span)), -1, 2, cv2.INTER_NEAREST).any(axis=0)
        segments.append((a * scale, b * scale, bool(on.mean() >= 0.5), False))
    gaps = _Gaps(segments, lid, spread, thin, per_mm, other_lid and lid is not None,
                 all_lid & ~thin)
    gaps.recover = recover
    gaps.continued = continued
    gaps.anchored = anchored
    gaps.slope = lid_slope
    gaps.bare = bare if other_lid else None
    gaps.shade = shade if other_lid else None
    return gaps


def _facing_ends(a: PhotoBox, b: PhotoBox):
    """Where box b lies next to box a.

    Returns (outward, along, ends). outward points from a to b, at a right
    angle to the side of a that faces b. along runs along that side. ends
    holds, for both ends of that side, (the corner of a, the corner of b
    on the side of b that faces a, sign): sign is -1.0 at the end where
    along starts and 1.0 at the other end.
    """
    corners = b.corners()
    best = None
    for middle, along, inward, length in _side_frames(a.center, a.width, a.height, a.angle):
        depth = (corners - middle) @ -inward
        if best is None or depth.min() > best[0]:
            best = (float(depth.min()), middle, along, -inward, length, depth)
    _, middle, along, outward, length, depth = best
    facing = corners[np.argsort(depth)[:2]]
    facing = facing[np.argsort((facing - middle) @ along)]
    own = (middle - along * (length / 2.0), middle + along * (length / 2.0))
    return outward, along, [(own[0], facing[0], -1.0), (own[1], facing[1], 1.0)]


def _end_curve(pixels: np.ndarray, start: np.ndarray, across: np.ndarray, outward: np.ndarray,
               columns: int, inside: int, outside: int) -> np.ndarray | None:
    """Brightness at each distance from a stretch of the outline of a region.

    The stretch starts at start and is `columns` pixels long in the
    direction across. Row i of the result lies i - inside (+ 0.5) pixels
    outside the outline: the mean of the middle half of the values over
    the stretch, 0..255. A speck does not show in it, and it is not
    rounded to whole levels as the median of an 8-bit scan is.
    """
    strip = _end_block(pixels, start, across, outward, columns, inside, outside)
    return None if strip is None else _middle_mean(strip)


def _middle_mean(block: np.ndarray) -> np.ndarray:
    """For each row of a block, the mean of the middle half of its values."""
    ordered = np.sort(block, axis=1)
    count = ordered.shape[1]
    return ordered[:, count // 4:count - count // 4].mean(axis=1)


def _end_block(pixels: np.ndarray, start: np.ndarray, across: np.ndarray, outward: np.ndarray,
               columns: int, inside: int, outside: int) -> np.ndarray | None:
    """The pixels that _end_curve reads: (rows, columns), brightness 0..255."""
    strip = _sample_strip(pixels, start, across, outward, columns, -inside, outside)
    if strip is None:
        return None
    strip = strip.astype(np.float32) * _level_scale(pixels)
    return strip.mean(axis=2) if strip.ndim == 3 else strip


def _row_noise(rows: np.ndarray) -> float:
    """How much the rows of a curve on the bare lid scatter, in levels."""
    return 1.4826 * float(np.median(np.abs(rows - np.median(rows))))


def _gap_end(pixels: np.ndarray, own: np.ndarray, other: np.ndarray, sign: float,
             along: np.ndarray, dpi: float, along_other: np.ndarray | None = None) -> int | None:
    """Look at the place where a strip between two parts meets the outline.

    own, other: the corners of the two parts at this end of the strip.
    along, along_other: the direction of the side that faces the strip, of
    the first and of the second part.

    Two things are measured on curves that run from inside the outline
    out onto the lid: one curve along the strip, and one on each part next
    to it.
    - Lid between two sheets is not lighter than the lid outside. A strip
      that is lighter is part of a picture.
    - A paper edge casts a thin shadow onto the lid. When both parts show
      it here, a stripe in a picture shows it too, because the paper edge
      runs on across its end. A gap between two sheets is open: the
      shadow stops. This is only measured where the strip is wide enough
      to keep clear of the shadows of its own two sides.

    Returns 1 for an open end, -1 for an end that a paper edge closes or a
    strip that is lighter than the lid, 0 when the end does not tell, or
    None when the end cannot be measured.
    """
    per_mm = dpi / MM_PER_INCH
    line = other - own
    width = float(np.linalg.norm(line))
    across = line / width
    out = along * sign
    out = out - (out @ across) * across
    out = out / float(np.linalg.norm(out))
    first, end, lid_first, lid_end = _shadow_rows(dpi)
    near = max(1, int(round(GAP_END_INSIDE_MM[1] * per_mm)))
    # The blur of an edge reaches about as far as the first shadow row.
    reach = max(2, first + 1)
    inside = max(int(round(GAP_END_INSIDE_MM[0] * per_mm)), near + 2, lid_first + reach + 1)
    flank = max(4, int(round(GAP_END_FLANK_MM * per_mm)))
    keep_off = GAP_END_KEEP_OFF_MM * per_mm
    # The shadow of the paper edge on each part, next to the strip.
    shadows, lids, noises, shifts = [], [], [], []
    for corner, side, runs in ((own, along, -1.0),
                               (other, along if along_other is None else along_other, 1.0)):
        # Each part has its own tilt: its outer side runs at a right angle
        # to the side that faces the strip.
        level = np.array([side[1], -side[0]])
        level = level if float(level @ across) > 0.0 else -level
        start = corner + level * (runs * keep_off - (flank if runs < 0 else 0.0))
        curve = _end_curve(pixels, start, level, side * sign, flank, inside, lid_end)
        if curve is None:
            return None
        # The corner is known to a part of a pixel. The rows are counted
        # from the place where the curve itself jumps, as in _shadow_depth.
        shift = int(np.argmax(np.abs(np.diff(curve[inside - 2:inside + 2])))) - 1
        curve = _shift_rows(curve, shift)
        lid = float(np.median(curve[inside + lid_first:]))
        darker = lid - curve[inside:inside + lid_first]
        # What the blur of the edge adds is measured at the same distances
        # inside the edge, and taken off: there the blur pulls the picture
        # toward the lid color, away from what it is a little further in.
        paper = curve[inside - lid_first - reach:inside - reach][::-1]
        toward_lid = 1.0 if lid >= float(paper[0]) else -1.0
        blur = (curve[inside - lid_first:inside][::-1] - paper) * toward_lid
        shadows.append(np.clip(np.minimum(darker, darker - toward_lid * np.maximum(blur, 0.0)),
                               0.0, None))
        lids.append(lid)
        noises.append(_row_noise(curve[inside + lid_first:]))
        shifts.append(shift)
    # Row i of this curve lies i to i + 1 pixels outside the paper edge.
    edge_shadow = np.minimum(shadows[0], shadows[1])
    margin = min(0.25 * per_mm, width / 4.0)
    block = _end_block(pixels, own + across * margin, across, out,
                       max(1, int(width - 2.0 * margin)), inside, lid_end)
    if block is None:
        return None
    shift = shifts[0] if shifts[0] == shifts[1] else 0
    curve = _shift_rows(_middle_mean(block), shift)
    rows = curve[inside + lid_first:]
    lid = float(np.median(rows))
    limit = max(GAP_END_MIN_LEVELS, GAP_END_SIGMAS * _row_noise(rows))
    # The strip inside the outline, one value for each line along it. Two
    # prints with white borders have a line of lid or shadow between the
    # borders. A stripe in a picture has one color from side to side.
    lines = np.median(block[:inside - near], axis=0)
    spot = 1.4826 * float(np.median(np.abs(block[inside + lid_first:] - lid)))
    even = float(lines.max() - lines.min()) <= max(
        2.0 * GAP_END_MIN_LEVELS, 2.0 * GAP_END_SIGMAS * spot / math.sqrt(inside - near))
    # A lid is a little uneven. A strip counts as lighter than the lid when
    # it is lighter by more than the lid differs between the three curves.
    light_limit = max(GAP_EVEN_LEVELS, limit, 2.0 * (max(lids + [lid]) - min(lids + [lid])))
    # The lid where the strip is read, when it gets darker outward.
    lighter = float(np.median(curve[:inside - near])) - _lid_inward(
        rows, inside + lid_first, (inside - near - 1) / 2.0)
    if lighter > light_limit and float(lines.min()) - lid > light_limit:
        return -1
    shadow_limit = max(GAP_END_MIN_LEVELS, GAP_END_SIGMAS * max(noises))
    half = len(rows) // 2
    if (float(edge_shadow[first:end].mean()) < shadow_limit
            or max(abs(lid - value) for value in lids) > max(limit, shadow_limit)
            or abs(float(np.median(rows[:half])) - float(np.median(rows[half:]))) > limit):
        # No shadow to look for at this end, or the curves do not lie on
        # the same flat lid.
        return 0
    # The middle of the strip, a third of its width. Across the end of a
    # stripe in a picture the lid shows the shadow of the paper edge, as
    # next to the strip. At the open end of a gap it shows at most the
    # shadows of the two corners, each as far away as half the gap is wide.
    columns = max(1, int(round(width / 3.0)))
    curve = _end_curve(pixels, own + across * ((width - columns) / 2.0), across, out, columns,
                       inside, lid_end)
    if curve is None:
        return 0
    curve = _shift_rows(curve, shift)
    rows = curve[inside + lid_first:]
    seen = float(np.median(rows)) - curve[inside + first:inside + lid_first]
    closed = edge_shadow[first:]
    away = np.hypot(np.arange(first, lid_first) + 0.5, width / 2.0) - 0.5
    opened = 2.0 * np.interp(away, np.arange(lid_first), edge_shadow, right=0.0)
    differ = closed - opened
    weight = float((differ * differ).sum())
    if weight <= 0.0:
        return 0
    share = float(((seen - opened) * differ).sum()) / weight
    error = GAP_END_SHARE_SIGMAS * _row_noise(rows) / math.sqrt(weight)
    if error >= GAP_END_SHADOW_SHARE:
        # The two cases lie too close together to tell them apart here.
        return 0
    if share - error > GAP_END_SHADOW_SHARE:
        # A shadow across the end closes it only when the strip is wide
        # enough: in a narrow gap the shadows of its two sides meet. And
        # the strip must have one color from side to side, or be darker
        # than the lid in its middle, which is then a picture. The white
        # borders of two prints with a gap between them are neither.
        strong = np.flatnonzero(edge_shadow >= 0.1 * float(edge_shadow.max()))
        roomy = width / 2.0 >= int(strong[-1]) + reach + 1
        # A gap wider than two shadows is not dark in its middle.
        picture = (width >= 2.0 * SHADOW_MAX_MM * per_mm and float(
            np.median(curve[:inside - near])) < float(np.median(rows)) - light_limit)
        return -1 if (roomy and even) or picture else 0
    if share + error < GAP_END_SHADOW_SHARE:
        return 1
    return 0


def _lid_inward(rows: np.ndarray, first: int, target: float) -> float:
    """The lid level at a place inside the outline, from the lid outside it.

    rows: one value per row of bare lid outside a paper edge, the first of
    them `first` rows out from the start of the curve. target: the row,
    counted the same way, where the level is wanted.

    The lid near a scan edge can get darker toward that edge, as in the
    shadow of the glass edge. Then the lid between two prints is lighter
    than the lid outside their outline, with no light line there. A
    straight line is fitted through the rows. When it gets darker outward
    by more than GAP_END_SIGMAS times its own error, it is carried on
    inward to the target row. Otherwise the level is the median of the
    rows. A lid that gets lighter outward is not carried on: that would
    make a gap look lighter than the lid.

    GAP_END_SIGMAS is a significance level, in units of the error
    measured on these rows. On an even lid 5 of 157 reads passed it, and
    moved the level by about one level of brightness. The choice
    hardly matters: on 8,124 benchmark scans (uneven lids, two prints
    0.3 to 3 mm apart, single prints with stripes, mixed sizes) the
    results were the same within 2 scans for any level from 0 to 6. Only
    never carrying the trend on cost scans: 28 fewer right, 27 of them
    with a glass-edge shadow 20 levels deep.
    """
    level = float(np.median(rows))
    count = len(rows)
    if count < 4:
        return level
    place = np.arange(count, dtype=np.float64)
    slope, start = np.polyfit(place, rows.astype(np.float64), 1)
    noise = 1.4826 * float(np.median(np.abs(rows - (start + slope * place))))
    # The error of the slope of a straight line fitted through the rows.
    error = noise / math.sqrt(float(((place - place.mean()) ** 2).sum()))
    if slope >= -GAP_END_SIGMAS * error:
        return level
    return max(level, float(start + slope * (target - first)))


def _light_line_end(pixels: np.ndarray, own: np.ndarray, other: np.ndarray, sign: float,
                    along: np.ndarray, outward: np.ndarray, dpi: float) -> bool:
    """True when the strip between two parts holds a line lighter than a gap can be.

    own, other: the corners of the two parts at this end of the strip.
    A gap between two sheets shows the lid or its shadow, mixed with the
    pictures on both sides where it is thin. So nothing in it is lighter
    than the lid outside and lighter than both pictures as well. A line
    that is, by GAP_EVEN_LEVELS and GAP_END_SIGMAS times the noise of the
    lid, is a light line in a picture. Two prints with white borders have
    two such lines, with the gap between them, and do not count. Nor does a
    light part of one picture that reaches the paper edge of its part and
    runs on into it: the line must lie in the strip.
    """
    per_mm = dpi / MM_PER_INCH
    out = along * sign
    _, _, lid_first, lid_end = _shadow_rows(dpi)
    near = max(1, int(round(GAP_END_INSIDE_MM[1] * per_mm)))
    inside = max(int(round(GAP_END_INSIDE_MM[0] * per_mm)), near + 2)
    pad = max(3, int(round(GAP_END_KEEP_OFF_MM * per_mm)))
    width = int(math.ceil(max(float((other - own) @ outward), 0.0)))
    block = _end_block(pixels, own - outward * pad, outward, out, width + 2 * pad, inside,
                       lid_end)
    if block is None:
        return False
    rows = _middle_mean(block[inside + lid_first:])
    lid = float(np.median(rows))
    # A lid is a little uneven: the line must be lighter by more than the
    # lid differs from place to place outside this end.
    places = np.median(block[inside + lid_first:], axis=0)
    limit = max(GAP_EVEN_LEVELS, GAP_END_SIGMAS * _row_noise(rows),
                2.0 * float(places.max() - places.min()))
    lines = np.median(block[:inside - near], axis=0)
    sides = max(float(np.median(lines[:pad - 1])), float(np.median(lines[pad + width + 1:])))
    # The lid where the lines are read, when it gets darker outward.
    lid = _lid_inward(rows, inside + lid_first, (inside - near - 1) / 2.0)
    light = np.flatnonzero(lines - max(lid, sides) > limit)
    # The line must lie in the strip, one column of blur to each side
    # allowed. A light part of a picture that reaches the paper edge of a
    # part, such as a white fence slat, runs on past that column.
    light = light[(light >= pad - 2) & (light <= pad + width + 1)]
    return (len(light) > 0 and int(light[-1] - light[0]) + 1 == len(light)
            and light[0] >= pad - 1 and light[-1] <= pad + width
            and bool(((light >= pad) & (light < pad + width)).any()))


def _shift_rows(curve: np.ndarray, shift: int) -> np.ndarray:
    """Move a curve by one row, so that its jump lies at the paper edge."""
    if shift > 0:
        return curve[1:]
    if shift < 0:
        return np.concatenate([curve[:1], curve])
    return curve


def _same_picture(pixels: np.ndarray, own: np.ndarray, far: np.ndarray, outward: np.ndarray,
                  widths: list[float], dpi: float, everywhere: bool = False) -> bool:
    """True when the picture runs on across the strip between two photos.

    own, far: the two ends of the side of the first photo that faces the
    strip. widths: how wide the strip is at these ends.

    A thin line in one picture, such as a washing line or the edge of a
    wall, has the same picture on both sides. Two prints show two pictures.
    The colors GAP_SAME_NEAR_MM from the strip on both sides are compared
    all along it, as medians. They count as one picture when they differ
    by less than GAP_EVEN_LEVELS, or when both of these hold:
    - They differ no more than GAP_SAME_FACTOR times what the picture
      itself changes over the same distance on either side.
    - They fit each other: they differ less, by GAP_SAME_FACTOR, than
      when one side is moved along the strip by half its length. Two
      busy pictures differ as much either way. This is not asked when
      the two sides differ by less than half of GAP_LID_TOLERANCE, as
      one smooth picture does: a sky that gets lighter toward the top.
    On 524 pairs of two different real photos this never said one
    picture (they differed by 16 levels or more); on 524 real photos
    with a line through them it said one picture 475 times. Two prints
    that show the same even sky or the same dark night on both sides of
    their seam count as one picture.

    everywhere: the strip lies where two prints of equal size would meet
    (see _pair_seam), so the medians are not enough. Two pictures of the
    same kind, such as two meadows under a blue sky, differ at a few places
    only: a horizon at another height, a house on one side. So the
    difference across the strip must also stay within GAP_SAME_FACTOR
    times what the picture changes on either side at SEAM_SAME_PERCENTILE
    of the places along it. On the single prints of the check_packed set
    "one" (1056 scans, a pale stripe or divider at that place in many) this
    ratio stayed below 1.2 where the medians said one picture. Of 56 scans
    of two drawn prints that touch and that the medians took for one
    picture, 48 then got a doubt. Other measures (the same share against
    the smaller change of the two sides, or the share of places that
    differ) did not part single prints from such pairs.
    """
    per_mm = dpi / MM_PER_INCH
    length = float(np.linalg.norm(far - own))
    along = (far - own) / length
    skip = int(length * CORNER_SKIP_FRACTION)
    use = int(length) - 2 * skip
    near, deep = (int(round(value * per_mm)) for value in GAP_SAME_NEAR_MM)
    deep = max(deep, near + 2)
    gap = int(math.ceil(max(max(widths), 0.0)))
    # The picture is compared with itself over the same distance as the
    # two sides of the strip are apart.
    step = gap + deep + near
    smooth = max(3, int(round(GAP_RUN_MM * per_mm)) | 1)
    if use < 4 * smooth:
        return False
    start = own + along * skip

    def colors(first_row: int) -> np.ndarray | None:
        strip = _sample_strip(pixels, start, along, outward, use, first_row, first_row + deep - near)
        if strip is None:
            return None
        strip = strip.astype(np.float32) * _level_scale(pixels)
        if strip.ndim == 2:
            strip = strip[:, :, None]
        return cv2.blur(strip.mean(axis=0)[None, :, :], (smooth, 1))[0].reshape(use, -1)

    inner, inner_far = colors(-deep), colors(-deep - step)
    outer, outer_far = colors(gap + near), colors(gap + near + step)
    if any(strip is None for strip in (inner, inner_far, outer, outer_far)):
        return False
    differ = np.abs(inner - outer).max(axis=1)
    changes = np.maximum(np.abs(inner - inner_far).max(axis=1),
                         np.abs(outer - outer_far).max(axis=1))
    if everywhere and (float(np.percentile(differ, SEAM_SAME_PERCENTILE))
                       > GAP_SAME_FACTOR * float(np.percentile(changes, SEAM_SAME_PERCENTILE))):
        return False
    across = float(np.median(differ))
    within = max(float(np.median(np.abs(inner - inner_far).max(axis=1))),
                 float(np.median(np.abs(outer - outer_far).max(axis=1))))
    # Any two places of two pictures: one side moved along the strip by
    # half its length.
    moved = float(np.median(np.abs(inner - np.roll(outer, use // 2, axis=0)).max(axis=1)))
    return across <= max(GAP_EVEN_LEVELS, GAP_SAME_FACTOR * within) and (
        across <= GAP_LID_TOLERANCE / 2.0 or across <= moved / GAP_SAME_FACTOR)


def _lid_cells(pixels: np.ndarray, origin, along, across, columns: int, t0: int, t1: int,
               cell: int, outlines: list[np.ndarray], margin: float):
    """The colors of a straightened block of the scan, cell by cell.

    The block is the one _sample_strip cuts. It is split into cells about
    `cell` pixels square, and each cell gives the median of each color.
    Returns (cell colors, the block), or None when a corner of the block
    lies off the scan or within margin pixels of one of the outlines.
    """
    full_h, full_w = pixels.shape[:2]
    corners = [origin + along * j + across * t for j in (0, columns) for t in (t0, t1)]
    if any(not (0.0 <= x < full_w and 0.0 <= y < full_h)
           or any(cv2.pointPolygonTest(outline, (float(x), float(y)), True) >= -margin
                  for outline in outlines) for x, y in corners):
        return None
    strip = _sample_strip(pixels, origin, along, across, columns, t0, t1)
    if strip is None:
        return None
    strip = strip.astype(np.float32).reshape(t1 - t0, columns, -1) * _level_scale(pixels)
    down, over = max(1, (t1 - t0) // cell), max(1, columns // cell)
    parts = [part for band in np.array_split(strip, down, axis=0)
             for part in np.array_split(band, over, axis=1)]
    return np.array([np.median(part.reshape(-1, part.shape[2]), axis=0) for part in parts]), strip


def _cells_are_lid(cells: np.ndarray, lid_cells: np.ndarray, lid_block: np.ndarray,
                   cell: int) -> bool:
    """True when every cell matches the bare lid read next to it, in every color.

    lid_cells, lid_block: what _lid_cells gave on the bare lid. A cell
    matches by GAP_EVEN_LEVELS, by GAP_END_SIGMAS times the noise of the
    median of a cell, and by twice what the lid itself differs from cell
    to cell. Never on a lid that lies within twice that of full white.
    """
    flat = lid_block.reshape(-1, lid_block.shape[2])
    lid = np.median(flat, axis=0)
    noise = 1.4826 * float(np.median(np.abs(flat - lid), axis=0).max())
    limit = max(GAP_EVEN_LEVELS, GAP_END_SIGMAS * noise / cell,
                2.0 * float((lid_cells.max(axis=0) - lid_cells.min(axis=0)).max()))
    if float(lid.min()) >= 255.0 - 2.0 * limit:
        # The lid is as light as the scanner reads: a white or blown-out
        # part of a picture looks the same.
        return False
    return bool(np.abs(cells - lid).max() <= limit)


def _bare_corner(pixels: np.ndarray, short: PhotoBox, corner: np.ndarray, run_dir: np.ndarray,
                 into: np.ndarray, run: float, outlines: list[np.ndarray],
                 dpi: float) -> bool | None:
    """Say whether bare lid fills the corner beside a photo that another runs on past.

    Two photos lie side by side, and at one end of the strip between them
    the longer one runs on past the shorter one (short) by run pixels.
    corner: the corner of short on its side that faces the strip, at this
    end. run_dir: the direction along the strip, away from short. into:
    the direction from that side across short to its far side.

    The joint outline of the two photos holds a corner beside short: as
    long as the run, as deep as short. One sheet covers it with paper. Two
    sheets leave it bare, and the lid there is the lid outside the
    outline: past the far side of short, or past the end of the longer
    photo. The corner is read in cells BARE_CORNER_CELL_MM wide, kept off
    every paper edge by SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM, and every cell
    must match the lid outside (see _cells_are_lid).

    outlines: the corners of all photos, as float32 arrays. Returns True
    for bare lid, False for paper or a picture, and None when the corner
    or the lid next to it cannot be read: off the scan, or covered by
    another photo.
    """
    per_mm = dpi / MM_PER_INCH
    keep = (SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM) * per_mm
    cell = max(2, int(round(BARE_CORNER_CELL_MM * per_mm)))
    depth = float(((short.corners() - corner) @ into).max())
    length, rows = int(run - 2.0 * keep), int(depth - 2.0 * keep)
    if length < cell or rows < cell:
        return None
    _, _, lid_first, lid_end = _shadow_rows(dpi)
    start = corner + run_dir * keep
    inside = _lid_cells(pixels, start, run_dir, into, length, int(keep), int(keep) + rows,
                        cell, outlines, keep / 2.0)
    if inside is None:
        return None
    # The lid past the far side of short, or else past the end of the
    # longer photo.
    outside = _lid_cells(pixels, start + into * depth, run_dir, into, length, lid_first,
                         lid_end, cell, outlines, keep / 2.0)
    if outside is None:
        outside = _lid_cells(pixels, corner + run_dir * run + into * keep, into, run_dir, rows,
                             lid_first, lid_end, cell, outlines, keep / 2.0)
    if outside is None:
        return None
    return _cells_are_lid(inside[0], outside[0], outside[1], cell)


def _lid_notch(pixels: np.ndarray, box: PhotoBox, others: list[PhotoBox], dpi: float) -> bool:
    """True when a corner of a photo is bare lid: it is not one rectangle of paper.

    Two prints of different sizes that lie side by side, with a gap too
    thin to find, come back as one box. That box holds a corner of bare lid
    beside the smaller print. At each corner of the box a square is read,
    from SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM to that plus two cells of
    BARE_CORNER_CELL_MM in from both sides: further in than the rounding
    of a print's corner reaches. A white border (see _border_width) is
    plain paper that can look like the lid, so the square starts that much
    further in. It is bare lid when every cell matches the lid just outside
    both sides next to it (see _cells_are_lid), and when along each of the
    two sides the same square shows paper somewhere else (see
    _side_shows_paper): a picture with the color of the lid all along one
    side is not a corner. Nor is a corner where a faint line runs along
    either side, next to the square (see _edge_line): that is the paper
    edge of a picture with the color of the lid. A corner on the scan
    border, or next to another photo, is not read.
    """
    per_mm = dpi / MM_PER_INCH
    keep = (SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM) * per_mm
    cell = max(2, int(round(BARE_CORNER_CELL_MM * per_mm)))
    span = 2 * cell
    if min(box.width, box.height) < 2.0 * (keep + span):
        return False
    _, _, lid_first, lid_end = _shadow_rows(dpi)
    outlines = [other.corners().astype(np.float32) for other in others]
    own = [box.corners().astype(np.float32)]
    corners = box.corners()
    for k in range(4):
        corner = corners[k]
        first = corners[(k + 1) % 4] - corner
        second = corners[(k - 1) % 4] - corner
        first_len, second_len = float(np.linalg.norm(first)), float(np.linalg.norm(second))
        first, second = first / first_len, second / second_len
        # The lid outside each of the two sides next to the corner.
        outside = [_lid_cells(pixels, corner + first * keep, first, -second, span, lid_first,
                              lid_end, cell, outlines + own, 0.0),
                   _lid_cells(pixels, corner + second * keep, second, -first, span, lid_first,
                              lid_end, cell, outlines + own, 0.0)]
        if any(found is None for found in outside):
            continue
        deep = keep
        for attempt in range(2):
            inside = _lid_cells(pixels, corner + first * deep, first, second, span, int(deep),
                                int(deep) + span, cell, outlines, keep)
            if inside is None or not all(_cells_are_lid(inside[0], found[0], found[1], cell)
                                         for found in outside):
                inside = None
                break
            if attempt == 1:
                break
            # A white border is plain paper that can have the color of the
            # lid: the square is read again past it.
            border = max(_border_width(pixels, (corner + first * (first_len / 2.0), first,
                                                second, first_len), dpi),
                         _border_width(pixels, (corner + second * (second_len / 2.0), second,
                                                first, second_len), dpi))
            if border <= 0.0:
                break
            deep = keep + border
            if min(first_len, second_len) < 2.0 * (deep + span):
                inside = None
                break
        if inside is None:
            continue
        # A paper edge along either side next to the corner: one print
        # whose picture has the color of the lid there.
        if any(_edge_line(pixels, corner + run * deep, run, across, span, dpi)
               for run, across in ((first, second), (second, first))):
            continue
        # The same squares further along each of the two sides must show
        # paper somewhere. A white border, or a picture that has the color
        # of the lid all along one side, looks like lid in the corner too.
        sides = ((first, second, first_len, outside[0]), (second, first, second_len, outside[1]))
        if all(_side_shows_paper(pixels, corner, run, across, length, keep, deep, span, cell,
                                 outlines, found)
               for run, across, length, found in sides):
            return True
    return False


def _edge_line(pixels: np.ndarray, start: np.ndarray, along: np.ndarray, inward: np.ndarray,
               length: int, dpi: float) -> bool:
    """True when a faint line runs along a side of a box, at the side.

    The strip across the side, from 2 x FAINT_LINE_WINDOW_MM outside to as
    far inside, is averaged over length pixels along the side from start,
    and lines are found as outside a photo (see _curve_lines). A line
    within SHADOW_MAX_MM of the side is the paper edge or its shadow. Bare
    lid has none there.
    """
    per_mm = dpi / MM_PER_INCH
    window = max(5, int(round(FAINT_LINE_WINDOW_MM * per_mm)) | 1)
    reach = 2 * window
    strip = _sample_strip(pixels, start, along, inward, length, -reach, reach)
    if strip is None:
        return False
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    curves = strip.mean(axis=1)
    # Row i of the strip lies i - reach + 0.5 pixels in from the side.
    return any(abs(place - reach) <= SHADOW_MAX_MM * per_mm
               for place, _ in _curve_lines(curves, window))


def _side_shows_paper(pixels: np.ndarray, corner: np.ndarray, run: np.ndarray,
                      across: np.ndarray, length: float, keep: float, deep: float, span: int,
                      cell: int, outlines: list[np.ndarray], lid) -> bool:
    """True when a square inside a side, away from the corner, is not lid.

    The squares are those of _lid_notch, deep pixels in from the side and
    span pixels wide, at a quarter, half and three quarters of the side
    and at its far end. lid: what _lid_cells gave on the lid outside the
    side. keep: the margin to the other photos.
    """
    for place in (length / 4.0, length / 2.0, 3.0 * length / 4.0, length - deep - span):
        square = _lid_cells(pixels, corner + run * place, run, across, span, int(deep),
                            int(deep) + span, cell, outlines, keep)
        if square is not None and not _cells_are_lid(square[0], lid[0], lid[1], cell):
            return True
    return False


def _two_sheets(pixels: np.ndarray, a: PhotoBox, b: PhotoBox, others: list[PhotoBox],
                dpi: float, widest_mm: float = GAP_MAX_MM, everywhere: bool = False) -> str | None:
    """Say whether two photos that lie side by side are two sheets of paper.

    a, b: two photos with a narrow strip between them. The strip is a gap
    between two prints, or a stripe in one picture. The paper edges tell:
    - Two sheets rarely line up. The outline has a step where the gap
      ends, or the gap is wider at one end.
    - Where the strip meets the outline, a gap is open and a stripe is
      closed by the paper edge (see _gap_end). An end is only looked at
      when the lid outside it is free: on the scan, and clear of the
      other photos.

    When the paper edges do not tell, the pictures may: one picture that
    runs on across the strip (see _same_picture; everywhere is passed on).

    Returns None when the photos do not lie next to each other, "two"
    when an end is open, "step" when only the outline says two sheets,
    "one", "same" for one picture on both sides, "unclear" when an end
    was measured and did not tell, or "unknown" when no end could be
    measured.
    """
    per_mm = dpi / MM_PER_INCH
    outward, along, ends = _facing_ends(a, b)
    widths = [float((other - own) @ outward) for own, other, _ in ends]
    places = [(float(own @ along), float(other @ along)) for own, other, _ in ends]
    overlap = min(places[1]) - max(places[0])
    same = GAP_MAX_MM * per_mm
    if (min(widths) > widest_mm * per_mm or min(widths) < -GAP_SAME_MM * per_mm
            or overlap < GAP_MIN_LENGTH_INCHES * dpi):
        return None
    step = max(GAP_STEP_MM * per_mm, GAP_STEP_PX)
    apart = abs(widths[1] - widths[0]) >= step
    along_other = ends[1][1] - ends[0][1]
    along_other = along_other / max(float(np.linalg.norm(along_other)), 1e-6)
    opened = measured = False
    closed = 0
    full_h, full_w = pixels.shape[:2]
    outlines = [box.corners().astype(np.float32) for box in others]
    # How far the curves of _gap_end reach: out onto the lid, and to both
    # sides of the strip.
    reach = _shadow_rows(dpi)[3] + 1.0
    aside = (GAP_END_KEEP_OFF_MM + GAP_END_FLANK_MM) * per_mm
    for (own, other, sign), (place_a, place_b), width in zip(ends, places, widths):
        if abs(place_b - place_a) > same:
            # One photo runs on past the other: the strip does not end here.
            # When bare lid fills the corner beside the shorter one, the
            # joint outline is not a rectangle of paper: a step.
            run = sign * (place_a - place_b)
            short, corner, into = (b, other, outward) if run > 0 else (a, own, -outward)
            if _bare_corner(pixels, short, corner, along * sign, into, abs(run),
                            outlines + [a.corners().astype(np.float32),
                                        b.corners().astype(np.float32)], dpi):
                apart = True
            continue
        probes = [point + along * (sign * reach)
                  for point in (own - outward * aside, own, other, other + outward * aside)]
        if any(not (0.0 <= x < full_w and 0.0 <= y < full_h)
               or any(cv2.pointPolygonTest(outline, (float(x), float(y)), False) >= 0
                      for outline in outlines) for x, y in probes):
            # Another photo lies at this end, or the scan ends here. The
            # sides of the two photos may then follow lines in a picture.
            continue
        if abs(place_b - place_a) >= step:
            apart = True
            continue
        end_closed = _light_line_end(pixels, own, other, sign, along, outward, dpi)
        if width >= max(GAP_END_MIN_MM * per_mm, 3.0):
            found = _gap_end(pixels, own, other, sign, along, dpi, along_other)
            if found is not None:
                measured = True
                opened |= found > 0
                end_closed |= found < 0
        closed += int(end_closed)
    if closed and not (opened or apart):
        # A single light closure can be the rim of a pale print. When both
        # pictures lost the same paper border, keep their independent edges.
        if closed == 1 and any(d.endswith(DOUBT_CUT_SHORT_BOTH.split("{size}")[1])
                               for d in set(a.doubts).intersection(b.doubts)):
            return "unclear"
        return "one"
    if opened and not closed:
        return "two"
    if apart and not closed:
        return "step"
    if not (opened or closed or apart) and _same_picture(
            pixels, ends[0][0], ends[1][0], outward, widths, dpi, everywhere):
        return "same"
    return "unclear" if measured else "unknown"


def _judge_cuts(pixels: np.ndarray, first: DetectResult, second: DetectResult,
                dpi: float, size_dpi: float | None = None, seams=(), pixel_height: float = 1.0) -> None:
    """Check the cuts of the second look through photos of the first look.

    A photo of the first look that is not doubted to be several photos may
    hold a straight stripe or line: a divider between two pictures on one
    sheet, a fence, a frame, a washing line. The gap search takes it for a
    gap. So each such cut is checked (see _two_sheets):
    - A cut between two sheets: the cuts stay, and the photo of the first
      look gets a doubt, so the first look does not win.
    - Every cut runs through one sheet, or has one picture on both sides:
      the photo of the first look takes the place of its parts.
    - Otherwise nothing tells for some cut. When lid may show between
      the parts of such a cut, the cuts stay: the parts get a doubt, and
      so does the photo of the first look. The parts lie edge to edge
      only when they lie closer than the cut itself is wide (see
      _touching_px); a cut through the working copy keeps its parts that
      far apart whatever lies under it. When every such cut is a thin line, the photo of the first
      look takes the place of its parts, with a doubt: a line across a
      picture, such as a horizon, is more usual than two prints that
      line up exactly and touch.
    Parts that a cut through one sheet made are joined again later (see
    _join_one_sheet).
    seams: shared edges fitted between rounded corner openings (see
    _anchored_seam). Two parts whose facing sides both follow one of them
    are two sheets: the openings at its two ends are where the rounded
    corners of two papers meet, which one sheet does not have. This is the
    rule of _join_one_sheet for such pairs. Without it a cut whose parts
    meet exactly on the seam (no strip between them) was undone here.
    A photo of the first look also takes the place of a single part that
    is much smaller: the rest of the photo was lost in the cut.
    When the resolution is known (size_dpi), the sizes tell too. A photo of
    the first look that has the size of a print (see _print_size_exact),
    cut into parts none of which has, is one print. It takes the place
    of its parts, without a doubt, unless an end of a cut is open (see
    _gap_end). A step in the outline then does not count: the sides of
    the parts are found to a pixel or two, and a line in the picture can
    move one of them. The other way round, parts that all have the size
    of a print, of a photo that has not to within the cut of one print
    (see _one_print_size), are two sheets.
    Both results are changed in place.
    """
    for whole in first.photos:
        if set(whole.doubts) & JOINED_DOUBTS:
            continue
        outline = whole.corners().astype(np.float32)
        # A part lies mostly inside the whole. Its middle alone does not
        # tell: a large box of the second look over several prints can
        # have its middle inside the box of one of them, and would then be
        # put away with the parts.
        parts = [photo for photo in second.photos if cv2.pointPolygonTest(
            outline, (float(photo.center[0]), float(photo.center[1])), False) > 0
            and _overlap_area(whole.corners(), photo.corners()) > 0.5 * photo.width * photo.height]
        covered = sum(photo.width * photo.height for photo in parts)
        if not parts or (len(parts) == 1
                         and covered >= GAP_PARTS_MIN_COVER * whole.width * whole.height):
            continue
        # The pairs of parts that lie next to each other, grouped by the
        # cut between them: one cut can part several pairs. Each cut is
        # [a point on it, its direction, what its pairs say, True when
        # lid shows between the parts].
        cuts: list[list] = []
        exact = [size_dpi is not None and _print_size_exact(photo.width, photo.height, size_dpi)
                 for photo in parts + [whole]]
        sized = exact[-1] and not any(exact[:-1])
        apart = size_dpi is not None and all(exact[:-1]) and not (
            exact[-1] and _one_print_size(whole, size_dpi))
        reach = GAP_MAX_MM * dpi / MM_PER_INCH / 2.0
        narrow = _touching_px(dpi)
        for i, a in enumerate(parts):
            for b in parts[i + 1:]:
                others = [photo for photo in second.photos if photo is not a and photo is not b]
                verdict = None
                if seams:
                    on_a = _seam_side(a, seams, dpi)
                    on_b = _seam_side(b, seams, dpi)
                    if on_a is not None and on_b is not None and on_a[3] == on_b[3]:
                        verdict = "two"
                if verdict is None:
                    verdict = _two_sheets(pixels, a, b, others, dpi)
                if verdict is None:
                    continue
                if verdict == "step":
                    verdict = "unclear" if sized else "two"
                outward, along, ends = _facing_ends(a, b)
                middle = (ends[0][0] + ends[1][0]) / 2.0
                open_strip = any(float((other - own) @ outward) >= narrow
                                 for own, other, _ in ends)
                for cut in cuts:
                    offset = middle - cut[0]
                    if (abs(float(cut[1][0] * along[1] - cut[1][1] * along[0])) < 0.05
                            and abs(float(offset[0] * cut[1][1] - offset[1] * cut[1][0])) < reach):
                        cut[2].add(verdict)
                        cut[3] = cut[3] or open_strip
                        break
                else:
                    cuts.append([middle, along, {verdict}, open_strip])
        # A cut parts two sheets when a pair says so and none says one
        # sheet, and runs through one sheet the other way round.
        said = {"two" if "two" in verdicts and "one" not in verdicts
                else "one" if verdicts & {"one", "same"} and "two" not in verdicts
                else "strip" if open_strip else "line"
                for _, _, verdicts, open_strip in cuts}
        if "two" in said or apart:
            whole.doubts.append(DOUBT_GAP_INSIDE)
        elif sized:
            second.photos = _output_order(
                [photo for photo in second.photos if not any(photo is part for part in parts)]
                + [replace(whole, warnings=list(whole.warnings), doubts=list(whole.doubts))])
        elif "strip" in said:
            whole.doubts.append(DOUBT_GAP_INSIDE)
            if (any("unclear" in verdicts for _, _, verdicts, _ in cuts)
                    and _aspect_rules_out_one(whole, parts, pixel_height, dpi)):
                continue
            for photo in parts:
                photo.doubts.append(DOUBT_MAY_BE_ONE)
        else:
            if "line" in said:
                whole.doubts.append(DOUBT_GAP_INSIDE)
            second.photos = _output_order(
                [photo for photo in second.photos if not any(photo is part for part in parts)]
                + [replace(whole, warnings=list(whole.warnings), doubts=list(whole.doubts))])


def _overlap_area(a: np.ndarray, b: np.ndarray) -> float:
    """The area that two convex outlines (4 x 2 corners each) share.

    The outline b is clipped by each side of a in turn. cv2's
    intersectConvexConvex returns 0 when the two share a side, as a part
    of a photo and the photo do, so it cannot be used here.
    """
    a = np.asarray(a, np.float64)
    points = [tuple(p) for p in np.asarray(b, np.float64)]
    first, second = a[1] - a[0], a[2] - a[1]
    turn = 1.0 if float(first[0] * second[1] - first[1] * second[0]) >= 0.0 else -1.0
    for i in range(len(a)):
        start, end = a[i], a[(i + 1) % len(a)]
        edge = end - start

        def inside(q) -> float:
            return turn * float(edge[0] * (q[1] - start[1]) - edge[1] * (q[0] - start[0]))

        clipped = []
        for j, q in enumerate(points):
            prev = points[j - 1]
            now, before = inside(q), inside(prev)
            if now >= 0.0:
                if before < 0.0:
                    t = before / (before - now)
                    clipped.append((prev[0] + t * (q[0] - prev[0]), prev[1] + t * (q[1] - prev[1])))
                clipped.append(q)
            elif before >= 0.0:
                t = before / (before - now)
                clipped.append((prev[0] + t * (q[0] - prev[0]), prev[1] + t * (q[1] - prev[1])))
        points = clipped
        if not points:
            return 0.0
    xy = np.asarray(points)
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _touching_px(nominal_dpi: float) -> float:
    """Two parts of a cut closer than this lie edge to edge, in scan pixels.

    The regions of the working copy are cut two working-copy pixels wide
    (see _Gaps.split), and a box side that no paper edge moved stays on
    the outline of its region. So the two parts of a cut lie two or three
    working-copy pixels apart (0.51 or 0.76 mm at WORK_DPI) whatever lies
    under the cut, lid or picture, and which of the two depends on how the
    scan falls onto the pixels of the working copy. That distance says
    nothing. Sides that lie closer than the cut, by one pixel of the scan,
    were moved onto each other by the paper edges they follow: no lid
    lies between them.
    """
    return 2.0 * nominal_dpi / _work_dpi(nominal_dpi) - 1.0


def _joined_box(a: PhotoBox, b: PhotoBox, dpi: float | None) -> PhotoBox:
    """The photo that two parts of one sheet make together."""
    turn = a.angle + ((b.angle - a.angle + 45.0) % 90.0 - 45.0) / 2.0
    radians = math.radians(turn)
    axes = np.array([[math.cos(radians), math.sin(radians)],
                     [-math.sin(radians), math.cos(radians)]])
    spots = np.vstack([a.corners(), b.corners()]) @ axes.T
    low, high = spots.min(axis=0), spots.max(axis=0)
    center = ((low + high) / 2.0) @ axes
    width, height = (high - low).tolist()
    # A doubt or warning about the size of a part says nothing about the whole.
    size_notes = (WARN_SIZE, WARN_RATIO, WARN_SIZE_SKIPPED)
    doubts = [doubt for doubt in dict.fromkeys(a.doubts + b.doubts)
              if not doubt.startswith("the photo is smaller than a")]
    warnings_ = [note for note in dict.fromkeys(a.warnings + b.warnings)
                 if note not in size_notes]
    if dpi is None:
        warnings_.append(WARN_SIZE_SKIPPED)
    elif not _size_is_known(width, height, dpi):
        warnings_.append(WARN_SIZE)
    elif _ratio_is_off(width, height, dpi):
        warnings_.append(WARN_RATIO)
    return PhotoBox(center=(float(center[0]), float(center[1])), width=width, height=height,
                    angle=turn, fill=min(a.fill, b.fill),
                    touches_border=a.touches_border or b.touches_border,
                    warnings=warnings_, doubts=doubts)


def _print_like(width: float, height: float, dpi: float) -> bool:
    """True when a box has the size of a print that the program knows."""
    return _size_is_known(width, height, dpi) or _is_other_print_size(width, height, dpi)


def _print_size_exact(width: float, height: float, dpi: float,
                      match_mm: float = 2.0 * PRINT_MATCH_MM) -> bool:
    """True when a box has the size of a known print to within match_mm.

    A lab cuts a print to within PRINT_MATCH_MM, and a box put together
    from two parts may be off by as much again: the default is twice
    PRINT_MATCH_MM.
    """
    match = match_mm / MM_PER_INCH
    short, long = sorted((width / dpi, height / dpi))
    sizes = [(a, b) for _, a, b in CUT_PRINT_SIZES] + list(OTHER_PRINT_SIZES_INCHES)
    return any(abs(short - print_short) <= match and abs(long - print_long) <= match
               for print_short, print_long in sizes)


def _one_print_size(box: PhotoBox, dpi: float, parts: tuple[PhotoBox, ...] = ()) -> bool:
    """True when a box can be the outline of one print of a known size.

    This is the test against two prints whose sizes add up to a print
    size: their box together is wider by the gap between them. One print
    is within PRINT_MATCH_MM of its size (the lab's cut), and its box is
    off by no more than the error of its sides: one pixel at each of the
    two outer sides. When the box was put together from parts, each part
    has its own tilt, and the box grows by the spread of the tilts over
    the length of the parts.
    """
    error_px = 2.0
    if parts:
        turns = [((part.angle - parts[0].angle + 45.0) % 90.0 - 45.0) for part in parts]
        spread = math.radians(max(turns) - min(turns))
        error_px += spread * max(max(part.width, part.height) for part in parts)
    return _print_size_exact(box.width, box.height, dpi,
                             PRINT_MATCH_MM + error_px * MM_PER_INCH / dpi)


def _join_one_sheet(pixels: np.ndarray, result: DetectResult, dpi: float | None,
                    nominal_dpi: float, split: _Split | None = None,
                    apart: list[list[PhotoBox]] = (), seams=(),
                    unsure_partners: dict[int, set[int]] | None = None,
                    pixel_height: float = 1.0) -> DetectResult:
    """Join photos that are parts of one sheet, in place.

    Each pair of photos that lie side by side is checked against the paper
    edges (see _two_sheets).
    - One sheet: a paper edge closes the strip between the two, their
      outer sides line up, and the strip has the same width at both ends.
      This is a lid-colored stripe across one picture, such as the divider
      between two pictures on one print. The two are joined.
    - Nothing says two sheets, and the two lie edge to edge with no lid
      between them (closer than the cut is wide, see _touching_px). They
      show one picture, or the cut that parted them
      (split) was drawn on past the end of its gap line, through a
      picture. This is a line inside one picture. The two are joined,
      with a doubt.
    - The resolution is known, the two together have the size of a print
      and neither of them has (see _print_size_exact): one print. They
      are joined without a doubt.
    - A photo whose middle lies inside the box of two photos that are
      joined is another part of that sheet, and is joined too.
    - An end of the strip was measured and tells nothing: both photos get
      a doubt. Without the doubt when the sizes tell: each photo has the
      size of a print and the two together have not, to within the cut of
      one print (_one_print_size). Two prints whose sizes add up to a
      print size are told apart this way when the gap between them is
      wider than that cut. Nor when both have
      the size of a print to within 2 x PRINT_MATCH_MM (_print_size_exact)
      and the scan shows two sheets otherwise: the box of the two together
      would reach deep into a third photo (_covers_other), or the strip
      shows the shadows of two paper edges (_edge_shadows_in_strip). Nor
      when the strip lies on one straight line with a strip that is shown
      to be a gap (_runs_on), or with another strip whose ends do not tell
      either while such a gap parts a photo of the one from a photo of the
      other (_parted): the gaps of a grid of prints line up.
    Photos of one group in apart are two sheets already: their facing
    sides lie on the two measured paper edges of a tapering gap (see
    _split_tapered_gaps). Two photos whose facing sides both follow one of
    the seams (a shared edge fitted between two rounded corner openings,
    see _anchored_seam) are two sheets as well. They are not joined.
    """
    if result.background_is_dark:
        # The shadow of a paper edge does not show on a dark background.
        return result
    narrow = _touching_px(nominal_dpi)
    unsure = []
    opened = []
    joined = True
    while joined:
        joined = False
        unsure = []
        opened = []
        excluded_by_aspect = set()
        photos = result.photos
        for i, a in enumerate(photos):
            for b in photos[i + 1:]:
                if (set(a.doubts) | set(b.doubts)) & JOINED_DOUBTS:
                    continue
                if any(any(a is p for p in group) and any(b is p for p in group)
                       for group in apart):
                    continue
                if seams:
                    on_a = _seam_side(a, seams, nominal_dpi)
                    on_b = _seam_side(b, seams, nominal_dpi)
                    if on_a is not None and on_b is not None and on_a[3] == on_b[3]:
                        continue
                others = [photo for photo in photos if photo is not a and photo is not b]
                said = _two_sheets(pixels, a, b, others, nominal_dpi, GAP_JOIN_MAX_MM)
                if said == "two":
                    opened.append((a, b))
                if said in (None, "two", "step"):
                    continue
                whole = _joined_box(a, b, dpi)
                if said != "one":
                    exact = [dpi is not None and _print_size_exact(box.width, box.height, dpi)
                             for box in (a, b, whole)]
                    sized = exact[2] and not (exact[0] or exact[1])
                    outward, _, ends = _facing_ends(a, b)
                    crossed = all(float((other - own) @ outward) < narrow
                                  for own, other, _ in ends) and (
                        said == "same" or (split is not None and split.unproven_between(
                            ends[0][0], ends[1][0], pixels.shape)))
                    if not (crossed or sized):
                        printlike = dpi is not None and _print_like(
                            a.width, a.height, dpi) and _print_like(b.width, b.height, dpi)
                        if said == "unknown" or (printlike and not (
                                exact[2] and _one_print_size(whole, dpi, (a, b)))):
                            continue
                        if exact[0] and exact[1] and (
                                _covers_other(whole, others, nominal_dpi)
                                or _edge_shadows_in_strip(pixels, a, b, photos, nominal_dpi)):
                            # The scan shows two sheets, as an open end does.
                            # Only for two photos that each have the size of
                            # a whole print: a photo that has not may be a
                            # part of a print, or hold two, and the doubt
                            # stays on it.
                            opened.append((a, b))
                        else:
                            unsure.append((a, b))
                            if said == "unclear" and _aspect_rules_out_one(
                                    whole, [a, b], pixel_height, nominal_dpi):
                                excluded_by_aspect.add((id(a), id(b)))
                        continue
                    whole.doubts = [doubt for doubt in whole.doubts
                                    if doubt not in (DOUBT_CUT_CROSSES, DOUBT_MAY_BE_ONE)
                                    ] + ([] if sized else [DOUBT_GAP_INSIDE])
                # The two are one sheet, and a sheet is a rectangle: a photo
                # whose middle lies inside it is another part of the sheet.
                inside = _inside_box(whole, others)
                for part in inside:
                    whole = _joined_box(whole, part, dpi)
                others = [photo for photo in others if not any(photo is part for part in inside)]
                result.photos = _output_order(others + [whole])
                joined = True
                break
            if joined:
                break
    # "opened" holds the strips that the scan shows to be gaps: open at an
    # end, or shown above to part two sheets. A strip whose ends do not
    # tell is still a gap when it lies on the same straight line as such a
    # gap between two other photos: the gap runs on across both, as
    # between the four prints of a grid. Two strips whose ends do not tell
    # are gaps too when they lie on one straight line and such a gap parts
    # a photo of the one strip from a photo of the other. One sheet does
    # not run on across a gap, so the two strips lie in two sheets, and two
    # stripes in two sheets that line up to a pixel across the gap between
    # them are a coincidence. The gaps of a grid of prints line up.
    found = True
    while found and unsure:
        found = False
        for pair in list(unsure):
            if any(_runs_on(proven, pair) for proven in opened) or any(
                    other is not pair and _runs_on(other, pair)
                    and _parted(opened, pair, other) for other in unsure):
                unsure.remove(pair)
                opened.append(pair)
                found = True
    # Keep all measured strips available to the grid checks above. The
    # shape of one pair alone supplies no evidence about its neighbours.
    unsure = [(a, b) for a, b in unsure if (id(a), id(b)) not in excluded_by_aspect]
    if unsure_partners is not None:
        # A doubt from an earlier check has no known partner here. Record
        # only doubts introduced by these particular measured pairs.
        for first, second in unsure:
            if DOUBT_MAY_BE_ONE not in first.doubts:
                unsure_partners.setdefault(id(first), set()).add(id(second))
            if DOUBT_MAY_BE_ONE not in second.doubts:
                unsure_partners.setdefault(id(second), set()).add(id(first))
    for pair in unsure:
        for photo in pair:
            if DOUBT_MAY_BE_ONE not in photo.doubts:
                photo.doubts.append(DOUBT_MAY_BE_ONE)
    return result


def _side_curve(pixels: np.ndarray, start: np.ndarray, along: np.ndarray, out: np.ndarray,
                length: int, inside: int, outside: int) -> np.ndarray | None:
    """Brightness across a straight line, one value per row: the median along it.

    Row i lies i - inside (+ 0.5) pixels from the line in the direction out.
    """
    strip = _sample_strip(pixels, start, along, out, length, -inside, outside)
    if strip is None:
        return None
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 3:
        strip = strip.mean(axis=2)
    return np.median(strip, axis=1)


def _edge_at(curve: np.ndarray, paper: float, lid: float, low: int, high: int,
             step: int) -> float | None:
    """Where a curve crosses halfway from the paper level to the lid level.

    The curve is walked from row `low` toward row `high` (step 1 or -1);
    it starts on the paper. Returns the place in rows, between two row
    centers, or None when the curve does not cross there.
    """
    middle = (paper + lid) / 2.0
    above = lid > paper
    for row in range(low, high, step):
        here, there = float(curve[row]), float(curve[row + step])
        if (there >= middle) == above and (here >= middle) != above:
            part = (middle - here) / (there - here) if there != here else 0.5
            return row + step * part
    return None


def _edge_shadow_template(pixels: np.ndarray, photos: list[PhotoBox], direction: np.ndarray,
                          dpi: float) -> np.ndarray | None:
    """The shadow that a paper edge facing `direction` casts on the lid of this scan.

    The side of each photo that faces this way (the one of its four sides
    closest to that direction), when it has free lid outside it, is
    measured: on the scan and clear of the other photos out to
    SHADOW_REFERENCE_TO_MM. The paper edge is where the curve is halfway
    between the paper and the lid. Returns how much darker than the bare
    lid the lid is at 0.5, 1.5, 2.5 ... pixels from the paper edge, up to
    the first bare lid row, the median over such sides. Returns None when
    no photo has such a side, or when the shadow does not show: its mean
    over the shadow rows (see _shadow_rows) is less than GAP_END_MIN_LEVELS
    and GAP_END_SIGMAS times the scatter of the bare lid rows, as in
    _gap_end.
    """
    per_mm = dpi / MM_PER_INCH
    first, end, lid_first, lid_end = _shadow_rows(dpi)
    reach = max(2, int(round(GAP_STEP_MM * per_mm)))
    inside = lid_first + reach + 2
    distances = np.arange(lid_first) + 0.5
    rows = None
    full_h, full_w = pixels.shape[:2]
    outlines = [photo.corners().astype(np.float32) for photo in photos]
    keep_off = GAP_END_KEEP_OFF_MM * per_mm
    found, noises = [], []
    for photo in photos:
        for middle, along, inward, length in _side_frames(photo.center, photo.width,
                                                          photo.height, photo.angle):
            out = -inward
            if float(out @ direction) <= math.sqrt(0.5):
                # Not the side of this photo that faces this way.
                continue
            use = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION))
            start = middle - along * (use / 2.0)
            probes = [point + out * (lid_end + keep_off)
                      for point in (start, middle, start + along * use)]
            if any(not (0.0 <= x < full_w and 0.0 <= y < full_h)
                   or any(cv2.pointPolygonTest(outline, (float(x), float(y)), False) >= 0
                          for outline in outlines) for x, y in probes):
                continue
            curve = _side_curve(pixels, start, along, out, use, inside, lid_end + reach)
            if curve is None:
                continue
            lid = float(np.median(curve[inside + reach + lid_first:]))
            paper = float(np.median(curve[:inside - reach - lid_first]))
            edge = _edge_at(curve, paper, lid, inside - reach - 1, inside + reach + 1, 1)
            if edge is None or abs(lid - paper) < GAP_LID_TOLERANCE:
                continue
            rows = np.arange(len(curve), dtype=np.float64)
            found.append(lid - np.interp(edge + distances, rows, curve))
            noises.append(_row_noise(curve[inside + reach + lid_first:]))
    if not found:
        return None
    shadow = np.median(np.array(found), axis=0)
    if float(shadow[first:end].mean()) < max(GAP_END_MIN_LEVELS,
                                              GAP_END_SIGMAS * float(np.median(noises))):
        return None
    return shadow


def _blur_reach(curve: np.ndarray, edge: float, toward: float, most: int) -> float:
    """How far the blur of a paper edge reaches, in rows, read on its paper side.

    toward: 1.0 when the lid lies at higher rows than the edge, -1.0 when
    at lower rows. The blur reaches as far on both sides of an edge, and on
    the paper side no shadow mixes in. Walking from the edge into the
    paper, the blur ends where the curve changes by less than
    GAP_END_MIN_LEVELS from one row to the next. At most `most` rows.
    """
    rows = np.arange(len(curve), dtype=np.float64)
    distance = 0.5
    while distance < most:
        here = float(np.interp(edge - toward * distance, rows, curve))
        further = float(np.interp(edge - toward * (distance + 1.0), rows, curve))
        if abs(here - further) < GAP_END_MIN_LEVELS:
            return distance
        distance += 1.0
    return float(most)


def _edge_shadows_in_strip(pixels: np.ndarray, a: PhotoBox, b: PhotoBox,
                           photos: list[PhotoBox], dpi: float) -> bool:
    """True when the strip between two photos shows the shadow of a paper edge.

    A paper edge casts a shadow onto the lid next to it, all along the
    edge. In a gap between two prints the lid shows the shadows of both
    edges that face the gap. A stripe in one picture has no paper edge
    along its sides, so it shows no such shadow. This tells where the
    ends of a strip do not (see _gap_end): a gap too narrow for the
    shadows of its sides to stay apart at its end, or an end where
    another photo lies.

    The shadow that a paper edge casts toward each side of the strip is
    measured on this scan, on the free sides of the photos that face the
    same way (see _edge_shadow_template). The strip is read across, as
    the median along its middle part, and both of its edges are found
    where the curve is halfway between the paper and the lid. Places
    closer to an edge than the blur of an edge reaches (as in _gap_end)
    are left out. The rest is fitted with the sum of the two shadows,
    scaled by one factor, plus one level. The strip counts as a gap when
    the factor is above GAP_END_SHADOW_SHARE and below its inverse by
    GAP_END_SHARE_SIGMAS times its error, as in _gap_end.
    """
    per_mm = dpi / MM_PER_INCH
    outward, along, ends = _facing_ends(a, b)
    widths = [float((other - own) @ outward) for own, other, _ in ends]
    if abs(widths[1] - widths[0]) >= max(GAP_STEP_MM * per_mm, GAP_STEP_PX):
        return False
    first, _, lid_first, _ = _shadow_rows(dpi)
    blur = max(2, first + 1)
    distances = np.arange(lid_first) + 0.5
    shadows = [_edge_shadow_template(pixels, photos, way, dpi) for way in (outward, -outward)]
    if all(shadow is None for shadow in shadows):
        return False
    shadows = [np.zeros(lid_first) if shadow is None else shadow for shadow in shadows]
    own, far = ends[0][0], ends[1][0]
    length = float(np.linalg.norm(far - own))
    skip = length * max(CORNER_SKIP_FRACTION, 0.1)
    use = int(length - 2.0 * skip)
    reach = max(2, int(round(GAP_STEP_MM * per_mm)))
    inside = lid_first + 2 * reach + 2
    width = int(round(sum(widths) / 2.0))
    if use < 4:
        return False
    curve = _side_curve(pixels, own + along * skip, along, outward, use, inside, width + inside)
    if curve is None:
        return False
    count = len(curve)
    paper_a = float(np.median(curve[:inside - 2 * reach]))
    paper_b = float(np.median(curve[count - (inside - 2 * reach):]))
    lid = float(curve[inside - reach:count - inside + reach].max())
    if min(abs(lid - paper_a), abs(lid - paper_b)) < GAP_LID_TOLERANCE:
        return False
    edge_a = _edge_at(curve, paper_a, lid, inside - 2 * reach, count - inside + reach, 1)
    edge_b = _edge_at(curve, paper_b, lid, count - inside + 2 * reach - 1, inside - reach, -1)
    if edge_a is None or edge_b is None:
        return False
    reach_a = _blur_reach(curve, edge_a, 1.0, blur)
    reach_b = _blur_reach(curve, edge_b, -1.0, blur)
    places = np.arange(math.ceil(edge_a + reach_a), math.floor(edge_b - reach_b) + 1, 1.0)
    if len(places) < 2:
        return False
    seen = np.interp(places, np.arange(count, dtype=np.float64), curve)
    expected = (np.interp(places - edge_a, distances, shadows[0], right=0.0)
                + np.interp(edge_b - places, distances, shadows[1], right=0.0))
    spread = expected - expected.mean()
    weight = float((spread * spread).sum())
    if weight <= 0.0:
        return False
    factor = -float(((seen - seen.mean()) * spread).sum()) / weight
    rest = seen - seen.mean() + factor * spread
    noise = max(GAP_END_MIN_LEVELS / GAP_END_SIGMAS, math.sqrt(float((rest * rest).mean())))
    error = GAP_END_SHARE_SIGMAS * noise / math.sqrt(weight)
    shown = (factor - error > GAP_END_SHADOW_SHARE
             and factor + error < 1.0 / GAP_END_SHADOW_SHARE)
    return shown


def _covers_other(whole: PhotoBox, others: list[PhotoBox], dpi: float) -> bool:
    """True when the box that two photos make together reaches deep into a third.

    One sheet is a rectangle, and no other print lies on it. A corner of
    another photo that lies more than GAP_MAX_MM inside the joined box,
    far more than a box can be off, shows that the two are not one sheet.
    Only a photo that is not itself doubted to be several photos or no
    rectangle (JOINED_DOUBTS) counts: such a region may hold a part of
    the two photos, such as a white border that the lid hid.
    """
    deep = GAP_MAX_MM * dpi / MM_PER_INCH
    outline = whole.corners().astype(np.float32)
    for other in others:
        if set(other.doubts) & JOINED_DOUBTS:
            continue
        for x, y in other.corners():
            if cv2.pointPolygonTest(outline, (float(x), float(y)), True) > deep:
                return True
    return False


def _inside_box(box: PhotoBox, photos: list[PhotoBox]) -> list[PhotoBox]:
    """The photos whose middle lies inside a box."""
    outline = box.corners().astype(np.float32)
    return [photo for photo in photos if cv2.pointPolygonTest(
        outline, (float(photo.center[0]), float(photo.center[1])), False) > 0]


def _parted(gaps: list[tuple[PhotoBox, PhotoBox]], first: tuple[PhotoBox, PhotoBox],
            second: tuple[PhotoBox, PhotoBox]) -> bool:
    """True when one of the gaps lies between a photo of one pair and a photo of the other."""
    def holds(pair, photo):
        return any(member is photo for member in pair)

    return any((holds(first, a) and holds(second, b)) or (holds(first, b) and holds(second, a))
               for a, b in gaps)


def _runs_on(gap: tuple[PhotoBox, PhotoBox], strip: tuple[PhotoBox, PhotoBox]) -> bool:
    """True when the middle line of a gap runs on inside a strip.

    gap, strip: two pairs of photos that lie side by side (see
    _facing_ends). The middle line of the gap runs through the middles
    of its two ends. It runs on inside the strip when, at both ends of
    the strip, it passes between the corners of the two photos.
    """
    if any(photo is other for photo in gap for other in strip):
        return False
    _, _, ends = _facing_ends(*gap)
    start = (ends[0][0] + ends[0][1]) / 2.0
    direction = (ends[1][0] + ends[1][1]) / 2.0 - start
    length = float(np.linalg.norm(direction))
    if length <= 0.0:
        return False
    normal = np.array([-direction[1], direction[0]]) / length
    _, _, strip_ends = _facing_ends(*strip)
    for own, other, _ in strip_ends:
        if float((own - start) @ normal) * float((other - start) @ normal) > 0.0:
            return False
    return True


def _seam_across(pixels: np.ndarray, box: PhotoBox, dpi: float,
                 others: list[PhotoBox] | None = None) -> bool:
    """True when a straight line crosses a photo where it would part two prints.

    Two prints that lie edge to edge, or with a gap too thin to cut, come
    back as one photo when they line up, and their joint outline can have
    the size of a print too. Where they meet, a thin straight line runs
    across: the light paper edge, its shadow, or the lid in a thin gap.
    The line is looked for only where it would part the photo into a
    print of a known size and a part at least JOINED_PART_MIN_INCHES
    wide, within 2 x PRINT_MATCH_MM (see _print_size_exact). This needs
    the resolution.

    The line is measured as in _seam_inside: the photo is cut into
    FAINT_LINE_SEGMENTS stretches along the line, and what stands out from
    a smoothed copy SEAM_WINDOW_MM wide is kept. The line counts when it
    stands out in SEAM_MIN_STRETCHES of the stretches, at the same place,
    by SEAM_MIN_LEVELS and by SEAM_FACTOR times the usual. A step in
    brightness, such as a horizon or the edge of a pale band, does not
    stand out from the smoothed copy. Prints that meet with no line
    between them are not found.

    The line can be both sides of a strip, such as a divider in one
    picture. So the two parts on either side of what stands out, up to
    GAP_MAX_MM / 2 on each side of the place, are checked against the
    paper edges (see _two_sheets, others: the other photos). One sheet is
    no seam. One picture on both sides is no seam either when the rows
    between the two parts are one even band all along (at least half of
    the rows inside it within LID_GROUP_LEVELS over the stretches), and
    the BORDER_MIN_MM next to it on one side or both is picture. Plain
    paper on both sides, such as two white borders, says nothing. When those rows hold picture too,
    such as a dark line beside a seam, one picture on both sides is not
    enough: the line lies where two prints of known sizes would meet, and
    two prints that lie edge to edge can show the same sky or meadow along
    it.
    """
    per_mm = dpi / MM_PER_INCH
    match = 2.0 * PRINT_MATCH_MM * per_mm
    least = JOINED_PART_MIN_INCHES * dpi
    sizes = [(a, b) for _, a, b in CUT_PRINT_SIZES] + list(OTHER_PRINT_SIZES_INCHES)
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    for index, depth in ((0, box.height), (2, box.width)):
        middle, along, inward, length = frames[index]
        # The places where the line would part a print of a known size off
        # the photo, from either side.
        places = set()
        for size in sizes:
            for side, across in (size, size[::-1]):
                part = across * dpi
                if abs(side * dpi - length) <= match and depth - part >= least:
                    places.update((part, depth - part))
        stretch = int(length * (1.0 - 2.0 * CORNER_SKIP_FRACTION)) // FAINT_LINE_SEGMENTS
        if not places or stretch < 4:
            continue
        use = stretch * FAINT_LINE_SEGMENTS
        strip = _sample_strip(pixels, middle - along * (use / 2.0), along, inward, use, 0,
                              int(depth))
        if strip is None:
            continue
        rows = strip.shape[0]
        window = max(5, int(round(SEAM_WINDOW_MM * per_mm)) | 1)
        if rows < 2 * window:
            continue
        blocks = strip.reshape(rows, FAINT_LINE_SEGMENTS, stretch, -1)
        if blocks.dtype == np.uint8:
            # The mean of each stretch. A sum of 8-bit values is a whole
            # number that float32 holds exactly, so adding them up one
            # place along at a time, as whole numbers, gives the same
            # means as numpy's mean in float32, in half the time.
            means = blocks[:, :, 0].astype(np.uint32)
            for i in range(1, stretch):
                means += blocks[:, :, i]
            means = np.true_divide(means.astype(np.float32), np.intp(stretch),
                                   out=np.empty(means.shape, np.float32), casting="unsafe")
        else:
            means = blocks.mean(axis=2, dtype=np.float32)
        means = means * _level_scale(pixels)
        padded = np.pad(means, ((window // 2, window // 2), (0, 0), (0, 0)), mode="reflect")
        smooth = _moving_median(padded, window, axis=0)
        off = np.abs(means - smooth).max(axis=2)
        stands_out = np.sort(off, axis=1)[:, FAINT_LINE_SEGMENTS - SEAM_MIN_STRETCHES]
        limit = max(SEAM_MIN_LEVELS, SEAM_FACTOR * float(np.median(stands_out)))
        ranked = stands_out / limit
        reach = GAP_MAX_MM / 2.0 * per_mm
        for place in places:
            low = max(2, int(place - match))
            high = min(rows - 2, int(math.ceil(place + match)) + 1)
            if high <= low or float(ranked[low:high].max()) < 1.0:
                continue
            near = np.flatnonzero(ranked[max(2, int(place - match - reach)):
                                         min(rows - 2, int(place + match + reach) + 1)]
                                  >= 1.0) + max(2, int(place - match - reach))
            first, last = float(near[0] - 1), float(near[-1] + 2)
            parts = []
            for start, end in ((0.0, first), (last, depth)):
                center = middle + inward * ((start + end) / 2.0)
                size = (length, end - start) if index == 0 else (end - start, length)
                parts.append(PhotoBox(center=(float(center[0]), float(center[1])),
                                      width=size[0], height=size[1], angle=box.angle))
            said = _two_sheets(pixels, parts[0], parts[1], others or [], dpi)
            # One picture on both sides, with a band of one color between
            # them all along (a divider, a stripe, or one thin line), is
            # one print as far as can be told. When the rows between hold
            # picture as well, the pictures on either side end at
            # different lines, and two prints may meet there.
            # The first and last rows that stand out are where the band
            # meets the pictures, blurred into both. Most rows inside must
            # be even.
            # Plain paper on both sides, such as two white borders, matches
            # whatever lies between, and then says nothing.
            def even_rows(rows):
                spread = (rows.max(axis=1) - rows.min(axis=1)).max(axis=1)
                return spread.size > 0 and float((spread <= LID_GROUP_LEVELS).mean()) >= 0.5

            beside = max(1, int(round(BORDER_MIN_MM * per_mm)))
            even = even_rows(means[int(near[0]) + 1:int(near[-1])]) and not (
                even_rows(means[max(0, int(near[0]) - beside):int(near[0])])
                and even_rows(means[int(near[-1]) + 1:int(near[-1]) + 1 + beside]))
            if said != "one" and not (said == "same" and even):
                return True
    return False


def _pair_places(box: PhotoBox, dpi: float | None) -> list[tuple[int, float]]:
    """The places where straight cuts would part a photo into equal prints.

    People scan stacks of one size. Two or three equal prints in a row
    across the cuts, or four in a block of two by two, whose joint outline
    is the photo: each must have the size of a listed
    print, both sides by 2 x PRINT_MATCH_MM as in _seam_across. Without
    the resolution the ratio of the sides is compared instead, with the
    ratios of PRINT_SIZES_INCHES, by JOINED_SIZE_TOLERANCE.

    Returns (index of the side frame, see _side_frames, that the cuts run
    along: 0 for the top side, 2 for the left side; distance of a cut from
    that side in pixels).
    """
    places = []
    if dpi is not None:
        match = 2.0 * PRINT_MATCH_MM * dpi / MM_PER_INCH
        sizes = ([(a, b) for _, a, b in CUT_PRINT_SIZES] + list(OTHER_PRINT_SIZES_INCHES)
                 + list(MORE_PRINT_SIZES_INCHES))
    for index, depth, length in ((0, box.height, box.width), (2, box.width, box.height)):
        # Two or three in a row across the cuts, or a block of two by two.
        for across, along in ((2, length), (3, length), (2, length / 2.0)):
            part = depth / across
            if dpi is None:
                short, long = sorted((along, part))
                fits = any(abs((long / short) / (b / a) - 1.0) <= JOINED_SIZE_TOLERANCE
                           for a, b in PRINT_SIZES_INCHES)
            else:
                fits = any(abs(side * dpi - along) <= match and abs(other * dpi - part) <= match
                           for size in sizes for side, other in (size, size[::-1]))
            if fits:
                places.extend((index, part * k) for k in range(1, across))
                break
    return places


def _pair_seam(pixels: np.ndarray, box: PhotoBox, dpi: float | None, nominal_dpi: float,
               others: list[PhotoBox] | None = None) -> str | None:
    """Say whether a straight seam crosses a photo where equal prints would meet.

    Two prints that lie edge to edge, with no gap between them, come back
    as one photo, and when their joint outline has the size of a print
    nothing else tells. Where they meet (see _pair_places, within 2 x
    PRINT_MATCH_MM), a straight line runs from side to side, parallel to
    the sides. It is either a thin line of a color of its own (the paper
    edges, their shadow), or only a change from one picture to the other.

    The photo is cut into SEAM_SECTIONS stretches along the line, kept
    SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM off the sides, and each stretch is
    averaged along the line, which takes out the grain of the pictures.
    In each stretch, a row is a line when its color lies off the straight
    path between the colors 0.4 mm to either side, and a change when those
    two colors differ (half the difference is used, as in
    _fit_seam_between). Either counts by SEAM_MIN_LEVELS and by SEAM_FACTOR
    times its median over the rows looked at. The seam must count in every
    stretch, at one and the same row give or take a pixel.

    The seam can also be both sides of a pale stripe in one picture, such
    as a pole or the divider of a collage. So the rows that count, up to
    GAP_MAX_MM / 2 to either side of the place, are taken as a strip, and
    the parts on either side of it are checked against the paper edges as
    in _seam_across (see _two_sheets, others: the other photos). One
    sheet, or one picture on both sides along most of the seam (see
    _same_picture, everywhere), is no seam.

    Returns "line" when the thin line shows in every stretch, "change"
    when the seam shows in every stretch but not always as a line, and None.
    A picture can change along a straight line too (a level horizon at
    that very place), so the caller only adds a doubt.
    """
    per_mm = nominal_dpi / MM_PER_INCH
    keep = (SHADOW_MAX_MM + GAP_END_KEEP_OFF_MM) * per_mm
    match = 2.0 * PRINT_MATCH_MM * per_mm
    step = max(1, int(round(0.4 * per_mm)))
    frames = _side_frames(box.center, box.width, box.height, box.angle)

    def depth_of(index):
        return box.height if index == 0 else box.width

    found = None
    for index, place in _pair_places(box, dpi):
        middle, along, inward, length = frames[index]
        stretch = int(length - 2.0 * keep) // SEAM_SECTIONS
        if stretch < 4:
            continue
        use = stretch * SEAM_SECTIONS
        reach = GAP_MAX_MM / 2.0 * per_mm
        t0 = max(0, int(math.floor(place - match - reach))) - 2 * step - 2
        t1 = min(int(depth_of(index)), int(math.ceil(place + match + reach))) + 2 * step + 3
        strip = _sample_strip(pixels, middle - along * (use / 2.0), along, inward, use, t0, t1)
        if strip is None:
            continue
        strip = strip.astype(np.float32) * _level_scale(pixels)
        if strip.ndim == 2:
            strip = strip[:, :, None]
        means = strip.reshape(t1 - t0, SEAM_SECTIONS, stretch, -1).mean(axis=2)
        before, center, after = means[:-2 * step], means[step:-step], means[2 * step:]
        change = np.abs(after - before).max(axis=2) / 2.0
        # How far the color of a row lies off the path from before to after.
        path = after - before
        length2 = np.maximum((path * path).sum(axis=2, keepdims=True), 1e-6)
        share = np.clip(((center - before) * path).sum(axis=2, keepdims=True) / length2, 0.0, 1.0)
        off = np.abs(center - before - share * path).max(axis=2)
        scores = []
        for measure in (off, change):
            usual = np.median(measure, axis=0, keepdims=True)
            scores.append(measure / np.maximum(SEAM_MIN_LEVELS, SEAM_FACTOR * usual))
        line, either = scores[0], np.maximum(scores[0], scores[1])
        # A row of a strip lies t0 + step + i + 0.5 pixels in from the side;
        # look only within match of the place, and allow a pixel either way.
        rows = np.arange(len(either)) + t0 + step + 0.5
        near = np.abs(rows - place) <= match
        for name, score in (("line", line), ("change", either)):
            best = np.max([np.roll(score, k, axis=0) for k in (-1, 0, 1)], axis=0)
            if not bool((best[near].min(axis=1) >= 1.0).any()):
                continue
            # The strip: every row that counts in every stretch, within
            # reach of the place.
            counts = np.flatnonzero((best.min(axis=1) >= 1.0)
                                    & (np.abs(rows - place) <= match + reach))
            first, last = float(rows[counts[0]] - 1.0), float(rows[counts[-1]] + 1.0)
            depth = depth_of(index)
            parts = []
            for start, stop in ((0.0, first), (last, depth)):
                center = middle + inward * ((start + stop) / 2.0)
                size = (length, stop - start) if index == 0 else (stop - start, length)
                parts.append(PhotoBox(center=(float(center[0]), float(center[1])),
                                      width=size[0], height=size[1], angle=box.angle))
            if _two_sheets(pixels, parts[0], parts[1], others or [], nominal_dpi,
                           everywhere=True) in ("one", "same"):
                break
            if name == "line":
                return "line"
            found = "change"
            break
    return found


def _bordered_pair(pixels: np.ndarray, box: PhotoBox, dpi: float | None,
                   nominal_dpi: float) -> bool:
    """True when a photo looks like two prints with white borders that touch.

    Two such prints that lie edge to edge show their two borders side by
    side, as one plain band twice as wide as the border along the outer
    sides, and their joint outline can have the size of a print. So the
    white border is measured on all four sides (see _border_width); they
    must agree by 2 x PRINT_MATCH_MM. At each place where a cut would
    part two prints (see _pair_places), the plain band is measured from
    the place out to the picture on each side. It counts when the band
    is twice the border wide and its middle lies at the place, both by 2
    x PRINT_MATCH_MM. A print with a white divider of that width in the
    picture looks the same, so this only adds a doubt.
    """
    per_mm = nominal_dpi / MM_PER_INCH
    match = 2.0 * PRINT_MATCH_MM * per_mm
    places = _pair_places(box, dpi)
    if not places:
        return False
    frames = _side_frames(box.center, box.width, box.height, box.angle)
    widths = []
    for frame in frames:
        widths.append(_border_width(pixels, frame, nominal_dpi))
        if widths[-1] <= 0.0:
            # A side with no border: the other sides need not be measured.
            return False
    if max(widths) - min(widths) > match:
        return False
    border = float(np.median(widths))
    for index, place in places:
        middle, along, inward, length = frames[index]
        start = middle + inward * place
        back = _border_width(pixels, (start, along, -inward, length), nominal_dpi)
        ahead = _border_width(pixels, (start, along, inward, length), nominal_dpi)
        if (back > 0.0 and ahead > 0.0 and abs(back + ahead - 2.0 * border) <= match
                and abs(ahead - back) / 2.0 <= match):
            return True
    return False


def _output_order(boxes: list[PhotoBox]) -> list[PhotoBox]:
    """Sort top to bottom, then left to right.

    A photo joins a row when its center is within half a photo height of the
    center of the row's first photo.
    """
    rows: list[list[PhotoBox]] = []
    for box in sorted(boxes, key=lambda b: b.center[1]):
        if rows:
            first = rows[-1][0]
            if box.center[1] - first.center[1] <= 0.5 * first.height:
                rows[-1].append(box)
                continue
        rows.append([box])
    ordered: list[PhotoBox] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda b: b.center[0]))
    return ordered


def _recover_touching_layout(pixels, dpi, pixel_height, result):
    """Try the built-in stepped layout in scan and occupied-group coordinates."""
    if result.background_is_dark or not 1 <= len(result.photos) <= 5:
        return
    if len(result.photos) == 5 and not any(DOUBT_CUT_CROSSES in p.doubts for p in result.photos):
        return
    h, w = pixels.shape[:2]
    polygons = [p.corners() for p in result.photos]
    corners = np.concatenate(polygons)
    # Retain glass for the edge fits, including the shorter stack's shelf.
    rim = max(3, round(.008 * min(np.ptp(corners, axis=0))))
    left, top = np.clip(np.floor(corners.min(axis=0)) - rim, (0, 0), (w, h)).astype(int)
    right, bottom = np.clip(np.ceil(corners.max(axis=0)) + rim, (0, 0), (w, h)).astype(int)
    windows = [(0, 0, w, h)]
    if max(left, top, w - right, h - bottom) > rim:
        windows.append((left, top, right, bottom))
    for x, y, end_x, end_y in windows:
        width, height = end_x - x, end_y - y
        if min(width, height) < 320 or max(width, height) > 2 * min(width, height):
            continue
        ratio = height * pixel_height / width
        if not (1.08 < ratio < 1.5 or 1/1.5 < ratio < 1/1.08):
            continue
        scale = 320 / max(width, height)
        mask = np.zeros((round(height * scale), round(width * scale)), np.uint8)
        for poly in polygons:
            cv2.fillConvexPoly(mask, np.rint((poly - (x, y)) * scale).astype(np.int32), 1)
        if mask.mean() < .86:
            continue
        if (x, y, end_x, end_y) != windows[0] and not _glass_outside_group(pixels, x, y, end_x, end_y):
            continue
        if _try_touching_layout(pixels[y:end_y, x:end_x], dpi, pixel_height, result,
                                (x, y), (w, h)):
            return


def _glass_outside_group(pixels, x, y, right, bottom):
    """Verify that removing the margins only trims exposed lid."""
    stride = max(1, max(pixels.shape[:2]) // 480)
    strips = [pixels[:y:stride, ::stride], pixels[bottom::stride, ::stride],
              pixels[y:bottom:stride, :x:stride], pixels[y:bottom:stride, right::stride]]
    channels = pixels.shape[2] if pixels.ndim == 3 else 1
    samples = np.concatenate([s.reshape(-1, channels) for s in strips])
    samples = samples.astype(np.float32) * _level_scale(pixels)
    lid = np.median(samples, axis=0)
    return lid.min() >= 130 and (abs(samples - lid).max(axis=1) > 20).mean() < .003


def _try_touching_layout(pixels, dpi, pixel_height, result, origin, scan_size):
    h, w = pixels.shape[:2]
    joined = any(JOINED_DOUBTS.intersection(p.doubts) for p in result.photos)
    cut_warning = any(DOUBT_CUT_CROSSES in p.doubts for p in result.photos)
    five = len(result.photos) == 5
    quads = touching_layout(pixels, pixel_height) if not five else None
    measured = rounded_layout(pixels, pixel_height) if not five else None
    paired_openings = False
    if measured is not None:
        physical_quads, complete = measured
        if quads is None or complete:
            # Preserve the photographic fit when both methods agree on the
            # cuts. Its long edges also work when rounded tips are clipped.
            agree = (quads is not None and quads.shape == physical_quads.shape
                     and np.max(np.abs(quads - physical_quads) / (w, h)) < .012)
            if not agree:
                quads = physical_quads
            paired_openings = True
    possible_joins = None
    continuous = False
    if quads is None or not paired_openings:
        guided = size_guided_layout(pixels, pixel_height)
        if guided is not None:
            proposed, joins, through = guided
            # Four rounded outer corners and uninterrupted paper on both
            # sides can contradict a five-crop fit based on picture changes.
            if quads is None or (through and len(proposed) < len(quads)):
                quads, possible_joins, continuous = proposed, joins, through
                paired_openings = True
    inferred = False
    if quads is None:
        if not (joined or cut_warning):
            return
        missing_edge = any(DOUBT_EDGE_NOT_MEASURED in p.doubts for p in result.photos)
        if five or (len(result.photos) != 1 and not (cut_warning or missing_edge)):
            return
        common = size_guided_layout(pixels, pixel_height, infer_seams=True)
        if common is None:
            return
        quads, possible_joins, _ = common
        # Keep a plausible grouping of whole panels. For multiple crops the
        # replacement must repair a panel clipped or divided by the first pass.
        if len(result.photos) > 1 and all(
            any(_overlap_area(old.corners(), quad + origin) >= .92 * cv2.contourArea(quad.astype(np.float32))
                for old in result.photos) for quad in quads
        ):
            return
        inferred = True
    boxes = []
    for index, quad in enumerate(quads + origin):
        rect = cv2.minAreaRect(quad.astype(np.float32))
        center, width, height, angle = _normalize_rect(cv2.boxPoints(rect))
        box = PhotoBox(center, width, height, angle, inferred_layout=inferred)
        physical = box.side_lengths(1, pixel_height)
        if dpi is not None and (min(physical) < MIN_SHORT_SIDE_INCHES * dpi
                                or max(physical) < MIN_LONG_SIDE_INCHES * dpi):
            return
        box.touches_border = bool((quad <= 1).any() or (quad >= np.subtract(scan_size, 1)).any())
        if box.touches_border:
            box.doubts.append(DOUBT_TOUCHES_BORDER)
        if possible_joins is not None and possible_joins[index]:
            box.doubts.append(DOUBT_GAP_INSIDE)
        box.doubts.append(DOUBT_MAY_BE_ONE)
        _warn_about_size(box, dpi)
        boxes.append(box)
    if five and not continuous:
        # Five boxes can still include a joined pair and two pieces of one
        # print. Require a warned crop to cross two independently measured
        # sheets before revising an existing five-crop result.
        if not any(sum(_overlap_area(old.corners(), b.corners()) > .15 * old.width * old.height
                       for b in boxes) >= 2 for old in result.photos if DOUBT_CUT_CROSSES in old.doubts):
            return
    if len(result.photos) > 1:
        boxes = _match_touching_layout(result.photos, boxes, paired_openings=paired_openings,
                                       guided=possible_joins is not None)
    if boxes:
        result.photos = _output_order(boxes)
        if inferred:
            result.doubts.append(DOUBT_INFERRED_LAYOUT)
        return True


def _match_touching_layout(original, candidate, *, paired_openings=False, guided=False):
    """Keep reliable crops and account for the area of every uncertain cut."""
    combined = []
    assigned = set()
    uncertain = []
    for old in original:
        if guided and DOUBT_EDGE_NOT_MEASURED in old.doubts:
            # A pale end can disappear from the initial crop. Restore it
            # only when the new box contains that crop and three sides agree.
            oc = old.corners()
            extent = np.r_[oc.min(axis=0), oc.max(axis=0)]
            matches = []
            for part in candidate:
                pc = part.corners()
                overlap = _overlap_area(oc, pc)
                same = np.abs(extent - np.r_[pc.min(axis=0), pc.max(axis=0)])
                if (overlap >= .96 * old.width * old.height
                        and overlap >= .70 * part.width * part.height
                        and sum(same <= .012 * min(part.width, part.height)) >= 3):
                    matches.append(part)
            if len(matches) == 1:
                uncertain.append(matches[0])
                continue
        if DOUBT_CUT_CROSSES in old.doubts or (guided and JOINED_DOUBTS.intersection(old.doubts)):
            uncertain.append(old)
            continue
        parts = _inside_box(old, candidate)
        if not parts or any(id(p) in assigned for p in parts):
            return None
        assigned.update(id(p) for p in parts)
        overlap = [_overlap_area(old.corners(), p.corners()) for p in parts]
        if (sum(overlap) < .85 * old.width * old.height
                or any(a < .96 * p.width * p.height for a, p in zip(overlap, parts))):
            return None
        if len(parts) == 1:
            combined.append(old)
            continue
        # A whole column can look like a single clean crop to the size
        # check. Two measured corner openings corroborate each new cut.
        if not paired_openings and not JOINED_DOUBTS.intersection(old.doubts):
            return None
        combined.extend(parts)
    remaining = [p for p in candidate if id(p) not in assigned]
    if not uncertain or not remaining:
        return combined if not uncertain and not remaining else None
    # A cut across a picture can bisect a real print or produce overlapping
    # old boxes. Compare their union with the newly measured prints, while
    # still requiring sufficient coverage of every individual box.
    if (not _layout_covered(uncertain, remaining, .85)
            or not _layout_covered(remaining, uncertain, .96)):
        return None
    for p in remaining:
        p.doubts.append(DOUBT_CUT_CROSSES)
    return combined + remaining


def _layout_covered(boxes, covering, fraction):
    polygons = [p.corners() for p in boxes + covering]
    corners = np.concatenate(polygons)
    origin = corners.min(axis=0)
    scale = 600 / np.ptp(corners, axis=0).max()
    polygons = [np.rint((poly - origin) * scale).astype(np.int32) for poly in polygons]
    width, height = np.concatenate(polygons).max(axis=0) + 1
    union = np.zeros((height, width), np.uint8)
    for poly in polygons[len(boxes):]:
        cv2.fillConvexPoly(union, poly, 1)
    box = np.empty_like(union)
    for poly in polygons[:len(boxes)]:
        box.fill(0)
        cv2.fillConvexPoly(box, poly, 1)
        if np.count_nonzero(box & union) < fraction * np.count_nonzero(box):
            return False
    return True


def _warn_about_size(box, dpi):
    if dpi is None:
        box.warnings.append(WARN_SIZE_SKIPPED)
    elif not _size_is_known(box.width, box.height, dpi):
        box.warnings.append(WARN_SIZE)
    elif _ratio_is_off(box.width, box.height, dpi):
        box.warnings.append(WARN_RATIO)


DOUBT_BATCH_JOIN = "this crop covers several positions in the reviewed layout; check the paper edges"
DOUBT_BATCH_SPLIT = "several crops occupy one position in the reviewed layout; check for a single sheet"


@_keeps_scan_results
def _measure_slot(pixels, slot, dpi, nominal_dpi, pixel_height):
    """Refit on the original pixels. A window edge cannot supply a paper edge."""
    h, w = pixels.shape[:2]
    corners = slot.corners()
    margin = .16 * min(slot.width, slot.height)
    left, top = np.maximum(0, np.floor(corners.min(0) - margin)).astype(int)
    right, bottom = np.minimum((w, h), np.ceil(corners.max(0) + margin)).astype(int)
    if min(right - left, bottom - top) < 32:
        return None
    local, _ = _separate_regions(pixels[top:bottom, left:right], dpi, nominal_dpi,
                                 pixel_height=pixel_height)
    for box in local.photos:
        points = box.corners() + (left, top)
        if (np.any(points.min(0) <= (left + 2, top + 2))
                or np.any(points.max(0) >= (right - 2, bottom - 2))):
            continue
        if np.linalg.norm(points - corners, axis=1).max() < .09 * min(slot.width, slot.height):
            return replace(box, center=(box.center[0] + left, box.center[1] + top))
    return None


def _reviewed_whole_sheet(pixels, dpi, nominal_dpi, a, b, others):
    """Reunite two inferred panels only across an unmeasured, shared edge."""
    if not (a.inferred_layout and b.inferred_layout):
        return None
    outward, _, ends = _facing_ends(a, b)
    separation = max(abs((end - start) @ outward) for start, end, _ in ends)
    if separation > max(2, _touching_px(nominal_dpi)):
        return None
    whole = _joined_box(a, b, dpi)
    if (not _layout_covered([whole], [a, b], .98)
            or _two_sheets(pixels, a, b, others, nominal_dpi) in (None, "two", "step")):
        return None
    whole.doubts.append("the reviewed layout keeps this sheet whole across an inferred seam")
    return whole


def _slot_has_paper(pixels, slot, nominal_dpi):
    """Check the middle of an unmatched position against the measured lid."""
    work = _working_copy(pixels, nominal_dpi)
    bg, spread, _ = _lid_band(work, _work_dpi(nominal_dpi))
    scale = np.array(work.shape[1::-1]) / pixels.shape[1::-1]
    center = np.array(slot.center)
    half = min(slot.width, slot.height) * .22
    lo = np.clip(((center - half) * scale).astype(int), 0, work.shape[1::-1])
    hi = np.clip(((center + half) * scale).astype(int), 0, work.shape[1::-1])
    patch = work[lo[1]:hi[1], lo[0]:hi[0]]
    return patch.size > 0 and (np.abs(patch - bg).max(axis=2) > max(20, 4 * spread)).mean() > .5


def _apply_batch_layout(pixels, dpi, nominal_dpi, pixel_height, result, layout):
    slots = layout.align(result.photos, pixel_height, dpi)
    if not slots:
        return
    # Assign by visible area. Keep independently measured crops, including
    # every extra sheet. A clean empty slot contributes no output.
    overlap = np.array([[_overlap_area(p.corners(), slot.corners()) for slot in slots]
                        for p in result.photos])
    slot_area = np.array([s.width * s.height for s in slots])
    sheet_area = np.array([p.width * p.height for p in result.photos])
    inside = overlap > .85 * slot_area
    parts = overlap > .85 * sheet_area[:, None]
    combined = {}
    for j in range(len(slots)):
        pieces = np.flatnonzero(parts[:, j])
        if len(pieces) > 1 and overlap[pieces, j].sum() > .85 * slot_area[j]:
            if len(pieces) == 2 and not any(i in combined for i in pieces):
                a, b = [result.photos[i] for i in pieces]
                others = [p for p in result.photos if p is not a and p is not b]
                whole = _reviewed_whole_sheet(pixels, dpi, nominal_dpi, a, b, others)
                if whole is not None:
                    combined[pieces[0]] = whole
                    combined[pieces[1]] = None
                    continue
            for i in pieces:
                result.photos[i].doubts.append(DOUBT_BATCH_SPLIT)

    kept = []
    for i, old in enumerate(result.photos):
        if i in combined:
            if combined[i] is not None:
                kept.append(combined[i])
            continue
        positions = np.flatnonzero(inside[i])
        if len(positions) < 2 or overlap[i, positions].sum() < .82 * sheet_area[i]:
            kept.append(old)
            continue
        measured = []
        for j in positions:
            if np.count_nonzero(overlap[:, j] > .1 * slot_area[j]) != 1:
                break
            box = _measure_slot(pixels, slots[j], dpi, nominal_dpi, pixel_height)
            if box is None:
                break
            measured.append(box)
        neighbours = [p for p in result.photos if p is not old]
        # A narrow printed stripe can look like two paper edges in the
        # local windows. Check its ends against the full scan before cutting.
        if (len(measured) == len(positions) and _layout_covered([old], measured, .85)
                and all(_two_sheets(pixels, a, b, neighbours + [p for p in measured if p is not a and p is not b],
                                    nominal_dpi) in (None, "two")
                        for i_a, a in enumerate(measured) for b in measured[i_a + 1:])):
            for box in measured:
                box.doubts.append(DOUBT_MAY_BE_ONE)
            kept.extend(measured)
        else:
            old.doubts.append(DOUBT_BATCH_JOIN)
            kept.append(old)
    for j in np.flatnonzero(overlap.max(axis=0) < .05 * slot_area):
        box = _measure_slot(pixels, slots[j], dpi, nominal_dpi, pixel_height)
        if box is None:
            if _slot_has_paper(pixels, slots[j], nominal_dpi):
                result.doubts.append(f"paper may have been left out at position {j + 1} in the reviewed layout")
        elif not any(_overlap_area(p.corners(), box.corners()) > .05 * box.width * box.height for p in kept):
            kept.append(box)
    result.photos = _output_order(kept)


@_keeps_scan_results
def detect_photos(pixels: np.ndarray, dpi: float | None, *, pixel_height: float = 1.0,
                  layout: BatchLayout | None = None) -> DetectResult:
    """Find every photo in a scan.

    pixels: (H, W) grayscale or (H, W, 3) RGB, uint8 or uint16.
    dpi: scan resolution, or None when unknown. Without it the size check is
        skipped and the minimum size rule uses the scan area.

    pixel_height is the physical height of a pixel divided by its width.
    layout optionally supplies additional search positions from a reviewed scan.

    The photos come back in output order with warnings and doubts filled in.

    Prints that lie close together come out of the first look as one
    region. So the scan is also searched for straight gaps between prints
    (_find_gaps), and looked at a second time with the regions cut along
    the gaps. The gaps may also show another lid color than the band along
    the scan edges, which was then a picture; the second look uses that
    color. The result of the second look is returned when its photos are
    less doubted than those of the first (see _standing).

    On a light lid, a cut through a region that the first look took for
    one photo must rest on the paper edges: a stripe or a line in one
    picture is not a gap (see _judge_cuts). A box that still holds a gap
    which tapers to a point, where two prints touch at a corner, is cut
    through the point of contact when the parts confirm both measured
    paper edges (see _split_tapered_gaps). At the end, photos that are
    parts of one sheet are joined (see _join_one_sheet). A photo with a
    corner of bare lid gets a doubt (see _lid_notch), and so does a photo
    that may be two prints edge to edge (see _seam_across).
    """
    if pixels.ndim == 3 and pixels.shape[2] > 3:
        pixels = pixels[:, :, :3]
    if dpi is not None and dpi <= 0:
        dpi = None
    nominal_dpi = _nominal_dpi(pixels.shape, dpi)
    result, gaps = _separate_regions(pixels, dpi, nominal_dpi, pixel_height=pixel_height)
    retained_cut_doubts = []
    # A second attempt to carry a gap past its tip needs an independently
    # measured paper size. Without at least two references, a collage cut
    # into equal halves can make its own apparent print format.
    references = [p for p in result.photos if not JOINED_DOUBTS.intersection(p.doubts)]
    if (not result.background_is_dark and len(references) >= 2
            and len(references) < len(result.photos)):
        candidate, candidate_gaps = _separate_regions(pixels, dpi, nominal_dpi, recover=True, pixel_height=pixel_height)
        recovered = _recovered_prints(result.photos, candidate.photos, nominal_dpi,
                                      candidate_gaps.unsure_partners if candidate_gaps is not None else None)
        if (recovered is not None and candidate_gaps is not None
                and _keeps_visible_paper(result.photos, recovered, gaps, candidate_gaps, pixels.shape)
                and _separated_by_shade(result.photos, recovered, pixels, nominal_dpi, candidate_gaps)):
            # Keep independent crops at their original corners, including
            # the doubt on both ends of any newly measured uncertain pair.
            for measured, kept in zip(candidate.photos, recovered):
                if DOUBT_CUT_CROSSES in measured.doubts and DOUBT_CUT_CROSSES not in kept.doubts:
                    retained_cut_doubts.append(kept)
                if DOUBT_MAY_BE_ONE in measured.doubts and DOUBT_MAY_BE_ONE not in kept.doubts:
                    kept.doubts.append(DOUBT_MAY_BE_ONE)
            candidate.photos = _output_order(recovered)
            result, gaps = candidate, candidate_gaps
    if (nominal_dpi <= GAP_DPI and gaps is not None and not result.background_is_dark
            and any(DOUBT_CUT_CROSSES in p.doubts for p in result.photos)):
        if len(result.photos) >= 3:
            _low_resolution_pairs(pixels, dpi, nominal_dpi, result, gaps)
        nested = any(_inside_box(p, [q for q in result.photos if q is not p]) for p in result.photos)
        if nested:
            candidate, better_gaps = _separate_regions(pixels, dpi, nominal_dpi, recover=True, pixel_height=pixel_height)
            if better_gaps is not None:
                intermediate = list(candidate.photos)
                tolerance = GAP_MAX_MM * nominal_dpi / MM_PER_INCH / 2
                for i, child in enumerate(intermediate):
                    matches = [p for p in result.photos if not JOINED_DOUBTS.intersection(p.doubts)
                               and np.linalg.norm(child.corners() - p.corners(), axis=1).max() <= tolerance]
                    if len(matches) == 1:
                        intermediate[i] = matches[0]
                # The carried gap must explain an interruption in bare lid on
                # this first partition. Inspect a remaining pair on its own seam.
                if _separated_by_shade(result.photos, intermediate, pixels, nominal_dpi, better_gaps):
                    before = len(candidate.photos)
                    _low_resolution_pairs(pixels, dpi, nominal_dpi, candidate, better_gaps)
                    if len(candidate.photos) > before:
                        checked = _supported_layout(pixels, result, candidate, better_gaps, nominal_dpi)
                        if checked is not None and _keeps_visible_paper(
                                result.photos, checked, gaps, better_gaps, pixels.shape):
                            candidate.photos = _output_order(checked)
                            result, gaps = candidate, better_gaps
    if not result.background_is_dark:
        for photo in result.photos:
            others = [other for other in result.photos if other is not photo]
            if set(photo.doubts) & JOINED_DOUBTS:
                continue
            if _lid_notch(pixels, photo, others, nominal_dpi):
                photo.doubts.append(DOUBT_LID_CORNER)
            # A photo at the scan border has the border doubt whatever its
            # crop. It says nothing about two prints in one box.
            elif (dpi is not None and not set(photo.doubts) - {DOUBT_TOUCHES_BORDER}
                  and _seam_across(pixels, photo, dpi, others)):
                photo.doubts.append(DOUBT_GAP_INSIDE)
            elif (_pair_seam(pixels, photo, dpi, nominal_dpi, others) is not None
                  or _bordered_pair(pixels, photo, dpi, nominal_dpi)):
                photo.doubts.append(DOUBT_GAP_INSIDE)
    if not result.background_is_dark:
        _cut_runs_on(result.photos, nominal_dpi)
        _left_out_doubts(result, pixels.shape, dpi, nominal_dpi)
    # The retry can reveal that a cut crosses a picture on a retained
    # print. Keep that measurement without suppressing the separate seam
    # and low-resolution checks above, which also inspect its doubts.
    for photo in retained_cut_doubts:
        photo.doubts.append(DOUBT_CUT_CROSSES)
    _recover_touching_layout(pixels, dpi, pixel_height, result)
    if layout is not None:
        _apply_batch_layout(pixels, dpi, nominal_dpi, pixel_height, result, layout)
    if not result.background_is_dark:
        _photos_inside_photos(result)
        if (gaps is not None and gaps.other_lid and gaps.lid is not None
                and _picture_left_at_edge(pixels, result.photos, gaps.lid, nominal_dpi)):
            result.doubts.append(DOUBT_EDGE_PICTURE_LEFT)
    for photo in result.photos:
        if _exceeds_print_aspect(photo, pixel_height):
            photo.doubts.append(DOUBT_PRINT_ASPECT)
    return result


def _separate_regions(pixels: np.ndarray, dpi: float | None, nominal_dpi: float,
                      recover: bool = False, pixel_height: float = 1.0) -> tuple[DetectResult, _Gaps | None]:
    """Separate the regions and put parts of one sheet back together."""
    result, split, gaps = _two_looks(pixels, dpi, nominal_dpi, recover, pixel_height)
    tapered = _split_tapered_gaps(pixels, dpi, nominal_dpi, result, gaps)
    result = _join_one_sheet(pixels, result, dpi, nominal_dpi, split, tapered,
                             () if gaps is None or split is None else gaps.anchored,
                             gaps.unsure_partners if recover and gaps is not None else None, pixel_height)
    return result, gaps


def _half_seam(pixels: np.ndarray, box: PhotoBox, per_mm: float):
    """Fit a possible seam between two equal prints at low resolution.

    At the sampling limit a paper edge can disappear in individual columns.
    Average the ridge and change in each stretch separately. Look for a
    straight line supported in every stretch, with an actual ridge brighter
    or darker than both pictures over at least half its length.
    """
    index = 0 if box.height > box.width else 2
    _, along, inward, length = _side_frames(box.center, box.width, box.height, box.angle)[index]
    bins = 2 * SEAM_SECTIONS
    stretch = int((1 - 2 * CORNER_SKIP_FRACTION) * length) // bins
    if stretch < 4:
        return None
    use = stretch * bins
    center = np.asarray(box.center)
    reach = round(GAP_MAX_MM * per_mm)
    if reach < 3:
        return None
    strip = _sample_strip(pixels, center - along * use / 2, along, inward, use, -reach, reach + 1)
    if strip is None:
        return None
    strip = strip.astype(np.float32) * _level_scale(pixels)
    if strip.ndim == 2:
        strip = strip[:, :, None]
    step = max(1, round(GAP_SEAM_SIDE_MM * per_mm))
    before, middle, after = strip[:-2 * step], strip[step:-step], strip[2 * step:]
    ridge = np.maximum(middle - np.maximum(before, after), np.minimum(before, after) - middle).max(axis=2)
    change = np.abs(before - after).max(axis=2) / 2

    def scores(measure):
        mean = measure.reshape(len(measure), bins, stretch).mean(axis=2)
        return mean / np.maximum(GAP_SEAM_MIN_LEVELS, SEAM_PEAK_FACTOR * np.median(mean, axis=0))

    line = scores(ridge)
    both = scores(np.maximum(change, ridge))
    slopes = np.tan(np.deg2rad(np.arange(-GAP_SCAN_RANGE, GAP_SCAN_RANGE + GAP_SCAN_STEP / 2,
                                         GAP_SCAN_STEP)))
    offsets = np.arange(-reach // 2, reach // 2 + 1)
    places = (np.arange(bins) + 0.5) * stretch - use / 2
    rows = np.rint(slopes[:, None, None] * places + offsets[None, :, None]).astype(int) + reach - step
    valid = ((rows >= 0) & (rows < len(line))).all(axis=2)
    rows = rows.clip(0, len(line) - 1)
    choices = both[rows, np.arange(bins)]
    ridges = line[rows, np.arange(bins)]
    valid &= (choices >= 1).all(axis=2) & ((ridges >= 1).mean(axis=2) >= 0.5)
    if not valid.any():
        return None
    weight = np.mean(np.minimum(choices, SEAM_FACTOR), axis=2) + np.mean(np.minimum(ridges, SEAM_FACTOR), axis=2)
    si, oi = np.unravel_index(np.where(valid, weight, -np.inf).argmax(), valid.shape)
    center = center + offsets[oi] * inward
    half = (along + slopes[si] * inward) * length / 2
    a, b = center - half, center + half
    fitted = _fit_seam_between(pixels, a, b, per_mm, 1, reach)
    return (a, b) if fitted is None else fitted


def _outer_line(pixels, frame, lid, origin, along, across, dpi, threshold):
    """Fit the lid-to-paper transition on a side, excluding off-glass samples."""
    middle, axis, inward, length = frame
    per_mm = dpi / MM_PER_INCH
    n = int(length * (1 - 2 * CORNER_SKIP_FRACTION))
    margin = int(math.ceil(GAP_MAX_MM * per_mm / 2))
    gap = max(1, int(round(SHADOW_MAX_MM * per_mm / 2)))
    if n < EDGE_SAMPLES_PER_SIDE or margin <= gap:
        return None
    start = middle - axis * n / 2
    strip = _sample_strip(pixels, start, axis, inward, n, -margin, margin + 1,
                          border_value=0)
    if strip is None:
        return None
    if strip.ndim == 2:
        strip = strip[:, :, None]
    dist = np.abs(strip.astype(np.float32) * _level_scale(pixels) - lid).max(axis=2)
    # A transition from exposed lid toward paper must keep the same polarity
    # on either side over half a shadow width. The facing edge of a neighboring
    # sheet has the opposite polarity.
    center = dist[gap:-gap]
    hits = ((dist[:-2 * gap] <= threshold) & (center <= threshold)
            & (dist[gap + 1:len(dist) - gap + 1] > threshold)
            & (dist[2 * gap:] > threshold))
    rows = np.arange(len(hits)) + gap - margin + 0.5
    nearest = np.argmin(np.where(hits, np.abs(rows[:, None]), np.inf), axis=0)
    accepted = hits.any(axis=0)
    points = start + (np.arange(n) + 0.5)[:, None] * axis + rows[nearest, None] * inward
    h, w = pixels.shape[:2]
    for ends in (points - inward * gap, points + inward * gap):
        accepted &= ((ends[:, 0] >= 0) & (ends[:, 0] < w)
                     & (ends[:, 1] >= 0) & (ends[:, 1] < h))
    if accepted.sum() < n / 2:
        return None
    offset = points[accepted] - origin
    fit = _fit_line(offset @ across, offset @ along, 1.0)
    if fit is None or fit[2].sum() < n / 2:
        return None
    return fit[0], fit[1], length


def _separate_outlines(pixels, first, second, gaps, dpi):
    """Check for an actual step or different tilts of the two outer paper sides.

    A divider inside one rectangular print cannot change its long exterior
    edge. Require the lid-to-paper crossings to disagree in the same direction
    both at the lid threshold and deeper in the shadow. Half of each side
    must contribute to each independent straight-line fit.
    """
    if gaps.lid is None:
        return False
    across, along, _ = _facing_ends(first, second)
    origin = (np.asarray(first.center) + second.center) / 2
    step = max(GAP_STEP_MM * dpi / MM_PER_INCH, GAP_STEP_PX)
    frames = [_side_frames(p.center, p.width, p.height, p.angle) for p in (first, second)]
    for sign in (-1, 1):
        sides = [min(edges, key=lambda f: (f[2] @ along) * sign) for edges in frames]
        observations = []
        # A pale margin may have little contrast to the lid. Check a range
        # from bare lid through its shadow. The measured step or kink must
        # persist at several levels spread over half the lid tolerance and
        # agree to within the uncertainty of a fitted edge.
        for level in np.linspace(GAP_LID_TOLERANCE / 2, 2 * GAP_LID_TOLERANCE, 7):
            fits = [_outer_line(pixels, frame, gaps.lid, origin, along, across, dpi, level)
                    for frame in sides]
            if all(fit is not None for fit in fits):
                a, b = fits
                observations.append((level, a[0] - b[0], (a[1] - b[1]) * min(a[2], b[2])))
        if len(observations) < 3:
            continue
        levels, shifts, turns = np.asarray(observations).T
        if np.ptp(levels) < GAP_LID_TOLERANCE / 2:
            continue
        for change in (shifts, turns):
            if (np.ptp(change) <= step and (change.min() > step or change.max() < -step)):
                return True
    return False


def _low_resolution_pairs(pixels, dpi, nominal_dpi, result, gaps):
    """Split an oversized box only if the new parts show independent paper edges."""
    per_mm = nominal_dpi / MM_PER_INCH
    trials = []
    for box in result.photos:
        if DOUBT_CUT_CROSSES not in box.doubts:
            continue
        long = max(box.width, box.height)
        # A half must be tall enough to be a print, as for every gap cut.
        if long / 2 < JOINED_PART_MIN_INCHES * nominal_dpi:
            continue
        trial = _half_seam(pixels, box, per_mm)
        if trial is not None:
            trials.append((box, *trial))
    if not trials:
        return
    finish = len(gaps.segments)
    try:
        gaps.segments.extend((a, b, False, False) for _, a, b in trials)
        candidate, look = _detect(pixels, dpi, nominal_dpi, gaps)
    finally:
        del gaps.segments[finish:]
    if not look.was_cut:
        return
    replacements = {}
    for box, start, end in trials:
        parts = _inside_box(box, candidate.photos)
        if len(parts) != 2:
            continue
        if not _reaches_old_edges(box, parts, GAP_MAX_MM * per_mm / 2):
            continue
        first, second = parts
        # The facing sides must run along the proposed seam. A second
        # proposal in an overlapping coarse box can change the other cuts.
        _, _, ends = _facing_ends(first, second)
        tangent = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-tangent[1], tangent[0]])
        if any(abs(float(((own + other) / 2 - start) @ normal)) > GAP_SAME_MM * per_mm
               for own, other, _ in ends):
            continue
        others = [p for p in candidate.photos if p is not first and p is not second]
        said = _two_sheets(pixels, first, second, others, nominal_dpi, everywhere=True)
        if said == "two" or (said not in ("one", "same", None)
                             and _separate_outlines(pixels, first, second, gaps, nominal_dpi)):
            replacements[id(box)] = parts
    if not replacements:
        return
    # Keep all original rectangles except confirmed pairs. A pack must have
    # at least one independently found rectangle outside any proposed pair.
    kept = [box for box in result.photos if id(box) not in replacements]
    pieces = [piece for parts in replacements.values() for piece in parts]
    if not kept or len({id(piece) for piece in pieces}) != len(pieces):
        return
    recovered = [p for box in result.photos for p in replacements.get(id(box), [box])]
    if _keeps_visible_paper(result.photos, recovered, gaps, gaps, pixels.shape):
        result.photos = _output_order(recovered)


def _reaches_old_edges(box: PhotoBox, inside: list[PhotoBox], tolerance: float) -> bool:
    """The retained prints together reach every measured side of the old region."""
    if not inside:
        return False
    corners = np.concatenate([piece.corners() for piece in inside])
    for middle, _, inward, _ in _side_frames(box.center, box.width, box.height, box.angle):
        if ((corners - middle) @ inward).min() > tolerance:
            return False
    return True


def _supported_layout(pixels: np.ndarray, original: DetectResult, candidate: DetectResult,
                      gaps: _Gaps, dpi: float) -> list[PhotoBox] | None:
    """Check the shapes and measured paper boundaries of a new partition of nested boxes."""
    if len(candidate.photos) <= len(original.photos):
        return None
    for photo in candidate.photos:
        if _inside_box(photo, [other for other in candidate.photos if other is not photo]):
            return None
    tolerance = GAP_MAX_MM * dpi / MM_PER_INCH / 2
    kept = {}
    hosts = []
    for old in original.photos:
        members = _inside_box(old, candidate.photos)
        matches = [p for p in members
                   if np.linalg.norm(p.corners() - old.corners(), axis=1).max() <= tolerance]
        if matches:
            if len(matches) != 1 or id(matches[0]) in kept:
                return None
            kept[id(matches[0])] = old
        elif JOINED_DOUBTS.intersection(old.doubts) and len(members) >= 2:
            if not _reaches_old_edges(old, members, tolerance):
                return None
            hosts.append(old)
        else:
            return None
    references = [p for p in kept.values() if not JOINED_DOUBTS.intersection(p.doubts)]
    if not hosts or not references:
        return None
    pieces = [p for p in candidate.photos if id(p) not in kept]
    if any(len(_inside_box(host, pieces)) < 2 for host in hosts):
        return None
    sizes = np.array([sorted((p.width, p.height)) for p in references])
    for piece in pieces:
        owners = [host for host in hosts if _inside_box(host, [piece])]
        if len(owners) != 1:
            return None
        size = sorted((piece.width, piece.height))
        if not (np.abs(sizes - size).max(axis=1) <= tolerance).any():
            return None
    # Every proposed print must connect to a retained sheet by a measured
    # run of shadowed lid, an open paper gap, or a change in the outer edge.
    small = _gap_copy(pixels, dpi)
    if gaps.slope is not None:
        small = small - gaps.slope
    scale = np.asarray(small.shape[1::-1]) / np.asarray(pixels.shape[1::-1])
    connected = set(kept)
    for _ in pieces:
        last = len(connected)
        for i, first in enumerate(candidate.photos):
            for second in candidate.photos[i + 1:]:
                if (id(first) in connected) == (id(second) in connected):
                    continue
                others = [p for p in candidate.photos if p is not first and p is not second]
                evidence = _two_sheets(pixels, first, second, others, dpi, everywhere=True)
                if evidence in (None, "one", "same"):
                    continue
                if (evidence == "two" or _separate_outlines(pixels, first, second, gaps, dpi)
                        or _shaded_gap_between(first, second, small, gaps.lid, scale, gaps.per_mm)):
                    connected.update((id(first), id(second)))
        if len(connected) == last:
            break
    if len(connected) != len(candidate.photos):
        return None
    return [kept.get(id(p), p) for p in candidate.photos]


def _recovered_prints(original: list[PhotoBox], candidate: list[PhotoBox],
                      nominal_dpi: float,
                      unsure_partners: dict[int, set[int]] | None = None) -> list[PhotoBox] | None:
    """Replace only doubtful regions and preserve each previously found whole print.

    A new partition can split a photo along one of its own picture lines.
    Require each new piece to have both dimensions of a whole photo already
    found independently, with at least two reference prints on the scan.
    Check that every old box survives or is covered by the new parts.
    """
    if len(candidate) <= len(original):
        return None
    tolerance = GAP_MAX_MM * nominal_dpi / MM_PER_INCH / 2.0
    matches = {}
    regions = []
    for old in original:
        # A surviving box has the same four corners, within half a gap
        # width. Return its original crop, including its measured tilt.
        corners = old.corners()
        matching = [i for i, photo in enumerate(candidate)
                    if np.linalg.norm(photo.corners() - corners, axis=1).max() <= tolerance]
        if matching:
            if len(matching) != 1 or matching[0] in matches:
                return None
            matches[matching[0]] = old
        elif JOINED_DOUBTS.intersection(old.doubts):
            regions.append(old)
        else:
            return None
    references = [p for p in matches.values() if not JOINED_DOUBTS.intersection(p.doubts)]
    if len(references) < 2 or not regions:
        return None
    pieces = [p for i, p in enumerate(candidate) if i not in matches]
    for region in regions:
        # A joined region may also surround a previously separate print.
        # Those reference boxes alone cannot account for the region. Its
        # new parts must reach the old extent in all four directions.
        inside = _inside_box(region, pieces)
        if len(inside) < 2:
            return None
        corners = np.concatenate([p.corners() for p in _inside_box(region, candidate)])
        for middle, _, inward, _ in _side_frames(region.center, region.width,
                                                  region.height, region.angle):
            if ((corners - middle) @ inward).min() > tolerance:
                return None
    preserved = {id(candidate[i]) for i in matches}
    for photo in pieces:
        # The ordinary paper-edge check can still find that a proposed
        # separation may divide one sheet. Its pieces cannot confirm a
        # recovery built from that same uncertain line.
        if DOUBT_MAY_BE_ONE in photo.doubts:
            partners = unsure_partners.get(id(photo)) if unsure_partners else None
            if not partners or not partners <= preserved:
                return None
        if not any(_inside_box(region, [photo]) for region in regions):
            return None
        # A print running off the scan only establishes its visible width
        # and height in this orientation. Only fully visible prints can
        # confirm a paper size after a quarter turn.
        sizes = [(other.width, other.height) for other in references]
        if not photo.touches_border:
            sizes.extend((other.height, other.width) for other in references
                         if not other.touches_border)
        if not any(abs(photo.width - width) <= tolerance and abs(photo.height - height) <= tolerance
                   for width, height in sizes):
            return None
    return [matches.get(i, photo) for i, photo in enumerate(candidate)]


def _shaded_gap_between(first: PhotoBox, second: PhotoBox, small: np.ndarray,
                        lid: np.ndarray, scale: np.ndarray, per_mm: float,
                        extensions=()) -> bool:
    """Look between the facing edges for a strip of lid shaded by both sheets."""
    outward, along, ends = _facing_ends(first, second)
    own_start, other_start, _ = ends[0]
    own_end, other_end, _ = ends[1]
    other_side = other_end - other_start
    span = float(other_side @ along)
    if span <= 0 or abs(float(other_side @ outward)) > span * math.tan(math.radians(GAP_SCAN_RANGE)):
        return False
    # The print rows can be staggered. Sample only the length both edges share.
    first_other = float((other_start - own_start) @ along)
    low = max(0.0, first_other)
    high = min(float((own_end - own_start) @ along), first_other + span)
    if high <= low:
        return False
    along_ends = np.array([low, high])[:, None]
    own = own_start + along_ends * along
    other = other_start + (along_ends - first_other) * (other_side / span)
    if np.max(np.abs((other - own) @ outward)) * scale.max() > GAP_MAX_MM * per_mm:
        return False
    start, end = (own + other) * scale / 2.0
    length = float(np.linalg.norm(end - start))
    if length <= GAP_BREAK_MM * per_mm:
        return False
    along = (end - start) / length
    # An independently verified extension covering these facing edges
    # directly measures their divider. Both spans must coincide: a long
    # walk somewhere along a row cannot establish each pair in the row.
    across = np.array([-along[1], along[0]])
    for extension in extensions:
        offset = extension - start
        if np.max(np.abs(offset @ across)) > SHADOW_MAX_MM * per_mm:
            continue
        lo, hi = sorted(offset @ along)
        overlap = min(hi, length) - max(lo, 0)
        if overlap >= GAP_SCAN_SHARE * max(hi - lo, length):
            return True
    supported = _shaded_lid_profile(small, lid, start, along, outward, int(length), per_mm)
    return supported.mean() >= 0.5 and _long_shaded_run(supported, per_mm)


def _shaded_lid_profile(small: np.ndarray, lid: np.ndarray, start: np.ndarray,
                        along: np.ndarray, outward: np.ndarray, length: int,
                        per_mm: float) -> np.ndarray:
    """Locations along a line with a bright, narrow ridge of the shaded lid color."""
    # Allow for a side fitted to either paper edge. Count only narrow ridges
    # that are visibly darker than bare lid and retain its color in shadow.
    near = max(1, int(math.ceil(GAP_MAX_OVERLAP_MM * per_mm)))
    sides = [max(1, int(round(distance * per_mm))) for distance in GAP_BRIGHT_SIDE_MM]
    far = near + max(sides)
    strip = _sample_strip(small, start, along, outward,
                          int(length), -far, far + 1, cv2.INTER_NEAREST, border_value=0)
    strip = strip.reshape(2 * far + 1, int(length), -1)
    middle = slice(far - near, far + near + 1)
    delta = np.asarray(lid).reshape(1, 1, -1) - strip[middle]
    darkest = delta.max(axis=2)
    shaded = ((delta.min(axis=2) >= 0) & (darkest > GAP_LID_TOLERANCE)
              & (darkest <= 2 * GAP_LID_TOLERANCE) & (np.ptp(delta, axis=2) <= LID_GROUP_LEVELS))
    gray = _channel_mean(strip)
    ridge = np.zeros_like(shaded)
    for offset in sides:
        before = gray[middle.start - offset:middle.stop - offset]
        after = gray[middle.start + offset:middle.stop + offset]
        ridge |= gray[middle] - np.maximum(before, after) >= GAP_SEAM_MIN_LEVELS
    return (shaded & ridge).any(axis=0)



def _long_shaded_run(supported: np.ndarray, per_mm: float,
                     missing: np.ndarray | None = None) -> bool:
    # A few isolated shadow-colored pixels in a picture cannot explain the
    # interruption: the old gap search already bridges GAP_BREAK_MM breaks.
    width = max(1, round(SHADOW_MAX_MM * per_mm))
    smooth = cv2.blur(supported.astype(np.float32)[None, :], (width, 1)).ravel() >= 0.5
    if missing is not None:
        smooth &= missing
    boundaries = np.flatnonzero(np.diff(np.r_[False, smooth, False]))
    return bool(len(boundaries) and np.max(boundaries[1::2] - boundaries[::2]) > GAP_BREAK_MM * per_mm)



def _separated_by_shade(original: list[PhotoBox], recovered: list[PhotoBox],
                        pixels: np.ndarray, nominal_dpi: float, gaps: _Gaps) -> bool:
    """Each new piece must face an independently visible shaded separator in its old region."""
    if gaps.lid is None:
        return False
    small = _gap_copy(pixels, nominal_dpi)
    if gaps.slope is not None:
        small = small - gaps.slope
    scale = np.asarray(small.shape[1::-1]) / np.asarray(pixels.shape[1::-1])
    # A carried gap needs an actual interruption of ordinary narrow lid.
    # The ridge must explain that interruption, even if a shadow also runs
    # elsewhere along the two prints' common side. Breaks no longer than
    # GAP_BREAK_MM were already bridged by the ordinary search.
    extensions = []
    for index in gaps.continued:
        first, last, _, _ = gaps.segments[index]
        start, end = first * scale, last * scale
        span = float(np.linalg.norm(end - start))
        along = (end - start) / span
        across = np.array([-along[1], along[0]])
        reach = int(math.ceil(GAP_MAX_OVERLAP_MM * gaps.per_mm))
        thin = _sample_strip(gaps.thin.astype(np.uint8), start, along, across, int(span),
                             -reach, reach + 1, cv2.INTER_NEAREST, border_value=0)
        missing = ~thin.any(axis=0)
        if not missing.any():
            return False
        supported = _shaded_lid_profile(small, gaps.lid, start, along, across, int(span), gaps.per_mm)
        if (supported[missing].mean() < GAP_SCAN_SHARE
                or not _long_shaded_run(supported, gaps.per_mm, missing)):
            return False
        extensions.append(np.stack((start, end)))
    kept = {id(photo) for photo in original} & {id(photo) for photo in recovered}
    new = [photo for photo in recovered if id(photo) not in kept]
    for region in original:
        if id(region) in kept:
            continue
        inside = _inside_box(region, new)
        supported = set()
        for i, first in enumerate(inside):
            for second in inside[i + 1:]:
                if _shaded_gap_between(first, second, small, gaps.lid,
                                       scale, gaps.per_mm, extensions):
                    supported.update((id(first), id(second)))
        if len(supported) != len(inside):
            return False
    return True


def _keeps_visible_paper(original: list[PhotoBox], recovered: list[PhotoBox],
                         before: _Gaps | None, after: _Gaps, shape) -> bool:
    """Every substantial patch of paper in an old crop must still be in one crop.

    The bounding box of a joined region may contain a large empty corner.
    Compare the proposed crop footprints with the visible lid at gap-search
    resolution. Bare lid and narrow shadows along a paper edge can be left
    out. An interior patch which neither look measured as lid, or an area
    of paper counted in two crops, invalidates the new partition.
    """
    h, w = after.thin.shape
    scale = np.array([w / shape[1], h / shape[0]])
    old = np.zeros((h, w), np.uint8)
    covered = np.zeros_like(old)
    overlap = np.zeros_like(old)
    for p in original:
        polygon = np.round(p.corners() * scale - 0.5).astype(np.int32)
        cv2.fillConvexPoly(old, polygon, 1)
    for p in recovered:
        # Inset only the mask used to test for overlap, by the width of
        # the paper edge's shadow. The output crop keeps its four sides.
        inset = SHADOW_MAX_MM * after.per_mm / scale[0]
        inner = replace(p, width=max(0.0, p.width - 2 * inset),
                        height=max(0.0, p.height - 2 * inset))
        polygon = np.round(inner.corners() * scale - 0.5).astype(np.int32)
        area = np.zeros_like(old)
        cv2.fillConvexPoly(area, polygon, 1)
        if (area & overlap).any():
            return False
        overlap |= area
        polygon = np.round(p.corners() * scale - 0.5).astype(np.int32)
        cv2.fillConvexPoly(covered, polygon, 1)
    missing = (old > 0) & (covered == 0) & ~(after.thin | after.broad)
    if before is not None:
        missing &= ~(before.thin | before.broad)
    # Shadows cast outside paper can be as wide as SHADOW_MAX_MM. An
    # uncovered patch with a larger radius lies inside an omitted print.
    radius = max(1, int(math.ceil(SHADOW_MAX_MM * after.per_mm)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return not cv2.erode(missing.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                         borderValue=0).any()


def _cut_runs_on(photos: list[PhotoBox], nominal_dpi: float) -> None:
    """Doubt a photo that the line of an unsure cut crosses from side to side.

    Two photos that were separated along a straight line, and may be one
    photo (DOUBT_MAY_BE_ONE), face each other along it. When that line
    carried on runs across another photo next to them in its way (within
    GAP_MAX_MM), and parts it into two parts of at least
    JOINED_PART_MIN_INCHES, either the cut is a line in one picture, or the
    prints along the line touch there too and the other photo holds two of
    them. Only one of the two can be right, so the other photo gets
    DOUBT_CUT_RUNS_ON when it has no doubt of its own (other than touching
    the scan border).
    """
    per_mm = nominal_dpi / MM_PER_INCH
    near = GAP_MAX_MM * per_mm
    part = JOINED_PART_MIN_INCHES * nominal_dpi
    unsure = [photo for photo in photos if DOUBT_MAY_BE_ONE in photo.doubts]
    lines = []
    for i, first in enumerate(unsure):
        a = first.corners()
        for second in unsure[i + 1:]:
            b = second.corners()
            for j in range(4):
                p0, p1 = a[j], a[(j + 1) % 4]
                way = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
                normal = np.array([-way[1], way[0]])
                for k in range(4):
                    q0, q1 = b[k], b[(k + 1) % 4]
                    other = (q1 - q0) / max(float(np.linalg.norm(q1 - q0)), 1e-9)
                    if abs(float(way @ other)) < math.cos(math.radians(CUT_EDGE_MAX_DEGREES)):
                        continue
                    if abs(float((q0 + q1 - p0 - p1) @ normal)) / 2.0 > near:
                        continue
                    # The two edges face each other along a stretch.
                    s0, s1 = sorted((float((q0 - p0) @ way), float((q1 - p0) @ way)))
                    span = float(np.linalg.norm(p1 - p0))
                    if min(s1, span) - max(s0, 0.0) <= 0:
                        continue
                    middle = (p0 + p1 + q0 + q1) / 4.0
                    ends = [float((c - middle) @ way) for c in np.vstack((a, b))]
                    lines.append((middle, way, min(ends), max(ends)))
    for photo in photos:
        if set(photo.doubts) - {DOUBT_TOUCHES_BORDER}:
            continue
        c = photo.corners()
        for middle, way, low, high in lines:
            normal = np.array([-way[1], way[0]])
            side = (c - middle) @ normal
            if min(float(side.max()), float(-side.min())) < part:
                continue
            along = (c - middle) @ way
            if float(along.min()) > high + near or float(along.max()) < low - near:
                continue
            if float(along.min()) < high - near and float(along.max()) > low + near:
                # It lies beside the cut, not in its way.
                continue
            photo.doubts.append(DOUBT_CUT_RUNS_ON)
            break


def _picture_left_at_edge(pixels: np.ndarray, photos: list[PhotoBox], lid: np.ndarray,
                          nominal_dpi: float) -> bool:
    """True when a picture along a scan edge lies outside every photo.

    Used when the gaps showed another lid color than the band along the
    scan edges (_Gaps.other_lid): the band color is then a picture that
    runs off the scan, such as a pale sky. Every place of the band that
    has that picture belongs to a print, so it must lie inside a photo.
    A print whose picture has the color of the band there and the lid
    color inside, or a print that was not found at all, leaves such
    places outside every box.

    A place of the band counts when its color, after a median over a few
    pixels against noise, is within LID_GROUP_LEVELS of the band color and
    closer to it than to the lid of the gaps. Places within LID_RING_MM[1]
    of a box are left out: the lid is darker there. The check fires when
    such places run along a scan edge for GAP_RUN_MM or more.
    """
    if not photos:
        return False
    work = _working_copy(pixels, nominal_dpi)
    work_dpi = _work_dpi(nominal_dpi)
    background, _, band = _lid_band(work, work_dpi)
    h, w = work.shape[:2]
    whole = np.zeros((h, w), bool)
    for line in _band_lines(work, work_dpi):
        whole[line] = True
    smooth = cv2.medianBlur(np.ascontiguousarray(work, dtype=np.float32), 5)
    smooth = smooth.reshape(h, w, -1)
    to_band = np.abs(smooth - np.asarray(background, np.float32)[None, None, :]).max(axis=2)
    to_lid = np.abs(smooth - np.asarray(lid, np.float32)[None, None, :]).max(axis=2)
    picture = whole & (to_band <= LID_GROUP_LEVELS) & (to_band < to_lid)
    if not picture.any():
        return False
    inside = np.zeros((h, w), np.uint8)
    scale = np.array([w / pixels.shape[1], h / pixels.shape[0]])
    grow = 2.0 * LID_RING_MM[1] * nominal_dpi / MM_PER_INCH
    for photo in photos:
        box = PhotoBox(center=photo.center, width=photo.width + grow,
                       height=photo.height + grow, angle=photo.angle)
        cv2.fillPoly(inside, [np.round(box.corners() * scale - 0.5).astype(np.int32)], 1)
    left = picture & (inside == 0)
    run_px = GAP_RUN_MM * work_dpi / MM_PER_INCH
    for along in (left[:h // 2].any(axis=0), left[h // 2:].any(axis=0),
                  left[:, :w // 2].any(axis=1), left[:, w // 2:].any(axis=1)):
        padded = np.concatenate(([0], along.astype(np.int8), [0]))
        changes = np.flatnonzero(np.diff(padded))
        if len(changes) and int((changes[1::2] - changes[::2]).max()) >= run_px:
            return True
    return False


def _photos_inside_photos(result: DetectResult) -> None:
    """Doubt the scan when the box of one photo holds the middle of another.

    Prints lie side by side on the glass, so no print holds the middle of
    another one. A region whose box does is a net of lid between the
    prints: the lid was read as a lighter color, such as the white border
    of prints that run off the scan, and the bare lid between the prints
    came out as one region. The prints are then found without the part
    that has the color taken for the lid.
    """
    if DOUBT_PHOTOS_INSIDE in result.doubts:
        return
    for photo in result.photos:
        outline = photo.corners().astype(np.float32).reshape(-1, 1, 2)
        for other in result.photos:
            if other is not photo and cv2.pointPolygonTest(
                    outline, (float(other.center[0]), float(other.center[1])), False) > 0:
                result.doubts.append(DOUBT_PHOTOS_INSIDE)
                return


def _left_out_doubts(result: DetectResult, shape, dpi: float | None,
                     nominal_dpi: float) -> None:
    """Doubt photos that may have lost a part that was dropped as too small.

    A print whose picture holds a lid-colored stripe, band or grid shows
    up as several regions. The size rules drop the regions that are too
    small to be a photo (see _rough_regions). Dropped regions that no
    final box holds are grouped when they lie within GAP_JOIN_MAX_MM of
    each other. A group belongs to the photo it comes closest to, when
    that is within GAP_JOIN_MAX_MM. When its pieces lie beside a side of
    that photo (LEFT_OUT_BESIDE_SHARE) and together cover most of the
    length of the side (LEFT_OUT_SPAN_SHARE), they may be the rest of that
    print: the photo gets DOUBT_PIECE_LEFT_OUT. A group of two or more
    regions that together are as large as the smallest photo may be one
    print cut into pieces: the scan gets DOUBT_PIECES_LEFT_OUT.

    Only regions of more than IGNORED_REPORT_SQ_INCHES count, so dust and
    small scraps change nothing. A note next to a photo is shorter than
    the side, and a note far from the photos is smaller than a photo.
    """
    pieces = [outline for outline in getattr(result, "_left_out", ())
              if outline is not None and len(outline) >= 3]
    if not pieces:
        return
    reach = GAP_JOIN_MAX_MM * nominal_dpi / MM_PER_INCH
    frames = []
    for photo in result.photos:
        a = math.radians(photo.angle)
        frames.append((np.asarray(photo.center, np.float64),
                       np.array([math.cos(a), math.sin(a)]),
                       np.array([-math.sin(a), math.cos(a)]),
                       photo.width / 2.0, photo.height / 2.0))

    def in_frame(points, frame):
        center, u_axis, v_axis, _, _ = frame
        offset = points - center[None, :]
        return offset @ u_axis, offset @ v_axis

    # A piece is held by a photo when most of its area lies in the box.
    # Its outline comes from the working copy and may lie a pixel or two
    # outside the box all around, so a narrow piece inside a box can have
    # most of its outline points outside.
    boxes = [photo.corners().astype(np.float32) for photo in result.photos]
    free = []
    for outline in pieces:
        hull = cv2.convexHull(outline.astype(np.float32).reshape(-1, 1, 2)).reshape(-1, 2)
        area = max(float(cv2.contourArea(hull)), 1.0)
        held = any(cv2.intersectConvexConvex(hull, box)[0] >= 0.5 * area for box in boxes)
        if not held:
            free.append(hull.astype(np.float64))
    if not free:
        return
    # Group the pieces that lie within reach of each other.
    group = list(range(len(free)))

    def root(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i in range(len(free)):
        for j in range(i + 1, len(free)):
            gap = np.sqrt(((free[i][:, None, :] - free[j][None, :, :]) ** 2).sum(axis=2)).min()
            if gap <= reach:
                group[root(i)] = root(j)
    clusters: dict[int, list[np.ndarray]] = {}
    for i, hull in enumerate(free):
        clusters.setdefault(root(i), []).append(hull)
    full_h, full_w = shape[:2]
    marked: dict[int, set[int]] = {}
    for members in clusters.values():
        points = np.concatenate(members)
        if len(members) >= 2 and DOUBT_PIECES_LEFT_OUT not in result.doubts:
            (_, _), (w, h), _ = cv2.minAreaRect(points.astype(np.float32))
            if dpi is not None:
                big = (min(w, h) >= MIN_SHORT_SIDE_INCHES * dpi
                       and max(w, h) >= MIN_LONG_SIDE_INCHES * dpi)
            else:
                big = w * h >= MIN_AREA_FRACTION_NO_DPI * full_w * full_h
            if big:
                result.doubts.append(DOUBT_PIECES_LEFT_OUT)
        # The group belongs to the photo it comes closest to.
        nearest, index = None, -1
        for i, photo in enumerate(result.photos):
            outline = photo.corners().astype(np.float32).reshape(-1, 1, 2)
            far = max(-max(cv2.pointPolygonTest(outline, (float(x), float(y)), True)
                           for x, y in points), 0.0)
            if far <= reach and (nearest is None or far < nearest):
                nearest, index = far, i
        if index < 0:
            continue
        frame = frames[index]
        hw, hh = frame[3], frame[4]
        # Per side, the stretches of the side that the pieces beside it cover.
        spans: dict[int, list[tuple[float, float]]] = {}
        for piece in members:
            u, v = in_frame(piece, frame)
            # Per side: is the piece beyond it, its distance from the side,
            # its place along the side, half the length of the side.
            for side, (beyond, out, along, half) in enumerate((
                    (v.min() < -hh, -hh - v.max(), u, hw), (v.max() > hh, v.min() - hh, u, hw),
                    (u.min() < -hw, -hw - u.max(), v, hh), (u.max() > hw, u.min() - hw, v, hh))):
                if not beyond or out > reach:
                    continue
                low, high = float(along.min()), float(along.max())
                beside = max(0.0, min(high, half) - max(low, -half)) / max(high - low, 1.0)
                if beside >= LEFT_OUT_BESIDE_SHARE:
                    spans.setdefault(side, []).append((max(low, -half), min(high, half)))
        for side, stretches in spans.items():
            # A stripe across a print leaves a piece as long as the side. A
            # note that lies next to a photo covers a small part of it.
            covered = np.zeros(1001, bool)
            half = hw if side < 2 else hh
            for low, high in stretches:
                covered[int(round((low / half + 1.0) * 500)):int(round((high / half + 1.0) * 500)) + 1] = True
            if float(covered.mean()) >= LEFT_OUT_SPAN_SHARE:
                marked.setdefault(index, set()).add(side)
    for index, sides in marked.items():
        photo = result.photos[index]
        if [d for d in photo.doubts if d != DOUBT_TOUCHES_BORDER]:
            continue
        names = [SIDE_NAMES[side] for side in sorted(sides)]
        photo.doubts.append(DOUBT_PIECE_LEFT_OUT.format(
            side=" and ".join(names) + (" edges" if len(names) > 1 else " edge")))


def _even_gap_across(box: PhotoBox, gaps: _Gaps, nominal_dpi: float) -> bool:
    """True when an even gap line of lid crosses a box from side to side.

    The line must cross GAP_MIN_SHARE of the box, as a gap line holds that
    share of lid, and leave at least MIN_SHORT_SIDE_INCHES on both sides,
    the smallest side of a print: a line along the outer edge of a print,
    such as a lid strip at a scan edge, does not part it. It must also part
    a print of a known size off the box, within 2 x PRINT_MATCH_MM and
    half of GAP_MAX_MM.
    """
    radians = math.radians(box.angle)
    u_axis = np.array([math.cos(radians), math.sin(radians)])
    v_axis = np.array([-math.sin(radians), math.cos(radians)])
    center = np.asarray(box.center, np.float64)
    least = MIN_SHORT_SIDE_INCHES * nominal_dpi
    per_mm = nominal_dpi / MM_PER_INCH
    match = 2.0 * PRINT_MATCH_MM * per_mm
    reach = GAP_MAX_MM / 2.0 * per_mm
    sizes = [(a, b) for _, a, b in CUT_PRINT_SIZES] + list(OTHER_PRINT_SIZES_INCHES)
    for start, end, mostly_lid, even in gaps.segments:
        if not (mostly_lid and even):
            continue
        points = np.array([start, end], np.float64) - center
        u, v = points @ u_axis, points @ v_axis
        for along, across, length, depth in ((u, v, box.width, box.height),
                                             (v, u, box.height, box.width)):
            if abs(along[1] - along[0]) < 1e-6:
                continue
            slope = (across[1] - across[0]) / (along[1] - along[0])
            if abs(slope) > math.tan(math.radians(GAP_SCAN_RANGE)):
                continue
            covered = min(max(along), length / 2.0) - max(min(along), -length / 2.0)
            if covered < GAP_MIN_SHARE * length:
                continue
            ends = [across[0] + slope * (x - along[0]) for x in (-length / 2.0, length / 2.0)]
            if not all(-depth / 2.0 + least <= y <= depth / 2.0 - least for y in ends):
                continue
            # The line must part a print of a known size off the box, as
            # in _seam_across, within the width of a gap: a stripe of lid
            # color inside one picture can lie anywhere.
            place = depth / 2.0 + (ends[0] + ends[1]) / 2.0
            for size in sizes:
                for side, other in (size, size[::-1]):
                    if abs(side * nominal_dpi - length) > match:
                        continue
                    part = other * nominal_dpi
                    if min(abs(place - part), abs(depth - place - part)) <= match + reach:
                        return True
    return False


def _two_looks(pixels: np.ndarray, dpi: float | None, nominal_dpi: float, recover: bool = False,
               pixel_height: float = 1.0) -> tuple[DetectResult, _Split | None, _Gaps | None]:
    """Look at a scan, look again with the regions cut along the gaps, and
    return the better of the two results; see detect_photos.

    The second value is what the cut along the gaps gave, when the result
    of the second look is returned and a region was cut. The third is the
    gaps that were found, or None.
    """
    result, first = _detect(pixels, dpi, nominal_dpi)
    gaps = _find_gaps(pixels, nominal_dpi, tuple(photo.angle for photo in result.photos), recover)
    if gaps is None:
        return result, None, None
    if not gaps.other_lid:
        # The regions of the first look that are not doubted to be several
        # photos, a little larger than their boxes.
        sure = np.zeros(first.mask.shape, np.uint8)
        scale = np.array([sure.shape[1] / pixels.shape[1], sure.shape[0] / pixels.shape[0]])
        grow = 2.0 * GAP_MAX_MM * nominal_dpi / MM_PER_INCH
        enclosed, centers = gaps.enclosed_lid(first.mask > 0, pixels.shape)
        for photo in result.photos:
            outline = photo.corners().astype(np.float32)
            if any(cv2.pointPolygonTest(outline, tuple(center), False) > 0 for center in centers):
                photo.doubts.append(DOUBT_ENCLOSED_LID)
            if not set(photo.doubts) & JOINED_DOUBTS:
                box = PhotoBox(center=photo.center, width=photo.width + grow,
                               height=photo.height + grow, angle=photo.angle)
                cv2.fillPoly(sure, [np.round(box.corners() * scale - 0.5).astype(np.int32)], 1)
        if result.background_is_dark:
            # On a dark background the paper edges cannot be checked (see
            # _judge_cuts). A region that looked like one photo is then
            # only cut along even strips of the background.
            gaps.sure = sure > 0
        if gaps.split(first.mask, pixels.shape, first.min_side, enclosed) is None:
            # No gap parts a region of the first look. A photo crossed from
            # side to side by an even strip of lid was put together from
            # regions on both sides of it (by the empty-area model or the
            # size checks), and may be two prints.
            if not result.background_is_dark:
                for photo in result.photos:
                    if (not set(photo.doubts) - {DOUBT_TOUCHES_BORDER}
                            and _even_gap_across(photo, gaps, nominal_dpi)):
                        photo.doubts.append(DOUBT_GAP_INSIDE)
            return result, None, gaps
    second, look = _detect(pixels, dpi, nominal_dpi, gaps)
    if not (look.was_cut or gaps.other_lid):
        return result, None, gaps
    # Of the two looks, the one whose photos are less doubted is kept.
    if gaps.other_lid:
        # The first look took a picture for the lid, so its photos count for
        # little. The second look is kept unless it is the worse one and
        # still holds a region that may be several photos.
        joined = any(set(photo.doubts) & JOINED_DOUBTS for photo in second.photos)
        if not joined or _standing(second) >= _standing(result):
            return second, look.split, gaps
        return result, None, gaps
    if not result.background_is_dark:
        # A cut through a photo that the first look took for one photo must
        # rest on the paper edges.
        _judge_cuts(pixels, result, second, nominal_dpi, dpi, gaps.anchored, pixel_height)
    return ((second, look.split, gaps) if _standing(second) > _standing(result)
            else (result, None, gaps))


def _leaves_outer_edge(pixels: np.ndarray, original: PhotoBox, parts: list[PhotoBox],
                       nominal_dpi: float, spread: float) -> bool:
    """True when cutting a box into parts would leave out its own outer paper edge.

    Two prints that touch at a corner fill their joint box except for
    wedges of bare lid. One sheet that holds a picture of two prints has
    its own paper edge around them. So each side of the box is followed,
    1 to 1.5 mm inside and outside, in OUTER_EDGE_SAMPLES stretches. A
    stretch shows an edge of the box when the means of the two differ as
    a pixel must differ from the lid to be marked (see _detect): by
    DIFF_NOISE_FACTOR times the spread of the lid (spread), here the
    spread of a mean of the pixels of the stretch, and at least by
    DIFF_MIN_THRESHOLD levels. The parts leave it out when the strip
    inside lies off every part by more than the width of a shadow
    (SHADOW_MAX_MM). The cut leaves out the outer edge when such stretches make up
    OUTER_EDGE_SHARE of OUTER_EDGE_RUN stretches in a row on some side.
    """
    per_mm = nominal_dpi / MM_PER_INCH
    h, w = pixels.shape[:2]
    outlines = [part.corners().astype(np.float32) for part in parts]
    reach = max(2, int(math.ceil(1.5 * per_mm)))
    near, far = reach - int(round(per_mm)), reach + int(round(per_mm))
    for middle, along, inward, length in _side_frames(original.center, original.width,
                                                       original.height, original.angle):
        use = int(length * OUTER_EDGE_SPAN)
        if use < OUTER_EDGE_SAMPLES:
            continue
        start = middle - along * (use / 2.0)
        strip = _sample_strip(pixels, start, along, inward, use, -reach, reach + 1)
        if strip is None:
            continue
        strip = strip.astype(np.float32).reshape(strip.shape[0], strip.shape[1], -1)
        rows = strip.shape[0]
        # Rows from -reach to reach: outside the side first.
        outside = strip[max(0, near - int(round(per_mm / 2))):near + 1].mean(axis=0)
        inside = strip[far:min(rows, far + int(round(per_mm / 2)) + 1)].mean(axis=0)
        groups = np.array_split(np.arange(use), OUTER_EDGE_SAMPLES)
        exposed = np.zeros(OUTER_EDGE_SAMPLES, bool)
        count = len(groups[-1]) * min(near + 1, int(round(per_mm / 2)) + 1)
        threshold = max(DIFF_MIN_THRESHOLD, DIFF_NOISE_FACTOR * spread / math.sqrt(count))
        for k, columns in enumerate(groups):
            point = start + along * (float(columns.mean()) + 0.5)
            ends = (point - inward * per_mm, point + inward * per_mm)
            if any(not (0 <= x < w and 0 <= y < h) for x, y in ends):
                continue
            step = np.abs(inside[columns].mean(axis=0) - outside[columns].mean(axis=0))
            if float(step.max()) * _level_scale(pixels) < threshold:
                continue
            # The whole of the inner strip lies off every part, by more than
            # the width of a shadow: it is not the paper or shadow of a part.
            deep = point + inward * (min(rows - 1, far + int(round(per_mm / 2))) - reach + 0.5)
            exposed[k] = all(cv2.pointPolygonTest(outline, (float(deep[0]), float(deep[1])), True)
                             < -SHADOW_MAX_MM * per_mm for outline in outlines)
        run = np.convolve(exposed.astype(int), np.ones(OUTER_EDGE_RUN, int), mode="valid")
        if run.size and run.max() >= OUTER_EDGE_SHARE * OUTER_EDGE_RUN:
            return True
    return False


def _short_strips(lid: np.ndarray, per_mm: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Center lines of the narrow strips of lid in a mask, as (start, end).

    A strip is made of runs of lid along the rows (or along the columns)
    that are closed by something else at both ends and no wider than
    GAP_MAX_MM, on WEDGE_MIN_LENGTH_MM or more rows (columns) in a row. Its
    center line is fitted to the middles of the runs. The width of the
    strip is not checked here: _measure_wedge does that.
    """
    lines = []
    tol = max(1.0, GAP_EVEN_WIDTH_MM * per_mm)
    for transpose in (False, True):
        mask = lid.T if transpose else lid
        steps = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        # Starts and ends of the runs alternate along each row, so one
        # search finds both, in the same order as two searches would.
        all_rows, columns = np.nonzero(steps)
        starts = steps[all_rows, columns] == 1
        rows, left, right = all_rows[starts], columns[starts], columns[~starts]
        keep = (left > 0) & (right < mask.shape[1]) & (right - left <= GAP_MAX_MM * per_mm)
        rows, left, right = rows[keep], left[keep], right[keep]
        if not len(rows):
            continue
        runs = np.zeros((mask.shape[0], mask.shape[1] + 1), np.int8)
        runs[rows, left], runs[rows, right] = 1, -1
        # The kept runs do not overlap, so the running sum is 0 or 1 and
        # fits the small type.
        strips = (np.cumsum(runs[:, :-1], axis=1, dtype=np.int8) > 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(strips, connectivity=8)
        owner = labels[rows, left]
        for k in range(1, count):
            if stats[k, cv2.CC_STAT_HEIGHT] < WEDGE_MIN_LENGTH_MM * per_mm:
                continue
            mine = owner == k
            y = rows[mine] + 0.5
            fit = _fit_line(y, (left[mine] + right[mine]) / 2.0, tol)
            if fit is None or abs(fit[1]) > 1.0:
                continue
            offset, slope, _ = fit
            ends = np.array([[offset + slope * v, v] for v in (y.min(), y.max())])
            if transpose:
                ends = ends[:, ::-1]
            lines.append((ends[0], ends[1]))
    return lines


def _split_tapered_gaps(pixels: np.ndarray, dpi: float | None, nominal_dpi: float,
                        result: DetectResult, gaps: _Gaps | None) -> list[list[PhotoBox]]:
    """Cut boxes that still hold a gap tapering to a point of contact.

    Two prints that touch at a corner leave a wedge of lid between them
    that closes where the papers meet. The gap line stops short of the
    contact, so the region is not cut. Both paper edges along the wedge
    are measured (see _measure_wedge), and the line through the middle of
    the wedge is drawn on past its narrow end. The scan is looked at once
    more with these lines. A box is replaced by the photos of that look
    that lie inside it only when every one of them has a facing side at
    the measured place and tilt of its own paper edge (see
    _GapWedge.matching_pair). A tapering stripe inside one picture leaves
    two parts with the tilt of the one sheet, and is not cut. Nor is a
    box whose own outer paper edge the parts would leave out (see
    _leaves_outer_edge): that is one sheet with a picture of two prints.

    A wedge can be too short for a gap line (see WEDGE_MIN_LENGTH_MM), or
    no gap line may be found at all (gaps is None). So on a light lid, a
    box that holds no measured wedge is searched for short narrow strips
    of lid (see _short_wedges), which are measured in the same way.

    result is changed in place. Returns the groups of photos that replaced
    a box: they are two sheets, and are not joined again (_join_one_sheet).
    """
    outlines = [box.corners().astype(np.float32) for box in result.photos]
    margin = GAP_MAX_MM * nominal_dpi / MM_PER_INCH
    by_box: dict[int, list[_GapWedge]] = {}
    lid = None
    found = 0 if gaps is None else len(gaps.segments)
    if gaps is not None:
        scale = np.array([pixels.shape[1] / gaps.thin.shape[1],
                          pixels.shape[0] / gaps.thin.shape[0]])
        for index, (start, end, _, _) in enumerate(gaps.segments):
            middle = tuple(float(v) for v in (start + end) / 2)
            for i, outline in enumerate(outlines):
                if cv2.pointPolygonTest(outline, middle, True) <= margin:
                    continue
                if lid is None:
                    lid = (gaps.broad | gaps.thin).astype(np.uint8)
                wedge = _measure_wedge(lid, start / scale, end / scale, gaps.per_mm, scale)
                if wedge is not None:
                    gaps.extensions[index] = wedge
                    by_box.setdefault(i, []).append(wedge)
                break
    rest = [i for i in range(len(outlines)) if i not in by_box]
    if rest and not result.background_is_dark:
        gaps = _short_wedges(pixels, nominal_dpi, gaps, [outlines[i] for i in rest], margin)
        for index in range(found, 0 if gaps is None else len(gaps.segments)):
            start, end, _, _ = gaps.segments[index]
            middle = tuple(float(v) for v in (start + end) / 2)
            i = next(i for i in rest if cv2.pointPolygonTest(outlines[i], middle, True) > margin)
            by_box.setdefault(i, []).append(gaps.extensions[index])
    if not by_box:
        return []
    candidate, look = _detect(pixels, dpi, nominal_dpi, gaps)
    gaps.extensions = {}
    del gaps.segments[found:]
    # The spread of the lid in the band along the scan edges, as the
    # regions are found (see _detect).
    spread = _lid_band(_working_copy(pixels, nominal_dpi), _work_dpi(nominal_dpi))[1]
    if not look.was_cut:
        return []
    boxes, groups = [], []
    for i, original in enumerate(result.photos):
        if i in by_box:
            parts = [p for p in candidate.photos
                     if cv2.pointPolygonTest(outlines[i], p.center, False) > 0]
            supported = {j for wedge in by_box[i] for j in wedge.matching_pair(parts)}
            if (len(parts) >= 2 and len(supported) == len(parts)
                    and not _leaves_outer_edge(pixels, original, parts, nominal_dpi, spread)):
                boxes.extend(parts)
                groups.append(parts)
                continue
        boxes.append(original)
    result.photos = _output_order(boxes)
    return groups


def _short_wedges(pixels: np.ndarray, nominal_dpi: float, gaps: _Gaps | None,
                  outlines: list[np.ndarray], margin: float) -> _Gaps | None:
    """Add the short wedges of lid inside some boxes to the gaps, in place.

    The narrow strips of lid (see _short_strips) whose middle lies deeper
    than margin inside one of the outlines are measured as wedges (see
    _measure_wedge, with WEDGE_MIN_LENGTH_MM). Each wedge is added as a
    gap line, with the wedge in gaps.extensions. The lid is the lid of the
    gaps; when there are no gaps, it is the background color of the band
    along the scan edges (see _lid_band), at GAP_DPI, and new gaps are made
    for the wedges. Returns the gaps, or None when there were none and no
    wedge was found.
    """
    if gaps is not None:
        lid, per_mm = gaps.broad | gaps.thin, gaps.per_mm
    else:
        small = _gap_copy(pixels, nominal_dpi)
        per_mm = nominal_dpi * small.shape[1] / pixels.shape[1] / MM_PER_INCH
        color, spread, _ = _lid_band(small, per_mm * MM_PER_INCH)
        lid = _channel_max(np.abs(small - color[None, None, :])) <= GAP_LID_TOLERANCE
    scale = np.array([pixels.shape[1] / lid.shape[1], pixels.shape[0] / lid.shape[0]])
    for start, end in _short_strips(lid, per_mm):
        middle = tuple(float(v) for v in (start + end) / 2 * scale)
        if not any(cv2.pointPolygonTest(outline, middle, True) > margin for outline in outlines):
            continue
        wedge = _measure_wedge(lid.astype(np.uint8), start, end, per_mm, scale,
                               WEDGE_MIN_LENGTH_MM)
        if wedge is None:
            continue
        if gaps is None:
            k = int(round(2.0 * GAP_MAX_MM * per_mm)) | 1
            thin = lid & (cv2.blur(lid.astype(np.float32), (k, k)) < 0.5)
            gaps = _Gaps([], color, spread, thin, per_mm, False, lid & ~thin)
        gaps.segments.append((start * scale, end * scale, True, False))
        gaps.extensions[len(gaps.segments) - 1] = wedge
    return gaps


def _standing(result: DetectResult) -> tuple[float, int]:
    """How well the photos of a result stand: higher is better.

    Returns (mean standing of the photos, number of photos). A photo
    counts 1 when nothing says it may be several photos or a part of one,
    -1 when a doubt says it may be several photos joined or is not a
    rectangle, and 0 when its only such doubt is that a cut ran over a
    picture or along a seam, or that it may be a part of one photo. With
    the same mean, more photos stand better:
    a region was parted and the parts are as sound as the whole was.
    """
    total = 0
    for photo in result.photos:
        doubts = set(photo.doubts)
        if doubts & JOINED_DOUBTS:
            total -= 1
        elif not doubts & {DOUBT_CUT_CROSSES, DOUBT_MAY_BE_ONE}:
            total += 1
    return total / max(len(result.photos), 1), len(result.photos)


# The doubts that say a region may be two or more photos joined.
JOINED_DOUBTS = frozenset({DOUBT_TOO_BIG, DOUBT_TOO_BIG_NO_DPI, DOUBT_ENCLOSED_LID,
                           DOUBT_GAP_INSIDE, DOUBT_LID_CORNER,
                           DOUBT_NOT_RECTANGLE, DOUBT_NOT_RECTANGLE_LIGHT, DOUBT_NOT_RECTANGLE_DARK})


def _least_dpi(shape) -> float:
    """The lowest resolution a scan of this shape can have: its long side
    spread over MAX_SCAN_INCHES. Sizes in inches worked out with it are at
    least as large as the true sizes."""
    return max(shape[:2]) / MAX_SCAN_INCHES


def _nominal_dpi(shape, dpi: float | None) -> float:
    """The scan resolution, or a guess when it is unknown."""
    full_h, full_w = shape[:2]
    # Without a resolution, assume the scan is about as long as a flatbed.
    return float(dpi) if dpi is not None else max(
        WORK_DPI, max(full_h, full_w) * WORK_DPI / WORK_LONG_SIDE_NO_DPI)


class _Look:
    """What one look at a scan used, for detect_photos.

    mask: the regions of the working copy, before any cut. min_side: the
    smallest side of a print in pixels of the mask. was_cut: True when a
    region was cut along a gap.
    """

    def __init__(self, mask: np.ndarray, min_side: float, was_cut: bool):
        self.mask = mask
        self.min_side = min_side
        self.was_cut = was_cut
        # What the cut along the gaps gave (a _Split), when there was one.
        self.split = None


def _detect(pixels: np.ndarray, dpi: float | None, nominal_dpi: float,
            gaps: _Gaps | None = None) -> tuple[DetectResult, _Look]:
    """Find every photo in a scan; see detect_photos.

    gaps: gap lines to cut the regions along. Their lid color is used as
    the background when the band along the scan edges gave a different one.

    Returns (result, what this look used).
    """
    full_h, full_w = pixels.shape[:2]
    work = _working_copy(pixels, nominal_dpi)
    # Sizes in mm and inches become working-copy pixels at this resolution.
    work_dpi = _work_dpi(nominal_dpi)
    bg, spread, band = _lid_band(work, work_dpi)
    if gaps is not None and gaps.other_lid:
        # The scan edges are covered by photos, and the band there is a
        # picture. The gaps show the lid.
        in_gaps = gaps.lid_near_lines(work.shape[:2], pixels.shape)
        if gaps.shade is not None:
            # The lid color comes from a strip of bare lid along a scan
            # edge, and the gaps show the lid in shade.
            in_gaps = cv2.resize(gaps.bare.astype(np.uint8), (work.shape[1], work.shape[0]),
                                 interpolation=cv2.INTER_NEAREST) > 0
        if in_gaps.any():
            bg, spread, band = gaps.lid.astype(bg.dtype), gaps.spread, in_gaps
    lid_level = float(bg.mean())
    dark = bool(lid_level < DARK_BACKGROUND_LEVEL)
    work_px_per_inch = None if dpi is None else dpi * work.shape[1] / full_w
    # Each pixel is compared with the lid level at its own place.
    surface, plane = _lid_surface(work, bg, spread, band, work_dpi,
                                  tilted=not (gaps is not None and gaps.other_lid))
    if gaps is not None and gaps.other_lid and gaps.slope is not None:
        # The lid in the gaps gets darker toward one side.
        slope = cv2.resize(gaps.slope, (work.shape[1], work.shape[0]),
                           interpolation=cv2.INTER_LINEAR).reshape(surface.shape)
        surface, plane = surface + slope, plane + slope
    marked, cleared = _marks(work, surface, spread, band, work_dpi)
    if gaps is not None and gaps.other_lid and gaps.shade is not None:
        # The lid color comes from a strip of bare lid, and the gap lines
        # show the lid in shade, darker. Near the lines, a pixel that
        # the shade does not mark is lid too, as it is when the lines
        # give the lid color.
        shade_color, shade_spread = gaps.shade
        near = gaps.lid_near_lines(work.shape[:2], pixels.shape)
        shift = (np.asarray(shade_color, np.float32) - bg)[None, None, :]
        # The brightness changes on the lines are their noise, as when the
        # lines give the lid color.
        shaded, _ = _marks(work, surface + shift, shade_spread, near if near.any() else band,
                           work_dpi)
        marked[near & (shaded == 0)] = 0
    # How much darker the lid surface is than the plane, for the check of
    # a box that may be one large print. Few boxes need it, so it is made
    # on first use only.
    drops: list[np.ndarray] = []

    def drop() -> np.ndarray:
        if not drops:
            drops.append((plane - surface).mean(axis=2))
        return drops[0]
    lid_threshold = float(np.clip(DIFF_NOISE_FACTOR * spread, DIFF_MIN_THRESHOLD, DIFF_THRESHOLD))
    mask = _regions_from_marks(marked, work_px_per_inch, work_dpi)
    split = None
    look = _Look(mask, JOINED_PART_MIN_INCHES * work_dpi, False)
    if gaps is not None:
        split = gaps.split(mask, pixels.shape, look.min_side)
        if split is not None:
            mask = split.mask
            look.was_cut = True
            look.split = split
    model = _lid_model(work, pixels, band, marked, cleared, dark, nominal_dpi)
    del work
    dropped: list = []
    small: list = []
    regions, labels = _rough_regions(mask, pixels.shape, dpi, cleared, dropped, work_dpi, small)
    if model is not None and model.not_empty.any():
        # The empty-area model adds the parts that no single pixel shows.
        regions, labels = _model_regions(mask, marked, model, regions, labels, pixels.shape,
                                         dpi, cleared, work_px_per_inch, work_dpi, small)
    # The cleared strips get the label -1. The edge search and the faint
    # line check keep out of them, as they keep out of other regions.
    top, bottom, left, right = cleared
    wh, ww = labels.shape
    labels[:top], labels[wh - bottom:] = -1, -1
    labels[:, :left], labels[:, ww - right:] = -1, -1
    if split is not None:
        # The middle of each gap gets -1 too, so the edge search of one
        # print stops there and does not take the next print's edge. Where
        # the prints lie edge to edge, the seam is both prints' edge and is
        # left open.
        labels[split.middle] = -1

    label_img = labels.astype(np.float32)

    result = DetectResult(photos=[], background_is_dark=dark, size_check_skipped=dpi is None)
    # A dropped region that the empty-area model joined to a kept region is
    # part of a photo, not something ignored.
    kept_labels = {region.label for region in regions}
    for (cx, cy), _, counted in dropped:
        if not counted:
            continue
        iy = min(max(int(cy * wh / full_h), 0), wh - 1)
        ix = min(max(int(cx * ww / full_w), 0), ww - 1)
        if int(labels[iy, ix]) not in kept_labels:
            result.ignored_small_regions += 1
    # Kept for _left_out_doubts. A dropped region joined to a kept region
    # may still lie outside the final box of that region, so the check is
    # made there, against the final boxes.
    result._left_out = [outline for _, outline, _ in dropped] + (
        split.absorbed if split is not None else [])
    # All regions are corrected first, so that each print can be checked
    # against the corrected boxes of the others.
    refined_by_label = _refine_regions(pixels, regions, nominal_dpi, label_img, marked,
                                       gaps.anchored if split is not None else (),
                                       recover=gaps is not None and gaps.recover)
    # The print size check looks for lines up to a few millimeters past a
    # side and needs that much free lid to measure them. It keeps the
    # labels of the rough regions.
    rough_label_img = label_img
    # From here on each corrected box counts as part of its region. A
    # white border that the rough region left out is then kept clear by
    # the checks of the other prints, like the picture itself.
    labels = _labels_with_boxes(labels, refined_by_label, pixels.shape)
    model_boxes = {}
    if model is not None:
        # Sides that end where the picture stops looking like the lid,
        # with the paper edge further out.
        model_boxes = _model_boxes(pixels, regions, refined_by_label, model, labels, marked,
                                   nominal_dpi, dark)
        labels = _labels_with_boxes(labels, {label: found[0] for label, found
                                             in model_boxes.items()}, pixels.shape)
    label_img = labels.astype(np.float32)
    # Sides that lie on the edge of the picture while other sides of the
    # same print have a white border.
    border_sides: dict[int, tuple[PhotoBox, list[int], bool]] = {}
    border_widths: dict[int, list[float]] = {}
    for region in regions:
        refined = refined_by_label.get(region.label)
        if refined is None or not refined.tilt_agreed or not all(refined.found):
            continue
        box = PhotoBox(center=refined.center, width=refined.width, height=refined.height,
                       angle=refined.angle, fill=region.fill, touches_border=region.touches)
        widths = list(refined.far_move)
        if region.label in model_boxes:
            box = model_boxes[region.label][0]
            widths = [width + _side_shift(refined, box, side)
                      for side, width in enumerate(widths)]
        before = PhotoBox(center=box.center, width=box.width, height=box.height,
                          angle=box.angle)
        moved, short = _even_border_sides(pixels, box, region.label, label_img, nominal_dpi,
                                          widths)
        border_sides[region.label] = (box, moved, short)
        border_widths[region.label] = [width + _side_shift(before, box, side)
                                       for side, width in enumerate(widths)]
        if moved:
            labels = _labels_with_boxes(labels, {region.label: box}, pixels.shape)
            label_img = labels.astype(np.float32)
    # Now every box holds the white border it was found to have. A side
    # that the far search moved out to the paper edge of another print is
    # seen only now when that print's border was found late.
    _trim_to_border(border_sides, border_widths, nominal_dpi)
    # Every print is measured once its box holds what the steps above
    # found, so that each print can be compared with the sizes of the
    # other prints on the scan.
    print_sizes = [_measured_size(region, refined_by_label.get(region.label),
                                  model_boxes.get(region.label),
                                  border_sides.get(region.label)) for region in regions]
    coarse_copy: list = []
    for index, region in enumerate(regions):
        box = PhotoBox(center=region.center, width=region.width, height=region.height,
                       angle=region.angle, fill=region.fill, touches_border=region.touches)
        sides_found, sides_dropped, sides_far = [False] * 4, [False] * 4, [False] * 4
        sides_wavy = [False] * 4
        sides_model = [False] * 4
        tilt_agreed = True
        border_short = False
        if region.fill >= MIN_FILL:
            refined = refined_by_label[region.label]
            box.center, box.width, box.height = refined.center, refined.width, refined.height
            box.angle = refined.angle
            sides_found, sides_dropped, sides_far = refined.found, refined.dropped, refined.far
            sides_wavy = refined.wavy
            tilt_agreed = refined.tilt_agreed
            if region.label in model_boxes:
                moved_box, moved = model_boxes[region.label]
                box.center, box.width, box.height = (moved_box.center, moved_box.width,
                                                     moved_box.height)
                sides_found, sides_far = list(sides_found), list(sides_far)
                for side in moved:
                    sides_found[side] = sides_far[side] = sides_model[side] = True
            if region.label in border_sides:
                moved_box, moved, border_short = border_sides[region.label]
                box.center, box.width, box.height = (moved_box.center, moved_box.width,
                                                     moved_box.height)
                sides_far = list(sides_far)
                for side in moved:
                    sides_far[side] = True
        if dpi is not None:
            too_big = _is_too_big(box.width, box.height, dpi)
        else:
            # No inches to compare with 5x7, so the scan area is the measure.
            too_big = box.width * box.height > TOO_BIG_AREA_FRACTION_NO_DPI * full_w * full_h
        if (too_big and region.fill >= BIG_PRINT_MIN_FILL
                and not region.touches and tilt_agreed and all(sides_found)
                and _is_single_big_print(pixels, box, dpi, nominal_dpi, lid_level, dark)
                and not _lid_darker_around(drop(), box, pixels.shape, work_dpi,
                                            lid_threshold)):
            # One large print, such as 8x10. With a known resolution it
            # keeps the size warning.
            too_big = False

        if region.fill < MIN_FILL:
            # Not a rectangle, so there were no straight sides to look for.
            # A region too big for one photo is most likely two photos.
            # Otherwise the report also names the other usual cause.
            if too_big:
                box.doubts.append(DOUBT_NOT_RECTANGLE)
            else:
                box.doubts.append(DOUBT_NOT_RECTANGLE_DARK if dark
                                  else DOUBT_NOT_RECTANGLE_LIGHT)
        if region.touches:
            box.doubts.append(DOUBT_TOUCHES_BORDER)
        if split is not None and split.crosses_near(
                box, pixels.shape, GAP_MAX_MM * nominal_dpi / MM_PER_INCH):
            box.doubts.append(DOUBT_CUT_CROSSES)
        if too_big:
            box.doubts.append(DOUBT_TOO_BIG if dpi is not None else DOUBT_TOO_BIG_NO_DPI)
        cut_doubt = None
        border_doubt = None
        learned = _learned_sizes(print_sizes, index, dpi) if dpi is not None else ()
        if not dark and not box.doubts and tilt_agreed and all(sides_found):
            # A white border that was found on some sides only. This comes
            # first: the box then has its whole size for the next check.
            # It also runs on a box that has the size of a whole print:
            # a border on three sides and none on the fourth says that the
            # print is larger.
            sides_far = list(sides_far)
            moved, border_doubt = _recover_border_sides(
                pixels, box, region.label, label_img, nominal_dpi, list(sides_found), dpi,
                learned, whole=dpi is not None and _is_whole_print(
                    box.width, box.height, dpi, dark, learned))
            for side in moved:
                sides_far[side] = True
            # Such a side lies where the border of the other sides says
            # the paper ends. The next check takes it for a paper edge.
            sides_model = [flag or side in moved for side, flag in enumerate(sides_model)]
        lost_fit = dpi is not None and not dark and tilt_agreed and _may_have_lost_border(
            pixels, box, region.label, label_img, nominal_dpi, dpi) is not None
        if dpi is not None and not box.doubts and tilt_agreed:
            # The box may have the size of a print in one direction only.
            # This can move a side out, so it comes before the checks that
            # look at the lid around the box. A side that was moved no
            # longer rests on what was measured there.
            sides_found = list(sides_found)
            size_label_img = _with_pieces_open(rough_label_img, small, box, dpi)
            moved, cut_doubt = _recover_print_size(pixels, box, region.label, size_label_img,
                                                   dpi, dark, sides_found, sides_model, learned,
                                                   coarse_copy, sides_wavy)
            for side in moved:
                sides_found[side] = True
            if moved and cut_doubt is None:
                # The box now has the size of a whole print. A border that
                # seemed to be missing on a side was the paper cut short there.
                border_doubt = None
        if (not dark and not box.doubts and tilt_agreed
                and all(sides_found) and not (dpi is not None and _is_whole_print(
                    box.width, box.height, dpi, dark, learned))
                and not (lost_fit and cut_doubt is not None)):
            # A side may end inside lid-colored paper on a print of any
            # size. The paper edge further out shows where. This is not
            # done on a box that may be a print that lost its white border
            # all around: moving some sides out would hide that.
            before = (box.width, box.height)
            moved, line_doubt = _recover_to_lines(pixels, box, region.label, label_img,
                                                  nominal_dpi, list(sides_found), coarse_copy)
            if moved and cut_doubt is not None and not _even_border_moves(
                    moved, box.width - before[0], box.height - before[1], nominal_dpi):
                # The box has changed, so its size is checked once more.
                again, cut_doubt = _recover_print_size(
                    pixels, box, region.label, size_label_img, dpi, dark, sides_found,
                    [flag or side in moved for side, flag in enumerate(sides_model)], learned,
                    coarse_copy, sides_wavy)
                moved = moved + again
            cut_doubt = cut_doubt or line_doubt
            if moved and cut_doubt is None and border_doubt is None:
                # A border that was found again on some sides shows what
                # the other sides lack.
                sides_far = list(sides_far)
                moved, border_doubt = _recover_border_sides(
                    pixels, box, region.label, label_img, nominal_dpi, list(sides_found), dpi,
                    learned)
                for side in moved:
                    sides_far[side] = True
        if not box.doubts and not (tilt_agreed and all(sides_found)):
            # A side that was not used keeps the rough position from the
            # working copy. It is wrong when something next to the photo
            # was joined to it.
            if not tilt_agreed:
                box.doubts.append(DOUBT_TILT_NOT_MEASURED)
            else:
                box.doubts.extend(
                    DOUBT_SIDE_DROPPED.format(side=name)
                    for name, off, found in zip(SIDE_NAMES, sides_dropped, sides_found)
                    if off and not found)
            if not all(a or b for a, b in zip(sides_found, sides_dropped)):
                box.doubts.append(DOUBT_EDGE_NOT_MEASURED)
        elif box.doubts == [DOUBT_TOUCHES_BORDER] and not all(
                found or not inside for found, inside
                in zip(sides_found, _sides_inside_scan(box, pixels.shape, nominal_dpi,
                                                       cleared, labels.shape))):
            # A print that runs off the scan. Its sides on the scan border
            # cannot be measured, but a side inside the scan can. When one
            # was not measured, it keeps the rough position, which may end
            # at a pale part of the picture that looks like the lid.
            box.doubts.append(DOUBT_EDGE_NOT_MEASURED)
        if cut_doubt is not None:
            box.doubts.append(cut_doubt)
        if border_doubt is not None and not box.doubts:
            box.doubts.append(border_doubt)
        if not dark and not box.doubts:
            lines = _faint_line_sides(pixels, box, region.label, labels, nominal_dpi)
            if sum(lines) >= FAINT_LINE_MIN_SIDES or (
                    dpi is not None and _short_across(box, dpi, lines, FAINT_LINE_SHORT_MM,
                                                      every_size=True)):
                box.doubts.append(DOUBT_FAINT_BORDER)
        if dpi is not None and not box.doubts and any(sides_far):
            # A lid-colored edge was cut short on some sides and found
            # again. The other sides may be cut short in the same way.
            others = [not far for far in sides_far]
            # A box that has the size of a whole print lacks nothing.
            whole = _is_other_print_size(box.width, box.height, dpi) or (
                not dark and _is_whole_print(box.width, box.height, dpi, dark,
                                             _learned_sizes(print_sizes, index, dpi)))
            # On a light lid the sides that were found again must show a
            # white border. A deep pale part of a picture on one side, such
            # as a sky, says nothing about the other sides.
            frames = _side_frames(box.center, box.width, box.height, box.angle)
            widths = [_border_width(pixels, frames[side], nominal_dpi) if not dark else 0.0
                      for side in range(4)]
            same_way = dark or any(far and widths[side] > 0.0
                                   for side, far in enumerate(sides_far))
            bordered = [side for side, far in enumerate(sides_far) if far and widths[side] > 0.0]
            if whole and not dark and bordered and any(
                    not far and widths[side] <= 0.0
                    and not _same_border(pixels, frames[side], frames[bordered[0]],
                                         widths[bordered[0]], nominal_dpi)
                    for side, far in enumerate(sides_far)):
                # A side that was found again shows a white border and
                # another side shows none: that side lost its border, and
                # maybe a pale part of the picture with it. Many sizes are
                # listed, so the box that is left can have one by chance.
                whole = False
            if any(others) and not whole and same_way and (
                    not _size_is_known(box.width, box.height, dpi)
                    or _short_across(box, dpi, others, FAR_SHORT_MM)):
                box.doubts.append(DOUBT_EDGE_PARTLY_FOUND_DARK if dark
                                  else DOUBT_EDGE_PARTLY_FOUND_LIGHT)
        if border_short and dpi is None and not box.doubts:
            # Two sides or more have a white border of one width, and
            # another side has none. With a known resolution the check
            # above has compared the box with the print sizes.
            box.doubts.append(DOUBT_EDGE_PARTLY_FOUND_DARK if dark
                              else DOUBT_EDGE_PARTLY_FOUND_LIGHT)
        if dpi is not None and not dark and not set(box.doubts) - {DOUBT_TOUCHES_BORDER}:
            # The other prints on the scan share a size, and this box has
            # it in one direction but kept less than half of it in the
            # other. The size recovery leaves such a box alone (see
            # CUT_MAX_SHARE): a pale sky can fill half a picture.
            short = _far_short_of_learned(box.width, box.height, dpi, learned)
            if short is not None and all(_sides_inside_scan(
                    box, pixels.shape, nominal_dpi, cleared, labels.shape)[side]
                    for side in short[1]):
                box.doubts.append(DOUBT_CUT_SHORT.format(
                    size=short[0], first=SIDE_NAMES[short[1][0]], second=SIDE_NAMES[short[1][1]]))
        if dpi is not None and not box.doubts:
            side = _extra_strip_side(pixels, box, dpi)
            if side is not None:
                box.doubts.append(DOUBT_EXTRA_STRIP.format(side=side))

        if abs(box.angle) > TILT_WARNING_DEGREES:
            box.warnings.append(WARN_TILT)
        if any(sides_wavy):
            box.warnings.append(WARN_WAVY.format(side=", ".join(
                name for name, flag in zip(SIDE_NAMES, sides_wavy) if flag)))
        _warn_about_size(box, dpi)
        result.photos.append(box)

    if dpi is not None and not dark:
        _share_cut_short_doubts(result.photos, dpi)
    result.photos = _output_order(result.photos)
    if not result.photos:
        result.doubts.append(DOUBT_NO_PHOTO)
    return result, look


def _share_cut_short_doubts(photos: list[PhotoBox], dpi: float) -> None:
    """Give a photo at the scan border the doubt of a photo of its size.

    A photo that touches the border of the scan skips the print size
    checks: a print that runs off the scan has no size to compare. Its box
    may still lie wholly on the scan, held there only by a corner or by
    its tilt. When another photo on the scan has the same size in both
    directions (within PRINT_MATCH_MM) and is doubted to be cut short in
    both directions, as a print that lost its white border all around is,
    the same holds for this one: prints of one size on one scan were made
    and placed alike.
    """
    match = PRINT_MATCH_MM * dpi / MM_PER_INCH
    doubted = [(sorted((p.width, p.height)), d) for p in photos for d in p.doubts
               if d.endswith(DOUBT_CUT_SHORT_BOTH.split("{size}")[1])]
    if not doubted:
        return
    for photo in photos:
        if photo.doubts != [DOUBT_TOUCHES_BORDER]:
            continue
        size = sorted((photo.width, photo.height))
        for other, doubt in doubted:
            if abs(size[0] - other[0]) <= match and abs(size[1] - other[1]) <= match:
                photo.doubts.append(doubt)
                break
