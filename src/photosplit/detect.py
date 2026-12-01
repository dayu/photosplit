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

import math
import warnings

import cv2
import numpy as np

from .model import DetectResult, PhotoBox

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
# A bar or shadow along a scan edge is removed when it starts at the edge,
# covers at least EDGE_BAR_MIN_COVER of each line along that edge, and is
# less than EDGE_BAR_MAX_MM deep. Anything deeper is not a scanner bar.
EDGE_BAR_MAX_MM = 6.0
EDGE_BAR_MIN_COVER = 0.8
# Extra working-copy pixels cleared beyond a bar, for its soft inner rim.
EDGE_BAR_PAD_PX = 1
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
# A band that runs across the whole scan, from one scan border to the
# opposite one, is a scanner mark and not a print when its short side is
# under this share of its long side. A print that wide and that narrow does
# not exist.
BAND_MAX_RATIO = 0.2
# With unknown resolution: regions smaller than this share of the scan area
# are dropped.
MIN_AREA_FRACTION_NO_DPI = 0.02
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
# The check also starts at least this many pixels outside the photo. A JPEG
# file leaves faint ripples up to 16 pixels away from a strong edge, and they
# run parallel to the photo just like a border would.
FAINT_LINE_NEAR_PX = 18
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
DOUBT_TOO_BIG = "region is far bigger than 5x7, two photos may be joined"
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


def _working_copy(pixels: np.ndarray, nominal_dpi: float) -> np.ndarray:
    """Return a small float32 copy, shape (h, w, channels), values 0..255."""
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


def _lid_band(work: np.ndarray,
              work_dpi: float = WORK_DPI) -> tuple[np.ndarray, float, np.ndarray]:
    """Find the bare background in the band along the four scan edges.

    The band is cut into lines of pixels that run along an edge, one line
    per pixel of depth and per edge. Each line gets its median color. A dark
    bar, a shadow strip, or a photo close to an edge changes the lines it
    covers, and the background is what is left: the largest group of lines
    with about the same color. The outermost lines are not looked at.

    Returns (background color, spread of the background around that color,
    mask of the pixels on the lines of the group). The color is the median
    over those pixels. The spread is measured line by line and the median
    line counts, so a line that a photo covers in part does not raise it.

    work_dpi: resolution of the working copy.
    """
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
    channels = work.shape[2]
    colors = np.array([np.median(work[line].reshape(-1, channels), axis=0) for line in lines])
    apart = np.abs(colors[:, None, :] - colors[None, :, :]).max(axis=2)
    same = apart <= LID_GROUP_LEVELS
    group = same[int(np.argmax(same.sum(axis=1)))]
    mask = np.zeros((h, w), dtype=bool)
    for line, used in zip(lines, group):
        if used:
            mask[line] = True
    color = np.median(work[mask], axis=0)
    off = [np.median(np.abs(work[line].reshape(-1, channels) - color[None, :]), axis=0).max()
           for line, used in zip(lines, group) if used]
    return color, 1.4826 * float(np.median(off)), mask


def _edge_bars(marked: np.ndarray, work_dpi: float = WORK_DPI) -> list[int]:
    """Clear dark bars and shadow strips that run along a scan edge, in place.

    A line of pixels along an edge belongs to a bar when most of it is
    marked. A bar is the run of such lines that starts at the edge. A run
    that goes deeper than EDGE_BAR_MAX_MM is not a bar (a photo may fill the
    scan there) and is left alone. work_dpi: resolution of the working copy.

    Returns how many pixels were cleared at the top, bottom, left and right.
    """
    h, w = marked.shape
    limit = min(int(round(EDGE_BAR_MAX_MM * work_dpi / MM_PER_INCH)), min(h, w) // 4)
    views = (marked, marked[::-1], marked.T, marked.T[::-1])
    cleared = []
    for view in views:
        full = (view[:limit + 1] > 0).mean(axis=1) >= EDGE_BAR_MIN_COVER
        depth = 0 if full.all() else int(np.argmin(full))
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
    diff = np.abs(work - bg[None, None, :]).max(axis=2) > threshold
    # Edges are looked for in the brightness only. JPEG files carry color at
    # half resolution, which leaves color speckle next to every strong edge;
    # in the single channels that speckle looks like edges and can bridge
    # the gap between two photos.
    gray = work.mean(axis=2)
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
    cleared = _edge_bars(marked, work_dpi)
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
    big enough to be a photo. A region that fits one print is never split,
    because a photo with a pale band across it also gives two shapes.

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


def _rough_regions(mask: np.ndarray, full_shape, dpi: float | None,
                   cleared: tuple[int, int, int, int] = (0, 0, 0, 0),
                   dropped: list | None = None, work_dpi: float = WORK_DPI):
    """Return (regions, label image) for the solid regions of the mask.

    dropped: when given, gets the center (x, y) in full-resolution pixels of
        each region that the minimum-size rule dropped and that covers more
        than IGNORED_REPORT_SQ_INCHES. The report counts them.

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
            too_small = width * height < MIN_AREA_FRACTION_NO_DPI * full_w * full_h
            # Without a resolution, assume the scan is about as long as a flatbed.
            per_inch = max(full_h, full_w) * WORK_DPI / WORK_LONG_SIDE_NO_DPI
        if too_small:
            if dropped is not None and width * height > IGNORED_REPORT_SQ_INCHES * per_inch ** 2:
                dropped.append(center)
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

    Returns None when the scan is too small for the model.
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
    seed &= np.abs(values[:, :, :channels] - color[None, None, :]).max(axis=2) <= LID_GROUP_LEVELS
    texture = np.median(values[seed][:, channels:], axis=0)
    floors = np.array([LID_MIN_LEVELS] + [LID_MIN_CAST] * (2 if channels == 3 else 0)
                      + [max(LID_MIN_TEXTURE, LID_MIN_TEXTURE_SHARE * float(t)) for t in texture],
                      np.float32)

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
    clean_mean, clean_count = coarse_mean(clean)
    is_seed = seed_count >= 3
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
                   work_dpi: float = WORK_DPI):
    """Add what the empty-area model found to the regions of the pixel tests.

    mask, regions, labels: the regions that the pixel tests gave.
    marked: the marked pixels they were made from.
    work_dpi: resolution of the working copy.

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
    out, out_labels = _rough_regions(final, full_shape, dpi, cleared, work_dpi=work_dpi)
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
    prof = strip[:, :bins * bin_len].reshape(rows, bins, bin_len, -1).mean(axis=2)
    if step > 1:
        prof = cv2.blur(prof, (1, step))
        if prof.ndim == 2:
            # OpenCV drops the last axis of a one-channel image.
            prof = prof[:, :, None]
    change = prof[2 * step:] - prof[:-2 * step]
    # Strongest channel.
    grad = np.abs(change).max(axis=2) / 2.0
    if signed:
        return grad, bin_len, change.mean(axis=2) / 2.0, prof[step:-step].mean(axis=2)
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


def _sharp_changes(grad: np.ndarray, window: int, threshold: float) -> np.ndarray:
    """Tell where the change across a side is sharp. Returns a mask like grad.

    Sharp means more than the threshold above the usual change within
    `window` rows to either side. This leaves out the smooth shading inside
    a picture, which changes just as much but everywhere. The usual change
    is the median, so a second line close by does not hide the first.
    """
    padded = np.pad(grad, ((window, window), (0, 0)), mode="reflect")
    views = np.lib.stride_tricks.sliding_window_view(padded, 2 * window + 1, axis=0)
    return grad - np.median(views, axis=-1) > threshold


def _edge_points(pixels: np.ndarray, middle, along, inward, length: float,
                 nominal_dpi: float, label_img: np.ndarray | None = None,
                 own_label: int = 0, far_end: float | None = None,
                 span: tuple[float, float] | None = None,
                 samples: int = EDGE_SAMPLES_PER_SIDE,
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
        labels = _sample_strip(label_img, origin, along, inward, use, -out_px, in_px,
                               interp=cv2.INTER_NEAREST, scale=scale, border_value=-1.0)
        labels = labels[:, :bins * bin_len].reshape(rows, bins, bin_len)
        other = ((labels > 0) & (labels != own_label)).any(axis=2).astype(np.uint8)
        keep_off = max(1, int(round(NEIGHBOR_KEEP_OFF_MM * nominal_dpi / MM_PER_INCH)))
        # Also leave out what is off the scan or in a cleared edge strip.
        off_scan = (labels < 0).any(axis=2).astype(np.uint8)
        if far:
            keep_off = max(keep_off, RIPPLE_PX)
            other |= off_scan
        other = cv2.dilate(other, np.ones((2 * keep_off + 1, 1), np.uint8))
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
    """

    def __init__(self, center, width, height, angle, found, dropped, far, tilt_agreed=True,
                 wavy=None):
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


def _refine(pixels: np.ndarray, region: _Region, nominal_dpi: float,
            label_img: np.ndarray | None = None) -> _Refined:
    """Correct a rough rectangle at full resolution.

    The tilt is corrected by the median over the sides that agree. When two
    or more sides were measured and no two of them agree, the tilt of the
    rough rectangle is used and every measured side counts as dropped.
    """
    center, width, height, angle = region.center, region.width, region.height, region.angle
    side_points: list[np.ndarray | None] = [None] * 4
    far_points: list[np.ndarray | None] = [None] * 4
    dropped = [False] * 4
    wavy = [False] * 4
    tilt_agreed = True
    # In these frames a small turn of the rectangle shows as the same slope
    # sign on the top and right sides, the opposite sign on the bottom and
    # left sides.
    signs = (1.0, -1.0, -1.0, 1.0)
    # Two rounds: the second starts from the corrected rectangle.
    for round_number in range(2):
        frames = _side_frames(center, width, height, angle)
        turns: dict[int, float] = {}
        wavy = [False] * 4
        for i, (middle, along, inward, length) in enumerate(frames):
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
            # used, its tilt is not.
            agree = list(turns)
        else:
            agree = _agreeing_sides(turns, region.angle - angle)
            if agree:
                turn = float(np.median([turns[i] for i in agree]))
            elif turns:
                # No two sides agree: back to the tilt of the rough rectangle.
                turn = region.angle - angle
        tilt_agreed = len(turns) < 2 or bool(agree)
        # A wavy side keeps its place even when its tilt disagrees.
        dropped = [i in turns and i not in agree and not wavy[i] for i in range(4)]

        if round_number == 0:
            # Look further out for a paper edge the rough rectangle missed.
            # The second round then measures that side from close by.
            for i, (middle, along, inward, length) in enumerate(frames):
                end = -max(4, int(round(SEARCH_OUT_INCHES * nominal_dpi)))
                if side_points[i] is not None:
                    close = float(np.median((side_points[i] - middle[None, :]) @ inward))
                    end = min(end, close - RIPPLE_PX)
                found = _edge_points(pixels, middle, along, inward, length, nominal_dpi,
                                     label_img, region.label, far_end=end)
                if found is None:
                    continue
                far_turn = signs[i] * math.degrees(math.atan(found[1]))
                if abs(far_turn - turn) <= SIDE_ANGLE_TOLERANCE:
                    side_points[i] = far_points[i] = found[0]
                    dropped[i] = False
                    wavy[i] = False
        else:
            for i, (middle, along, inward, length) in enumerate(frames):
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

        angle += turn
        for i in range(4):
            if dropped[i]:
                side_points[i] = None

        a = math.radians(angle)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-math.sin(a), math.cos(a)])
        cu, cv = region.contour @ u, region.contour @ v
        fallback = [cv.min(), cv.max(), cu.min(), cu.max()]
        axes = [v, v, u, u]
        margin = WAVY_MARGIN_MM * nominal_dpi / MM_PER_INCH
        pos = []
        for i in range(4):
            if side_points[i] is None:
                pos.append(float(fallback[i]))
            elif wavy[i]:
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
                    [wavy[i] and side_points[i] is not None for i in order])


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


def _short_across(box: PhotoBox, dpi: float, sides: list[bool], limit_mm: float) -> bool:
    """True when the photo is short of its print size across a flagged side.

    sides: one flag per side, in the order of SIDE_NAMES. The top and bottom
        sides go with the height, the left and right sides with the width.
    Short means more than limit_mm under the print size the photo is close
    to. A photo that is close to no print size is not judged here.
    """
    gaps = _print_size_gaps(box.width, box.height, dpi)
    if gaps is None:
        return False
    short_width = gaps[0] * MM_PER_INCH < -limit_mm
    short_height = gaps[1] * MM_PER_INCH < -limit_mm
    return bool((short_height and (sides[0] or sides[1]))
                or (short_width and (sides[2] or sides[3])))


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
    vals = (strip * good[:, :, None]).reshape(
        rows, FAINT_LINE_SEGMENTS, seg_len, channels).sum(axis=2)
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
        with np.errstate(all="ignore"):
            base = np.nanmedian(means[level_from:], axis=0, keepdims=True)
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
            long_step = (total[d + half] - 2.0 * total[d] + total[d - half]) / half
            short_step = (total[d + short] - 2.0 * total[d] + total[d - short]) / short
            step = (short_step - long_step * short / half) / (1.0 - short / half)
            for detail, least in ((curve - smooth, FAINT_LINE_MIN_LEVELS),
                                  (step - np.median(step), FAINT_STEP_MIN_LEVELS)):
                sigma = 1.4826 * float(np.median(np.abs(detail - np.median(detail))))
                peak = float(np.abs(detail).max())
                if peak >= max(least, FAINT_LINE_SIGMAS * sigma):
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
    sums = (layers * good[:, :, None]).reshape(rows, FAINT_LINE_SEGMENTS, seg_len, count).sum(axis=2)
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
                blind: np.ndarray | None = None, explain: list | None = None) -> list[float]:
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
                 dark: bool = False) -> list[int]:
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


# ---------------------------------------------------------------------------
# A print that was cut short: the print size tells where to look
# ---------------------------------------------------------------------------


def _is_other_print_size(width: float, height: float, dpi: float) -> bool:
    """True when a box has one of the sizes in OTHER_PRINT_SIZES_INCHES."""
    match = PRINT_MATCH_MM / MM_PER_INCH
    short, long = sorted((width / dpi, height / dpi))
    return any(abs(short - print_short) <= match and abs(long - print_long) <= match
               for print_short, print_long in OTHER_PRINT_SIZES_INCHES)


def _print_shortfalls(width: float, height: float, dpi: float
                      ) -> list[tuple[float, tuple[int, int], str]]:
    """List the prints that a box matches in one direction only.

    Each entry is (missing pixels, the two sides that may be cut, name of
    the print size). The sides are numbers in the order of SIDE_NAMES:
    (0, 1) when the height is short, (2, 3) when the width is short. The
    entry with the least missing comes first, and only entries that are
    short in the same direction as that one are kept. Two entries happen
    when a side lies between an inch size and a metric size, such as
    100.8 mm between 10 cm and 4 inches.
    """
    px_per_mm = dpi / MM_PER_INCH
    match = PRINT_MATCH_MM * px_per_mm
    low = CUT_MIN_MM * px_per_mm
    other = _is_other_print_size(width, height, dpi)
    found = []
    for name, short, long in CUT_PRINT_SIZES:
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
            found.append((float(missing), pair, name))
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
                             measured: list[bool] | None = None
                             ) -> tuple[list[int], str | None]:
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

    Returns (sides that were moved, text of the doubt or None).
    """
    px_per_mm = dpi / MM_PER_INCH
    match = PRINT_MATCH_MM * px_per_mm
    low = CUT_MIN_MM * px_per_mm
    tolerance = CUT_LINE_TOLERANCE_MM * px_per_mm
    if _is_other_print_size(box.width, box.height, dpi) or any(
            abs(min(box.width, box.height) - short * dpi) <= match
            and abs(max(box.width, box.height) - long * dpi) <= match
            for _, short, long in CUT_PRINT_SIZES):
        # A whole print, such as a 4x6 print, which is also 1 inch short
        # of 5x7 in both directions.
        return [], None
    candidates = []
    for name, short, long in CUT_PRINT_SIZES:
        for print_w, print_h in ((short * dpi, long * dpi), (long * dpi, short * dpi)):
            miss_w, miss_h = print_w - box.width, print_h - box.height
            if (min(miss_w, miss_h) > match and max(miss_w, miss_h) > low
                    and miss_w <= CUT_MAX_SHARE * print_w and miss_h <= CUT_MAX_SHARE * print_h):
                close = (miss_w <= SIZE_TOLERANCE * print_w
                         and miss_h <= SIZE_TOLERANCE * print_h)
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
    for side in range(4):
        lines.append(_lines_outside(pixels, frames[side], reach_h if side < 2 else reach_w,
                                    label, label_img, scale, dpi))
        if side == 1 and not (lines[0] or lines[1]):
            # No line above or below: nothing to go by.
            return [], doubt()
    answers = []
    for miss_w, miss_h, name, _ in candidates:
        down = _line_sums(lines[0], lines[1], miss_h, tolerance)
        across = _line_sums(lines[2], lines[3], miss_w, tolerance)
        if len(down) == 1 and len(across) == 1:
            answers.append((down[0] + across[0], name))
    if len(answers) != 1:
        return [], doubt()
    moves, size_name = answers[0]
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


def _recover_print_size(pixels: np.ndarray, box: PhotoBox, label: int,
                        label_img: np.ndarray, dpi: float, dark: bool,
                        measured: list[bool], by_model: list[bool] | None = None
                        ) -> tuple[list[int], str | None]:
    """Deal with a box that has the size of a print in one direction only.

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
    candidates = _print_shortfalls(box.width, box.height, dpi)
    if not candidates:
        return _recover_both_directions(pixels, box, label, label_img, dpi, dark, measured)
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
    for side in pair:
        found = _lines_outside(pixels, frames[side], candidates[-1][0] + tolerance, label,
                               label_img, scale, dpi)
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
        # The side that stays must not look cut itself.
        if any(moves[k] == 0.0 and (weak[k] or all(runs_on[k])) for k in (0, 1)):
            moves = None
        # On a dark background nothing proves a paper edge. A box that has
        # another print size, with a line on the backing where the larger
        # print would end, may be either. It is not moved.
        if moves is not None and dark and _is_other_print_size(box.width, box.height, dpi) and all(
                real[k] or moves[k] > 0.0 and sharp[k] and not any(runs_on[k]) for k in (0, 1)):
            moves = None
    elif not options and not lines[0] and not lines[1] and len(candidates) == 1:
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
    if moves is None or not all(distance == 0.0 or _room_outside(
            frames[side], distance, label, label_img, scale)
            for side, distance in zip(pair, moves)):
        return [], DOUBT_CUT_SHORT.format(size=size_name, first=SIDE_NAMES[pair[0]],
                                          second=SIDE_NAMES[pair[1]])
    moved = [side for side, distance in zip(pair, moves) if distance > 0.0]
    for side, distance in zip(pair, moves):
        if distance > 0.0:
            _move_side(box, side, distance)
    _settle_moved_sides(pixels, box, moved, label, label_img, dpi)
    box.warnings.append(WARN_EXTENDED.format(
        side=" and ".join(SIDE_NAMES[side] for side in moved), size=size_name))
    return moved, None


# ---------------------------------------------------------------------------
# Checks, numbering, and the public function
# ---------------------------------------------------------------------------


def _print_size_gaps(width: float, height: float, dpi: float) -> tuple[float, float] | None:
    """Compare a box with the print size it is close to, either way up.

    Returns (width minus print width, height minus print height) in inches,
    or None when the box is not within the tolerance of 4x6 or 5x7.
    """
    short, long = sorted((width / dpi, height / dpi))
    for print_short, print_long in PRINT_SIZES_INCHES:
        if (abs(short - print_short) <= SIZE_TOLERANCE * print_short
                and abs(long - print_long) <= SIZE_TOLERANCE * print_long):
            if width >= height:
                return (long - print_long, short - print_short)
            return (short - print_short, long - print_long)
    return None


def _size_is_known(width: float, height: float, dpi: float) -> bool:
    """True when the size is within the tolerance of 4x6 or 5x7, either way up."""
    return _print_size_gaps(width, height, dpi) is not None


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


def detect_photos(pixels: np.ndarray, dpi: float | None) -> DetectResult:
    """Find every photo in a scan.

    pixels: (H, W) grayscale or (H, W, 3) RGB, uint8 or uint16.
    dpi: scan resolution, or None when unknown. Without it the size check is
        skipped and the minimum size rule uses the scan area.

    The photos come back in output order with warnings and doubts filled in.
    """
    if pixels.ndim == 3 and pixels.shape[2] > 3:
        pixels = pixels[:, :, :3]
    full_h, full_w = pixels.shape[:2]
    if dpi is not None and dpi <= 0:
        dpi = None
    # Without a resolution, assume the scan is about as long as a flatbed.
    nominal_dpi = float(dpi) if dpi is not None else max(
        WORK_DPI, max(full_h, full_w) * WORK_DPI / WORK_LONG_SIDE_NO_DPI)

    work = _working_copy(pixels, nominal_dpi)
    # Sizes in mm and inches become working-copy pixels at this resolution.
    work_dpi = _work_dpi(nominal_dpi)
    bg, spread, band = _lid_band(work, work_dpi)
    lid_level = float(bg.mean())
    dark = bool(lid_level < DARK_BACKGROUND_LEVEL)
    work_px_per_inch = None if dpi is None else dpi * work.shape[1] / full_w
    marked, cleared = _marks(work, bg, spread, band, work_dpi)
    mask = _regions_from_marks(marked, work_px_per_inch, work_dpi)
    model = _lid_model(work, pixels, band, marked, cleared, dark, nominal_dpi)
    del work
    dropped: list = []
    regions, labels = _rough_regions(mask, pixels.shape, dpi, cleared, dropped, work_dpi)
    if model is not None and model.not_empty.any():
        # The empty-area model adds the parts that no single pixel shows.
        regions, labels = _model_regions(mask, marked, model, regions, labels, pixels.shape,
                                         dpi, cleared, work_px_per_inch, work_dpi)
    # The cleared strips get the label -1. The edge search and the faint
    # line check keep out of them, as they keep out of other regions.
    top, bottom, left, right = cleared
    wh, ww = labels.shape
    labels[:top], labels[wh - bottom:] = -1, -1
    labels[:, :left], labels[:, ww - right:] = -1, -1

    label_img = labels.astype(np.float32)

    result = DetectResult(photos=[], background_is_dark=dark, size_check_skipped=dpi is None)
    # A dropped region that the empty-area model joined to a kept region is
    # part of a photo, not something ignored.
    kept_labels = {region.label for region in regions}
    for cx, cy in dropped:
        iy = min(max(int(cy * wh / full_h), 0), wh - 1)
        ix = min(max(int(cx * ww / full_w), 0), ww - 1)
        if int(labels[iy, ix]) not in kept_labels:
            result.ignored_small_regions += 1
    for region in regions:
        box = PhotoBox(center=region.center, width=region.width, height=region.height,
                       angle=region.angle, fill=region.fill, touches_border=region.touches)
        sides_found, sides_dropped, sides_far = [False] * 4, [False] * 4, [False] * 4
        sides_wavy = [False] * 4
        sides_model = [False] * 4
        tilt_agreed = True
        if region.fill >= MIN_FILL:
            refined = _refine(pixels, region, nominal_dpi, label_img)
            box.center, box.width, box.height = refined.center, refined.width, refined.height
            box.angle = refined.angle
            sides_found, sides_dropped, sides_far = refined.found, refined.dropped, refined.far
            sides_wavy = refined.wavy
            tilt_agreed = refined.tilt_agreed
            if model is not None and tilt_agreed:
                # Sides that end where the picture stops looking like the
                # lid, with the paper edge further out.
                sides_found, sides_far = list(sides_found), list(sides_far)
                for side in _model_sides(pixels, box, region, model, label_img, marked,
                                         nominal_dpi, sides_found, dark=dark):
                    sides_found[side] = sides_far[side] = sides_model[side] = True
        if dpi is not None:
            too_big = _is_too_big(box.width, box.height, dpi)
        else:
            # No inches to compare with 5x7, so the scan area is the measure.
            too_big = box.width * box.height > TOO_BIG_AREA_FRACTION_NO_DPI * full_w * full_h
        if (too_big and region.fill >= BIG_PRINT_MIN_FILL
                and not region.touches and tilt_agreed and all(sides_found)
                and _is_single_big_print(pixels, box, dpi, nominal_dpi, lid_level, dark)):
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
        if too_big:
            box.doubts.append(DOUBT_TOO_BIG if dpi is not None else DOUBT_TOO_BIG_NO_DPI)
        cut_doubt = None
        if dpi is not None and not box.doubts and tilt_agreed:
            # The box may have the size of a print in one direction only.
            # This can move a side out, so it comes before the checks that
            # look at the lid around the box. A side that was moved no
            # longer rests on what was measured there.
            sides_found = list(sides_found)
            moved, cut_doubt = _recover_print_size(pixels, box, region.label, label_img, dpi,
                                                   dark, sides_found, sides_model)
            for side in moved:
                sides_found[side] = True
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
        if cut_doubt is not None:
            box.doubts.append(cut_doubt)
        if not dark and not box.doubts:
            lines = _faint_line_sides(pixels, box, region.label, labels, nominal_dpi)
            if sum(lines) >= FAINT_LINE_MIN_SIDES or (
                    dpi is not None and _short_across(box, dpi, lines, FAINT_LINE_SHORT_MM)):
                box.doubts.append(DOUBT_FAINT_BORDER)
        if dpi is not None and not box.doubts and any(sides_far):
            # A lid-colored edge was cut short on some sides and found
            # again. The other sides may be cut short in the same way.
            others = [not far for far in sides_far]
            # A box that has the size of a whole print lacks nothing.
            whole = _is_other_print_size(box.width, box.height, dpi)
            if any(others) and not whole and (
                    not _size_is_known(box.width, box.height, dpi)
                    or _short_across(box, dpi, others, FAR_SHORT_MM)):
                box.doubts.append(DOUBT_EDGE_PARTLY_FOUND_DARK if dark
                                  else DOUBT_EDGE_PARTLY_FOUND_LIGHT)
        if dpi is not None and not box.doubts:
            side = _extra_strip_side(pixels, box, dpi)
            if side is not None:
                box.doubts.append(DOUBT_EXTRA_STRIP.format(side=side))

        if abs(box.angle) > TILT_WARNING_DEGREES:
            box.warnings.append(WARN_TILT)
        if any(sides_wavy):
            box.warnings.append(WARN_WAVY.format(side=", ".join(
                name for name, flag in zip(SIDE_NAMES, sides_wavy) if flag)))
        if dpi is None:
            box.warnings.append(WARN_SIZE_SKIPPED)
        elif not _size_is_known(box.width, box.height, dpi):
            # Given with or without a doubt: the design names no exception.
            box.warnings.append(WARN_SIZE)
        elif _ratio_is_off(box.width, box.height, dpi):
            box.warnings.append(WARN_RATIO)
        result.photos.append(box)

    result.photos = _output_order(result.photos)
    if not result.photos:
        result.doubts.append(DOUBT_NO_PHOTO)
    return result
