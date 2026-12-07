"""Matched four- and five-sheet scans with real picture interiors (SCAN_TEST_SAMPLES.md)."""
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from judge import judge
from photosplit.detect import DOUBT_INFERRED_LAYOUT, detect_photos
from photosplit.model import DetectResult
from photosplit.preview import make_preview
from synth import PhotoSpec, fit_picture, make_scan
from test_touching_layout import MARKS

DPI = 400
SOURCES = {
    8: 'c7855cc432ef27f4c1e819f2d22669cf2d35d25d9d5377c91419b45e7f5ae073',
    9: '8f150340eb8ca89cd9bbacd41a1f5b9eb5bcdc581e063f9963874c5ccb2548e0',
    10: '771541bd3752bd8b94df3e80e3d9250b3239ae0c433929fd3d3e8d3515d94fea',
}


def picture_interiors(donor):
    path = Path(__file__).resolve().parents[1] / f'{donor}.jpg'
    if not path.exists():
        pytest.skip(f'local pilot donor {path.name} unavailable')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCES[donor]
    with Image.open(path) as image:
        small = np.asarray(image.resize((1200, round(image.height * 1200 / image.width)),
                                        Image.Resampling.BOX))
    faces = []
    for mark in MARKS[donor]:
        points = np.asarray(mark) * 2
        lo = [max(points[[0, 3], 0]), max(points[[0, 1], 1])]
        hi = [min(points[[1, 2], 0]), min(points[[2, 3], 1])]
        faces.append(small[lo[1] + 16:hi[1] - 16, lo[0] + 16:hi[0] - 16])
    return faces


def pilot_scan(faces, gap_mm, sheets):
    placements = []
    if sheets == 4:
        pair = np.concatenate([fit_picture(f, 1960, 1400) for f in faces[:2]])
        placements.append(((2.45, 3.5), (4.9, 7), pair))
    else:
        for i in (0, 1):
            placements.append(((2.45, 1.75 + i * 3.5), (4.9, 3.5), faces[i]))
    placements.append(((2.45, 8.75), (4.9, 3.5), faces[2]))
    for i in (0, 1):
        placements.append(((4.9 + gap_mm / 25.4 + 1.75, 2.45 + i * 4.9), (3.5, 4.9), faces[3 + i]))
    specs = [PhotoSpec(center, size, picture=face, corner_radius_mm=2.5)
             for center, size, face in placements]
    return make_scan(specs, canvas_inches=(8.5, 10.55), dpi=DPI, seed=173, shadow=False)


def crop_comparison(pixels, found, truth, verdict):
    wrong = {i for fault in verdict.faults for i in fault.photos}
    marked = [replace(box, doubts=[verdict.kind] if i in wrong else [])
              for i, box in enumerate(found.photos)]
    panels = [make_preview(pixels, DetectResult(boxes), 850) for boxes in (marked, truth)]
    return Image.fromarray(np.concatenate(panels, axis=1))


@pytest.mark.parametrize('donor', SOURCES)
@pytest.mark.parametrize('gap_mm', [0, 2])
@pytest.mark.parametrize('sheets', [4, 5])
def test_one_crop_per_physical_sheet(donor, gap_mm, sheets, tmp_path):
    pixels, truth = pilot_scan(picture_interiors(donor), gap_mm, sheets)
    found = detect_photos(pixels, None)
    verdict = judge(found.photos, found.doubts, [p.corners() for p in truth], pixels.shape,
                    1.5 * DPI / 25.4)
    if verdict.kind != 'right' or len(found.photos) != sheets:
        preview = tmp_path / f'{donor}-{gap_mm}mm-{sheets}-sheets.jpg'
        crop_comparison(pixels, found, truth, verdict).save(preview)
        pytest.fail(f'{verdict.kind}, {len(found.photos)} crops for {sheets} sheets; '
                    f'detected and expected: {preview}')


@pytest.mark.parametrize('single_upper_sheet', [False, True])
@pytest.mark.parametrize('turned', [False, True])
def test_similar_print_sizes_locate_joins_beside_pale_pictures(single_upper_sheet, turned):
    # The upper-left two pictures can be on one sheet. Their content transition
    # lies away from the exact one-third line in both versions.
    dpi = 240
    colors = [(95, 61, 83), (248, 247, 248), (226, 227, 225), (40, 53, 81), (130, 96, 63)]
    faces = [np.full((120, 160, 3), color, np.uint8) for color in colors]
    if single_upper_sheet:
        pair = np.concatenate([fit_picture(f, 1200, round(h * dpi))
                               for f, h in zip(faces[:2], (3.28, 3.7))])
        shapes = [(.035, .02, 5, 6.98, pair)]
    else:
        shapes = [(.035, .02, 5, 3.28, faces[0]), (.035, 3.3, 5, 3.7, faces[1])]
    shapes += [(.035, 7, 5, 3.6, faces[2]), (5.08, .02, 3.5, 4.7, faces[3]),
               (5.08, 4.72, 3.5, 5.1, faces[4])]
    specs = [PhotoSpec((x + w / 2, y + h / 2), (w, h), picture=f, corner_radius_mm=2.6)
             for x, y, w, h, f in shapes]
    pixels, truth = make_scan(specs, canvas_inches=(8.65, 10.75), dpi=dpi, seed=120, shadow=False)
    corners = [p.corners() for p in truth]
    if turned:
        width = pixels.shape[1]
        pixels = np.rot90(pixels).copy()
        corners = [np.column_stack((q[:, 1], width - q[:, 0])) for q in corners]
    result = detect_photos(pixels, None)
    verdict = judge(result.photos, result.doubts, corners,
                    pixels.shape, 1.5 * dpi / 25.4)
    assert (len(result.photos), verdict.kind) == (len(truth), 'right')


def stress_pictures(dpi):
    root = Path(__file__).resolve().parents[1]
    names = ("lines_window_books", "highkey_cat_studio", "fog_lysekil_bw",
             "faded_store_owner", "oldprint_bilsemester_06")
    faces = []
    for name in names:
        with Image.open(root / "samples" / "photos" / "varied" / f"{name}.jpg") as source:
            faces.append(np.asarray(source.convert("RGB")))
    pair = np.concatenate([fit_picture(face, round(4.98 * dpi), round(height * dpi))
                           for face, height in zip(faces[:2], (3.25, 3.69))])
    return faces, pair


def packed_stress_scan(pictures, dpi, radius, gap, stagger, count):
    faces, pair = pictures
    left, right = .04, 5.02 + gap / 25.4
    shapes = [(left, .025, 4.98, 6.94, pair)] if count == 4 else [
        (left, .025, 4.98, 3.25, faces[0]),
        (left, 3.275, 4.98, 3.69, faces[1])]
    shapes += [(left - stagger / 25.4, 6.965, 4.98, 3.65, faces[2]),
               (right, .025, 3.5, 4.6, faces[3]),
               (right + stagger / 25.4, 4.625, 3.5, 5.19, faces[4])]
    specs = [PhotoSpec((x + w / 2, y + h / 2), (w, h), picture=face,
                       corner_radius_mm=radius) for x, y, w, h, face in shapes]
    return make_scan(specs, canvas_inches=(8.65, 10.8), dpi=dpi, seed=9241, shadow=False)


@pytest.mark.parametrize('gap,stagger,sheets,turned,known_dpi,inferred', [
    (0, 0, 5, False, False, True),
    (1.4, 0, 5, False, False, True),
    (1.4, 0, 5, True, True, True),
    (1.4, .6, 4, False, False, False),
])
def test_automatic_layout_on_square_prints(gap, stagger, sheets, turned, known_dpi, inferred):
    dpi = 320
    pixels, truth = packed_stress_scan(stress_pictures(dpi), dpi, 0, gap, stagger, sheets)
    corners = [p.corners() for p in truth]
    if turned:
        width = pixels.shape[1]
        pixels = np.rot90(pixels).copy()
        corners = [np.column_stack((q[:, 1], width - q[:, 0])) for q in corners]
    result = detect_photos(pixels, dpi if known_dpi else None)
    verdict = judge(result.photos, result.doubts, corners, pixels.shape, 1.5 * dpi / 25.4)
    assert (len(result.photos), verdict.kind) == (sheets, 'right')
    assert (DOUBT_INFERRED_LAYOUT in result.doubts) == inferred


@pytest.mark.parametrize('donor', SOURCES)
@pytest.mark.parametrize('gap_mm', [0, 2])
@pytest.mark.parametrize('sheets', [4, 5])
def test_whole_bed_blank_glass_preserves_physical_sheets(donor, gap_mm, sheets):
    pixels, truth = pilot_scan(picture_interiors(donor), gap_mm, sheets)
    whole_bed = np.pad(pixels, ((0, round(11.7 * DPI) - len(pixels)), (0, 0), (0, 0)), mode='edge')
    result = detect_photos(whole_bed, DPI)
    verdict = judge(result.photos, result.doubts, [p.corners() for p in truth], whole_bed.shape,
                    1.5 * DPI / 25.4)
    assert (len(result.photos), verdict.kind) == (sheets, 'right')


def test_reviewed_four_sheet_layout_preserves_the_tall_square_sheet():
    from photosplit.batch_layout import BatchLayout

    dpi = 320
    pixels, truth = packed_stress_scan(stress_pictures(dpi), dpi, 0, 0, 0, 4)
    layout = BatchLayout.from_photos(truth)
    result = detect_photos(pixels, None, layout=layout)
    verdict = judge(result.photos, result.doubts, [p.corners() for p in truth], pixels.shape,
                    1.5 * dpi / 25.4)
    assert (len(result.photos), verdict.kind) == (4, 'right')
    assert result.doubtful
