
import numpy as np
import pytest

from photosplit import cli
from photosplit.batch_layout import BatchLayout, LAYOUT_FILE
from photosplit.detect import (_apply_batch_layout, detect_photos, DOUBT_BATCH_JOIN,
                               DOUBT_TOUCHES_BORDER)
from photosplit.model import DetectResult, PhotoBox
from test_touching_layout import _packed_example
from test_web import Client, boxes_json, scan_bytes, two_boxes
from synth import PhotoSpec, make_scan


@pytest.mark.parametrize("padding,collage", [(40, False), (140, False), (40, True)])
def test_default_checks_the_occupied_group(padding, collage):
    pixels, rects = _packed_example()
    if collage:
        pixels[696:741, 350:593] = pixels[695, 350:593]
    pixels = np.pad(pixels, ((padding, padding), (padding, padding), (0, 0)), constant_values=242)
    found = detect_photos(pixels, None)
    if collage:
        assert len(found.photos) == 1
    else:
        assert len(found.photos) == len(rects)
        for x0, y0, x1, y1 in rects:
            center = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) + padding
            box = min(found.photos, key=lambda p: np.linalg.norm(p.center - center))
            np.testing.assert_allclose(box.center, center, atol=3)
            np.testing.assert_allclose([box.width, box.height], [x1 - x0, y1 - y0], atol=5)
            assert DOUBT_TOUCHES_BORDER not in box.doubts


def test_confirmed_positions_check_an_apparently_clean_single_sheet(tmp_path):
    boxes = [PhotoBox((425, y), 500, 350, 0) for y in [375, 725]]
    pixels = np.full((1100, 850, 3), 241, np.uint8)
    pixels[200:900, 175:675] = (74, 61, 110)
    baseline = detect_photos(pixels, 100)
    assert len(baseline.photos) == 1 and not baseline.doubtful
    layout = BatchLayout.from_photos(boxes)
    path = tmp_path / LAYOUT_FILE
    path.write_text(layout.to_json())
    found = detect_photos(pixels, 100, layout=BatchLayout.read(path))
    assert len(found.photos) == 1 and DOUBT_BATCH_JOIN in found.photos[0].doubts
    np.testing.assert_allclose(found.photos[0].corners(), baseline.photos[0].corners())


def test_slot_registration_handles_rotation_scale_empty_and_extra():
    boxes = [PhotoBox((x, y), w, h, 0) for x, y, w, h in
             [(230, 200, 340, 220), (580, 200, 220, 300), (240, 600, 400, 240)]]
    a = np.radians(4)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    placed = [PhotoBox(tuple(1.4 * rotation @ b.center + [70, 90]), b.width * 1.4,
                       b.height * 1.4, 4) for b in boxes]
    extra = PhotoBox((35, 70), 30, 50, 10)
    layout = BatchLayout.from_photos(boxes)
    slots = layout.align([placed[2], extra, placed[1]], 1)
    for slot, expected in zip(slots, placed, strict=True):
        np.testing.assert_allclose(slot.corners(), expected.corners(), atol=1e-6)
    assert layout.align(placed, 2) == []


@pytest.mark.parametrize("empty", [False, True])
def test_unmatched_slot_requires_a_measured_sheet_and_keeps_extras(empty):
    specs = [PhotoSpec((2.4, 2), (4, 3)), PhotoSpec((7.5, 2.5), (3, 4)),
             PhotoSpec((3.2, 8), (5, 3.5)), PhotoSpec((8, 8.5), (3, 4))]
    pixels, truth = make_scan(specs[:2] + specs[3:] if empty else specs,
                              canvas_inches=(10, 11), dpi=100)
    template = [PhotoBox(tuple(np.array(p.center_inches) * 100), p.size_inches[0] * 100, p.size_inches[1] * 100, 0)
                for p in specs[:3]]
    old = [truth[0], truth[1], truth[-1]]
    found = DetectResult(list(old))
    _apply_batch_layout(pixels, 100, 100, 1, found, BatchLayout.from_photos(template))
    assert len(found.photos) == (3 if empty else 4)
    assert all(any(p is box for box in found.photos) for p in old)
    if not empty:
        recovered = min(found.photos, key=lambda p: np.linalg.norm(np.array(p.center) - truth[2].center))
        np.testing.assert_allclose(recovered.corners(), truth[2].corners(), atol=3)


def test_reviewed_layout_and_cli_roundtrip(tmp_path):
    out = tmp_path / 'out'
    client = Client(out)
    try:
        data = scan_bytes(tmp_path, "page.png")
        entry = client.upload("page.png", data)
        url = f"/api/scans/{entry['id']}"
        boxes = boxes_json(two_boxes(), [90, 0])
        client.call("POST", url + "/layout", {"boxes": boxes})
        template = out / "preview" / LAYOUT_FILE
        expected = template.read_bytes()
        assert len(BatchLayout.read(template).slots) == 2
        client.call("POST", url + "/save", {"boxes": boxes})
        photo = out / "page_1.png"
        original = photo.read_bytes()
        assert cli.main([str(tmp_path / "made/page.png"), "-o", str(out)]) == 0
        assert photo.read_bytes() == original
        client.call("POST", url + "/save", {"boxes": boxes})
        photo.write_bytes(b"hand edited")
        assert cli.main([str(tmp_path / "made/page.png"), "-o", str(out)]) == 2
        assert photo.read_bytes() == b"hand edited"
        assert template.read_bytes() == expected
    finally:
        client.close()


def test_border_loss_requires_more_than_one_seam_end():
    gap = 3 / 25.4
    specs = [PhotoSpec((3.8, 2.8), (6, 4), picture="scene", white_border_inches=.08),
             PhotoSpec((3.8, 6.8 + gap), (6, 4), picture="dark", white_border_inches=.08)]
    pixels, _ = make_scan(specs, canvas_inches=(7.6, 9.6 + gap), dpi=150, seed=891,
                          lid_level=250, shadow=False)
    found = detect_photos(pixels, 150)
    assert len(found.photos) == 2
    assert all(any("cut short" in d for d in box.doubts) for box in found.photos)


def test_dirty_drafts_are_listed_even_if_not_synced(tmp_path):
    client = Client(tmp_path / "out")
    try:
        entries = [client.upload(name, scan_bytes(tmp_path, name))
                   for name in ("local.png", "server.png")]
        boxes = boxes_json(two_boxes()[:1])
        client.call("POST", f"/api/scans/{entries[1]['id']}/check", {"boxes": boxes})
        batch = client.call("POST", "/api/save-all", {"force": True, "edited": [entries[0]["id"]]})
        assert batch["skipped_edited"] == ["local.png", "server.png"]
        assert batch["saved"] == []
    finally:
        client.close()


def test_clipped_source_edge_survives_a_small_edit(tmp_path):
    from test_web import FakeDetect
    box = PhotoBox((300, 300), 600, 400, 0, doubts=[DOUBT_TOUCHES_BORDER])
    client = Client(tmp_path / "out", detect=FakeDetect([box]))
    try:
        entry = client.upload("edge.png", scan_bytes(tmp_path, "edge.png"))
        url = f"/api/scans/{entry['id']}/check"
        adjusted = boxes_json([box])
        adjusted[0]["center"][0] += 1
        assert DOUBT_TOUCHES_BORDER in client.call("POST", url, {"boxes": adjusted})["boxes"][0]["doubts"]
        adjusted[0]["center"][0] += 50
        assert DOUBT_TOUCHES_BORDER not in client.call("POST", url, {"boxes": adjusted})["boxes"][0]["doubts"]
    finally:
        client.close()


@pytest.mark.parametrize("tag", [300, 600, 1200])
def test_override_dpi_wins_for_detection_report_and_export(tmp_path, tag, capsys):
    from PIL import Image
    from photosplit.imagefile import read_image

    pixels = np.full((3370, 2550), 244, np.uint8)
    pixels[180:1380, 375:2175] = 65
    pixels[1690:2890, 375:2175] = 100
    source = tmp_path / "page.png"
    Image.fromarray(pixels).save(source, dpi=(tag, tag))
    out = tmp_path / "out"
    assert cli.main([str(source), "-o", str(out), "--override-dpi", "300"]) == 0
    assert len(list(out.glob("page_*.png"))) == 2
    assert read_image(out / "page_1.png").dpi == pytest.approx(300, abs=.1)
    assert "using 300 dpi for detection and export" in capsys.readouterr().out


def test_web_resolution_override_survives_cli_restore(tmp_path):
    import io
    from photosplit.web.server import App
    from photosplit.imagefile import read_image
    from test_web import FakeDetect

    data = scan_bytes(tmp_path, "web.png", dpi=600, pixel_dpi=100)
    app = App(tmp_path / "out", detect=FakeDetect(), override_dpi=100)
    try:
        entry = app.add_scan("web.png", io.BytesIO(data), len(data))
        detail = app.open_scan(entry["id"])
        assert detail["dpi"] == 100 and "using 100 dpi" in detail["report_line"]
        app.save(entry["id"], {"boxes": detail["boxes"]})
    finally:
        app.close()
    assert cli.main([str(tmp_path / "made/web.png"), "-o", str(tmp_path / "out")]) == 0
    assert read_image(tmp_path / "out/web_1.png").dpi == pytest.approx(100, abs=.1)


def test_both_entry_points_examine_a_batch_layout_automatically(tmp_path):
    import io
    from PIL import Image
    from photosplit.web.server import App

    folder = tmp_path / "batch"
    preview = folder / "preview"
    preview.mkdir(parents=True)
    slots = [PhotoBox((425, y), 500, 350, 0) for y in [375, 725]]
    (preview / LAYOUT_FILE).write_text(BatchLayout.from_photos(slots).to_json())
    pixels = np.full((1100, 850), 241, np.uint8)
    pixels[200:900, 175:675] = 65
    source = tmp_path / "page.png"
    Image.fromarray(pixels).save(source, dpi=(100, 100))
    assert cli.main([str(source), "-o", str(folder)]) == 1
    assert (folder / "page_1.png").exists() and not (folder / "page_2.png").exists()
    assert cli.main([str(source), "-o", str(tmp_path / "other"),
                     "--layout", str(preview / LAYOUT_FILE)]) == 1
    app = App(folder)
    try:
        data = source.read_bytes()
        entry = app.add_scan("another.png", io.BytesIO(data), len(data))
        detail = app.open_scan(entry["id"])
        assert DOUBT_BATCH_JOIN in detail["boxes"][0]["doubts"]
    finally:
        app.close()
