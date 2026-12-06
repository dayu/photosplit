"""Tests for photosplit-web, the server behind the page.

Each test starts the server on a free port in a thread and talks to it over
HTTP, as the page does. Most tests replace detection with a stand-in that
returns fixed boxes; one test runs the real detection on a scan made with
synth.py. No browser is used.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import pytest

from photosplit import cli
from photosplit.detect import DOUBT_PRINT_ASPECT, WARN_SIZE, WARN_SIZE_SKIPPED, WARN_TILT
from photosplit.imagefile import read_image, write_image
from photosplit.model import DetectResult, PhotoBox, ScanImage
from photosplit.web import server as web
from synth import PhotoSpec, make_scan

DPI = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def scan_bytes(tmp_path: Path, name: str, dpi: float | None = DPI, size=(8.5, 11.0),
               seed: int = 0, fmt: str = "PNG", photos=None, pixel_dpi=None) -> bytes:
    """A fake scan made with synth.py, as the bytes of an image file.

    dpi: the resolution the file records, or None for none.
    pixel_dpi: the resolution the scan is drawn at; by default dpi, or 100.
    """
    specs = photos if photos is not None else [PhotoSpec((4.25, 3.0), (6.0, 4.0))]
    pixels, _ = make_scan(specs, canvas_inches=size, dpi=pixel_dpi or dpi or DPI, seed=seed)
    path = tmp_path / "made" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_image(path, pixels, ScanImage(pixels=pixels, dpi=dpi, icc_profile=None, format=fmt))
    return path.read_bytes()


def boxes_json(boxes: list[PhotoBox], turns=None) -> list[dict]:
    turns = turns or [0] * len(boxes)
    return [{"center": list(b.center), "width": b.width, "height": b.height,
             "angle": b.angle, "turn": t} for b, t in zip(boxes, turns)]


def two_boxes() -> list[PhotoBox]:
    return [PhotoBox(center=(425.0, 300.0), width=600.0, height=400.0, angle=0.0),
            PhotoBox(center=(425.0, 800.0), width=400.0, height=300.0, angle=5.0)]


class FakeDetect:
    """Stand-in for detection. Returns fixed boxes and records each call.

    doubtful_widths: scans of these widths (in pixels) get a doubt.
    """

    def __init__(self, photos=None, doubtful_widths=()):
        self.photos = two_boxes() if photos is None else photos
        self.doubtful_widths = set(doubtful_widths)
        self.calls: list[tuple[tuple[int, ...], float | None]] = []
        self.lock = threading.Lock()

    def __call__(self, pixels, dpi):
        with self.lock:
            self.calls.append((pixels.shape, dpi))
        doubt = pixels.shape[1] in self.doubtful_widths
        photos = [PhotoBox(center=p.center, width=p.width, height=p.height, angle=p.angle,
                           warnings=list(p.warnings),
                           doubts=["two photos may touch"] if doubt else list(p.doubts))
                  for p in self.photos]
        return DetectResult(photos=photos, size_check_skipped=dpi is None)


class Client:
    """A running server and a way to talk to it."""

    def __init__(self, out_dir: Path, default_dpi=None, detect=None):
        self.detect = detect if detect is not None else FakeDetect()
        self.out_dir = out_dir
        self.server = web.make_server(out_dir, default_dpi, 0, self.detect)
        self.port = self.server.port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.server.app.close()

    def raw(self, method: str, path: str, body: bytes | None = None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            conn.close()

    def call(self, method: str, path: str, data=None, expect: int = 200):
        body = None if data is None else json.dumps(data).encode()
        headers = {"Content-Type": "application/json"} if body is not None else {}
        status, kind, raw = self.raw(method, path, body, headers)
        assert kind.startswith("application/json"), (status, kind, raw[:200])
        result = json.loads(raw)
        assert status == expect, result
        return result

    def upload(self, name: str, data: bytes, expect: int = 200):
        status, kind, raw = self.raw("PUT", f"/api/scans?name={quote(name)}", data)
        result = json.loads(raw)
        assert status == expect, result
        return result

    def files(self) -> list[str]:
        if not self.out_dir.exists():
            return []
        return sorted(p.relative_to(self.out_dir).as_posix()
                      for p in self.out_dir.rglob("*") if p.is_file())


@pytest.fixture
def client(tmp_path):
    started = Client(tmp_path / "out")
    yield started
    started.close()


# ---------------------------------------------------------------------------
# Real detection, from upload to saved files
# ---------------------------------------------------------------------------


def test_real_detection_upload_open_save(tmp_path):
    started = Client(tmp_path / "out", detect=web._detect)
    try:
        specs = [PhotoSpec((4.25, 3.0), (6.0, 4.0), angle=2.0),
                 PhotoSpec((4.25, 8.2), (5.0, 3.5), angle=-1.5)]
        data = scan_bytes(tmp_path, "real.png", dpi=150, size=(8.5, 11.7), photos=specs)
        entry = started.upload("real.png", data)
        assert entry["status"] == "new" and entry["doubtful"] is None
        assert started.files() == []

        scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert scan["width"] == round(8.5 * 150) and scan["dpi"] == 150
        assert max(scan["view_width"], scan["view_height"]) == round(11.7 * 150)
        assert scan["needs_dpi"] is False and scan["restored"] is False
        assert len(scan["boxes"]) == 2
        first = scan["boxes"][0]
        assert first["center"][0] == pytest.approx(4.25 * 150, abs=3)
        assert first["center"][1] == pytest.approx(3.0 * 150, abs=3)
        assert first["angle"] == pytest.approx(2.0, abs=0.5)
        assert first["size_in"] == pytest.approx([6.0, 4.0], abs=0.05)
        assert first["turn"] == 0
        assert scan["report_line"].startswith("real.png: 2 photos")

        # Nothing is written until Save.
        assert started.files() == []
        saved = started.call("POST", f"/api/scans/{entry['id']}/save",
                             {"boxes": scan["boxes"], "dpi": scan["dpi"]})
        assert saved["written"] == ["real_1.png", "real_2.png", "preview/real.jpg",
                                    "preview/real.boxes.json"]
        assert saved["deleted"] == []
        photo = read_image(tmp_path / "out" / "real_1.png")
        assert photo.pixels.shape[1] == pytest.approx(900, abs=6)
        assert photo.dpi == 150
        state = started.call("GET", "/api/state")
        assert state["scans"][0]["status"] == "saved"
        assert state["scans"][0]["photo_count"] == 2
    finally:
        started.close()


# ---------------------------------------------------------------------------
# State and statuses
# ---------------------------------------------------------------------------


def test_state_and_statuses(client, tmp_path):
    state = client.call("GET", "/api/state")
    assert state["scans"] == [] and state["default_dpi"] is None
    assert state["out_dir"] == str(tmp_path / "out")

    entry = client.upload("a.png", scan_bytes(tmp_path, "a.png"))
    assert entry == {"id": entry["id"], "name": "a.png", "status": "new",
                     "doubtful": None, "photo_count": None, "photo_names": "a_N.png"}
    assert client.detect.calls == []

    scan = client.call("POST", f"/api/scans/{entry['id']}/open", {})
    assert client.call("GET", "/api/state")["scans"][0]["status"] == "opened"
    assert scan["edited"] is False
    # Detection runs once; opening again uses the cached boxes.
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    assert len(client.detect.calls) == 1

    boxes = boxes_json(two_boxes())
    boxes[0]["center"] = [430.0, 300.0]
    checked = client.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": boxes})
    assert checked["edited"] is True and checked["status"] == "edited"
    assert client.call("GET", "/api/state")["scans"][0]["status"] == "edited"

    client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": boxes})
    listed = client.call("GET", "/api/state")["scans"][0]
    assert listed["status"] == "saved" and listed["photo_count"] == 2
    assert listed["doubtful"] is False
    # The page shows the saved boxes when the scan is opened again.
    again = client.call("POST", f"/api/scans/{entry['id']}/open", {})
    assert again["boxes"][0]["center"] == [430.0, 300.0]
    assert again["edited"] is False


def test_view_image_is_scaled_down(tmp_path):
    started = Client(tmp_path / "out")
    try:
        entry = started.upload("big.png", scan_bytes(tmp_path, "big.png", dpi=300))
        scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert (scan["width"], scan["height"]) == (2550, 3300)
        assert scan["view_height"] == 2400
        assert scan["view_width"] == round(2550 * 2400 / 3300)
        status, kind, raw = started.raw("GET", f"/api/scans/{entry['id']}/view.jpg")
        assert status == 200 and kind == "image/jpeg"
        view = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert view.shape[:2] == (scan["view_height"], scan["view_width"])
    finally:
        started.close()


# ---------------------------------------------------------------------------
# Checks and the small picture of one photo
# ---------------------------------------------------------------------------


def test_check_gives_sizes_and_warnings(client, tmp_path):
    entry = client.upload("a.png", scan_bytes(tmp_path, "a.png"))
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    boxes = [
        {"center": [425, 300], "width": 600, "height": 400, "angle": 0, "turn": 0},
        {"center": [425, 800], "width": 500, "height": 500, "angle": 0, "turn": 0},
        {"center": [425, 600], "width": 600, "height": 400, "angle": 30, "turn": 90},
        {"center": [10, 10], "width": 300, "height": 200, "angle": 0, "turn": 0},
    ]
    checked = client.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": boxes})
    out = checked["boxes"]
    assert out[0]["size_in"] == pytest.approx([6.0, 4.0])
    assert out[0]["warnings"] == [] and out[0]["doubts"] == []
    assert out[1]["warnings"] == [WARN_SIZE]
    assert WARN_TILT in out[2]["warnings"] and out[2]["turn"] == 90
    assert out[3]["doubts"] == [web.DOUBT_PAST_EDGE]
    assert checked["doubtful"] is True
    assert "DOUBTFUL" in checked["report_line"]


def test_untouched_boxes_keep_the_notes_from_detection(tmp_path):
    photos = two_boxes()
    photos[1].doubts = ["the left edge may be too far out"]
    photos[1].warnings = ["wavy edge (left), the box follows its outermost points"]
    started = Client(tmp_path / "out", detect=FakeDetect(photos=photos))
    try:
        entry = started.upload("a.png", scan_bytes(tmp_path, "a.png"))
        scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert scan["boxes"][1]["doubts"] == ["the left edge may be too far out"]
        assert scan["doubtful"] is True and scan["scan_doubts"] == []
        moved = boxes_json(photos)
        moved[1]["center"] = [440.0, 800.0]
        checked = started.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": moved})
        assert checked["boxes"][1]["doubts"] == []
        assert checked["doubtful"] is False
        none = started.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": []})
        assert none["scan_doubts"] == ["no photo found"] and none["doubtful"] is True
    finally:
        started.close()


def test_crop_preview_is_small_and_turned(client, tmp_path):
    entry = client.upload("a.png", scan_bytes(tmp_path, "a.png"))
    box = {"center": [425, 300], "width": 600, "height": 400, "angle": 3, "turn": 0}
    status, kind, raw = client.raw("POST", f"/api/scans/{entry['id']}/crop-preview",
                                   json.dumps({"box": box, "dpi": DPI}).encode())
    assert status == 200 and kind == "image/jpeg"
    small = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert small.shape[:2] == (267, 400)
    box["turn"] = 90
    status, _, raw = client.raw("POST", f"/api/scans/{entry['id']}/crop-preview",
                                json.dumps({"box": box}).encode())
    turned = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert turned.shape[:2] == (400, 267)


def test_bad_boxes_are_refused(client, tmp_path):
    entry = client.upload("a.png", scan_bytes(tmp_path, "a.png"))
    good = {"center": [425, 300], "width": 600, "height": 400, "angle": 0, "turn": 0}
    for change in ({"angle": 50}, {"turn": 45}, {"width": -1}, {"center": [1]},
                   {"height": "x"}, {"width": 1e9}, {"turn": True}):
        bad = dict(good, **change)
        result = client.call("POST", f"/api/scans/{entry['id']}/check",
                             {"boxes": [bad]}, expect=400)
        assert result["error"]
    result = client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": "no"}, expect=400)
    assert "list" in result["error"]
    assert client.files() == []
    status, _, raw = client.raw("POST", f"/api/scans/{entry['id']}/check", b"{not json")
    assert status == 400 and "JSON" in json.loads(raw)["error"]
    client.call("POST", "/api/scans/s999/open", {}, expect=404)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def test_save_writes_the_same_files_as_the_command(tmp_path, monkeypatch):
    data = scan_bytes(tmp_path, "same.png")
    scans = tmp_path / "scans"
    scans.mkdir()
    (scans / "same.png").write_bytes(data)
    monkeypatch.setattr(cli, "detect_photos", FakeDetect())
    assert cli.main([str(scans), "-o", str(tmp_path / "cli_out")]) == 0

    started = Client(tmp_path / "web_out")
    try:
        entry = started.upload("same.png", data)
        scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
        started.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": scan["boxes"]})
    finally:
        started.close()
    for name in ["same_1.png", "same_2.png", "preview/same.jpg"]:
        assert (tmp_path / "cli_out" / name).read_bytes() == \
            (tmp_path / "web_out" / name).read_bytes(), name


def test_save_turns_photos_and_writes_fixes_file(client, tmp_path):
    data = scan_bytes(tmp_path, "t.png")
    entry = client.upload("t.png", data)
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    boxes = boxes_json(two_boxes(), turns=[90, 180])
    saved = client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": boxes})
    assert "preview/t.boxes.json" in saved["written"]
    first = read_image(client.out_dir / "t_1.png")
    assert first.pixels.shape[:2] == (600, 400)
    fixes = json.loads((client.out_dir / "preview" / "t.boxes.json").read_text())
    assert fixes["version"] == 1 and fixes["scan"] == "t.png"
    assert fixes["fingerprint"] == hashlib.sha256(data).hexdigest()
    assert fixes["dpi"] is None  # the file records its own resolution
    assert [b["turn"] for b in fixes["boxes"]] == [90, 180]
    assert fixes["boxes"][1]["angle"] == 5.0


def test_save_deletes_only_photos_this_scan_saved_before(client, tmp_path):
    out = client.out_dir
    out.mkdir()
    # Files photosplit-web never wrote, some with the names of older photos.
    for name in ["a_3.png", "a_10.png", "a_x.png", "a_2.jpg", "b_3.png", "A_1.png.txt"]:
        (out / name).write_bytes(b"old")
    entry = client.upload("a.png", scan_bytes(tmp_path, "a.png"))
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    saved = client.call("POST", f"/api/scans/{entry['id']}/save",
                        {"boxes": boxes_json(two_boxes())})
    assert saved["deleted"] == []
    fixes = json.loads((out / "preview" / "a.boxes.json").read_text())
    assert [p["name"] for p in fixes["photos"]] == ["a_1.png", "a_2.png"]
    first = fixes["photos"][0]
    assert first["sha256"] == hashlib.sha256((out / "a_1.png").read_bytes()).hexdigest()
    assert first["size"] == (out / "a_1.png").stat().st_size
    saved = client.call("POST", f"/api/scans/{entry['id']}/save",
                        {"boxes": boxes_json(two_boxes()[:1])})
    assert saved["deleted"] == ["a_2.png"]
    assert saved["written"] == ["a_1.png", "preview/a.jpg", "preview/a.boxes.json"]
    assert client.files() == ["A_1.png.txt", "a_1.png", "a_10.png", "a_2.jpg", "a_3.png",
                              "a_x.png", "b_3.png", "preview/a.boxes.json", "preview/a.jpg"]
    fixes = json.loads((out / "preview" / "a.boxes.json").read_text())
    assert [p["name"] for p in fixes["photos"]] == ["a_1.png"]


def test_save_in_a_later_session_deletes_the_photos_in_the_fixes_file(tmp_path):
    out = tmp_path / "out"
    photos = two_boxes() + [PhotoBox(center=(425.0, 1000.0), width=300.0, height=150.0,
                                     angle=0.0)]
    data = scan_bytes(tmp_path, "a.png")
    _save_session(out, [("a.png", data)], detect=FakeDetect(photos=photos))
    answers, _ = _save_session(out, [("a.png", data)], edit=lambda boxes: boxes.pop())
    assert answers[0]["deleted"] == ["a_3.png"]
    assert answers[0]["written"][:2] == ["a_1.png", "a_2.png"]


def test_save_keeps_an_original_that_is_not_on_the_page(client, tmp_path):
    # The output folder holds two original scans, and only page.png is sent.
    out = client.out_dir
    out.mkdir()
    page = scan_bytes(tmp_path, "page.png", seed=1)
    other = scan_bytes(tmp_path, "page_2.png", seed=2)
    (out / "page.png").write_bytes(page)
    (out / "page_2.png").write_bytes(other)
    entry = client.upload("page.png", page)
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    saved = client.call("POST", f"/api/scans/{entry['id']}/save",
                        {"boxes": boxes_json(two_boxes()[:1])})
    assert saved["deleted"] == []
    assert (out / "page_2.png").read_bytes() == other
    assert (out / "page.png").read_bytes() == page


def test_save_refuses_to_write_over_a_file_it_did_not_save(client, tmp_path):
    out = client.out_dir
    out.mkdir()
    (out / "page_1.png").write_bytes(b"someone's photo")
    entry = client.upload("page.png", scan_bytes(tmp_path, "page.png"))
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    result = client.call("POST", f"/api/scans/{entry['id']}/save",
                         {"boxes": boxes_json(two_boxes())}, expect=409)
    assert "page_1.png" in result["error"] and "nothing was saved" in result["error"]
    assert "page_2.png" not in result["error"]
    assert (out / "page_1.png").read_bytes() == b"someone's photo"
    assert client.files() == ["page_1.png"]

    # Once the file is moved away, the scan saves, and a second save may
    # write over the photos the first one wrote.
    (out / "page_1.png").unlink()
    client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": boxes_json(two_boxes())})
    client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": boxes_json(two_boxes())})
    assert (out / "page_1.png").read_bytes() != b"someone's photo"


def test_same_name_scans_both_stay_and_keep_their_names(client, tmp_path):
    first = client.upload("scan.png", scan_bytes(tmp_path, "1/scan.png", seed=1))
    second = client.upload("scan.png", scan_bytes(tmp_path, "2/scan.png", seed=2))
    third = client.upload("scan.jpg", scan_bytes(tmp_path, "3/scan.jpg", seed=3, fmt="JPEG"))
    state = client.call("GET", "/api/state")
    assert [s["name"] for s in state["scans"]] == ["scan.png", "scan.png", "scan.jpg"]
    assert [s["photo_names"] for s in state["scans"]] == [
        "scan_N.png", "scan.png_N.png", "scan_N.jpg"]
    assert len({first["id"], second["id"], third["id"]}) == 3
    one_box = boxes_json(two_boxes()[:1])
    written = []
    for entry in (first, second, third):
        client.call("POST", f"/api/scans/{entry['id']}/open", {})
        written.append(client.call("POST", f"/api/scans/{entry['id']}/save",
                                   {"boxes": one_box})["written"])
    assert written == [
        ["scan_1.png", "preview/scan.jpg", "preview/scan.boxes.json"],
        ["scan.png_1.png", "preview/scan.png.jpg", "preview/scan.png.boxes.json"],
        ["scan_1.jpg", "preview/scan.jpg.jpg", "preview/scan.jpg.boxes.json"],
    ]


def test_save_all_skips_doubtful_until_forced(tmp_path):
    # Scans 850 pixels wide are doubtful, 900 wide are fine.
    started = Client(tmp_path / "out", detect=FakeDetect(doubtful_widths={850}))
    try:
        good = started.upload("good.png", scan_bytes(tmp_path, "good.png", size=(9.0, 11.0)))
        bad = started.upload("bad.png", scan_bytes(tmp_path, "bad.png", size=(8.5, 11.0)))
        opened = started.upload("open.png", scan_bytes(tmp_path, "open.png", size=(9.0, 11.0)))
        started.call("POST", f"/api/scans/{opened['id']}/open", {})

        result = started.call("POST", "/api/save-all", {"force": False})
        assert [s["name"] for s in result["saved"]] == ["good.png"]
        assert result["saved"][0]["written"][:2] == ["good_1.png", "good_2.png"]
        assert result["skipped_doubtful"] == ["bad.png"]
        assert result["errors"] == []
        assert not (tmp_path / "out" / "bad_1.png").exists()
        # A scan the page has opened is left to the page.
        assert not (tmp_path / "out" / "open_1.png").exists()

        result = started.call("POST", "/api/save-all", {"force": True})
        assert [s["name"] for s in result["saved"]] == ["bad.png"]
        assert (tmp_path / "out" / "bad_1.png").exists()
        statuses = {s["id"]: s["status"] for s in started.call("GET", "/api/state")["scans"]}
        assert statuses == {good["id"]: "saved", bad["id"]: "saved", opened["id"]: "opened"}
        started.call("POST", "/api/save-all", {"force": "yes"}, expect=400)
    finally:
        started.close()


# ---------------------------------------------------------------------------
# Reopening with a fixes file
# ---------------------------------------------------------------------------


def test_reopen_restores_saved_fixes(tmp_path):
    data = scan_bytes(tmp_path, "r.png", dpi=None)
    fixed = boxes_json([PhotoBox(center=(400.0, 310.0), width=590.0, height=395.0,
                                 angle=1.25)], turns=[270])
    first = Client(tmp_path / "out")
    try:
        entry = first.upload("r.png", data)
        first.call("POST", f"/api/scans/{entry['id']}/open", {})
        first.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": fixed, "dpi": 120})
    finally:
        first.close()

    second = Client(tmp_path / "out")
    try:
        entry = second.upload("r.png", data)
        scan = second.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert second.detect.calls == []
        assert scan["restored"] is True and "restored" in scan["notice"]
        assert scan["dpi"] == 120 and scan["needs_dpi"] is True
        assert [{k: b[k] for k in ("center", "width", "height", "angle", "turn")}
                for b in scan["boxes"]] == fixed
        assert scan["edited"] is False and scan["status"] == "opened"
    finally:
        second.close()


def test_fixes_for_a_different_file_are_ignored(tmp_path):
    out = tmp_path / "out"
    first = Client(out)
    try:
        entry = first.upload("r.png", scan_bytes(tmp_path, "1/r.png", seed=1))
        first.call("POST", f"/api/scans/{entry['id']}/open", {})
        first.call("POST", f"/api/scans/{entry['id']}/save",
                   {"boxes": boxes_json(two_boxes()[:1])})
    finally:
        first.close()

    second = Client(out)
    try:
        entry = second.upload("r.png", scan_bytes(tmp_path, "2/r.png", seed=2))
        scan = second.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert len(second.detect.calls) == 1
        assert scan["restored"] is False
        assert "ignored" in scan["notice"]
        assert len(scan["boxes"]) == 2
    finally:
        second.close()


def test_broken_fixes_file_runs_detection(tmp_path):
    preview = tmp_path / "out" / "preview"
    preview.mkdir(parents=True)
    (preview / "r.boxes.json").write_text("{broken")
    started = Client(tmp_path / "out")
    try:
        entry = started.upload("r.png", scan_bytes(tmp_path, "r.png"))
        scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert scan["restored"] is False and "could not be read" in scan["notice"]
        assert len(scan["boxes"]) == 2
    finally:
        started.close()


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def test_scan_without_resolution_asks_for_dpi(client, tmp_path):
    entry = client.upload("n.png", scan_bytes(tmp_path, "n.png", dpi=None))
    scan = client.call("POST", f"/api/scans/{entry['id']}/open", {})
    assert scan["needs_dpi"] is True and scan["dpi"] is None
    assert scan["dpi_note"] == "the file records no resolution"
    assert scan["boxes"][0]["size_in"] is None
    assert client.detect.calls[-1][1] is None

    # No box changed yet: a new dpi runs detection again.
    scan = client.call("POST", f"/api/scans/{entry['id']}/dpi", {"dpi": 100})
    assert scan["dpi"] == 100 and client.detect.calls[-1][1] == 100
    assert scan["boxes"][0]["size_in"] == pytest.approx([6.0, 4.0])
    assert len(client.detect.calls) == 2

    # After a change by hand, a new dpi keeps the boxes and only checks again.
    moved = boxes_json(two_boxes())
    moved[0]["width"] = 700.0
    client.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": moved})
    scan = client.call("POST", f"/api/scans/{entry['id']}/dpi", {"dpi": 140})
    assert len(client.detect.calls) == 2
    assert scan["boxes"][0]["width"] == 700.0
    assert scan["boxes"][0]["size_in"] == pytest.approx([5.0, 400 / 140], abs=1e-3)

    client.call("POST", f"/api/scans/{entry['id']}/dpi", {"dpi": 1}, expect=400)
    client.call("POST", f"/api/scans/{entry['id']}/dpi", {"dpi": "x"}, expect=400)
    client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": moved, "dpi": 140})
    assert read_image(client.out_dir / "n_1.png").dpi == 140


def test_default_dpi_fills_in_and_recorded_dpi_wins(tmp_path):
    started = Client(tmp_path / "out", default_dpi=100)
    try:
        none = started.upload("n.png", scan_bytes(tmp_path, "n.png", dpi=None))
        scan = started.call("POST", f"/api/scans/{none['id']}/open", {})
        assert scan["needs_dpi"] is True and scan["dpi"] == 100
        own = started.upload("o.png", scan_bytes(tmp_path, "o.png", dpi=100))
        scan = started.call("POST", f"/api/scans/{own['id']}/open", {})
        assert scan["needs_dpi"] is False and scan["dpi"] == 100 and scan["dpi_note"] is None
        started.call("POST", f"/api/scans/{own['id']}/dpi", {"dpi": 200}, expect=400)
        # 30 dpi would make an 850 x 1100 pixel scan 37 inches long.
        wrong = started.upload("w.png", scan_bytes(tmp_path, "w.png", dpi=30, pixel_dpi=DPI))
        scan = started.call("POST", f"/api/scans/{wrong['id']}/open", {})
        assert scan["needs_dpi"] is True and scan["dpi"] == 100
        assert "30 dpi" in scan["dpi_note"]
        assert "100 dpi is used instead" in scan["report_line"]
    finally:
        started.close()


def test_edited_checks_use_the_size_rules_without_dpi(client, tmp_path):
    entry = client.upload("n.png", scan_bytes(tmp_path, "n.png", dpi=None))
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    moved = boxes_json(two_boxes())
    moved[0]["width"] = 800.0
    checked = client.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": moved})
    assert checked["boxes"][0]["warnings"] == [WARN_SIZE_SKIPPED]
    assert checked["boxes"][0]["doubts"] == [DOUBT_PRINT_ASPECT]
    assert "type the resolution" in checked["report_line"]


# ---------------------------------------------------------------------------
# Uploads that are refused
# ---------------------------------------------------------------------------


def test_bad_uploads_are_refused(client, tmp_path):
    good = scan_bytes(tmp_path, "a.png")
    for name in ["../a.png", "sub/a.png", "a\\b.png", "a.gif", "a", "", "..", "a\x00.png"]:
        result = client.upload(name, good, expect=400)
        assert result["error"], name
    status, _, raw = client.raw("PUT", "/api/scans", good)
    assert status == 400 and json.loads(raw)["error"]
    result = client.upload("text.png", b"this is not an image", expect=400)
    assert "cannot read text.png" in result["error"]
    client.upload("empty.jpg", b"", expect=400)
    assert client.call("GET", "/api/state")["scans"] == []
    # Nothing is left in the temporary folder from refused uploads.
    assert list(client.server.app.temp_dir.iterdir()) == []
    client.call("POST", "/api/scans", {}, expect=405)


# ---------------------------------------------------------------------------
# Host and origin checks, page files
# ---------------------------------------------------------------------------


def test_host_header_must_name_this_server(client):
    port = client.port
    for host in ["evil.example:%d" % port, "127.0.0.1:1", "localhost", "127.0.0.1"]:
        status, _, raw = client.raw("GET", "/api/state", headers={"Host": host})
        assert status == 403, host
        assert "127.0.0.1" in json.loads(raw)["error"]
    for host in [f"127.0.0.1:{port}", f"localhost:{port}", f"LOCALHOST:{port}"]:
        status, _, _ = client.raw("GET", "/api/state", headers={"Host": host})
        assert status == 200, host
    status, _, _ = client.raw("POST", "/api/quit", b"{}",
                              headers={"Origin": "http://evil.example"})
    assert status == 403
    status, _, _ = client.raw("GET", "/api/state",
                              headers={"Origin": f"http://localhost:{port}"})
    assert status == 200


def test_page_files(client):
    index = Path(web.__file__).parent / "static" / "index.html"
    status, kind, _ = client.raw("GET", "/")
    if index.is_file():
        assert status == 200 and kind.startswith("text/html")
    else:
        assert status == 404
    for path in ["/static/../server.py", "/static/server.py", "/static/.hidden",
                 "/static/nothing.js", "/nothing"]:
        status, _, _ = client.raw("GET", path)
        assert status == 404, path


# ---------------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------------


def test_quit_stops_the_server_and_deletes_the_copies(tmp_path):
    started = Client(tmp_path / "out")
    entry = started.upload("a.png", scan_bytes(tmp_path, "a.png"))
    temp = started.server.app.temp_dir
    assert (temp / entry["id"] / "scan.png").is_file()
    assert started.call("POST", "/api/quit", {}) == {"ok": True}
    started.thread.join(timeout=10)
    assert not started.thread.is_alive()
    started.server.server_close()
    started.server.app.close()
    assert not temp.exists()


def test_command_starts_prints_address_and_quits(tmp_path):
    out = tmp_path / "out"
    process = subprocess.Popen(
        [sys.executable, "-m", "photosplit.web.server", "-o", str(out), "--no-browser"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        first = process.stdout.readline()
        assert first.startswith("photosplit-web: the page is at http://127.0.0.1:")
        port = int(first.rsplit(":", 1)[1].strip().rstrip("/"))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/api/state")
        state = json.loads(conn.getresponse().read())
        assert state["out_dir"] == str(out)
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/api/quit", body=b"{}")
        assert json.loads(conn.getresponse().read()) == {"ok": True}
        conn.close()
        assert process.wait(timeout=20) == 0
        assert "stopped" in process.stdout.read()
        # Nothing was saved, so the output folder was not made.
        assert not out.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_command_refuses_a_file_as_output_folder(tmp_path, capsys):
    target = tmp_path / "file.txt"
    target.write_text("x")
    assert web.main(["-o", str(target), "--no-browser"]) == 2
    assert "is a file" in capsys.readouterr().err


def test_command_refuses_a_busy_port(tmp_path, capsys):
    started = Client(tmp_path / "out")
    try:
        assert web.main(["--port", str(started.port), "--no-browser"]) == 2
        assert "cannot listen" in capsys.readouterr().err
    finally:
        started.close()


def test_upload_while_detection_runs_does_not_wait(tmp_path):
    gate = threading.Event()

    class SlowDetect(FakeDetect):
        def __call__(self, pixels, dpi):
            gate.wait(10)
            return super().__call__(pixels, dpi)

    started = Client(tmp_path / "out", detect=SlowDetect())
    try:
        entry = started.upload("a.png", scan_bytes(tmp_path, "a.png"))
        opener = threading.Thread(target=started.call,
                                  args=("POST", f"/api/scans/{entry['id']}/open", {}))
        opener.start()
        time.sleep(0.2)
        began = time.monotonic()
        started.call("GET", "/api/state")
        started.upload("b.png", scan_bytes(tmp_path, "b.png"))
        assert time.monotonic() - began < 5
        gate.set()
        opener.join(10)
    finally:
        gate.set()
        started.close()


# ---------------------------------------------------------------------------
# Names and fixes files across sessions
# ---------------------------------------------------------------------------


def _save_session(out: Path, uploads, edit=None, detect=None):
    """One server session: send each (name, data), save it, and stop.

    edit: a function that changes the boxes of each scan before saving.
    Returns the save answers and the scan details, in order.
    """
    started = Client(out, detect=detect)
    answers, details = [], []
    try:
        for name, data in uploads:
            entry = started.upload(name, data)
            scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
            details.append(scan)
            boxes = [{k: b[k] for k in ("center", "width", "height", "angle", "turn")}
                     for b in scan["boxes"]]
            if edit is not None:
                edit(boxes)
            answers.append(started.call("POST", f"/api/scans/{entry['id']}/save",
                                        {"boxes": boxes}))
    finally:
        started.close()
    return answers, details


def _tilt(angle, turn=0):
    def edit(boxes):
        boxes[0]["angle"] = angle
        boxes[0]["turn"] = turn
    return edit


def test_restored_box_gets_aspect_check_and_keeps_earlier_doubts(tmp_path):
    out = tmp_path / "out"
    uploads = [("old.png", scan_bytes(tmp_path, "old.png"))]
    _save_session(out, uploads)
    path = out / "preview" / "old.boxes.json"
    fixes = json.loads(path.read_text())
    fixes["boxes"][0].update(width=800, height=400, doubts=["previous edge doubt"])
    path.write_text(json.dumps(fixes))
    _, (scan,) = _save_session(out, uploads)
    assert scan["restored"]
    assert scan["boxes"][0]["doubts"] == ["previous edge doubt", DOUBT_PRINT_ASPECT]


def test_scan_with_another_name_does_not_take_a_saved_fixes_file(tmp_path):
    out = tmp_path / "out"
    jpg = scan_bytes(tmp_path, "a.jpg", seed=1, fmt="JPEG")
    png = scan_bytes(tmp_path, "a.png", seed=2)
    _save_session(out, [("a.jpg", jpg)], edit=_tilt(3.0, 90))
    fixes = (out / "preview" / "a.boxes.json").read_text()

    # a.png alone must not get the preview and fixes file of a.jpg.
    answers, _ = _save_session(out, [("a.png", png)])
    assert answers[0]["written"] == ["a_1.png", "a_2.png", "preview/a.png.jpg",
                                     "preview/a.png.boxes.json"]
    assert (out / "preview" / "a.boxes.json").read_text() == fixes

    # a.jpg gets its fixes back.
    _, details = _save_session(out, [("a.jpg", jpg)])
    assert details[0]["restored"] is True
    assert details[0]["boxes"][0]["angle"] == 3.0 and details[0]["boxes"][0]["turn"] == 90


def test_scan_finds_its_own_fixes_under_another_name(tmp_path):
    out = tmp_path / "out"
    jpg = scan_bytes(tmp_path, "a.jpg", seed=1, fmt="JPEG")
    png = scan_bytes(tmp_path, "a.png", seed=2)
    _save_session(out, [("a.jpg", jpg), ("a.png", png)], edit=_tilt(2.0, 180))
    assert (out / "preview" / "a.png.boxes.json").is_file()
    jpg_fixes = (out / "preview" / "a.boxes.json").read_text()

    # a.png alone, in the other order: it finds a.png.boxes.json.
    answers, details = _save_session(out, [("a.png", png)])
    assert details[0]["restored"] is True and details[0]["boxes"][0]["turn"] == 180
    assert "a.png.boxes.json" in details[0]["notice"]
    assert answers[0]["written"][-2:] == ["preview/a.png.jpg", "preview/a.png.boxes.json"]
    assert (out / "preview" / "a.boxes.json").read_text() == jpg_fixes


def test_same_name_scans_keep_their_own_names_in_a_later_session(tmp_path):
    out = tmp_path / "out"
    first = scan_bytes(tmp_path, "1/a.jpg", seed=1, fmt="JPEG")
    second = scan_bytes(tmp_path, "2/a.jpg", seed=2, fmt="JPEG")
    photos = two_boxes() + [PhotoBox(center=(425.0, 1000.0), width=300.0, height=150.0,
                                     angle=0.0)]
    _save_session(out, [("a.jpg", first)], edit=_tilt(3.0),
                  detect=FakeDetect(photos=photos))
    answers, _ = _save_session(out, [("a.jpg", first), ("a.jpg", second)], edit=_tilt(-2.0))
    assert answers[1]["written"][0] == "a.jpg_1.jpg"
    before = {name: (out / name).read_bytes() for name in ["a_1.jpg", "a_2.jpg"]}
    first_fixes = json.loads((out / "preview" / "a.boxes.json").read_text())

    # The second file alone finds its own fixes and keeps its own names.
    answers, details = _save_session(out, [("a.jpg", second)])
    assert details[0]["restored"] is True and details[0]["boxes"][0]["angle"] == -2.0
    assert answers[0]["written"] == ["a.jpg_1.jpg", "a.jpg_2.jpg", "preview/a.jpg.jpg",
                                     "preview/a.jpg.boxes.json"]
    assert answers[0]["deleted"] == []
    for name, data in before.items():
        assert (out / name).read_bytes() == data
    assert json.loads((out / "preview" / "a.boxes.json").read_text()) == first_fixes


def test_fixes_file_records_the_photo_names(client, tmp_path):
    entry = client.upload("t.png", scan_bytes(tmp_path, "t.png"))
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": boxes_json(two_boxes())})
    fixes = json.loads((client.out_dir / "preview" / "t.boxes.json").read_text())
    assert (fixes["start"], fixes["extension"]) == ("t", ".png")


def test_rescan_with_the_same_name_says_save_replaces_the_old_files(tmp_path):
    out = tmp_path / "out"
    _save_session(out, [("r.png", scan_bytes(tmp_path, "1/r.png", seed=1))])
    _, details = _save_session(out, [("r.png", scan_bytes(tmp_path, "2/r.png", seed=2))])
    assert details[0]["restored"] is False
    assert "ignored" in details[0]["notice"] and "r_N.png" in details[0]["notice"]


# ---------------------------------------------------------------------------
# Original scans in the output folder
# ---------------------------------------------------------------------------


def test_save_does_not_write_over_an_uploaded_scan(client, tmp_path):
    out = client.out_dir
    out.mkdir()
    originals = {"scan.png": scan_bytes(tmp_path, "scan.png", seed=1)}
    for n in range(1, 5):
        originals[f"scan_{n}.png"] = scan_bytes(tmp_path, f"scan_{n}.png", seed=n + 1)
    for name, data in originals.items():
        (out / name).write_bytes(data)
    ids = {name: client.upload(name, data)["id"] for name, data in originals.items()}
    client.call("POST", f"/api/scans/{ids['scan.png']}/open", {})
    result = client.call("POST", f"/api/scans/{ids['scan.png']}/save",
                         {"boxes": boxes_json(two_boxes()[:1])}, expect=409)
    assert "scan_1.png" in result["error"] and "nothing was saved" in result["error"]
    for name, data in originals.items():
        assert (out / name).read_bytes() == data, name
    assert not (out / "preview").exists() or list((out / "preview").iterdir()) == []

    # Save all leaves them alone too.
    result = client.call("POST", "/api/save-all", {"force": True})
    for name, data in originals.items():
        assert (out / name).read_bytes() == data, name


def test_save_does_not_delete_an_uploaded_scan(tmp_path):
    out = tmp_path / "out"
    photos = two_boxes() + [PhotoBox(center=(425.0, 1000.0), width=300.0, height=150.0,
                                     angle=0.0)]
    data = scan_bytes(tmp_path, "a.png")
    _save_session(out, [("a.png", data)], detect=FakeDetect(photos=photos))
    # Later an original scan takes the place of the third photo.
    other = scan_bytes(tmp_path, "a_3.png", seed=5)
    (out / "a_3.png").write_bytes(other)
    started = Client(out)
    try:
        started.upload("a_3.png", other)
        entry = started.upload("a.png", data)
        started.call("POST", f"/api/scans/{entry['id']}/open", {})
        saved = started.call("POST", f"/api/scans/{entry['id']}/save",
                             {"boxes": boxes_json(two_boxes())})
    finally:
        started.close()
    assert saved["deleted"] == []
    assert (out / "a_3.png").read_bytes() == other


def test_upload_named_view_jpg_keeps_its_full_copy(client, tmp_path):
    data = scan_bytes(tmp_path, "view.jpg", dpi=300, fmt="JPEG")
    entry = client.upload("view.jpg", data)
    scan = client.server.app.scan(entry["id"])
    assert hashlib.sha256(scan.path.read_bytes()).hexdigest() == scan.fingerprint
    assert read_image(scan.path).pixels.shape[:2] == (3300, 2550)
    assert scan.view_path != scan.path


# ---------------------------------------------------------------------------
# Resolution after a save
# ---------------------------------------------------------------------------


def test_new_dpi_after_a_save_without_changes_finds_the_photos_again(client, tmp_path):
    entry = client.upload("n.png", scan_bytes(tmp_path, "n.png", dpi=None))
    scan = client.call("POST", f"/api/scans/{entry['id']}/open", {})
    client.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": scan["boxes"]})
    assert len(client.detect.calls) == 1
    scan = client.call("POST", f"/api/scans/{entry['id']}/dpi", {"dpi": 100})
    assert len(client.detect.calls) == 2 and client.detect.calls[-1][1] == 100
    # The saved files were made with the old boxes, so the scan needs saving.
    assert scan["status"] == "opened"


def _save_with_dpi(out: Path, data: bytes, boxes: list[dict], dpi: float) -> None:
    """One session that saves the scan r.png with boxes at dpi."""
    started = Client(out)
    try:
        entry = started.upload("r.png", data)
        started.call("POST", f"/api/scans/{entry['id']}/open", {})
        started.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": boxes, "dpi": dpi})
    finally:
        started.close()


def test_new_dpi_on_kept_boxes_is_an_unsaved_change(tmp_path):
    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "r.png", dpi=None)
    boxes = boxes_json(two_boxes()[:1])
    _save_with_dpi(out, data, boxes, 120)

    started = Client(out)
    try:
        entry = started.upload("r.png", data)
        path = f"/api/scans/{entry['id']}"
        scan = started.call("POST", f"{path}/open", {})
        assert scan["restored"] is True and scan["status"] == "opened"
        # Restored boxes stay with a new dpi, and the new dpi is not saved yet.
        scan = started.call("POST", f"{path}/dpi", {"dpi": 150})
        assert started.detect.calls == []
        assert scan["dpi"] == 150 and scan["edited"] is True and scan["status"] == "edited"
        assert started.call("GET", "/api/state")["scans"][0]["status"] == "edited"
        # Back to the saved dpi: nothing is left to save.
        scan = started.call("POST", f"{path}/dpi", {"dpi": 120})
        assert scan["edited"] is False and scan["status"] == "opened"
        # A check that brings another dpi is an unsaved change too.
        scan = started.call("POST", f"{path}/check", {"boxes": boxes, "dpi": 130})
        assert scan["status"] == "edited"
        started.call("POST", f"{path}/save", {"boxes": boxes, "dpi": 130})
        assert started.call("GET", "/api/state")["scans"][0]["status"] == "saved"
        # After a save in this session, a new dpi is unsaved again.
        scan = started.call("POST", f"{path}/dpi", {"dpi": 140})
        assert scan["status"] == "edited"
        assert started.detect.calls == []
    finally:
        started.close()


def test_dpi_in_the_request_wins_over_the_fixes_file(tmp_path):
    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "r.png", dpi=None)
    boxes = boxes_json(two_boxes()[:1])
    _save_with_dpi(out, data, boxes, 120)

    # Each time the scan was never opened, and the first request that
    # touches it brings a dpi.
    for action, body, dpi in [("dpi", {"dpi": 150}, 150),
                              ("check", {"boxes": boxes, "dpi": 160}, 160),
                              ("save", {"boxes": boxes, "dpi": 170}, 170)]:
        started = Client(out)
        try:
            entry = started.upload("r.png", data)
            started.call("POST", f"/api/scans/{entry['id']}/{action}", body)
            scan = started.server.app.scan(entry["id"])
            assert scan.restored is True and scan.dpi == dpi, action
            assert started.detect.calls == [], action
        finally:
            started.close()
    assert read_image(out / "r_1.png").dpi == 170
    assert json.loads((out / "preview" / "r.boxes.json").read_text())["dpi"] == 170


# ---------------------------------------------------------------------------
# Opening a scan and the GET routes
# ---------------------------------------------------------------------------


def test_get_requests_do_not_open_a_scan(client, tmp_path):
    entry = client.upload("a.png", scan_bytes(tmp_path, "a.png"))
    path = f"/api/scans/{entry['id']}"
    # The old way to open a scan. Another site could send it with an <img> tag.
    result = client.call("GET", path, expect=405)
    assert "POST" in result["error"] and "/open" in result["error"]
    status, kind, _ = client.raw("GET", f"{path}/view.jpg")
    assert status == 200 and kind == "image/jpeg"
    client.call("GET", "/api/state")
    for action in ("open", "dpi", "check", "save", "crop-preview"):
        client.call("GET", f"{path}/{action}", expect=405)
    assert client.detect.calls == []
    assert client.call("GET", "/api/state")["scans"][0]["status"] == "new"

    scan = client.call("POST", f"{path}/open", {})
    assert scan["status"] == "opened" and len(scan["boxes"]) == 2
    assert len(client.detect.calls) == 1


# ---------------------------------------------------------------------------
# An upload that fails part way
# ---------------------------------------------------------------------------


def test_failed_upload_answers_with_the_error(client, tmp_path, monkeypatch):
    real_open = open

    class FullDisk:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def write(self, data):
            raise OSError(28, "No space left on device")

    def failing_open(path, mode="r", *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        return FullDisk(handle) if "w" in mode else handle

    monkeypatch.setattr(web, "open", failing_open, raising=False)
    # Far more than one read, so most of the body is still unread when
    # the first write fails.
    result = client.upload("big.png", b"x" * (32 * 1024 * 1024), expect=500)
    assert "No space left on device" in result["error"]
    assert "big.png" in result["error"]
    assert client.call("GET", "/api/state")["scans"] == []
    assert list(client.server.app.temp_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Stopping while saving
# ---------------------------------------------------------------------------


def test_quit_waits_for_a_running_save(tmp_path):
    gate = threading.Event()
    entered = threading.Event()

    class SlowDetect(FakeDetect):
        def __call__(self, pixels, dpi):
            entered.set()
            gate.wait(10)
            return super().__call__(pixels, dpi)

    started = Client(tmp_path / "out", detect=SlowDetect())
    try:
        started.upload("a.png", scan_bytes(tmp_path, "a.png"))
        started.upload("b.png", scan_bytes(tmp_path, "b.png", seed=1))
        results = {}
        saver = threading.Thread(target=lambda: results.update(
            save=started.call("POST", "/api/save-all", {"force": True})))
        saver.start()
        assert entered.wait(10)
        quitter = threading.Thread(target=lambda: results.update(
            quit=started.call("POST", "/api/quit", {})))
        quitter.start()
        time.sleep(0.3)
        assert "quit" not in results
        gate.set()
        saver.join(10)
        quitter.join(10)
        assert results["quit"] == {"ok": True}
        # The scan being saved when Quit came is finished; the rest is not started.
        assert [s["name"] for s in results["save"]["saved"]] == ["a.png"]
        assert results["save"]["errors"] == ["b.png: not saved, because photosplit is stopping"]
        assert (tmp_path / "out" / "a_2.png").is_file()
        started.thread.join(10)
        assert not started.thread.is_alive()
    finally:
        gate.set()
        started.server.server_close()
        started.server.app.close()


def test_command_cleans_up_on_sigterm(tmp_path):
    import os
    import signal

    temp = tmp_path / "tmp"
    temp.mkdir()
    env = dict(os.environ, TMPDIR=str(temp))
    process = subprocess.Popen(
        [sys.executable, "-m", "photosplit.web.server", "-o", str(tmp_path / "out"),
         "--no-browser"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        first = process.stdout.readline()
        port = int(first.rsplit(":", 1)[1].strip().rstrip("/"))
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("PUT", "/api/scans?name=a.png", body=scan_bytes(tmp_path, "a.png"))
        assert conn.getresponse().status == 200
        conn.close()
        assert [p.name for p in temp.iterdir() if p.name.startswith("photosplit-web-")]
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=20) == 0
        assert "stopped" in process.stdout.read()
        assert [p.name for p in temp.iterdir() if p.name.startswith("photosplit-web-")] == []
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


# ---------------------------------------------------------------------------
# Review findings: ownership, names from fixes files, notes, small fixes
# ---------------------------------------------------------------------------


def _fixes(out: Path, name: str = "a") -> dict:
    return json.loads((out / "preview" / f"{name}.boxes.json").read_text())


def _put_fixes(out: Path, data: dict, name: str = "a") -> None:
    (out / "preview" / f"{name}.boxes.json").write_text(json.dumps(data))


def test_photo_replaced_by_hand_is_not_written_over_or_deleted(tmp_path):
    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "a.png")
    _save_session(out, [("a.png", data)])
    # A photo of the earlier save is replaced by hand. A later save with
    # fewer photos must not delete it.
    (out / "a_2.png").write_bytes(b"my own edit")
    answers, _ = _save_session(out, [("a.png", data)], edit=lambda boxes: boxes.pop())
    assert answers[0]["deleted"] == []
    assert (out / "a_2.png").read_bytes() == b"my own edit"
    assert [p["name"] for p in _fixes(out)["photos"]] == ["a_1.png"]

    # In the same session too: a photo written by this session and then
    # replaced by hand is not written over.
    started = Client(out)
    try:
        entry = started.upload("a.png", data)
        started.call("POST", f"/api/scans/{entry['id']}/open", {})
        one = boxes_json(two_boxes()[:1])
        started.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": one})
        (out / "a_1.png").write_bytes(b"edited by hand")
        result = started.call("POST", f"/api/scans/{entry['id']}/save", {"boxes": one},
                              expect=409)
        assert "a_1.png" in result["error"]
        assert (out / "a_1.png").read_bytes() == b"edited by hand"
    finally:
        started.close()


def test_photo_names_without_a_hash_are_not_owned(tmp_path):
    # Fixes files of the older format list plain names. Those files are not
    # proof that the photo is still the one that was saved.
    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "a.png")
    _save_session(out, [("a.png", data)])
    fixes = _fixes(out)
    fixes["photos"] = [p["name"] for p in fixes["photos"]]
    _put_fixes(out, fixes)
    before = (out / "a_1.png").read_bytes()
    started = Client(out)
    try:
        entry = started.upload("a.png", data)
        started.call("POST", f"/api/scans/{entry['id']}/open", {})
        result = started.call("POST", f"/api/scans/{entry['id']}/save",
                              {"boxes": boxes_json(two_boxes())}, expect=409)
        assert "a_1.png" in result["error"] and "nothing was saved" in result["error"]
        assert (out / "a_1.png").read_bytes() == before
    finally:
        started.close()


@pytest.mark.parametrize("change", [
    {"start": "../evil"},
    {"start": "/tmp/evil"},
    {"extension": ".exe"},
    {"photos": [{"name": "../victim.png", "sha256": "0" * 64, "size": 3}]},
    {"photos": ["other_1.png"]},
])
def test_fixes_file_with_names_the_program_does_not_write_is_not_used(tmp_path, change):
    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "a.png")
    _save_session(out, [("a.png", data)], edit=_tilt(3.0))
    fixes = _fixes(out)
    fixes.update(change)
    _put_fixes(out, fixes)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    started = Client(out)
    try:
        entry = started.upload("a.png", data)
        scan = started.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert scan["restored"] is False and "could not be used" in scan["notice"]
        assert scan["photo_names"] == "a_N.png"
        # The fixes data is ignored, so it proves no photo is this scan's.
        result = started.call("POST", f"/api/scans/{entry['id']}/save",
                              {"boxes": boxes_json(two_boxes())}, expect=409)
        assert "a_1.png" in result["error"]
    finally:
        started.close()
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_save_refuses_a_target_outside_its_folder(client, tmp_path):
    app = client.server.app
    assert app._refuse(client.out_dir / ".." / "x.png") is not None
    client.out_dir.mkdir()
    (client.out_dir / "link_1.png").symlink_to(tmp_path / "elsewhere.png")
    assert "not a file directly in" in app._refuse(client.out_dir / "link_1.png")
    assert app._refuse(client.out_dir / "x.png") is None


def test_save_refuses_when_another_server_saved_another_scan_there(client, tmp_path):
    out = client.out_dir
    entry = client.upload("x.png", scan_bytes(tmp_path, "x.png"))
    client.call("POST", f"/api/scans/{entry['id']}/open", {})
    # Another photosplit-web on the same folder saved other.png under the
    # preview name this scan was given.
    (out / "preview").mkdir(parents=True)
    other = {"version": 1, "scan": "other.png", "fingerprint": "f" * 64, "boxes": []}
    (out / "preview" / "x.boxes.json").write_text(json.dumps(other))
    (out / "preview" / "x.jpg").write_bytes(b"other preview")
    result = client.call("POST", f"/api/scans/{entry['id']}/save",
                         {"boxes": boxes_json(two_boxes())}, expect=409)
    assert "preview/x.boxes.json" in result["error"] and "other.png" in result["error"]
    assert (out / "preview" / "x.jpg").read_bytes() == b"other preview"
    assert json.loads((out / "preview" / "x.boxes.json").read_text()) == other
    assert not (out / "x_1.png").exists()


def test_restored_boxes_keep_their_notes(tmp_path):
    def detect(pixels, dpi):
        photos = two_boxes()
        photos[1].doubts = ["two photos may touch"]
        photos[1].warnings = ["wavy edge (left), the box follows its outermost points"]
        return DetectResult(photos=photos, doubts=["the scan is very dark"])

    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "d.png")
    first = Client(out, detect=detect)
    try:
        entry = first.upload("d.png", data)
        first.call("POST", f"/api/scans/{entry['id']}/open", {})
        first.call("POST", f"/api/scans/{entry['id']}/save",
                   {"boxes": boxes_json(two_boxes()), "force": True})
    finally:
        first.close()

    second = Client(out, detect=FakeDetect())
    try:
        entry = second.upload("d.png", data)
        result = second.call("POST", "/api/save-all", {"force": False})
        assert result["skipped_doubtful"] == ["d.png"] and result["saved"] == []
        scan = second.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert second.detect.calls == []
        assert scan["restored"] is True and scan["doubtful"] is True
        assert scan["scan_doubts"] == ["the scan is very dark"]
        assert scan["boxes"][1]["doubts"] == ["two photos may touch"]
        assert scan["boxes"][1]["warnings"] == [
            "wavy edge (left), the box follows its outermost points"]
        assert scan["edited"] is False
        # A changed box gets fresh checks, and the page learns of the change
        # when it opens the scan again.
        moved = boxes_json(two_boxes())
        moved[1]["center"] = [440.0, 800.0]
        second.call("POST", f"/api/scans/{entry['id']}/check", {"boxes": moved})
        scan = second.call("POST", f"/api/scans/{entry['id']}/open", {})
        assert scan["boxes"][1]["doubts"] == [] and scan["edited"] is True
    finally:
        second.close()


def test_rescan_as_another_image_type_deletes_the_old_photos(tmp_path):
    out = tmp_path / "out"
    _save_session(out, [("r.png", scan_bytes(tmp_path, "1/r.png", seed=1))])
    assert (out / "r_1.png").exists() and (out / "r_2.png").exists()
    # The same name, now holding JPEG data: the photos are saved as .jpg.
    jpeg = scan_bytes(tmp_path, "2/r.jpg", seed=2, fmt="JPEG")
    answers, _ = _save_session(out, [("r.png", jpeg)])
    assert answers[0]["written"][:2] == ["r_1.jpg", "r_2.jpg"]
    assert answers[0]["deleted"] == ["r_1.png", "r_2.png"]
    assert [p["name"] for p in _fixes(out, "r")["photos"]] == ["r_1.jpg", "r_2.jpg"]


def test_write_text_atomic_uses_its_own_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "a.boxes.json"
    # A file or folder with the old fixed temp name does not get in the way.
    (tmp_path / "a.boxes.json.tmp").mkdir()
    web._write_text_atomic(target, "one")
    assert target.read_text() == "one"

    def failing_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(web.os, "replace", failing_replace)
    with pytest.raises(OSError):
        web._write_text_atomic(target, "two")
    assert target.read_text() == "one"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.boxes.json", "a.boxes.json.tmp"]


@pytest.mark.parametrize("step", ["_write_jpeg", "_dpi_settings", "_fixes_on_disk"])
def test_failed_upload_after_the_copy_removes_the_copy(client, tmp_path, monkeypatch, step):
    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")

    owner = web if step == "_write_jpeg" else web.App
    monkeypatch.setattr(owner, step, fail)
    result = client.upload("v.png", scan_bytes(tmp_path, "v.png"), expect=500)
    assert "No space left on device" in result["error"]
    assert client.call("GET", "/api/state")["scans"] == []
    assert list(client.server.app.temp_dir.iterdir()) == []


def _origin_checker(port: int, headers: dict):
    """A Handler with only what _check_origin needs, for a server on port."""
    fake_server = type("FakeServer", (), {"port": port,
                                          "allowed_hosts": web.WebServer.allowed_hosts})()
    handler = object.__new__(web.Handler)
    handler.server = fake_server
    handler.headers = headers
    return handler


def test_port_80_accepts_host_and_origin_without_the_port():
    for host, origin in [("127.0.0.1", "http://127.0.0.1"), ("localhost", "http://localhost"),
                         ("127.0.0.1:80", "http://localhost:80")]:
        _origin_checker(80, {"Host": host, "Origin": origin})._check_origin()
    with pytest.raises(web.ApiError):
        _origin_checker(80, {"Host": "evil.example"})._check_origin()
    with pytest.raises(web.ApiError):
        _origin_checker(80, {"Host": "127.0.0.1", "Origin": "http://evil.example"})._check_origin()
    # On another port the port must be there.
    with pytest.raises(web.ApiError):
        _origin_checker(8080, {"Host": "127.0.0.1"})._check_origin()
    _origin_checker(8080, {"Host": "127.0.0.1:8080"})._check_origin()


def test_save_that_fails_part_way_still_records_its_photos(tmp_path, monkeypatch):
    # The second photo's write fails after a few bytes reach the disk. The
    # fixes file must still list both photo files, so the next session may
    # write over them instead of refusing them as someone else's files.
    out = tmp_path / "out"
    data = scan_bytes(tmp_path, "a.png")
    real_write = web.write_scan_outputs.__globals__["write_image"]

    def failing_write(path, pixels, like):
        if Path(path).name == "a_2.png":
            Path(path).write_bytes(b"half")
            raise OSError("disk full")
        real_write(path, pixels, like)

    monkeypatch.setitem(web.write_scan_outputs.__globals__, "write_image", failing_write)
    started = Client(out)
    try:
        entry = started.upload("a.png", data)
        started.call("POST", f"/api/scans/{entry['id']}/open", {})
        result = started.call("POST", f"/api/scans/{entry['id']}/save",
                              {"boxes": boxes_json(two_boxes())}, expect=500)
        assert "disk full" in result["error"]
    finally:
        started.close()
    fixes = _fixes(out)
    assert [p["name"] for p in fixes["photos"]] == ["a_1.png", "a_2.png"]
    assert len(fixes["boxes"]) == 2

    monkeypatch.setitem(web.write_scan_outputs.__globals__, "write_image", real_write)
    answers, _ = _save_session(out, [("a.png", data)])
    assert "a_2.png" in answers[0]["written"]
    assert (out / "a_2.png").read_bytes() != b"half"
