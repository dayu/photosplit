"""Write the boxes photosplit finds on the real scans to a draft file.

Run it as:  uv run python tools/real_corners_draft.py OUTPUT.json

tests/test_real_scans.py can compare the photos found on a real scan with
the corners of the prints, when a person has marked them. This tool only
gives that person a start: for every scan listed in
samples/real/sources.json it writes the four corners of every box the
program finds today, in pixels of the file.

The draft is NOT the truth. It is the program's own output. Look at each
scan (photosplit-web shows the boxes and lets you move them), correct every
corner by eye, and only then copy "corners", "corners_dpi" and
"corners_by" into the entry of that scan in sources.json. Order the
corners any way you like. See tests/real_truth.py for the format.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from photosplit import cli  # noqa: E402
from photosplit.detect import detect_photos  # noqa: E402
from photosplit.imagefile import read_image  # noqa: E402


def draft_entry(folder: Path, entry: dict) -> dict:
    scan = read_image(folder / entry["file"])
    dpi = scan.dpi if cli.recorded_dpi_is_usable(scan.pixels, scan.dpi) else None
    result = detect_photos(scan.pixels, dpi)
    return {
        "file": entry["file"],
        "prints_listed": entry.get("prints"),
        "photos_found": len(result.photos),
        "corners": [[[round(float(x), 1), round(float(y), 1)] for x, y in photo.corners()]
                    for photo in result.photos],
        "doubts_of_each_photo": [list(photo.doubts) for photo in result.photos],
        "corners_dpi": entry.get("recorded_dpi"),
        "corners_dpi_note": "recorded in the file; replace it with the real resolution"
                            + (": " + entry["dpi_note"] if entry.get("dpi_note") else "")
                            + (" (" + entry["kind"] + ")" if "probably" in entry.get("kind", "")
                               else ""),
        "corners_by": "NOT CHECKED: program output, not marked by a person",
    }


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    folder = ROOT / "samples" / "real"
    listed = json.loads((folder / "sources.json").read_text())["files"]
    draft = {
        "note": "DRAFT, not the truth. These are the boxes photosplit finds today. Check "
                "and correct every corner by eye before copying corners, corners_dpi and "
                "corners_by into samples/real/sources.json. x and y are pixels of the file, "
                "x to the right, y downward, the top-left pixel covers 0 to 1.",
        "files": [draft_entry(folder, entry) for entry in listed
                  if (folder / entry["file"]).is_file()],
    }
    Path(args[0]).write_text(json.dumps(draft, indent=1) + "\n")
    for entry in draft["files"]:
        print(f"{entry['file']}: {entry['photos_found']} photos found,"
              f" {entry['prints_listed']} prints listed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
