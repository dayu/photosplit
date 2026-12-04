"""Count how often each doubt fires on right and on wrong scans.

Run it as:
    uv run python tools/doubt_stats.py run [--full] [--set NAME] [--workers N] OUT.jsonl
    uv run python tools/doubt_stats.py summary [--full] [--set NAME] OUT.jsonl [OTHER.jsonl]

"run" makes the fake scans of tools/check_packed.py, runs the program on
each, judges the result (tests/judge.py) and writes one JSON line per scan:
the verdict, and for every photo its doubts, whether it is a wrong photo,
and which rule raised the doubts "a straight line crosses this photo" and
"this photo was separated ... may be parts of one photo".

"summary" prints, for each doubt and each rule, on how many right scans it
fires, on how many wrong scans it is on a wrong photo, and on how many
wrong scans it is the only doubt that flags a fault (without it the scan
would be silent). With a second file it prints both side by side.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import check_packed as cp  # noqa: E402
from judge import judge, real_doubts  # noqa: E402

from photosplit import detect as d  # noqa: E402

# Constant doubt texts -> short names. Texts with a size or side in them
# are matched by their start.
NAMES = {}
for _name in dir(d):
    if _name.startswith("DOUBT_") and isinstance(getattr(d, _name), str):
        NAMES[getattr(d, _name)] = _name[6:]
PREFIXES = [(getattr(d, n).split("{")[0], n[6:]) for n in dir(d)
            if n.startswith("DOUBT_") and "{" in getattr(d, n)]


def doubt_name(text: str) -> str:
    if text in NAMES:
        return NAMES[text]
    for prefix, name in PREFIXES:
        if text.startswith(prefix):
            return name
    return "OTHER:" + text[:40]


# Which rule raised a doubt, recorded by wrapping the functions.
_TAGS: dict[int, set[str]] = {}


def _tag(photo, tag: str) -> None:
    _TAGS.setdefault(id(photo), set()).add(tag)


_orig_seam_across = getattr(d, "_seam_across", None)
_orig_judge_cuts = getattr(d, "_judge_cuts", None)
_orig_join_one_sheet = getattr(d, "_join_one_sheet", None)


def _seam_across(pixels, box, dpi, others=None):
    found = _orig_seam_across(pixels, box, dpi, others)
    if found:
        _tag(box, "seam_across")
    return found


def _judge_cuts(pixels, first, second, dpi, size_dpi=None):
    before = {id(p): set(p.doubts) for p in first.photos + second.photos}
    _orig_judge_cuts(pixels, first, second, dpi, size_dpi)
    for photo in first.photos + second.photos:
        new = set(photo.doubts) - before.get(id(photo), set())
        if d.DOUBT_MAY_BE_ONE in new:
            _tag(photo, "cuts_may_be_one")
        if d.DOUBT_GAP_INSIDE in new:
            _tag(photo, "cuts_gap_inside")
    for photo in second.photos:
        if id(photo) not in before and d.DOUBT_GAP_INSIDE in photo.doubts:
            _tag(photo, "cuts_gap_inside")


def _join_one_sheet(pixels, result, dpi, nominal_dpi, split=None):
    before = {id(p): set(p.doubts) for p in result.photos}
    out = _orig_join_one_sheet(pixels, result, dpi, nominal_dpi, split)
    for photo in out.photos:
        if id(photo) in before:
            new = set(photo.doubts) - before[id(photo)]
            if d.DOUBT_MAY_BE_ONE in new:
                _tag(photo, "join_may_be_one")
        elif d.DOUBT_GAP_INSIDE in photo.doubts:
            _tag(photo, "join_gap_inside")
    return out


if _orig_seam_across is not None:
    d._seam_across = _seam_across
if _orig_judge_cuts is not None:
    d._judge_cuts = _judge_cuts
if _orig_join_one_sheet is not None:
    d._join_one_sheet = _join_one_sheet


def run_one(case: dict) -> dict:
    full = {**cp.DEFAULTS, **case}
    dpi = full["dpi"]
    pixels, truth = cp.make_case_scan(case)
    _TAGS.clear()
    started = time.time()
    result = d.detect_photos(pixels, dpi if full["known"] else None)
    seconds = time.time() - started
    verdict = judge(result.photos, result.doubts, [t.corners() for t in truth], pixels.shape,
                    cp.TOLERANCE_MM * dpi / cp.MM)
    wrong = set()
    for fault in verdict.faults:
        wrong.update(fault.photos)
    photos = []
    for index, photo in enumerate(result.photos):
        tags = sorted(_TAGS.get(id(photo), set()))
        photos.append({"doubts": [doubt_name(t) for t in real_doubts(photo)],
                       "wrong": index in wrong, "tags": tags})
    return {"key": cp.case_key(case), "kind": verdict.kind, "flagged": verdict.flagged,
            "doubtful": verdict.doubtful, "scan_doubts": [doubt_name(t) for t in result.doubts],
            "faults": [{"kind": f.kind, "photos": f.photos} for f in verdict.faults],
            "lost_mm": min(verdict.lost_px * cp.MM / dpi, 1e9),
            "extra_mm": min(verdict.extra_px * cp.MM / dpi, 1e9),
            "photos": photos, "seconds": seconds}


def all_cases(full: bool, wanted):
    sets = cp.chosen_sets(cp.fake_sets(full), wanted)
    cases = {}
    for _, rows in sets.values():
        for _, case in rows:
            cases.setdefault(cp.case_key(case), case)
    return sets, cases


def run(args) -> int:
    _, cases = all_cases(args.full, args.set)
    order = sorted(cases, key=lambda k: -{**cp.DEFAULTS, **cases[k]}["dpi"])
    print(f"{len(order)} scans, {args.workers} workers", flush=True)
    started = time.time()
    with Pool(args.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool, \
            open(args.out, "w") as out:
        for record in pool.imap_unordered(run_one, [cases[k] for k in order], chunksize=1):
            out.write(json.dumps(record) + "\n")
    print(f"done in {time.time() - started:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------------------


def load(path: str) -> dict:
    records = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            records[r["key"]] = r
    return records


def labels(r: dict) -> set[str]:
    """Doubt names and rule tags on all photos of a scan."""
    out = set()
    for p in r["photos"]:
        out.update(p["doubts"])
        out.update("@" + t for t in p["tags"])
    return out


def wrong_labels(r: dict) -> set[str]:
    out = set()
    for p in r["photos"]:
        if p["wrong"]:
            out.update(p["doubts"])
            out.update("@" + t for t in p["tags"])
    return out


def sole_labels(r: dict) -> set[str]:
    """Labels that alone flag some fault of a wrong scan that is flagged."""
    out = set()
    if r["kind"] == "right" or not r["flagged"] or r["scan_doubts"]:
        return out
    for fault in r["faults"]:
        names = set()
        for i in fault["photos"]:
            names.update(r["photos"][i]["doubts"])
        if len(names) == 1:
            name = next(iter(names))
            out.add(name)
            for i in fault["photos"]:
                if name in r["photos"][i]["doubts"]:
                    out.update("@" + t for t in r["photos"][i]["tags"])
    return out


def counts(records: dict, keys) -> dict:
    stats: dict[str, list[int]] = {}
    totals = [0, 0, 0, 0]  # right, right doubtful, wrong, silent
    for k in keys:
        r = records.get(k)
        if r is None:
            continue
        if r["kind"] == "right":
            totals[0] += 1
            totals[1] += r["doubtful"]
            for name in labels(r):
                stats.setdefault(name, [0, 0, 0])[0] += 1
        else:
            totals[2] += 1
            totals[3] += not r["flagged"]
            for name in wrong_labels(r):
                stats.setdefault(name, [0, 0, 0])[1] += 1
            for name in sole_labels(r):
                stats.setdefault(name, [0, 0, 0])[2] += 1
    return {"totals": totals, "stats": stats}


def summary(args) -> int:
    sets, _ = all_cases(args.full, args.set)
    files = [load(p) for p in args.files]
    light = {}
    for title, rows in sets.values():
        for _, case in rows:
            key = cp.case_key(case)
            if {**cp.DEFAULTS, **case}["lid"] != "dark":
                light[key] = True
    groups = [("light and gray lid, every scan once", list(light))]
    if args.by_set:
        for title, rows in sets.values():
            groups.append((title, list(dict.fromkeys(cp.case_key(c) for _, c in rows))))
    if args.by_row:
        for title, rows in sets.values():
            grouped: dict[str, list[str]] = {}
            for label, case in rows:
                grouped.setdefault(label, []).append(cp.case_key(case))
            for label, keys in grouped.items():
                groups.append((f"{title} / {label}", keys))
    for title, keys in groups:
        results = [counts(f, keys) for f in files]
        print(f"\n{title} ({len(keys)} scans)")
        print("  totals right/right-with-doubt/wrong/silent: "
              + "  >  ".join("/".join(str(x) for x in c["totals"]) for c in results))
        if args.totals_only:
            continue
        names = sorted(set().union(*(c["stats"] for c in results)))
        print(f"  {'doubt or @rule':40s} {'on right':>14s} {'on wrong':>14s} {'sole flag':>14s}")
        for name in names:
            cols = []
            for j in range(3):
                vals = [str(c["stats"].get(name, [0, 0, 0])[j]) for c in results]
                cols.append(" > ".join(vals))
            print(f"  {name[:40]:40s} {cols[0]:>14s} {cols[1]:>14s} {cols[2]:>14s}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--full", action="store_true")
    r.add_argument("--set", action="append")
    r.add_argument("--workers", type=int, default=16)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    s.add_argument("--full", action="store_true")
    s.add_argument("--set", action="append")
    s.add_argument("--by-set", action="store_true")
    s.add_argument("--by-row", action="store_true")
    s.add_argument("--totals-only", action="store_true")
    args = parser.parse_args(argv)
    return run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    raise SystemExit(main())
