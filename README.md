# photosplit

photosplit takes a flatbed scan with several printed photos on it, finds each
photo, straightens it, and saves it as its own file.

It only crops and straightens. It does not change colors, brightness or
sharpness, and it never changes the original scan. It runs offline on a
normal computer and needs no graphics card.

## Install

You need Python 3.12 or newer.

The simplest way uses [uv](https://docs.astral.sh/uv/), a Python package
manager. It installs photosplit as a command with its own private copy of
its libraries, so it does not clash with other Python programs:

```
uv tool install /path/to/photosplit
```

Replace `/path/to/photosplit` with the folder that holds this README. To
update later, run `uv tool install --reinstall /path/to/photosplit`. To
remove it, run `uv tool uninstall photosplit`.

With pip instead, inside a virtual environment:

```
python3 -m venv ~/.venvs/photosplit
~/.venvs/photosplit/bin/pip install /path/to/photosplit
~/.venvs/photosplit/bin/photosplit --help
```

To give the program to someone without this folder, build a wheel (a single
install file) and send them that:

```
uv build                      # writes dist/photosplit-0.1.0-py3-none-any.whl
uv tool install photosplit-0.1.0-py3-none-any.whl
```

The libraries it installs are NumPy, OpenCV (the headless build, with no
window support), Pillow and tifffile. They have ready-made builds for Linux,
macOS and Windows, so nothing gets compiled during install.

Check that it works:

```
photosplit --version
```

## Use

```
photosplit scan01.jpg               # one scan, results go to ./out/
photosplit scans/ -o results/       # every scan in a folder
photosplit scans/ --dpi 300         # set the resolution yourself
```

| Argument | Meaning |
| --- | --- |
| `INPUT` | One scan file, or a folder of scans. Subfolders are not searched. |
| `-o DIR` | Output folder. Default: a folder named `out/` next to the scans. |
| `--dpi N` | Scan resolution in dots per inch. Use it when the file records none, or records a value that cannot be right. |
| `--debug` | When the program fails on a scan, print the full Python error. |
| `--version` | Print the version and stop. |

Accepted files are JPEG (`.jpg`, `.jpeg`), PNG (`.png`) and TIFF (`.tif`,
`.tiff`). Other files in the folder are skipped.

### How to scan

- Close the lid. A white or light gray lid is what the program is tuned for.
  A dark background also works.
- Leave a gap of about 3 mm or more between photos, and between each photo
  and the edge of the glass when possible. On a white or light gray lid,
  the program also looks for narrow gaps and visible seams between prints.
- A small tilt is fine. Under 20 degrees is normal.

### What you get

For a scan named `scan01.jpg`:

```
out/
  scan01_1.jpg        first photo
  scan01_2.jpg        second photo
  preview/
    scan01.jpg        small copy of the scan with a box around each photo
```

Photos are numbered top to bottom, then left to right. Each one is saved in
the same format as the scan and keeps its resolution and color profile. A
16-bit TIFF gives 16-bit TIFF photos. JPEG photos are saved at quality 95.
Running again overwrites files with the same names.

Each photo is straightened. The program measures how far the photo is tilted
on the glass (up to 45 degrees either way) and turns it back by that angle,
so the saved photo has level sides. The crop follows the paper edge,
including a white border when its edge is visible. A tilt over 20 degrees
is still corrected, but gets a warning.

The program does not know which way up a picture is, only where the paper
edges are. A photo placed on its side or upside down comes out level but
still on its side or upside down. Rotate it in any photo viewer.

Look at the preview first. A green box is a normal result. A red box is a
doubtful one.

### Reading the report

The program prints one line per scan:

```
mitosis_6scan.jpg: 2 photos; 1: 6.01 x 3.99 in, tilt +1.5 deg; 2: 5.95 x 4.00 in, tilt +2.3 deg
```

A line can carry two kinds of notes.

A `[warning: ...]` is a note on one photo. The result is most likely fine.
For example, the size is not close to 4x6 or 5x7, or the tilt was over 20
degrees. One warning says the sides are not in the ratio of a 4x6 or 5x7
print, which can mean a few millimeters were cut off; check that photo.

`DOUBTFUL` means the result may be wrong, for example two photos that touch
were found as one, or a photo runs off the edge of the glass. The program
still saves its best guess. A crop whose long side is at least twice its
short side is also saved whole and marked `DOUBTFUL`. Check the preview
and rescan if needed.

### Exit codes

Useful when you run photosplit from a script:

| Code | Meaning |
| --- | --- |
| 0 | Every scan was processed and none was doubtful. |
| 1 | At least one scan was doubtful. |
| 2 | Wrong arguments, or a file could not be read. |

## Check and fix the boxes on a page

`photosplit-web` opens a page in your browser where you can see the boxes
before anything is saved, fix the ones that are wrong, and then save.

```
photosplit-web                      # photos go to ./photosplit-out/
photosplit-web -o results/ --dpi 300
```

| Argument | Meaning |
| --- | --- |
| `-o DIR` | Output folder. Default: `photosplit-out/` in the current folder. It is made when you first save. |
| `--dpi N` | Resolution for scans whose file records none, or records a value that cannot be right. You can also type it on the page for each scan. |
| `--port N` | Port for the page. Default: any free port. The address is printed when the program starts. |
| `--no-browser` | Do not open the browser. Open the printed address yourself. |

The program runs a small web server on your own computer. Only this
computer can reach it (it listens on 127.0.0.1), and it refuses requests
that come from other web sites. Nothing is sent over the internet.

Drag scans onto the page, or use the Choose files button. The page keeps a
copy of each scan in a temporary folder and never changes the originals.
The temporary folder is deleted when the program stops.

Click a scan to see its boxes. Finding the photos takes a second or two
per scan. A green box is a normal result and a red box is a doubtful one,
as in the preview. On the page you can:

- drag a box to move it, or drag its sides and corners to resize it;
- change the tilt with the round handle above the box, or type the exact angle;
- move the selected box by one pixel with the arrow keys, and change its
  tilt by 0.1 degrees with Alt+Left and Alt+Right;
- delete a box (Delete key) or draw a new one;
- turn a photo by 90 or 180 degrees, so a photo that lies on its side
  comes out upright.

While you work, the page shows each photo's size in inches and the 4x6 and
5x7 checks, and a small picture of the straightened photo.

Nothing is written until you click Save. Save writes the same files as the
`photosplit` command: the photos at the top of the output folder and the
preview in `preview/`. It also writes your boxes and their warnings to
`preview/<scan>.boxes.json`, together with a fingerprint of the scan file
and the name and fingerprint of each photo file it wrote. Photo files that
an earlier save of that scan wrote and this save does not write again are
deleted, for example the higher numbers when you save fewer photos than
before. The page lists the files it wrote and deleted.

Save only writes over or deletes photo files that the page saved earlier
for the same scan and that nobody changed since. If the output folder
already holds another file with the name of a photo, for example
`page_1.jpg` next to the scan `page.jpg`, or you edited a saved photo,
nothing is saved and the page names that file. Move the file away or
start `photosplit-web` with another output folder. Save also never writes
over a file that is one of the scans on the page.

Save all saves every scan you have not opened. It uses the boxes saved
earlier in a `.boxes.json` file when there is one for that scan, and
otherwise the boxes the program found. Doubtful scans are skipped and
listed; click Save all again to save those too.

When you drop the same scan again later (same file name, same content),
the page uses the boxes from its `.boxes.json` file instead of finding the
photos again, and saves to the same file names as before. A scan with
another name never takes the file names of a saved scan. If a file with the
same name has different content, the old boxes are not used, the page says
so, and Save replaces the old photos and boxes of that name.

The `photosplit` command does not read `.boxes.json` files. Running it on
the same scans overwrites the photos you saved from the page with its own
results.

Quit stops the program, as does Ctrl+C or closing the terminal. A save that
is running is finished first; Save all stops after the scan it is saving.
The page warns you first if you have fixes that are not saved.

## Limits

- With tightly packed prints, check the preview. A faint seam can leave two
  prints in one box, and a white paper border can blend into the lid. A pair
  touching edge to edge can look like one print even in a green box.
  Overlapping photos may need manual boxes.
- When three landscape prints touch beside two portrait prints on a light lid,
  photosplit can use their recurring arrangement to recover a merged crop. It
  measures color changes along each proposed edge at two scales and checks
  the print proportions and the exposed lid below the shorter stack. Recovered
  crops appear in red for review. The arrangement can be rotated or mirrored.
  [Algorithm research and measurements](PACKED_LAYOUT_RESEARCH.md)
- Two prints with a very thin gap between them (about 1 mm or less), whose
  outline together is the size of one print, often come out red when both
  are right. The scan does not show whether they are one photo or two.
- Weak cases on a white lid: white borders thinner than about 3 mm, and
  pale skies on prints that run off the glass. Part of the border or the
  sky can be cut off without a red box.
- Photos are not turned upright. A sideways photo stays sideways.
- Only the first page of a multi-page TIFF is read.
- Testing covers simulated scans, six public scans, and two tightly packed
  white-lid scans. `DESIGN.md` describes the detection rules, measured
  accuracy, and known failure cases.

## Development

```
cd /path/to/photosplit
uv sync                  # makes .venv/ with the program and the test tools
uv run photosplit --help
uv run pytest            # all tests, one worker per CPU core
uv run pytest -n 0       # one at a time, for a debugger
```

Some tests use the sample scans in `samples/`, which are not stored in git.
Those tests are skipped when the folder is missing. To make the simulated
samples (this downloads photos from picsum.photos and Wikimedia Commons):

```
uv run python tools/make_samples.py
uv run photosplit samples/ -o out/
uv run python tools/check_samples.py --out out
```

`tools/random_clean.py` runs the program on random generated scans and
counts photos it got wrong. `tools/check_packed.py` builds fake scans of
prints that lie close together and checks every box against the truth
(`fake`, about 3,800 scans; `fake --full`, about 28,000), and checks
changed copies of the real packed scans (`real`). `tools/check_gap_grid.py`
runs the program and the gap-grid prototype in `tools/gap_grid_prototype.py`
on the same fake and real scans with the same pass rule.

The source is in `src/photosplit/`:

| File | What it does |
| --- | --- |
| `cli.py` | Reads the arguments, runs each scan, prints the report. |
| `detect.py` | Finds the photos in a scan. |
| `crop.py` | Cuts out and straightens one photo. |
| `imagefile.py` | Reads and writes JPEG, PNG and TIFF, with resolution and color profile. |
| `preview.py` | Draws the preview image. |
| `model.py` | The data types passed between the files above. |
| `save.py` | Writes the photo files and the preview of one scan, for the command and the page. |
| `web/server.py` | The `photosplit-web` server: takes scans from the page, checks boxes, saves. |
| `web/static/` | The page itself: HTML, JavaScript and CSS, with no build step. |
