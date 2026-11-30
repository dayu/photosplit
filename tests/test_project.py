"""Tests for the project files around the program: .gitignore and the tools."""

from __future__ import annotations

import importlib.util
import io
import itertools
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import ImageCms

from photosplit.imagefile import SUPPORTED_EXTENSIONS

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# .gitignore keeps samples/, out/ and image files out of version history
# ---------------------------------------------------------------------------


def ignored_by_git(tmp_path: Path, names: list[str]) -> set[str]:
    """The names that the project's .gitignore makes git ignore.

    Asked from git itself, in a fresh repository that holds only a copy of
    the project's .gitignore.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True, capture_output=True)
    shutil.copy(ROOT / ".gitignore", repo / ".gitignore")
    done = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=repo,
                          input="\n".join(names) + "\n", capture_output=True, text=True)
    assert done.returncode in (0, 1), done.stderr
    return set(done.stdout.split("\n")) - {""}


def case_spellings(extension: str) -> list[str]:
    """Every upper and lower case spelling of an extension such as ".jpg"."""
    letters = extension[1:]
    return ["." + "".join(combo)
            for combo in itertools.product(*((c.lower(), c.upper()) for c in letters))]


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_gitignore_covers_images_in_any_case_and_the_data_folders(tmp_path):
    images = []
    for extension in sorted(SUPPORTED_EXTENSIONS):
        for spelling in case_spellings(extension):
            images.append("scan" + spelling)
            images.append("some folder/IMG_0001" + spelling)
    assert "scan.JPG" in images and "scan.Tiff" in images and "scan.jpg" in images
    folders = ["samples/truth.json", "samples/photos/x.bin", "out/a_1.dat",
               "out/preview/a.dat"]
    kept = ["DESIGN.md", "pyproject.toml", "src/photosplit/cli.py", "tests/synth.py",
            "tools/make_samples.py", "notes.jpg.txt", "jpg", "tiffany.py"]

    ignored = ignored_by_git(tmp_path, images + folders + kept)
    assert sorted(set(images) - ignored) == []
    assert sorted(set(folders) - ignored) == []
    assert sorted(set(kept) & ignored) == []


# ---------------------------------------------------------------------------
# tools/make_samples.py
# ---------------------------------------------------------------------------


def load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def test_sample_color_profile_has_the_same_bytes_on_every_run():
    """Pillow stamps the time of creation into a new profile. The samples
    must not change from one run of the tool to the next because of that."""
    tool = load_tool("make_samples")
    first = tool.srgb_profile()
    time.sleep(1.1)  # the stamp counts whole seconds
    fresh = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    second = tool.srgb_profile()
    assert first == second
    assert first[24:36] == struct.pack(">6H", *tool.PROFILE_DATE)
    # Only the date differs from what Pillow makes, and it is still a profile.
    assert first[:24] == fresh[:24] and first[36:] == fresh[36:]
    assert len(first) == len(fresh)
    profile = ImageCms.ImageCmsProfile(io.BytesIO(first))
    assert "sRGB" in ImageCms.getProfileDescription(profile)
