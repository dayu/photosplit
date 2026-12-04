"""Build the sample scans in /data/scan/samples/.

Run it as:  uv run python tools/make_samples.py

Step 1 downloads real photographs into samples/photos/. A file that is
already there is not downloaded again, and a failed download is skipped.
Each set of downloads has its own folder:

    samples/photos/              the first 20 color photos (picsum.photos)
    samples/photos/color2/       more color photos (picsum.photos)
    samples/photos/hard/         color photos that are hard for edge finding:
                                 bright sky, snow, white walls, beach, night
                                 (Wikimedia Commons)
    samples/photos/bw_picsum/    black-and-white photos (picsum.photos)
    samples/photos/bw_historic/  historic black-and-white photographs
                                 (Wikimedia Commons, public domain)

samples/photos/sources.json records the source URL and the license of every
downloaded file.

Step 2 pastes the photographs on fake scanner backgrounds (using
tests/synth.py) and writes the scans plus samples/truth.json, which records
where every photo really is and what the program should report.

Downloaded files are untrusted: they are only ever opened as images with
Pillow.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from synth import (  # noqa: E402
    PhotoSpec,
    add_dust_specks,
    add_paper_scrap,
    make_scan,
    output_order,
)

SAMPLES = ROOT / "samples"
PHOTOS = SAMPLES / "photos"
SOURCES_FILE = PHOTOS / "sources.json"
CM = 1.0 / 2.54  # inches in one centimeter
GLASS = (8.5, 11.7)  # inches, a letter or A4 size flatbed
MIN_GAP_MM = 3.0
FIRST_SCANS = 14  # scans 1 to 14 are the first set and must never change
USER_AGENT = "Mozilla/5.0 (compatible; sample-downloader/1.0)"
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024

PHOTO_NAMES = [
    "harbor", "meadow", "street", "forest", "bridge", "market", "garden",
    "window", "river", "coast", "village", "orchard", "station", "canyon",
    "lantern", "bicycle", "kitchen", "mountain", "rooftop", "picnic",
]

# Used only when the first source gives nothing for a name.
WIKIMEDIA_FILES = [
    "Fronalpstock_big.jpg", "Hopetoun_falls.jpg", "Bachalpsee_reflection.jpg",
    "Sunflower_from_Silesia2.jpg", "Cat03.jpg",
    "Golden_Gate_Bridge_as_seen_from_Battery_East.jpg",
    "Tour_Eiffel_Wikimedia_Commons.jpg", "The_Earth_seen_from_Apollo_17.jpg",
]


# ---------------------------------------------------------------------------
# Step 1: download photographs
# ---------------------------------------------------------------------------


def source_urls(index: int, name: str) -> list[tuple[str, str]]:
    """Return (source name, url) pairs to try for one photo, in order."""
    wiki = WIKIMEDIA_FILES[index % len(WIKIMEDIA_FILES)]
    return [
        ("picsum.photos", f"https://picsum.photos/seed/{name}/1800/1200"),
        ("commons.wikimedia.org",
         f"https://commons.wikimedia.org/wiki/Special:FilePath/{wiki}?width=1800"),
    ]


def fetch_image(url: str) -> tuple[bytes, str]:
    """Download one URL (redirects are followed).

    Returns (JPEG bytes, the URL the data really came from). Raises an
    exception when the download fails or the data is not an image.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=40) as response:
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
        final_url = response.geturl()
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError("file is too large")
    with Image.open(io.BytesIO(data)) as probe:
        probe.verify()
    with Image.open(io.BytesIO(data)) as img:
        if img.format == "JPEG" and img.mode == "RGB":
            return data, final_url
        out = io.BytesIO()
        img.convert("RGB").save(out, "JPEG", quality=95)
        return out.getvalue(), final_url


def fetch_image_bytes(url: str) -> bytes:
    """Download one URL (redirects are followed) and return JPEG bytes."""
    return fetch_image(url)[0]


def download_photos() -> dict:
    """Fill samples/photos/. Returns a summary for the report and truth.json."""
    PHOTOS.mkdir(parents=True, exist_ok=True)
    summary = {"already_there": 0, "downloaded": {}, "failed": []}
    for index, name in enumerate(PHOTO_NAMES):
        target = PHOTOS / f"{name}.jpg"
        if target.exists():
            summary["already_there"] += 1
            continue
        for source, url in source_urls(index, name):
            try:
                data = fetch_image_bytes(url)
            except (urllib.error.URLError, OSError, ValueError, SyntaxError) as error:
                print(f"  could not get {name} from {source}: {error}")
                continue
            partial = target.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(target)
            summary["downloaded"][source] = summary["downloaded"].get(source, 0) + 1
            print(f"  downloaded {target.name} from {source}")
            break
        else:
            summary["failed"].append(name)
    return summary


# ---------------------------------------------------------------------------
# Step 1b: more photographs, each set in its own folder
# ---------------------------------------------------------------------------

PICSUM_LICENSE = "Unsplash License (picsum.photos serves photos from Unsplash)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
COMMONS_WIDTH = 1800
COMMONS_PAUSE_SECONDS = 2.5  # be gentle, the server limits fast clients
# Licenses that allow free reuse. A file with another license is skipped.
FREE_LICENSE_STARTS = ("public domain", "pd", "cc0", "cc by", "no restrictions")

# More color photos from picsum.photos, by seed name. The name only picks a
# photo. It does not describe what the photo shows.
PICSUM_COLOR_NAMES = [
    "airport", "alley", "bakery", "balcony", "barn", "campfire", "castle",
    "desert", "ferry", "fountain", "glacier", "hillside", "island", "jetty",
    "library", "lighthouse", "museum", "pier", "plaza", "quarry", "railway",
    "valley", "vineyard", "waterfall",
]

# Black-and-white photos from picsum.photos (its grayscale option).
PICSUM_BW_NAMES = [
    "attic", "boatyard", "chapel", "courtyard", "fencepost", "millpond",
    "staircase", "towpath",
]

# Color photos that are hard for edge finding, from Wikimedia Commons:
# (file name here, file title on Commons, why it is hard).
COMMONS_HARD = [
    ("overexposed_sky_train", "5593 with overexposed sky.jpg", "white sky to the top edge"),
    ("hedge_white_sky", "A Dense Green Hedge.jpg", "blown-out sky to the top edge"),
    ("coaster_hazy_sky", "Coaster lift hill with purple supports, hazy overexposed sky, "
                         "Chang, July 2002 - ThrillZing.jpg", "white sky on three edges"),
    ("nile_sunset_pale_sky", "Sunset Over the Nile – Murchison Falls National Park, Uganda.jpg",
     "pale sky to the top edge, dark bottom edge"),
    ("skier_slope", "Skier and snowboarder come down Aiguille slope, Saint-Sorlin-d'Arves, "
                    "2023.jpg", "snow on every edge"),
    ("skiers_snow", "Skiers ready to start skiing, Coins slope, Les Contamines-Montjoie, "
                    "2025.jpg", "snow to the bottom edge"),
    ("snowy_village", "Reckerode mit Blick auf die Wälsebachtalbrücke.jpg",
     "overcast white sky to the top edge"),
    ("greek_white_house", "A Greek house and walls rendered and white washed.jpg",
     "white walls to the left and bottom edges"),
    ("modern_facade", "Modern facade under blue sky (Unsplash).jpg",
     "pale sky and a white wall on every edge"),
    ("snow_summit", "Snow-covered summit (Unsplash).jpg", "pale sky and snow"),
    ("beach_sand_sculpture", "DFC 5490 Giant sand sculpture on Pattaya Beach spelling out "
                             "PATTAYA city with a lighthouse skyline and boats on the Gulf of "
                             "Thailand in the background.jpg", "beach, white sky to the top edge"),
    ("beach_cloudy", "Sandy beach Praia da Baia with a cloudy sky in the background, Espinho, "
                     "Aveiro, Portugal, January 2024 (53522977158).jpg",
     "beach, bright sun in the sky, dark bottom edge"),
    ("night_lights_java", "Lights of Java.jpg", "nearly black on every edge"),
    ("night_rome", "Street lights in Rome and Vatican at night.jpg", "black sky to the top edge"),
    ("night_christmas_lights", "Dyker Lights (62317).jpg", "dark bottom edge"),
    ("sunset_thailand", "DZ6 3574 Sunset over the Gulf of Thailand - golden light dancing on "
                        "the water as islands silhouette the horizon in Klaeng Kachet Rayong.jpg",
     "black right and bottom edges"),
    ("sunset_tree_silhouettes", "The image captures a serene and dramatic sunset scene, "
                                "showcasing a silhouetted landscape dominated by tall trees "
                                "against a vibrant sky. - Flickr - torstenbehrens.jpg",
     "black bottom edge"),
    ("dark_snowy_ridge", "Snowy ridge under gray clouds (Unsplash).jpg",
     "pure black lower half"),
    ("sunset_udaipur", "Sunset View of Udaipur.jpg", "dark bottom edge"),
]

# Historic black-and-white photographs from Wikimedia Commons, all in the
# public domain: work for the United States government in the 1930s and
# 1940s, and Lewis Hine's photographs from before 1925.
COMMONS_BW = [
    ("lange_child_shack_town", "Child in Shack Town by Dorothea Lange, 1936, 8b38490a.jpg"),
    ("lange_migrant_mother", "Lange-MigrantMother02.jpg"),
    ("lange_clouds_utah", "Dorothea Lange, Clouds, Utah, c. 1938.jpg"),
    ("lange_dust_storm", "Dorothea Lange, Dust storm near Mills, New Mexico, 1935.jpg"),
    ("lange_country_store", "Dorothea Lange, Country store on dirt road, Gordonton, "
                            "North Carolina, 1939.jpg"),
    ("lange_dust_bowl_home", "Abandoned Dust Bowl Home - Dorothea Lange.jpg"),
    ("lange_farmers_oregon", "Dorothea Lange, Farmers who have bought machinery cooperatively, "
                             "West Carlton, Yamhill County, Oregon, 1939.jpg"),
    ("lange_grocery_store", "Grocery-store-widtsoe-utah-.jpg"),
    ("hine_power_house_mechanic", "Lewis Hine Power house mechanic working on steam pump.jpg"),
    ("hine_cotton_mill_spinners", "Lewis Hine - Spinners in a cotton mill, 1911.jpg"),
    ("adams_tetons_snake_river", "Adams The Tetons and the Snake River.jpg"),
    ("adams_aa_e23", "Ansel Adams - National Archives 79-AA-E23.jpg"),
    ("adams_aab_02", "Ansel Adams - National Archives 79-AAB-02.jpg"),
    ("adams_aa_f11", "Ansel Adams - National Archives 79-AA-F11.jpg"),
    ("adams_aa_m18", "Ansel Adams - National Archives 79-AA-M18.jpg"),
    ("adams_aa_h14", "Ansel Adams - National Archives 79-AA-H14.jpg"),
    ("adams_aa_w08", "Ansel Adams - National Archives 79-AA-W08.jpg"),
    ("adams_aab_04", "Ansel Adams - National Archives 79-AAB-04.jpg"),
    ("lee_bandstand_houma", "Houma Louisiana Bandstand 1938 by Russell Lee.jpg"),
    ("lee_paulina_driveway", "Paulina Driveway 1938 Russell Lee.jpg"),
    ("lee_crab_boil", "Raceland, Louisiana crab boil 1938 by Russell Lee.jpg"),
    ("evans_johnstown_housing", "Walker Evans, Johnstown housing, Pennsylvania, 1935.jpg"),
    ("evans_new_orleans_corner", "Walker Evans New Orleans street corner.jpg"),
    ("evans_shoeshine_stand", "Walker Evans shoeshine stand.jpg"),
    ("evans_general_store", "General store interior Alabama Walker Evans.jpg"),
]

# Photos of kinds the other sets lack, from Wikimedia Commons:
# (file name here, file title on Commons, why it is a useful test).
# The file name starts with the kind of photo.
COMMONS_VARIED = [
    # Scans of 1950s snapshots, nearly square, each with a thin dark edge.
    ("oldprint_bilsemester_07", "Bilsemester 1952-07-20 image07.jpg",
     "1950s snapshot scan, nearly square, thin dark border inside the image"),
    ("oldprint_bilsemester_06", "Bilsemester 1952-07-20 image06.jpg",
     "1950s snapshot scan, nearly square, thin dark edge"),
    ("oldprint_valdemarsvik", "Valdemarsvik 1952-06-22 image01.jpg",
     "1950s snapshot scan, nearly square, thin dark edge, bright sky to the top edge"),
    ("oldprint_malmo", "Malmö 1954-10-16 image03.jpg",
     "1950s snapshot scan, nearly square, thin dark edge, pale sky to the top edge"),
    ("oldprint_lilla_vasterbron", "Lilla Västerbron 1954-10-31 image01.jpg",
     "1950s snapshot scan, nearly square, thin dark edge, strong converging lines"),
    ("oldprint_saffle", "Säffle 1954-07-24vs2.jpg",
     "1950s snapshot scan, nearly square, thin dark edge, pale sky and light edges"),
    ("oldprint_bilsemester_09", "Bilsemester 1952-07-22 image09.jpg",
     "1950s snapshot scan, nearly square, thin dark edge"),
    # High-key portraits: white or light background up to the edges.
    ("highkey_aminah", "Aminah Cendrakasih, c. 1959, by Tati Photo Studio.jpg",
     "portrait on a light studio background, hard on a white lid"),
    ("highkey_indriati", "Indriati Iskak in a promotional still (c. 1960), "
                         "by Tati Photo Studio.jpg",
     "portrait on a light studio background, hard on a white lid"),
    ("highkey_pratt", "Studio portrait of Charles Daniel Pratt.jpg",
     "portrait on a pale background, hard on a white lid"),
    ("highkey_hepburn", "Katharine Hepburn publicity photograph.jpg",
     "high-key publicity portrait, light background"),
    ("highkey_white_portrait", "Hayat Amin - white background formal portrait.jpg",
     "portrait on a pure white background, white on every edge"),
    ("highkey_cat_studio", "Abyssinian - studio (cropped).jpg",
     "cat on a white studio background; small original (about 700 pixels)"),
    # Fog: low contrast everywhere.
    ("fog_landscape", "Fog landscape scenic.jpg", "fog, low contrast on every edge"),
    ("fog_altaussee", "Receding Fog over Lake Altaussee.jpg", "fog over a lake, pale edges"),
    ("fog_huon_sailboat", "Sailboat on the Huon River in the fog (landscape).jpg",
     "fog, nearly uniform gray"),
    ("fog_lysekil_bw", "Forested hills in Lysekil in fog - B&W.jpg",
     "black-and-white fog, wide format"),
    # Panoramas: very wide prints.
    ("pano_bjornlunda", "Swedish landscape near Björnlunda (by Pudelek) 01.jpg",
     "panorama, about 3 to 1"),
    ("pano_wilder_kaiser", "Going am Wilden Kaiser Panorama 2011-01-29.jpg",
     "panorama, about 4 to 1, snow and sky"),
    ("pano_tasman_lake", "Tasman Lake panorama (03-05-06-07).jpg",
     "panorama, about 3 to 1"),
    # Fine texture: busy detail everywhere, no smooth areas.
    ("texture_gray_gravel", "Gray Gravel Rock Texture by Photos Public Domain.jpg",
     "fine gray texture on every edge"),
    ("texture_bluemetal", "Bluemetal coarse granite gravel texture.jpg",
     "coarse gravel texture on every edge"),
    ("texture_gravel", "Gravel (50547033987).jpg", "gravel texture on every edge"),
    # Strong straight lines parallel to the edges.
    ("lines_brick_facade", "Brick facade with slit windows, Quebec City.jpg",
     "brick rows and window slits parallel to the edges"),
    ("lines_white_church", "White church facade with arched windows on Margarita Island, "
                           "Venezuela.jpg",
     "white facade with straight lines parallel to the edges"),
    ("lines_window_books", "Window sill books, 3 Little Britain, City of London, "
                           "England 01.jpg",
     "window frame and book spines parallel to the edges"),
    # Old sepia prints, some with a mount or a crease.
    ("sepia_avery_family", "Fort Spokane Boarding School era. Avery family. Four women and "
                           "two children Mrs. Avery is seated. Taken c. 1905. "
                           "(0df5ba2e-f99f-4597-a6fa-ac3010d987dc).jpg",
     "old sepia print, faded and uneven"),
    ("sepia_eisenhower_farm", "The Eisenhower Farm in the 19th Century "
                              "(755bef4e-24f4-4549-8b04-78ab6c8f43bf).jpg",
     "19th century sepia print, faded"),
    ("sepia_hook_family", "Hook family portrait, December 1924 (6596215431).jpg",
     "sepia print on a brown mount with a fold crease"),
    # Kinds found by searching Commons.
    ("darkborder_powell_boat", "Major Powell’s Boat, Grand Canyon. USGS 4. Hand colored. - "
                               "DPLA - 9b2ba408d29b07e4f8efddc3cf94ead2.jpg",
     "hand-colored lantern slide with a black mask border inside the image"),
    ("whiteborder_willowvale_picnic", "StateLibQld 2 205392 Willowvale State School picnic, "
                                      "Warwick, Queensland, 1933.jpg",
     "print with a white margin and a written caption along the bottom"),
    ("handcolor_smiling_woman", "Smiling woman, hand colored albumen print from Japan, "
                                "Honolulu Museum of Art.jpg",
     "hand-colored albumen print, pale sepia edges"),
    ("faded_chemical_plants", "CHEMICAL PLANTS ON SHORE ARE CONSIDERED PRIME SOURCE OF "
                              "POLLUTION - NARA - 546220.jpg",
     "faded 1970s color slide with a strong magenta cast"),
    ("faded_store_owner", "MRS. ALBERS AND HER HUSBAND RUN THE ONE REMAINING STORE IN GRAND "
                          "VALLEY. AS IT BECAME UNPROFITABLE TO OWN AND OPERATE... - NARA - "
                          "552680.jpg",
     "faded 1970s color slide with a thin dark edge"),
]

DOWNLOAD_ERRORS = (urllib.error.URLError, OSError, ValueError, SyntaxError)


def load_sources() -> dict:
    """Read samples/photos/sources.json. A missing or broken file gives {}."""
    try:
        data = json.loads(SOURCES_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_sources(sources: dict) -> None:
    PHOTOS.mkdir(parents=True, exist_ok=True)
    ordered = {key: sources[key] for key in sorted(sources)}
    SOURCES_FILE.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n")


def save_download(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(target)


def without_query(url: str) -> str:
    """Drop the query part of a URL (it can hold a one-time signature)."""
    return urllib.parse.urlsplit(url)._replace(query="", fragment="").geturl()


def record_first_photos(sources: dict) -> None:
    """Add the first 20 photos to the source list when they are not in it."""
    for name in PHOTO_NAMES:
        key = f"{name}.jpg"
        if key in sources or not (PHOTOS / key).exists():
            continue
        sources[key] = {
            "set": "first color photos",
            "source": "picsum.photos",
            "url": f"https://picsum.photos/seed/{name}/1800/1200",
            "license": PICSUM_LICENSE,
            "note": "Downloaded before sources.json existed. picsum.photos is the first "
                    "source the script tries.",
        }


def download_picsum_set(folder: str, names: list[str], grayscale: bool,
                        sources: dict, summary: dict) -> None:
    """Fill one folder with photos from picsum.photos, one per seed name."""
    for name in names:
        key = f"{folder}/{name}.jpg"
        target = PHOTOS / key
        if target.exists():
            summary["already_there"] += 1
            continue
        url = f"https://picsum.photos/seed/{name}/1800/1200" + ("?grayscale" if grayscale else "")
        try:
            data, final_url = fetch_image(url)
        except DOWNLOAD_ERRORS as error:
            print(f"  could not get {key}: {error}")
            summary["failed"].append(key)
            continue
        save_download(target, data)
        sources[key] = {
            "set": folder,
            "source": "picsum.photos",
            "url": url,
            "resolved_url": without_query(final_url),
            "license": PICSUM_LICENSE,
        }
        summary["downloaded"]["picsum.photos"] = summary["downloaded"].get("picsum.photos", 0) + 1
        print(f"  downloaded {key} from picsum.photos")


def plain_text(html: str, limit: int = 160) -> str:
    """Strip the HTML tags from a short piece of text."""
    text = re.sub(r"<[^>]*>", " ", str(html))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def commons_file_info(titles: list[str]) -> dict:
    """Ask Wikimedia Commons about files. Returns {title: info} for those found.

    info has the keys thumb_url, page_url, license, license_url and author.
    One request covers all titles.
    """
    params = {
        "action": "query", "format": "json", "prop": "imageinfo",
        "titles": "|".join(f"File:{title}" for title in titles),
        "iiprop": "url|extmetadata", "iiurlwidth": str(COMMONS_WIDTH),
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist",
    }
    body = urllib.parse.urlencode(params).encode()
    request = urllib.request.Request(COMMONS_API, data=body, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=40) as response:
        answer = json.loads(response.read(4 * 1024 * 1024))
    query = answer.get("query", {}) if isinstance(answer, dict) else {}
    renamed = {str(item.get("to")): str(item.get("from")) for item in query.get("normalized", [])}
    found = {}
    for page in query.get("pages", {}).values():
        infos = page.get("imageinfo")
        if not infos:
            continue
        title = str(page.get("title", ""))
        title = renamed.get(title, title).removeprefix("File:")
        info, meta = infos[0], infos[0].get("extmetadata", {})
        found[title] = {
            "thumb_url": str(info.get("thumburl", "")),
            "page_url": str(info.get("descriptionurl", "")),
            "license": plain_text(meta.get("LicenseShortName", {}).get("value", "")),
            "license_url": plain_text(meta.get("LicenseUrl", {}).get("value", "")),
            "author": plain_text(meta.get("Artist", {}).get("value", "")),
        }
    return found


def fetch_commons_image(url: str) -> bytes:
    """Download a Commons thumbnail. Waits and tries once more when told to slow down."""
    if not url.startswith("https://"):
        raise ValueError("no thumbnail address")
    try:
        return fetch_image(url)[0]
    except urllib.error.HTTPError as error:
        if error.code != 429:
            raise
        try:
            wait = float(error.headers.get("Retry-After", 30))
        except (TypeError, ValueError):
            wait = 30.0
        time.sleep(min(max(wait, 5.0), 90.0))
        return fetch_image(url)[0]


def download_commons_set(folder: str, items: list[tuple], sources: dict, summary: dict) -> None:
    """Fill one folder with files from Wikimedia Commons.

    items: (file name here, file title on Commons, optional note). Only a
    scaled-down copy about 1800 pixels wide is fetched, never the original.
    """
    missing = [item for item in items if not (PHOTOS / folder / f"{item[0]}.jpg").exists()]
    summary["already_there"] += len(items) - len(missing)
    if not missing:
        return
    try:
        infos = commons_file_info([item[1] for item in missing])
    except DOWNLOAD_ERRORS as error:
        print(f"  could not ask Wikimedia Commons about {folder}: {error}")
        summary["failed"].extend(f"{folder}/{item[0]}.jpg" for item in missing)
        return
    for item in missing:
        name, title = item[0], item[1]
        key = f"{folder}/{name}.jpg"
        info = infos.get(title)
        if info is None:
            print(f"  could not get {key}: Wikimedia Commons has no file with this title")
            summary["failed"].append(key)
            continue
        if not info["license"].lower().startswith(FREE_LICENSE_STARTS):
            print(f"  skipping {key}: license is {info['license']!r}")
            summary["failed"].append(key)
            continue
        time.sleep(COMMONS_PAUSE_SECONDS)
        try:
            data = fetch_commons_image(info["thumb_url"])
        except DOWNLOAD_ERRORS as error:
            print(f"  could not get {key}: {error}")
            summary["failed"].append(key)
            continue
        save_download(PHOTOS / key, data)
        entry = {
            "set": folder,
            "source": "commons.wikimedia.org",
            "title": title,
            "url": info["page_url"],
            "download_url": without_query(info["thumb_url"]),
            "license": info["license"],
            "license_url": info["license_url"],
            "author": info["author"],
        }
        if len(item) > 2:
            entry["note"] = item[2]
        sources[key] = entry
        summary["downloaded"]["commons.wikimedia.org"] = \
            summary["downloaded"].get("commons.wikimedia.org", 0) + 1
        print(f"  downloaded {key} from commons.wikimedia.org ({info['license']})")


def download_more_photos() -> dict:
    """Fill the folders under samples/photos/ and update sources.json."""
    summary = {"already_there": 0, "downloaded": {}, "failed": []}
    sources = load_sources()
    # The list covers only files that are there.
    for key in [key for key in sources if not (PHOTOS / key).exists()]:
        del sources[key]
    record_first_photos(sources)
    try:
        download_picsum_set("color2", PICSUM_COLOR_NAMES, False, sources, summary)
        download_picsum_set("bw_picsum", PICSUM_BW_NAMES, True, sources, summary)
        download_commons_set("hard", COMMONS_HARD, sources, summary)
        download_commons_set("bw_historic", COMMONS_BW, sources, summary)
        download_commons_set("varied", COMMONS_VARIED, sources, summary)
    finally:
        save_sources(sources)
    return summary


class PictureSupply:
    """Hands out the downloaded photographs one after another."""

    def __init__(self, folders: list[Path] | None = None) -> None:
        self.files = []
        for folder in ([PHOTOS] if folders is None else folders):
            self.files.extend(sorted(folder.glob("*.jpg")))
        self.position = 0

    def take(self, size_inches, gray=False, darken=False):
        """Return (picture array or None, source name) for a print.

        A print that lies on the glass with its short side horizontal gets
        the picture turned a quarter turn, like a landscape print laid
        sideways. With no downloaded photos the picture is None, so synth
        draws one.
        """
        while self.position < len(self.files) * 2 and self.files:
            path = self.files[self.position % len(self.files)]
            self.position += 1
            try:
                with Image.open(path) as img:
                    img = img.convert("L" if gray else "RGB")
                    pic = np.asarray(img)
            except (OSError, ValueError, SyntaxError) as error:
                print(f"  skipping unreadable photo {path.name}: {error}")
                continue
            landscape_picture = pic.shape[1] >= pic.shape[0]
            landscape_print = size_inches[0] >= size_inches[1]
            if landscape_picture != landscape_print:
                pic = np.ascontiguousarray(np.rot90(pic))
            if darken:  # make a daylight photo look like a night photo
                pic = (pic.astype(np.float32) * 0.16 + 9).astype(np.uint8)
            return pic, self.name_of(path)
        return None, "drawn by tests/synth.py"

    @staticmethod
    def name_of(path: Path) -> str:
        """The file name, with its folder for a photo in a set folder."""
        return path.name if path.parent == PHOTOS else f"{path.parent.name}/{path.name}"


def load_named_picture(key: str, size_inches) -> np.ndarray | None:
    """Read one photo by its path under samples/photos/, or None when missing."""
    try:
        with Image.open(PHOTOS / key) as img:
            pic = np.asarray(img.convert("RGB"))
    except (OSError, ValueError, SyntaxError):
        return None
    if (pic.shape[1] >= pic.shape[0]) != (size_inches[0] >= size_inches[1]):
        pic = np.ascontiguousarray(np.rot90(pic))
    return pic


# ---------------------------------------------------------------------------
# Step 2: scans
# ---------------------------------------------------------------------------


@dataclass
class Photo:
    center: tuple[float, float]
    size: tuple[float, float]
    angle: float
    border: float = 0.0
    style: str | None = None  # "sky" or "dark" for a drawn picture
    darken: bool = False
    warnings: list[str] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)
    picture: str | None = None   # one photo by its path under samples/photos/
    lid_edge: str | None = None  # side of the picture that is background colored
    lid_edge_inches: float = 0.6
    shadow: bool | float | None = None  # shadow line of this print alone


@dataclass
class Case:
    name: str
    description: str
    photos: list[Photo]
    ext: str = ".jpg"
    dpi: int = 300
    record_dpi: bool = True
    background: str = "light"
    glass: tuple[float, float] = GLASS
    shadow: bool | float = True
    lid_level: float | None = None
    gray: bool = False
    sixteen_bit: bool = False
    icc: bool = False
    clutter: bool = False
    allow_touch: bool = False
    allow_off_glass: bool = False
    outcome: str = "ok"  # "ok", "doubtful" or "doubtful_or_missed"
    doubt_reasons: list[str] = field(default_factory=list)
    hard: bool = False
    note: str = ""
    supply: str = "first"    # which photos to use: "first", "color2" or "bw"
    bw: str | None = None    # "gray" or "warm": every print is black and white
    doubt_allowed: bool = False  # a doubt is acceptable; a photo without one must be right


def rect_corners(photo: Photo) -> np.ndarray:
    a = math.radians(photo.angle)
    c, s = math.cos(a), math.sin(a)
    hw, hh = photo.size[0] / 2, photo.size[1] / 2
    cx, cy = photo.center
    pts = [(cx + dx * c - dy * s, cy + dx * s + dy * c)
           for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    return np.array(pts, dtype=np.float32)


def overlap_area(a: Photo, b: Photo) -> float:
    area, _ = cv2.intersectConvexConvex(rect_corners(a), rect_corners(b))
    return float(area)


def _point_segment(p, a, b) -> float:
    ab, ap = b - a, p - a
    t = float(np.clip(np.dot(ap, ab) / np.dot(ab, ab), 0.0, 1.0))
    return float(np.linalg.norm(ap - t * ab))


def gap_inches(a: Photo, b: Photo) -> float:
    """Smallest distance between two prints, 0 when they overlap."""
    if overlap_area(a, b) > 0:
        return 0.0
    pa, pb = rect_corners(a), rect_corners(b)
    best = math.inf
    for p, q in ((pa, pb), (pb, pa)):
        for point in p:
            for i in range(4):
                best = min(best, _point_segment(point, q[i], q[(i + 1) % 4]))
    return best


def edge_gap_inches(photo: Photo, glass) -> float:
    """Smallest distance from a print to the edge of the glass (negative = off)."""
    pts = rect_corners(photo)
    return float(min(pts[:, 0].min(), pts[:, 1].min(),
                     glass[0] - pts[:, 0].max(), glass[1] - pts[:, 1].max()))


def smallest_gap_mm(case: Case) -> float:
    gaps = [edge_gap_inches(p, case.glass) for p in case.photos]
    for i, a in enumerate(case.photos):
        for b in case.photos[i + 1:]:
            gaps.append(gap_inches(a, b))
    return min(gaps) * 25.4


def slide_until_touching(fixed: Photo, moving: Photo) -> None:
    """Move a photo straight down until it only just overlaps the fixed one."""
    x, y = moving.center
    while overlap_area(fixed, moving) > 0.01:  # square inches
        y += 0.004
        moving.center = (x, y)
    moving.center = (x, y - 0.004)


def build_cases() -> list[Case]:
    cases = [
        Case("01_three_4x6_light",
             "Three 4x6 prints on a light lid: two lying sideways, one lying flat.",
             [Photo((2.17, 3.25), (4, 6), 0.8), Photo((6.33, 3.3), (4, 6), 0.8),
              Photo((4.3, 9.05), (6, 4), -6.5)]),
        Case("02_two_5x7_light", "Two 5x7 prints on a light lid. The file has an sRGB profile.",
             [Photo((4.25, 3.0), (7, 5), 3.0), Photo((4.3, 8.65), (7, 5), -2.5)], icc=True),
        Case("03_mixed_dark", "A 5x7 and a 4x6 print on a dark background.",
             [Photo((4.2, 3.0), (7, 5), 4.0), Photo((4.4, 8.4), (6, 4), -6.0)],
             background="dark"),
        Case("04_white_border_shadow",
             "White-bordered 4x6 prints on a light gray lid with a clear shadow line.",
             [Photo((4.25, 2.6), (6, 4), 3.0, border=0.2),
              Photo((4.2, 7.4), (6, 4), -4.0, border=0.2)]),
        Case("05_white_border_white_lid",
             "White-bordered 4x6 prints on a white lid with almost no shadow line.",
             [Photo((4.2, 2.6), (6, 4), -2.5, border=0.2),
              Photo((4.3, 7.4), (6, 4), 3.5, border=0.2)],
             shadow=0.12, lid_level=249, hard=True, doubt_allowed=True,
             note="The design's known weak case. The border is almost the color of the "
                  "lid. The truth is the whole print including its white border. A doubt "
                  "is acceptable here. A photo without a doubt must be the whole print."),
        Case("06_tiff16_600dpi",
             "A 600 dpi 16-bit TIFF of a part of the glass, two 4x6 prints, sRGB profile.",
             [Photo((3.4, 2.4), (6, 4), 2.0), Photo((3.4, 7.0), (6, 4), -3.0)],
             ext=".tif", dpi=600, glass=(6.8, 9.4), sixteen_bit=True, icc=True),
        Case("07_no_dpi",
             "A PNG with no resolution recorded (it was made at 200 dpi). A 5x7 and a 4x6.",
             [Photo((4.25, 3.0), (7, 5), -3.0, warnings=["size_skipped"]),
              Photo((4.2, 8.5), (6, 4), 5.0, warnings=["size_skipped"])],
             ext=".png", dpi=200, record_dpi=False,
             note="With --dpi 200 the size check runs and there are no warnings."),
        Case("08_tilt25_and_small_print",
             "A 4x6 print tilted 25 degrees and a 3.5x5 print.",
             [Photo((4.25, 3.4), (6, 4), 25.0, warnings=["tilt"]),
              Photo((4.0, 9.2), (5, 3.5), 3.0, warnings=["size"])]),
        Case("09_touching", "Two 4x6 prints that touch.",
             [Photo((3.4, 3.0), (6, 4), 3.0), Photo((4.9, 6.5), (6, 4), -4.0)],
             allow_touch=True, doubt_allowed=True,
             note="The two prints touch at one corner and come out of the first "
                  "look as one region. The gap search cuts this file along the "
                  "lid between them, so both prints are found with no doubt. "
                  "The same layout with other pictures or turned by 180 degrees "
                  "comes back as one doubtful region or with a doubt on a cut "
                  "photo, so a doubt is acceptable here. A photo without a "
                  "doubt must be one whole print."),
        Case("10_cut_off", "A 4x6 print that hangs over the top edge of the glass, and a whole one.",
             [Photo((4.25, 1.3), (6, 4), 2.0, warnings=["size"], doubts=["touches_border"]),
              Photo((4.2, 6.5), (6, 4), -3.0)],
             allow_off_glass=True, outcome="doubtful", doubt_reasons=["touches_border"],
             note="The truth for photo 1 describes the whole print; only the part "
                  "on the glass can be found. That part is 6 x 3.4 inches, so it "
                  "gets the size warning as well as the doubt."),
        Case("11_scrap_note_dust",
             "Two 4x6 prints plus a 1.5 inch sticky note, two paper scraps and dust.",
             [Photo((3.3, 2.45), (6, 4), 2.0), Photo((3.35, 7.0), (6, 4), -3.0)],
             clutter=True,
             note="The note, the scraps and the dust are under 2 inches and must be ignored."),
        Case("12_grayscale_bw", "A grayscale scan of two black-and-white prints, 5x7 and 4x6.",
             [Photo((4.2, 3.0), (7, 5), -2.0), Photo((4.3, 8.4), (6, 4), 3.5)], gray=True),
        Case("13_pale_sky_light",
             "Prints with a pale sky that reaches the print edge, on a light lid.",
             [Photo((4.25, 3.0), (7, 5), 2.5, style="sky"),
              Photo((4.2, 8.45), (6, 4), -3.5, style="sky")],
             hard=True,
             note="The sky is nearly as light as the lid. The shadow line is what "
                  "marks the top and side edges."),
        Case("14_night_dark",
             "Very dark night pictures on a dark background.",
             [Photo((4.25, 2.6), (6, 4), -3.0, style="dark"),
              Photo((4.25, 8.0), (7, 5), 2.0, darken=True)],
             background="dark", hard=True,
             note="The pictures are only a little lighter than the background."),
    ]
    slide_until_touching(cases[8].photos[0], cases[8].photos[1])
    return cases + build_more_cases()


def sized(layout: list[tuple], border: float = 0.0) -> list[Photo]:
    """Photos from (center, size, angle) rows. Each gets the size warning it needs.

    border: white border in inches. Prints under 3.5 inches wide get 60% of it.
    """
    photos = []
    for center, size, angle in layout:
        short, long = sorted(size)
        known = any(abs(short - s) <= 0.08 * s and abs(long - l) <= 0.08 * l
                    for s, l in ((4.0, 6.0), (5.0, 7.0)))
        wide = border if short >= 3.5 else round(border * 0.6, 3)
        photos.append(Photo(center, size, angle, border=wide,
                            warnings=[] if known else ["size"]))
    return photos


# Layouts on the 8.5 x 11.7 inch glass: (center, size, tilt) per print.
FIVE_SMALL = [((2.2, 2.2), (3.5, 3.5), 4.0), ((6.4, 2.4), (3, 4), -5.0),
              ((2.1, 6.5), (3, 4), 7.0), ((6.25, 6.75), (3.5, 3.5), -3.0),
              ((4.3, 10.2), (3.5, 2.5), 2.0)]
THREE_3X5 = [((2.25, 2.95), (3.5, 5), 2.0), ((6.3, 3.0), (3.5, 5), -4.0),
             ((4.25, 8.6), (5, 3.5), 15.0)]
BIG_TILTS = [((2.3, 2.7), (2.5, 3.5), 12.0), ((6.2, 3.1), (3, 4), -17.0),
             ((4.2, 8.3), (5, 4), 19.0)]
FOUR_MIXED = [((2.85, 2.85), (5, 5), 2.0), ((7.0, 2.15), (2.5, 3.5), -3.0),
              ((2.4, 8.4), (4, 5), -3.0), ((6.5, 8.1), (3, 4), 8.0)]
SIX_WALLETS = [((2.3, 1.95), (3.5, 2.5), 5.0), ((6.2, 2.0), (3.5, 2.5), -6.0),
               ((2.35, 5.8), (2.5, 3.5), 8.0), ((6.15, 5.85), (2.5, 3.5), -9.0),
               ((2.3, 9.65), (3.5, 2.5), -3.0), ((6.2, 9.6), (3.5, 2.5), 2.0)]
METRIC_LARGE = [((4.25, 3.0), (18 * CM, 13 * CM), 1.5), ((4.2, 8.4), (15 * CM, 10 * CM), -3.0)]
METRIC_SMALL = [((2.2, 3.0), (9 * CM, 13 * CM), 4.0), ((6.3, 3.3), (9 * CM, 13 * CM), -2.0),
                ((4.2, 8.8), (15 * CM, 10 * CM), 6.0)]

ODD_SIZE_NOTE = ("Every print that is not close to 4x6 or 5x7 gets the size warning. "
                 "The prints are clean, so the scan must not be doubtful.")
LARGE_PRINT_NOTE = ("One 8x10 print alone on the glass. It gets the size warning. It is a "
                    "clean rectangle, so the scan must not be doubtful: it must not be "
                    "taken for two joined photos.")
LID_EDGE_NOTE = ("Each picture is exactly the color of the lid along one whole side, for "
                 "the first 9 mm, and fades into the real picture over the next 6 mm. The "
                 "truth is the whole print. The other three sides give the print size, so "
                 "the fourth side follows from the 4x6 or 5x7 ratio.")


def lid_edge_case(name: str, shadow_words: str, shadow: float, big: tuple, small: tuple,
                  doubt_allowed: bool = False) -> Case:
    """A 5x7 and a 4x6 color print, each lid colored along one side.

    big, small: (photo path under samples/photos/, side) for the two prints.
    """
    note = LID_EDGE_NOTE
    if doubt_allowed:
        note += (" Nothing in the scan marks that side, so a doubt is acceptable here. "
                 "A photo without a doubt must be the whole print.")
    return Case(name,
                f"A 5x7 and a 4x6 color print whose picture is lid colored along one side "
                f"({big[1]} and {small[1]}), on a light lid, {shadow_words}.",
                [Photo((4.25, 3.0), (7, 5), 2.5, picture=big[0], lid_edge=big[1]),
                 Photo((4.2, 8.5), (6, 4), -3.5, picture=small[0], lid_edge=small[1])],
                shadow=shadow, hard=True, doubt_allowed=doubt_allowed, note=note)


def build_more_cases() -> list[Case]:
    """Scans 15 and up: other print sizes, black-and-white prints, hard edges."""
    no_dpi = sized([((4.2, 3.0), (5, 4), 3.0), ((4.3, 8.3), (5, 3.5), -5.0)], border=0.2)
    for photo in no_dpi:
        photo.warnings = ["size_skipped"]
    return [
        # Black-and-white prints in other sizes.
        Case("15_bw_small_gray_light",
             "A grayscale scan of five small black-and-white prints on a light lid: two "
             "3.5x3.5, two 3x4 and a 2.5x3.5 wallet print. No white borders.",
             sized(FIVE_SMALL), gray=True, bw="gray", supply="bw", note=ODD_SIZE_NOTE),
        Case("16_bw_small_warm_dark",
             "A color scan of five small black-and-white prints with white borders on a "
             "dark backing: two 3.5x3.5, two 3x4 and a wallet print. Warm paper tone.",
             sized(FIVE_SMALL, border=0.2), background="dark", bw="warm", supply="bw",
             note=ODD_SIZE_NOTE),
        Case("17_bw_3x5_wide_border_light",
             "A color scan of three 3.5x5 black-and-white prints with a wide white border "
             "on a light lid. One is tilted 15 degrees.",
             sized(THREE_3X5, border=0.25), bw="warm", supply="bw", note=ODD_SIZE_NOTE),
        Case("18_bw_big_tilts_gray_dark_150dpi",
             "A 150 dpi grayscale scan on a dark backing: a wallet print, a 3x4 and a 4x5, "
             "tilted 12, -17 and 19 degrees.",
             sized(BIG_TILTS), dpi=150, background="dark", gray=True, bw="gray", supply="bw",
             note=ODD_SIZE_NOTE + " The tilts are under 20 degrees, so there is no tilt "
                                  "warning."),
        Case("19_bw_mixed_gray_light",
             "A grayscale TIFF of four black-and-white prints of different sizes on a "
             "light lid: 5x5, wallet, 4x5 and 3x4. No white borders.",
             sized(FOUR_MIXED), ext=".tif", gray=True, bw="gray", supply="bw",
             note=ODD_SIZE_NOTE),
        Case("20_bw_mixed_warm_dark",
             "A color scan of four black-and-white prints of different sizes with white "
             "borders on a dark backing: 5x5, wallet, 4x5 and 3x4.",
             sized(FOUR_MIXED, border=0.25), background="dark", bw="warm", supply="bw",
             note=ODD_SIZE_NOTE),
        Case("21_bw_8x10_gray_light",
             "A grayscale scan of one 8x10 black-and-white print with a wide white border, "
             "alone on a light lid.",
             sized([((4.25, 5.85), (8, 10), 0.8)], border=0.25), gray=True, bw="gray",
             supply="bw", note=LARGE_PRINT_NOTE),
        Case("22_bw_8x10_warm_dark_150dpi",
             "A 150 dpi color scan of one 8x10 black-and-white print without a border, "
             "alone on a dark backing.",
             sized([((4.25, 5.85), (8, 10), -1.0)]), dpi=150, background="dark", bw="warm",
             supply="bw", note=LARGE_PRINT_NOTE),
        Case("23_bw_metric_gray_light",
             "A grayscale scan of a 13x18 cm and a 10x15 cm black-and-white print with "
             "white borders on a light lid.",
             sized(METRIC_LARGE, border=0.2), gray=True, bw="gray", supply="bw",
             note="13x18 cm is within 8% of 5x7 and 10x15 cm is within 8% of 4x6, so "
                  "neither print gets a size warning."),
        Case("24_bw_metric_warm_dark_150dpi",
             "A 150 dpi color TIFF of two 9x13 cm prints and a 10x15 cm print, black and "
             "white, on a dark backing. No white borders.",
             sized(METRIC_SMALL), ext=".tif", dpi=150, background="dark", bw="warm",
             supply="bw",
             note="The 9x13 cm prints get the size warning. The 10x15 cm print does not."),
        Case("25_bw_six_wallets_gray_600dpi",
             "A 600 dpi grayscale scan of six 2.5x3.5 wallet prints with narrow white "
             "borders on a light lid.",
             sized(SIX_WALLETS, border=0.2), dpi=600, gray=True, bw="gray", supply="bw",
             note=ODD_SIZE_NOTE),
        Case("26_bw_no_dpi",
             "A PNG with no resolution recorded (it was made at 200 dpi). A 4x5 and a "
             "3.5x5 black-and-white print with white borders, warm paper tone.",
             no_dpi, ext=".png", dpi=200, record_dpi=False, bw="warm", supply="bw",
             note="With --dpi 200 the size check runs and both prints get the size warning."),
        # Color prints whose picture has the color of the lid along one side.
        lid_edge_case("27_lid_edge_shadow_normal", "with the shadow line at normal strength",
                      1.0, ("hard/snowy_village.jpg", "top"), ("hard/greek_white_house.jpg", "left")),
        lid_edge_case("28_lid_edge_shadow_half", "with the shadow line at half strength",
                      0.5, ("hard/skiers_snow.jpg", "bottom"), ("hard/overexposed_sky_train.jpg", "top")),
        lid_edge_case("29_lid_edge_shadow_faint", "with a very faint shadow line (15%)",
                      0.15, ("hard/beach_sand_sculpture.jpg", "top"), ("hard/snow_summit.jpg", "right")),
        lid_edge_case("30_lid_edge_shadow_none", "with no shadow line at all",
                      0.0, ("hard/modern_facade.jpg", "left"), ("hard/nile_sunset_pale_sky.jpg", "top"),
                      doubt_allowed=True),
        Case("31_dark_edge_dark_backing",
             "A 5x7 and a 4x6 color night print whose picture is exactly the color of the "
             "dark backing along one side (top and bottom).",
             [Photo((4.25, 3.0), (7, 5), 2.5, picture="hard/night_rome.jpg", lid_edge="top"),
              Photo((4.2, 8.5), (6, 4), -3.5, picture="hard/sunset_udaipur.jpg",
                    lid_edge="bottom")],
             background="dark", hard=True, doubt_allowed=True,
             note="The truth is the whole print. The other three sides give the print "
                  "size, so the fourth side follows from the 4x6 or 5x7 ratio. Nothing in "
                  "the scan marks that side, so a doubt is acceptable here. A photo without "
                  "a doubt must be the whole print."),
        Case("32_hard_photos_light",
             "Three 4x6 color prints of real photos with snow, a white sky or a hazy sky "
             "at the print edge, on a light lid. The photos are not changed.",
             [Photo((2.17, 3.25), (4, 6), 0.8, picture="hard/skier_slope.jpg"),
              Photo((6.33, 3.3), (4, 6), 0.8, picture="hard/coaster_hazy_sky.jpg"),
              Photo((4.3, 9.05), (6, 4), -6.5, picture="hard/hedge_white_sky.jpg")],
             hard=True,
             note="Snow and blown-out sky are nearly the color of the lid. The shadow "
                  "line marks those sides."),
        Case("33_hard_photos_dark",
             "A 5x7 and a 4x6 color print of real night photos with nearly black edges, "
             "on a dark backing. The photos are not changed.",
             [Photo((4.25, 3.0), (7, 5), -2.0, picture="hard/night_lights_java.jpg"),
              Photo((4.2, 8.5), (6, 4), 3.0, picture="hard/dark_snowy_ridge.jpg")],
             background="dark", hard=True, doubt_allowed=True,
             note="Large parts of both pictures are as dark as the backing, and no shadow "
                  "line marks a print edge on a dark backing. A doubt is acceptable here. "
                  "A photo without a doubt must be the whole print."),
        # Color prints in other sizes.
        Case("34_color_small_light",
             "Five small color prints on a light lid: two 3.5x3.5, two 3x4 and a wallet "
             "print.",
             sized(FIVE_SMALL), supply="color2", note=ODD_SIZE_NOTE),
        Case("35_color_8x10_light",
             "One 8x10 color print alone on a light lid.",
             sized([((4.25, 5.85), (8, 10), 0.8)]), supply="color2", note=LARGE_PRINT_NOTE),
        Case("36_color_mixed_dark",
             "Four color prints of different sizes on a dark backing: 5x5, wallet, 4x5 "
             "and 3x4.",
             sized(FOUR_MIXED), background="dark", supply="color2", note=ODD_SIZE_NOTE),
        Case("37_color_3x5_light_150dpi",
             "A 150 dpi scan of three 3.5x5 color prints on a light lid. One is tilted "
             "15 degrees.",
             sized(THREE_3X5), dpi=150, supply="color2", note=ODD_SIZE_NOTE),
    ]


# Fixed creation date for the color profile: year, month, day, hour, minute,
# second.
PROFILE_DATE = (2026, 1, 1, 0, 0, 0)


def srgb_profile() -> bytes:
    """An sRGB color profile with the same bytes on every run.

    Pillow writes the time of creation into the profile header (bytes 24 to
    35). A fixed date is put there, so building the samples again gives the
    same files.
    """
    data = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    data[24:36] = struct.pack(">6H", *PROFILE_DATE)
    return bytes(data)


def add_clutter(scan: np.ndarray, dpi: int) -> tuple[np.ndarray, list[dict]]:
    """Add the things that are not photos. Returns the scan and what was added."""
    items = [
        {"what": "sticky note", "center_inches": (6.9, 10.4), "size_inches": (1.5, 1.5),
         "angle": 6.0, "color": (250, 233, 110)},
        {"what": "paper scrap", "center_inches": (7.55, 3.0), "size_inches": (0.45, 0.95),
         "angle": 20.0, "color": (246, 244, 236)},
        {"what": "paper scrap", "center_inches": (1.3, 10.6), "size_inches": (0.8, 0.3),
         "angle": -35.0, "color": (205, 215, 235)},
    ]
    for number, item in enumerate(items):
        scan = add_paper_scrap(scan, item["center_inches"], item["size_inches"], item["angle"],
                               dpi=dpi, color=item["color"], seed=number)
    scan = add_dust_specks(scan, count=70, dpi=dpi, seed=11)
    listed = [{k: v for k, v in item.items() if k != "color"} for item in items]
    listed.append({"what": "dust specks and hairs", "count": 70})
    return scan, listed


def scanner_finish(scan: np.ndarray, dpi: int, seed: int, sixteen_bit: bool) -> np.ndarray:
    """Add the slight blur and sensor noise of a real scanner."""
    rng = np.random.default_rng([seed, 99])
    work = scan.astype(np.float32)
    work = cv2.GaussianBlur(work, (0, 0), max(0.45, 0.6 * dpi / 300))
    shape = work.shape
    work += rng.standard_normal(shape[:2] + (1,) * (work.ndim - 2), dtype=np.float32) * 0.9
    if work.ndim == 3:
        work += rng.standard_normal(shape, dtype=np.float32) * 0.5
    if sixteen_bit:
        return np.clip(work * 257.0 + 0.5, 0, 65535).astype(np.uint16)
    return np.clip(work + 0.5, 0, 255).astype(np.uint8)


def save_scan(path: Path, pixels: np.ndarray, case: Case, icc: bytes | None) -> None:
    dpi = (case.dpi, case.dpi)
    if case.ext == ".tif":
        tifffile.imwrite(path, pixels, photometric="rgb" if pixels.ndim == 3 else "minisblack",
                         resolution=dpi, resolutionunit="INCH", iccprofile=icc)
        return
    options = {}
    if case.record_dpi:
        options["dpi"] = dpi
    if icc is not None:
        options["icc_profile"] = icc
    if case.ext == ".jpg":
        options.update(quality=90, subsampling="4:2:0")
    Image.fromarray(pixels).save(path, **options)


def build_scan(case: Case, number: int, supplies) -> dict:
    """Make one scan file and return its entry for truth.json.

    supplies: the PictureSupply for each Case.supply name, or one
    PictureSupply to use for every case.
    """
    supply = supplies[case.supply] if isinstance(supplies, dict) else supplies
    gap_mm = smallest_gap_mm(case)
    if not (case.allow_touch or case.allow_off_glass) and gap_mm < MIN_GAP_MM:
        raise ValueError(f"{case.name}: gap of {gap_mm:.1f} mm is under {MIN_GAP_MM} mm")

    specs, sources = [], []
    for photo in case.photos:
        if photo.style is not None:
            picture, source = photo.style, f"drawn by tests/synth.py ({photo.style})"
        elif photo.picture is not None:
            picture, source = load_named_picture(photo.picture, photo.size), photo.picture
            if picture is None:  # not downloaded, so a drawn picture stands in
                picture = "dark" if case.background == "dark" else "sky"
                source = f"drawn by tests/synth.py ({picture}), {photo.picture} is missing"
        else:
            picture, source = supply.take(photo.size, gray=case.gray, darken=photo.darken)
        specs.append(PhotoSpec(photo.center, photo.size, photo.angle, photo.border, picture,
                               bw=case.bw, lid_edge=photo.lid_edge,
                               lid_edge_inches=photo.lid_edge_inches, shadow=photo.shadow))
        sources.append(source)

    scan, boxes = make_scan(specs, canvas_inches=case.glass, dpi=case.dpi,
                            background=case.background, seed=number,
                            shadow=case.shadow, lid_level=case.lid_level)
    ignored = []
    if case.clutter:
        scan, ignored = add_clutter(scan, case.dpi)
    if case.gray:
        scan = cv2.cvtColor(scan, cv2.COLOR_RGB2GRAY)
    scan = scanner_finish(scan, case.dpi, number, case.sixteen_bit)

    path = SAMPLES / (case.name + case.ext)
    save_scan(path, scan, case, srgb_profile() if case.icc else None)

    photo_entries = []
    for place, index in enumerate(output_order(boxes), start=1):
        box, photo = boxes[index], case.photos[index]
        entry = {
            "number": place,
            "center": [round(v, 2) for v in box.center],
            "width": round(box.width, 2),
            "height": round(box.height, 2),
            "angle": box.angle,
            "corners": [[round(float(x), 2), round(float(y), 2)] for x, y in box.corners()],
            "size_inches": list(photo.size),
            "white_border_inches": photo.border,
            "touches_border": box.touches_border,
            "picture": sources[index],
            "expect_warnings": photo.warnings,
            "expect_doubts": photo.doubts,
        }
        # The extra facts are written only where they apply.
        if case.bw is not None:
            entry["black_and_white"] = case.bw
        if photo.lid_edge is not None:
            entry["background_colored_side"] = photo.lid_edge
            entry["background_colored_depth_inches"] = photo.lid_edge_inches
            # The program may move that side out to the print size and say so.
            entry["allow_warnings"] = ["extended"]
        if (case.name, sources[index]) in EDGE_LIMITS:
            entry["edge_limit_px"], entry["edge_note"] = EDGE_LIMITS[(case.name, sources[index])]
        photo_entries.append(entry)
    expect = {
        "outcome": case.outcome,
        "doubt_reasons": case.doubt_reasons,
        "size_check_skipped": not case.record_dpi,
        "hard": case.hard,
        "ignored_objects": ignored,
        "note": case.note,
    }
    if case.doubt_allowed:
        expect["doubt_allowed"] = True
    if number > FIRST_SCANS:
        strength = case.shadow if not isinstance(case.shadow, bool) else float(case.shadow)
        expect["shadow_strength"] = 0.0 if case.background == "dark" else strength
    return {
        "file": path.name,
        "description": case.description,
        "format": {".jpg": "JPEG", ".png": "PNG", ".tif": "TIFF"}[case.ext],
        "dpi": case.dpi if case.record_dpi else None,
        "true_dpi": case.dpi,
        "background": case.background,
        "width_px": int(scan.shape[1]),
        "height_px": int(scan.shape[0]),
        "channels": 1 if scan.ndim == 2 else 3,
        "bits": 16 if case.sixteen_bit else 8,
        "has_icc_profile": case.icc,
        "smallest_gap_mm": round(gap_mm, 1),
        "expect": expect,
        "photos": photo_entries,
    }


# Photos whose own picture hides the paper edge by a part of a millimeter.
# Key: (scan name, picture). Value: (largest corner error in pixels at 300
# dpi, the reason). Every other photo is held to 3 pixels.
EDGE_LIMITS = {
    ("15_bw_small_gray_light", "bw_historic/adams_aa_h14.jpg"): (
        5.0,
        "The downloaded picture has a dark line about 0.2 mm wide along its top edge and "
        "fades softly into its left edge. Both look like the shadow of the print, so the "
        "box may start up to 0.3 mm inside the paper on those two sides."),
    ("19_bw_mixed_gray_light", "bw_historic/lange_dust_bowl_home.jpg"): (
        4.0,
        "The picture has the brightness of the print's shadow along its bottom and right "
        "edges, so nothing in the pixels marks the paper edge inside the shadow there. "
        "The box may reach 0.2 mm into the shadow on those two sides."),
}

TRUTH_NOTES = {
    "units": "center, width, height and corners are in pixels of the scan file, using "
             "the conventions of src/photosplit/model.py. angle is in degrees, positive "
             "= turned clockwise on screen.",
    "order": "photos are listed in output order: top to bottom, then left to right; "
             "centers within half a photo height are one row.",
    "dpi": "dpi is what the file records (null = nothing recorded); true_dpi is what "
           "the scan was made at.",
    "outcome": "ok = every photo found, scan not doubtful. doubtful = the scan must be "
               "reported as doubtful (exit code 1). doubtful_or_missed = the known weak "
               "case; a doubtful report or missing photos are both acceptable.",
    "expect_warnings": "tilt = tilt over 20 degrees, size = not close to 4x6 or 5x7, "
                       "size_skipped = size check skipped because the resolution is unknown.",
    "doubt_reasons": "not_rectangle = region fills under 90% of its rectangle, too_big = "
                     "far bigger than 5x7, touches_border = photo reaches the scan border.",
    "hard": "true marks picture content that is hard for detection.",
    "other_sizes": "A print that is not within 8% of 4x6 or 5x7 gets the size warning. "
                   "That includes 3.5x5, 3.5x3.5, 2.5x3.5, 3x4, 4x5, 5x5, 8x10 and 9x13 cm. "
                   "10x15 cm and 13x18 cm are close enough to 4x6 and 5x7 and get none. A "
                   "clean print of any of these sizes, also one 8x10 print alone on the "
                   "glass, is not doubtful.",
    "doubt_allowed": "Present and true on a scan where nothing in the pixels marks one "
                     "print side, or where two prints touch. A doubt on such a scan is "
                     "not an error. A photo that carries a doubt may be short by the "
                     "part of the print that looks like the lid (its white border, its "
                     "lid colored side) and must not reach past the paper. Prints that "
                     "touch may come back as one doubtful region. A photo without a "
                     "doubt must be the whole print.",
    "allow_warnings": "On a photo: warnings that may be there but need not be. extended "
                      "= a side that looks like the background was moved out to the 4x6 "
                      "or 5x7 print size.",
    "edge_limit_px": "On a photo: the largest corner error in pixels at 300 dpi, where "
                     "the usual 3 pixels cannot be met. edge_note says why.",
    "shadow_strength": "On scans 15 and up: strength of the shadow line around each "
                       "print, 1.0 = normal, 0.0 = none. A dark backing has none.",
    "black_and_white": "On a photo: gray = a neutral black-and-white print, warm = a "
                       "black-and-white print on slightly cream paper (color scans only).",
    "background_colored_side": "On a photo: the side of the picture that is exactly the "
                               "color of the scan background, named as the print lies "
                               "before the tilt. background_colored_depth_inches is how "
                               "far in the fade to the real picture ends.",
    "photo_sets": "The downloaded photos by folder under samples/photos/. "
                  "samples/photos/sources.json has the source URL and license of each.",
    "realism": "Every scan has a slight blur and sensor noise. JPEG files use quality 90.",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--no-download", action="store_true",
                        help="use only the photos already in samples/photos/")
    args = parser.parse_args(argv)

    SAMPLES.mkdir(exist_ok=True)
    PHOTOS.mkdir(exist_ok=True)
    if not args.no_download:
        print("Downloading photographs ...")
        summary = download_photos()
        print(f"  already there: {summary['already_there']}, "
              f"downloaded: {summary['downloaded'] or 0}, failed: {summary['failed'] or 0}")
        print("Downloading more photographs ...")
        summary = download_more_photos()
        print(f"  already there: {summary['already_there']}, "
              f"downloaded: {summary['downloaded'] or 0}, failed: {summary['failed'] or 0}")

    supply = PictureSupply()
    supplies = {
        "first": supply,
        "color2": PictureSupply([PHOTOS / "color2"]),
        "bw": PictureSupply([PHOTOS / "bw_historic", PHOTOS / "bw_picsum"]),
    }
    print(f"Photographs available: {len(supply.files)} first, "
          f"{len(supplies['color2'].files)} more color, {len(supplies['bw'].files)} "
          f"black and white, {len(list((PHOTOS / 'hard').glob('*.jpg')))} hard")
    if not supply.files:
        print("  none, so every picture is drawn by tests/synth.py instead")

    scans = []
    for number, case in enumerate(build_cases(), start=1):
        entry = build_scan(case, number, supplies)
        scans.append(entry)
        print(f"  wrote {entry['file']}: {entry['width_px']}x{entry['height_px']}, "
              f"{len(entry['photos'])} photos, smallest gap {entry['smallest_gap_mm']} mm")

    photo_sets = {folder: sorted(p.name for p in (PHOTOS / folder).glob("*.jpg"))
                  for folder in ("color2", "hard", "bw_picsum", "bw_historic",
                                 "varied")}
    truth = {"notes": TRUTH_NOTES, "photo_files": [p.name for p in supply.files],
             "photo_sets": photo_sets, "scans": scans}
    (SAMPLES / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(f"Wrote {SAMPLES / 'truth.json'} ({len(scans)} scans)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
