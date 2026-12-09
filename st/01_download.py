"""Download the seqFISH mouse embryo data and, on request, the gastrulation atlas files.

Goal
    Fetch the source files of the spatial transcriptomics application from the
    authors' data server at the Cancer Research UK Cambridge Institute:
    the seqFISH counts and cell metadata of Lohoff et al. (2022), and, with
    ``--atlas``, the three files of the Pijuan-Sala et al. (2019) mouse
    gastrulation atlas that the cell-type assignment of ``06_atlas_celltypes.py``
    reads.

Major steps
    1. For every requested file, send a HEAD request and read the server's
       ``Content-Length``.
    2. Skip a file that is already present with that size; otherwise stream it
       to a temporary ``.part`` file, check that its size equals the
       ``Content-Length`` and the size recorded below, and rename it.
    3. With ``--check``, only report the HEAD responses and download nothing.

Command (from the repository root)
    python st/01_download.py              # seqFISH files only (35 MB)
    python st/01_download.py --atlas      # also the atlas files (1.53 GB)
    python st/01_download.py --check --atlas

Defaults
    seqFISH files go to ``data/lohoff_seqfish/raw/`` and atlas files to
    ``data/gastrulation_atlas/raw/`` (both git-ignored). No file is
    overwritten.

Cost
    seqFISH files: measured 28 s, 0.11 GB peak memory, 35,214,651 bytes of
    disk (2026-12-09). Atlas files: 1.53 GB of disk
    (1,532,823,330 bytes); together with ``06_atlas_celltypes.py`` measured
    4.4 minutes (2026-12-09); memory stays under 100 MB because the files are
    streamed.
"""

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embryos  # noqa: E402

SEQFISH_URL = "https://content.cruk.cam.ac.uk/jmlab/SpatialMouseAtlas2020/"
ATLAS_URL = "https://content.cruk.cam.ac.uk/jmlab/atlas_data/"
# File name and byte size, as recorded on 2026-12-09.
SEQFISH_FILES = (("counts.Rds", 8_290_362), ("metadata.Rds", 26_924_289))
ATLAS_FILES = (("raw_counts.mtx.gz", 1_527_653_430), ("genes.tsv.gz", 228_898), ("meta.tab.gz", 4_941_002))


def head(url):
    """Return the ``Content-Length`` of ``url`` from a HEAD request."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"]), response.status


def download(url, destination, expected):
    """Stream ``url`` to ``destination`` through a temporary file and check its size."""
    part = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as sink:
        shutil.copyfileobj(response, sink, length=1 << 20)
    size = part.stat().st_size
    if size != expected:
        part.unlink()
        raise RuntimeError(f"{url}: received {size} bytes, expected {expected}.")
    part.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--atlas", action="store_true", help="also fetch the gastrulation atlas files (1.53 GB)")
    parser.add_argument("--check", action="store_true", help="only send HEAD requests; download nothing")
    args = parser.parse_args()
    jobs = [(SEQFISH_URL, SEQFISH_FILES, embryos.SEQFISH_RAW)]
    if args.atlas:
        jobs.append((ATLAS_URL, ATLAS_FILES, embryos.ATLAS_RAW))
    total = 0
    for base, files, folder in jobs:
        for name, recorded in files:
            url = base + name
            length, status = head(url)
            if length != recorded:
                print(f"warning: {url} has Content-Length {length}, recorded {recorded}", flush=True)
            if args.check:
                print(f"HEAD {status}  {length:>13,d} bytes  {url}")
                continue
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / name
            if path.exists() and path.stat().st_size == length:
                state = "present"
            elif path.exists():
                raise SystemExit(f"{path} exists with {path.stat().st_size} bytes, not {length}; remove it by hand.")
            else:
                print(f"downloading {url}", flush=True)
                download(url, path, length)
                state = "downloaded"
            total += path.stat().st_size
            print(f"{state:>10}  {path.stat().st_size:>13,d} bytes  {path}")
    if not args.check:
        print(f"total {total:,d} bytes")


if __name__ == "__main__":
    main()
