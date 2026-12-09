"""Download the NHANES wrist-accelerometry source files.

Goal
    Fetch the four public NHANES components used by the wrist application
    for the 2011-2012 (suffix G) and 2013-2014 (suffix H) cycles: monitor
    header (PAXHD), hourly monitor summaries (PAXHR), demographics (DEMO),
    and body measures (BMX). Eight SAS transport (.xpt) files in total.

Major steps
    1. For each cycle and component, build the CDC URL
       https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<NAME>_<G|H>.xpt.
    2. Skip files already present; otherwise download to a temporary
       ``.part`` file, check the SAS transport header, and rename.
    3. Print the byte size of every file.

Command (from the repository root)
    python nhanes/01_download.py [--raw-dir DIR]

Defaults
    ``--raw-dir data/nhanes/raw`` (git-ignored); files are written to
    ``<raw-dir>/2011-2012/`` and ``<raw-dir>/2013-2014/``. No file is
    overwritten.

Cost (measured on a laptop, December 2026)
    26 s on a fast connection, dominated by the two PAXHR files; peak
    memory 82 MB (streamed); disk 285,342,640 bytes (272 MiB).
"""

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrist  # noqa: E402

XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"


def download(url, destination):
    """Stream ``url`` to ``destination`` through a temporary file."""
    part = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as sink:
        shutil.copyfileobj(response, sink, length=1 << 20)
    with part.open("rb") as source:
        if source.read(len(XPT_MAGIC)) != XPT_MAGIC:
            part.unlink()
            raise RuntimeError(f"{url} did not return a SAS transport file.")
    part.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="destination directory (default: data/nhanes/raw)")
    args = parser.parse_args()
    raw = args.raw_dir or wrist.default_raw_dir()
    total = 0
    for cycle, files in wrist.source_files(raw).items():
        suffix = wrist.CYCLES[cycle]
        for name, path in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = wrist.URL.format(year=wrist.CYCLE_YEAR[suffix], name=name,
                                   suffix=suffix, ext="xpt")
            if path.exists():
                status = "present"
            else:
                print(f"downloading {url}", flush=True)
                download(url, path)
                status = "downloaded"
            size = path.stat().st_size
            total += size
            print(f"{status:>10}  {size:>12,d} bytes  {path}")
    print(f"total {total:,d} bytes ({total / 2**20:.1f} MiB) in {raw}")


if __name__ == "__main__":
    main()
