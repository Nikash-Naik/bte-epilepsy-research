"""Download SeizeIT2 EEG EDFs for chosen patients from OpenNeuro's public S3 bucket.

Usage: python scripts/download_edfs.py 120 091 090 ...
Each file is checked against the SHA256 in the annotation clone's git-annex key, so a
truncated or corrupted download is caught. Files already present and valid are skipped.
EDFs go to ~/algoverse research/data/ (outside the repo; never committed).
"""
import hashlib
import os
import re
import sys
import urllib.request
from pathlib import Path

ANNOT = Path.home() / "algoverse research" / "ds005873"
OUT = Path.home() / "algoverse research" / "data" / "ds005873"
S3 = "https://s3.amazonaws.com/openneuro.org/ds005873"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(patients: list[str]) -> None:
    for p in patients:
        for link in sorted(ANNOT.glob(f"sub-{p}/ses-*/eeg/*_eeg.edf")):
            rel = link.relative_to(ANNOT)
            expected = re.search(r"SHA256E-s\d+--([0-9a-f]{64})", os.readlink(link)).group(1)
            dest = OUT / rel
            if dest.exists() and sha256(dest) == expected:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(f"{S3}/{rel.as_posix()}", tmp)
            if sha256(tmp) != expected:
                tmp.unlink()
                print(f"CHECKSUM MISMATCH {rel}", flush=True)
                continue
            tmp.rename(dest)
            print(f"ok {rel}", flush=True)
        print(f"done sub-{p}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
