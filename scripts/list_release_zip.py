#!/usr/bin/env python3
"""Table of contents of the LumbarDISC release zip (RSNA MIRA), without downloading it.

Hidden-test plan (docs/rsna_hidden_test_plan.md), checklist under "Data". Allowed before
the PI signs the plan: only the zip's central directory is read (file names and sizes,
over HTTP range requests, a few tens of MB of a ~30 GB file). No member file is opened,
extracted or downloaded: no image, no label, no CSV contents.

    LUMBARDISC_URL=... python scripts/list_release_zip.py --out OUT_DIR [--train-csv train.csv]

The URL is a presigned S3 link, i.e. a credential: it is read from the environment only,
never from the command line, and never printed or written to any output.

Writes to OUT_DIR:
  zip_listing.csv         every member: name, size, compressed size, is_dir
  studies_by_folder.csv   per folder that holds study folders of DICOM files: number of
                          studies and DICOM files, and how many studies are in train.csv
  other_files.csv         every member that is not a DICOM file (names and sizes only)
  new_study_ids.csv       study IDs in the release that are not in train.csv
  summary.json, run_info.json

Checks (reported for the PI, nothing fails on them except an unreadable listing):
  1. candidate label files: non-DICOM files whose names suggest test labels. Whether they
     really hold test labels is confirmed only after the plan is signed;
  2. how many release studies are not in train.csv (the plan expects 272 + 444 = 716);
  3. overlap: studies in a test-looking folder that are also in train.csv.
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pahs_lumbarai.config import file_sha256, log_run  # noqa: E402

URL_ENV = "LUMBARDISC_URL"
EXPECTED_HIDDEN_TEST = 272 + 444
LABEL_WORDS = re.compile(r"test|label|grade|severity|annotation|coordinate", re.I)
STUDY_PART = re.compile(r"^\d{5,12}$")


class RangeFile(io.RawIOBase):
    """Seekable read-only file over a fetch(start, end_inclusive) -> bytes function."""

    def __init__(self, fetch, size):
        self._fetch, self._size, self._pos = fetch, size, 0
        self.n_requests = 0
        self.bytes_read = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, b):
        if self._pos >= self._size or len(b) == 0:
            return 0
        end = min(self._pos + len(b), self._size) - 1
        data = self._fetch(self._pos, end)
        n = len(data)
        b[:n] = data
        self._pos += n
        self.n_requests += 1
        self.bytes_read += n
        return n


def http_fetcher(url):
    """fetch(start, end) and total size for a URL that supports Range. Errors never show the URL."""
    def get(start, end):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"server ignored the Range request (HTTP {r.status})")
                return r.read(), r.headers.get("Content-Range", "")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code} from the release link (expired or wrong?)") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"could not reach the release link: {e.reason}") from None

    _, cr = get(0, 0)
    size = int(cr.rsplit("/", 1)[1])
    return (lambda s, e: get(s, e)[0]), size


def read_infos(fetch, size, buffer_size=8 << 20):
    """Member list from the central directory; no member data is read."""
    raw = RangeFile(fetch, size)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=buffer_size)) as z:
        return z.infolist(), raw


def study_of(name):
    """(folder, study_id) for a DICOM member, the study being the first all-digit path part."""
    parts = name.split("/")
    for i, p in enumerate(parts[:-1]):
        if STUDY_PART.match(p):
            return "/".join(parts[:i]) or ".", p
    return None


def is_dicom(name):
    return name.lower().endswith(".dcm")


def summarise(infos, train_ids):
    listing, other = [], []
    studies = defaultdict(set)
    dicoms = defaultdict(int)
    for zi in infos:
        listing.append({"name": zi.filename, "size": zi.file_size,
                        "compressed_size": zi.compress_size, "is_dir": zi.is_dir()})
        if zi.is_dir():
            continue
        if is_dicom(zi.filename):
            s = study_of(zi.filename)
            if s:
                studies[s[0]].add(s[1])
                dicoms[s[0]] += 1
                continue
        other.append({"name": zi.filename, "size": zi.file_size,
                      "label_like_name": bool(LABEL_WORDS.search(zi.filename))})
    by_folder = []
    for folder in sorted(studies):
        ids = studies[folder]
        n_in = len(ids & train_ids) if train_ids is not None else None
        by_folder.append({"folder": folder, "n_studies": len(ids), "n_dicom": dicoms[folder],
                          "n_in_train_csv": n_in,
                          "n_not_in_train_csv": (len(ids) - n_in) if n_in is not None else None})
    all_ids = set().union(*studies.values()) if studies else set()
    new_ids = sorted(all_ids - train_ids) if train_ids is not None else None
    overlap = {}
    if train_ids is not None:
        for folder, ids in studies.items():
            if re.search(r"test", folder, re.I) and ids & train_ids:
                overlap[folder] = sorted(ids & train_ids)
    summary = {
        "n_members": len(listing),
        "n_dicom": sum(dicoms.values()),
        "n_studies": len(all_ids),
        "n_other_files": len(other),
        "candidate_label_files": [o["name"] for o in other if o["label_like_name"]],
        "n_studies_not_in_train_csv": len(new_ids) if new_ids is not None else None,
        "expected_hidden_test_studies": EXPECTED_HIDDEN_TEST,
        "test_folder_studies_in_train_csv": overlap,
    }
    return listing, by_folder, other, new_ids, summary


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-csv", help="competition train.csv, for the overlap check")
    a = ap.parse_args(argv)

    url = os.environ.get(URL_ENV)
    if not url:
        sys.exit(f"set {URL_ENV} (a Kaggle secret on Kaggle); the link is never passed on the command line")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ids = None
    if a.train_csv:
        with open(a.train_csv) as f:
            train_ids = {r["study_id"] for r in csv.DictReader(f)}

    fetch, size = http_fetcher(url)
    infos, raw = read_infos(fetch, size)

    listing, by_folder, other, new_ids, summary = summarise(infos, train_ids)
    summary.update({"zip_bytes": size, "http_requests": raw.n_requests,
                    "bytes_downloaded": raw.bytes_read,
                    "train_csv_studies": len(train_ids) if train_ids is not None else None})

    write_csv(out / "zip_listing.csv", listing, ["name", "size", "compressed_size", "is_dir"])
    write_csv(out / "studies_by_folder.csv", by_folder,
              ["folder", "n_studies", "n_dicom", "n_in_train_csv", "n_not_in_train_csv"])
    write_csv(out / "other_files.csv", other, ["name", "size", "label_like_name"])
    if new_ids is not None:
        write_csv(out / "new_study_ids.csv", [{"study_id": s} for s in new_ids], ["study_id"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log_run(out, {"script": "list_release_zip", "train_csv": a.train_csv},
            extra={"train_csv_sha256": file_sha256(a.train_csv) if a.train_csv else None})

    for fn in out.iterdir():  # the link must never reach an output file
        if fn.is_file() and "X-Amz-Signature" in fn.read_text(errors="ignore"):
            fn.unlink()
            sys.exit(f"{fn.name} contained the link; deleted. Nothing else written is affected.")

    print(f"zip {size / 1e9:.1f} GB; read {raw.bytes_read / 1e6:.1f} MB in {raw.n_requests} requests")
    print(f"{summary['n_members']} members, {summary['n_dicom']} DICOM files, "
          f"{summary['n_studies']} studies, {summary['n_other_files']} other files")
    for r in by_folder:
        print(f"  {r['folder']}: {r['n_studies']} studies, {r['n_dicom']} DICOM"
              + (f", {r['n_in_train_csv']} in train.csv" if r["n_in_train_csv"] is not None else ""))
    print("other files:")
    for o in other:
        print(f"  {'*' if o['label_like_name'] else ' '} {o['name']} ({o['size']:,} bytes)")
    print("(* = name suggests labels; contents not read)")
    if new_ids is not None:
        print(f"studies not in train.csv: {len(new_ids)} (plan expects {EXPECTED_HIDDEN_TEST})")
        print(f"test-folder studies also in train.csv: "
              f"{sum(map(len, summary['test_folder_studies_in_train_csv'].values()))}")
    print("LISTING DONE (no member file opened)")


if __name__ == "__main__":
    main()
