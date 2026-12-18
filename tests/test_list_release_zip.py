"""scripts/list_release_zip.py: the listing reads the central directory only."""
import io
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import list_release_zip as L  # noqa: E402


def make_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for folder, sid in [("rel/train_images", "4003253"), ("rel/train_images", "4646740"),
                            ("rel/test_images", "8785691"), ("rel/test_images", "4646740")]:
            for k in range(3):
                z.writestr(f"{folder}/{sid}/55{k}/{k}.dcm", os.urandom(200_000))
        z.writestr("rel/test_labels.csv", b"secret,labels\n" * 1000)
        z.writestr("rel/readme.txt", b"hello")
    return buf.getvalue()


def fetcher(data, seen):
    def fetch(s, e):
        seen.append((s, e))
        return data[s:e + 1]
    return fetch


def test_listing_reads_only_the_directory():
    data = make_zip()
    seen = []
    infos, raw = L.read_infos(fetcher(data, seen), len(data), buffer_size=4096)
    assert len(infos) == 14
    # no requested range touches any member's data
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        spans = []
        for zi in z.infolist():
            start = zi.header_offset + 30 + len(zi.filename.encode()) + len(zi.extra)
            spans.append((start, start + zi.compress_size - 1))
    for s, e in seen:
        for a, b in spans:
            assert e < a or s > b, "a member's data was read"
    assert raw.bytes_read < 20_000 < len(data)


def test_summary_counts_and_overlap():
    data = make_zip()
    infos, _ = L.read_infos(fetcher(data, []), len(data), buffer_size=4096)
    listing, by_folder, other, new_ids, summary = L.summarise(infos, {"4003253", "4646740"})
    folders = {r["folder"]: r for r in by_folder}
    assert folders["rel/train_images"]["n_studies"] == 2
    assert folders["rel/test_images"]["n_in_train_csv"] == 1
    assert new_ids == ["8785691"]
    assert summary["candidate_label_files"] == ["rel/test_labels.csv"]
    assert summary["test_folder_studies_in_train_csv"] == {"rel/test_images": ["4646740"]}
    assert {o["name"] for o in other} == {"rel/test_labels.csv", "rel/readme.txt"}


def test_no_train_csv():
    data = make_zip()
    infos, _ = L.read_infos(fetcher(data, []), len(data), buffer_size=4096)
    _, by_folder, _, new_ids, summary = L.summarise(infos, None)
    assert new_ids is None and summary["n_studies"] == 3
    assert all(r["n_in_train_csv"] is None for r in by_folder)
