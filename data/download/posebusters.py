"""Checksum the PoseBusters archive and list the benchmark IDs.

The archive README states 428 benchmark cases. The phase table's 308 is a
different published summary of the same Zenodo record. This script keeps the
author list in the archive.

The zip is Zenodo 8278563, already stored under data/raw when Phase 0 ran.
No affinity table is read.
"""

from __future__ import annotations

import zipfile

from data.download.http_fetch import download, sha256_file, write_manifest, zenodo_file
from data.paths import POSEBUSTERS, RAW, ROOT

RECORD = "8278563"
ARCHIVE_NAME = "posebusters_paper_data.zip"
ID_FILE = "posebusters_benchmark_set_ids.txt"


def _archive() -> zipfile.ZipFile:
    """Open the local archive, downloading it when it is absent."""
    local = RAW / ARCHIVE_NAME
    if not local.is_file():
        POSEBUSTERS.mkdir(parents=True, exist_ok=True)
        url, size = zenodo_file(RECORD, ARCHIVE_NAME)
        download(url, local, expected_bytes=size)
    return zipfile.ZipFile(local)


def benchmark_ids() -> list[str]:
    """Return the frozen PoseBusters benchmark IDs. No physical units."""
    with _archive() as archive:
        text = archive.read(ID_FILE).decode()
    return [line.strip() for line in text.splitlines() if line.strip()]


def main() -> None:
    """Write the ID list and the archive manifest."""
    POSEBUSTERS.mkdir(parents=True, exist_ok=True)
    ids = benchmark_ids()
    id_path = POSEBUSTERS / "benchmark_ids.txt"
    id_path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    archive = RAW / ARCHIVE_NAME
    rows = [
        {"file": str(archive), "bytes": archive.stat().st_size, "sha256": sha256_file(archive)},
        {"file": str(id_path), "bytes": id_path.stat().st_size, "sha256": sha256_file(id_path)},
    ]
    manifest = write_manifest("posebusters", rows)
    print(f"{len(ids)} ids", manifest.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
