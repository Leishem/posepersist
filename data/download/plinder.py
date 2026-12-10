"""Download the PLINDER 2024-06/v2 index. File sizes are bytes.

BindingDB and ChEMBL affinity tables are not requested. Columns that still
name an affinity are dropped when a table is loaded.
"""

from __future__ import annotations

import urllib.error

from data.download.http_fetch import download, record
from data.paths import PLINDER

BASES = (
    "https://plinderdata.org/2024-06/v2",
    "https://storage.googleapis.com/plinder/2024-06/v2",
    "https://cameo3d.org/plinder/2024-06/v2",
)
TABLES = (
    "manifest.jsonl.gz",
    "index/annotation_table.parquet",
    "splits/split.parquet",
    "fingerprints/ligands_per_system.parquet",
)
EXPECTED_BYTES = {
    "manifest.jsonl.gz": 207150,
    "index/annotation_table.parquet": 1018256581,
    "splits/split.parquet": 10651188,
    "fingerprints/ligands_per_system.parquet": 34540463,
}
SKIPPED = (
    "index/ligand_affinity.parquet",
    "index/bindingdb.parquet",
    "index/chembl.parquet",
)


def main() -> None:
    """Download the index tables that exist and write the manifest."""
    saved = []
    for relative in TABLES:
        target = PLINDER / relative
        for base in BASES:
            url = f"{base}/{relative}"
            try:
                print(f"plinder {relative} {base}", flush=True)
                saved.append(download(url, target, expected_bytes=EXPECTED_BYTES.get(relative)))
                break
            except urllib.error.HTTPError as exc:
                print(f"skip {relative} HTTP {exc.code} {base}", flush=True)
    if not saved:
        print("PLINDER 2024-06/v2 is not readable from this machine (HTTP 403 on the public bucket).", flush=True)
        return
    manifest = record("plinder", saved)
    print("skipped affinity tables:", ", ".join(SKIPPED), flush=True)
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
