"""Download MISATO MD and QM files. Sizes from Zenodo are bytes.

The published train, val, and test lists are an inventory of PDB codes only.
They are not the project splits. Affinity values are not downloaded.
Densities and MD restart archives are omitted: frame coordinates and atom
tables live in MD.hdf5, and the QM labels live in QM.hdf5.
"""

from __future__ import annotations

from data.download.http_fetch import download, record, zenodo_file
from data.paths import MISATO

RECORD = "7711953"
FILES = ("MD.hdf5", "QM.hdf5", "train_MD.txt", "val_MD.txt", "test_MD.txt")


def main() -> None:
    """Download the MISATO files and write the manifest."""
    MISATO.mkdir(parents=True, exist_ok=True)
    saved = []
    for name in FILES:
        url, size = zenodo_file(RECORD, name)
        print(f"misato {name} {size} bytes", flush=True)
        saved.append(download(url, MISATO / name, expected_bytes=size))
    manifest = record("misato", saved)
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
