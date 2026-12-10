"""Download DES370K. The archive size is bytes. Energies inside are kcal/mol."""

from __future__ import annotations

from data.download.http_fetch import download, record, zenodo_file
from data.paths import DES370K

RECORD = "5676266"
NAME = "DES370K.zip"


def main() -> None:
    """Download DES370K and write the manifest. The licence file stays in the zip."""
    DES370K.mkdir(parents=True, exist_ok=True)
    url, size = zenodo_file(RECORD, NAME)
    print(f"des370k {size} bytes", flush=True)
    path = download(url, DES370K / NAME, expected_bytes=size)
    manifest = record("des370k", [path])
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
