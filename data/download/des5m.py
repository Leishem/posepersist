"""Download DES5M. The Zenodo object is DESS5M.zip. Size is bytes."""

from __future__ import annotations

from data.download.http_fetch import download, record, zenodo_file
from data.paths import DES5M

RECORD = "5706002"
NAME = "DESS5M.zip"


def main() -> None:
    """Download DES5M and write the manifest. Energies in the archive are kcal/mol."""
    DES5M.mkdir(parents=True, exist_ok=True)
    url, size = zenodo_file(RECORD, NAME)
    print(f"des5m {size} bytes", flush=True)
    path = download(url, DES5M / NAME, expected_bytes=size)
    manifest = record("des5m", [path])
    print(manifest, flush=True)


if __name__ == "__main__":
    main()
