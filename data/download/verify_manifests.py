"""Hash every manifest file again and compare it with the recorded digest.

File sizes are bytes. Digests are hexadecimal SHA256. A mismatch is recorded
and does not rewrite the manifest.
"""

from __future__ import annotations

import csv
import json

from data.download.http_fetch import sha256_file
from data.paths import MANIFESTS, ROOT


def main() -> None:
    """Write runs/phase1/checksum_rerun.json. One row per manifest file."""
    destination = ROOT / "runs" / "phase1" / "checksum_rerun.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, int, str]] = []
    for manifest in sorted(MANIFESTS.glob("*.csv")):
        with manifest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                jobs.append((manifest.stem, row["file"], int(row["bytes"]), row["sha256"]))
    jobs.sort(key=lambda item: item[2])
    results: list[dict[str, object]] = []
    for dataset, relative, expected_bytes, expected_hash in jobs:
        path = ROOT / relative
        actual_bytes = path.stat().st_size if path.is_file() else -1
        actual_hash = sha256_file(path) if path.is_file() else ""
        results.append(
            {
                "dataset": dataset,
                "file": relative,
                "bytes": actual_bytes,
                "expected_bytes": expected_bytes,
                "sha256": actual_hash,
                "match": actual_bytes == expected_bytes and actual_hash == expected_hash,
            }
        )
        destination.write_text(json.dumps(results), encoding="utf-8")
        print(relative, results[-1]["match"], flush=True)
    print(destination, all(bool(row["match"]) for row in results), flush=True)


if __name__ == "__main__":
    main()
