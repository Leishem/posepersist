"""HTTP download with resume and SHA256 manifests. Sizes are bytes."""

from __future__ import annotations

import csv
import hashlib
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

from data.paths import MANIFESTS, ROOT


def _ssl_context() -> ssl.SSLContext:
    """Return a certificate context. No physical units."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def sha256_file(path: Path) -> str:
    """Return the hex SHA256 of a file. The digest is not a physical unit."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, target: Path, *, expected_bytes: int | None = None) -> Path:
    """Download `url` to `target`, resuming a partial file.

    `expected_bytes` is the published size in bytes. A file of that size is
    left in place. A shorter file is resumed and is not treated as finished.
    The partial file uses a `.part` suffix.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if target.is_file() and expected_bytes is not None and target.stat().st_size == expected_bytes and not partial.is_file():
        return target
    if target.is_file() and expected_bytes is None and not partial.is_file():
        return target
    if target.is_file() and not partial.is_file():
        target.replace(partial)
    ignored_range = 0
    while True:
        existing = partial.stat().st_size if partial.is_file() else 0
        if expected_bytes is not None and existing == expected_bytes:
            partial.replace(target)
            return target
        if expected_bytes is not None and existing > expected_bytes:
            raise RuntimeError(f"{target.name} is {existing} bytes, published size is {expected_bytes}")
        try:
            _stream(url, partial, existing, target.name)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and partial.is_file():
                partial.replace(target)
                return target
            print(f"{target.name} resume after HTTP {exc.code}", flush=True)
            time.sleep(5)
            continue
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            ignored_range += 1
            if ignored_range >= 5:
                raise RuntimeError(f"{target.name} could not resume after {exc}") from exc
            print(f"{target.name} resume after {exc}", flush=True)
            time.sleep(5)
            continue
        size = partial.stat().st_size if partial.is_file() else 0
        if size > existing:
            ignored_range = 0
        if expected_bytes is None or size == expected_bytes:
            if partial.is_file():
                partial.replace(target)
            return target
        if existing and size == existing:
            ignored_range += 1
            if ignored_range >= 3:
                raise RuntimeError(f"{target.name} stayed at {size} bytes")
        print(f"{target.name} ended at {size} of {expected_bytes} bytes", flush=True)
        time.sleep(5)


def _stream(url: str, partial: Path, existing: int, name: str) -> None:
    """Append one HTTP body to `partial`. Sizes are bytes.

    A Range request that comes back as a full 200 does not truncate the
    bytes already on disk.
    """
    request = urllib.request.Request(url)
    if existing:
        request.add_header("Range", f"bytes={existing}-")
    response = urllib.request.urlopen(request, context=_ssl_context(), timeout=120)
    status = getattr(response, "status", 200)
    if existing and status != 206:
        response.close()
        raise urllib.error.URLError(f"server returned {status} for a Range request")
    with response, partial.open("ab" if existing else "wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            existing += len(chunk)
            if existing % (256 << 20) < (1 << 20):
                print(f"{name} {existing} bytes", flush=True)


def write_manifest(dataset: str, rows: list[dict[str, str | int]]) -> Path:
    """Write data/manifests/<dataset>.csv. `bytes` is a file size."""
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    path = MANIFESTS / f"{dataset}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "bytes", "sha256"])
        writer.writeheader()
        for row in rows:
            relative = Path(str(row["file"]))
            try:
                relative = relative.resolve().relative_to(ROOT)
            except ValueError:
                pass
            writer.writerow({"file": str(relative).replace("\\", "/"), "bytes": row["bytes"], "sha256": row["sha256"]})
    return path


def record(dataset: str, paths: list[Path]) -> Path:
    """Hash files and write one manifest. Digests are hexadecimal."""
    rows: list[dict[str, str | int]] = []
    for path in paths:
        print(f"hash {path.name}", flush=True)
        rows.append({"file": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return write_manifest(dataset, rows)


def zenodo_file(record: str, name: str) -> tuple[str, int | None]:
    """Return the download URL and size in bytes for one Zenodo file."""
    import json

    api = f"https://zenodo.org/api/records/{record}"
    with urllib.request.urlopen(urllib.request.Request(api), context=_ssl_context(), timeout=120) as response:
        payload = json.load(response)
    for item in payload.get("files", []):
        if item.get("key") == name:
            link = item.get("links", {}).get("self")
            size = item.get("size")
            if link:
                return str(link), int(size) if size is not None else None
    raise FileNotFoundError(f"{name} is not in Zenodo record {record}")
