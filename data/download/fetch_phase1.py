"""Download the Phase 1 archives in order. Sizes are bytes.

MISATO MD.hdf5 is last because it is about 133 GB. Splinter is not fetched.
"""

from __future__ import annotations

from data.download.des5m import main as des5m
from data.download.des370k import main as des370k
from data.download.misato import main as misato
from data.download.plinder import main as plinder
from data.download.posebusters import main as posebusters


def main() -> None:
    """Fetch PoseBusters, PLINDER, DES370K, DES5M, then MISATO."""
    posebusters()
    plinder()
    des370k()
    des5m()
    misato()


if __name__ == "__main__":
    main()
