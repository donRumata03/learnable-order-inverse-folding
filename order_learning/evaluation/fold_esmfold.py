"""Optional ESMFold helper.

This script intentionally has no hard dependency on ESM. Install ESMFold in
the active environment before using it.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fold FASTA sequences with ESMFold if installed.")
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        import esm  # noqa: F401
    except Exception as exc:
        raise SystemExit(f"ESMFold is not installed in this environment: {exc}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    raise SystemExit("ESMFold execution hook is intentionally minimal; plug in local ESMFold batch runner here.")


if __name__ == "__main__":
    main()
