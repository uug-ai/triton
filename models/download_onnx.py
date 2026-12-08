#!/usr/bin/env python3
"""Download a published ONNX model and check its SHA-256.

For models we don't export ourselves (e.g. hub-anpr's plate detector from
open-image-models): the pinned hash makes the models image reproducible and
fails the build if the upstream file ever changes.

Usage:
    python download_onnx.py URL SHA256 DEST.onnx
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    url, want, dest = sys.argv[1], sys.argv[2].lower(), Path(sys.argv[3])
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise SystemExit(f"{url}: SHA-256 {got}, expected {want}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"Wrote {dest} ({len(data)} bytes, SHA-256 verified)")


if __name__ == "__main__":
    main()
