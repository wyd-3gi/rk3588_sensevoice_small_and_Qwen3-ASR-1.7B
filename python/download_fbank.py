#!/usr/bin/env python3
"""Fetch the exact public Model Zoo fbank dependency used for board validation."""
import argparse
import hashlib
import json
from pathlib import Path
from download import fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("fbank-manifest.json").read_text())
    base = ("https://raw.githubusercontent.com/airockchip/rknn_model_zoo/"
            + manifest["revision"] + "/3rdparty/kaldi_native_fbank")
    for name, expected in manifest["files"].items():
        path = args.output / name
        fetch(f"{base}/{name}", path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"fbank SHA-256 mismatch: {name}: {actual}")
    print(f"Verified fbank dependency in {args.output}")


if __name__ == "__main__":
    main()
