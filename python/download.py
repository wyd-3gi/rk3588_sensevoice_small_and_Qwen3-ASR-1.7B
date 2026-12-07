#!/usr/bin/env python3
"""Download the public checkpoint and official WAVs to an external work directory."""
import argparse
import hashlib
from pathlib import Path
import urllib.request

REVISION = "3847d57b6bdf2dd8875cb1508d2af43d80a16bf7"
WEIGHT_SHA256 = "833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea"


def fetch(url, path):
    if path.exists():
        print(f"Using {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {url}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=120) as source, temporary.open("wb") as output:
            while chunk := source.read(4 * 1024 * 1024):
                output.write(chunk)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    base = f"https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/{REVISION}"
    for name in ("config.yaml", "model.pt", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"):
        fetch(f"{base}/{name}", args.work / "checkpoint" / name)
    digest = hashlib.sha256()
    with (args.work / "checkpoint/model.pt").open("rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError("Checkpoint SHA-256 differs from the validated public checkpoint")
    for language in ("zh", "en", "ja", "ko", "yue"):
        fetch(f"{base}/example/{language}.mp3", args.work / "audio" / f"{language}.mp3")


if __name__ == "__main__":
    main()
