"""Download pinned public Qwen3-ASR assets to an external workspace."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

ENCODER_REPO = "happyme531/Qwen3-ASR-1.7B-RKLLM"
ENCODER_REVISION = "b70ae8e8d4f76d8ceb203285d5716183eb888da8"
TORCH_REPO = "Qwen/Qwen3-ASR-1.7B"
TORCH_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
CHECKSUMS = {
    "rknn/audio_encoder.rknn": "bdf3c0ae8f3921061115747cc0bff82011c6444083d8e48fcea5b219a3af62a0",
    "model-00001-of-00002.safetensors": "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
    "model-00002-of-00002.safetensors": "6e0b9d9e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
}


def download(repo, revision, names, directory):
    for name in names:
        file = Path(hf_hub_download(repo, name, revision=revision, local_dir=directory))
        if name in CHECKSUMS:
            digest = hashlib.sha256()
            with file.open("rb") as handle:
                for block in iter(lambda: handle.read(4 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != CHECKSUMS[name]:
                raise ValueError(f"SHA-256 mismatch for {file}")
        print(file, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    download(TORCH_REPO, TORCH_REVISION, [
        "config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors", "preprocessor_config.json",
        "tokenizer_config.json", "vocab.json", "merges.txt",
    ], args.workspace / "torch")
    download(ENCODER_REPO, ENCODER_REVISION, ["rknn/audio_encoder.rknn", "long_test.wav"],
             args.workspace / "published")


if __name__ == "__main__":
    main()
