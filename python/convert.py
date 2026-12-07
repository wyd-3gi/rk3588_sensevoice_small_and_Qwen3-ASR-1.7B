#!/usr/bin/env python3
"""Convert a static SenseVoiceSmall ONNX encoder with RKNN Toolkit2."""
import argparse
from pathlib import Path
import tempfile
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    source, output = args.onnx.resolve(strict=True), args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    from rknn.api import RKNN
    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="sensevoice-", dir=output.parent) as scratch:
        os.chdir(scratch)
        model = RKNN(verbose=args.verbose)
        try:
            for operation, keywords in (
                ("config", dict(target_platform="rk3588", optimization_level=3)),
                ("load_onnx", dict(model=str(source))),
                ("build", dict(do_quantization=False)),
                ("export_rknn", dict(export_path=str(Path(scratch)/"model.rknn"))),
            ):
                result = getattr(model, operation)(**keywords)
                if result:
                    raise RuntimeError(f"{operation} failed: {result}")
        finally:
            model.release()
            os.chdir(original)
        os.replace(Path(scratch)/"model.rknn",output)
    print(f"Converted {output}",flush=True)


if __name__ == "__main__":
    main()
