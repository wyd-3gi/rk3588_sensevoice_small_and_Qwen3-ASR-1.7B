"""Extract the Qwen3-ASR decoder and prepare the board-side frontend assets."""

import argparse
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_quantized
from safetensors.torch import save_file
from transformers import AutoTokenizer, WhisperFeatureExtractor

FFN = re.compile(r"model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def quantize(weight):
    rows, columns = weight.get_shape()
    if columns % 4:
        raise ValueError("packed W8 matrices require an input width divisible by four")
    codes = np.empty((rows, columns), dtype=np.uint8)
    scales = np.empty((rows, 1), dtype=np.float32)
    for start in range(0, rows, 1024):
        end = min(rows, start + 1024)
        values = weight[start:end].float().numpy()
        scale = np.maximum(np.max(np.abs(values), axis=1, keepdims=True) / 127, 1e-12)
        codes[start:end] = (np.clip(np.rint(values / scale), -127, 127) + 128).astype(np.uint8)
        scales[start:end] = scale
    return codes.view("<i4"), scales, np.array([rows, columns], dtype=np.int64)


def scheme(targets):
    return {
        "targets": sorted(targets),
        "format": "pack-quantized",
        "weights": {"num_bits": 8, "type": "int", "strategy": "channel", "symmetric": True, "dynamic": False},
        "input_activations": {"num_bits": 8, "type": "int", "strategy": "token", "symmetric": True, "dynamic": True},
        "output_activations": None,
    }


def decoder(source, output, precision):
    config = json.loads((source / "config.json").read_text())["thinker_config"]["text_config"]
    config.update(model_type="qwen3", architectures=["Qwen3ForCausalLM"], rope_scaling=None)
    head_dim = config["head_dim"]
    theta = config["rope_theta"]
    config["final_rms_norm_eps"] = config["rms_norm_eps"]
    config["rope_attention_scale"] = 1.0
    config["rope_inv_freq"] = (1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))).tolist()
    weights = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = defaultdict(list)
    for name, shard in weights.items():
        if name.startswith("thinker.model.") or name == "thinker.lm_head.weight":
            by_shard[shard].append(name)
    output.mkdir(parents=True)
    manifest = {}
    groups = defaultdict(list)

    def add_quantized(tensors, module, matrix):
        for suffix, value in zip(("weight_packed", "weight_scale", "weight_shape"), quantize(matrix)):
            tensors[f"{module}.{suffix}"] = value

    for shard, names in sorted(by_shard.items()):
        floating, packed = {}, {}
        with safe_open(source / shard, framework="pt", device="cpu") as reader:
            for original in names:
                name = original.removeprefix("thinker.")
                if precision == "w8a8" and FFN.fullmatch(name):
                    module = name.removesuffix(".weight")
                    add_quantized(packed, module, reader.get_slice(original))
                    groups["ffn"].append(module)
                else:
                    floating[name] = reader.get_tensor(original)
                if precision != "fp16" and name == "model.embed_tokens.weight":
                    add_quantized(packed, "lm_head", reader.get_slice(original))
                    groups["head"].append("lm_head")
            if floating:
                name = f"fp-{shard}"
                save_file(floating, output / name)
                manifest.update(dict.fromkeys(floating, name))
            if packed:
                name = f"w8-{shard}"
                save_quantized(packed, output / name)
                manifest.update(dict.fromkeys(packed, name))
        print(f"{shard}: {len(floating)} floating tensors, {len(packed)} packed tensors", flush=True)

    if precision != "fp16":
        if groups["head"] != ["lm_head"] or not config["tie_word_embeddings"]:
            raise ValueError("expected a tied Qwen3-ASR vocabulary head")
        if precision == "w8a8" and len(groups["ffn"]) != 3 * config["num_hidden_layers"]:
            raise ValueError("incomplete FFN quantization")
        config["tie_word_embeddings"] = False
        config["quantization_config"] = {
            "quant_method": "compressed-tensors", "quantization_status": "compressed",
            "format": "pack-quantized", "ignore": [],
            "config_groups": {name: scheme(targets) for name, targets in groups.items()},
        }
    write_json(output / "config.json", config)
    write_json(output / "model.safetensors.index.json", {"weight_map": manifest})


def frontend(source, output):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    extractor = WhisperFeatureExtractor.from_pretrained(source, local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(output / "tokenizer.json"))
    extractor.mel_filters.astype("<f4").tofile(output / "mel_filters.f32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original Torch checkpoint directory")
    parser.add_argument("output", type=Path, help="new decoder model directory")
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--precision", choices=("fp16", "w8-head", "w8a8"), default="fp16")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("decoder output directory must be new")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.assets.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qwen-decoder-", dir=args.output.parent) as stage:
        model = Path(stage) / "model"
        decoder(args.source, model, args.precision)
        with tempfile.TemporaryDirectory(prefix=".qwen-frontend-", dir=args.assets.parent) as assets_stage:
            assets = Path(assets_stage) / "assets"
            frontend(args.source, assets)
            args.assets.mkdir(exist_ok=True)
            for file in assets.iterdir():
                file.replace(args.assets / file.name)
        model.rename(args.output)


if __name__ == "__main__":
    main()
