#!/usr/bin/env python3
"""Create vocabulary, prompt embeddings and CMVN metadata from public weights."""
import argparse
import json
from pathlib import Path
import numpy as np
import sentencepiece as spm
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [line.split()[3:-1] for line in (args.checkpoint / "am.mvn").read_text().splitlines()
            if line.startswith("<LearnRateCoef>")]
    if len(rows) != 2 or any(len(row) != 560 for row in rows):
        raise ValueError("Expected 560-channel CMVN mean and scale")
    weights = torch.load(args.checkpoint / "model.pt", map_location="cpu", weights_only=True)
    embedding = weights["embed.weight"].numpy()
    if embedding.shape != (16, 560):
        raise ValueError(f"Unexpected embedding shape: {embedding.shape}")
    np.save(args.output / "embedding_matrix.npy", embedding)
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.checkpoint / "chn_jpn_yue_eng_ko_spectok.bpe.model"))
    if tokenizer.vocab_size() != 25055:
        raise ValueError("Unexpected vocabulary size")
    (args.output / "tokens.txt").write_text("".join(
        f"{tokenizer.id_to_piece(i)} {i}\n" for i in range(tokenizer.vocab_size())), encoding="utf-8")
    metadata = dict(lfr_window_size=7, lfr_window_shift=6, normalize_samples=0,
                    neg_mean=",".join(rows[0]), inv_stddev=",".join(rows[1]),
                    model_type="sense_voice_ctc", version="2", model_author="iic",
                    maintainer="k2-fsa", vocab_size=25055, comment="iic/SenseVoiceSmall",
                    lang_auto=0, lang_zh=3, lang_en=4, lang_yue=7, lang_ja=11, lang_ko=12,
                    lang_nospeech=13, with_itn=14, without_itn=15,
                    url="https://huggingface.co/FunAudioLLM/SenseVoiceSmall")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared assets in {args.output}")


if __name__ == "__main__":
    main()
