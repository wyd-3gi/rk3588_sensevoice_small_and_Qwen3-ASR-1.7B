# Third-party notices

`python/model.py` is adapted from [FunASR SenseVoice](https://github.com/modelscope/FunASR/blob/main/funasr/models/sense_voice/model.py) and the Rockchip SenseVoice ONNX example, under Apache License 2.0 (included as `LICENSE-APACHE-2.0`). The adaptation supports export for this demo.

The C API declarations in `include/rknn_api.h` originate from the Rockchip RKNN SDK; retain its file notices. The RKNN Toolkit wheel and platform runtime libraries in the `2.5.1/` directory are subject to Rockchip's applicable terms.

The publicly downloaded [SenseVoiceSmall weights](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) have their own model license. [kaldi-native-fbank](https://github.com/csukuangfj/kaldi-native-fbank), fetched separately from a pinned public RKNN Model Zoo revision, uses Apache License 2.0.

The Qwen3-ASR decoder is shipped as source in `third_party/open_rknpu2_lm_infer/`. The decoder is based on [open_rknpu2_lm_infer](https://github.com/happyme531/open_rknpu2_lm_infer) revision `ebdc09671a3bce1fb19e638e9435d6188a947192` and uses native operators based on [rknpu2_matmul_open](https://github.com/happyme531/rknpu2_matmul_open) revision `b5133bb0ec6e630bc1a8688701e517d43c785a9b`. This demo adds Qwen3-ASR embeddings, projection, and decoding to that source distribution. The decoder and its adaptations retain the [AGPL-3.0-only license](third_party/open_rknpu2_lm_infer/LICENSE) and [dependency notices](third_party/open_rknpu2_lm_infer/THIRD_PARTY_NOTICES.md). The [native operator notices](third_party/open_rknpu2_lm_infer/native/rk_npu_matmul/THIRD_PARTY_NOTICES.md) accompany the vendored MatMul sources.

The native Qwen3-ASR frontend uses [PocketFFT](https://github.com/mreineck/pocketfft) and [JSON for Modern C++](https://github.com/nlohmann/json) from [RKNN3 Model Zoo revision ebc8b019](https://github.com/airockchip/rknn3-model-zoo/tree/ebc8b01965cd7cf337434af93b4da7797b694dd0). The license notices are included under `third_party/pocketfft/` and `third_party/json/`.

The model preparation scripts download [Qwen's original checkpoint](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) and the [published RKNN audio encoder](https://huggingface.co/happyme531/Qwen3-ASR-1.7B-RKLLM) under the terms of their respective repositories. Model weights and sample audio are generated or downloaded outside this repository.
