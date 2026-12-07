# Third-party notices

`python/model.py` is adapted from [FunASR SenseVoice](https://github.com/modelscope/FunASR/blob/main/funasr/models/sense_voice/model.py) and the Rockchip SenseVoice ONNX example, under Apache License 2.0 (included as `LICENSE-APACHE-2.0`). The adaptation supports export for this demo.

The C API declarations in `include/rknn_api.h` originate from the Rockchip RKNN SDK; retain its file notices. RKNN Toolkit and Runtime are supplied separately under their own terms.

The publicly downloaded [SenseVoiceSmall weights](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) have their own model license. [kaldi-native-fbank](https://github.com/csukuangfj/kaldi-native-fbank), fetched separately from a pinned public RKNN Model Zoo revision, uses Apache License 2.0. Neither weights nor third-party compiled libraries are included in this source demo.
