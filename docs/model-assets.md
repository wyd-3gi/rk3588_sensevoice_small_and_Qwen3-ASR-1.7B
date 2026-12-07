# 主机资产准备与模型转换

本页命令在转换主机上执行。准备好模型和运行资产后，按 [部署说明](../README.md) 编译和运行板端程序。

## 1. SenseVoiceSmall

### 1.1 主机环境

已验证：Linux x86_64、Python 3.10、PyTorch CPU 2.8.0、FunASR 1.0.30、NumPy 1.26.4、ONNX 1.18.0、ONNX Runtime 1.20.1、kaldi-native-fbank 1.19.2、soundfile 0.12.1、PyYAML 6.0.2。导出与转换可使用两个 Python 环境，按所交付 wheel 的 Python ABI 选择转换环境。

以下命令在本仓库根目录执行。下面的 wheel 对应 Linux x86_64 和 Python 3.8。

```bash
python3.10 -m venv ../sensevoice-export-env
PYTHON=../sensevoice-export-env/bin/python
"$PYTHON" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$PYTHON" -m pip install -r requirements-export.txt

python3.8 -m venv ../sensevoice-convert-env
RKNN_PYTHON=../sensevoice-convert-env/bin/python
"$RKNN_PYTHON" -m pip install 2.5.1/rknn_toolkit2-*.whl
WORK=$(realpath -m ../sensevoice-work)
mkdir -p "$WORK"/{models,assets,inputs,logs,build,audio,deps}
```

主机需要 FFmpeg 将样本转为 16 kHz 单声道 PCM16 WAV。

### 1.2 下载公开权重与官方样本

下载脚本会获取固定版本的模型和五语官方样本，并校验权重。权重也可手动下载。 [Hugging Face](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) · [ModelScope](https://modelscope.cn/models/iic/SenseVoiceSmall)

```bash
"$PYTHON" python/download.py "$WORK"
for lang in zh en ja ko yue; do
  ffmpeg -y -i "$WORK/audio/$lang.mp3" -ar 16000 -ac 1 -c:a pcm_s16le \
    "$WORK/audio/official_$lang.wav"
done
"$PYTHON" python/prepare_assets.py "$WORK/checkpoint" "$WORK/assets"
"$PYTHON" python/prepare_frontend.py "$WORK/assets/metadata.json" \
  "$WORK/assets/embedding_matrix.npy" "$WORK/assets/frontend.bin"
```

下载包括 `config.yaml`、`model.pt`、`am.mvn`、SentencePiece 词表和五个官方样本。`prepare_assets.py` 从 checkpoint 提取提示 embedding、CMVN 和 token 表。网络不可达时，可从上述公开来源下载相同文件放到 `$WORK/checkpoint/` 后执行资产生成。

### 1.3 Torch → ONNX → RKNN

先准备实际音频特征，再导出固定规格。所有脚本均来自本仓库。

```bash
"$PYTHON" python/prepare_inputs.py "$WORK/assets/metadata.json" \
  "$WORK/assets" "$WORK/inputs" "$WORK/audio/official_zh.wav"
"$PYTHON" python/export.py "$WORK/checkpoint" \
  "$WORK/models/sensevoice-native.onnx" --metadata "$WORK/assets/metadata.json" \
  --input "$WORK/inputs/official_zh/input.npy" --native-logits
"$RKNN_PYTHON" python/convert.py "$WORK/models/sensevoice-native.onnx" \
  "$WORK/models/sensevoice-fp16.rknn" > "$WORK/logs/convert.log" 2>&1
```

导出生成 ONNX（opset 13），转换生成可在 RK3588 上运行的 FP16 RKNN 模型。导出时会自动比较 Torch 与 ONNX 的预测。验证结果写入 ONNX 同目录下的 `.validation.json`。

### 1.4 获取 fbank 库

下载脚本从固定 RKNN Model Zoo 版本提取头文件与 Linux AArch64 静态库，并校验 SHA-256。

```bash
"$PYTHON" python/download_fbank.py "$WORK/deps/kaldi_native_fbank"
```

### 1.5 检查识别结果

主机生成同一前处理下的 FP32 ONNX 参考：

```bash
"$PYTHON" python/prepare_inputs.py "$WORK/assets/metadata.json" "$WORK/assets" \
  "$WORK/inputs" "$WORK/audio/official_zh.wav" \
  --reference-model "$WORK/models/sensevoice-native.onnx"
```

将 `$WORK/inputs/official_zh/` 中的 `input.f32` 和 `mask.u8` 复制到板端 SenseVoice 部署目录，并在该目录运行 `sensevoice_bench`。

```bash
LD_LIBRARY_PATH=./lib RKNN_LOG_LEVEL=1 taskset -c 4-7 ./sensevoice_bench sensevoice-fp16.rknn \
  input.f32 mask.u8 actual.f32 7 5
```

将板端的 `actual.f32` 复制到主机的 `$WORK/`，再运行以下命令。

```bash
"$PYTHON" python/compare_outputs.py "$WORK/inputs/official_zh/logits.npy" \
  "$WORK/assets/tokens.txt" "$WORK/actual.f32" --layout native \
  --require-same-text --report "$WORK/logs/accuracy.json"
```

对其余四个官方样本重复上述步骤。在比较报告中检查 `finite=true` 和 `changed_characters=0`，确认该样本输出有效且与 FP32 参考文本一致。

## 2. Qwen3-ASR-1.7B

音频编码器使用固定版本的公开 RKNN，下载后校验 SHA-256。文本侧从原始 Torch checkpoint 提取，生成开放解码器读取的 safetensors。W8A8 使用逐输出通道的权重量化和逐 token 的激活量化，保留浮点 Attention、KV 和 token embedding。 [Qwen 原始权重](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [公开 RKNN 编码器](https://huggingface.co/happyme531/Qwen3-ASR-1.7B-RKLLM)

从仓库根目录执行。主机使用 Linux x86_64、Python 3.10、PyTorch 2.8.0 CPU 和 FFmpeg。

```bash
QWORK=$(realpath -m ../qwen3-asr-work)
mkdir -p "$QWORK"
python3.10 -m venv "$QWORK/export-env"
QPY="$QWORK/export-env/bin/python"
"$QPY" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$QPY" -m pip install -r qwen3_asr/requirements-prepare.txt
"$QPY" qwen3_asr/download.py "$QWORK"
"$QPY" qwen3_asr/prepare.py "$QWORK/torch" "$QWORK/fp16" \
  --assets "$QWORK/assets" --precision fp16
"$QPY" qwen3_asr/prepare.py "$QWORK/torch" "$QWORK/w8a8" \
  --assets "$QWORK/assets" --precision w8a8
ffmpeg -y -i "$QWORK/published/long_test.wav" -ar 16000 -ac 1 -c:a pcm_s16le \
  "$QWORK/long_test_16k.wav"
```

只使用一种精度时，选择其中一条权重准备命令即可。保精度档可用 `--precision w8-head`，命令的输出目录改为新目录。三个档位共用编码器、词表和 Mel 滤波器文件。

每套模型目录包含配置、索引与 safetensors 分片。共享目录 `assets/` 包含 `tokenizer.json` 和 `mel_filters.f32`。
