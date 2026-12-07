# RK3588 SenseVoiceSmall

在 RK3588 Linux 上使用单个 RKNN 模型、NPU 三核进行语音识别。Encoder 和 CTC 分类头使用 FP16 NPU；音频特征提取与 CTC 解码在 CPU。支持中文、英语、粤语、日语、韩语。本仓库交付源码，权重、ONNX、RKNN、音频、构建产物在外部工作目录生成。

## 1. 准备环境

配套 SDK 文件位于 `2.5.1/`。板端库按系统选择：Linux AArch64 用 `2.5.1/linux-aarch64/librknnrt.so`，Android arm64-v8a 用 `2.5.1/arm64-v8a/librknnrt.so`。以下编译和运行步骤适用于 RK3588 Linux。权重、音频和生成文件保存在外部工作目录。

已验证：Linux x86_64、Python 3.10、PyTorch CPU 2.8.0、FunASR 1.0.30、NumPy 1.26.4、ONNX 1.18.0、ONNX Runtime 1.20.1、kaldi-native-fbank 1.19.2、soundfile 0.12.1、PyYAML 6.0.2。导出与转换可使用两个 Python 环境，按所交付 wheel 的 Python ABI 选择转换环境。

以下命令在本仓库根目录执行。下面的 wheel 对应 Linux x86_64 和 Python 3.8。

```bash
python3.10 -m venv ../sensevoice-export-env
PYTHON=../sensevoice-export-env/bin/python
"$PYTHON" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$PYTHON" -m pip install -r requirements-export.txt

RKNN_PYTHON=/path/to/rknn-environment/bin/python
"$RKNN_PYTHON" -m pip install 2.5.1/rknn_toolkit2-*.whl
RUNTIME="$PWD/2.5.1/linux-aarch64/librknnrt.so"
WORK=$(realpath -m ../sensevoice-work)
mkdir -p "$WORK"/{models,assets,inputs,logs,build,audio,deps}
```

编译 C++ 需要 CMake 3.16 或更新版本、Linux AArch64 C++17 交叉编译器（已验证 GCC 11.3.1）和 FFmpeg。板端需有可用的 RKNN 驱动和 `taskset`。

## 2. 下载公开权重与官方样本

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

## 3. Torch → ONNX → RKNN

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

## 4. 编译板端程序

从公开 [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo/tree/837db8e992815ff8647eadb709f07067f4bc3a71/3rdparty/kaldi_native_fbank) 获取验收使用的 fbank 头文件和 Linux AArch64 静态库，脚本固定 commit 并校验全部文件 SHA-256。资源下载到外部工作目录，无需克隆完整 Model Zoo。

```bash
"$PYTHON" python/download_fbank.py "$WORK/deps/kaldi_native_fbank"
cmake -S . -B "$WORK/build" \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/path/to/aarch64-linux-gnu-g++ \
  -DRKNN_RUNTIME="$RUNTIME" \
  -DFBANK_ROOT="$WORK/deps/kaldi_native_fbank"
cmake --build "$WORK/build" --parallel 4
```

生成 `sensevoice_audio`（WAV、前处理、推理和 CTC）及 `sensevoice_bench`（特征张量测速与输出对比）。只需张量测速时可省略 `FBANK_ROOT`。程序通过 `$ORIGIN/lib` 查找 Runtime，并打印实际加载路径。

## 5. 部署与运行

将以下文件复制到 RK3588 Linux；请使用第 1 节的配套 Runtime。

```text
sensevoice/
├── sensevoice_audio
├── sensevoice_bench
├── sensevoice-fp16.rknn
├── official_zh.wav
├── frontend.bin
├── tokens.txt
└── lib/librknnrt.so
```

`frontend.bin` 和 `tokens.txt` 在 `$WORK/assets/`，程序在 `$WORK/build/`，模型在 `$WORK/models/`。板端执行：

```bash
cd /path/to/sensevoice
bash /userdata/scaling_frequency.sh -c rk3588
cat /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_cur_freq
cat /sys/class/devfreq/*npu/cur_freq
cat /sys/class/devfreq/*dmc/cur_freq
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKNN_LOG_LEVEL=1
taskset -c 4-7 ./sensevoice_audio sensevoice-fp16.rknn official_zh.wav \
  frontend.bin tokens.txt last-input.f32 7 15 native
```

参考测速使用 CPU4–7，CPU 2256 MHz、NPU 1000 MHz、DDR 2112 MHz。参数 `7` 让同一个模型使用 NPU 三核，`15` 表示预热后测量十五轮。热态耗时包含音频前处理、推理和解码，测量区间从读完 WAV 后开始，到写出结果文件前结束。

默认只处理前十秒。完整长录音加 `--long`：

```bash
taskset -c 4-7 ./sensevoice_audio sensevoice-fp16.rknn meeting.wav \
  frontend.bin tokens.txt last-input.f32 7 3 native --long
```

程序输出识别文本 `TEXT`、分段信息 `CHUNK` 和耗时。RTF 为热态耗时除以实际处理音长。长录音按段识别，适合生成整段转写。多人重叠和中英混合场景的结果见第 7 节。

### PCM 准流式识别

`--stream` 从标准输入持续读取 **16 kHz、单声道、有符号 16 位小端 PCM**（不含 WAV 文件头）。在主机用 FFmpeg 按实时速度回放，通过 ADB 将 PCM 送到板端。先把命令中的板端目录替换为实际部署路径。

```bash
ffmpeg -hide_banner -loglevel error -re -i "$WORK/audio/official_en.wav" \
  -f s16le -acodec pcm_s16le -ar 16000 -ac 1 - | \
  adb shell -T 'cd /path/to/sensevoice && LD_LIBRARY_PATH=./lib RKNN_LOG_LEVEL=1 \
    taskset -c 4-7 ./sensevoice_audio --stream sensevoice-fp16.rknn \
    frontend.bin tokens.txt 7 6000'
```

在板端接入 ALSA 麦克风时，在第 5 节的环境中执行：

```bash
arecord -q -t raw -f S16_LE -r 16000 -c 1 | \
  taskset -c 4-7 ./sensevoice_audio --stream sensevoice-fp16.rknn \
    frontend.bin tokens.txt 7 6000
```

最后一个参数是每段音频的毫秒数，可设为 1000–10000，默认 6000。每段独立识别并补齐到模型所需的窗口长度，段间不重叠。音源关闭后处理最后一段；如果切点落在句中，分段识别可能漏字或改变标点。使用麦克风时，如需输出最后一段，应让录音端关闭管道，让识别进程处理到 EOF。

- `READY` 后的数字是模型初始化和预热耗时，单位毫秒。程序化接入可在收到这一行后开始送入 PCM。
- 每条 `CHUNK` 依次给出段号、起止样本位置、处理耗时、从 `READY` 起的耗时，随后以 Tab 分隔识别文本。起点包含、终点不包含。
- `STREAM_END` 给出汇总数据。首个非空文本的等待时间包含攒音频和识别，通常约等于段长加单次处理耗时。程序没有检测到非空文本时，`first_text_ms` 为 -1。

## 6. 检查识别结果

主机生成同一前处理下的 FP32 ONNX 参考：

```bash
"$PYTHON" python/prepare_inputs.py "$WORK/assets/metadata.json" "$WORK/assets" \
  "$WORK/inputs" "$WORK/audio/official_zh.wav" \
  --reference-model "$WORK/models/sensevoice-native.onnx"
```

把对应 `input.f32`、`mask.u8` 复制到板端，运行张量程序。其接口输出为逻辑 FP32，方便比较；日常性能以 `sensevoice_audio ... native` 为准。

```bash
RKNN_LOG_LEVEL=1 taskset -c 4-7 ./sensevoice_bench sensevoice-fp16.rknn \
  input.f32 mask.u8 actual.f32 7 5
```

拉回 `actual.f32` 后在主机执行：

```bash
"$PYTHON" python/compare_outputs.py "$WORK/inputs/official_zh/logits.npy" \
  "$WORK/assets/tokens.txt" "$WORK/actual.f32" --layout native \
  --require-same-text --report "$WORK/logs/accuracy.json"
```

对其余四个官方样本重复上述步骤。在比较报告中检查 `finite=true` 和 `changed_characters=0`，确认该样本输出有效且与 FP32 参考文本一致。

## 7. 参考性能与精度

在第 5 节的板端设置下，官方中文样本（5.616 秒）全流程热态中位数约 **135 ms**，**RTF 约 0.024**。每组预热两轮，测量十五轮。单次模型调用约 127 ms。

以下会议抽测共 23 条、120 个窗口，均完成识别。字错率、词错率和混合错误率按人工转写计算。

| 抽测组 | 条数 | RTF | 精度（越低越好） |
| --- | ---: | ---: | --- |
| 阿里连续中文远场会议 | 3 | 0.01803 | CER 34.90% |
| 阿里中文重叠会议摘录 | 6 | 0.01906 | CER 36.70% |
| 阿里含英文品牌／术语会议 | 6 | 0.01834 | MER 55.02% |
| NVIDIA 发布的 AMI 英文会议摘录 | 6 | 0.02329 | WER 9.09% |
| 中英交替拼接压力用例 | 2 | 0.01784 | MER 26.74% |

真实录音 21 条、606.02 秒；另有 2 条拼接用例、264.82 秒，分开统计。CER 按字、WER 按英文词、MER 按汉字及英文词混合计数；NFKC、小写、去标点和空白，错误数／参考数累计加权。参考按说话开始时间排序，包含漏识别和重叠顺序歧义，未挑除失败样本。重叠会话和自然中英混合仍有明显精度限制；两条拼接用例不代表自然双语会议。

### PCM 准流式实测

板端使用第 5 节的定频、绑核和 NPU 三核设置。官方英文样本为 7.176 秒，主机收到 `READY` 后每 20 ms 送一块等长 PCM，各测三轮。首段结果均在输入结束前收到。

| PCM 段长 | 首段处理时间中位数 | 首段文字到达中位数 | 会议样本处理 RTF |
| ---: | ---: | ---: | ---: |
| 3 秒 | 135.25 ms | 3.136 秒 | 0.0468 |
| 6 秒（默认） | 135.40 ms | 6.136 秒 | 0.0240 |
| 10 秒 | — | — | 0.0159 |

首段到达时间从开始送音频计，包含攒音频和识别。模型加载及预热约 0.93 秒，单独计量。直接用管道回放时，音源可能在 `READY` 前已开始写入；要复测表中的等待时间，请在收到 `READY` 后再开始喂流。会议样本处理 RTF 用各段处理耗时之和除以音频总时长，不包含送入 PCM 的等待。

从上述会议样本选取 9 条（348.89 秒），以相同的人工转写和计分方法对比长录音模式和 PCM 分段模式。下表各档分别按其音频段拼接文本后计分。

| 场景 | 条数 | 指标 | 长录音模式 | PCM 3 秒 | PCM 6 秒 | PCM 10 秒 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 连续中文远场会议 | 2 | CER | 14.97% | 20.14% | 17.38% | 14.11% |
| 中文重叠会议摘录 | 2 | CER | 50.00% | 50.75% | 42.91% | 45.90% |
| 含英文术语的中文会议 | 2 | MER | 69.97% | 72.52% | 70.29% | 65.50% |
| 英文会议摘录 | 2 | WER | 13.64% | 36.36% | 18.18% | 13.64% |
| 中英交替拼接用例 | 1 | MER | 32.11% | 37.60% | 32.32% | 40.24% |

3 秒档更快出字，但短段的上下文少，句中切分更容易漏词。6 秒档在这批样本上对中英语音的表现更均衡。三档共处理 224 段，均无无效输出。

第三方来源与许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
