# RK3588 SenseVoiceSmall 与 Qwen3-ASR-1.7B

| Demo | 板端入口 | 推理路径 |
| --- | --- | --- |
| SenseVoiceSmall | `sensevoice_audio` | RKNN 三核 FP16，支持短音频、长录音和 PCM 准流式 |
| Qwen3-ASR-1.7B | `qwen3_asr_audio` | RKNN 音频编码器，开放 NPU 解码器，支持 FP16 和 W8A8 |

两个 Demo 的运行步骤均适用于 RK3588 Linux AArch64。模型、音频、主机构建环境和构建产物保存在仓库外。共享 SDK 位于 `2.5.1/`，其中 Linux 和 Android Runtime 分别位于 `linux-aarch64/` 与 `arm64-v8a/`。本文的编译和部署命令适用于 Linux 板端。模型下载和转换在主机执行，板端直接运行原生程序。

## 1. 板端速度和精度

以下结果在 RK3588 Linux 上测得，使用随仓库提供的 2.5.1 Runtime。定频、绑核和 RTF 口径见第 2 节。

### 1.1 Qwen3-ASR 转写速度

下表为三次测量的中位数。两种精度使用相同音频和编码器。RTF 包含音频前处理、编码和解码，模型加载、读取 WAV 和重采样单独处理。

| 样本 | Qwen FP16 RTF | Qwen W8A8 RTF |
| --- | ---: | ---: |
| 短中文 | 0.443 | 0.327 |
| 短英文 | 0.501 | 0.361 |
| AMI 英语会议 | 0.341 | 0.246 |
| AliMeeting 中英重叠 | 0.680 | 0.496 |
| 40.31 秒上游样本 | 0.483 | 0.353 |

### 1.2 会议转写精度与速度

评测使用 23 条录音，共 120 段、870.84 秒，其中含 21 条会议录音和 2 条中英交替拼接样本。各版本使用同一音频、分段边界和人工转写。CER 为字错误率，WER 为词错误率，MER 按汉字、英文词和数字串计分。评分前统一字符形式、转小写并去除标点，每组按总错误数除以总参考单元数计算。

| 场景 | SenseVoice Torch FP32 | SenseVoice RKNN | Qwen RKLLM 1.2.3 | Qwen FP16 | Qwen W8A8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 连续中文会议 CER | 34.90% | 34.90% | 30.92% | 30.92% | 31.21% |
| 中文重叠会议 CER | 36.70% | 36.70% | 33.14% | 32.30% | 33.02% |
| 含英文术语会议 MER | 55.11% | 55.02% | 50.19% | 52.27% | 50.76% |
| 英文会议 WER | 9.09% | 9.09% | 11.19% | 11.19% | 11.19% |
| 中英交替拼接 MER | 26.74% | 26.74% | 21.05% | 20.96% | 21.41% |

| 场景 | SenseVoice RKNN RTF | Qwen RKLLM 1.2.3 RTF | Qwen FP16 RTF | Qwen W8A8 RTF |
| --- | ---: | ---: | ---: | ---: |
| 连续中文会议 | 0.01806 | 0.577 | 0.553 | 0.428 |
| 中文重叠会议 | 0.01907 | 0.720 | 0.675 | 0.538 |
| 含英文术语会议 | 0.01833 | 0.705 | 0.668 | 0.522 |
| 英文会议 | 0.02330 | 0.543 | 0.503 | 0.378 |
| 中英交替拼接 | 0.01788 | 0.566 | 0.545 | 0.395 |

SenseVoice 使用长录音模式，Qwen 在首段预热后测量。重叠会议的参考文本按发言开始时间拼接，发言顺序也会影响分数。表中数值对应本次选取的片段。 [AliMeeting](https://www.openslr.org/119/) · [REAL-PS4](https://huggingface.co/datasets/TaurenMountain/REAL-PS4) · [NVIDIA Preference-ASR 的 AMI 片段](https://huggingface.co/datasets/nvidia/preference-asr-bench)

### 1.3 SenseVoiceSmall 短音频与 PCM 准流式

在第 3.3 节的板端设置下，官方中文样本（5.616 秒）全流程热态中位数约 **135 ms**，**RTF 约 0.024**。每组预热两轮，测量十五轮。单次模型调用约 127 ms。

#### PCM 准流式实测

板端使用第 3.3 节的定频、绑核和 NPU 三核设置。官方英文样本为 7.176 秒，主机收到 `READY` 后每 20 ms 送一块等长 PCM，各测三轮。首段结果均在输入结束前收到。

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
| 含英文术语的中文会议 | 2 | MER | 69.97% | 72.32% | 70.29% | 65.50% |
| 英文会议摘录 | 2 | WER | 13.64% | 36.36% | 18.18% | 13.64% |
| 中英交替拼接用例 | 1 | MER | 32.11% | 37.60% | 32.32% | 40.24% |

3 秒档更快出字，但短段的上下文少，句中切分更容易漏词。6 秒档在这批样本上对中英语音的表现更均衡。

## 2. 板端环境与测速口径

板端需有 RKNPU 驱动和 `taskset`。复测性能时，可用板卡镜像提供的定频工具，将 CPU 大核、NPU 和 DDR 设到下文的测试频率。参考板卡镜像使用 `bash /userdata/scaling_frequency.sh -c rk3588`。以下命令用于查看频率。

```bash
cat /sys/devices/system/cpu/cpufreq/policy{4,6}/scaling_cur_freq
cat /sys/class/devfreq/*npu/cur_freq
cat /sys/class/devfreq/*dmc/cur_freq
```

记录频率为 CPU 大核 2256 MHz、NPU 1000 MHz、DDR 2112 MHz。下文用 `taskset -c 4-7`。SenseVoice 模型和 Qwen 解码器使用 NPU 三核，Qwen 编码器把音频块分配到最多三个 NPU 核。RTF 等于识别用时除以音频时长，越低越快。

下面按 Linux x86_64 主机交叉编译、ADB 部署到 RK3588 Linux 展开。主机需要 Git、FFmpeg、ADB、CMake 3.16 或更新版本和 Linux AArch64 GCC/G++。在同一个主机终端从仓库根目录执行各节命令，以便复用工作目录变量。

```bash
git clone https://github.com/wyd-3gi/rk3588_sensevoice_small_and_Qwen3-ASR-1.7B.git
cd rk3588_sensevoice_small_and_Qwen3-ASR-1.7B
export CROSS_COMPILE=aarch64-linux-gnu-
command -v "${CROSS_COMPILE}gcc" "${CROSS_COMPILE}g++"
RUNTIME="$PWD/2.5.1/linux-aarch64/librknnrt.so"
adb devices
adb shell 'uname -m; df -h /userdata'
```

如果用独立工具链，将 `CROSS_COMPILE` 设为包含目录且以 `aarch64-linux-gnu-` 结尾的实际前缀。连接多台设备时，可用 `export ANDROID_SERIAL=设备序列号` 选择目标板。板端运行命令中的部署目录可改成任意有足够空间、可写且允许执行的目录。

## 3. SenseVoiceSmall

### 3.1 下载权重、导出 ONNX 和转换 RKNN

从 FunAudioLLM 的 SenseVoiceSmall 获取权重。下载脚本固定上游版本并校验模型文件，同时下载五语官方音频。导出使用 Python 3.10 和 PyTorch 2.8.0 CPU。RKNN 转换使用仓库内的 Toolkit2 2.5.1 wheel，需要 Linux x86_64 的 Python 3.8。其他导出依赖由 `requirements-export.txt` 固定。 [SenseVoiceSmall 权重](https://huggingface.co/FunAudioLLM/SenseVoiceSmall)

```bash
WORK=$(realpath -m ../sensevoice-work)
mkdir -p "$WORK"
python3.10 -m venv "$WORK/export-env"
python3.8 -m venv "$WORK/convert-env"
EXPORT_PY="$WORK/export-env/bin/python"
RKNN_PY="$WORK/convert-env/bin/python"
"$EXPORT_PY" -m pip install torch==2.8.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cpu
"$EXPORT_PY" -m pip install -r requirements-export.txt
"$RKNN_PY" -m pip install 2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

下载权重和音频，生成前处理配置、词表和用于编译的 fbank 库。

```bash
"$EXPORT_PY" python/download.py "$WORK"
for lang in zh en ja ko yue; do
  ffmpeg -y -i "$WORK/audio/$lang.mp3" -ar 16000 -ac 1 -c:a pcm_s16le \
    "$WORK/audio/official_$lang.wav"
done
"$EXPORT_PY" python/prepare_assets.py "$WORK/checkpoint" "$WORK/assets"
"$EXPORT_PY" python/prepare_frontend.py "$WORK/assets/metadata.json" \
  "$WORK/assets/embedding_matrix.npy" "$WORK/assets/frontend.bin"
"$EXPORT_PY" python/download_fbank.py "$WORK/deps/kaldi_native_fbank"
```

生成示例输入，导出 ONNX opset 13，再转换成 RK3588 FP16 RKNN。

```bash
"$EXPORT_PY" python/prepare_inputs.py "$WORK/assets/metadata.json" "$WORK/assets" \
  "$WORK/inputs" "$WORK/audio/official_zh.wav"
"$EXPORT_PY" python/export.py "$WORK/checkpoint" "$WORK/models/sensevoice-native.onnx" \
  --metadata "$WORK/assets/metadata.json" \
  --input "$WORK/inputs/official_zh/input.npy" --native-logits
"$RKNN_PY" python/convert.py "$WORK/models/sensevoice-native.onnx" \
  "$WORK/models/sensevoice-fp16.rknn"
```

导出时会校验 Torch 与 ONNX 的预测一致性，并写出 `$WORK/models/sensevoice-native.validation.json`。板端使用最终的 `sensevoice-fp16.rknn`、`frontend.bin` 和 `tokens.txt`。

### 3.2 编译 C++ 程序

主机需要 CMake 3.16 或更新版本和 Linux AArch64 C++17 编译器。下例从仓库根目录交叉编译，已验证 GCC 11.3.1。在板上原生编译时可省略系统名称、处理器和交叉编译器三个参数。

```bash
cmake -S . -B "$WORK/build" \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER="${CROSS_COMPILE}g++" -DCMAKE_BUILD_TYPE=Release \
  -DRKNN_RUNTIME="$RUNTIME" -DFBANK_ROOT="$WORK/deps/kaldi_native_fbank"
cmake --build "$WORK/build" --parallel 4 --target sensevoice_audio sensevoice_bench
```

`sensevoice_audio` 从 WAV 或 PCM 读取音频并给出文本。`sensevoice_bench` 用于特征张量测速和输出对比，复测第 3.4 节的 FP32 对比时，再将它复制到板端。只编译这个工具时可省略 `FBANK_ROOT`。fbank 头文件和静态库来自公开仓库。 [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo/tree/837db8e992815ff8647eadb709f07067f4bc3a71/3rdparty/kaldi_native_fbank)

### 3.3 部署与运行

在主机将程序、模型、词表和示例音频通过 ADB 复制到 RK3588 Linux。

```text
sensevoice/
├── sensevoice_audio
├── sensevoice-fp16.rknn
├── official_zh.wav
├── frontend.bin
├── tokens.txt
└── lib/librknnrt.so
```

在主机执行以下命令。若要做第 3.4 节的对比验证，也将 `$WORK/build/sensevoice_bench` 复制过去。

```bash
SV_BOARD=/userdata/asr-demo/sensevoice
adb shell "mkdir -p '$SV_BOARD/lib'"
adb push "$WORK/build/sensevoice_audio" "$WORK/models/sensevoice-fp16.rknn" \
  "$WORK/assets/frontend.bin" "$WORK/assets/tokens.txt" "$WORK/audio/official_zh.wav" "$SV_BOARD/"
adb push "$RUNTIME" "$SV_BOARD/lib/"
adb shell "chmod +x '$SV_BOARD/sensevoice_audio'"
adb shell
```

进入板端 Shell 后运行官方中文样本。

```bash
cd /userdata/asr-demo/sensevoice
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKNN_LOG_LEVEL=1
taskset -c 4-7 ./sensevoice_audio sensevoice-fp16.rknn official_zh.wav \
  frontend.bin tokens.txt /dev/null 7 15 native
```

官方中文样本的 `TEXT` 包含「开放时间早上9点至下午5点」，随后输出耗时和 RTF。`/dev/null` 跳过保存前处理张量。参数 `7` 使用 NPU 三核，`15` 表示预热后测量十五轮。热态计时覆盖音频前处理、推理和解码。

默认识别 WAV 的前十秒。使用自己的录音时，先在主机执行以下命令。

```bash
ffmpeg -i input.m4a -ar 16000 -ac 1 -c:a pcm_s16le "$WORK/meeting.wav"
adb push "$WORK/meeting.wav" "$SV_BOARD/"
```

回到板端部署目录，添加 `--long` 识别完整录音。

```bash
taskset -c 4-7 ./sensevoice_audio sensevoice-fp16.rknn meeting.wav \
  frontend.bin tokens.txt /dev/null 7 3 native --long
```

程序输出识别文本 `TEXT`、分段信息 `CHUNK` 和耗时。RTF 为热态耗时除以实际处理音长。长录音按段识别，适合生成整段转写。多人重叠和中英混合场景的结果见第 1.2 节。

#### PCM 准流式识别

`--stream` 从标准输入持续读取 **16 kHz、单声道、有符号 16 位小端 PCM**（不含 WAV 文件头）。在主机用 FFmpeg 按实时速度回放，通过 ADB 将 PCM 送到板端。先退出板端 Shell，再在主机执行。

```bash
ffmpeg -hide_banner -loglevel error -re -i "$WORK/audio/official_en.wav" \
  -f s16le -acodec pcm_s16le -ar 16000 -ac 1 - | \
  adb shell -T 'cd /userdata/asr-demo/sensevoice && LD_LIBRARY_PATH=./lib RKNN_LOG_LEVEL=1 \
    taskset -c 4-7 ./sensevoice_audio --stream sensevoice-fp16.rknn \
    frontend.bin tokens.txt 7 6000'
```

在板端接入 ALSA 麦克风时，在第 3.3 节的环境中执行：

```bash
arecord -q -t raw -f S16_LE -r 16000 -c 1 | \
  taskset -c 4-7 ./sensevoice_audio --stream sensevoice-fp16.rknn \
    frontend.bin tokens.txt 7 6000
```

最后一个参数是每段音频的毫秒数，可设为 1000–10000，默认 6000。每段独立识别并补齐到模型所需的窗口长度，段间不重叠。音源关闭后处理最后一段；如果切点落在句中，分段识别可能漏字或改变标点。使用麦克风时，如需输出最后一段，应让录音端关闭管道，让识别进程处理到 EOF。

- `READY` 后的数字是模型初始化和预热耗时，单位毫秒。程序化接入可在收到这一行后开始送入 PCM。
- 每条 `CHUNK` 依次给出段号、起止样本位置、处理耗时、从 `READY` 起的耗时，随后以 Tab 分隔识别文本。起点包含、终点不包含。
- `STREAM_END` 给出汇总数据。首个非空文本的等待时间包含攒音频和识别，通常约等于段长加单次处理耗时。程序没有检测到非空文本时，`first_text_ms` 为 -1。

### 3.4 检查识别结果

使用 [FP32 参考对比](docs/model-assets.md#1-检查识别结果) 复测五语样本。

## 4. Qwen3-ASR-1.7B

### 4.1 下载 RKNN 编码器并转换解码器权重

音频侧使用上游已发布的 RKNN 编码器 `audio_encoder.rknn`。文本侧从 Qwen 的原始权重生成开放解码器读取的 safetensors，支持 FP16、W8A8 和仅词表头 W8A8。三个精度共用同一个编码器和前处理资产。 [Qwen 原始权重](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) · [公开 RKNN 编码器](https://huggingface.co/happyme531/Qwen3-ASR-1.7B-RKLLM)

在主机使用 Python 3.10 和 PyTorch 2.8.0 CPU。以下命令先准备 FP16。要生成其他精度，将 `QPRECISION` 改为 `w8a8` 或 `w8-head`，再执行权重准备命令。各精度的输出目录需为新目录。

```bash
QWORK=$(realpath -m ../qwen3-asr-work)
mkdir -p "$QWORK"
python3.10 -m venv "$QWORK/export-env"
QPY="$QWORK/export-env/bin/python"
"$QPY" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$QPY" -m pip install -r qwen3_asr/requirements-prepare.txt
"$QPY" qwen3_asr/download.py "$QWORK"
ffmpeg -y -i "$QWORK/published/long_test.wav" -ar 16000 -ac 1 -c:a pcm_s16le \
  "$QWORK/long_test_16k.wav"
```

```bash
QPRECISION=fp16
"$QPY" qwen3_asr/prepare.py "$QWORK/torch" "$QWORK/$QPRECISION" \
  --assets "$QWORK/assets" --precision "$QPRECISION"
```

下载脚本固定上游版本并校验主要模型文件的 SHA-256。准备完成后，`$QWORK/published/rknn/audio_encoder.rknn` 为音频编码器，`$QWORK/$QPRECISION/` 包含解码器配置、索引和所有权重分片，`$QWORK/assets/` 包含词表和 Mel 滤波器。

### 4.2 编译 C++ 入口和开放解码器

C++ 入口通过 RKNN C API 运行音频编码器，FFT 和 JSON 使用仓库内的 RKNN3 Model Zoo 头文件。开放解码器位于 `third_party/`，Cargo 依赖由 `Cargo.lock` 固定。编译需要 Rust 1.95.0、libclang、CMake 和 Linux AArch64 GCC/G++。 [RKNN3 Model Zoo](https://github.com/airockchip/rknn3-model-zoo) · [开放解码器](https://github.com/happyme531/open_rknpu2_lm_infer) · [原生 MatMul](https://github.com/happyme531/rknpu2_matmul_open)

```bash
rustup toolchain install 1.95.0
rustup target add --toolchain 1.95.0 aarch64-unknown-linux-gnu
cmake -S . -B "$QWORK/build" \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER="${CROSS_COMPILE}g++" -DCMAKE_BUILD_TYPE=Release \
  -DRKNN_RUNTIME="$RUNTIME"
cmake --build "$QWORK/build" --parallel 4 --target qwen3_asr_audio
bash qwen3_asr/build.sh "$QWORK/build"
```

交叉编译生成 `qwen3_asr_audio`、`qwen3_asr` 和 `lib/libgomp.so.1`。在 Linux AArch64 上原生编译时，省略交叉编译参数和 Rust 目标安装，使用系统 OpenMP 库。

### 4.3 部署与运行

复制完整的解码器目录，保留配置、索引和权重文件名。每个解码器目录需要数 GB 空间。程序还需要一个可写临时目录，可用 `TMPDIR` 指定。

```text
qwen3-asr/
├── qwen3_asr_audio
├── qwen3_asr
├── audio_encoder.rknn
├── long_test_16k.wav
├── assets/
│   ├── mel_filters.f32
│   └── tokenizer.json
├── fp16/                       # 或 w8-head/、w8a8/
└── lib/
    ├── libgomp.so.1              # 交叉编译产物
    └── librknnrt.so
```

在主机运行以下命令。主机交叉编译生成的 `libgomp.so.1` 随程序部署。在板端原生编译时，使用板端系统的 OpenMP 库。

```bash
QW_BOARD=/userdata/asr-demo/qwen3-asr
adb shell "mkdir -p '$QW_BOARD/lib'"
adb push "$QWORK/build/qwen3_asr_audio" "$QWORK/build/qwen3_asr" \
  "$QWORK/published/rknn/audio_encoder.rknn" "$QWORK/long_test_16k.wav" "$QW_BOARD/"
adb push "$QWORK/assets" "$QWORK/$QPRECISION" "$QW_BOARD/"
adb push "$RUNTIME" "$QWORK/build/lib/libgomp.so.1" "$QW_BOARD/lib/"
adb shell "chmod +x '$QW_BOARD/qwen3_asr_audio' '$QW_BOARD/qwen3_asr'"
adb shell
```

进入板端 Shell 后运行测试音频。下例使用 FP16。若部署的是 `w8a8/` 或 `w8-head/`，将 `--decoder fp16` 改成对应目录。

```bash
cd /userdata/asr-demo/qwen3-asr
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RKNN_LOG_LEVEL=1
taskset -c 4-7 ./qwen3_asr_audio long_test_16k.wav \
  --encoder audio_encoder.rknn --decoder fp16 --assets assets
```

运行成功时输出 JSON，其中 `text` 是转写，`rtf` 是实时率，`capped_segments: 0` 表示各段均正常结束。输入为 16 kHz 单声道 PCM16 WAV。默认整段识别，超长录音可用 `--segment-seconds 10`，也可用 `--segments` 读取 JSON 样本区间列表，区间左闭右开，连续覆盖整段音频。程序以 JSON 输出识别文本、RTF、各段结果和模型加载时间。`--repeats 3` 可取三轮中位数。达到生成上限时，程序仍输出 JSON，并返回退出码 3。

## 5. 源码来源与许可证

Qwen3-ASR 的开放解码器和 NPU 矩阵乘实现基于下列上游项目。模型权重、第三方组件和 RKNN SDK 各自适用对应的许可证或分发条款。 [开放解码器](https://github.com/happyme531/open_rknpu2_lm_infer) · [NPU MatMul](https://github.com/happyme531/rknpu2_matmul_open) · [第三方声明](THIRD_PARTY_NOTICES.md)
