# 模型准备与结果验证

模型准备和转换命令见 README 的 [SenseVoiceSmall](../README.md#31-下载权重导出-onnx-和转换-rknn) 和 [Qwen3-ASR](../README.md#41-下载-rknn-编码器并转换解码器权重)。以下步骤使用 README 第 3 节的主机变量和 SenseVoice 板端部署目录。

## 1. 检查识别结果

主机生成同一前处理下的 FP32 ONNX 参考：

```bash
"$EXPORT_PY" python/prepare_inputs.py "$WORK/assets/metadata.json" "$WORK/assets" \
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
"$EXPORT_PY" python/compare_outputs.py "$WORK/inputs/official_zh/logits.npy" \
  "$WORK/assets/tokens.txt" "$WORK/actual.f32" --layout native \
  --require-same-text --report "$WORK/logs/accuracy.json"
```

对其余四个官方样本重复上述步骤。在比较报告中检查 `finite=true` 和 `changed_characters=0`，确认该样本输出有效且与 FP32 参考文本一致。
