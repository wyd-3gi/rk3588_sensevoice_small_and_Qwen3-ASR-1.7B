#include "kaldi-native-fbank/csrc/online-feature.h"
#include "rknn_api.h"
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static constexpr int Frames = 170, Channels = 560, Classes = 25055;
static void checked(int rc, const char *action) {
  if (rc)
    throw std::runtime_error(std::string(action) + ": " + std::to_string(rc));
}
static double ms(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}
template <class T>
static std::vector<T> read(std::istream &file, size_t count) {
  std::vector<T> values(count);
  if (!file.read(reinterpret_cast<char *>(values.data()), count * sizeof(T)))
    throw std::runtime_error("Truncated file");
  return values;
}
static uint32_t u32(const uint8_t *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}
static uint16_t u16(const uint8_t *p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
struct Frontend {
  std::vector<float> mean, scale, prompt;
  explicit Frontend(const char *name) {
    std::ifstream file(name, std::ios::binary);
    auto header = read<uint8_t>(file, 32);
    if (std::memcmp(header.data(), "SVFBNK1\0", 8) ||
        u32(header.data() + 8) != 560 || u32(header.data() + 12) != 4 ||
        u32(header.data() + 16) != 170 || u32(header.data() + 20) != 7 ||
        u32(header.data() + 24) != 6 || u32(header.data() + 28) != 160000)
      throw std::runtime_error("Unsupported frontend constants");
    mean = read<float>(file, 560);
    scale = read<float>(file, 560);
    prompt = read<float>(file, 4 * 560);
  }
  std::vector<float> operator()(const std::vector<float> &samples) const {
    knf::FbankOptions options;
    options.frame_opts.dither = 0;
    options.frame_opts.snip_edges = true;
    options.frame_opts.window_type = "hamming";
    options.frame_opts.samp_freq = 16000;
    options.mel_opts.num_bins = 80;
    knf::OnlineFbank bank(options);
    bank.AcceptWaveform(16000, samples.data(), samples.size());
    bank.InputFinished();
    if (bank.NumFramesReady() != 998)
      throw std::runtime_error("Unexpected fbank frame count");
    std::vector<float> x(Frames * Channels);
    std::copy(prompt.begin(), prompt.end(), x.begin());
    for (int t = 0; t < Frames - 4; ++t)
      for (int tap = 0; tap < 7; ++tap) {
        const float *f = bank.GetFrame(t * 6 + tap);
        for (int bin = 0; bin < 80; ++bin) {
          int c = tap * 80 + bin;
          x[(t + 4) * Channels + c] = (f[bin] + mean[c]) * scale[c];
        }
      }
    for (float value : x)
      if (!std::isfinite(value))
        throw std::runtime_error("Nonfinite frontend output");
    return x;
  }
};
static std::vector<float> wav(const char *name, double &seconds,
                              bool full_audio) {
  std::ifstream file(name, std::ios::binary);
  if (!file)
    throw std::runtime_error(std::string("Cannot open WAV: ") + name);
  auto header = read<uint8_t>(file, 12);
  if (std::memcmp(header.data(), "RIFF", 4) ||
      std::memcmp(header.data() + 8, "WAVE", 4))
    throw std::runtime_error("Expected a RIFF WAV");
  bool format = false;
  std::vector<uint8_t> pcm;
  while (file.peek() != EOF) {
    auto chunk = read<uint8_t>(file, 8);
    uint32_t bytes = u32(chunk.data() + 4);
    if (bytes > (1u << 29))
      throw std::runtime_error("WAV chunk too large");
    if (!std::memcmp(chunk.data(), "fmt ", 4)) {
      auto fmt = read<uint8_t>(file, bytes);
      format = bytes >= 16 && u16(fmt.data()) == 1 &&
               u16(fmt.data() + 2) == 1 && u32(fmt.data() + 4) == 16000 &&
               u16(fmt.data() + 14) == 16;
    } else if (!std::memcmp(chunk.data(), "data", 4)) {
      pcm = read<uint8_t>(file, bytes);
    } else
      file.seekg(bytes, std::ios::cur);
    if (bytes & 1)
      file.get();
  }
  if (!format || pcm.empty() || pcm.size() % 2)
    throw std::runtime_error("Use 16 kHz mono PCM16 WAV");
  seconds =
      full_audio ? pcm.size() / 32000.0 : std::min(10.0, pcm.size() / 32000.0);
  size_t count = full_audio ? pcm.size() / 2 : 160000;
  std::vector<float> samples(count, 0);
  for (size_t i = 0; i < std::min(count, pcm.size() / 2); ++i)
    samples[i] = static_cast<int16_t>(u16(pcm.data() + 2 * i));
  return samples;
}
// Choose an energy valley between 6 and 9.5 seconds. Ranges cover every
// sample exactly once; there is no overlap, skipped tail or transcript dedup.
static std::vector<std::pair<size_t, size_t>>
segment(const std::vector<float> &x) {
  std::vector<std::pair<size_t, size_t>> ranges;
  size_t start = 0;
  while (x.size() - start > 160000) {
    size_t cut = start + 128000;
    double best = std::numeric_limits<double>::infinity();
    for (size_t pos = start + 96000; pos <= start + 152000; pos += 160) {
      double energy = 0;
      for (size_t j = pos - 320; j < pos + 320; ++j)
        energy += double(x[j]) * x[j];
      // Tiny tie-break toward eight seconds, independent of transcript.
      energy += 1e-9 * std::abs(double(pos - start) - 128000);
      if (energy < best) {
        best = energy;
        cut = pos;
      }
    }
    ranges.emplace_back(start, cut);
    start = cut;
  }
  ranges.emplace_back(start, x.size());
  return ranges;
}
static std::string without_tags(std::string text) {
  size_t pos = 0;
  while ((pos = text.find("<|", pos)) != std::string::npos) {
    size_t end = text.find("|>", pos + 2);
    if (end == std::string::npos)
      break;
    text.erase(pos, end + 2 - pos);
  }
  return text;
}
static std::vector<std::string> vocabulary(const char *name) {
  std::ifstream file(name);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(file, line)) {
    auto p = line.rfind(' ');
    if (p == std::string::npos)
      throw std::runtime_error("Malformed vocabulary");
    out.push_back(line.substr(0, p));
  }
  if (out.size() != Classes)
    throw std::runtime_error("Unexpected vocabulary size");
  return out;
}
static std::string render(const std::array<int32_t, Frames> &ids,
                          const std::vector<std::string> &tokens) {
  std::string text;
  int previous = -1;
  for (int id : ids) {
    if (id != previous && id != 0)
      text += tokens[id];
    previous = id;
  }
  for (size_t p = 0; (p = text.find("▁", p)) != std::string::npos;) {
    text.replace(p, 3, " ");
    ++p;
  }
  return text;
}
static std::string decode(const float *logits,
                          const std::vector<std::string> &tokens) {
  std::array<float, Frames> best;
  std::array<int32_t, Frames> ids{};
  std::copy(logits, logits + Frames, best.begin());
  for (int c = 1; c < Classes; ++c) {
    const float *value = logits + size_t(c) * Frames;
    int t = 0;
    for (; t + 4 <= Frames; t += 4) {
      auto x = vld1q_f32(value + t);
      auto old = vld1q_f32(best.data() + t);
      auto select = vcgtq_f32(x, old);
      vst1q_f32(best.data() + t, vbslq_f32(select, x, old));
      vst1q_s32(ids.data() + t,
                vbslq_s32(select, vdupq_n_s32(c), vld1q_s32(ids.data() + t)));
    }
    for (; t < Frames; ++t)
      if (value[t] > best[t]) {
        best[t] = value[t];
        ids[t] = c;
      }
  }
  return render(ids, tokens);
}
static std::string decode_native(const float16_t *logits, size_t width,
                                 const std::vector<std::string> &tokens,
                                 bool *finite = nullptr) {
  std::array<float16_t, Frames * 8> best;
  uint16x8_t invalid = vdupq_n_u16(0);
  std::array<uint16_t, Frames * 8> indices{};
  best.fill(-std::numeric_limits<float>::infinity());
  const uint16_t lanes[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  const auto lane_ids = vld1q_u16(lanes);
  for (int group = 0; group < (Classes + 7) / 8; ++group) {
    const auto ids = vaddq_u16(lane_ids, vdupq_n_u16(group * 8));
    for (int t = 0; t < Frames; ++t) {
      auto value = vld1q_f16(logits + (size_t(group) * width + t) * 8);
      const auto valid_class = vcltq_u16(ids, vdupq_n_u16(Classes));
      const auto magnitude =
          vandq_u16(vreinterpretq_u16_f16(value), vdupq_n_u16(0x7fff));
      invalid = vorrq_u16(
          invalid,
          vandq_u16(valid_class, vcgeq_u16(magnitude, vdupq_n_u16(0x7c00))));
      // Padded vocabulary lanes must not participate in CTC argmax.
      value = vreinterpretq_f16_u16(vbslq_u16(
          vcltq_u16(ids, vdupq_n_u16(Classes)), vreinterpretq_u16_f16(value),
          vreinterpretq_u16_f16(
              vdupq_n_f16(-std::numeric_limits<float>::infinity()))));
      auto old = vld1q_f16(best.data() + t * 8);
      auto select = vcgtq_f16(value, old);
      vst1q_f16(best.data() + t * 8, vreinterpretq_f16_u16(vbslq_u16(
                                         select, vreinterpretq_u16_f16(value),
                                         vreinterpretq_u16_f16(old))));
      vst1q_u16(indices.data() + t * 8,
                vbslq_u16(select, ids, vld1q_u16(indices.data() + t * 8)));
    }
  }
  std::array<int32_t, Frames> result{};
  for (int t = 0; t < Frames; ++t) {
    auto value = vld1q_f16(best.data() + t * 8);
    auto winners = vceqq_f16(value, vdupq_n_f16(vmaxvq_f16(value)));
    result[t] = vminvq_u16(vbslq_u16(winners, vld1q_u16(indices.data() + t * 8),
                                     vdupq_n_u16(65535)));
  }
  if (finite)
    *finite = vmaxvq_u16(invalid) == 0;
  return render(result, tokens);
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
int main(int argc, char **argv) {
  const auto program_start = Clock::now();
  rknn_context context = 0;
  rknn_tensor_mem *output_memory = nullptr;
  try {
    const bool stream = argc >= 2 && std::string(argv[1]) == "--stream";
    if (stream ? (argc != 6 && argc != 7) : (argc < 8 || argc > 10))
      throw std::runtime_error("Usage: sensevoice_audio MODEL WAV FRONTEND.bin "
                               "TOKENS OUTPUT_INPUT.f32 CORE_MASK REPEATS "
                               "[api|native] [NATIVE_DUMP.f16|--long]\n"
                               "       sensevoice_audio --stream MODEL FRONTEND.bin "
                               "TOKENS CORE_MASK [CHUNK_MS]");
    std::string output_mode = !stream && argc >= 9 ? argv[8] : "native";
    if (output_mode != "api" && output_mode != "native")
      throw std::runtime_error("Output mode must be api or native");
    const bool native = output_mode == "native";
    const int core = std::stoi(argv[stream ? 5 : 6]);
    const int repeats = stream ? 1 : std::stoi(argv[7]);
    const int chunk_ms = stream && argc == 7 ? std::stoi(argv[6]) : 6000;
    if ((core != 1 && core != 7) || repeats < 1 || repeats > 1000)
      throw std::runtime_error("Invalid core mask or repeat count");
    if (chunk_ms < 1000 || chunk_ms > 10000)
      throw std::runtime_error("CHUNK_MS must be between 1000 and 10000");
    const bool long_audio = !stream && argc == 10 && std::string(argv[9]) == "--long";
    if (!stream && argc == 10 && !long_audio && !native)
      throw std::runtime_error("Raw output dump requires native mode");
    double seconds = 0;
    const auto samples = stream ? std::vector<float>{} : wav(argv[2], seconds, long_audio);
    Frontend frontend(argv[3]);
    auto tokens = vocabulary(argv[4]);
    Dl_info runtime_info{};
    if (dladdr(dlsym(RTLD_DEFAULT, "rknn_init"), &runtime_info) &&
        runtime_info.dli_fname)
      std::cout << "RUNTIME " << runtime_info.dli_fname << std::endl;
    checked(rknn_init(&context, argv[stream ? 2 : 1], 0, 0, nullptr), "init");
    checked(rknn_set_core_mask(context, core == 7 ? RKNN_NPU_CORE_0_1_2
                                                  : RKNN_NPU_CORE_0),
            "core mask");
    rknn_input_output_num count{};
    checked(rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)),
            "count");
    rknn_tensor_attr output_attr{};
    checked(rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &output_attr,
                       sizeof(output_attr)),
            "output shape");
    if (count.n_input != 1 || count.n_output != 1 || output_attr.n_dims != 4 ||
        output_attr.dims[0] != 1 || output_attr.dims[1] != Classes ||
        output_attr.dims[2] != 1 || output_attr.dims[3] != Frames)
      throw std::runtime_error("Expected a single-input native-logits model");
    rknn_tensor_attr native_attr{};
    checked(rknn_query(context, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &native_attr,
                       sizeof(native_attr)),
            "native output shape");
    std::cout << "NATIVE_OUTPUT fmt=" << native_attr.fmt
              << " type=" << native_attr.type << " size=" << native_attr.size
              << " stride_size=" << native_attr.size_with_stride
              << " w_stride=" << native_attr.w_stride << " dims=";
    for (uint32_t i = 0; i < native_attr.n_dims; ++i)
      std::cout << native_attr.dims[i] << ",";
    std::cout << std::endl;
    if (native) {
      if (native_attr.fmt != RKNN_TENSOR_NC1HWC2 ||
          native_attr.type != RKNN_TENSOR_FLOAT16 || native_attr.n_dims != 5 ||
          native_attr.dims[0] != 1 ||
          native_attr.dims[1] != (Classes + 7) / 8 ||
          native_attr.dims[2] != 1 || native_attr.dims[3] < Frames ||
          native_attr.dims[4] != 8 ||
          size_t(native_attr.size_with_stride) != size_t(native_attr.dims[1]) *
                                                      native_attr.dims[3] * 8 *
                                                      sizeof(float16_t))
        throw std::runtime_error("Unsupported native logits layout");
      output_memory = rknn_create_mem(context, native_attr.size_with_stride);
      if (!output_memory)
        throw std::runtime_error("Cannot allocate native logits memory");
      checked(rknn_set_io_mem(context, output_memory, &native_attr),
              "bind output");
    }
    struct Recognition {
      std::string text;
      bool finite;
      double frontend_ms, input_ms, run_ms, output_ms, decode_ms;
    };
    auto recognize = [&](const std::vector<float> &window,
                         std::vector<float> &features) -> Recognition {
      const auto front_start = Clock::now();
      features = frontend(window);
      auto front_end = Clock::now();
      rknn_input input{};
      input.index = 0;
      input.type = RKNN_TENSOR_FLOAT32;
      input.fmt = RKNN_TENSOR_UNDEFINED;
      input.size = features.size() * sizeof(float);
      input.buf = features.data();
      checked(rknn_inputs_set(context, 1, &input), "inputs_set");
      // inputs_set refreshes job registers; bind the native output
      // afterwards.
      if (native)
        checked(rknn_set_io_mem(context, output_memory, &native_attr),
                "rebind output");
      auto input_end = Clock::now();
      checked(rknn_run(context, nullptr), "run");
      auto run_end = Clock::now();
      rknn_output output{};
      output.index = 0;
      output.want_float = 1;
      if (native)
        checked(
            rknn_mem_sync(context, output_memory, RKNN_MEMORY_SYNC_FROM_DEVICE),
            "sync output");
      else
        checked(rknn_outputs_get(context, 1, &output, nullptr), "outputs_get");
      auto model_end = Clock::now();
      if (!native && output.size != Frames * Classes * sizeof(float))
        throw std::runtime_error("Unexpected logits length");
      bool finite_output = true;
      std::string chunk =
          native ? decode_native(
                       static_cast<const float16_t *>(output_memory->virt_addr),
                       native_attr.dims[3], tokens, &finite_output)
                 : decode(static_cast<const float *>(output.buf), tokens);
      if (!native) {
        const float *values = static_cast<const float *>(output.buf);
        finite_output =
            std::all_of(values, values + Frames * Classes,
                        [](float value) { return std::isfinite(value); });
      }
      const auto decode_end = Clock::now();
      if (!native)
        checked(rknn_outputs_release(context, 1, &output), "release");
      return {std::move(chunk),           finite_output,
              ms(front_start, front_end), ms(front_end, input_end),
              ms(input_end, run_end),     ms(run_end, model_end),
              ms(model_end, decode_end)};
    };
    if (stream) {
      const size_t bytes_per_chunk = size_t(chunk_ms) * 32;
      std::vector<uint8_t> pcm(bytes_per_chunk);
      std::vector<float> window(160000), features;
      for (int warmup = 0; warmup < 2; ++warmup)
        if (!recognize(window, features).finite)
          throw std::runtime_error("Nonfinite logits during warmup");
      const auto ready = Clock::now();
      std::cout << "READY " << ms(program_start, ready) << std::endl;
      size_t position = 0, index = 0, invalid = 0;
      double first_text_ms = -1, processing_total = 0;
      for (;;) {
        std::cin.read(reinterpret_cast<char *>(pcm.data()), pcm.size());
        const size_t bytes = std::cin.gcount();
        if (std::cin.bad() || (std::cin.fail() && !std::cin.eof()))
          throw std::runtime_error("Cannot read PCM stream");
        if (bytes % 2 != 0)
          throw std::runtime_error("PCM stream ends with an incomplete sample");
        if (bytes == 0)
          break;
        const auto begin = Clock::now();
        std::fill(window.begin(), window.end(), 0);
        for (size_t i = 0; i < bytes / 2; ++i)
          window[i] = static_cast<int16_t>(u16(pcm.data() + 2 * i));
        auto result = recognize(window, features);
        std::string text = result.finite ? without_tags(result.text) : "";
        for (char &character : text)
          if (character == '\n' || character == '\r' || character == '\t')
            character = ' ';
        const auto end = Clock::now();
        const double elapsed = ms(ready, end);
        const double processing_ms = ms(begin, end);
        if (first_text_ms < 0 &&
            text.find_first_not_of(" \t\r\n") != std::string::npos)
          first_text_ms = elapsed;
        if (!result.finite)
          ++invalid;
        processing_total += processing_ms;
        std::cout << "CHUNK " << index++ << " " << position << " "
                  << position + bytes / 2 << " " << processing_ms << " "
                  << elapsed << "\t" << text << std::endl;
        position += bytes / 2;
        if (std::cin.eof())
          break;
      }
      std::cout << "STREAM_END {\"chunks\":" << index
                << ",\"audio_seconds\":" << position / 16000.0
                << ",\"processing_ms\":" << processing_total
                << ",\"first_text_ms\":" << first_text_ms
                << ",\"invalid_output_chunks\":" << invalid << "}" << std::endl;
      checked(rknn_destroy_mem(context, output_memory), "destroy output");
      output_memory = nullptr;
      checked(rknn_destroy(context), "destroy");
      context = 0;
      return invalid ? 3 : 0;
    }
    std::vector<double> front_ms, model_ms, decode_ms, total_ms;
    std::vector<double> input_ms, run_ms, output_ms;
    std::string text;
    size_t chunks = 1, invalid_chunks = 0;
    for (int run = -2; run < repeats; ++run) {
      auto start = Clock::now();
      auto ranges =
          long_audio
              ? segment(samples)
              : std::vector<std::pair<size_t, size_t>>{{0, samples.size()}};
      chunks = ranges.size();
      double front_total = ms(start, Clock::now());
      double input_total = 0, run_total = 0, output_total = 0, decode_total = 0;
      std::vector<float> last_input;
      std::vector<std::string> chunk_texts;
      text.clear();
      invalid_chunks = 0;
      for (auto range : ranges) {
        const auto front_start = Clock::now();
        std::vector<float> window(160000, 0);
        std::copy(samples.begin() + range.first, samples.begin() + range.second,
                  window.begin());
        front_total += ms(front_start, Clock::now());
        auto result = recognize(window, last_input);
        front_total += result.frontend_ms;
        input_total += result.input_ms;
        run_total += result.run_ms;
        output_total += result.output_ms;
        decode_total += result.decode_ms;
        if (!result.finite)
          ++invalid_chunks;
        chunk_texts.push_back(result.text);
        if (long_audio) {
          if (!text.empty())
            text += " ";
          text += without_tags(result.text);
        } else
          text = result.text;
      }
      auto end = Clock::now();
      if (run >= 0) {
        front_ms.push_back(front_total);
        model_ms.push_back(input_total + run_total + output_total);
        input_ms.push_back(input_total);
        run_ms.push_back(run_total);
        output_ms.push_back(output_total);
        decode_ms.push_back(decode_total);
        total_ms.push_back(ms(start, end));
      }
      if (run == repeats - 1) {
        if (argc == 10 && native && !long_audio) {
          std::ofstream raw(argv[9], std::ios::binary);
          raw.write(static_cast<const char *>(output_memory->virt_addr),
                    native_attr.size_with_stride);
          if (!raw)
            throw std::runtime_error("Cannot save native output");
        }
        std::ofstream file(argv[5], std::ios::binary);
        file.write(reinterpret_cast<const char *>(last_input.data()),
                   last_input.size() * sizeof(float));
        if (!file)
          throw std::runtime_error("Cannot save frontend input");
        if (long_audio)
          for (size_t i = 0; i < ranges.size(); ++i)
            std::cout << "CHUNK " << i << " " << ranges[i].first << " "
                      << ranges[i].second << " " << chunk_texts[i] << "\n";
      }
    }
    std::cout << "TEXT " << text << "\n{\"frontend_ms\":" << median(front_ms)
              << ",\"model_ms\":" << median(model_ms)
              << ",\"input_ms\":" << median(input_ms)
              << ",\"run_ms\":" << median(run_ms)
              << ",\"output_ms\":" << median(output_ms)
              << ",\"decode_ms\":" << median(decode_ms)
              << ",\"total_ms\":" << median(total_ms)
              << ",\"audio_seconds\":" << seconds
              << ",\"rtf\":" << median(total_ms) / 1000 / seconds
              << ",\"invalid_output_chunks\":" << invalid_chunks
              << ",\"chunks\":" << chunks
              << ",\"long_audio\":" << (long_audio ? "true" : "false")
              << ",\"output_mode\":\"" << output_mode << "\""
              << ",\"core_mask\":" << core << ",\"repeats\":" << repeats << "}"
              << std::endl;
    if (output_memory) {
      checked(rknn_destroy_mem(context, output_memory), "destroy output");
      output_memory = nullptr;
    }
    checked(rknn_destroy(context), "destroy");
    context = 0;
    if (invalid_chunks) {
      std::cerr << "Nonfinite logits in " << invalid_chunks << " audio chunks"
                << std::endl;
      return 3;
    }
    return 0;
  } catch (const std::exception &ex) {
    if (context && output_memory)
      rknn_destroy_mem(context, output_memory);
    if (context)
      rknn_destroy(context);
    std::cerr << ex.what() << std::endl;
    return 1;
  }
}
