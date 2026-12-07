#include "pocketfft_hdronly.h"
#include "rknn_api.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr size_t kRate = 16000;
constexpr size_t kWindow = 400;
constexpr size_t kHop = 160;
constexpr size_t kBins = 201;
constexpr size_t kMel = 128;
constexpr size_t kChunk = 100;
constexpr size_t kWidth = 2048;
constexpr size_t kMaxTokensPerChunk = (kChunk + 7) / 8;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[values.size() / 2] + values[(values.size() - 1) / 2]) / 2;
}

void read_exact(std::istream& stream, void* data, size_t bytes) {
    if (!stream.read(static_cast<char*>(data), bytes))
        throw std::runtime_error("Missing or truncated input data");
}

uint32_t read_le(const uint8_t* data, size_t size) {
    uint32_t value = 0;
    for (size_t i = 0; i < size; ++i)
        value |= uint32_t(data[i]) << (8 * i);
    return value;
}

std::vector<float> read_wav(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("Cannot open WAV: " + path.string());
    std::array<uint8_t, 12> header{};
    read_exact(file, header.data(), header.size());
    if (std::memcmp(header.data(), "RIFF", 4) || std::memcmp(header.data() + 8, "WAVE", 4))
        throw std::runtime_error("Expected a RIFF WAV");

    bool valid_format = false;
    std::vector<float> samples;
    while (file.peek() != EOF) {
        std::array<uint8_t, 8> chunk{};
        read_exact(file, chunk.data(), chunk.size());
        const size_t bytes = read_le(chunk.data() + 4, 4);
        if (!std::memcmp(chunk.data(), "fmt ", 4)) {
            if (bytes < 16)
                throw std::runtime_error("Invalid WAV format chunk");
            std::array<uint8_t, 16> format{};
            read_exact(file, format.data(), format.size());
            valid_format = read_le(format.data(), 2) == 1 &&
                read_le(format.data() + 2, 2) == 1 && read_le(format.data() + 4, 4) == kRate &&
                read_le(format.data() + 12, 2) == 2 && read_le(format.data() + 14, 2) == 16;
            file.seekg(bytes - format.size(), std::ios::cur);
        } else if (!std::memcmp(chunk.data(), "data", 4)) {
            if (bytes % 2 || bytes > (1u << 29))
                throw std::runtime_error("Invalid WAV data chunk size");
            std::vector<uint8_t> pcm(bytes);
            read_exact(file, pcm.data(), pcm.size());
            samples.resize(bytes / 2);
            for (size_t i = 0; i < samples.size(); ++i) {
                const int32_t value = read_le(pcm.data() + 2 * i, 2);
                samples[i] = (value < 32768 ? value : value - 65536) / 32768.0f;
            }
        } else {
            file.seekg(bytes, std::ios::cur);
        }
        if (bytes % 2)
            file.get();
    }
    if (!valid_format || samples.empty())
        throw std::runtime_error("Use a nonempty 16 kHz mono PCM16 WAV");
    return samples;
}

class LogMel {
public:
    explicit LogMel(const fs::path& path) {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open Mel filter bank: " + path.string());
        for (size_t bin = 0; bin < kBins; ++bin) {
            for (size_t mel = 0; mel < kMel; ++mel) {
                float weight;
                read_exact(file, &weight, sizeof(weight));
                if (!std::isfinite(weight) || weight < 0)
                    throw std::runtime_error("Invalid Mel filter weight");
                if (weight > 0)
                    filters_[mel].emplace_back(bin, weight);
            }
        }
        if (file.peek() != EOF)
            throw std::runtime_error("Unexpected Mel filter bank size");
        for (size_t i = 0; i < window_.size(); ++i)
            window_[i] = 0.5 - 0.5 * std::cos(2 * std::acos(-1.0) * i / kWindow);
    }

    std::vector<float> operator()(const float* samples, size_t count) const {
        const size_t frames = (count + kHop - 1) / kHop;
        const size_t padded = std::max<size_t>(30, (count + kRate - 1) / kRate) * kRate;
        std::vector<float> output(kMel * frames);
        std::array<double, kWindow> input{};
        std::array<std::complex<double>, kBins> spectrum{};
        std::array<float, kBins> power{};
        const pocketfft::shape_t shape{kWindow};
        const pocketfft::stride_t input_stride{sizeof(double)};
        const pocketfft::stride_t output_stride{sizeof(std::complex<double>)};
        float peak = -10.0f;

        // Only frames touching the original samples can exceed the log floor.
        const size_t active = count == padded ? padded / kHop :
            std::min(padded / kHop, (count + kWindow / 2 - 1) / kHop + 1);
        for (size_t frame = 0; frame < active; ++frame) {
            for (size_t i = 0; i < kWindow; ++i) {
                auto index = int64_t(frame * kHop + i) - int64_t(kWindow / 2);
                if (index < 0)
                    index = -index;
                else if (size_t(index) >= padded)
                    index = 2 * padded - 2 - index;
                input[i] = size_t(index) < count ? samples[index] * window_[i] : 0;
            }
            pocketfft::r2c(shape, input_stride, output_stride, 0, true,
                           input.data(), spectrum.data(), 1.0);
            for (size_t bin = 0; bin < kBins; ++bin)
                power[bin] = std::norm(spectrum[bin]);
            for (size_t mel = 0; mel < kMel; ++mel) {
                float energy = 0;
                for (const auto& [bin, weight] : filters_[mel])
                    energy += power[bin] * weight;
                const float value = std::log10(std::max(energy, 1e-10f));
                peak = std::max(peak, value);
                if (frame < frames)
                    output[mel * frames + frame] = value;
            }
        }
        for (auto& value : output)
            value = (std::max(value, peak - 8) + 4) / 4;
        return output;
    }

private:
    std::array<std::vector<std::pair<size_t, float>>, kMel> filters_;
    std::array<float, kWindow> window_{};
};

void check(int result, const char* call) {
    if (result != RKNN_SUCC)
        throw std::runtime_error(std::string(call) + " failed: " + std::to_string(result));
}

class Encoder {
public:
    explicit Encoder(const fs::path& path) {
        std::string model = path.string();
        check(rknn_init(&context_, model.data(), 0, 0, nullptr), "rknn_init");
    }

    explicit Encoder(Encoder& source) {
        check(rknn_dup_context(&source.context_, &context_), "rknn_dup_context");
    }

    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;
    ~Encoder() { rknn_destroy(context_); }

    void configure(rknn_core_mask core) {
        check(rknn_set_core_mask(context_, core), "rknn_set_core_mask");
        rknn_input_output_num count{};
        check(rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)), "rknn_query");
        if (count.n_input != 1 || count.n_output < 1 || count.n_output > 2)
            throw std::runtime_error("Unexpected encoder input or output count");
        output_count_ = count.n_output;
        rknn_tensor_attr attr{};
        check(rknn_query(context_, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr)), "rknn_query input");
        if (attr.n_elems != kMel * kChunk)
            throw std::runtime_error("Expected an encoder with a 128 x 100 Mel input");
        format_ = attr.fmt;
        check(rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)), "rknn_query output");
        if (attr.n_elems != kWidth * kMaxTokensPerChunk)
            throw std::runtime_error("Unexpected encoder embedding size");
    }

    std::vector<float> encode(const std::vector<float>& mel, size_t chunk) {
        const size_t frames = mel.size() / kMel;
        const size_t offset = chunk * kChunk;
        const size_t take = std::min(kChunk, frames - offset);
        std::array<float, kMel * kChunk> features{};
        for (size_t bin = 0; bin < kMel; ++bin)
            std::copy_n(mel.data() + bin * frames + offset, take, features.data() + bin * kChunk);
        rknn_input input{};
        input.buf = features.data();
        input.size = sizeof(features);
        input.type = RKNN_TENSOR_FLOAT32;
        input.fmt = format_;
        check(rknn_inputs_set(context_, 1, &input), "rknn_inputs_set");
        check(rknn_run(context_, nullptr), "rknn_run");
        std::array<rknn_output, 2> outputs{};
        for (uint32_t i = 0; i < output_count_; ++i) {
            outputs[i].index = i;
            outputs[i].want_float = 1;
        }
        check(rknn_outputs_get(context_, output_count_, outputs.data(), nullptr), "rknn_outputs_get");
        struct OutputGuard {
            rknn_context context;
            uint32_t count;
            rknn_output* data;
            ~OutputGuard() { rknn_outputs_release(context, count, data); }
        } guard{context_, output_count_, outputs.data()};
        size_t valid = (take + 7) / 8;
        if (output_count_ == 2) {
            if (!outputs[1].buf || outputs[1].size < sizeof(float))
                throw std::runtime_error("Missing encoder output length");
            const float length = *static_cast<const float*>(outputs[1].buf);
            if (!std::isfinite(length) || length < 1 || length > kMaxTokensPerChunk || std::floor(length) != length)
                throw std::runtime_error("Invalid encoder output length");
            valid = static_cast<size_t>(length);
        }
        const auto* data = static_cast<const float*>(outputs[0].buf);
        if (!data || outputs[0].size < valid * kWidth * sizeof(float))
            throw std::runtime_error("Missing encoder output data");
        return {data, data + valid * kWidth};
    }

private:
    rknn_context context_{};
    uint32_t output_count_{};
    rknn_tensor_format format_{};
};

class EncoderPool {
public:
    explicit EncoderPool(const fs::path& path, size_t count) {
        encoders_.push_back(std::make_unique<Encoder>(path));
        for (size_t i = 1; i < count; ++i)
            encoders_.push_back(std::make_unique<Encoder>(*encoders_.front()));
        const rknn_core_mask masks[]{RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
        for (size_t i = 0; i < count; ++i)
            encoders_[i]->configure(masks[i]);
    }

    std::vector<std::vector<float>> encode(const std::vector<float>& mel) {
        const size_t chunks = (mel.size() / kMel + kChunk - 1) / kChunk;
        const size_t lanes = std::min(chunks, encoders_.size());
        std::vector<std::vector<float>> result(chunks);
        auto run = [&](size_t lane) {
            for (size_t chunk = lane; chunk < chunks; chunk += lanes)
                result[chunk] = encoders_[lane]->encode(mel, chunk);
        };
        std::vector<std::future<void>> jobs;
        for (size_t i = 1; i < lanes; ++i)
            jobs.push_back(std::async(std::launch::async, run, i));
        run(0);
        for (auto& job : jobs)
            job.get();
        return result;
    }

private:
    std::vector<std::unique_ptr<Encoder>> encoders_;
};

struct Options {
    fs::path wav, encoder, decoder, assets, runner, segments;
    size_t context = 4096, max_tokens = 1024, repeats = 1;
    double segment_seconds = 0;
};

size_t positive_integer(const std::string& text) {
    size_t end = 0;
    const auto number = std::stoll(text, &end);
    if (end != text.size() || number <= 0)
        throw std::runtime_error("Expected a positive integer: " + text);
    return number;
}

Options parse_options(int argc, char** argv) {
    Options args;
    args.wav = argv[1];
    for (int i = 2; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc)
            throw std::runtime_error("Missing value for " + key);
        const std::string value = argv[i + 1];
        if (key == "--encoder") args.encoder = value;
        else if (key == "--decoder") args.decoder = value;
        else if (key == "--assets") args.assets = value;
        else if (key == "--runner") args.runner = value;
        else if (key == "--segments") args.segments = value;
        else if (key == "--context") args.context = positive_integer(value);
        else if (key == "--max-tokens") args.max_tokens = positive_integer(value);
        else if (key == "--repeats") args.repeats = positive_integer(value);
        else if (key == "--segment-seconds") {
            size_t end = 0;
            args.segment_seconds = std::stod(value, &end);
            if (end != value.size() || !std::isfinite(args.segment_seconds) || args.segment_seconds < 0)
                throw std::runtime_error("Invalid segment duration");
        } else {
            throw std::runtime_error("Unknown option: " + key);
        }
    }
    if (args.encoder.empty() || args.decoder.empty() || args.assets.empty())
        throw std::runtime_error("--encoder, --decoder and --assets are required");
    if (args.segment_seconds && !args.segments.empty())
        throw std::runtime_error("Choose only one segmentation option");
    if (args.runner.empty())
        args.runner = fs::read_symlink("/proc/self/exe").parent_path() / "qwen3_asr";
    return args;
}

using Range = std::pair<size_t, size_t>;
std::vector<Range> segment_ranges(size_t size, const Options& args) {
    std::vector<Range> ranges;
    if (!args.segments.empty()) {
        std::ifstream file(args.segments);
        const auto json = Json::parse(file);
        if (!json.is_array())
            throw std::runtime_error("Expected an array of PCM sample ranges");
        size_t current = 0;
        for (const auto& item : json) {
            if (!item.is_array() || item.size() != 2 || !item[0].is_number_unsigned() ||
                !item[1].is_number_unsigned())
                throw std::runtime_error("Expected [start, end] integer sample ranges");
            const auto begin = item[0].get<size_t>();
            const auto end = item[1].get<size_t>();
            if (begin != current || begin >= end || end > size)
                throw std::runtime_error("PCM sample ranges must be contiguous and nonempty");
            ranges.emplace_back(begin, end);
            current = end;
        }
        if (current != size)
            throw std::runtime_error("PCM sample ranges must cover the entire WAV");
    } else {
        const size_t step = args.segment_seconds > 0 ?
            std::llround(std::min(double(size), args.segment_seconds * kRate)) : size;
        if (!step)
            throw std::runtime_error("Segment duration is shorter than one PCM sample");
        for (size_t begin = 0; begin < size; begin += step)
            ranges.emplace_back(begin, std::min(size, begin + step));
    }
    return ranges;
}

class TempDirectory {
public:
    TempDirectory() {
        auto pattern = (fs::temp_directory_path() / "qwen3-asr-XXXXXX").string();
        const char* dir = mkdtemp(pattern.data());
        if (!dir)
            throw std::runtime_error("Cannot create temporary directory");
        path = dir;
    }

    ~TempDirectory() {
        std::error_code error;
        fs::remove_all(path, error);
    }
    fs::path path;
};

void prepare_audio(const Options& args, const fs::path& directory) {
    const auto samples = read_wav(args.wav);
    const auto ranges = segment_ranges(samples.size(), args);
    const LogMel log_mel(args.assets / "mel_filters.f32");
    size_t max_samples = 0;
    for (const auto& [begin, end] : ranges)
        max_samples = std::max(max_samples, end - begin);
    const auto start = Clock::now();
    EncoderPool pool(args.encoder, std::min<size_t>(3, (max_samples + kHop * kChunk - 1) / (kHop * kChunk)));
    Json manifest{{"encoder_load_ms", elapsed_ms(start)}, {"segments", Json::array()}};

    for (const auto& [begin, end] : ranges) {
        const bool warmup = begin == 0;
        std::vector<double> mel_ms, encoder_ms;
        std::vector<std::vector<float>> encoded;
        for (size_t i = 0; i < args.repeats + warmup; ++i) {
            const auto mel_start = Clock::now();
            const auto mel = log_mel(samples.data() + begin, end - begin);
            const auto encoder_start = Clock::now();
            encoded = pool.encode(mel);
            if (!warmup || i != 0) {
                mel_ms.push_back(std::chrono::duration<double, std::milli>(encoder_start - mel_start).count());
                encoder_ms.push_back(elapsed_ms(encoder_start));
            }
        }

        const auto filename = "audio_" + std::to_string(begin) + ".f32";
        std::ofstream file(directory / filename, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        for (const auto& chunk : encoded)
            file.write(reinterpret_cast<const char*>(chunk.data()), chunk.size() * sizeof(float));
        file.close();
        manifest["segments"].push_back({
            {"audio", filename}, {"start_sample", begin}, {"end_sample", end},
            {"mel_ms", median(mel_ms)}, {"encoder_ms", median(encoder_ms)},
        });
    }
    std::ofstream file(directory / "manifest.json");
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << manifest;
    file.close();
}

int run_decoder(const Options& args, const fs::path& directory) {
    std::vector<std::string> command{
        fs::absolute(args.runner).string(), args.decoder.string(),
        "--audio-manifest", (directory / "manifest.json").string(),
        "--tokenizer", (args.assets / "tokenizer.json").string(),
        "--audio-pad", "151676", "--context", std::to_string(args.context),
        "--max-tokens", std::to_string(args.max_tokens), "--repeats", std::to_string(args.repeats),
        "--npu-mask", "7",
    };
    std::vector<char*> argv;
    for (auto& arg : command)
        argv.push_back(arg.data());
    argv.push_back(nullptr);
    const pid_t child = fork();
    if (child < 0)
        throw std::runtime_error("Cannot start decoder process");
    if (child == 0) {
        execv(argv.front(), argv.data());
        std::perror("Cannot execute qwen3_asr");
        _exit(127);
    }
    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR)
            throw std::runtime_error("Cannot wait for decoder process");
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cerr << "Usage: qwen3_asr_audio input.wav --encoder MODEL --decoder DIR --assets DIR\n"
                     "       [--context N] [--max-tokens N] [--repeats N] [--runner PATH]\n"
                     "       [--segment-seconds S | --segments JSON]\n";
        return argc < 2 ? 2 : 0;
    }
    try {
        const auto args = parse_options(argc, argv);
        const TempDirectory temporary;
        prepare_audio(args, temporary.path);
        return run_decoder(args, temporary.path);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
