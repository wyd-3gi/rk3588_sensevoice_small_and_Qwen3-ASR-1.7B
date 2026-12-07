#include "rknn_api.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void checked(int code, const char *operation) {
  if (code)
    throw std::runtime_error(std::string(operation) + " returned " +
                             std::to_string(code));
}
template <class T>
static std::vector<T> read(const std::string &path, size_t count) {
  std::ifstream file(path, std::ios::binary);
  std::vector<T> result(count);
  if (!file.read(reinterpret_cast<char *>(result.data()), count * sizeof(T)))
    throw std::runtime_error("Cannot read complete input " + path);
  return result;
}
int main(int argc, char **argv) {
  rknn_context ctx = 0;
  try {
    if (argc != 7)
      throw std::runtime_error("Usage: sensevoice_bench MODEL INPUT.f32 "
                               "MASK.u8 OUTPUT.f32 CORE_MASK REPEATS");
    int mask = std::stoi(argv[5]), repeats = std::stoi(argv[6]);
    if ((mask != 1 && mask != 3 && mask != 7) || repeats < 1 || repeats > 1000)
      throw std::runtime_error(
          "CORE_MASK must be 1, 3 or 7; REPEATS must be 1–1000");
    Dl_info runtime_info{};
    if (dladdr(dlsym(RTLD_DEFAULT, "rknn_init"), &runtime_info) &&
        runtime_info.dli_fname)
      std::cout << "RUNTIME " << runtime_info.dli_fname << std::endl;
    checked(rknn_init(&ctx, argv[1], 0, 0, nullptr), "init");
    checked(rknn_set_core_mask(ctx, mask == 7 ? RKNN_NPU_CORE_0_1_2
                                              : (mask == 3 ? RKNN_NPU_CORE_0_1
                                                           : RKNN_NPU_CORE_0)),
            "core mask");
    rknn_input_output_num counts{};
    checked(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts)),
            "input/output count");
    if (counts.n_input < 1 || counts.n_input > 2 || counts.n_output != 1)
      throw std::runtime_error("Unexpected model interface");
    std::vector<rknn_tensor_attr> attrs(counts.n_input);
    std::vector<rknn_input> inputs(counts.n_input);
    std::vector<float> data;
    std::vector<uint8_t> valid;
    for (uint32_t i = 0; i < counts.n_input; ++i) {
      attrs[i].index = i;
      checked(
          rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &attrs[i], sizeof(attrs[i])),
          "input attr");
      std::cout << "INPUT " << i << " " << attrs[i].name
                << " elements=" << attrs[i].n_elems << " type=" << attrs[i].type
                << " fmt=" << attrs[i].fmt << " shape=";
      for (uint32_t d = 0; d < attrs[i].n_dims; ++d)
        std::cout << (d ? "," : "") << attrs[i].dims[d];
      std::cout << std::endl;
      auto &in = inputs[i];
      in.index = i;
      in.fmt = attrs[i].n_dims == 4 ? RKNN_TENSOR_NCHW : RKNN_TENSOR_UNDEFINED;
      if (std::string(attrs[i].name) == "x_masks") {
        valid = read<uint8_t>(argv[3], attrs[i].n_elems);
        in.buf = valid.data();
        in.size = valid.size();
        in.type = RKNN_TENSOR_BOOL;
      } else {
        data = read<float>(argv[2], attrs[i].n_elems);
        if (attrs[i].n_dims == 4 && attrs[i].fmt == RKNN_TENSOR_NHWC) {
          // Raw probe files use logical NCHW; the RKNN input API uses NHWC.
          auto packed = data;
          size_t n = attrs[i].dims[0], h = attrs[i].dims[1],
                 w = attrs[i].dims[2], c = attrs[i].dims[3];
          for (size_t batch = 0; batch < n; ++batch)
            for (size_t pos = 0; pos < h * w; ++pos)
              for (size_t channel = 0; channel < c; ++channel)
                packed[(batch * h * w + pos) * c + channel] =
                    data[(batch * c + channel) * h * w + pos];
          data.swap(packed);
          in.fmt = RKNN_TENSOR_NHWC;
        }
        in.buf = data.data();
        in.size = data.size() * sizeof(float);
        in.type = RKNN_TENSOR_FLOAT32;
      }
    }
    rknn_tensor_attr output_attr{};
    checked(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attr,
                       sizeof(output_attr)),
            "output attr");
    std::cout << "OUTPUT fmt=" << output_attr.fmt << " shape=";
    for (uint32_t d = 0; d < output_attr.n_dims; ++d)
      std::cout << (d ? "," : "") << output_attr.dims[d];
    std::cout << std::endl;
    std::vector<double> elapsed;
    std::vector<float> final;
    for (int run = -2; run < repeats; ++run) {
      auto start = std::chrono::steady_clock::now();
      checked(rknn_inputs_set(ctx, counts.n_input, inputs.data()),
              "inputs_set");
      checked(rknn_run(ctx, nullptr), "run");
      rknn_output output{};
      output.index = 0;
      output.want_float = 1;
      checked(rknn_outputs_get(ctx, 1, &output, nullptr), "outputs_get");
      auto end = std::chrono::steady_clock::now();
      double ms =
          std::chrono::duration<double, std::milli>(end - start).count();
      if (run >= 0)
        elapsed.push_back(ms);
      if (run == repeats - 1) {
        const auto *values = static_cast<float *>(output.buf);
        final.assign(values, values + output.size / sizeof(float));
      }
      checked(rknn_outputs_release(ctx, 1, &output), "outputs_release");
    }
    std::ofstream out(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char *>(final.data()),
              final.size() * sizeof(float));
    if (!out)
      throw std::runtime_error("Cannot write output");
    auto sorted = elapsed;
    std::sort(sorted.begin(), sorted.end());
    std::cout << "{\"core_mask\":" << mask << ",\"repeats\":" << repeats
              << ",\"output_elements\":" << final.size()
              << ",\"median_ms\":" << sorted[sorted.size() / 2]
              << ",\"min_ms\":" << sorted.front()
              << ",\"max_ms\":" << sorted.back() << ",\"runs_ms\":[";
    for (size_t i = 0; i < elapsed.size(); ++i)
      std::cout << (i ? "," : "") << elapsed[i];
    std::cout << "]}" << std::endl;
    checked(rknn_destroy(ctx), "destroy");
    ctx = 0;
    return 0;
  } catch (const std::exception &error) {
    if (ctx)
      rknn_destroy(ctx);
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
