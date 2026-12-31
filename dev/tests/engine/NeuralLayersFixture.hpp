#pragma once

// The Neural Engine programs of a small Muse Glimmer target (ops::NeuralLayers) from its GGUF's Q4_K tensors: what
// dev/tools/neural_layers.py writes for a checkpoint, with plain fp16 weights and the norms' epsilons, which a
// checkpoint's values make nothing of.

#include "GgufFixtures.hpp"
#include "GgufFormatReference.hpp"
#include "ane/Program.hpp"
#include "metal/abi/NeuralLayers.h"
#include "model/MuseGlimmer.hpp"
#include "ops/NeuralLayers.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::test {

// A MIL function over fp16 tensors.
class MilFunction final {
public:
  using Sizes = std::array<uint32_t, 4>;
  struct Value final {
    std::string name;
    Sizes sizes{};
  };

  explicit MilFunction(std::string name) : name_(std::move(name)) {}

  Value input(const std::string &name, Sizes sizes) {
    inputs_ += (inputs_.empty() ? "" : ", ") + type(sizes) + " " + name;
    return {name, sizes};
  }
  // The constant at `offset` of the program's one blob: the compiler takes no more than 15 files a function.
  Value constant(uint64_t offset, Sizes sizes) {
    return emit(sizes, "const()[name = string(\"" + next() + "\"), val = " + type(sizes) +
                           "(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" +
                           std::to_string(offset) + ")))]");
  }
  // The larger of x's and y's sizes: one of them may repeat.
  Value binary(const char *operation, const Value &x, const Value &y) {
    Sizes sizes;
    for (size_t axis = 0; axis < sizes.size(); ++axis) sizes[axis] = std::max(x.sizes[axis], y.sizes[axis]);
    return emit(sizes, std::string(operation) + "(x = " + x.name + ", y = " + y.name + ")");
  }
  Value binary(const char *operation, const Value &x, float y) {
    return emit(x.sizes, std::string(operation) + "(x = " + x.name + ", y = " + number(y) + ")");
  }
  Value tanh(const Value &x) { return emit(x.sizes, "tanh(x = " + x.name + ")"); }
  Value softmax(const Value &x) { return emit(x.sizes, "softmax(axis = int32(3), x = " + x.name + ")"); }
  Value reshape(const Value &x, Sizes sizes) {
    return emit(sizes, "reshape(shape = " + ints(sizes) + ", x = " + x.name + ")");
  }
  Value slice(const Value &x, uint32_t axis, uint32_t begin, uint32_t size) {
    Sizes first{}, sizes = x.sizes;
    first[axis] = begin;
    sizes[axis] = size;
    return emit(sizes, "slice_by_size(x = " + x.name + ", begin = " + ints(first) + ", size = " + ints(sizes) + ")");
  }
  Value join(uint32_t axis, const std::vector<Value> &values) {
    Sizes sizes = values.front().sizes;
    std::string names;
    sizes[axis] = 0;
    for (const Value &value : values) {
      sizes[axis] += value.sizes[axis];
      names += (names.empty() ? "" : ", ") + value.name;
    }
    return emit(sizes, "concat(axis = int32(" + std::to_string(axis) + "), interleave = bool(false), values = (" +
                           names + "))");
  }
  // x's channels times a matrix [outputs, inputs, 1, 1].
  Value project(const Value &x, const Value &matrix) {
    return emit({1, matrix.sizes[0], 1, x.sizes[3]},
                "conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(1), "
                "pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), "
                "strides = tensor<int32, [2]>([1, 1]), weight = " +
                    matrix.name + ", x = " + x.name + ")");
  }
  // x^T y, or x y^T.
  Value product(const Value &x, const Value &y, bool first) {
    const auto flag = [](bool value) { return std::string(value ? "bool(true)" : "bool(false)"); };
    return emit({1, x.sizes[1], x.sizes[first ? 3 : 2], y.sizes[first ? 3 : 2]},
                "matmul(transpose_x = " + flag(first) + ", transpose_y = " + flag(!first) + ", x = " + x.name +
                    ", y = " + y.name + ")");
  }
  // x over its root mean square along `axis`, where x is `raise` times what `epsilon` adds to the square of.
  Value norm(const Value &x, uint32_t axis, float raise, float epsilon) {
    Sizes sizes = x.sizes;
    sizes[axis] = 1;
    const Value mean = emit(sizes, "reduce_mean(axes = tensor<int32, [1]>([" + std::to_string(axis) +
                                       "]), keep_dims = bool(true), x = " + binary("mul", x, x).name + ")");
    const Value inverse = emit(sizes, "rsqrt(epsilon = " + number(0.0F) + ", x = " +
                                          binary("add", mean, epsilon * raise * raise).name + ")");
    return binary("mul", x, inverse);
  }

  [[nodiscard]] std::string end(const std::vector<std::pair<std::string, Value>> &results) {
    std::string names;
    for (const auto &[name, value] : results) {
      for (size_t at = 0; (at = lines_.find(value.name, at)) != std::string::npos; at += name.size())
        lines_.replace(at, value.name.size(), name);
      names += (names.empty() ? "" : ", ") + name;
    }
    return "func " + name_ + "<ios18>(" + inputs_ + ") {\n" + lines_ + "} -> (" + names + ");\n";
  }

private:
  static std::string ints(Sizes sizes) {
    std::string result = "tensor<int32, [4]>([";
    for (size_t axis = 0; axis < sizes.size(); ++axis) result += (axis ? ", " : "") + std::to_string(sizes[axis]);
    return result + "])";
  }
  static std::string type(Sizes sizes) {
    std::string result = "tensor<fp16, [";
    for (size_t axis = 0; axis < sizes.size(); ++axis) result += (axis ? ", " : "") + std::to_string(sizes[axis]);
    return result + "]>";
  }
  static std::string number(float value) {
    char text[32];
    std::snprintf(text, sizeof text, "fp16(%a)", double(static_cast<_Float16>(value)));
    return text;
  }
  // No name begins another.
  [[nodiscard]] std::string next() const { return "v" + std::to_string(values_) + "_"; }
  Value emit(Sizes sizes, const std::string &operation) {
    const std::string name = next();
    ++values_;
    lines_ += type(sizes) + " " + name + " = " + operation + ";\n";
    return {name, sizes};
  }

  std::string name_, inputs_, lines_;
  uint32_t values_ = 0;
};

class NeuralLayersFixture final {
public:
  // `layout`'s target of the tensors, whose rows of q and k hold each head's RoPE pairs adjacent; the draft reads every
  // layer. Programs begin at layer 0 and at each full layer.
  NeuralLayersFixture(const model::MuseGlimmerLayout &layout, std::vector<gguf_fixtures::Tensor> tensors)
      : layout_(layout), tensors_(std::move(tensors)) {}

  void write(const std::filesystem::path &root) {
    std::string manifest = "splash-neural-layers 2\nlayers " + text(layout_.layers) + "\nhidden " +
                           text(layout_.hiddenSize) + "\nwindow " + text(layout_.slidingWindow) +
                           "\nslice 16\nslice 64\nstep 16\nstep 32\n";
    for (uint32_t layer = 0; layer < layout_.layers; ++layer)
      manifest += (slides(layer) ? "sliding " + text(layer) + "\n" : "") + "captured " + text(layer) + "\n";
    for (uint32_t first = 0, end; first < layout_.layers; first = end) {
      for (end = first + 1; end < layout_.layers && slides(end); ++end) {}
      const std::filesystem::path directory = root / ops::NeuralLayers::kDirectory / ("p" + text(first));
      std::filesystem::create_directories(directory);
      offsets_.clear();
      blob_.clear();
      std::string mil = "program(1.3)\n{\n";
      for (const uint32_t rows : {16u, 64u}) {
        if (!first) mil += start(rows);
        for (uint32_t layer = first; layer < end; ++layer) mil += slice(layer, rows);
      }
      for (const uint32_t rows : {16u, 32u}) mil += step(first, end, rows);
      mil += "}\n";
      std::ofstream(directory / "model.mil") << mil;
      std::filesystem::create_directories(directory / "weights");
      std::ofstream(directory / "weights" / "weight.bin", std::ios::binary) << blob_;
      // The service keeps a compilation under the digest.
      manifest += "program p" + text(first) + " " + text(first) + " " + text(end - first) + " " +
                  std::to_string(blob_.size()) + " splash-test-" +
                  std::to_string(std::hash<std::string>{}(mil + blob_)) + "\n";
    }
    std::ofstream(root / ops::NeuralLayers::kDirectory / ops::NeuralLayers::kManifest) << manifest;
  }

private:
  using Value = MilFunction::Value;
  // What the fixture's small weights are multiplied by, as the Neural Engine flushes fp16's subnormals to zero.
  static constexpr float kRaisedQueries = 128.0F, kRaisedValues = 16.0F, kRaisedOutput = 1024.0F, kRaisedUp = 16.0F;
  static constexpr uint32_t kGroup = NEURAL_QUERY_HEADS / NEURAL_KV_HEADS, kHead = NEURAL_HEAD_DIMENSION;
  struct Projected final {
    Value q, gate, k, v;
  };

  static std::string text(uint32_t value) { return std::to_string(value); }
  [[nodiscard]] bool slides(uint32_t layer) const { return layout_.slidingLayers >> layer & 1; }

  // The model's row of a channel of q, its gate or o's inputs.
  static uint32_t headRow(uint32_t channel) {
    const uint32_t place = channel % (kGroup * kHead);
    return channel - place + place % kGroup * kHead + place / kGroup;
  }
  // The GGUF's row of the model's row of q or k.
  static uint32_t pairedRow(uint32_t row) {
    const uint32_t place = row % kHead;
    return row - place + place % (kHead / 2) * 2 + place / (kHead / 2);
  }
  static uint32_t same(uint32_t index) { return index; }

  // The constant of a tensor whose row r is the GGUF's row(r) and column c its column(c), times `raise`.
  Value weight(MilFunction &f, uint32_t layer, const std::string &name, float raise = 1.0F,
               uint32_t (*row)(uint32_t) = same, uint32_t (*column)(uint32_t) = same) {
    const std::string tensorName = "blk." + text(layer) + "." + name + ".weight";
    const auto tensor = std::ranges::find(tensors_, tensorName, &gguf_fixtures::Tensor::name);
    if (tensor == tensors_.end()) throw std::runtime_error("the fixture has no " + tensorName);
    const auto columns = static_cast<uint32_t>(tensor->dims[0]);
    const uint32_t rows = tensor->dims.size() > 1 ? static_cast<uint32_t>(tensor->dims[1]) : 1;
    const auto [at, added] = offsets_.try_emplace(tensorName);
    if (added) {
      std::vector<_Float16> values;
      std::vector<float> read(columns);
      for (uint32_t r = 0; r < rows; ++r) {
        if (rows == 1)
          std::memcpy(read.data(), tensor->data.data(), columns * sizeof(float));
        else
          gguf_reference::rowValues(gguf_reference::Q4K,
                                    tensor->data.data() +
                                        uint64_t{row(r)} * gguf_reference::rowBytes(gguf_reference::Q4K, columns),
                                    columns, read.data());
        for (uint32_t c = 0; c < columns; ++c) values.push_back(static_cast<_Float16>(read[column(c)] * raise));
      }
      at->second = append(values);
    }
    return f.constant(at->second, MilFunction::Sizes{rows, columns, 1, 1});
  }

  // Adds the record of a blob of one constant to the program's; returns its offset.
  uint64_t append(std::span<const _Float16> values) {
    const std::vector<uint8_t> one = ane::constantBlob(values);
    if (blob_.empty()) blob_.assign(one.begin(), one.begin() + ane::kConstantOffset);
    const uint64_t offset = blob_.size();
    blob_.append(one.begin() + ane::kConstantOffset, one.end());
    blob_.resize((blob_.size() + 63) / 64 * 64);
    // Where the file holds the values, which a record names 16 bytes in, and how many records it has.
    uint64_t data;
    std::memcpy(&data, blob_.data() + offset + 16, sizeof data);
    data += offset - ane::kConstantOffset;
    std::memcpy(blob_.data() + offset + 16, &data, sizeof data);
    const auto records = static_cast<uint32_t>(offsets_.size());
    std::memcpy(blob_.data(), &records, sizeof records);
    return offset;
  }

  // 2 sigmoid(x) is 1 + tanh(x / 2).
  static Value twiceSigmoid(MilFunction &f, const Value &half) { return f.binary("add", f.tanh(half), 1.0F); }

  // q and k times kRaisedQueries, v times kRaisedValues.
  Projected project(MilFunction &f, uint32_t layer, const Value &stream) {
    const Value x = f.binary("mul", f.norm(stream, 1, 1.0F, float(layout_.rmsEpsilon)), weight(f, layer, "attn_norm"));
    const auto by = [&](const char *name, float raise, uint32_t (*row)(uint32_t)) {
      return f.project(x, weight(f, layer, name, raise, row));
    };
    return {by("attn_q", kRaisedQueries, [](uint32_t channel) { return pairedRow(headRow(channel)); }),
            by("attn_gate", 1.0F, headRow), by("attn_k", kRaisedQueries, pairedRow), by("attn_v", kRaisedValues, same)};
  }
  Value projections(MilFunction &f, uint32_t layer, const Value &stream) {
    const Projected p = project(f, layer, stream);
    return f.join(1, {f.binary("mul", p.q, 1 / kRaisedQueries), p.gate, f.binary("mul", p.k, 1 / kRaisedQueries),
                      f.binary("mul", p.v, 1 / kRaisedValues)});
  }

  // What a layer does from its gated heads on.
  Value rest(MilFunction &f, uint32_t layer, const Value &stream, const Value &heads) {
    const auto residual = [&](const Value &to, const Value &change, const char *norm) {
      return f.binary("add", to, f.binary("mul", f.norm(change, 1, kRaisedOutput, float(layout_.postNormEpsilon)),
                                          weight(f, layer, norm)));
    };
    const Value attended = residual(
        stream, f.project(heads, weight(f, layer, "attn_output", kRaisedOutput, same, headRow)), "post_attention_norm");
    const Value x = f.binary("mul", f.norm(attended, 1, 1.0F, float(layout_.rmsEpsilon)), weight(f, layer, "ffn_norm"));
    const Value half = f.binary("mul", f.project(x, weight(f, layer, "ffn_gate")), 0.5F);
    const Value silu = f.binary("mul", half, twiceSigmoid(f, half));
    const Value product = f.binary("mul", silu, f.project(x, weight(f, layer, "ffn_up", kRaisedUp)));
    return residual(attended, f.project(product, weight(f, layer, "ffn_down", kRaisedOutput / kRaisedUp)),
                    "post_ffw_norm");
  }

  // Layer 0's projections.
  std::string start(uint32_t rows) {
    MilFunction f("first_r" + text(rows));
    const Value x = f.input("x", {1, layout_.hiddenSize, 1, rows});
    return f.end({{"projections", projections(f, 0, x)}});
  }

  std::string slice(uint32_t layer, uint32_t rows) {
    MilFunction f("l" + text(layer) + "_r" + text(rows));
    const Value x = f.input("x", {1, layout_.hiddenSize, 1, rows});
    const Value y = rest(f, layer, x, f.input("heads", {1, NEURAL_HEADS_WIDTH, 1, rows}));
    std::vector<std::pair<std::string, Value>> results{{"y", y}};
    if (layer + 1 < layout_.layers) results.emplace_back("projections", projections(f, layer + 1, y));
    return f.end(results);
  }

  std::string step(uint32_t first, uint32_t end, uint32_t rows) {
    const uint32_t window = layout_.slidingWindow, whole = end - first - !slides(first);
    MilFunction f("step_r" + text(rows));
    Value stream = f.input("x", {1, layout_.hiddenSize, 1, rows}), given, kv, mask, rope;
    if (!slides(first)) given = f.input("heads", {1, NEURAL_HEADS_WIDTH, 1, rows});
    if (whole) {
      kv = f.input("kv", {1, NEURAL_KV_CHANNELS * whole, 1, window});
      mask = f.reshape(f.input("mask", {1, rows, 1, window + rows}), {1, 1, rows, window + rows});
      rope = f.reshape(f.input("rope", {1, kHead, 1, kGroup * rows}), {1, 1, kHead, kGroup * rows});
    }
    // x's first and second halves of a head, turned by the rows' angles.
    const auto rotate = [&](const Value &x) {
      const uint32_t half = kHead / 2, width = x.sizes[3];
      const Value a = f.slice(x, 2, 0, half), b = f.slice(x, 2, half, half);
      const Value cosine = f.slice(f.slice(rope, 2, 0, half), 3, 0, width);
      const Value sine = f.slice(f.slice(rope, 2, half, half), 3, 0, width);
      return f.join(2, {f.binary("sub", f.binary("mul", a, cosine), f.binary("mul", b, sine)),
                        f.binary("add", f.binary("mul", b, cosine), f.binary("mul", a, sine))});
    };
    std::vector<Value> own, captured;
    for (uint32_t layer = first, at = 0; layer < end; ++layer) {
      Value heads = given;
      if (slides(layer)) {
        const Projected p = project(f, layer, stream);
        const float epsilon = float(layout_.rmsEpsilon);
        const auto normed = [&](const Value &x, uint32_t width) {
          return rotate(f.norm(f.reshape(x, {1, NEURAL_KV_HEADS, kHead, width}), 2, kRaisedQueries, epsilon));
        };
        const Value q = f.binary("mul", normed(p.q, kGroup * rows),
                                 model::MuseGlimmerLayout::queryScale / std::sqrt(float(kHead)));
        const Value k = normed(p.k, rows);
        const Value v = f.binary("mul", f.reshape(p.v, {1, NEURAL_KV_HEADS, kHead, rows}), 1 / kRaisedValues);
        const Value past = f.reshape(f.slice(kv, 1, NEURAL_KV_CHANNELS * at++, NEURAL_KV_CHANNELS),
                                     {1, 2 * NEURAL_KV_HEADS, kHead, window});
        const Value keys = f.join(3, {f.slice(past, 1, 0, NEURAL_KV_HEADS), k});
        const Value values = f.join(3, {f.slice(past, 1, NEURAL_KV_HEADS, NEURAL_KV_HEADS), v});
        const Value scores = f.product(q, keys, true);
        const Value masked = f.binary("add", f.reshape(scores, {NEURAL_KV_HEADS, kGroup, rows, window + rows}), mask);
        const Value attended = f.product(values, f.reshape(f.softmax(masked), scores.sizes), false);
        const Value half = f.binary("mul", f.reshape(attended, {1, NEURAL_HEADS_WIDTH, 1, rows}), 0.5F);
        heads = f.binary("mul", half, twiceSigmoid(f, f.binary("mul", p.gate, 0.5F)));
        for (const Value &value : {k, v}) own.push_back(f.reshape(value, {1, NEURAL_KV_HEADS * kHead, 1, rows}));
      }
      stream = rest(f, layer, stream, heads);
      captured.push_back(stream);
    }
    std::vector<Value> others = own;
    others.insert(others.end(), captured.begin(), captured.end());
    if (end < layout_.layers) others.push_back(projections(f, end, stream));
    return f.end({{"y", stream}, {"rest", f.join(1, others)}});
  }

  model::MuseGlimmerLayout layout_;
  std::vector<gguf_fixtures::Tensor> tensors_;
  // The program's being written: its blob, and where that holds each tensor.
  std::string blob_;
  std::map<std::string, uint64_t> offsets_;
};

} // namespace splash::test
