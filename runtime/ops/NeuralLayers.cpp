#include "ops/NeuralLayers.hpp"

#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/NeuralLayers.h"
#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

// How long an evaluation may run once released, within Metal's limit for the command buffer that waits for it.
constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
// For compiling and loading one program, so long that only a service that stopped answering runs out of it.
constexpr auto kProgramLimit = std::chrono::seconds(300);
// For unloading a program on the idle release or loading it again, while the engine's loop waits.
constexpr auto kReloadLimit = std::chrono::seconds(10);
// The least rows of a prompt command run in two parts: below, a part's evaluations are too short to overlap.
constexpr uint32_t kTwoPartRows = 256;
// How many layers share a command buffer: each costs the GPU some 50 us, and an early first one starts it sooner.
constexpr uint32_t kBufferLayers = 8;

constexpr uint32_t kGroup = NEURAL_QUERY_HEADS / NEURAL_KV_HEADS;
constexpr metal::DispatchSize kTileThreads{NEURAL_TILE, NEURAL_TILE_ROWS, 1};
metal::DispatchSize tiles(uint32_t rows, uint32_t channels) {
  return {(rows + NEURAL_TILE - 1) / NEURAL_TILE, channels / NEURAL_TILE, 1};
}

uint32_t halves(const ane::Surface &surface) {
  return surface.strideBytes / static_cast<uint32_t>(sizeof(_Float16));
}

// The gated heads of a part's rows from row `first` on.
NeuralRowsParams headRows(uint32_t rows, uint32_t first, const ane::Surface &surface) {
  return {.rows = rows, .first = first * NEURAL_HEADS_WIDTH, .pitch = NEURAL_HEADS_WIDTH,
          .by_head = NEURAL_HEADS_WIDTH, .row = 0, .channel = 0, .stride = halves(surface)};
}

// What a layer projects of a part's rows from row `first` on, from channel `channel` of the surface.
NeuralRowsParams projectedRows(uint32_t rows, uint32_t first, const ane::Surface &surface, uint32_t channel) {
  return {.rows = rows, .first = first * NEURAL_PROJECTED, .pitch = NEURAL_PROJECTED,
          .by_head = 2 * NEURAL_HEADS_WIDTH, .row = 0, .channel = channel, .stride = halves(surface)};
}

// `function` over the surfaces of its inputs' and outputs' names.
ane::Program::Binding bind(const ane::Program &program, const std::string &function,
                           const std::map<std::string, ane::Surface> &surfaces) {
  const uint32_t procedure = program.procedure(function);
  const auto named = [&](const std::vector<std::string> &names) {
    std::vector<ane::Surface> result;
    for (const std::string &name : names) result.push_back(surfaces.at(name));
    return result;
  };
  return program.bind(procedure, named(program.inputs(procedure)), named(program.outputs(procedure)));
}

} // namespace

NeuralLayers::Manifest NeuralLayers::Manifest::read(const std::filesystem::path &directory) {
  const std::filesystem::path path = directory / kManifest;
  std::ifstream file(path);
  std::string word;
  uint32_t version = 0;
  const auto refuse = [&](const std::string &why) {
    throw std::runtime_error("the Neural Engine manifest " + path.string() + " " + why);
  };
  if (!(file >> word >> version) || word != "splash-neural-layers" || version != 2)
    refuse("is missing or of a format this build does not read");
  Manifest result;
  while (file >> word) {
    if (word == "layers") file >> result.layers;
    else if (word == "hidden") file >> result.hidden;
    else if (word == "window") file >> result.window;
    else if (word == "slice") file >> result.slices.emplace_back();
    else if (word == "step") file >> result.steps.emplace_back();
    else if (word == "sliding") file >> result.sliding.emplace_back();
    else if (word == "captured") file >> result.captured.emplace_back();
    else if (word == "program") {
      Program &program = result.programs.emplace_back();
      file >> program.directory >> program.firstLayer >> program.layers >> program.bytes >> program.digest;
    } else refuse("has an unknown entry " + word);
    if (!file) refuse("ends inside its entry " + word);
  }
  const auto ascend = [](const std::vector<uint32_t> &values) {
    return std::ranges::adjacent_find(values, std::ranges::greater_equal{}) == values.end();
  };
  const auto listed = [&](const std::vector<uint32_t> &layers) {
    return ascend(layers) && (layers.empty() || layers.back() < result.layers);
  };
  uint32_t next = 0;
  bool attends = true;
  for (const Program &program : result.programs) {
    // Only the first program may begin at a sliding layer: the GPU attends for the first of the others.
    attends = attends && (!next || !std::ranges::binary_search(result.sliding, program.firstLayer));
    next = program.firstLayer == next && program.layers ? program.end() : 0;
  }
  if (!result.layers || next != result.layers || !attends || !result.hidden || result.hidden % NEURAL_TILE ||
      !listed(result.sliding) || !listed(result.captured) || !std::has_single_bit(result.window))
    refuse("does not describe a target's every layer");
  // A row's ancestors in a step are a bit each.
  if (result.slices.size() != 2 || !ascend(result.slices) || !result.slices.front() || result.steps.empty() ||
      !ascend(result.steps) || result.steps.back() > 32 ||
      std::ranges::any_of(result.steps, [](uint32_t rows) { return !rows || rows % NEURAL_STEP_TILE; }))
    refuse("lists functions of rows this build does not run");
  return result;
}

uint64_t NeuralLayers::Manifest::weightBytes() const noexcept {
  uint64_t bytes = 0;
  for (const Program &program : programs) bytes += program.bytes;
  return bytes;
}

std::string NeuralLayers::Manifest::identity() const {
  std::string result;
  for (const Program &program : programs) result += program.digest + "\n";
  return result;
}

uint32_t NeuralLayers::Segment::capturedChannel() const noexcept {
  return static_cast<uint32_t>(sliding.size()) * NEURAL_KV_CHANNELS;
}

uint32_t NeuralLayers::Segment::projectedChannel(uint32_t hidden) const noexcept {
  return capturedChannel() + static_cast<uint32_t>(captured.size()) * hidden;
}

ane::Surface NeuralLayers::surface(uint32_t channels, uint32_t width) {
  ane::Surface made = ane::Surface::create(backend_, channels, width, Element::Float16);
  surfaceBytes_ += made.buffer.allocatedBytes();
  return made;
}

NeuralLayers::NeuralLayers(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t promptRows,
                           uint32_t decodeRows, std::function<bool()> interrupted)
    : backend_(backend), manifest_(Manifest::read(directory)), promptRows_(promptRows) {
  const uint32_t hidden = manifest_.hidden, window = manifest_.window;
  uint32_t events = kParts;
  for (uint32_t part = 0; part < kParts; ++part) {
    const uint32_t most = part == kDecode ? decodeRows : promptRows, slice = manifest_.slices.back();
    std::vector<uint32_t> rows((most + slice - 1) / slice, slice);
    rows.push_back(manifest_.slices.front());
    for (const uint32_t held : rows)
      slots_[part].push_back({.rows = held, .event = events++, .stream = {surface(hidden, held), surface(hidden, held)},
                              .heads = surface(NEURAL_HEADS_WIDTH, held),
                              .projections = surface(NEURAL_PROJECTED, held), .first = {}, .layers = {}});
  }
  for (const uint32_t rows : manifest_.steps)
    steps_.push_back({.rows = rows, .stream = {surface(hidden, rows), surface(hidden, rows)},
                      .heads = surface(NEURAL_HEADS_WIDTH, rows), .mask = surface(rows, window + rows),
                      .rope = surface(NEURAL_HEAD_DIMENSION, kGroup * rows), .rest = {}, .programs = {}});
  stepEvent_ = events++;
  handoff_.emplace(backend_, kHandoffBound, events);
  const auto started = AwakeClock::now();
  auto told = started;
  for (uint32_t index = 0; index < manifest_.programs.size(); ++index) {
    const Manifest::Program &source = manifest_.programs[index];
    // Where the files lie, as the service may not follow a model root's links.
    const std::filesystem::path files =
        std::filesystem::canonical(directory / source.directory / "model.mil").parent_path();
    if (std::filesystem::file_size(files / "weights" / "weight.bin") != source.bytes)
      throw std::runtime_error("the weights of " + files.string() + " are not of the size the manifest gives");
    programs_.push_back(
        std::make_unique<ane::Program>(files, source.digest, ane::Program::Limits{kProgramLimit, interrupted}));
    if (const auto now = AwakeClock::now(); now - told > std::chrono::seconds(10)) {
      told = now;
      logLine("Compiling the layers for the Neural Engine, once for each version of macOS: ", programs_.size(), " of ",
              manifest_.programs.size(), " programs.");
    }
    const ane::Program &program = *programs_.back();
    for (std::vector<Slot> &slots : slots_)
      for (Slot &slot : slots) {
        const std::string rows = "_r" + std::to_string(slot.rows);
        if (!index)
          slot.first.emplace(bind(program, "first" + rows, {{"x", slot.stream[0]}, {"projections", slot.projections}}));
        for (uint32_t layer = source.firstLayer; layer < source.end(); ++layer)
          slot.layers.push_back(bind(program, "l" + std::to_string(layer) + rows,
                                     {{"x", slot.stream[layer % 2]}, {"y", slot.stream[(layer + 1) % 2]},
                                      {"heads", slot.heads}, {"projections", slot.projections}}));
      }
    programOf_.insert(programOf_.end(), source.layers, index);
    Segment &segment = segments_.emplace_back();
    const auto held = [&](const std::vector<uint32_t> &layers) {
      std::vector<uint32_t> result;
      std::ranges::copy_if(layers, std::back_inserter(result),
                           [&](uint32_t layer) { return layer >= source.firstLayer && layer < source.end(); });
      return result;
    };
    segment.sliding = held(manifest_.sliding);
    segment.captured = held(manifest_.captured);
    segment.projects = source.end() < manifest_.layers;
    if (segment.sliding.size() > NEURAL_SEGMENT_LAYERS)
      throw std::runtime_error("a Neural Engine program holds more sliding layers than a segment runs");
    if (!segment.sliding.empty()) segment.window = surface(segment.capturedChannel(), window);
    const uint32_t channels = segment.projectedChannel(hidden) + (segment.projects ? NEURAL_PROJECTED : 0);
    for (Step &step : steps_) {
      const ane::Surface &rest = step.rest.emplace_back(channels ? surface(channels, step.rows) : ane::Surface{});
      step.programs.push_back(bind(program, "step_r" + std::to_string(step.rows),
                                   {{"x", step.stream[index % 2]}, {"y", step.stream[(index + 1) % 2]},
                                    {"heads", step.heads}, {"kv", segment.window}, {"mask", step.mask},
                                    {"rope", step.rope}, {"rest", rest}}));
    }
  }
  logLine("The Neural Engine holds ", manifest_.layers, " layers in ", programs_.size(), " programs, loaded in ",
          std::fixed, std::setprecision(1), millisecondsSince(started) / 1000.0, " s.");
}

uint32_t NeuralLayers::firstPartRows(uint32_t rows) const noexcept {
  if (rows < kTwoPartRows && rows <= promptRows_) return rows;
  // Whole slices, so that the first part's evaluations are full.
  const uint32_t slice = manifest_.slices.back();
  return std::min((rows / 2 + slice - 1) / slice * slice, promptRows_);
}

std::vector<NeuralLayers::Piece> NeuralLayers::pieces(uint32_t part, std::span<const uint32_t> read) const {
  const std::vector<Slot> &slots = slots_.at(part);
  const uint32_t slice = manifest_.slices.back();
  std::vector<Piece> result;
  for (uint32_t first = 0; first < rows_[part]; first += slice) {
    const uint32_t rows = std::min(rows_[part] - first, slice);
    const auto holds = [&](uint32_t row) { return row >= first && row < first + rows; };
    if (!read.empty() && std::ranges::none_of(read, holds)) continue;
    result.push_back({rows <= slots.back().rows ? &slots.back() : &slots.at(first / slice), first, rows});
  }
  return result;
}

void NeuralLayers::fail(const std::string &reason) {
  throw std::runtime_error("the Neural Engine, which alone holds the target's layers, failed: " + reason);
}

void NeuralLayers::begin() {
  // A command started but never finished failed on the GPU, and its evaluations with it.
  if (std::exchange(unfinished_, false)) handoff_->cancel("a command did not finish");
  if (handoff_->retired()) fail(handoff_->reason());
  jobs_.clear();
  pending_ = {};
  decode_.reset();
  step_ = nullptr;
  uncopied_.reset();
  windowing_.reset();
}

void NeuralLayers::evaluate(metal::CommandGraph &graph, uint32_t part, std::optional<uint32_t> layer,
                            std::span<const Piece> pieces) {
  const uint64_t ready = handoff_->next(part);
  graph.signal(handoff_->event(part), ready, !layer || (*layer + 1) % kBufferLayers == 0);
  Pending &pending = pending_[part].emplace(Pending{layer ? *layer + 1 : 0, {}});
  for (const Piece &piece : pieces) {
    const Slot &slot = *piece.slot;
    const uint64_t done = handoff_->next(slot.event);
    pending.done.emplace_back(slot.event, done);
    jobs_.push_back({programOf_[layer.value_or(0)], part, layer ? &slot.layers[*layer] : &*slot.first, ready,
                     slot.event, done});
  }
}

void NeuralLayers::wait(metal::CommandGraph &graph, uint32_t part) {
  const std::optional<Pending> pending = std::exchange(pending_.at(part), std::nullopt);
  if (!pending) return;
  for (const auto &[event, value] : pending->done) graph.wait(handoff_->event(event), value);
}

void NeuralLayers::enter(metal::CommandGraph &graph, uint32_t part, uint32_t rows, uint32_t first,
                         const metal::MetalBuffer &embedded) {
  if (part >= kParts || !rows || rows > (slots_[part].size() - 1) * manifest_.slices.back())
    throw std::invalid_argument("the Neural Engine takes no part of a command of these rows");
  rows_[part] = rows;
  if (first) return;
  const uint32_t hidden = manifest_.hidden;
  requireBytes(embedded, uint64_t{rows} * hidden * sizeof(float), "embedded rows");
  const std::vector<Piece> pieces = this->pieces(part);
  for (const Piece &piece : pieces) {
    const ane::Surface &stream = piece.slot->stream[0];
    graph.add("neural_pack_stream", {embedded, stream.buffer},
              NeuralRowsParams{.rows = piece.rows, .first = piece.first * hidden, .pitch = hidden, .by_head = 0,
                               .row = 0, .channel = 0, .stride = halves(stream)},
              tiles(piece.slot->rows, hidden), kTileThreads);
  }
  evaluate(graph, part, std::nullopt, pieces);
}

void NeuralLayers::join(metal::CommandGraph &graph, uint32_t part, const metal::MetalBuffer &packed) {
  const uint32_t rows = inSegments(part) ? decode_->rows : rows_.at(part);
  requireBytes(packed, uint64_t{rows} * NEURAL_PROJECTED * sizeof(uint16_t), "projected rows");
  wait(graph, part);
  const auto add = [&](const ane::Surface &from, const NeuralRowsParams &params) {
    graph.add("neural_join_bf16", {packed, from.buffer}, params, tiles(params.rows, NEURAL_PROJECTED), kTileThreads);
  };
  if (inSegments(part)) {
    if (!uncopied_ || !segments_[*uncopied_].projects) throw std::logic_error("no segment projects for this layer");
    const ane::Surface &rest = step_->rest[*uncopied_];
    return add(rest, projectedRows(rows, 0, rest, segments_[*uncopied_].projectedChannel(manifest_.hidden)));
  }
  for (const Piece &piece : pieces(part)) {
    const ane::Surface &projections = piece.slot->projections;
    add(projections, projectedRows(piece.rows, piece.first, projections, 0));
  }
}

void NeuralLayers::run(metal::CommandGraph &graph, uint32_t part, uint32_t layer, const metal::MetalBuffer &heads,
                       std::span<const uint32_t> read) {
  if (part >= kParts || layer >= manifest_.layers || pending_[part])
    throw std::logic_error("a layer runs on the Neural Engine before its attention");
  if (inSegments(part)) return runSegment(graph, programOf_[layer], heads);
  requireBytes(heads, uint64_t{rows_[part]} * NEURAL_HEADS_WIDTH * sizeof(uint16_t), "gated heads");
  const std::vector<Piece> pieces = this->pieces(part, read);
  for (const Piece &piece : pieces)
    graph.add("neural_pack_heads", {heads, piece.slot->heads.buffer},
              headRows(piece.rows, piece.first, piece.slot->heads), tiles(piece.slot->rows, NEURAL_HEADS_WIDTH),
              kTileThreads);
  evaluate(graph, part, layer, pieces);
}

void NeuralLayers::copyStream(metal::CommandGraph &graph, uint32_t part, uint32_t layers, uint32_t row, uint32_t rows,
                              const metal::MetalBuffer &output, RowRegion to) {
  const std::optional<Pending> &pending = pending_.at(part);
  if (!layers || (pending && pending->layers > layers + 1))
    throw std::logic_error("the Neural Engine holds no such rows of the stream any more");
  if (pending && pending->layers == layers) wait(graph, part);
  const uint32_t hidden = manifest_.hidden;
  requireBytes(output, (uint64_t{to.row} + rows) * to.stride * elementBytes(to.element), "stream rows");
  const char *const kernel = to.element == FloatOutput::Float32 ? "neural_join_fp32" : "neural_join_bf16";
  // Rows [row + skipped, ...) of the part, from row `first` of the surface on.
  const auto add = [&](const ane::Surface &stream, uint32_t skipped, uint32_t first, uint32_t count) {
    graph.add(kernel, {output, stream.buffer},
              NeuralRowsParams{.rows = count, .first = (to.row + skipped) * to.stride + to.column, .pitch = to.stride,
                               .by_head = 0, .row = first, .channel = 0, .stride = halves(stream)},
              tiles(count, hidden), kTileThreads);
  };
  if (inSegments(part)) {
    addOutputs(graph);
    return add(step_->stream[(programOf_[layers - 1] + 1) % 2], 0, row, rows);
  }
  for (const Piece &piece : pieces(part)) {
    const uint32_t first = std::max(row, piece.first), end = std::min(row + rows, piece.first + piece.rows);
    if (first < end) add(piece.slot->stream[layers % 2], first - row, first - piece.first, end - first);
  }
}

bool NeuralLayers::takesSegments(uint32_t lanes, uint32_t rows) const noexcept {
  return lanes == 1 && rows <= manifest_.steps.back();
}

bool NeuralLayers::beginsSegment(uint32_t layer) const noexcept {
  return manifest_.programs[programOf_[layer]].firstLayer == layer;
}

void NeuralLayers::addKv(metal::CommandGraph &graph, std::string_view kernel, const Segment &segment,
                         metal::BufferList buffers, uint32_t stride, uint32_t first, uint32_t rows) const {
  NeuralKvParams params{.kv = {}, .sequence = {}, .first = first, .end = decode_->committed,
                        .window = manifest_.window, .stride = stride};
  params.sequence.committed_tokens = decode_->committed;
  std::vector<metal::MetalBuffer> tables;
  for (const uint32_t layer : segment.sliding) {
    params.kv[tables.size()] = decode_->kv[layer];
    tables.push_back(decode_->pageTables.at(layer));
  }
  const kv::FormatFacts *format = kv::formatFacts(decode_->format);
  const bool store = kernel == "neural_store";
  graph.add(std::string(kernel) + "_" + std::string(format->kernelPrefix), std::move(buffers), params,
            store ? metal::DispatchSize{NEURAL_KV_HEADS, rows, tables.size()}
                  : metal::DispatchSize{rows, NEURAL_KV_HEADS, tables.size()},
            {NEURAL_HEAD_DIMENSION, 1, 1});
  graph.addresses(laneTable({tables}));
}

void NeuralLayers::enterSegments(metal::CommandGraph &graph, Decode decode) {
  const uint64_t rows = decode.rows, pages = kv::pagesOf(uint64_t{decode.committed} + decode.rows);
  const uint32_t hidden = manifest_.hidden, window = manifest_.window;
  if (!takesSegments(1, decode.rows) || !rows || decode.kv.size() != manifest_.layers ||
      decode.pageTables.size() != manifest_.layers ||
      (decode.format != kv::Format::Int8 && decode.format != kv::Format::BFloat16))
    throw std::invalid_argument("the Neural Engine's segments take no such decode step");
  requireBytes(decode.embedded, rows * hidden * sizeof(float), "embedded rows");
  requireBytes(decode.captured, rows * manifest_.captured.size() * hidden * sizeof(uint16_t), "captured rows");
  requireBytes(decode.layout, sizeof(SplashLaneRows), "lane rows");
  requireBytes(decode.tree, rows * sizeof(SplashTreeRow), "verify tree");
  requireBytes(decode.ropeCos, rows * NEURAL_ROTARY_PAIRS * sizeof(float), "RoPE cosine");
  requireBytes(decode.ropeSin, rows * NEURAL_ROTARY_PAIRS * sizeof(float), "RoPE sine");
  for (const uint32_t layer : manifest_.sliding)
    requireBytes(decode.pageTables[layer], pages * sizeof(SplashKvPage), "KV page table");
  decode_ = std::move(decode);
  step_ = &*std::ranges::find_if(steps_, [&](const Step &step) { return step.rows >= decode_->rows; });
  const Step &step = *step_;
  graph.add("neural_pack_stream_step", {decode_->embedded, step.stream[0].buffer, decode_->layout},
            NeuralRowsParams{.rows = decode_->rows, .first = 0, .pitch = hidden, .by_head = 0, .row = 0, .channel = 0,
                             .stride = halves(step.stream[0])},
            tiles(step.rows, hidden), kTileThreads);
  const NeuralStepParams params{decode_->committed, window, step.rows, halves(step.mask), halves(step.rope)};
  constexpr metal::DispatchSize kThreads{NEURAL_STEP_TILE, NEURAL_STEP_TILE, 1};
  graph.add("neural_step_mask", {decode_->layout, decode_->tree, step.mask.buffer}, params,
            {(window + step.rows) / NEURAL_STEP_TILE, step.rows / NEURAL_STEP_TILE, 1}, kThreads);
  graph.add("neural_step_rope", {decode_->layout, decode_->ropeCos, decode_->ropeSin, step.rope.buffer}, params,
            {kGroup * step.rows / NEURAL_STEP_TILE, NEURAL_HEAD_DIMENSION / NEURAL_STEP_TILE, 1}, kThreads);
  if (manifest_.sliding.empty()) return;
  // Pages hold every committed key; the windows, those of the lane's last step and of its commands since only if none
  // ran between.
  const uint32_t committed = decode_->committed, oldest = committed - std::min(committed, window - 1);
  const metal::MetalBuffer &lane = decode_->pageTables[manifest_.sliding.front()];
  const bool follows = windowed_ && windowed_->lane.sameView(lane) && windowed_->end <= committed;
  windowFirst_ = follows ? std::max(oldest, windowed_->end) : oldest;
  windowing_ = Windowed{lane, committed};
  addWindow(graph, 0);
}

void NeuralLayers::addWindow(metal::CommandGraph &graph, uint32_t next) const {
  if (next >= segments_.size() || segments_[next].sliding.empty() || windowFirst_ == decode_->committed) return;
  const Segment &segment = segments_[next];
  addKv(graph, "neural_window", segment, {segment.window.buffer}, halves(segment.window), windowFirst_,
        (decode_->committed - 1) / kv::kPageTokens - windowFirst_ / kv::kPageTokens + 1);
}

void NeuralLayers::addOutputs(metal::CommandGraph &graph) {
  const std::optional<uint32_t> program = std::exchange(uncopied_, std::nullopt);
  if (!program) return;
  const uint32_t hidden = manifest_.hidden;
  const Segment &segment = segments_[*program];
  const ane::Surface &rest = step_->rest[*program];
  const Decode &decode = *decode_;
  if (!segment.sliding.empty())
    addKv(graph, "neural_store", segment, {rest.buffer, decode.layout}, halves(rest), 0, decode.rows);
  uint32_t channel = segment.capturedChannel();
  for (const uint32_t captured : segment.captured) {
    const auto place =
        static_cast<uint32_t>(std::ranges::find(manifest_.captured, captured) - manifest_.captured.begin());
    graph.add("neural_join_bf16", {decode.captured, rest.buffer},
              NeuralRowsParams{.rows = decode.rows, .first = place * hidden,
                               .pitch = static_cast<uint32_t>(manifest_.captured.size()) * hidden, .by_head = 0,
                               .row = 0, .channel = std::exchange(channel, channel + hidden), .stride = halves(rest)},
              tiles(decode.rows, hidden), kTileThreads);
  }
}

void NeuralLayers::runSegment(metal::CommandGraph &graph, uint32_t program, const metal::MetalBuffer &heads) {
  const Decode &decode = *decode_;
  const Step &step = *step_;
  if (program) {
    requireBytes(heads, uint64_t{decode.rows} * NEURAL_HEADS_WIDTH * sizeof(uint16_t), "gated heads");
    graph.add("neural_pack_heads_step", {heads, step.heads.buffer, decode.layout}, headRows(decode.rows, 0, step.heads),
              tiles(step.rows, NEURAL_HEADS_WIDTH), kTileThreads);
  }
  const uint64_t ready = handoff_->next(kDecode), done = handoff_->next(stepEvent_);
  graph.signal(handoff_->event(kDecode), ready, program == 0);
  jobs_.push_back({program, kDecode, &step.programs[program], ready, stepEvent_, done});
  addOutputs(graph);
  addWindow(graph, program + 1);
  pending_[kDecode] = Pending{manifest_.programs[program].end(), {{stepEvent_, done}}};
  uncopied_ = program;
}

void NeuralLayers::start() {
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  windowed_ = std::exchange(windowing_, std::nullopt);
  const auto bytes = static_cast<int64_t>(manifest_.weightBytes());
  for (const Job &job : jobs) {
    // A program of a step takes the time its weights do, and the GPU waits for it alone.
    AwakeClock::duration expected{};
    if (job.event == stepEvent_)
      expected = step_->ran * static_cast<int64_t>(manifest_.programs[job.program].bytes) / bytes;
    handoff_->queue(
        job.ready, job.done,
        [program = programs_[job.program].get(), binding = *job.binding, done = handoff_->event(job.event)](
            const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
          program->enqueue(binding, event, wait, done, signal, std::move(report));
        },
        job.part, job.program, expected);
  }
}

void NeuralLayers::finish() {
  unfinished_ = false;
  const std::optional<ane::Handoff::Ran> ran = handoff_->finish();
  if (!ran) fail(handoff_->reason());
  if (step_) step_->ran = ran->total;
}

bool NeuralLayers::release() {
  if (unfinished_)
    throw std::logic_error("the Neural Engine's programs released while a command they run is unfinished");
  if (released_ || handoff_->retired()) return false;
  released_ = true;
  try {
    for (const std::unique_ptr<ane::Program> &program : programs_) program->unload({kReloadLimit, {}});
    logLine("Neural Engine programs unloaded while idle");
  } catch (const std::exception &error) {
    handoff_->retire(std::string("a program did not unload: ") + error.what());
  }
  return true;
}

void NeuralLayers::restore() noexcept {
  if (!std::exchange(released_, false)) return;
  const auto started = AwakeClock::now();
  std::string failure = "an unknown exception";
  try {
    for (const std::unique_ptr<ane::Program> &program : programs_) program->load({kReloadLimit, {}});
    logLine("Neural Engine programs reloaded in ", std::fixed, std::setprecision(2),
            millisecondsSince(started) / 1000.0, " s");
    return;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_->retire("a program did not load again: " + failure);
}

} // namespace splash::ops
