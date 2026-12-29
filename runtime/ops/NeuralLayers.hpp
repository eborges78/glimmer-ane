#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/LaneTable.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RowCopy.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {

// The layers of a target whose every matrix the Neural Engine alone holds, as constants of its programs. The residual
// stream stays there. The GPU attends: it takes what a layer projects, stores the K/V and returns the gated heads, from
// which the Neural Engine goes on to the next layer's projections. A prompt's rows go layer by layer, as do several
// lanes'. A decode step of one lane runs in segments, a program's layers in one evaluation, through which the GPU
// sleeps: their sliding layers attend there, over windows of the K/V, and only the full layer after them on the GPU.
// The GPU has no weights to run a layer with, so a failure of the Neural Engine fails its command and every later one.
class NeuralLayers final {
public:
  // The manifest of a directory of programs (dev/tools/neural_layers.py writes both).
  struct Manifest final {
    struct Program final {
      std::string directory;
      std::string digest; // of its MIL and weights
      uint64_t bytes = 0;
      uint32_t firstLayer = 0, layers = 0;
      [[nodiscard]] uint32_t end() const noexcept { return firstLayer + layers; }
    };
    uint32_t layers = 0, hidden = 0;
    // The keys a sliding layer's row reads, its own among them.
    uint32_t window = 0;
    // The rows of a layer's two functions, a tail's and a slice's, and of a program's for decode steps, ascending.
    std::vector<uint32_t> slices, steps;
    std::vector<Program> programs;
    // The sliding layers, and those whose outputs a segment returns; ascending.
    std::vector<uint32_t> sliding, captured;

    // Throws std::runtime_error for a manifest this build does not read.
    [[nodiscard]] static Manifest read(const std::filesystem::path &directory);
    [[nodiscard]] uint64_t weightBytes() const noexcept;
    // Tells apart programs of other weights.
    [[nodiscard]] std::string identity() const;
  };
  static constexpr const char *kDirectory = "neural-layers", *kManifest = "manifest.txt";
  // The parts of a command: a prompt's one or two, which overlap, or a decode step. A prompt's keep their surfaces
  // between its passes, whatever decode steps run there.
  static constexpr uint32_t kDecode = 2, kParts = kDecode + 1;

  // Loads the programs, after compiling those this Mac has not compiled yet, until `interrupted` (ane::Interrupted).
  // A part of a prompt command holds at most `promptRows` rows, a decode step `decodeRows`.
  NeuralLayers(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t promptRows,
               uint32_t decodeRows, std::function<bool()> interrupted);
  NeuralLayers(const NeuralLayers &) = delete;
  NeuralLayers &operator=(const NeuralLayers &) = delete;

  // Of the surfaces the programs share with the GPU, which Metal counts; their weights are none of its memory.
  [[nodiscard]] uint64_t surfaceBytes() const noexcept { return surfaceBytes_; }
  [[nodiscard]] const Manifest &manifest() const noexcept { return manifest_; }
  [[nodiscard]] uint32_t promptRows() const noexcept { return promptRows_; }
  // The rows of a prompt command's first part: fewer than `rows` where a second one's attention runs beside it.
  [[nodiscard]] uint32_t firstPartRows(uint32_t rows) const noexcept;

  // Before a command's graph adds its layers, in order; a graph never submitted leaves no trace. Throws once the Neural
  // Engine failed.
  void begin();
  // `rows` rows of the command's part from layer `first` on: the embedded ones in fp32, or, past layer 0, those the
  // prompt's last pass left.
  void enter(metal::CommandGraph &graph, uint32_t part, uint32_t rows, uint32_t first,
             const metal::MetalBuffer &embedded);

  // The rows of a decode step's one lane as the GPU holds them.
  struct Decode final {
    uint32_t committed = 0, rows = 0;
    // The embedded rows in fp32.
    metal::MetalBuffer embedded;
    // SplashLaneRows, SplashTreeRow and the rows' rotations.
    metal::MetalBuffer layout, tree, ropeCos, ropeSin;
    // The captured layers' outputs in bf16, a row's one after another.
    metal::MetalBuffer captured;
    // Where each layer's K/V lies, and the sliding layers' format.
    std::span<const SplashKvLayer> kv;
    std::vector<metal::MetalBuffer> pageTables;
    kv::Format format = kv::Format::Int8;
  };
  [[nodiscard]] bool takesSegments(uint32_t lanes, uint32_t rows) const noexcept;
  // enter() for the segments: `decode.kv` must outlive the graph's encoding. They store their sliding layers' K/V in
  // the pages, and write the captured rows.
  void enterSegments(metal::CommandGraph &graph, Decode decode);
  // Whether a segment of the command begins at `layer`.
  [[nodiscard]] bool beginsSegment(uint32_t layer) const noexcept;

  // Waits for the projections of the part's next layer to attend, and writes them in bf16 to `packed`, a row's
  // NEURAL_PROJECTED one after another.
  void join(metal::CommandGraph &graph, uint32_t part, const metal::MetalBuffer &packed);
  // Runs `layer`, or the segment that begins at it, from the gated heads of its attention in bf16; a segment at layer 0
  // takes none. With `read`, the rows of which something reads the output, only the slices that hold one.
  void run(metal::CommandGraph &graph, uint32_t part, uint32_t layer, const metal::MetalBuffer &heads,
           std::span<const uint32_t> read = {});
  // Copies rows [row, row + rows) of the part's stream after its first `layers` layers, which must be all it has run or
  // all but the last.
  void copyStream(metal::CommandGraph &graph, uint32_t part, uint32_t layers, uint32_t row, uint32_t rows,
                  const metal::MetalBuffer &output, RowRegion to);

  // Starts the evaluations of the command, just submitted.
  void start();
  // After the command completed: throws if an evaluation failed, so that its outputs are unusable.
  void finish();

  // Unloads the programs while no command runs, and with them the weights; returns whether it did. Neither throws for
  // the service's faults: the next command's begin() then does.
  bool release();
  void restore() noexcept;

private:
  // Up to `rows` rows on a layer's function. `event`: the handoff's, which only its evaluations raise.
  struct Slot final {
    uint32_t rows = 0, event = 0;
    // Layer N reads the stream from surface N % 2 and leaves it in the other.
    std::array<ane::Surface, 2> stream;
    ane::Surface heads, projections;
    // Layer 0's projections, and each layer.
    std::optional<ane::Program::Binding> first;
    std::vector<ane::Program::Binding> layers;
  };
  // Rows [first, first + rows) of a part.
  struct Piece final {
    const Slot *slot = nullptr;
    uint32_t first = 0, rows = 0;
  };
  // A program's part in a decode step.
  struct Segment final {
    std::vector<uint32_t> sliding, captured;
    // Whether the next program's first layer attends on the GPU.
    bool projects = false;
    // The sliding layers' K/V before the step.
    ane::Surface window;
    // Of `rest`: their rows' K/V, the captured layers' streams and the projections.
    [[nodiscard]] uint32_t capturedChannel() const noexcept;
    [[nodiscard]] uint32_t projectedChannel(uint32_t hidden) const noexcept;
  };
  // A decode step of up to `rows` rows. Program P reads the stream from surface P % 2 and leaves it in the other.
  struct Step final {
    uint32_t rows = 0;
    std::array<ane::Surface, 2> stream;
    ane::Surface heads, mask, rope;
    // By program.
    std::vector<ane::Surface> rest;
    std::vector<ane::Program::Binding> programs;
    // What the programs took in the last step of these rows, in all.
    AwakeClock::duration ran{};
  };
  // Starts once the part's event reaches `ready`, and raises `event` to `done`. A part's pieces start together, as each
  // that waited for the last would cost up to 2 ms behind a long queue, and may end in any order.
  struct Job final {
    uint32_t program = 0, part = 0;
    const ane::Program::Binding *binding = nullptr;
    uint64_t ready = 0;
    uint32_t event = 0;
    uint64_t done = 0;
  };
  // The part's evaluations nothing has waited for, which run its layers up to `layers`.
  struct Pending final {
    uint32_t layers = 0;
    std::vector<std::pair<uint32_t, uint64_t>> done;
  };
  // The positions before `end` of the lane of page table `lane` whose keys the segments' windows hold.
  struct Windowed final {
    metal::MetalBuffer lane;
    uint32_t end = 0;
  };

  [[nodiscard]] ane::Surface surface(uint32_t channels, uint32_t width);
  [[nodiscard]] std::vector<Piece> pieces(uint32_t part, std::span<const uint32_t> read = {}) const;
  [[nodiscard]] bool inSegments(uint32_t part) const noexcept { return part == kDecode && decode_; }
  // Runs `layer`, or layer 0's projections without one, over the pieces once the GPU did what the graph holds.
  void evaluate(metal::CommandGraph &graph, uint32_t part, std::optional<uint32_t> layer,
                std::span<const Piece> pieces);
  void runSegment(metal::CommandGraph &graph, uint32_t program, const metal::MetalBuffer &heads);
  void wait(metal::CommandGraph &graph, uint32_t part);
  // What the GPU copies while the Neural Engine runs: the last segment's K/V and captured rows, and the lane's K/V
  // since its last step into the window of program `next`.
  void addOutputs(metal::CommandGraph &graph);
  void addWindow(metal::CommandGraph &graph, uint32_t next) const;
  // The GPU's side of a segment's K/V: `kernel` over the pages, a group for each of `rows` rows or pages.
  void addKv(metal::CommandGraph &graph, std::string_view kernel, const Segment &segment, metal::BufferList buffers,
             uint32_t stride, uint32_t first, uint32_t rows) const;
  [[noreturn]] void fail(const std::string &reason);

  metal::MetalBackend &backend_;
  Manifest manifest_;
  uint32_t promptRows_;
  std::vector<std::unique_ptr<ane::Program>> programs_;
  std::vector<uint32_t> programOf_;
  // By part: as many slices as its rows fill, then a tail.
  std::array<std::vector<Slot>, kParts> slots_;
  std::vector<Segment> segments_;
  std::vector<Step> steps_;
  uint32_t stepEvent_ = 0;
  // The command's.
  std::vector<Job> jobs_;
  std::array<uint32_t, kParts> rows_{};
  std::array<std::optional<Pending>, kParts> pending_;
  std::optional<Decode> decode_;
  Step *step_ = nullptr;
  // The program whose K/V and captured rows are still to copy, and the first position the windows lack.
  std::optional<uint32_t> uncopied_;
  uint32_t windowFirst_ = 0;
  // As the last command started left them, and as this one will.
  std::optional<Windowed> windowed_, windowing_;
  uint64_t surfaceBytes_ = 0;
  // A command started evaluations that finish() has not judged.
  bool unfinished_ = false;
  bool released_ = false;
  // The parts' events, then the slots' and the steps'. Destroyed first: it waits for the evaluations the Neural Engine
  // has not reported.
  std::optional<ane::Handoff> handoff_;
};

} // namespace splash::ops
