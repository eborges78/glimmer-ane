#include "model/MuseGlimmerTarget.hpp"

#include "metal/abi/NeuralLayers.h"
#include "ops/AneFfn.hpp"
#include "ops/NeuralLayers.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {

MuseGlimmerTarget::MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  static_assert(MuseGlimmerLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  requireDraftRows(DraftReads::LayerOutputs, false);
  if (!weights.neuralLayers) return;
  const ops::NeuralLayers::Manifest &held = weights.neuralLayers->manifest();
  uint64_t sliding = 0;
  for (const uint32_t layer : held.sliding) sliding |= uint64_t{1} << layer;
  if (held.layers != geometry_.layers || held.hidden != geometry_.hiddenSize ||
      geometry_.packedFullWidth != NEURAL_PROJECTED || geometry_.kvLayout.kvHeads != NEURAL_KV_HEADS ||
      sliding != geometry_.kvLayout.windowedLayers || held.window != geometry_.kvLayout.windowTokens + 1 ||
      !std::ranges::equal(held.captured, geometry_.captureLayers()))
    throw std::invalid_argument("the Neural Engine's programs run other layers than the target's, or return others "
                                "than its draft reads");
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) {
    planAttention(step);
    if (!layers.first) continue;
    if (weights_.neuralLayers) enterNeural(step, layers.first);
    else step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
  if (weights_.neuralLayers) enterNeural(step, 0);
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), in place on the fp32 stream in buffers.hidden[0].
// Each post norm also writes the next sublayer's norm; the chunks of a group share scratch, so that norm is plain.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  if (weights_.neuralLayers) return addNeuralLayer(step, index);
  const MuseGlimmerLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}});
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, denseFfnInput(step, layer.ffn.projections()));
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  if (index + 1 < geometry_.layers)
    ffnPostNorm.next = ops::NextNorm{
        weights_.layers[index + 1].inputNorm, b.normalized, b.linearScratch,
        step.decode ? linear.plan(weights_.layers[index + 1].mixer.inputProjection, step.rows).input()
                    : ops::LinearInput::Plain};
  else if (step.decode)
    ffnPostNorm.next = ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                                     linear.plan(vocabularyProjection(), step.rows).input()};
  step.normalized = addPrefillPostNormedFfn(step, index, layer.ffn.projections(), ffnInput, output, ffnPostNorm);
}

void MuseGlimmerTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  if (weights_.neuralLayers) return;
  const QwenTargetPrefillBuffers &b = step.buffers;
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
}

// A decode step's last layer wrote its final norm with its FFN's post norm.
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (weights_.neuralLayers) {
    addNeuralEnd(step);
  } else if (const QwenTargetDecodeBuffers *d = step.decode) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm,
            d->ranks);
  }
  return step.buffers.hidden[0];
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

void MuseGlimmerTarget::enterNeural(PrefillStep &step, uint32_t first) const {
  ops::NeuralLayers &neural = *weights_.neuralLayers;
  const QwenTargetPrefillBuffers &b = step.buffers;
  const QwenTargetDecodeBuffers *const d = step.decode;
  step.part = d ? ops::NeuralLayers::kDecode : step.place;
  // A segment's windows come from pages, which spilled K/V lacks.
  step.inSegments = d && neural.takesSegments(d->step.lanes, step.rows) && !step.spilled.active();
  if (!step.inSegments) return neural.enter(step.graph, step.part, step.rows, first, b.hidden[0]);
  const kv::Layout &kv = geometry_.kvLayout;
  std::vector<metal::MetalBuffer> pageTables;
  for (uint32_t layer = 0; layer < geometry_.layers; ++layer)
    pageTables.push_back(step.pageTables[kv.blockPage(layer)]->front());
  neural.enterSegments(step.graph, {.committed = step.chunks.front().committed_tokens, .rows = step.rows,
                                    .embedded = b.hidden[0], .layout = b.laneRows, .tree = d->tree,
                                    .ropeCos = b.ropeCos, .ropeSin = b.ropeSin, .captured = d->capturedTargetHidden,
                                    .kv = step.kvLayers, .pageTables = std::move(pageTables),
                                    .format = kv.forPage(1).format});
}

namespace {

// The rows of a prompt chunk whose last layer's output something reads.
std::vector<uint32_t> lastRows(std::span<const QwenTargetPrefillSequence> sequences) {
  std::vector<uint32_t> rows;
  for (const QwenTargetPrefillSequence &sequence : sequences) rows.push_back(sequence.rowBegin + sequence.rows - 1);
  return rows;
}

} // namespace

// The sliding layers of a segment attend within it, but for them the GPU attends before each layer runs. The captures
// are copied while the next layer runs.
void MuseGlimmerTarget::addNeuralLayer(PrefillStep &step, uint32_t index) const {
  ops::NeuralLayers &neural = *weights_.neuralLayers;
  const QwenTargetPrefillBuffers &b = step.buffers;
  if (step.inSegments && geometry_.kvLayout.windowed(index)) {
    ++step.attentionLayer;
  } else {
    neural.join(step.graph, step.part, b.fullPacked);
    addPrefillAttention(step, weights_.layers[index].mixer, ops::LinearInput::Plain);
  }
  if (step.inSegments) {
    if (neural.beginsSegment(index)) neural.run(step.graph, step.part, index, b.attentionHidden);
    return;
  }
  const bool reads = !step.decode && index + 1 == geometry_.layers && !geometry_.captureSlot(index);
  neural.run(step.graph, step.part, index, b.attentionHidden,
             reads ? lastRows(step.sequences) : std::vector<uint32_t>{});
  if (index) addNeuralCapture(step, index - 1);
}

void MuseGlimmerTarget::addNeuralCapture(const PrefillStep &step, uint32_t index) const {
  const uint32_t width = geometry_.hiddenSize, pitch = geometry_.capturedHiddenSize();
  const auto copy = [&](uint32_t slot, uint32_t source, const metal::MetalBuffer &captured, uint32_t destination,
                        uint32_t rows) {
    weights_.neuralLayers->copyStream(step.graph, step.part, index + 1, source, rows, captured,
                                      {destination, pitch, slot * width});
  };
  if (!step.decode)
    return forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
      copy(slot, source, step.buffers.captured, destination, rows);
    });
  if (const auto slot = geometry_.captureSlot(index)) copy(*slot, 0, step.decode->capturedTargetHidden, 0, step.rows);
}

void MuseGlimmerTarget::addNeuralEnd(PrefillStep &step) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  if (!step.inSegments) addNeuralCapture(step, geometry_.layers - 1);
  const auto copy = [&](uint32_t row, uint32_t rows) {
    weights_.neuralLayers->copyStream(step.graph, step.part, geometry_.layers, row, rows, b.hidden[0],
                                      {row, geometry_.hiddenSize, 0, geometry_.residualElement()});
  };
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    copy(0, step.rows);
    addNormalizedHead(step.graph, linear(step), weights_.finalNorm, b.hidden[0], d->finalHidden, d->logits, step.rows,
                      b.linearScratch, d->ranks);
  } else {
    for (const uint32_t row : lastRows(step.sequences)) copy(row, 1);
  }
}

} // namespace splash::model
