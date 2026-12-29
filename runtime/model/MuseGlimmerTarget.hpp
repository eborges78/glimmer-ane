#pragma once

// Muse Glimmer's layers behind QwenTarget's interface; its fp32 residual stream stays in buffers.hidden[0].

#include "model/MuseGlimmer.hpp"
#include "model/QwenTarget.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace splash::model {

class MuseGlimmerTarget final : public QwenTarget {
public:
  MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                    metal::MetalBackend &backend, const ops::ExecutionPlans &operators);

  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;

private:
  friend class QwenTarget;

  // The next layer's input norm or the final norm, once the FFN's post norm wrote it.
  struct PrefillStep : QwenTarget::PrefillStep {
    std::optional<ops::PreparedInput> normalized{};
    // Where the Neural Engine runs the layers: the part of the command it is there, and whether it goes in segments.
    uint32_t part = 0;
    bool inSegments = false;
  };

  // Norms the token rows in place, after the image rows were written over them.
  void addPrefillBegin(PrefillStep &step) const;
  void addPrefillLayer(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }
  void addPrefillExperts(PrefillStep &, uint32_t) const {}
  void addPrefillLayerEnd(PrefillStep &step, uint32_t index) const;
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const;

  // The same where the Neural Engine holds the layers (ops::NeuralLayers), and the GPU only attends.
  void enterNeural(PrefillStep &step, uint32_t first) const;
  void addNeuralLayer(PrefillStep &step, uint32_t index) const;
  // What the draft reads of layer `index`, whose output is the last or the next layer's input.
  void addNeuralCapture(const PrefillStep &step, uint32_t index) const;
  void addNeuralEnd(PrefillStep &step) const;

  const MuseGlimmerWeights &weights_;
};

} // namespace splash::model
