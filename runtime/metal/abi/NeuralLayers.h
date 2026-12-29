#pragma once

// Parameter layouts of the GPU side of the layers the Neural Engine holds (ops/NeuralLayers.cpp).
#include "metal/abi/PagedAttention.h"

// Tiles of NEURAL_TILE rows by NEURAL_TILE channels, on NEURAL_TILE x NEURAL_TILE_ROWS threads.
#define NEURAL_TILE 32u
#define NEURAL_TILE_ROWS 8u
// A decode step's mask and rotations go by NEURAL_STEP_TILE x NEURAL_STEP_TILE threads.
#define NEURAL_STEP_TILE 16u

// The layers' attention.
#define NEURAL_KV_HEADS 2u
#define NEURAL_QUERY_HEADS 32u
#define NEURAL_HEAD_DIMENSION 128u
#define NEURAL_ROTARY_PAIRS 64u
#define NEURAL_HEADS_WIDTH (NEURAL_QUERY_HEADS * NEURAL_HEAD_DIMENSION)
// A layer's keys, then its values, by KV head and dimension.
#define NEURAL_KV_CHANNELS (2u * NEURAL_KV_HEADS * NEURAL_HEAD_DIMENSION)
// What a layer projects: its queries, their gates, its keys and its values.
#define NEURAL_PROJECTED (2u * NEURAL_HEADS_WIDTH + NEURAL_KV_CHANNELS)
// The most sliding layers of a segment.
#define NEURAL_SEGMENT_LAYERS 4u
// Added to a score to mask it: fp16's softmax gives it no weight.
#define NEURAL_MASKED -10000.0f

// `rows` rows of values, `pitch` apart from element `first` on, against the channels from `channel` on of `rows` rows
// from `row` on of a surface of halves [channel][row], `stride` halves a channel. The first `by_head` channels, one or
// more times NEURAL_HEADS_WIDTH, go by KV head, dimension and query head there, but by query head and dimension in the
// rows.
struct NeuralRowsParams {
  uint32_t rows;
  uint32_t first;
  uint32_t pitch;
  uint32_t by_head;
  uint32_t row;
  uint32_t channel;
  uint32_t stride;
};

static_assert(sizeof(NeuralRowsParams) == 28, "Neural Engine row parameters are 28 bytes");

// The mask's and RoPE's halves a channel. The step's rows, which the surfaces hold `rows` of, follow `committed`
// positions; a window of `window` keys ends with a row's own, and position p's lies at place p % window.
struct NeuralStepParams {
  uint32_t committed;
  uint32_t window;
  uint32_t rows;
  uint32_t mask_stride;
  uint32_t rope_stride;
};

static_assert(sizeof(NeuralStepParams) == 20, "Neural Engine step parameters are 20 bytes");

// The K/V of a segment's sliding layers, layer l's in the pages of the address table's entry l, against a surface of
// halves [layer][channel of NEURAL_KV_CHANNELS][place]. A step's rows go to their slots after `sequence`'s committed
// tokens; positions [first, end) come to their places in the window.
struct NeuralKvParams {
  SplashKvLayer kv[NEURAL_SEGMENT_LAYERS];
  SplashAttentionSequence sequence;
  uint32_t first;
  uint32_t end;
  uint32_t window;
  uint32_t stride;
};

static_assert(sizeof(NeuralKvParams) == 8 * NEURAL_SEGMENT_LAYERS + 44 + 16,
              "Neural Engine K/V parameters are the same size on both sides");
