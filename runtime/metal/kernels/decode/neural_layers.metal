#include "metal/abi/KernelABI.h"
#include "metal/abi/NeuralLayers.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/lane_table.h"

// The GPU side of the layers the Neural Engine holds: rows of channels to and from its channels of rows, and a decode
// step's K/V, mask and rotations.

// Where the rows hold a channel's value.
inline uint neural_column(constant NeuralRowsParams &params, uint channel) {
  if (channel >= params.by_head) return channel;
  const uint group = NEURAL_QUERY_HEADS / NEURAL_KV_HEADS, place = channel % (group * NEURAL_HEAD_DIMENSION);
  return channel - place + place % group * NEURAL_HEAD_DIMENSION + place / group;
}

// Ones follow the first `held` rows: the Neural Engine norms the rows past them too, and zeros have no norm.
template <class Element>
inline void neural_pack_tile(device const Element *rows, device half *surface, constant NeuralRowsParams &params,
                             uint held, threadgroup half (*staged)[NEURAL_TILE + 1], uint2 tile, uint2 position) {
  const uint row = tile.x * NEURAL_TILE, channel = tile.y * NEURAL_TILE;
  const uint column = neural_column(params, channel + position.x);
  for (uint j = position.y; j < NEURAL_TILE; j += NEURAL_TILE_ROWS)
    staged[j][position.x] = row + j < held ? half(rows[params.first + (row + j) * params.pitch + column]) : 1.0h;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < NEURAL_TILE; j += NEURAL_TILE_ROWS)
    surface[(params.channel + channel + j) * params.stride + row + position.x] = staged[position.x][j];
}

// A step's lane says how many of its rows it holds.
#define NEURAL_PACK(Name, Element)                                                                 \
  kernel void Name(device const Element *rows [[buffer(0)]],                                       \
                   device half *surface [[buffer(1)]],                                             \
                   constant NeuralRowsParams &params [[buffer(2)]],                                \
                   uint2 tile [[threadgroup_position_in_grid]],                                    \
                   uint2 position [[thread_position_in_threadgroup]]) {                            \
    threadgroup half staged[NEURAL_TILE][NEURAL_TILE + 1];                                         \
    neural_pack_tile(rows, surface, params, params.rows, staged, tile, position);                  \
  }                                                                                                \
  kernel void Name##_step(device const Element *rows [[buffer(0)]],                                \
                          device half *surface [[buffer(1)]],                                      \
                          device const SplashLaneRows *layout [[buffer(2)]],                       \
                          constant NeuralRowsParams &params [[buffer(3)]],                         \
                          uint2 tile [[threadgroup_position_in_grid]],                             \
                          uint2 position [[thread_position_in_threadgroup]]) {                     \
    threadgroup half staged[NEURAL_TILE][NEURAL_TILE + 1];                                         \
    neural_pack_tile(rows, surface, params, layout[0].rows, staged, tile, position);               \
  }
NEURAL_PACK(neural_pack_heads, bfloat)
NEURAL_PACK(neural_pack_stream, float)
#undef NEURAL_PACK

template <class Element>
inline void neural_join_tile(device Element *rows, device const half *surface, constant NeuralRowsParams &params,
                             threadgroup half (*staged)[NEURAL_TILE + 1], uint2 tile, uint2 position) {
  const uint row = tile.x * NEURAL_TILE, channel = tile.y * NEURAL_TILE;
  for (uint j = position.y; j < NEURAL_TILE; j += NEURAL_TILE_ROWS)
    staged[j][position.x] = surface[(params.channel + channel + j) * params.stride +
                                    min(params.row + row + position.x, params.stride - 1)];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint column = neural_column(params, channel + position.x);
  for (uint j = position.y; j < NEURAL_TILE; j += NEURAL_TILE_ROWS)
    if (row + j < params.rows)
      rows[params.first + (row + j) * params.pitch + column] = Element(float(staged[position.x][j]));
}

#define NEURAL_JOIN(Name, Element)                                                                 \
  kernel void Name(device Element *rows [[buffer(0)]],                                             \
                   device const half *surface [[buffer(1)]],                                       \
                   constant NeuralRowsParams &params [[buffer(2)]],                                \
                   uint2 tile [[threadgroup_position_in_grid]],                                    \
                   uint2 position [[thread_position_in_threadgroup]]) {                            \
    threadgroup half staged[NEURAL_TILE][NEURAL_TILE + 1];                                         \
    neural_join_tile(rows, surface, params, staged, tile, position);                               \
  }
NEURAL_JOIN(neural_join_bf16, bfloat)
NEURAL_JOIN(neural_join_fp32, float)
#undef NEURAL_JOIN

// [row][place]: what a row adds to its scores of the window's keys, then of the step's rows, of which it attends its
// ancestors and itself. A row past the lane's attends everything, as a softmax over nothing is not a number.
kernel void neural_step_mask(device const SplashLaneRows *layout [[buffer(0)]],
                             device const SplashTreeRow *tree [[buffer(1)]],
                             device half *mask [[buffer(2)]],
                             constant NeuralStepParams &params [[buffer(3)]],
                             uint2 at [[thread_position_in_grid]]) {
  const uint place = at.x, row = at.y;
  bool attends = true;
  if (row < layout[0].rows && place < params.window) {
    // The last committed position whose key the place holds.
    const int last = int(params.committed) - 1;
    const int position = last - ((last - int(place)) & int(params.window - 1));
    attends = position >= 0 && params.committed + tree[row].depth - uint(position) < params.window;
  } else if (row < layout[0].rows) {
    attends = tree[row].ancestors >> (place - params.window) & 1;
  }
  mask[row * params.mask_stride + place] = attends ? 0.0h : half(NEURAL_MASKED);
}

// [cosines, then sines, of the pairs][query head of a KV head][row].
kernel void neural_step_rope(device const SplashLaneRows *layout [[buffer(0)]],
                             device const float *cosines [[buffer(1)]],
                             device const float *sines [[buffer(2)]],
                             device half *rope [[buffer(3)]],
                             constant NeuralStepParams &params [[buffer(4)]],
                             uint2 at [[thread_position_in_grid]]) {
  const uint row = at.x % params.rows, pair = at.y % NEURAL_ROTARY_PAIRS;
  const bool sine = at.y >= NEURAL_ROTARY_PAIRS;
  const float value = row < layout[0].rows ? (sine ? sines : cosines)[row * NEURAL_ROTARY_PAIRS + pair]
                                           : (sine ? 0.0f : 1.0f);
  rope[at.y * params.rope_stride + at.x] = half(value);
}

// The rows' own keys and values, which the Neural Engine returns, to the slots attention would store them in. Grid {KV
// heads, rows, layers}, a thread a dimension.
template <class CacheElement>
inline void neural_store_row(device const half *surface, constant NeuralKvParams &params, constant ulong *page_tables,
                             threadgroup float *maxima, uint3 group, uint dimension, uint lane, uint simd_group) {
  const uint head = group.x, row = group.y, layer = group.z;
  const uint channel = layer * NEURAL_KV_CHANNELS + head * NEURAL_HEAD_DIMENSION + dimension;
  const bfloat key = bfloat(surface[channel * params.stride + row]);
  const bfloat value = bfloat(surface[(channel + NEURAL_KV_CHANNELS / 2) * params.stride + row]);
  splash_store_kv_slot<NEURAL_KV_HEADS, NEURAL_HEAD_DIMENSION, CacheElement, false>(
      splash_store_page(splash_lane_buffer<const SplashKvPage>(page_tables, layer), params.sequence, row),
      params.sequence, params.kv[layer], maxima, head, row, key, value, dimension, lane, simd_group);
}

#define NEURAL_STORE(Name, CacheElement)                                                           \
  kernel void Name(device const half *surface [[buffer(0)]],                                       \
                   device const SplashLaneRows *layout [[buffer(1)]],                              \
                   constant NeuralKvParams &params [[buffer(2)]],                                  \
                   constant ulong *page_tables [[buffer(3)]],                                      \
                   uint3 group [[threadgroup_position_in_grid]],                                   \
                   uint dimension [[thread_index_in_threadgroup]],                                 \
                   uint lane [[thread_index_in_simdgroup]],                                        \
                   uint simd_group [[simdgroup_index_in_threadgroup]]) {                           \
    SPLASH_STORE_MAXIMA_##CacheElement(NEURAL_HEAD_DIMENSION)                                      \
    if (group.y < layout[0].rows)                                                                  \
      neural_store_row<CacheElement>(surface, params, page_tables, maxima, group, dimension, lane, \
                                     simd_group);                                                  \
  }
NEURAL_STORE(neural_store_q8, int8_t)
NEURAL_STORE(neural_store_bf16, bfloat)
#undef NEURAL_STORE

// Grid {pages, KV heads, layers}, a thread a dimension.
template <class CacheElement>
inline void neural_window_page(device half *surface, constant NeuralKvParams &params, constant ulong *page_tables,
                               uint3 group, uint dimension) {
  const uint head = group.y, layer = group.z, page = params.first / SplashKvPageTokens + group.x;
  const SplashKvPageTensors<CacheElement> tensors =
      SplashKvAddressing<NEURAL_KV_HEADS, NEURAL_HEAD_DIMENSION, CacheElement>(params.kv[layer], head)
          .page(splash_lane_buffer<const SplashKvPage>(page_tables, layer)[page]);
  device half *keys =
      surface + (layer * NEURAL_KV_CHANNELS + head * NEURAL_HEAD_DIMENSION + dimension) * params.stride;
  device half *values = keys + NEURAL_KV_CHANNELS / 2 * params.stride;
  const uint end = min(params.end, (page + 1) * SplashKvPageTokens);
  for (uint position = max(params.first, page * SplashKvPageTokens); position < end; ++position) {
    const uint token = position % SplashKvPageTokens, place = position % params.window;
    float key = float(tensors.keys[splash_kv_key_index<NEURAL_HEAD_DIMENSION>(token, dimension)]);
    float value = float(tensors.values[splash_kv_value_index<NEURAL_HEAD_DIMENSION>(token, dimension)]);
    if constexpr (SplashKvFormat<CacheElement>::TokenScales) {
      key *= tensors.key_scales[token];
      value *= tensors.value_scales[token];
    }
    keys[place] = half(key);
    values[place] = half(value);
  }
}

#define NEURAL_WINDOW(Name, CacheElement)                                                          \
  kernel void Name(device half *surface [[buffer(0)]],                                             \
                   constant NeuralKvParams &params [[buffer(1)]],                                  \
                   constant ulong *page_tables [[buffer(2)]],                                      \
                   uint3 group [[threadgroup_position_in_grid]],                                   \
                   uint dimension [[thread_index_in_threadgroup]]) {                               \
    neural_window_page<CacheElement>(surface, params, page_tables, group, dimension);              \
  }
NEURAL_WINDOW(neural_window_q8, int8_t)
NEURAL_WINDOW(neural_window_bf16, bfloat)
#undef NEURAL_WINDOW
