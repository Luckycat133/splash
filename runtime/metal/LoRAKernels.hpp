#pragma once

// A supplemental library for installations whose packaged metallib predates
// factorized LoRA. Compiled once by the system Metal service, only on use.
namespace splash::metal {
inline constexpr const char *kLowRankSource = R"metal(
#include <metal_stdlib>
using namespace metal;
struct LoRAParameters {
  uint inputSize, outputSize, rank, rows;
  uint outputRowStride, outputOffset, outputStride;
  float scale;
};
kernel void lora_down(device const bfloat *input [[buffer(0)]],
                      device const float *down [[buffer(1)]],
                      device float *intermediate [[buffer(2)]],
                      constant LoRAParameters &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint rank = group.x * 4 + simd, row = group.y;
  if (rank >= p.rank || row >= p.rows) return;
  float value = 0.0f;
  for (uint k = lane; k < p.inputSize; k += 32)
    value += float(input[ulong(row) * p.inputSize + k]) * down[ulong(rank) * p.inputSize + k];
  value = simd_sum(value);
  if (!lane) intermediate[ulong(row) * p.rank + rank] = value;
}
kernel void lora_add(device const float *intermediate [[buffer(0)]],
                     device const float *up [[buffer(1)]],
                     device bfloat *output [[buffer(2)]],
                     constant LoRAParameters &p [[buffer(3)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint column = group.x * 4 + simd, row = group.y;
  if (column >= p.outputSize || row >= p.rows) return;
  float value = 0.0f;
  for (uint rank = lane; rank < p.rank; rank += 32)
    value += intermediate[ulong(row) * p.rank + rank] * up[ulong(column) * p.rank + rank];
  value = simd_sum(value);
  if (!lane) {
    const ulong at = ulong(row) * p.outputRowStride + p.outputOffset + column * p.outputStride;
    const bfloat delta = bfloat(value * p.scale);
    output[at] = bfloat(float(output[at]) + float(delta));
  }
}
)metal";
} // namespace splash::metal
