#include "ops/LoRA.hpp"
#include "ops/BufferExtent.hpp"

#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {
struct Parameters final {
  uint32_t inputSize, outputSize, rank, rows;
  uint32_t outputRowStride, outputOffset, outputStride;
  float scale;
};
static_assert(sizeof(Parameters) == 32);
}

void addLowRank(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                const metal::MetalBuffer &output, const metal::MetalBuffer &scratch,
                const Projection &projection, uint32_t rows) {
  if (!projection.lowRank) return;
  if (!rows || projection.destination != FloatOutput::BFloat16 || projection.rotation ||
      projection.lowRank->parts.empty() || input.sameView(output))
    throw std::invalid_argument("LoRA requires separate plain BF16 projection input/output and nonempty factors");
  requireBytes(input, uint64_t{rows} * projection.inputSize * sizeof(uint16_t), "LoRA input");
  requireBytes(output, uint64_t{rows} * projection.outputSize * sizeof(uint16_t), "LoRA output");
  for (const LowRankPart &part : projection.lowRank->parts) {
    if (!part.rank || part.rank > 256 || !part.outputSize || !part.outputStride || !std::isfinite(part.scale) ||
        uint64_t{part.outputOffset} + uint64_t{part.outputSize - 1} * part.outputStride >= projection.outputSize)
      throw std::invalid_argument("invalid LoRA factor dimensions, scale or output columns");
    requireBytes(part.down, uint64_t{part.rank} * projection.inputSize * sizeof(float), "LoRA down factor");
    requireBytes(part.up, uint64_t{part.outputSize} * part.rank * sizeof(float), "LoRA up factor");
    requireBytes(scratch, uint64_t{rows} * part.rank * sizeof(float), "LoRA rank scratch");
    const Parameters parameters{projection.inputSize, part.outputSize, part.rank, rows,
                                projection.outputSize, part.outputOffset, part.outputStride, part.scale};
    graph.add("lora_down", {input, part.down, scratch}, parameters,
                {(part.rank + 3) / 4, rows, 1}, {128, 1, 1});
    graph.add("lora_add", {scratch, part.up, output}, parameters,
                {(part.outputSize + 3) / 4, rows, 1}, {128, 1, 1});
  }
}

} // namespace splash::ops
