#pragma once

// Ordinary MLX Linear LoRA: original F32 factors, transposed into an owned
// weight image, attached to the target's existing projections. No base
// weight is merged, converted or requantized.

#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace splash::model {

struct Qwen4ExpLayout;
struct Qwen4ExpWeights;

inline constexpr std::string_view kLoraConfiguration = "adapter_config.json";
inline constexpr std::string_view kLoraWeights = "adapters.safetensors";

struct LoraAdapterInfo final {
  std::filesystem::path directory;
  uint32_t rank = 0;
  float scale = 0.0F;
  uint32_t moduleCount = 0;
  uint64_t imageBytes = 0;
  std::string configDigest, weightsDigest;
  std::array<int64_t, 5> configIdentity{}, weightsIdentity{};
};

// The source module's output columns in a fused mixer projection, or the
// mixer's output projection. Safetensors Qwen4 keeps all rows and GDN value
// heads in their original order (SafetensorsImage::mixer).
struct LoraProjectionInfo final {
  std::string module;
  uint32_t layer = 0;
  uint32_t inputs = 0, outputs = 0, outputOffset = 0;
  bool mixerOutput = false;
};

// Metadata-only plan, which rejects every unsupported, unmatched, aliased or
// incomplete tensor. A projection requires both original F32 factors.
[[nodiscard]] std::vector<LoraProjectionInfo> loraProjectionInfo(
    const SafetensorsCheckpoint &checkpoint, const Qwen4ExpLayout &layout, uint32_t rank);
[[nodiscard]] uint64_t loraImageBytes(const SafetensorsCheckpoint &checkpoint,
                                      const Qwen4ExpLayout &layout, uint32_t rank);

class Qwen4LoraFiles final {
public:
  Qwen4LoraFiles(metal::MetalBackend &backend, WeightImages &images,
                 const LoraAdapterInfo &adapter, const Qwen4ExpLayout &layout);
  // Attach every validated factor and include its image in target files,
  // whose memory and identity the normal runtime owns and accounts.
  void apply(Qwen4ExpWeights &weights);

private:
  struct Planned;
  metal::MetalBackend &backend_;
  WeightImages &images_;
  LoraAdapterInfo info_;
  std::shared_ptr<Planned> planned_;
};

} // namespace splash::model
