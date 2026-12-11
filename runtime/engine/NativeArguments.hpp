#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/ModelDescriptor.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>

namespace splash::engine {

// A command line the native process cannot run.
class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// MODEL_DIRECTORY or its target/draft metadata cannot be served.
class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// Inputs emitted by server._native_command and pinned by native_command_golden.txt.
struct NativeArguments final {
  std::filesystem::path modelRoot;
  // The model served for MAX_CONTEXT, with YaRN past its native window.
  model::ModelDescriptor model;
  // Zero for auto.
  uint32_t maxContext = 0;
  // --relaunch-context: the first engine's served context; zero for none.
  uint32_t relaunchContext = 0;
  uint64_t maxMemoryBytes = 0;
  // Automatic without MAX_CACHE_DISK_BYTES, as the server's default.
  CacheDiskQuota maxCacheDisk{.automatic = true};
  // --max-cache-disk-writes: average daily SSD write budget; zero for none.
  uint64_t maxCacheDiskWritesBytes = 0;
  // --cache-history-spacing: sparse-history spacing, at least kSparseHistoryFloorTokens.
  uint32_t cacheHistorySpacingTokens = Cache::kSparseHistoryTokens;
  // --persistent-cache: keep cache files across processes.
  bool persistentCache = false;
  // --cache-dir: empty uses ~/Library/Caches/Splash/prefix-cache.
  std::filesystem::path cacheRoot;
  kv::Format kvFormat = kv::Format::Int8;
  ops::GdnStateFormat stateFormat = ops::GdnStateFormat::Float32;
  // --cached-states exact: cached states keep stateFormat, not codes.
  bool exactCachedStates = false;
  double decodeShare = EngineConfig{}.decodeShare;
  uint32_t maxImagePatches = ops::kMaximumImagePatches;
  // --idle-release SECONDS|off, infinite for off.
  double idleReleaseSeconds = RuntimeResourcesConfig{}.idleReleaseSeconds;
  // --idle-sleep prevent|allow: keep the Mac awake during requests.
  bool preventIdleSleep = true;
  // --ane on|off: allow a faster Neural Engine split of dense prefill.
  bool neuralEngine = true;
  // --ane-calibration again: replace this Mac's saved split calibration.
  bool recalibrateAne = false;
  // --ple-memory and --expert-memory: BYTES caps their SSD-backed stores,
  // auto uses the memory plan, and off loads the table or experts whole.
  StreamedSetting pleMemory;
  StreamedSetting expertMemory;
  // --sparse-kv-memory BYTES|auto: hot-block cache size, auto at its floor.
  std::optional<uint64_t> sparseKvMemory;
  // --kv-spill always: spill every supported request for validation.
  bool kvSpillAlways = false;
  // --verify-rows auto|all: select adaptive or complete verification blocks.
  model::VerifyRows verifyRows = model::VerifyRows::Auto;
  bool burstEdit = false;
  // --max-concurrent-requests: lanes, up to ExecutionLimits::maximumBatchWidth.
  uint32_t lanes = model::ExecutionLimits::defaultLanes;
  // --activations auto|bf16; omitted inherits the model default.
  std::optional<ops::Int8Activations> int8Activations;
  // --weights original|auto: published 16-bit projections or their Q8_0 forms.
  model::gguf::Float16Weights weights = model::gguf::Float16Weights::Published;
};

// Reads `serve-native MODEL_DIRECTORY MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto
// [MAX_CACHE_DISK_BYTES] [--name value]...`, whose command main has matched,
// and inspects the model the directory, its model root, holds. Throws
// UsageError for a command line it refuses and ModelRootError for the model
// root it names.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
