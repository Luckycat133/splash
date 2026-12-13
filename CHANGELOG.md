# Changes in the private fork

## 1.8.1+lora-burst.2

- Load original F32 MLX adapters for Qwen3.8-27B with DFlash2, Draft Ahead and optional Burst.
- Recognize the nested language model prefix and round the adapted projection before adding the residual.

## 1.8.1+lora-burst.1

- Bring upstream Splash 1.8.1 and automatic Draft Ahead to Songe's Qwen4 backend.
- Keep the original MLX F32 LoRA factors and optional Burst lookup alongside
  the upstream PEFT option. Load only one adapter format per model.
- Report draft cycles that used previously computed layers in the engine status.

## 1.7.8+lora-burst.4 (unreleased local candidate)

- Reuse the lookup index for 32–256 row history windows with a 24-row
  minimum and target verification in blocks of up to 16 rows.
- Check the next anchor before continuing, shrink on edits, and report
  the largest planned window in `model_timing.burst.max_window_rows`.

## 1.7.8+lora-burst.3 (unreleased local candidate)

- Fall back to the normal draft after a weak lookup-only block. Each request
  waits three draft cycles after zero matches, one after one to seven,
  and none after eight or more.
- Test recovery and retries after a rejected block on the target model.

## 1.7.8+lora-burst.2 (unreleased local candidate)

- Batch aligned LoRA down projections with the existing full-F32 SIMD matrix
  kernel. Add F32 matrix and four-row reuse paths for up projections, retaining
  small, unaligned and tail fallbacks and the original two BF16 rounding stages.
- Preserve original factors, adapter selection and model weights without merging
  or requantization. F32 accumulation order can differ from the scalar path.
- Add real-shape GPU microbenchmarks and adapter-aware decode profiling. Final
  whole-model and serving acceptance is required before replacing the stable build.

## 1.7.8+lora-burst.1

- Load ordinary MLX F32 LoRA factors directly for unlooped safetensors Qwen4,
  including fused attention and GDN projections. Keep original base weights,
  adapter scale and served adapter files intact; isolate caches by adapter digest.
- Add opt-in, target-verified 16-row Burst from prompt/history matches. Preserve
  DFlash2 as the normal path, including after accepted or rejected copied spans.
- Report loaded LoRA identity and committed Burst counters in native status.
- Add descriptor, command, GPU LoRA math and whole-model verification coverage.

Based on upstream Splash 1.7.8. This is a private build, not an upstream release.
