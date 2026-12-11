# Changes in the private fork

## 1.7.8+lora-burst.1

- Load ordinary MLX F32 LoRA factors directly for unlooped safetensors Qwen4,
  including fused attention and GDN projections. Keep original base weights,
  adapter scale and served adapter files intact; isolate caches by adapter digest.
- Add opt-in, target-verified 16-row Burst from prompt/history matches. Preserve
  DFlash2 as the normal path, including after accepted or rejected copied spans.
- Report loaded LoRA identity and committed Burst counters in native status.
- Add descriptor, command, GPU LoRA math and whole-model verification coverage.

Based on upstream Splash 1.7.8. This is a private build, not an upstream release.
