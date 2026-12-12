# Native Qwen4 LoRA and Burst

Private build: `1.7.8+lora-burst.1`, based on Splash 1.7.8.

The `perf/lora-f32` branch contains an unreleased `1.7.8+lora-burst.2` candidate.
It leaves the installed build in place until runtime acceptance is complete.

The `perf/burst-backoff` branch builds on that candidate as
`1.7.8+lora-burst.3` (unreleased). After zero of 15 proposals match, the
request uses the draft for three committed cycles. One to seven matches cost
one draft cycle. Consecutive weak blocks double the delay up to eight cycles,
and eight or more matches reset it. This cannot avoid the first miss or
guarantee a speedup. The switch still defaults to off.

```sh
splash serve --model local/qwen4 \
  --model-dir /models/Qwen4-35B-A3B-MLX-4bit \
  --draft-model /models/Qwen4-35B-A3B-Dflash2 \
  --lora-adapter /adapters/served-version \
  --weights original --burst-edit on
```

Use the exact base and served adapter selected by the calling application.
`--lora-adapter` requires local `--model-dir`. It reads `adapter_config.json`
and `adapters.safetensors`, rejects unsupported or incomplete factors, and
supports ordinary MLX LoRA for unlooped safetensors Qwen4 only. Rank is 1–256;
factors must be F32 and their combined file at most 1 GiB. Configuration `scale`
is the multiplier itself, not alpha divided by rank. Every supplied factor must
map to a supported projection. Looped adapters and GGUF targets are unsupported.

The original quantized base stays intact. BF16 activations multiply F32 down
factors into F32 scratch, then F32 up factors; the delta is rounded to BF16
before BF16 addition, matching the ordinary MLX LoRA operation order. Factor
images and scratch are included in memory planning. Two small supplemental
Metal kernels compile once on first use via the system Metal service; no
additional compiler download or inference daemon is required.

The performance candidate reuses the full-F32 SIMD matrix down kernel for
aligned batches of at least eight rows. Aligned up projections use F32 8x8
matrix tiles; medium/tail batches can share factor reads across four rows,
while small and unsupported shapes retain the original path. Factors and rank
scratch stay F32, and each delta is rounded to BF16 before adding the base
output. The different F32 reduction order need not produce bit-identical values
to the dot-product path. No adapter merge, base requantization, routing change,
additional dependency or service is introduced.

`build/engine-tests/lora-metal build/splash.metallib` checks numerical bounds,
two-stage rounding, aligned and tail shapes, strided columns and buffer guards.
Add `--benchmark` for down/up/combined GPU timings over the served adapter's
projection shapes. The same test source must be used for both builds, with
shader validation disabled for timing and enabled for correctness.
`decode-profile` also accepts `--lora-adapter DIR` for fixed-work whole-model
profiling. These diagnostics do not substitute for actual serving validation.

`--burst-edit` defaults to `off`. When `on`, a single active lane with at least
a 16-token prompt/history match may propose 15 copied tokens after its pending
anchor. All tokens are checked by the LoRA-adapted target. Greedy and sampled
decoding retain target verification; a mismatching token ends the copied span.
DFlash2 remains loaded and handles ordinary continuations. Grammar constraints,
thinking limits, multiple active lanes and short output budgets use the normal
path. This is a 16-row native shortcut, not DankAttn's 64-row implementation.
Acceleration depends on copy opportunities and target acceptance; no universal
speedup is implied. Greedy and sampled runs need not produce identical text
with Burst off/on: different verification shapes change floating-point
rounding, and sampled cycle grouping also changes random-number consumption.

Native `/status` exposes `model_timing.lora` (applied modules, rank, scale,
original weights digest and path) and `model_timing.burst` (enabled, cycles,
proposed/accepted tokens, rejected cycles). Check these fields after a real
request to distinguish enabling an option from actually taking the shortcut.
Adapter contents join the model identity, so KV and recurrent caches cannot be
reused across different adapters. No fused model copy is written.

Focused checks: `make test-lora-metal` on Apple Silicon, CPU model-configuration
and native-arguments tests, and `model-runtime-oracle --lora-adapter DIR
--burst-only` with a compatible prepared Qwen4/DFlash2 model. The oracle checks
accepted/rejected spans, exact state/logits against the same 16-row target
with neural drafting executed, continuation and sampled target draws. It
reports cross-schedule text differences separately; add
`--burst-cross-schedule-bit-equality` to require that stronger diagnostic.
`--stage-expert-tiles` is an independent test mode, never a production default.
