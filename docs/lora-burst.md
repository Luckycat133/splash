# Qwen4 with Songe on Splash 1.8.1+lora-burst.1

Keep the existing Songe model binding and adapter selection. Point only its
Qwen4 `splash_binary` to the versioned launcher. Keep `native_lora` and
`burst_edit` enabled. Retain the previous launcher for rollback.

With a local Qwen4 target and a compatible draft, pass the prepared model
folder via `--model-dir` and the original MLX folder via `--lora-adapter`.
The adapter folder must contain `adapter_config.json` and
`adapters.safetensors`. The engine keeps the F32 factors separate from the
quantized base. The upstream PEFT option `--lora` is mutually exclusive.

Splash runs draft layers after target verification while the CPU processes
the result. This upstream Draft Ahead path needs no extra predictor or
training. It differs from the Head Start paper. Burst optionally proposes
tokens from the existing history with `--burst-edit on`.

In `/status`, check `model_timing.lora.applied` and `weights_sha256` in the
same object. The cumulative `model_timing.draft_ahead_cycles` appears after
a cycle uses draft layers computed in advance. Burst reports its own
`enabled`, `proposed_tokens` and `accepted_tokens` under `model_timing.burst`.
A request with no matching history can finish with zero Burst proposals.
