# Qwen4 and Qwen3.8-27B with Songe on Splash 1.8.1+lora-burst.2

Keep Songe's existing adapter selection. Set each supported model's
`splash_binary`, `native_lora` and `burst_edit` in its own binding. Use the
regular launcher for Qwen3.8-27B with its DFlash2 draft. Keep custom PLE
cache settings on the Qwen4 launcher only.

With a supported local target and a compatible draft, pass the prepared model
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
