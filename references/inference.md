# Inference images and model compatibility

Verified documentation snapshot: 2026-12-04. Tags are reproducible candidates,
not a guarantee of support for every C550 model or host-driver version.

## SGLang

The vendor's 0.5.14 quick start lists C500/C550 and C600 hardware and provides:

```text
cr.metax-tech.com/public-ai-release/maca/sglang:0.5.14-maca.ai3.8.2.122-torch2.10-py310-ubuntu22.04-amd64
```

The example model is `metax-tech/DeepSeek-V4-Flash-0731-W8A8`, with
`--quantization w8a8_int8` and BF16 KV cache. Read the full model tutorial before
copying its TP/DP, speculative decoding or attention parameters to another
checkpoint. Flash-1017 compatibility is not established by a Flash-0731 example.

Source: [MetaX SGLang quick start](https://developer.metax-tech.com/llm-inference/sgldocs/v0.5.14/getting_started/quick_start.html).

## vLLM-MetaX

This is a separate MACA hardware backend for vLLM. A known image family is:

```text
cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.29.0-maca.ai3.9.0.9-torch2.10-py312-ubuntu24.04-amd64
```

Use it when the task selects vLLM, after checking current driver and model
requirements. Do not assume its MACA 3.9 stack applies to the SGLang 3.8.2 image.

Source: [vLLM-MetaX 0.29 release](https://vllm-metax.readthedocs.io/en/latest/release/0.29.0/en.html).

## Model capacity

Distinguish checkpoint payload from runtime memory. Include non-quantized
weights/scales, activations, KV cache, graph/workspace buffers and communication
allocations. Do not equate all Flash checkpoints or substitute a 671B model's
parameter count. Eight nominal 64GB cards alone do not establish that a
particular checkpoint fits or that a runtime supports its attention kernels.

## Container acceptance

Verify GPU enumeration, a small GPU tensor operation with synchronization,
then a short generated response from the requested checkpoint. Only then test
long context, concurrency and advanced caching/speculative features. Record
failures rather than automatically changing dtype or checkpoint to claim a pass.

## Flash 1017 integration evidence

When diagnosing quantized Flash 1017, shared CPU Engram, FP8 KV decode or low-ratio
DirectLinker pools, read [the compatibility observations](flash1017-compatibility.md).
They distinguish vendor-image backport tests from framework-branch and joint
P/D/cache acceptance. They do not supersede the requested precision or features.

## P/D queue waiting and retry policy

Inspect both the client and native Router retry policies when a run requires zero
retries. A client setting alone does not disable Router retries. In a tested vendor
Router, `--disable-retries` is a separate launch option; confirm its semantics in
the installed version and retain the actual argv and retry/error counters.

A Decode `WaitingForInput` timeout can include time spent queued at Prefill before
the first KV chunk arrives. Compare its installed timeout and runtime environment
with observed queueing and TTFT before blaming physical RDMA bandwidth. Keep the
inner wait finite and consistent with the requested outer deadline. Changing this
setting does not prove a performance fix or justify changing acceptance deadlines.


## Benchmark entry readiness after a service rollover

A temporary Kubernetes port-forward can outlive an apparently healthy Service
selection and reset its first new connection after a Pod replacement. A running
local PID or listening socket alone is not an end-to-end route check. Before
starting a full rollout, confirm the current Router Pod/rollout, the owned
forward PID/start ticks and listener, and a stable application-level health
window. Keep connection failures in the evidence. Missing-auth checks should
still reject access; a 200 response is an authentication failure, not readiness.

Health polling/reconnection is distinct from replaying a model request. Preserve
zero inference retries when required. If an entry preflight fails before any
formal trial, retain it as a failed preflight and use a separately identified
attempt after the route is verified; do not rewrite it as a successful trial.
