---
name: metax-c550
description: >-
  Deploy and diagnose LLM inference on MetaX C550 / MXC550 GPUs with MACA,
  SGLang or vLLM-MetaX; select compatible images and measure memory bandwidth,
  peer transfers and collectives. Use for 沐曦 C550 software and performance work.
---

# MetaX C550

Handle the MACA software stack, inference runtime and performance evidence.
For managed-cluster quotas, AID lifecycle, AFS mounts or registry permissions,
use the site's cluster instructions. Do not infer platform endpoints from GPU
vendor or transfer another cluster's credentials. This skill is usable outside
any particular laboratory.

## Establish the runtime

Record GPU model/count/memory, CPU architecture, host driver, container MACA,
PyTorch and inference framework versions separately. MACA user-space libraries
inside a container do not install or upgrade the shared host driver.

```bash
uname -m
mx-smi
mx-smi -L
mx-smi topo -n
python3 -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.device_count())'
```

`torch.cuda` is also the compatibility API on MACA; it does not prove NVIDIA
hardware. Device nodes alone do not prove the runtime can execute GPU kernels.
If `mx-smi`, MACA or PyTorch is missing, establish a compatible runtime before
reporting GPU throughput. Do not install a host driver on a shared node merely
to make a container work.

## Choose and deliver an image

Read [references/inference.md](references/inference.md) when choosing an image
or deploying a model. Preserve the requested framework; an SGLang deployment
requires the MetaX SGLang image, not the vLLM-MetaX image or an NVIDIA build.
Check the exact tag, architecture, driver recommendation and model-specific
support against current vendor sources.

Authenticate with password-stdin or a mode-0600 temporary auth file. Never put
credentials in argv, manifests, documentation or image layers. Use the site's
approved egress route. Preserve the source digest when mirroring, verify the
remote platform and digest, and exercise the destination's manifest and blob
pull path. A registry `/v2/` 401 or successful login is not a successful pull.
Keep the healthy instance until its replacement image is verified.

## Measure and interpret performance

Read [references/benchmarking.md](references/benchmarking.md) for the bounded
benchmark script, bandwidth conventions and collective limitations. Use only
an authorized, otherwise idle allocation. Report observed results separately
from vendor specifications and estimates.

For independent-stream bidirectional or concurrent host copies, use the MACA
runtime helper in [references/benchmarking.md](references/benchmarking.md).
CPU affinity does not prove the host buffer's NUMA placement. A pinned allocator
may reuse earlier pages; explicitly place/register buffers and sample page
locations when diagnosing aggregate bandwidth. Default-stream reverse copies
may understate achievable simultaneous bandwidth. Keep the framework-path result
as a separate observation rather than calling it a physical-link limit.

For model serving, record checkpoint revision and quantization, context and
output lengths, concurrency, TP/DP/EP layout, KV dtype, speculative decoding,
TTFT/TPOT percentiles and successful output-token throughput. SLA1 is a
report-specific latency constraint; inspect its definition and hardware rather
than treating the label as a framework or universal threshold.

For telemetry, test both network directions explicitly. Prefer an existing
site collector; if inbound scraping is unavailable, use an authenticated
outbound remote-write/log/OTLP route with bounded buffers. Verify a unique
marker by reading it back, not just accepting an HTTP 200. Keep request IDs
out of metric labels.

## Verify multi-node RDMA

For multi-node MCCL, RoCE or P/D network validation, read
[references/rdma.md](references/rdma.md). Check allocated uverbs devices,
HCA ports and GIDs before testing; environment variables do not allocate RDMA
devices. Require explicit IB/GDRDMA evidence and keep collective bandwidth
separate from single-HCA or KV-transfer throughput.

## Reuse upstream work

Read [references/upstream-skills.md](references/upstream-skills.md) when
working on kernels, framework upgrades or operator evaluation. Upstream
instructions and scripts require inspection before use; importing a skill
is not authorization to execute its external actions.
