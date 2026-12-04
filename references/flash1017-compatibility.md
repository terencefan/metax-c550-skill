# Flash 1017 compatibility observations

Observed on C550, 2026-12-04, with a vendor SGLang 0.5.21 build, container MACA
3.10.0.10, PyTorch 2.10.0+metax3.10.0.4.dsv41 and host driver 3.4.24.
This is an experimental integration record, not a supported deployment recipe.
The work is tracked in [the experimental SGLang fork PR](https://github.com/terencefan/sglang/pull/26).

## Precision and compute are separate

Preserve the requested checkpoint and KV storage formats when testing an adapter.
Tile-local BF16 arithmetic over FP8/packed-FP4 storage is not native FP8/FP4
compute performance. A guard accepting a kernel is not numerical evidence:
use randomized values and nonuniform scales, not only all-ones probes.

The tested backport retains quantized weights, translates registered MACA host
pointers and registers each TP rank's owned Engram rows over one shared CPU backing.
An FP8 GEMM tile adapter, packed-FP4 expert adapter and MCCL intranode combine
adapter were needed. Native DeepEP combine faults reproduced without model
weights; a later asynchronous Engram stack was not sufficient to blame Engram.

## KV decode and the direct linker

The installed FlashMLA native FP8 sparse decode rejected C550. A selected-row
BF16 workspace over unchanged FP8 pages passed sixteen GPU cases against CPU
byte decoding and FP32 attention references. It also completed baseline model
generation, including a 59-token sequence. This does not establish its throughput.

Check page padding, quantization layouts, invalid/negative indices, empty rows,
extra KV and attention sink semantics. Do not assume a paged gather masks
negative IDs safely. Only the selected candidates should expand into workspace;
a full-pool BF16 expansion changes the capacity model.

A model with compression ratios 1/2 can have no C4/C128 pools. The tested image's
direct-linker assembler accessed these absent pools. A low-ratio device-view
adapter follows the existing host-cache page geometry, without allocating an L2
host pool. Page views, indexer payload/scales, shared source-layer mappings and
packed draft SWA all need coverage. CPU pointer/byte checks are partial evidence;
actual model cache writeback and restore remain mandatory.

Decode radix admission was also rejected by the image. An explicit experimental
MACA opt-in changes only that admission decision; it does not prove that prefix
transfer or compressed state restoration is correct. Preserve unrelated model
and L2 restrictions. Merely deleting a rejection is not cache acceptance.

## Validation and release boundaries

Hash-check the owning source before applying a bounded patch. Check undefined
names in the patched source, then execute representative paths: syntax compilation
alone misses missing runtime imports. Fake globals can hide that same defect.
Publish immutable, content-addressed bundles; verify all members before activation.

Keep these evidence levels separate:

- A parser accepting arguments, or a kernel compiling.
- Independent numerical and page-layout checks.
- Complete model generation and correct thinking/tool response fields.
- Joint DSpark, RDMA P/D KV and L3 restore with both device caches flushed.
- Realistic concurrent rollout, memory peaks and performance measurements.

For Decode-output L3 acceptance, generate more than a page of output, flush both
P/D device caches, and require a subsequent turn to restore beyond the original
Prefill input. Otherwise a hit may prove only Prefill prompt caching. Repeat the
continuation after another flush and compare results. Generic store health or
an unrelated RDMA put/get does not prove model-KV restoration.

The joint speculative/P-D/cache/rollout acceptance was still pending at this
snapshot. Do not turn these partial backport observations into a production
support or latency claim, or imply that the fork branch itself passed hardware
tests solely because equivalent vendor-image patches ran successfully.
