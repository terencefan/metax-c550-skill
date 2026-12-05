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
The shared physical backing does not eliminate TP reductions: with owned-row
registration, each rank reads its rows, zeroes unowned output and AllReduces the
BF16 result. Verify the actual dispatcher rather than inferring communication
from the `shared` layout name. For this model, the two Engram layers together
read 12,672 useful host bytes/token across all eight ranks; 1,584 bytes/rank is
only a balanced mean. Each layer reduces 12,288 BF16 output bytes/token/rank.
Local random-read estimates must include rank skew and the separately measured
collective cost before being called full lookup latency.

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

## Uniform verify padding

TP8 can pad a logical verify7 batch to eight physical rows. The tested image
needed consistent handling in attention metadata, Engram hashing and low-ratio
source projections. Preserve gamma6/verify7: padding is not an accepted token.
Keep Engram history unchanged and mask nonlogical rows. For low-ratio sources,
update compressor state only for live rows, while keeping indexer inputs aligned
with its physical-row paged metadata. Trimming every indexer input can introduce
another shape mismatch. Six batch widths (1, 2, 3, 4, 8, 16) passed focused GPU
mapping/hash probes; the resulting full P/D configuration completed warmup.
Warmup does not establish successful model KV transfer or joint generation.

## Mooncake transport and registration

Do not infer the installed transport from `--disaggregation-transfer-backend
mooncake` or a requested `rdma` protocol alone. In the tested MACA build, the
default transfer engine selected MACA IPC. A mixed GPU/CPU buffer registration
then returned -1, while the vendor Python wrapper only logged at debug level.
The service reached healthy warmup but its first real P/D request failed with
unregistered-address errors and KVTransferError.

The [Mooncake MetaX peermem example](https://github.com/kvcache-ai/Mooncake/pull/5550)
uses `MC_MACA_HOST_TRANSPORT=1` and `WITH_NVIDIA_PEERMEM=1` with RDMA. Treat these
as build/driver-specific settings, not universal defaults. On an RDMA-equipped
C550 worker, this combination selected `Using RDMA host transport for MACA` and
registered a 1 MiB GPU buffer together with a small CPU buffer successfully.
A subsequent duplicate registration returned -7 (overlap), which is distinct
from the original successful registration. An additional allocation-only probe
on another worker did not complete and was stopped; it is not passing evidence.

Check native registration return codes and fail initialization on unexplained
errors. Keep exact region ownership and lifetime evidence before deciding an
overlap is harmless. Do not silently serve after a failed batch registration.
Verify the chosen HCA/GID and actual startup log, then test cross-node GPU KV
transfer and complete model requests. Local registration success alone is not
RDMA transfer acceptance. Later vendor-image tests completed cross-node GPU
checksum validation and real short/thinking P/D requests. Concurrent rollout
and the fork branch still require their own evidence.

## Eager indexer score workspace

A long prefill can fail in `DeepseekV41Indexer.scores` before a later DeepEP
receive timeout appears on the surviving ranks. Check the first rank exception.
The tested vendor Torch fallback capped one BF16 `[rows, heads, columns]` tensor
at 1 GiB, while its relu/product/reduction temporaries approached three times
that amount. An OOM reported while allocating 784 MiB still showed device free
memory, so do not infer the allocator's exact failure mechanism from that line.

The experimental `SGLANG_METAX_BOUNDED_INDEXER_SCORES=1` patch limits the existing
Torch row chunks to 64 MiB on MACA. Five real C550 component cases retained exact
scores and selected indices; two 784-MiB shapes reduced peak allocation increments
from about 2.35–2.37 GiB to 236–264 MiB. This bounds a workspace rather than lowering
context length or expert count. It is a patch opt-in, not an asserted stock-image
feature or a full model acceptance result. Profile the total temporary footprint,
replay the failing prefix, and rerun the requested full rollout before release.
The fork has a different score-budget helper: apply the cap after its optional
large-prefill override, while preserving other runtimes' behavior.

## Long tool-call requests

Check the entire deadline chain before full agent rollout: SDK/model adapter,
authenticated proxy and native P/D router. A tested proxy returned 502 after
1200 seconds while the model remained active; the installed native router had
a separate 1800-second default. Align explicit deadlines with the task budget,
verify flags against the installed parser, and record the actual deployed
commands. Short generation and SSE probes do not verify a multi-hour deadline. Also check
process lifetime independently of HTTP deadlines: an interactive command handle
can end while a request is still running. Put long evaluation and temporary
forwarding processes under a deliberately bounded process supervisor, retain
PID/start-time ownership, and inspect the same handle on observation timeouts.
A dead forwarding process can leave native generation active; drain only the
exclusively owned request before retrying.

Avoid layered automatic retries for expensive, non-idempotent generation. Set
retry behavior explicitly in both the SDK adapter and agent wrapper. After a
client-side timeout, verify whether the original request remains active before
retrying; abort only requests in the exclusively owned test allocation.

Use a non-generating readiness endpoint where the installed worker provides
one. In the tested runtime, `/ready` stayed available while busy, whereas
`/health` could perform a synthetic generation and time out. Preserve worker
readiness checks rather than replacing them with frontend-only liveness.
The native router can also return 200 from `/health` before background P/D
worker registration completes. In the tested build, an empty pool returned
503 from `/readiness`; admit traffic only after the required healthy worker
roles are registered. Verify these endpoints against the installed version.

## Native Store pressure probes

Check the installed Mooncake parameter semantics before a large pressure run.
In a tested MACA image, `SoftPinAction.DISABLE` with no TTL accepted 1/16/64 MiB
objects and checksum-correct reads. Setting `soft_pin_ttl_ms=0` explicitly
returned `INVALID_PARAMS` for all three sizes, despite the DISABLE action.
Omit the TTL for that version rather than changing the model's cache policy.
This observation is version-specific; do not impose it on another client build
without checking its API and a bounded put/get.

A successful get may grant a read lease, temporarily preventing removal.
A zero scoped-remove count does not prove every synthetic key was deleted.
Track the exact generated keys, retry only their unique namespace for a bounded
lease interval, and batch-check absence. The tested SDK also supports
`batch_remove(exact_keys, force=True)`. Use that only for known diagnostic objects
after their own I/O has completed, with a validated unique namespace and a final
absence check. Never force model keys. Treat existence RPC errors as errors,
not cache misses, and never use a global purge as post-pressure cleanup.

To prove model-KV eviction behavior, seed a model prefix and verify restoration
before pressure. After actual eviction, flush only the device caches and check
the same prefix's miss and correct cold recomputation, then recheck L3 restore.
Purging the Master after pressure would manufacture the miss and invalidate
that evidence. A generic Store eviction counter alone is insufficient.

A later isolated one-TiB DRAM test wrote 17,204 objects of 64 MiB with one replica,
observed 2,954 newly evicted keys, verified retained-object checksums and confirmed
all synthetic keys absent after scoped cleanup. A fixed 1,408-token diagnostic
input had cold/resident/restored hit counts of 0/1280/1280 both before and after
pressure. Cold recomputation and each matched resident/restore pair agreed on
all 64 output IDs. This is one cache-integration case, not a full-context,
concurrent rollout, physical-bandwidth or latency-SLA result.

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
continuation after another flush and compare results. Hold the matched prefix
length fixed: a longer continuation can publish another page, so comparing two
requests with different hit lengths also changes the partial-prefill GEMM shape.
A tested example used 256-token pages, a 768-token initial prompt, 384 generated
tokens and a 64-token suffix. The follow-up's hit was capped at 1024 tokens,
including Decode-produced KV; restored, resident-repeat and restored-repeat
continuations matched exactly. Assert the actual page size, hit counts and
output IDs, rather than relying on this example's constants for another setup.

In this MACA runtime, BF16/FP32 projections over identical rows could differ
slightly when the GEMM row count changed. Keep cold-versus-partial numerical
results separately, investigate material drift, and retain semantic checks.
Do not call a cache namespace isolated merely because `cache_salt` was accepted:
the tested router path still hit the old prefix. Verify zero cached tokens for
a genuine cold control. If a purge is needed, prove exclusive ownership of the
Master and require an explicit execution flag; never purge a shared Store.
Generic store health or
an unrelated RDMA put/get does not prove model-KV restoration.

The joint speculative/P-D/cache/rollout acceptance was still pending at this
snapshot. Do not turn these partial backport observations into a production
support or latency claim, or imply that the fork branch itself passed hardware
tests solely because equivalent vendor-image patches ran successfully.


## Timing and rolling-window telemetry

On the admitted vendor build, tokenizer first-token time was stamped when its
first output batch arrived. A nonstreaming request may not deliver that batch
until completion. Such historical TTFT samples can include decode time and
must not be treated as precise first-token latency. Until an internal timestamp
backport is deployed and checked with real requests, show streaming-only TTFT.

A request-level TPOT histogram should observe `(finished - first_token) /
(completion_tokens - 1)`, excluding missing/invalid timing and outputs with at
most one token. The token-weighted inter-token interval histogram is a separate
metric. Scheduler timestamps are already rebased by request-stat deserialization;
converting the clock twice corrupts cross-host timing. Test both streaming and
nonstreaming paths, including a request completed in its first output batch.

For verification-weighted acceptance length, divide live committed-token counter
rates by live request-verification counter rates from the same KV-settlement
events. Use grammar-retained lengths including bonus, before EOS/output-limit
emission trimming. Exclude retired rows, include zero-token grammar settlements,
and let only the TP/CP reporting leader count each attention-DP shard. Raw batch
size can include retired rows and must not replace the settled population.
Export accepted-length integer occurrences with zero baselines and actual verify
width; these are not cumulative histogram buckets.
These counters advance for ongoing requests, not just completed requests. A long
stream can therefore show live KV settlements while finished-request output-token
counters stay flat. Verify the installed update callsite and counter HELP rather
than inferring the event population from the metric name.
A time-average of acceptance gauges and a generation/finished-
request verification ratio have different semantics. Deduplicate TP reports.
Use 15-minute counter windows for rates and ratios, 15-minute time means for
gauges, and merged 15-minute histogram buckets for percentiles; do not average
one-minute P50/P95 values. Keep current health and generation flags unsmoothed.

A synthetic packed-FP4 tile experiment on one idle C550 found BK32 faster than
BK64 and BK128 for N/K4608/5120 and5120/2304 with BM16/BN64 and two 128-aligned
expert segments containing 7 and23 valid rows. All nine numerical cases passed,
but larger K tiles were slower, so increasing BK is not an established decode
optimization. This component result does not attribute whole-model latency.


## Selected-expert staging and FP32 MoE output experiment

A bounded vendor-image experiment keeps persistent expert weights packed FP4,
dequantizes one selected expert into a temporary BF16 workspace, and uses native
`torch.mm`. Keeping the final down projection, routing-weighted gather and MCCL
reduce-scatter in FP32 until the final BF16 conversion improved the independent
numerical comparison. Every rank, including ranks receiving no expert tokens,
must use the same collective dtype. Keep the gate/up output in the activation
path's expected dtype. This is a deployment-specific candidate, not a stock
SGLang flag or an accepted full-model configuration.

On PyTorch 2.10 with the admitted MACA runtime, BF16-input `torch.mm` supports
`out_dtype=torch.float32`. Disabling reduced-precision BF16 reduction alone did
not remove differences near BF16 rounding midpoints. Two BF16 paths may disagree
after cancellation even when each projection has small normalized error. Compare
both to an independent reference; do not simply relax the failed tolerance.
The experiment used CPU FP64 matrix products and source-rank routing sums, with
only the unchanged vendor activation and FP8 quantizer shared by the reference.

Eight-rank tests with two real active experts per rank, 16 tokens per rank,
actual SiLU/clamp, FP8 quantization, Triton gather and MCCL combine passed the
original rtol0.02/atol0.125 checks plus normalized RMS below0.5%. With three
warmups and ten measurements, a barrier before each timed call, and the median
of rank medians, the BF16-first-dispatch component measured about4.98ms versus
2.11ms, and FP8-first-dispatch about6.07ms versus2.15ms. Candidate temporary
allocation increments peaked around52.8/55.3MiB respectively. These results do
not prove all-expert, full-model, long-context, cache or rollout acceptance.
The independent FP8-dispatch reference's maximum normalized error was0.0836%.
Guarded runner-function checks also covered an empty expert rank; allocator
adaptation in that harness does not prove complete serving initialization.

A small metadata-sync coalescing experiment retained the original global maximum
and bounds checks but showed no stable gain for the actual128-aligned layout.
It was not selected for the candidate. Collective-kernel durations include
waiting for other ranks; a tiny MAX AllReduce's duration is not physical-link
bandwidth. Kernel and CPU-operation sums can overlap or nest.

For independent references, select rows actually consumed by gather's output
indices and valid routes. Nonnegative expert IDs alone can include alignment
padding whose values are uninitialized and never used. Such padding invalidated
an early oracle. Preserve failed runs and distinguish a corrected test harness
from a model fix. Skip activation launches for empty inputs, matching the real
runner's empty branch; a zero-sized custom CUDA launch may fail even though
normal nonempty shapes work. Keep CUDA graphs disabled for CPU routing-metadata
staging. Recheck full serving, output quality, cache continuation, memory peaks
and representative concurrency before admitting this path.

## Check actual hook execution and cache isolation

In the inspected DSV4.1 vendor path, `_forward_layers_hc_pre_from_prev`
invokes a decoder layer's `forward_hc_pre_from_prev` directly. A forward hook
registered on the whole decoder layer does not observe that call because it
bypasses `nn.Module.__call__`. Successful registration and a toy dispatcher test
do not establish full-model coverage. Check actual captured sample counts.
The inspected attention and MoE child modules still use module calls; inspect
the exact installed source before choosing those as diagnostic targets.
Hyper-connection residual states can be 3D or 4D. Capture bounded rows and bytes,
disarm probes outside the diagnostic, and exclude CPU-synchronized captures
from performance conclusions. Zero samples are a failed instrumentation gate,
not evidence that two execution paths match.

For an isolated, owned Mooncake Store, a successful `remove_all(force=False)`
RPC with return value zero does not prove that no keys remain. In-flight writes
and leases can retain objects. Flush the idle model caches, check the live
Master key count, and require verified empty state before claiming a cold-cache
comparison. Preserve lease checks; do not force-remove active KV merely to make
a diagnostic pass. Record the before/after count and any bounded waiting.

Keep cache comparisons within the same generated history and producer state.
A new generation's passing continuation, a newly prefetched prefix, or a stable
component-level GEMM/collective test does not explain an earlier full-model
resident/restored mismatch. Preserve the original failure and distinguish
repeatability, actual Store-pressure recovery and complete agent rollout gates.

Read layer identities from the actual checkpoint configuration, including a
nested `text_config` in multimodal checkpoints. Do not assume that the first
Engram layer is layer0. Compare requested hook targets with the registered set;
a mostly matched list can still omit the component under investigation.

Forward hooks registered without `with_kwargs` see positional arguments only.
An expert module can receive both hidden states and its `TopKOutput` through
keyword arguments, so an empty captured input list is not evidence of identical
inputs. Use the installed API's keyword-aware hooks, or a warmup-installed
pre-hook that keeps references only, followed by bounded post-return copies.
Keep registration idempotent and clear retained references. A post-return
snapshot does not independently prove that input storage was unchanged during
the operation; correlate it with upstream fingerprints before treating it as
an input replay oracle. Serialize tensors and metadata, not model/batch objects.

A TP0 trace establishes only the observed rank's coverage. Global Prefill
chunks can be partitioned before MoE, so inspect actual local tensor shapes
when choosing collective test sizes or mapping row indices. If other ranks
can affect the result, compare their inputs, routing weights/IDs and outputs
with explicit rank, module and chunk identities. State both per-rank and
aggregate capture budgets when expanding coverage; a larger synthetic message
or stable TP0 routing is not proof of the full distributed expert pipeline.

A matching last-row sample does not establish equality of all context rows.
When narrowing a cold-path mismatch, compare bounded full-tensor fingerprints
at meaningful boundaries such as the attention input, Q, logical indices and
the actual gathered KV workspace. For BF16 fingerprints, hash a contiguous CPU
byte view rather than a value conversion. Enforce explicit per-tensor, call and
saved-byte limits; a skipped fingerprint remains unverified. These CPU copies
synchronize execution and cannot supply production latency results.

Physical page tables and cache slot IDs may change between otherwise identical
cold requests. Keep address metadata separate from logical gathered values and
rebased indices. A fixed synthetic attention kernel repeating bitwise does not
establish that a full model supplied identical Q, KV and indices, nor exclude a
problem specific to the actual inputs. Preserve failures and the scope of each
piece of evidence before assigning a kernel or communication root cause.

For actual routed-expert replays, compare contributions in original source-rank
and token order, and verify that the combine destination mapping is unique.
A stable synthetic reduce-scatter does not exclude differences already present
before the collective. Test actual GEMM operands both repeatedly and after a
row permutation followed by its inverse: fixed-order repetition can pass while
row-placement changes expose small FP32 differences. An arange/random-only
fixture need not reproduce the actual operand exponent range. Alignment padding
can contain NaNs or huge finite values; do not count NaN != NaN as evidence of
nonrepeatable valid-token math or report padding error as model accuracy.

A fixed-tile, no-split-K GEMM is a candidate to test, not an accepted deployment
recipe. Validate actual weights and activations against an independent numeric
reference, declare sampled-cell coverage and the error bound, then rerun the
original cold, restored-KV, Store-pressure and complete workload gates without
diagnostic synchronization. A repeatable expert component or a sampled FP64
oracle does not establish end-to-end model correctness or adequate throughput.
Read per-rank result files rather than assuming concurrent stdout JSON lines
remain intact.

For GEMM tile candidates and Engram traces, use the separate numerical and
profile attribution checks in [the benchmarking guide](benchmarking.md#operator-timing-and-numerical-comparisons).
Self-repeatability, equality with an admitted baseline and complete model
acceptance are separate conclusions.
