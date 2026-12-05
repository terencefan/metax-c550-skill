# Bounded bandwidth baseline

Run from the target MACA container. The Python script uses standard-library CPU
copies and optionally the installed MACA PyTorch compatibility backend.

```bash
python3 scripts/benchmark.py --cpu-only --mib 128 --iterations 50 --samples 5
python3 scripts/benchmark.py --expected-gpus 8 --mib 128 --iterations 50 --samples 5
```

For collectives, first verify this MACA PyTorch build maps `nccl` to its supported
MCCL backend, then use:

```bash
torchrun --standalone --nproc_per_node=8 scripts/benchmark.py --collectives --backend nccl --expected-gpus 8 --mib 128 --iterations 50 --samples 5
```

Use `--help` for bounded ranges. CPU, GPU copy and eight-rank collective paths
have been exercised on one C550 runtime; acceptance on a different image or
node still requires actual execution. Shipped code alone is not performance
evidence.

## Interpretation

- CPU memmove is single-threaded and cache/NUMA-sensitive, not STREAM or socket
  peak memory bandwidth. Prefaulting buffers excludes first allocation faults.
- Copy payload GB/s counts bytes copied once. Logical read+write accounting is
  twice that value; this does not measure actual memory-controller traffic.
- GPU copy, pinned H2D/D2H and ordered P2P tests synchronize around timing.
  `sync_operation_us` includes host and synchronization overhead, not physical
  link latency.
- P2P API copies may stage through host memory. Check topology and runtime
  peer-access support before attributing results to MetaXLink. Sequential
  directional pairs do not measure simultaneous bidirectional saturation.
- AllReduce algorithm bandwidth is payload/time. The reported bus normalization
  `2*(world_size-1)/world_size` is a convention, not a physical-link measurement.
- Use repeated sizes and samples, check correctness, record affinity/topology
  and background load. Keep raw JSON and the command with each report.

For a full CPU DRAM study use an appropriate STREAM implementation and explicit
NUMA placement. For link saturation use the vendor's matching MCCL tests and
record topology, directionality and message size.

## Native concurrent transfers

Use `scripts/native_exchange.py` for simultaneous bidirectional peer copies and
NUMA-placed registered-host transfers. It requires MACA PyTorch,
`libmcruntime.so` and Linux `libnuma.so.1`, and allocates at most 512 MiB per
buffer. It verifies the visible GPU count before allocating. Determine the
NUMA map from the current machine; this is only an example of an eight-GPU map:

```bash
python3 scripts/native_exchange.py --expected-gpus 8 \
  --numa-map 0,0,2,2,4,4,6,6 --pairs 0:1,0:2,0:4,0:7 \
  --mib 512 --iterations 30 --samples 5 > native.json
```

Every directional transfer uses an explicit non-default stream. Host buffers
are allocated on the requested NUMA nodes, touched, then registered with MACA;
four page locations per GPU are queried. Inspect query results and stderr:
CPU affinity alone does not prove memory placement. Pinned allocators can reuse
pages allocated under an earlier policy. Endpoint correctness checks do not
constitute full-buffer validation.

A default-stream reverse-copy loop may serialize or introduce dependencies.
Record it as framework-path behavior, then compare with independent native
streams before calling the result a physical-link limit. When changing both
allocation and scheduling, do not attribute the difference to one factor.

The native script's 16 MiB CLI integration path has also been exercised on the
same eight-C550 allocation; throughput baselines use 512 MiB, not the tiny smoke
run. See [the measured baseline](c550-measurements-2026-12-04.md) and its
sanitized per-sample data. Results from one system do not establish another
machine's topology, driver compatibility or performance.


## Multi-node measurements

Read [the RDMA procedure](rdma.md) before crossing host boundaries. The current
`benchmark.py --collectives` expects its visible-device count and world size to
equal `--expected-gpus`; it is an eight-rank single-node baseline, not the
harness used for the two-node run. Use a validated multi-node harness or the
matching vendor MCCL tests rather than passing 16 to that single-node check.

[Two-node measurements](c550-rdma-measurements-2026-12-04.md) record an observed
16-rank IB/GDRDMA run on C550/7491 nodes. Do not apply the older C550-PL/7490
copy measurements to these nodes without a separate measurement.

## Operator timing and numerical comparisons

When tuning a fixed-order GEMM, report three distinct comparisons:

- Candidate outputs across identical repeated calls.
- Candidate outputs after row permutation and inverse permutation, compared with
  that candidate's original output.
- Candidate outputs compared with the admitted implementation's output.

A deterministic candidate can differ from the admitted implementation. Changing
an output tile width can change floating-point results even when the K tile and
absence of split-K atomics stay unchanged. Do not label a baseline difference
as nondeterminism. Check actual routed operands and expert weights, and compare
canonical pre-collective contributions as well as final reduced values.

Measure small and large *local expert* row counts, not just global request batch
size. A tile that helps a padded large-M case can regress a small-M case. Keep
warmup/compilation separate, retain individual timing samples, and do not infer
model speedup from an isolated GEMM ratio.

A native EP segment can contain many aligned padding rows while only a prefix is
consumed by the routing/combine map. Record both segment spans and owned output
rows before attributing a GEMM cost to logical batch size. A large fraction of
empty tiles does not prove that masking is faster: measure mask construction,
bounds-validation synchronization, staging and compute together. A candidate
with exact consumed outputs can still be slower. Slicing saved Prefill operands
into short rows is an EP proxy, not an actual Decode capture. Extra CPU metadata
inspection invalidates its timing as an uninstrumented baseline.

Reproduce the communication quantizer before diagnosing a replay/capture gap.
A module-entry BF16 tensor may be quantized to FP8 inside the normal dispatcher.
Transport the native quantized tensor and scales, and pass the received scales
to scatter. Direct BF16 dispatch is a different proxy even with identical
expert IDs and checkpoint weights. Keep its results, but label that scope and
rerun the relevant numerical and timing controls through the native path.

When cropping padded rows, preserve the admitted output tile policy separately
from the logical row count. Shrinking M must not silently change BN and its
floating-point layout. Validate ownership/contiguity before cropping and compare
valid expert values, canonical contributions and final outputs; unused padding
need not match. Track new shape-specialization compilation separately from hot
kernel timings and include metadata transfer costs in the measured path.

Validate metadata ownership helpers under the framework's actual execution
mode. PyTorch inference tensors do not expose a version counter: a plan that
reads `tensor._version` can pass ordinary eager tests and fail during inference.
An explicitly owned tracked clone may be a remedy, but include its cost and
rerun the real runner path before admitting it. Do not replace request ownership
with process-global metadata caches or assume pointer identity proves lifetime.

For model profiles, retain the runtime generation, rank, input/workload and raw
trace hashes. Kernel durations exclude CPU dispatch and surrounding modules;
nested CPU event durations are inclusive and cannot be added to their children.
Overlapping GPU intervals need separate sum and union accounting, neither of
which by itself supplies exclusive critical-path attribution.

Bound profiling by role and elapsed time as well as step count. In some vendor
builds, `num_steps=1` stops only at a later forward: a single Prefill batch can
leave Python-stack collection recording idle work while Decode exports its own
trace. Stop each role promptly after its intended work, and enable stacks only
when they are needed. Trace serialization can outlive the HTTP client's timeout.
Inspect the same scheduler PID and thread plus file growth before judging it
terminal; a timed-out observer is not a reason to restart the model. An already
auto-stopped profiler may return a generic HTTP 500 while its server traceback
says profiling is inactive. Preserve that response and verify the precise server
error rather than accepting arbitrary 500s as successful cleanup. Positive file
size is insufficient: require stable files, valid gzip footer/JSON and hashes.
Stream large traces instead of loading the whole event tree into host memory.

The Engram gather kernel can read either device or mapped-host pointers. Its
name alone does not establish host placement: corroborate the original runtime
layout or captured pointer ownership. Gather timing includes masked row access,
scale conversion/dequantization and output writes; it excludes subsequent TP
AllReduce and the rest of the Engram module. Without event-level logical token
counts, owned rows and cache/page state, do not convert it to per-token physical
bandwidth or cold-memory latency. Historical profiled timings do not replace a
current-generation workload measurement.

Keep L3 object replication, TP storage ownership and read amplification separate.
A rank-replicated pool can use one shared key and a TP0-only offload owner while
all TP ranks still read that object into their respective GPU caches. In some
DirectLinker versions, `enable_linker_mla_dedup` controls leader-read/broadcast,
not the existing single-owner write path. Verify the installed source, pool
geometry, key suffixes and runtime owner logs before multiplying storage capacity
or claiming a network saving; newer per-pool sharing formats can differ.

For controlled speculative ON/OFF runs, use identical input IDs, sampling and cache
conditions, and distinguish submitted client concurrency from sampled active model
concurrency. Long inputs with short outputs may serialize at Prefill and never
sustain the submitted Decode batch. Record per-request results and native retry
errors; eventual HTTP success does not prove a clean no-retry run. Persist output
IDs, timing metadata and validation errors before rejecting a response, so a failed
contract remains diagnosable. Keep failed attempts separate from later measurements.

Record any change in available KV-pool capacity between speculative ON and OFF:
draft/verification workspaces can change the allocation even when the memory
fraction is unchanged. Compare only completed runs with matching protocol and
input digests. Preserve output-ID differences; identical inputs and temperature
zero do not establish cross-batch or cross-mode numerical or quality equivalence.
A short-output throughput ratio that includes Prefill and queueing is not a
steady-state Decode speedup.

To prove a CPU Engram table is shared, inspect the live TP scheduler mappings,
not just a `shared` environment flag. Require the same backing device/inode,
MAP_SHARED permissions and table extent across all expected ranks. Sum PSS for
those table VMAs separately from virtual mapping size and total process RSS;
include the measurement time and engine PID/start ticks. Revalidate all scheduler
identities after collection. Short-lived compiler children may disappear during
process-tree enumeration, but a missing scheduler rank invalidates the snapshot.
Shared backing or one residency snapshot does not prove a full-workload memory
peak, registration overhead or shared storage across different nodes.

Treat table-page NUMA placement, VMA `Locked`, process `VmPin` and the GPU runtime's
registration receipt as separate observations. An affinity mask does not establish
where existing table pages reside. Process `VmPin` is not an attribution to Engram,
and a zero VMA `Locked` value alone does not disprove driver registration. NUMA page
references across shared mappings can count boundary pages more than once.

For a live workload, label maxima from periodic resource samples as observed sample
maxima and preserve cadence, gaps and the exact stage boundary. Capture cgroup
`memory.events` before and after; if `memory.peak` is unavailable, do not invent an
exact peak. `memory.current` includes file cache and shared memory; `shmem` is a
subset of `file` in `memory.stat`, not another amount to add to it. A single-client
snapshot or absence of OOM is not a sixteen-client capacity result.
