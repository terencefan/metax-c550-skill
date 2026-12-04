# Eight-C550 transfer baseline — 2026-12-04

Observed on one eight-MetaX-C550-PL system, host driver 3.4.24, MACA reported
3.10.0.10, PyTorch 2.10.0+metax3.10.0.4.dsv41. All ordered device pairs were
peer-capable and had MX topology. These observations are not vendor guarantees,
model-inference results, or a comparison with another vendor.

Copies used 512 MiB, three warmups, 30 iterations and five samples; values below
are medians or the range of per-device/pair medians. GB/s is decimal payload.

| Operation | Measured GB/s | Accounting |
| --- | ---: | --- |
| P2P, one direction | 55.21–56.22 | 56 ordered pairs |
| Simultaneous bidirectional peer copy | 109.63–109.73 | Sum of both directions, four representative pairs |
| Registered local-NUMA host to GPU | 30.01–30.35 | Each of eight GPUs measured separately |
| GPU to registered local-NUMA host | 35.02–38.28 | Each of eight GPUs measured separately |
| Concurrent host to eight GPUs | 120.05 | Sum of eight payloads |
| Concurrent eight GPUs to host | 140.09 | Sum of eight payloads |
| GPU0 pageable host to GPU | 7.42 | PyTorch pageable buffer |
| GPU0 to pageable host | 7.34 | PyTorch pageable buffer |
| Local VRAM copy | 705.91–709.25 | One-copy payload; not memory-controller peak traffic |
| Eight-rank AllReduce | 153.79 | Algorithmic, 128 MiB/rank |

AllReduce conventional bus normalization is 153.79 × 1.75 ≈ 269.13 GB/s,
not the physical bandwidth of one link. Do not compare any pair result directly
to a vendor's differently aggregated 896 GB/s label.

![Measured transfer domains](../assets/c550-bandwidth-2026-12-04.png)

The [editable SVG](../assets/c550-bandwidth-2026-12-04.svg) keeps accounting labels
separate for single-direction, bidirectional-sum and eight-device-sum results.

## What changed the measurement

A PyTorch default-stream reverse-copy loop produced only about 55 GB/s combined;
native independent streams produced about 110 GB/s. This does not establish a
hardware half-duplex limit. A profiler timeline was not captured to isolate
the exact framework dependency.

Pinned allocation plus CPU affinity gave about 18.8 GB/s aggregate D2H. Explicit
NUMA placement, registration and native streams gave about 140 GB/s. More than
one factor changed; no single-factor causal claim is supported. Four sampled
pages per GPU matched their requested NUMA nodes.

## Evidence and limits

[Sanitized per-sample measurements](data/c550-bandwidth-2026-12-04.json) include
all 56 P2P pairs, local copies, native transfers, page-placement samples and
collective samples. No site addresses, allocation IDs or credentials are included.
Copy endpoints and a known AllReduce sum were checked. A background checkpoint
transfer continued, and shared-host CPU load was not isolated. No physical port
counters, whole-host STREAM peak, Flash-1017 model loading or tokens/s were measured.

Use [benchmarking.md](benchmarking.md) for commands and scope checks. Re-measure
on the actual target image and topology before making capacity commitments.
