# Two-node C550 RDMA observation, 2026-12-04

Observed on two separate Hygon 7491 nodes, each allocated eight C550 64GB GPUs,
112 vCPU and 1440 GiB host memory. PyTorch reported
`2.10.0+metax3.10.0.4.dsv41`. These are allocation conditions, not a universal
hardware specification. This run did not measure CPU DRAM bandwidth.

The distributed allocation exposed uverbs devices and four active xscale RoCE
HCAs per node. MCCL was forced to IB with GID index 5 and the four intended HCAs.
Logs reported `Using network IB` and cross-node `NET/IB/.../GDRDMA` channels.
Standard provider sysfs byte counters were unavailable, so no NIC-counter
cross-check is claimed.

## FP32 AllReduce

Sixteen ranks, one rank per GPU; three warmups and ten timed iterations per
payload. The table reports rank 0's median operation time. Each size checked
the expected reduction sum at the tensor's first and last elements before
timing; this was not full-buffer integrity validation.

| Bytes per rank | Median operation time | Algorithm GB/s | Conventional busbw GB/s |
| --- | ---: | ---: | ---: |
| 1 MiB | 0.358 ms | 2.93 | 5.49 |
| 16 MiB | 0.731 ms | 22.97 | 43.06 |
| 128 MiB | 3.037 ms | 44.20 | 82.87 |
| 256 MiB | 5.633 ms | 47.65 | 89.34 |

[Sanitized per-rank records](data/c550-rdma-2026-12-04.json) preserve all sixteen
ranks' summaries and anonymize host names. They contain no site endpoints,
allocation IDs or credentials. A successful retry completed on both workers;
the first attempt failed before measurement because its system Python had no
framework launcher and produced no throughput result.

These values establish one working two-node MCCL IB/GDRDMA path. They do not
measure single-HCA RDMA bandwidth, raw one-way latency, Mooncake KV migration,
model tokens/s, or scaling to more nodes. Conventional busbw is a collective
normalization, not a direct physical-wire measurement. The older single-node
C550-PL/7490 copy baseline describes a different allocation.

Follow the [RDMA procedure](rdma.md) to rediscover devices and runtime paths.
