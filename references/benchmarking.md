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

Use `--help` for bounded ranges. CPU mode is locally smoke-tested. GPU and
collective paths require acceptance on the actual C550 runtime; shipped code
is not evidence of measured hardware performance.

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
