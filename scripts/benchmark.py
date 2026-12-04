#!/usr/bin/env python3
"""Bounded bandwidth baseline for an otherwise idle, operator-owned MACA AID.

Uses torch.cuda compatibility APIs; MACA support must be verified at runtime.
Results describe API operations, not unobserved physical-link peak bandwidth.
"""
import argparse
import ctypes
import datetime
import json
import os
import platform
import statistics
import subprocess
import time


def distribution(values):
    ordered = sorted(values)
    return {"samples": values, "median": statistics.median(values),
            "min": ordered[0], "max": ordered[-1]}


def cpu_memory(nbytes, iterations, samples):
    source = ctypes.create_string_buffer(nbytes)
    target = ctypes.create_string_buffer(nbytes)
    ctypes.memset(source, 90, nbytes)
    ctypes.memset(target, 0, nbytes)
    values = []
    for _ in range(samples):
        start = time.perf_counter()
        for _ in range(iterations):
            ctypes.memmove(target, source, nbytes)
        values.append(nbytes * iterations / (time.perf_counter() - start) / 1e9)
    assert target[0] == target[-1] == b"Z", "CPU copy failed verification"
    return {"operation": "single_thread_libc_memmove", "payload_GBps": distribution(values),
            "logical_read_plus_write_factor": 2,
            "caveat": "Single-thread, cache/NUMA-sensitive; not STREAM or socket peak bandwidth."}


def inventory():
    out = {}
    for command in [["mx-smi", "-L"], ["mx-smi", "topo", "-n"], ["numactl", "--hardware"]]:
        try:
            p = subprocess.run(command, capture_output=True, text=True, timeout=5)
            out[" ".join(command)] = {"returncode": p.returncode, "stdout": p.stdout[:20000],
                                      "stderr": p.stderr[:2000]}
        except (OSError, subprocess.TimeoutExpired) as exc:
            out[" ".join(command)] = {"error": type(exc).__name__}
    return out


def gpu_tests(torch, args, nbytes):
    count = torch.cuda.device_count()
    if count != args.expected_gpus:
        raise RuntimeError(f"Expected {args.expected_gpus} visible GPUs, found {count}")
    result = {"torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
              "devices": [], "local_copy": [], "host_transfer": [], "peer_copy": []}
    for index in range(count):
        prop = torch.cuda.get_device_properties(index)
        result["devices"].append({"index": index, "name": prop.name,
                                  "total_memory_bytes": prop.total_memory})

    def measure(copy, devices, payload_multiplier=1):
        def sync():
            for dev in devices:
                torch.cuda.synchronize(dev)
        for _ in range(3):
            copy()
        sync()
        values = []
        for _ in range(args.samples):
            sync()
            start = time.perf_counter()
            for _ in range(args.iterations):
                copy()
            sync()
            values.append(payload_multiplier * nbytes * args.iterations / (time.perf_counter() - start) / 1e9)
        # End-to-end synchronized API latency, including host and synchronization overhead.
        latency = []
        for _ in range(args.samples):
            sync()
            start = time.perf_counter()
            copy()
            sync()
            latency.append((time.perf_counter() - start) * 1e6)
        return {"payload_GBps": distribution(values), "sync_operation_us": distribution(latency)}

    original_affinity = os.sched_getaffinity(0)
    retained_hosts = []
    def bind_numa(node):
        if node is None: return
        text = open(f"/sys/devices/system/node/node{node}/cpulist").read().strip()
        cpus = set()
        for item in text.split(","):
            lo, _, hi = item.partition("-"); cpus.update(range(int(lo), int(hi or lo)+1))
        chosen = cpus & original_affinity
        if not chosen: raise RuntimeError(f"No allowed CPUs on NUMA node {node}")
        os.sched_setaffinity(0, chosen)
    numa_nodes = [int(x) for x in args.numa_map.split(",")] if args.numa_map else [None]*count
    if len(numa_nodes) != count: raise ValueError("NUMA map must contain one node per GPU")
    torch.set_num_threads(1)
    for dev in range(count):
        bind_numa(numa_nodes[dev])
        with torch.cuda.device(dev):
            src = torch.ones(nbytes, dtype=torch.uint8, device=f"cuda:{dev}")
            dst = torch.empty_like(src)
            result["local_copy"].append({"gpu": dev, "logical_read_plus_write_factor": 2,
                **measure(lambda: dst.copy_(src), [dev])})
            assert int(dst[0].item()) == int(dst[-1].item()) == 1
            host = torch.ones(nbytes, dtype=torch.uint8, pin_memory=True)
            retained_hosts.append(host)
            result["host_transfer"].append({"gpu": dev, "direction": "H2D", "pinned": True, "cpu_affinity": sorted(os.sched_getaffinity(0)), "numa_node": numa_nodes[dev],
                **measure(lambda: dst.copy_(host, non_blocking=True), [dev])})
            result["host_transfer"].append({"gpu": dev, "direction": "D2H", "pinned": True, "cpu_affinity": sorted(os.sched_getaffinity(0)), "numa_node": numa_nodes[dev],
                **measure(lambda: host.copy_(src, non_blocking=True), [dev])})
            assert int(host[0].item()) == int(host[-1].item()) == 1
            del src, dst, host

    os.sched_setaffinity(0, original_affinity)
    del retained_hosts
    # Each device uses its own default stream; host launch cost is included.
    sources = [torch.ones(nbytes, dtype=torch.uint8, device=f"cuda:{i}") for i in range(count)]
    targets = [torch.empty_like(x) for x in sources]
    def concurrent_copy():
        for source_tensor, target_tensor in zip(sources, targets):
            target_tensor.copy_(source_tensor)
    result["all_gpu_local_copy"] = {
        "operation": "aggregate_default_stream_copy", "gpus": count,
        "logical_read_plus_write_factor": 2,
        **measure(concurrent_copy, list(range(count)), count)}
    for tensor in targets:
        assert int(tensor[0].item()) == int(tensor[-1].item()) == 1
    del sources, targets, tensor

    for source in range(count):
        for target in range(count):
            if source == target:
                continue
            row = {"source": source, "target": target}
            try:
                row["peer_access"] = bool(torch.cuda.can_device_access_peer(target, source))
                if row["peer_access"]:
                    src = torch.ones(nbytes, dtype=torch.uint8, device=f"cuda:{source}")
                    with torch.cuda.device(target):
                        dst = torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{target}")
                        row.update(measure(lambda: dst.copy_(src, non_blocking=True), [source, target]))
                        assert int(dst[0].item()) == int(dst[-1].item()) == 1
                    del src, dst
                else:
                    row["status"] = "unsupported_peer_access"
            except (RuntimeError, NotImplementedError) as exc:
                row.update(status="error", error=str(exc)[:500])
            result["peer_copy"].append(row)
    result["caveat"] = "Sequential ordered-pair copy; neither bidirectional saturation nor proof of physical MetaXLink routing."
    return result


def collective(torch, args, nbytes):
    import torch.distributed as dist
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group(backend=args.backend,
                            timeout=datetime.timedelta(seconds=120))
    try:
        size = dist.get_world_size()
        if size != args.expected_gpus:
            raise RuntimeError(f"Expected {args.expected_gpus} ranks, found {size}")
        tensor = torch.ones(nbytes // 4, dtype=torch.float32, device=f"cuda:{rank}")
        # Test correctness separately so repeated in-place reductions cannot overflow.
        dist.all_reduce(tensor)
        torch.cuda.synchronize()
        assert float(tensor[0]) == float(tensor[-1]) == size
        tensor.zero_()
        for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        values = []
        for _ in range(args.samples):
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.iterations):
                dist.all_reduce(tensor)
            torch.cuda.synchronize()
            elapsed = torch.tensor([time.perf_counter() - start], device=tensor.device,
                                   dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            values.append(nbytes * args.iterations / float(elapsed.item()) / 1e9)
        if dist.get_rank() == 0:
            print(json.dumps({"operation": "all_reduce", "world_size": size,
                "backend": args.backend, "bytes_per_rank": nbytes,
                "algorithmic_GBps": distribution(values),
                "bus_GBps_convention_factor": 2 * (size - 1) / size,
                "caveat": "Bus-bandwidth normalization is a convention, not measured physical-link traffic."}))
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib", type=int, default=128)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--expected-gpus", type=int, default=8)
    p.add_argument("--numa-map", help="Comma-separated host NUMA node per GPU, verified from live topology")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--collectives", action="store_true")
    p.add_argument("--backend", default="nccl", help="Verify the installed MACA torch backend mapping before use")
    args = p.parse_args()
    if not 1 <= args.mib <= 512 or not 1 <= args.iterations <= 1000 or not 1 <= args.samples <= 20:
        p.error("Bounds: MiB 1..512, iterations 1..1000, samples 1..20")
    if args.cpu_only and args.collectives:
        p.error("--cpu-only and --collectives are mutually exclusive")
    nbytes = args.mib * 2**20
    if args.collectives:
        import torch
        collective(torch, args, nbytes)
        return
    result = {"at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "host": platform.node(), "machine": platform.machine(),
              "affinity": sorted(os.sched_getaffinity(0)), "parameters": vars(args),
              "cpu_memory": cpu_memory(nbytes, args.iterations, args.samples),
              "inventory": inventory()}
    if not args.cpu_only:
        import torch
        result["gpu"] = gpu_tests(torch, args, nbytes)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
