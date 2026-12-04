# Multi-node RoCE validation

Use an authorized idle allocation. Request RDMA through the owning platform;
selecting a network name or exporting an HCA variable is not proof of device
allocation. In one managed environment, ordinary development containers lacked
uverbs devices while a distributed task exposed them. This does not establish
a universal limitation on development machines.

## Check devices before launching

```bash
ls /dev/infiniband
ibv_devinfo
mx-smi -L
mx-smi topo -n
```

Confirm distinct hosts, the intended GPU count per host, active HCA ports,
matching MTUs, and routable nonzero GIDs at the selected index. Inspect
`/sys/class/infiniband/<hca>/ports/1/gids/<index>` and its `gid_attrs` when
available. An empty `/dev/infiniband` is an allocation/pass-through problem to
resolve before reporting RDMA performance. Do not create device nodes or
upgrade shared host drivers to disguise missing allocation.

A site test used an explicit RDMA device resource and task-scoped privileged
mode. That is evidence about that deployment, not a requirement to enable full
privileges everywhere; prefer the site's supported device allocation mechanism.

## Select the communication paths

The following settings were supplied for a four-xscale-HCA site and exercised
successfully. Rediscover interface names and GIDs on another allocation:

```bash
export NETWORK_IFACE=eth0
export KV_HCA=xscale_0
export COMPUTE_HCAS=xscale_0,xscale_1,xscale_2,xscale_3
export MCCL_IB_GID_INDEX=5
export MCCL_SOCKET_IFNAME="$NETWORK_IFACE"
export MCCL_IB_HCA="$COMPUTE_HCAS"
export MCCL_IB_DISABLE=0
export MCCL_DEBUG=INFO
```

`NETWORK_IFACE`, `KV_HCA` and `COMPUTE_HCAS` are launcher/application variables;
check which component consumes them. MCCL needs its own HCA/interface settings.
`KV_HCA` does not prove a KV-transfer engine has been configured or measured.
Use `MCCL_NET=IB` for a validation run that must fail rather than silently
accept a Socket transport. Keep management/bootstrap TCP traffic separate from
the collective data transport when interpreting logs.

## Use the framework interpreter

A tested MetaX SGLang image installed PyTorch under `/opt/conda`, while an
uninitialized SSH shell selected `/usr/bin/python3` with no torch or torchrun.
Its conda Python also needed MACA/OMPI library paths. Example for that image:

```bash
export PATH="/opt/conda/bin:/opt/maca/bin:/opt/maca/ompi/bin:$PATH"
export LD_LIBRARY_PATH="/opt/maca/lib:/opt/maca/lib64:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/conda/lib:${LD_LIBRARY_PATH:-}"
/opt/conda/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
```

Preserve required image-specific paths. Do not assume every MACA image uses
these directories. Set the runtime environment explicitly for noninteractive
commands instead of relying on `.bashrc`.

Launch a separately validated multi-node collective harness on each node with
the platform's rendezvous address, port and node rank. For the tested platform,
`SENSECORE_PYTORCH_NODE_RANK` supplied the rank. A portable launch shape is:

```bash
/opt/conda/bin/python -m torch.distributed.run \
  --nnodes "$NNODES" --nproc_per_node "$GPUS_PER_NODE" \
  --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" path/to/validated_collective_test.py
```

The harness path is an example, not a shipped script. Use bounded payload sizes,
iterations, allocation lifetime and process-group timeouts. Record the command,
GPU/CPU/runtime versions, per-rank samples and correctness coverage.

## Accept evidence at the measured level

Require successful cross-host collectives plus logs identifying `NET/IB`, the
intended RoCE HCAs, `Using network IB`, and GDRDMA when claiming GPU Direct RDMA.
Compare HCA byte counters where the provider exposes them; record missing
counters instead of inventing a counter-based cross-check.

Collective operation latency includes framework and synchronization overhead.
Algorithm bandwidth and conventional busbw are distinct; neither is a single
NIC's physical bandwidth. A four-HCA AllReduce result does not measure a
single-HCA Mooncake KV transfer, raw verbs latency or LLM serving performance.

See the [two-node measurement](c550-rdma-measurements-2026-12-04.md).
