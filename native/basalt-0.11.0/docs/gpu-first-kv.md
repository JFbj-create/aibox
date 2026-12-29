# GPU-first active KV backing

The Qwen expert adapter keeps the existing elastic GPU address space and computation kernels.
New backing uses available GPU pages, including unused pages of the held KV floor. Only the
remaining growth maps host NUMA pages into the same address space. No full-context RAM
allocation happens at startup.

The indexer's pooled keys and lookup tables remain on GPU: scanning them through PCIe is
different from reading the sparse K/V rows chosen by the indexer. Their device growth is
reserved before any array takes the remaining GPU budget. RoPE tables retain device backing.

The serving boundary drains active work before changing backing. Captured graph pointers
remain valid. A refused multi-array grow releases new extents, retaining prior contents.
GPU reclamation excludes RAM pages. RAM handles never enter the GPU page reservoir.

When GPU room returns, a growth boundary can promote up to 32 MiB of RAM extents into free
GPU backing. Data is copied before remapping, and the original backing is restored if the
new mapping fails. The byte format and kernel path do not change.

Physical RAM and GPU-mappable host memory are separate budgets. If physical RAM cannot
back a request, a quiescent private expert tier can discard its tail, preserving the original
model file as fallback. A registration-budget refusal instead removes tail GPU registrations
while retaining expert data in RAM. Shared, live-exchange and unsupported allocation modes
do not participate in this reclamation. Other requests must not be running during that step.

The CPU and GPU views are not interchangeable. Mixed KV ranges grant GPU access only;
host reads and writes use CUDA copy APIs. Host expert allocations retain their existing CPU
and GPU access permissions.

`kv_paging=1` and `kv_placement=gpu-first-host` identify the active implementation in INFO
telemetry. `kv_gpu_mib` and `kv_host_mib` report backed storage separately. Capacity still
comes from live engine allocation, not the selected context ceiling. A capability report or
successful allocation does not prove a completed long-context generation or a throughput target.

This implementation is restricted to the validated single-card Qwen expert adapter with host
VMM support. Other architectures, split cards, reproducible runs and explicit `--kv-resident`
keep their existing engine paths. The client must not advertise active paging for them.

Validation covers mixed backing, byte preservation, zero initialization, trim/reuse, shared
GPU reservoir ownership, GPU promotion, private-tail discard, and real model requests. Exact
build hashes, raw timing records and limitations belong to the deployment's validation report.
