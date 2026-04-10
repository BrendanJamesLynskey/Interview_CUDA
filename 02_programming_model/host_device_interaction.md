# Host-Device Interaction — Interview Questions

**Subject:** CUDA Programming Model
**Topic:** Memory Copies, Unified Memory, Pinned Memory, Zero-Copy
**Difficulty tiers:** Fundamentals / Intermediate / Advanced

---

## Fundamentals

### Q1. What is `cudaMemcpy` and what are its main flavours?

**Answer:**

`cudaMemcpy(dst, src, size, kind)` copies memory between host and device, or within either. It's the basic data movement primitive.

**`kind` values:**

- **`cudaMemcpyHostToDevice`**: copy from CPU memory to GPU memory.
- **`cudaMemcpyDeviceToHost`**: GPU to CPU.
- **`cudaMemcpyDeviceToDevice`**: within GPU memory (or between two GPUs via NVLink).
- **`cudaMemcpyHostToHost`**: between two host buffers, equivalent to `memcpy`.
- **`cudaMemcpyDefault`**: figure out the direction from the pointers (works on systems with unified virtual addressing, which is essentially all modern CUDA).

**Synchronous vs async:**

- **`cudaMemcpy`**: synchronous. Blocks the host until the copy is complete.
- **`cudaMemcpyAsync`**: asynchronous (with caveats — see below). Returns immediately; copy happens in the background, optionally on a stream.

**Performance:**

- Pageable host memory: ~5–10 GB/s. The kernel must first copy the data to a pinned staging buffer, then DMA — extra copy makes it slow.
- Pinned host memory: ~16–25 GB/s for PCIe Gen3, up to ~50 GB/s for PCIe Gen4. DMA goes directly from pinned host to device.
- Device-to-device: 100–200+ GB/s (limited by L2 / on-chip fabric, not PCIe).
- NVLink (cross-GPU): 25+ GB/s per link, multi-link connections are higher.

**Common bug — async copy from pageable memory:**

`cudaMemcpyAsync` is only truly asynchronous if the host buffer is pinned. If the host buffer is pageable (regular `malloc`), the copy is implicitly synchronous because the kernel must first stage to a pinned buffer. The function returns "immediately" but the actual data movement is serialised on the host side.

**Pin host memory with `cudaHostAlloc` or `cudaMallocHost`:**

```cuda
float *host_buf;
cudaHostAlloc(&host_buf, size, cudaHostAllocDefault);
// host_buf is now pinned; cudaMemcpyAsync will be truly async
```

### Q2. What is "pinned memory" and why does it speed up host-device transfers?

**Answer:**

**Pinned memory** is host memory that's page-locked — guaranteed not to be paged out by the OS. Allocated via `cudaHostAlloc` or `cudaMallocHost`.

**Why it's faster:**

GPUs DMA data from memory at fixed physical addresses. Pageable memory can be moved by the OS at any time, so its physical address isn't stable. To safely DMA, the CUDA runtime must:

1. Allocate a pinned staging buffer.
2. Copy from the pageable user buffer to the pinned buffer.
3. DMA from the pinned buffer to the GPU.

That's an extra CPU copy per transfer. For large transfers, this halves the effective bandwidth.

When the user provides a pinned buffer, the runtime skips the staging step and DMAs directly. Bandwidth is approximately 2× higher.

**Numerical comparison (PCIe Gen3 x16):**

- Pageable: ~6 GB/s.
- Pinned: ~12 GB/s.

**True async with pinned memory:**

Beyond bandwidth, pinned memory enables **truly asynchronous** transfers. With pinned memory, `cudaMemcpyAsync` is genuinely non-blocking — the CPU can do other work, or queue more operations, while the DMA proceeds in the background.

With pageable memory, `cudaMemcpyAsync` blocks the CPU because the staging copy is synchronous.

**Costs of pinned memory:**

1. **OS impact.** Pinned memory cannot be swapped out. Allocating large amounts reduces what's available for other applications. Don't pin everything.

2. **Allocation cost.** `cudaHostAlloc` is much slower than `malloc` — it goes through the kernel. Allocate pinned buffers once at startup, not in inner loops.

3. **Memory pressure.** Excessive pinning can starve the system. Linux limits how much memory a process can lock (`ulimit -l`).

**Use pattern:**

Allocate a small set of reusable pinned staging buffers at startup. Use them as the host side of every async transfer. For one-shot transfers of huge data, weigh the allocation overhead against the bandwidth gain.

**Interview insight:** A candidate who explains *why* pinned memory is faster (the staging buffer copy elimination) shows real understanding. Just saying "pinned is faster" without the why is shallow.

### Q3. Compare `cudaMemcpy`, `cudaMemcpyAsync`, and unified memory for moving data between host and device.

**Answer:**

| Mechanism | Synchronicity | Required setup | Performance | Programming model |
|---|---|---|---|---|
| `cudaMemcpy` (sync) | Blocking | Allocate dev buffer separately | Moderate (faster with pinned) | Explicit copy each time |
| `cudaMemcpyAsync` | Async (with pinned) | Pinned host + stream | Best (true overlap) | Explicit copy with overlap |
| Unified memory | Implicit, on-fault | `cudaMallocManaged` | Variable (page faults) | Single pointer, automatic |
| Zero-copy (mapped) | None — direct PCIe access | `cudaHostAlloc` mapped | Slow per access (PCIe round-trip) | Single pointer, no copies |

**`cudaMemcpy` (synchronous):**

- Simple, default choice.
- Blocks the host. Easy to reason about.
- Best when data movement and compute don't overlap, or when correctness depends on completion before continuing.

**`cudaMemcpyAsync`:**

- Returns immediately, transfer continues in background.
- Requires pinned host memory for true async behaviour.
- Enables overlap of copy and compute via streams.
- More complex programming — must manage synchronisation explicitly.

**Unified memory:**

- Single pointer for both CPU and GPU access.
- Runtime migrates pages on demand via faults.
- Simplest programming model.
- Performance is variable: cold-start page faults are slow; warm access is fast.
- Best for prototyping, complex pointer-based data structures, datasets larger than GPU memory.

**Zero-copy mapped memory:**

- Single pointer; both CPU and GPU access the host buffer directly.
- No migration; every GPU access crosses PCIe.
- Fast for small one-shot accesses (no setup cost).
- Slow for repeated or bandwidth-intensive access (PCIe is a bottleneck).
- Best for tiny shared data structures.

**Decision tree:**

1. **Tiny data, occasional access:** zero-copy. The setup of explicit copies isn't worth it.
2. **Large data, well-defined transfer points:** `cudaMemcpyAsync` with pinned memory. Overlap copy with compute via streams.
3. **Complex pointer-rich data structures:** unified memory. Simplest, and the runtime handles migration.
4. **Working set bigger than GPU memory:** unified memory with prefetching hints.
5. **Default for explicit code:** `cudaMemcpy` (sync) is fine for one-off transfers where simplicity matters more than peak performance.

**Modern frameworks** (PyTorch, TensorFlow) use `cudaMemcpyAsync` with pinned buffers behind the scenes for their dataloaders. Manually-written CUDA code should follow the same pattern for maximum throughput.

---

## Intermediate

### Q4. How do CUDA streams enable overlap of memory transfers and kernels?

**Answer:**

A **CUDA stream** is a sequence of operations (kernels, memcpy, events) that execute in order. Operations on **different streams** are independent and can overlap when the hardware allows.

**Overlap capabilities:**

Modern GPUs have multiple hardware engines:

1. **Compute engines** (the SMs) — run kernels.
2. **Copy engines** — perform DMA between host and device.
3. Some GPUs have multiple copy engines (one for each direction, or even bidirectional simultaneous).

These engines can operate **simultaneously** if assigned different work via different streams.

**Classic pattern — copy-compute-copy overlap:**

```cuda
cudaStream_t s1, s2, s3;
cudaStreamCreate(&s1); cudaStreamCreate(&s2); cudaStreamCreate(&s3);

// Pipeline: process a large dataset in chunks
for (int i = 0; i < num_chunks; i++) {
    cudaMemcpyAsync(d_in[i], h_in[i], chunk, H2D, s1);
    kernel<<<g, b, 0, s2>>>(d_in[i], d_out[i]);
    cudaMemcpyAsync(h_out[i], d_out[i], chunk, D2H, s3);
}
```

If the streams are correctly set up and pinned memory is used, the GPU pipeline:
- Copies chunk N from host to device (engine A).
- Processes chunk N-1 (compute engine).
- Copies chunk N-2 from device to host (engine B).

All three happen in parallel during steady state, hiding most of the I/O cost behind compute (or vice versa).

**Stream dependencies:**

To enforce ordering between different streams, use **events**:

```cuda
cudaEvent_t event;
cudaEventCreate(&event);

// stream1 launches kernel_a
kernel_a<<<g, b, 0, stream1>>>();
cudaEventRecord(event, stream1);

// stream2 waits for kernel_a to finish before its own work
cudaStreamWaitEvent(stream2, event, 0);
kernel_b<<<g, b, 0, stream2>>>();
```

**The "default" stream:**

Operations launched without a stream argument go to the default stream (stream 0). The default stream **synchronises with everything else** by default — every other stream's operations wait for the default stream and vice versa. This is a footgun: code that mixes default-stream and explicit-stream operations may not overlap as expected.

**Per-thread default streams** (CUDA 7+, opt-in via `--default-stream per-thread`): Each host thread gets its own default stream, and they don't synchronise with each other. Better default for multi-threaded host code.

**Practical recommendation:**

Always create explicit streams for performance-critical work. Avoid the default stream for anything that should overlap.

**Profiling overlap:**

Nsight Systems shows a timeline of stream activity. Successful overlap looks like multiple streams active at the same time horizontally. A "staircase" pattern (stream A finishes, then stream B starts, then stream C starts) indicates serialisation that should be parallelisable.

### Q5. What is "unified virtual addressing" (UVA) and what does it enable?

**Answer:**

**Unified Virtual Addressing** (UVA, since CUDA 4.0 / Fermi) means that the host CPU and all GPUs share a single 64-bit virtual address space. A pointer value uniquely identifies a memory location regardless of where it lives.

**Before UVA:**

Each device had its own address space. A pointer value was meaningful only within its device's context. You had to know whether a pointer was a host pointer or a device pointer and use it accordingly. Code that mixed them up would crash.

**After UVA:**

Pointers can be passed around freely. The CUDA runtime can determine where any pointer lives via `cudaPointerGetAttributes`. Functions like `cudaMemcpy` can use `cudaMemcpyDefault` and the runtime infers the direction.

**What it enables:**

1. **Easier multi-GPU code.** Pointers from different GPUs are distinguishable, and the runtime can do peer-to-peer copies between them.

2. **Mapped (zero-copy) memory.** Host memory mapped into GPU address space — the GPU sees it at a known virtual address that matches the host's.

3. **Unified memory.** UVA is a prerequisite for unified memory's transparent migration.

4. **Pointer-rich data structures.** Trees and graphs with embedded pointers can be passed to the GPU and the pointers still work (with caveats about what they point at).

**Limits:**

- UVA only works between host and devices that have **peer-access enabled**. Two GPUs in different PCIe domains may not have peer access without explicit setup.
- Some old Tegra/embedded GPUs don't support UVA fully.

**`cudaPointerGetAttributes`:**

```cuda
cudaPointerAttributes attr;
cudaPointerGetAttributes(&attr, ptr);
// attr.type = cudaMemoryTypeHost / Device / Managed / Unregistered
// attr.device = which GPU (for device pointers)
```

This is how libraries determine "is this pointer something I can DMA from directly, or do I need to copy?"

**Practical impact:** Today, UVA is implicit and you almost never think about it explicitly. But it's the foundation that makes modern CUDA's "just pass pointers" ergonomics work.

### Q6. What is "peer access" between two GPUs, and how does it improve multi-GPU performance?

**Answer:**

**Peer access** lets one GPU directly read from or write to another GPU's memory, bypassing the host. Without it, multi-GPU communication has to go through host memory: GPU A → host → GPU B.

**Enabling peer access:**

```cuda
int can_access;
cudaDeviceCanAccessPeer(&can_access, gpu_a, gpu_b);
if (can_access) {
    cudaSetDevice(gpu_a);
    cudaDeviceEnablePeerAccess(gpu_b, 0);
    cudaSetDevice(gpu_b);
    cudaDeviceEnablePeerAccess(gpu_a, 0);
}
```

After this, kernels on `gpu_a` can dereference pointers to `gpu_b`'s memory, and `cudaMemcpyPeer` does direct GPU-to-GPU transfers without host staging.

**Performance:**

| Path | Bandwidth | Latency |
|---|---|---|
| Host-staged copy (no peer) | ~6 GB/s (PCIe Gen3 staging) | High |
| Peer copy via PCIe | ~12 GB/s | Lower |
| Peer copy via NVLink | 25–900 GB/s (depending on generation) | Lowest |

**NVLink is the killer feature.** If two GPUs are connected via NVLink, peer access uses that link directly — 25 GB/s for NVLink 2 (Volta), 600 GB/s for NVLink 4 (Hopper). Compared to PCIe Gen4's 32 GB/s, NVLink is much faster.

**Topology matters:**

Not all GPUs in a server are peer-accessible. The topology depends on physical connections:

- **DGX systems** (DGX-1, DGX-2, DGX A100, DGX H100): all GPUs are mutually peer-accessible via NVSwitch.
- **Standard PCIe servers**: GPUs on the same PCIe switch can peer; across PCIe roots they can't (must go through host).
- **GPUs from different vendors (NVIDIA + AMD)**: never peer-accessible.

**Use cases:**

1. **Multi-GPU training.** Gradient all-reduce across GPUs. NCCL (NVIDIA's collective library) uses peer access automatically.

2. **Multi-GPU memory.** Spreading a large tensor across multiple GPUs and processing it without host copies.

3. **Pipeline parallelism.** Stage 1 on GPU 0, stage 2 on GPU 1, with activations passed via peer copy.

**Multi-process limitation:** Peer access works between GPUs *within the same process*. For multi-process multi-GPU (e.g., MPI-based codes), each process owns one GPU and communicates via NCCL or MPI, which use peer access internally.

**Interview insight:** Naming peer access and NVLink in a "how do you scale CUDA to multi-GPU" answer signals you've worked with deep learning training infrastructure or HPC. Generic answers about "use multiple GPUs" don't show this depth.

---

## Advanced

### Q7. Describe how unified memory page migration works in detail, and how to optimise it.

**Answer:**

**Unified memory** (cudaMallocManaged) provides a single pointer that's accessible from both CPU and GPU. Behind the scenes, the runtime migrates physical pages between host RAM and GPU memory based on which side accesses them.

**Migration mechanics:**

1. **Initial allocation.** `cudaMallocManaged(&ptr, size)` reserves virtual address space and allocates initial physical pages — usually on the host (configurable via `cudaMemAdvise`).

2. **CPU access.** Pages are accessed normally; they live in host memory.

3. **GPU access — page fault path:**
   a. Kernel runs, threads issue loads/stores to managed memory.
   b. The GPU's MMU finds no translation for the page (or a "host-only" entry).
   c. **Page fault.** The fault is reported to the CUDA driver.
   d. Driver migrates the page from host to GPU memory: pauses the host's view, copies the page, updates page tables.
   e. Resume the kernel; the access now succeeds.

4. **Repeat.** Each new page fault triggers the same cycle. After enough faults, the working set is on the GPU and accesses are fast.

5. **CPU access after GPU usage.** When the CPU touches a page that's now on the GPU, the reverse happens — page is migrated back to host memory.

**Pre-Pascal:** Migration was at allocation granularity, not page granularity, and required explicit synchronisation. Pascal added on-demand page migration.

**Cost of page faults:**

- Fault detection: a few microseconds.
- Page transfer: 4 KB at PCIe bandwidth ≈ 1 μs (for one page).
- Bookkeeping: another microsecond.
- Total per page: ~5–10 μs.

For a kernel that touches 10,000 pages cold, that's 50,000+ μs (50 ms) of page-fault overhead. Catastrophic compared to a single ~2 ms `cudaMemcpy` of the same data.

**Optimisation: prefetching.**

```cuda
cudaMemPrefetchAsync(ptr, size, gpu_id, stream);
```

This tells the runtime to migrate pages from their current location to the destination device before they're needed. Issued before the kernel launch, the prefetch happens during host CPU work (or in parallel with other GPU work in different streams).

**Effect:** Eliminates cold-start page faults. The kernel sees the pages already resident and runs at full speed.

**Optimisation: hints with `cudaMemAdvise`.**

```cuda
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, gpu_id);
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, cpu_id);
cudaMemAdvise(ptr, size, cudaMemAdviseSetReadMostly, ANY);
```

- **PreferredLocation**: where to keep the data when there's no clear winner.
- **AccessedBy**: which device may also access (creates a mapping there without migrating).
- **ReadMostly**: hint that the data is mostly read; the runtime may replicate to multiple devices to avoid migration.

**Anti-pattern: ping-ponging.**

If both the CPU and GPU touch the same page in quick succession, it bounces between them. Each migration costs ~10 μs. A loop where the CPU updates and the GPU reads can be 100× slower than expected.

**Fix:** Use explicit `cudaMemPrefetchAsync` to control where data is at each phase, or use mapped memory if neither side will modify it heavily.

**Profiling unified memory:**

Nsight Systems shows page-fault events on the timeline. A kernel with many page-fault markers indicates cold-start overhead. Add prefetches to eliminate them.

### Q8. What is "memory pinning" cost, and why don't you just pin everything?

**Answer:**

Pinned (page-locked) memory is faster for host-device transfers, so the temptation is to pin everything. But pinning has real costs.

**Costs:**

1. **OS resource pressure.** Pinned pages cannot be swapped or moved. They reduce what the OS can do under memory pressure. On a system with 32 GB RAM where you pin 24 GB, the remaining 8 GB serves all other processes — and any memory pressure causes thrashing in those.

2. **Allocation latency.** `cudaHostAlloc` is slow — milliseconds for large allocations. It involves a syscall and the OS must find contiguous pinnable memory.

3. **Per-process limits.** Linux's `RLIMIT_MEMLOCK` (`ulimit -l`) caps how much a process can lock. Default is small (~64 KB). Production processes pinning gigabytes need elevated privileges or explicit limit increases.

4. **Inability to share with other processes via pageable mechanisms.** Pinned memory is "owned" by the pinning process and harder to share via standard IPC.

**Practical pattern:**

Allocate **small fixed pinned buffers** at startup, large enough for the maximum staging needed for one batch of transfers. Reuse them for every transfer.

```cuda
float *pinned_in, *pinned_out;
cudaHostAlloc(&pinned_in, MAX_BATCH_SIZE, cudaHostAllocDefault);
cudaHostAlloc(&pinned_out, MAX_BATCH_SIZE, cudaHostAllocDefault);

// Reuse these buffers for many transfers:
for (int i = 0; i < num_iterations; i++) {
    memcpy(pinned_in, application_input, batch_size);  // copy from app to pinned
    cudaMemcpyAsync(d_in, pinned_in, batch_size, H2D, stream);
    kernel<<<g, b, 0, stream>>>(d_in, d_out);
    cudaMemcpyAsync(pinned_out, d_out, batch_size, D2H, stream);
    cudaStreamSynchronize(stream);
    memcpy(application_output, pinned_out, batch_size);
}
```

The application's actual input/output can stay in pageable memory; the pinned buffer is just a staging area.

**Trade-off:** an extra `memcpy` from pageable to pinned. But this CPU memcpy is much faster than a pageable→GPU transfer, so net it's still faster. And you avoid the cost of pinning the entire application memory.

**When to pin a lot:**

If your application's lifecycle is dominated by GPU work and the host data is essentially "intermediate state for the GPU pipeline", pinning the application's main buffers is fine. ML training data loaders often pin batches to amortise transfer cost.

**When to pin sparingly:**

If your application has substantial CPU work alongside GPU work, or if it shares memory with other processes, pin only what's needed for staging. Don't pin "just in case".

**Interview insight:** A candidate who knows the cost of `cudaHostAlloc` and the right pattern of "pinned staging buffers, not pinned application memory" shows real experience with high-throughput CUDA pipelines.

### Q9. How does NCCL (NVIDIA Collective Communications Library) achieve high multi-GPU bandwidth?

**Answer:**

**NCCL** is NVIDIA's library for collective communication patterns (all-reduce, all-gather, broadcast, etc.) across multiple GPUs, used heavily in deep learning frameworks for gradient synchronisation.

**Key techniques:**

1. **Topology awareness.** NCCL queries the system topology — which GPUs are connected by NVLink, which by PCIe, which by InfiniBand — and chooses an optimal communication pattern for the hardware.

2. **Ring algorithms.** For all-reduce, NCCL uses a ring topology: each GPU sends to its successor and receives from its predecessor. After N-1 steps, all GPUs have all the data. Bandwidth-optimal for large messages.

3. **Tree algorithms.** For latency-sensitive small messages, NCCL uses tree reduction (each node aggregates from children, sends to parent). Lower latency than ring at the cost of some bandwidth.

4. **NVLink utilisation.** When GPUs are NVLink-connected, NCCL uses NVLink for the data transfers, completely bypassing PCIe and host memory. NVLink bandwidth is far higher than PCIe (600 GB/s on Hopper vs 64 GB/s for PCIe Gen5 x16).

5. **Multi-rail support.** When multiple NVLink connections exist between GPUs, NCCL splits traffic across them in parallel.

6. **GPUDirect RDMA for multi-node.** Across nodes, NCCL uses InfiniBand RDMA to send GPU memory directly to remote GPU memory without staging through host RAM.

7. **Kernel-fused operations.** NCCL operations are implemented as CUDA kernels that read/write directly to remote GPU memory via mapped peer access. The collectives happen "in the GPU", not via host orchestration.

**Performance:**

For an all-reduce of a 100 MB tensor across 8 GPUs on a DGX A100 (NVLink 3, 600 GB/s bidirectional aggregate per GPU), NCCL achieves ~95% of theoretical bandwidth. The bottleneck becomes the slowest link in the topology.

**Without NCCL, using a naive all-reduce via host:**
- Each GPU copies its tensor to host (~12 GB/s).
- Host sums them all.
- Host copies the result back to each GPU.
- Total: ~minutes for what NCCL does in milliseconds.

**Frameworks integration:**

PyTorch's `torch.distributed` with the NCCL backend uses NCCL under the hood for `all_reduce`, `all_gather`, `broadcast`, etc. TensorFlow's distribution strategy uses NCCL similarly. Horovod was an early popular wrapper.

**Direct usage:**

```c
ncclComm_t comm;
ncclCommInitRank(&comm, num_ranks, id, my_rank);

// All-reduce a buffer
ncclAllReduce(send_buf, recv_buf, count, ncclFloat, ncclSum, comm, stream);
```

**Scale:** NCCL is used in training the largest LLMs — clusters of 1000s of GPUs across hundreds of nodes. Its efficiency directly determines training cost and time.

**Interview insight:** Knowing NCCL by name and being able to explain the ring vs tree trade-off signals experience with multi-GPU training. The follow-up question "what's the worst-case bandwidth for a ring all-reduce?" tests algorithmic understanding.

### Q10. What is "MIG (Multi-Instance GPU)" and when would you use it?

**Answer:**

**MIG** (Ampere+, A100/H100) physically partitions a GPU into up to 7 independent instances, each with its own memory, SM slices, and L2 cache. Each instance behaves like a smaller standalone GPU.

**Why MIG exists:**

A100 and H100 are huge chips. For many workloads (small inference, dev/test, multi-tenant), the full GPU is overkill. Without MIG, the only way to share would be time-multiplexing — multiple workloads compete for the same SMs, with mutual interference.

MIG provides **physical isolation**: each instance has guaranteed compute and memory, and one instance cannot affect another's performance.

**A100 MIG profiles:**

| Profile | Compute slices | Memory | Use case |
|---|---|---|---|
| 1g.5gb | 1 of 7 | 5 GB | Smallest, max instances |
| 2g.10gb | 2 of 7 | 10 GB | |
| 3g.20gb | 3 of 7 | 20 GB | |
| 4g.20gb | 4 of 7 | 20 GB | |
| 7g.40gb | 7 of 7 | 40 GB | Whole GPU |

A given GPU can be configured into combinations like 4 × 1g + 1 × 3g, or 2 × 3g + 1 × 1g, etc.

**Properties:**

1. **Strict isolation.** Each instance has its own L2 cache slice, memory bank, and SMs. Performance is deterministic — no noisy-neighbour effect.

2. **Independent contexts.** Each instance appears to applications as a separate GPU with its own UUID. They can be assigned to different VMs, containers, or processes.

3. **No cross-instance communication.** The instances are isolated. Inter-instance communication has to go through host memory.

4. **Configurable at runtime.** MIG configuration can be changed (with `nvidia-smi mig --create-gpu-instance ...`), though it requires no active workloads on the GPU.

**Use cases:**

1. **Multi-tenant cloud GPU.** Each customer gets their own MIG instance, isolated from others.

2. **Inference at scale.** Many small inference workloads, each fitting comfortably in a 1g.5gb slice. Pack 7 services onto one A100.

3. **Dev/test environments.** Developers don't need a full A100; share one across many users.

4. **Mixed workloads.** Production inference on most slices, training experiments on the remaining one.

**When NOT to use MIG:**

1. **Large training jobs.** A 1g.5gb instance has only 1/7 the compute and 1/8 the memory of a full A100. Training a large model needs the whole GPU.

2. **Bandwidth-bound workloads.** Each MIG instance has only its proportional share of HBM bandwidth.

3. **Workloads needing maximum tensor core throughput.** Fewer SMs per instance means less peak FLOPs.

4. **Communication-heavy multi-GPU workloads.** MIG instances on different physical GPUs cannot use NVLink to each other (they pass through PCIe). For all-reduce-heavy training, use full GPUs with NVLink.

**Compared to time-sharing:**

Time-sharing (multiple workloads on the same physical GPU without MIG) has noisy-neighbour problems — one workload's compute can starve another. MIG provides hard guarantees at the cost of less efficient utilisation when one tenant is idle.

**Interview insight:** MIG is the answer to "how do you safely multi-tenant a GPU?" Knowing it exists, when it's appropriate, and how it differs from simple time-sharing shows production GPU operations experience.
